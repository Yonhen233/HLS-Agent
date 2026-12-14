"""main_agent layer implementation for runtime.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from ..core.context import ContextCompressor
from ..core.context_modes import ContextModeConfig
from ..core.errors import AgentRuntimeError, build_error
from ..core.goal_contract import CompletionGate, GoalContractBuilder, PlanCoverageValidator
from ..core.progress import ProgressSupervisor
from ..core.process_control import close_owned_processes
from ..core.repair_evidence import collect_repair_evidence
from ..memory.short_term import build_short_term_entry
from ..memory.experience import applicability
from ..rag.evidence import ClaimEvidenceVerifier
from ..schemas.hls_project_schema import normalize_hls_project_task
from ..schemas.model_schema import normalize_model_task
from ..schemas.operator_schema import normalize_operator_task
from ..schemas.report_schema import empty_report
from ..schemas.task_schema import load_task
from ..specialists.context import ContextBuilder
from ..specialists.router import build_default_router
from .executor import AgentExecutor
from .finalizer import finalize_state
from .planner import build_plan
from .reflector import reflect_on_errors, update_status_from_todos
from .state import AgentState
from .status import build_failure_diagnosis, compute_pipeline_status
from .todo import DONE_STATUSES, TodoItem, TodoManager


def _load_json(path: str | Path) -> dict[str, Any]:
    """Implement the internal _load_json helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        path: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _normalize_task(task: dict[str, Any]) -> dict[str, Any]:
    """Implement the internal _normalize_task helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        task: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    validated = load_task(task)
    if validated["task_type"] == "operator":
        return normalize_operator_task(validated)
    if validated["task_type"] == "model":
        return normalize_model_task(validated)
    return normalize_hls_project_task(validated)


class PlanExecuteReactRuntime:
    """Coordinate PlanExecuteReactRuntime within the runtime boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    def __init__(self, agent, session_id: str | None = None):
        """Implement the internal __init__ helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            agent: Value supplied by the caller and validated by the surrounding schema.
            session_id: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        self.agent = agent
        self.session_id = session_id
        self.context: dict[str, Any] | None = None
        self.executor: AgentExecutor | None = None
        self.todo_manager: TodoManager | None = None
        self.compressor: ContextCompressor | None = None
        self.context_builder = ContextBuilder()
        self.context_modes = ContextModeConfig.from_env()
        self.specialist_router = None
        self.goal_contract_builder = GoalContractBuilder()
        self.plan_coverage_validator = PlanCoverageValidator()
        self.completion_gate = CompletionGate()
        self.progress_supervisor = ProgressSupervisor(
            max_steps=int(os.environ.get("DL_OP_TO_HLS_MAX_AGENT_STEPS", "64")),
            replan_after=int(os.environ.get("DL_OP_TO_HLS_REPLAN_AFTER_REPEATS", "2")),
            terminate_after=int(os.environ.get("DL_OP_TO_HLS_TERMINATE_AFTER_REPEATS", "3")),
        )

    def run(self, task_path: str) -> AgentState:
        """Execute run at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            task_path: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        state = self.initialize(task_path)
        hooks = self.context["hooks"]
        hooks.emit("RunStarted", {"run_id": state.run_id, "message": f"Starting run for {state.task.get('name')}"})
        try:
            state = self.retrieve_initial_memory(state)
            state = self.plan(state)
            state = self.create_todos(state)
            state = self.execute_todos(state)
            if state.status != "interrupted":
                state = self.finalize(state)
        except (KeyboardInterrupt, InterruptedError) as exc:
            self._stop_run(state, str(exc) or "User interrupted with Ctrl+C")
        except AgentRuntimeError as exc:
            state.errors.append(exc.error.to_dict())
            state.status = "failed"
        except Exception as exc:  # pragma: no cover - defensive
            state.errors.append(
                build_error("InvalidTaskError", str(exc), recoverable=True, source="runtime.run").to_dict()
            )
            state.status = "failed"
        finally:
            reflect_on_errors(state)
            update_status_from_todos(state)
            state.pipeline_status = compute_pipeline_status(state)
            if state.status != "interrupted":
                self._apply_completion_gate(state)
            trace_path = self.context["run_dir"] / "trace.jsonl"
            state.failure_diagnosis = build_failure_diagnosis(state, str(trace_path))
            diagnosis_path = self.context["artifact_manager"].write_json(
                "failure_diagnosis.json", state.failure_diagnosis, "failure_diagnosis"
            )
            state.artifacts["failure_diagnosis"] = str(diagnosis_path)
            if trace_path.exists():
                self.context["artifact_manager"].register_file(trace_path, "trace")
                state.artifacts["trace"] = str(trace_path)
            finalize_state(state, self.context["artifact_manager"])
            self._record_memory_outcome(state)
            state_path = self.context["artifact_manager"].write_json("state.json", state.to_dict(), "state")
            state.artifacts["state"] = str(state_path)
            Path(state_path).write_text(json.dumps(state.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            hooks.emit("RunFinished", {"run_id": state.run_id, "status": state.status})
        return state

    def initialize(self, task_path: str) -> AgentState:
        """Execute initialize at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            task_path: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        raw_task = _load_json(task_path)
        task = _normalize_task(raw_task)
        run_id = self.agent.make_run_id(task)
        self.context = self.agent.create_run_context(run_id, self.session_id)
        self._record_context_modes()
        self.executor = AgentExecutor(self.agent.registry, self.context)
        self.todo_manager = TodoManager(self.context["run_dir"], hooks=self.context["hooks"], artifact_manager=self.context["artifact_manager"])
        self.compressor = ContextCompressor(hooks=self.context["hooks"], run_id=run_id)
        self.specialist_router = build_default_router(self.context)
        state = AgentState(run_id=run_id, task=task, objective=task.get("objective"))
        state.release_manifest = dict(self.context.get("release_manifest") or {})
        state.telemetry = {"format": "otlp-jsonl", "path": str(self.context["run_dir"] / "otel_spans.jsonl")}
        state.artifacts["run_dir"] = str(self.context["run_dir"])
        state.artifacts["telemetry"] = state.telemetry["path"]
        self._initialize_governance(state)
        self.context["artifact_manager"].write_json("input.json", raw_task, "input_task")
        self.context["artifact_manager"].write_json("normalized_task.json", task, "normalized_task")
        self._call_tool(
            state,
            "db.save_experiment",
            {
                "run_id": run_id,
                "task_type": task["task_type"],
                "name": task["name"],
                "objective": state.objective,
                "selected_path": state.selected_path,
                "status": state.status,
            },
        )
        return state

    def _record_context_modes(self) -> None:
        """Implement the internal _record_context_modes helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Returns:
            The structured value promised by the function signature.
        """
        payload = self.context_modes.to_dict()
        self.context["context_modes"] = payload
        self.context["artifact_manager"].write_json("context_modes.json", payload, "context_modes")
        self.context["hooks"].emit("ContextModesSelected", {"run_id": self.context["run_id"], **payload})

    def _initialize_governance(self, state: AgentState) -> None:
        """Implement the internal _initialize_governance helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        from ..core.memory_access import bind_memory_access
        bind_memory_access(self.context, state)
        self.context["record_llm_payloads"] = bool((state.task.get("recording_policy") or {}).get("llm_payloads"))
        if not state.goal_contract:
            state.goal_contract = self.goal_contract_builder.build(state.task)
        self.context["goal_contract"] = state.goal_contract
        contract_path = self.context["artifact_manager"].write_json(
            "goal_contract.json", state.goal_contract, "goal_contract"
        )
        state.artifacts["goal_contract"] = str(contract_path)

    def _update_plan_coverage(self, state: AgentState) -> dict[str, Any]:
        """Implement the internal _update_plan_coverage helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        for item in state.todos:
            item.requirement_ids = self.plan_coverage_validator.requirement_ids_for_tool(
                state.goal_contract, item.assigned_tool
            )
        report = self.plan_coverage_validator.validate(
            state.goal_contract,
            [item.to_dict() for item in state.todos],
        )
        state.plan_coverage = report
        path = self.context["artifact_manager"].write_json("plan_coverage.json", report, "plan_coverage")
        state.artifacts["plan_coverage"] = str(path)
        self.context["hooks"].emit(
            "PlanCoverageEvaluated",
            {
                "run_id": state.run_id,
                "status": report["status"],
                "missing_requirements": [item["requirement_id"] for item in report["missing_requirements"]],
            },
        )
        return report

    def retrieve_initial_memory(self, state: AgentState) -> AgentState:
        """Execute retrieve_initial_memory at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        from ..core.memory_access import memory_disabled
        if memory_disabled(self.context):
            state.rag_context = []
            state.retrieved_memories = []
            state.parameter_advice = {"status": "disabled", "reason": "Pinned run memory policy"}
            state.rag_evidence_report = {"status": "disabled", "results": [], "rejected": []}
            self.context["hooks"].emit("MemoryAccessSkipped", {"run_id": state.run_id, "phase": "initial", "policy": "disabled"})
            return state
        result = self._call_tool(state, "memory.retrieve_context", {"task": state.task, "defer_packing": True})
        state.retrieved_memories = result.get("results", [])
        state.rag_context = list(state.retrieved_memories)
        state.rag_evidence_report = {"status": result.get("status"), "results": state.retrieved_memories,
                                    "rejected": [d for d in result.get("selection", {}).get("decisions", []) if not d.get("selected")]}
        evidence_report = state.rag_evidence_report
        raw_memories = state.retrieved_memories
        path = self.context["artifact_manager"].write_json("memory/retrieved_memories.json", result, "memory_retrieved")
        state.artifacts["retrieved_memories"] = str(path)
        self.context["memory_context"] = list(state.rag_context)
        self.context["hooks"].emit("MemoryRetrieved", {"run_id": state.run_id, "phase": "initial",
            "memory_refs": [item["id"] for item in state.rag_context], "selection": result.get("selection"),
            "evidence_refs": [str(path)]})
        evolution = getattr(self.agent, "evolution_manager", None)
        if evolution is not None:
            candidate = getattr(self.agent, "evolution_guidance_override", None)
            experimental = candidate is not None
            if candidate is None:
                candidate = evolution.get(evolution.status()["active_version"])
            from ..memory.experience import file_digest
            pinned_path = self.context["artifact_manager"].write_json("memory/evolution_snapshot.json", candidate, "evolution_snapshot")
            state.release_manifest["evolution_snapshot"] = {"path": str(pinned_path), "sha256": file_digest(pinned_path)}
            state.release_manifest["evolution_admission"] = "experimental_candidate" if experimental else "released"
            guidance = evolution.guidance(state.task, candidate, experimental=experimental, defer_packing=True)
            state.rag_context = guidance + state.rag_context
            state.release_manifest["evolution"] = [item["source"] for item in guidance]
            self.context["release_manifest"] = dict(state.release_manifest)
            self.context["evolution_guidance"] = guidance
            self.context["hooks"].emit("EvolutionGuidanceSelected", {
                "run_id": state.run_id, "versions": state.release_manifest["evolution"],
                "rule_count": len(guidance), "surface": "advisory_experience",
                "selection": evolution.last_selection})
        evidence_path = self.context["artifact_manager"].write_json(
            "memory/rag_evidence_report.json", evidence_report, "rag_evidence_report"
        )
        state.artifacts["rag_evidence_report"] = str(evidence_path)
        self.context["hooks"].emit(
            "RagEvidenceGraded",
            {
                "run_id": state.run_id,
                "raw_count": len(raw_memories),
                "accepted_count": len(state.retrieved_memories),
                "rejected_count": len(evidence_report["rejected"]),
                "evidence_status": evidence_report["status"],
            },
        )
        state.parameter_advice = self._call_tool(state, "parameter_advisor.recommend", {"state": state.to_dict()})
        self._apply_parameter_advice(state)
        advice_path = self.context["artifact_manager"].write_json("parameter_advice.json", state.parameter_advice, "parameter_advice")
        state.artifacts["parameter_advice"] = str(advice_path)
        return state

    def _apply_parameter_advice(self, state: AgentState) -> None:
        """Implement the internal _apply_parameter_advice helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        advice = state.parameter_advice or {}
        updates = advice.get("recommended_updates") or {}
        if not isinstance(updates, dict):
            return
        policy = state.task.get("parameter_advisor") or {}
        allow_override = bool(policy.get("allow_override") or policy.get("apply_overrides"))
        applied: dict[str, dict[str, Any]] = {}
        proposed: dict[str, dict[str, Any]] = {}
        for section, section_updates in updates.items():
            if not isinstance(section_updates, dict):
                continue
            target = state.task.setdefault(section, {})
            if not isinstance(target, dict):
                proposed[section] = section_updates
                continue
            for key, value in section_updates.items():
                current = target.get(key)
                if current is None or allow_override:
                    target[key] = value
                    applied.setdefault(section, {})[key] = value
                elif current == value:
                    applied.setdefault(section, {})[key] = value
                else:
                    proposed.setdefault(section, {})[key] = value
        advice["applied_updates"] = applied
        advice["proposed_updates"] = proposed
        advice["auto_apply_policy"] = {
            "missing_values": True,
            "override_existing_values": allow_override,
        }

    def plan(self, state: AgentState) -> AgentState:
        """Execute plan at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        state.plan = build_plan(state.task)
        return state

    def create_todos(self, state: AgentState) -> AgentState:
        """Execute create_todos at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        todo_list = self.todo_manager.create_from_plan(state.run_id, state.plan, state.task)
        state.todos = todo_list.items
        self._update_plan_coverage(state)
        state.artifacts["todos"] = str(self.context["run_dir"] / "todos.json")
        self._create_session_checkpoint(state, "todo_plan_created")
        return state

    def execute_todos(self, state: AgentState) -> AgentState:
        """Execute execute_todos at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        while self.todo_manager.has_pending_or_ready():
            if self._interrupt_if_requested(state):
                break
            todo = self.todo_manager.get_next_ready_item(self.todo_manager.todo_list)
            if todo is None:
                break
            if (todo.assigned_tool or "").startswith(("hls4ml.", "fallback.", "graph_rewrite.")):
                retired_error = build_error(
                    "RetiredImplementationPathError",
                    f"Retired implementation tool was blocked before execution: {todo.assigned_tool}.",
                    recoverable=False,
                    source="runtime.execute_todos",
                    suggested_action="Use llm.generate_candidate and verify_candidate.run.",
                ).to_dict()
                self.todo_manager.mark_failed(todo.id, retired_error)
                state.errors.append(retired_error)
                state.status = "partial_success"
                self.context["hooks"].emit(
                    "RetiredImplementationPathBlocked",
                    {"run_id": state.run_id, "todo_id": todo.id, "tool": todo.assigned_tool},
                )
                continue
            decision_before = self._decision_snapshot(state, todo)
            observation = self.execute_todo_with_react(state, todo)
            if self._interrupt_if_requested(state):
                break
            state = self.reflect(state, todo, observation)
            self._record_todo_decision(state, todo, observation, decision_before)
            self._update_plan_coverage(state)
            progress = self.progress_supervisor.observe(
                state,
                todo,
                observation,
                completion_gate=self.completion_gate,
                goal_contract=state.goal_contract,
            )
            self.context["hooks"].emit("AgentProgressEvaluated", {"run_id": state.run_id, **progress})
            self._create_session_checkpoint(state, f"todo_boundary:{todo.id}:{todo.status}")
            if progress["decision"] == "terminate":
                error = build_error(
                    "AgentStagnationError",
                    f"Agent execution stopped by progress supervisor: {progress['reason']}.",
                    recoverable=True,
                    source="runtime.progress_supervisor",
                    suggested_action="Replan from the latest checkpoint with a different tool or narrower goal.",
                    details=progress,
                ).to_dict()
                state.errors.append(error)
                state.status = "partial_success" if state.selected_path or state.artifacts else "failed"
                break
            if self.should_stop(state):
                break
        update_status_from_todos(state)
        return state

    @staticmethod
    def _decision_snapshot(state: AgentState, todo: TodoItem) -> dict[str, Any]:
        """Implement the internal _decision_snapshot helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        return {
            "todo_status": todo.status,
            "run_status": state.status,
            "selected_path": state.selected_path,
            "terminal_outcome": state.terminal_outcome,
            "hls_project_dir": state.hls_project_dir,
            "report_status": (state.report or {}).get("status"),
            "verification_status": (state.verification or {}).get("status"),
        }

    def _record_todo_decision(
        self,
        state: AgentState,
        todo: TodoItem,
        observation: dict[str, Any],
        before: dict[str, Any],
    ) -> None:
        """Implement the internal _record_todo_decision helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.
            before: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        observed = observation.get("observation") if isinstance(observation.get("observation"), dict) else {}
        evidence_refs = []
        for key in ("path", "report_path", "log_path", "config_path", "hls_project_dir"):
            value = observed.get(key)
            if value:
                evidence_refs.append({"type": key, "path": str(value)})
        decision = self._decision_from_observation(state, todo, observation)
        react_step = todo.react_steps[-1] if todo.react_steps else {}
        self.context["hooks"].emit(
            "DecisionRecorded",
            {
                "run_id": state.run_id,
                "todo_id": todo.id,
                "decision": decision,
                "trigger": react_step.get("reason") or react_step.get("reason_summary") or todo.title,
                "before": before,
                "after": self._decision_snapshot(state, todo),
                "evidence_refs": evidence_refs,
                "outcome": observed.get("summary") or observed.get("status") or observation.get("status"),
                "status": todo.status,
                "assigned_tool": todo.assigned_tool,
                "assigned_specialist": todo.assigned_specialist,
            },
        )

    def execute_todo_with_react(self, state: AgentState, todo: TodoItem) -> dict[str, Any]:
        """Execute execute_todo_with_react at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        state.current_todo_id = todo.id
        self.todo_manager.mark_started(todo.id)
        reason = self._reason_for_todo(state, todo)
        specialist = self.specialist_router.route(todo) if self.specialist_router else None
        if specialist is not None:
            observation = self._execute_todo_with_specialist(state, todo, specialist)
        else:
            observation = self._execute_todo_actions(state, todo)
        decision = self._decision_from_observation(state, todo, observation)
        todo.react_steps.append(
            {
                "reason": reason,
                "action": observation.get("action"),
                "observation": observation.get("observation"),
                "decision": decision,
            }
        )
        todo.updated_at = self.todo_manager._find(todo.id).updated_at
        self._write_short_term_for_todo(state, todo, observation)
        return observation

    def _execute_todo_with_specialist(self, state: AgentState, todo: TodoItem, specialist) -> dict[str, Any]:
        """Implement the internal _execute_todo_with_specialist helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            specialist: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        hooks = self.context["hooks"]
        message_bus = self.context.get("message_bus")
        delegation_message = None
        if message_bus is not None:
            delegation_message = message_bus.publish(
                message_type="delegation_request",
                sender="MainAgent",
                recipient=specialist.name,
                payload={
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "title": todo.title,
                    "assigned_tool": todo.assigned_tool,
                    "dependencies": list(todo.dependencies),
                },
            )
        hooks.emit(
            "SpecialistSelected",
            {"run_id": state.run_id, "todo_id": todo.id, "specialist": specialist.name},
        )
        if specialist.name == "MemorySpecialist":
            state_path = self._write_memory_ready_state_snapshot(state)
            state.artifacts["state"] = str(state_path)
        context_started = time.perf_counter()
        envelope = self.context_builder.build_for_specialist(state=state, todo=todo, specialist_name=specialist.name)
        envelope.constraints["context_build_ms"] = round((time.perf_counter() - context_started) * 1000, 3)
        self._write_context_telemetry(todo.id, specialist.name, "input_envelope", envelope.to_dict())
        hooks.emit(
            "ContextEnvelopeCreated",
            {
                "run_id": state.run_id,
                "todo_id": todo.id,
                "specialist": specialist.name,
                "max_context_tokens": envelope.max_context_tokens,
                **(envelope.constraints.get("token_budget", {})),
            },
        )
        hooks.emit("SpecialistStarted", {"run_id": state.run_id, "todo_id": todo.id, "specialist": specialist.name})
        try:
            result = specialist.handle(envelope, self.agent.registry, self.context["permission_gate"])
            event = "SpecialistFinished" if result.status != "failed" else "SpecialistFailed"
            hooks.emit(
                event,
                {
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "specialist": specialist.name,
                    "status": result.status,
                },
            )
        except (InterruptedError, KeyboardInterrupt):
            raise
        except Exception as exc:  # pragma: no cover - defensive
            error = exc.error.to_dict() if isinstance(exc, AgentRuntimeError) else build_error(
                "InvalidTaskError",
                str(exc),
                recoverable=True,
                source=f"{specialist.name}.handle",
            ).to_dict()
            if isinstance(exc, AgentRuntimeError) and todo.assigned_tool == 'project.optimize':
                from ..core.incidents import attach_incident
                from ..core.project_workspace import project_service
                try:
                    error = attach_incident(error, state, todo, project_service(self.context).accept().get('revision'))
                except (OSError, KeyError, ValueError):
                    # Missing scope cannot authorize resolution; preserve the cause.
                    error.setdefault('details', {})['incident_scope_unavailable'] = True
            from ..specialists.result import SpecialistResult

            result = SpecialistResult(
                specialist_name=specialist.name,
                todo_id=todo.id,
                status="failed",
                summary=f"{specialist.name} failed unexpectedly.",
                errors=[error],
            )
            hooks.emit(
                "SpecialistFailed",
                {
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "specialist": specialist.name,
                    "status": result.status,
                    "error_type": error["error_type"],
                    "message": error["message"],
                },
            )
        hooks.emit(
            "ContextCompressionMeasured",
            {
                "run_id": state.run_id,
                "todo_id": todo.id,
                    "specialist": specialist.name,
                    **result.context_usage,
                },
            )
        merge_started = time.perf_counter()
        state = self.executor.merge_specialist_result(state, todo, result)
        result.context_usage["result_merge_ms"] = round((time.perf_counter() - merge_started) * 1000, 3)
        self._write_context_telemetry(todo.id, specialist.name, "raw_specialist_result", result.to_dict())
        self._write_context_telemetry(todo.id, specialist.name, "delivered_result", todo.specialist_result or {})
        if message_bus is not None and delegation_message is not None:
            message_bus.publish(
                message_type="delegation_result",
                sender=specialist.name,
                recipient="MainAgent",
                correlation_id=delegation_message.correlation_id,
                parent_message_id=delegation_message.message_id,
                payload={
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "status": result.status,
                    "summary": result.summary,
                    "artifact_count": len(result.artifacts),
                    "error_count": len(result.errors),
                },
            )
        hooks.emit(
            "SpecialistResultMerged",
            {"run_id": state.run_id, "todo_id": todo.id, "specialist": specialist.name},
        )
        return self._apply_specialist_observation(state, todo, result)

    def _write_context_telemetry(self, todo_id: str, specialist_name: str, kind: str, payload: dict[str, Any]) -> None:
        """Implement the internal _write_context_telemetry helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            todo_id: Value supplied by the caller and validated by the surrounding schema.
            specialist_name: Value supplied by the caller and validated by the surrounding schema.
            kind: Value supplied by the caller and validated by the surrounding schema.
            payload: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        safe_specialist = specialist_name.replace("Specialist", "").lower() or "specialist"
        self.context["artifact_manager"].write_json(
            f"context_telemetry/{todo_id}_{safe_specialist}_{kind}.json",
            payload,
            "context_telemetry",
        )

    def _apply_specialist_observation(self, state: AgentState, todo: TodoItem, result) -> dict[str, Any]:
        """Implement the internal _apply_specialist_observation helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            result: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        observation = {
            "status": self._todo_status_from_specialist(result.status),
            "action": {"specialist": result.specialist_name},
            "observation": {
                "status": result.status,
                "summary": result.summary,
                "metrics": result.metrics,
                "errors": result.errors,
                "warnings": result.warnings,
                "suggested_todos": result.suggested_todos,
                "verification": result.verification,
                "context_usage": result.context_usage,
            },
            "specialist_status": result.status,
            "specialist_name": result.specialist_name,
        }
        if self.context_modes.result_context_mode == "raw":
            observation["observation"]["raw_result"] = todo.specialist_result
        if result.specialist_name == "HLS4MLSpecialist":
            support_observation = next(
                (
                    item.get("result", {})
                    for item in result.observations
                    if item.get("tool") in {"hls4ml.check_support", "hls4ml.check_hls4ml_support"}
                ),
                {},
            )
            if support_observation:
                state.hls4ml_support = {**support_observation, "model_path": state.task.get("model_path")}
                observation["hls4ml_status"] = support_observation.get("status")
            config_path = self._first_artifact_path(result, "hls4ml_config")
            if config_path:
                state.hls4ml_config_path = config_path
            hls_project = self._first_artifact_path(result, "hls_project")
            if hls_project:
                state.selected_path = "hls4ml_path"
                state.hls_project_dir = hls_project
            convert_observation = next(
                (
                    item.get("result", {})
                    for item in result.observations
                    if item.get("tool") in {"hls4ml.convert", "hls4ml.convert_with_hls4ml"}
                ),
                {},
            )
            top_function = convert_observation.get("top_function")
            if top_function:
                state.task["top_function"] = top_function
            if observation["status"] == "failed":
                first_error = (result.errors[0] if result.errors else {}) or {}
                if first_error.get("recoverable") and first_error.get("error_type") in {
                    "HLS4MLConversionError",
                    "HLS4MLNotInstalledError",
                }:
                    observation["status"] = "completed_with_warning"
                    observation["error_type"] = first_error.get("error_type")
                    observation["hls4ml_status"] = "unsupported"
                    if not result.warnings:
                        result.warnings.append({"message": first_error.get("message", "Recoverable hls4ml issue.")})
                    observation["observation"]["warnings"] = result.warnings
        if result.specialist_name == "VivadoSpecialist":
            for item in result.observations:
                if item.get("tool") == "vivado.create_project":
                    create_result = item.get("result", {})
                    if create_result.get("work_dir"):
                        state.vivado_work_dir = create_result["work_dir"]
            if result.status == "partial_success":
                observation["error_type"] = (result.errors[0] if result.errors else {}).get("error_type")
                if observation["error_type"] == "VivadoNotFoundError":
                    observation["status"] = "skipped"
            if result.verification:
                state.verification = result.verification
        if result.specialist_name == "CodegenSpecialist" and result.status == "success":
            candidate_dir = self._first_artifact_path(result, "candidate_dir")
            if candidate_dir:
                state.selected_path = "llm_candidate_path"
                state.hls_project_dir = candidate_dir
            else:
                generated_file = next(
                    (
                        artifact.get("path")
                        for artifact in result.artifacts
                        if artifact.get("type") in {"hls_cpp", "hls_header"} and artifact.get("path")
                    ),
                    None,
                )
                if generated_file:
                    state.selected_path = "llm_candidate_path"
                    state.hls_project_dir = str(Path(generated_file).parent)
            if state.hls_project_dir and todo.assigned_tool == "project.optimize":
                state.selected_path = "existing_hls_project_path"
                state.verification = None
                state.report = None
            elif state.hls_project_dir:
                self._candidate_generation_completed(state, todo)
        if result.specialist_name == "VerificationSpecialist" and result.errors:
            if self.context.get("project_coordination") and result.metrics:
                state.report = result.metrics
            observation["error_type"] = result.errors[0].get("error_type")
            if observation["error_type"] == "VerificationFailedError":
                observation["status"] = "completed_with_warning"
        if (
            result.specialist_name == "VerificationSpecialist"
            and result.status == "success"
            and isinstance(result.metrics, dict)
            and result.metrics.get("status") == "success"
        ):
            # verify_candidate.run already performs real golden CSim and CSynth.
            # Re-running the same project through Vivado adds cost and can race a
            # repaired candidate, so downstream synthesis/report todos are redundant.
            self._cancel_pending_tools(
                {"vivado.create_project", "vivado.create_vivado_project", "vivado.run_csynth", "vivado.parse_report", "vivado.parse_csynth_report",
                 "verify_candidate.run", "verify.run_csim", "vivado.run_csim"},
                "Candidate verification already produced a current-run real CSynth report; downstream todos are superseded by composite verification.",
                preserve_after_generation=True,
            )
            self._switch_finalization_to_terminal(state, todo.id, self._pending_candidate_work(todo.id))
        if result.specialist_name == "OptimizationSpecialist" and result.metrics:
            state.suggestions = result.metrics.get("suggestions", state.suggestions)
            suggestions_path = self._first_artifact_path(result, "suggestions")
            if suggestions_path:
                state.artifacts["suggestions"] = suggestions_path
        if result.specialist_name == "MemorySpecialist" and result.metrics:
            state.memory_candidates = result.metrics.get("memory_candidates", state.memory_candidates)
            state.promoted_memories = result.metrics.get("promoted_memories", state.promoted_memories)
            for artifact in result.artifacts:
                if artifact.get("type") in {"compressed_context", "memory_candidates", "promoted_memories"}:
                    state.artifacts[artifact["type"]] = artifact["path"]

        if observation["status"] == "completed":
            self.todo_manager.mark_completed(todo.id, todo.outputs or {"status": result.status, "summary": result.summary})
        elif observation["status"] == "completed_with_warning":
            warning = result.warnings[0] if result.warnings else {"message": result.summary}
            self.todo_manager.mark_completed_with_warning(todo.id, todo.outputs or {"status": result.status, "summary": result.summary}, warning)
        elif observation["status"] == "skipped":
            self.todo_manager.mark_skipped(todo.id, result.summary)
        elif observation["status"] == "blocked":
            self.todo_manager.mark_blocked(todo.id, result.summary)
        else:
            error = result.errors[0] if result.errors else {"message": result.summary}
            self.todo_manager.mark_failed(todo.id, error)
        return observation

    def _todo_status_from_specialist(self, status: str) -> str:
        """Implement the internal _todo_status_from_specialist helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            status: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        mapping = {
            "success": "completed",
            "partial_success": "completed_with_warning",
            "skipped": "skipped",
            "blocked": "blocked",
            "failed": "failed",
        }
        return mapping.get(status, "failed")

    def _first_artifact_path(self, result, artifact_type: str) -> str | None:
        """Implement the internal _first_artifact_path helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            result: Value supplied by the caller and validated by the surrounding schema.
            artifact_type: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        for artifact in result.artifacts:
            if artifact.get("type") == artifact_type:
                return artifact.get("path")
        return None

    def reflect(self, state: AgentState, todo: TodoItem, observation: dict) -> AgentState:
        """Execute reflect at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        status = observation.get("status")
        assigned_tool = todo.assigned_tool or ""
        if ((assigned_tool in {"verify_candidate.run", "verify.run_csim", "vivado.run_csynth", "vivado.parse_report", "vivado.parse_csynth_report"}
                or todo.assigned_specialist in {"VerificationSpecialist", "VivadoSpecialist"})
                and status in {"completed", "completed_with_warning"}
                and (state.verification or {}).get("passed") is True
                and (state.report or {}).get("timing", {}).get("met") is True):
            state.telemetry.pop("memory_incident", None)
            self.context.pop("memory_incident", None)
        if status == "completed":
            self._resolve_errors_after_success(state, todo)
        is_hls4ml_support = todo.title == "Check hls4ml support" or assigned_tool in {
            "hls4ml.check_support",
            "hls4ml.check_hls4ml_support",
        }
        is_hls4ml_config_or_convert = todo.title in {"Generate hls4ml config", "Convert with hls4ml"} or assigned_tool in {
            "hls4ml.generate_config",
            "hls4ml.generate_hls4ml_config",
            "hls4ml.convert",
            "hls4ml.convert_with_hls4ml",
        }
        is_graph_rewrite = todo.title == "Try graph rewrite" or assigned_tool == "graph_rewrite.rewrite"
        is_fallback_template = todo.title == "Generate fallback HLS template" or assigned_tool == "fallback.generate_operator_hls"
        if is_hls4ml_support and observation.get("hls4ml_status") == "unsupported":
            if state.task["task_type"] == "operator":
                graph_todo = self.todo_manager.append_item(
                    title="Try graph rewrite",
                    description="Attempt simple graph rewrite rules for unsupported path.",
                    priority=todo.priority + 1,
                    assigned_tool="graph_rewrite.rewrite",
                    dependencies=[todo.id],
                    inputs={"task": state.task},
                )
                fallback_todo = self.todo_manager.append_item(
                    title="Generate fallback HLS template",
                    description="Generate fallback operator HLS template.",
                    priority=graph_todo.priority + 1,
                    assigned_tool="fallback.generate_operator_hls",
                    dependencies=[graph_todo.id],
                    inputs={"task": state.task},
                )
                self._rewire_vivado_chain_after_implementation(state, fallback_todo.id)
                state.todos = self.todo_manager.todo_list.items
            else:
                if state.task.get("original_model_path") or str(state.task.get("model_path", "")).endswith("_gemm_rewritten.onnx"):
                    unsupported_todo = self.todo_manager.append_item(
                        title="Generate unsupported report",
                        description="Write actionable unsupported report after graph rewrite did not make the model hls4ml-compatible.",
                        priority=todo.priority + 1,
                        assigned_tool="report.write_unsupported",
                        dependencies=[todo.id],
                        inputs={"reason": "hls4ml still reports unsupported operators after graph rewrite."},
                    )
                    self._add_dependency_to_title(state, "Write run summary", unsupported_todo.id)
                    self._switch_finalization_to_terminal(state, unsupported_todo.id)
                    self._add_dependency_to_tool(
                        state,
                        {"suggestion.suggest_optimization", "summary.write_summary", "memory.promote_to_long_term"},
                        unsupported_todo.id,
                    )
                    self._cancel_pending_tools(
                        {
                            "hls4ml.generate_config",
                            "hls4ml.generate_hls4ml_config",
                            "hls4ml.convert",
                            "hls4ml.convert_with_hls4ml",
                            "vivado.create_project",
                            "vivado.create_vivado_project",
                            "vivado.run_csynth",
                            "vivado.parse_report",
                            "vivado.parse_csynth_report",
                        },
                        "Graph rewrite did not produce a hls4ml-compatible model; switching to unsupported report.",
                    )
                    self._mark_blocked(state, "Graph rewrite did not produce a hls4ml-compatible model.")
                    if state.report is None:
                        state.report = empty_report("missing")
                else:
                    graph_todo = self.todo_manager.append_item(
                        title="Try graph rewrite",
                        description="Attempt simple graph rewrite rules for unsupported hls4ml model path.",
                        priority=todo.priority + 1,
                        assigned_tool="graph_rewrite.rewrite",
                        dependencies=[todo.id],
                        inputs={"task": state.task},
                    )
                    self._add_dependency_to_tool(state, {"hls4ml.generate_config", "hls4ml.generate_hls4ml_config"}, graph_todo.id)
                    self._add_dependency_to_tool(state, {"hls4ml.convert", "hls4ml.convert_with_hls4ml"}, graph_todo.id)
                    self._add_dependency_to_tool(
                        state,
                        {
                            "vivado.create_project",
                            "vivado.create_vivado_project",
                            "vivado.run_csynth",
                            "vivado.parse_report",
                            "vivado.parse_csynth_report",
                            "suggestion.suggest_optimization",
                            "summary.write_summary",
                            "memory.promote_to_long_term",
                        },
                        graph_todo.id,
                    )
                    self._switch_finalization_to_terminal(state, graph_todo.id)
                state.todos = self.todo_manager.todo_list.items
        elif is_hls4ml_support and observation.get("hls4ml_status") == "partially_supported":
            graph_todo = self.todo_manager.append_item(
                title="Try graph rewrite",
                description="Attempt graph rewrite and folding rules for partial hls4ml support.",
                priority=todo.priority + 1,
                assigned_tool="graph_rewrite.rewrite",
                dependencies=[todo.id],
                inputs={"task": state.task},
            )
            unsupported_todo = self.todo_manager.append_item(
                title="Generate unsupported report",
                description="Write boundary report for partially supported model.",
                priority=graph_todo.priority + 1,
                assigned_tool="report.write_unsupported",
                dependencies=[graph_todo.id],
                inputs={"reason": state.hls4ml_support.get("recommendation") if state.hls4ml_support else "Model is only partially supported by hls4ml."},
            )
            self._add_dependency_to_title(state, "Write run summary", unsupported_todo.id)
            self._switch_finalization_to_terminal(state, unsupported_todo.id)
            self._add_dependency_to_tool(
                state,
                {"suggestion.suggest_optimization", "summary.write_summary", "memory.promote_to_long_term"},
                unsupported_todo.id,
            )
            for item in self.todo_manager.todo_list.items:
                if item.title == "Run Vivado HLS synthesis" and item.status in {"pending", "blocked"}:
                    self.todo_manager.mark_skipped(item.id, "Boundary demo selected: skip full synthesis and emit boundary report.")
            self._mark_blocked(state, "Model is only partially supported by hls4ml.")
            state.todos = self.todo_manager.todo_list.items
        elif is_hls4ml_support and observation.get("hls4ml_status") == "not_recommended":
            recommendation = state.hls4ml_support.get("recommendation") if state.hls4ml_support else "Model is outside MVP scope."
            name = str(state.task.get("name", "")).lower()
            model_path = str(state.task.get("model_path", "")).lower()
            if "resnet18" in name or "resnet18" in model_path:
                reason = (
                    "Full ResNet-18 is outside the recommended scope for this MVP. "
                    f"{recommendation}"
                )
            else:
                reason = recommendation
            unsupported_todo = self.todo_manager.append_item(
                title="Generate unsupported report",
                description="Write unsupported/not-recommended report.",
                priority=todo.priority + 1,
                assigned_tool="report.write_unsupported",
                dependencies=[todo.id],
                inputs={"reason": reason},
            )
            self._add_dependency_to_title(state, "Write run summary", unsupported_todo.id)
            self._switch_finalization_to_terminal(state, unsupported_todo.id)
            self._add_dependency_to_tool(
                state,
                {"suggestion.suggest_optimization", "summary.write_summary", "memory.promote_to_long_term"},
                unsupported_todo.id,
            )
            for item in self.todo_manager.todo_list.items:
                if item.title == "Run Vivado HLS synthesis" and item.status in {"pending", "blocked"}:
                    self.todo_manager.mark_skipped(item.id, "Not recommended boundary demo: skip full synthesis.")
            self._mark_blocked(state, "Model is outside the recommended hls4ml capability envelope.")
            state.todos = self.todo_manager.todo_list.items
        elif is_hls4ml_support and observation.get("hls4ml_status") == "supported" and state.task["task_type"] == "model":
            config_todo = self._ensure_active_todo(
                title="Generate hls4ml config",
                description="Create hls4ml config for the supported model.",
                priority=todo.priority + 1,
                assigned_tool="hls4ml.generate_config",
                dependencies=[todo.id],
                inputs={"task": state.task},
                tool_names={"hls4ml.generate_config", "hls4ml.generate_hls4ml_config"},
            )
            convert_todo = self._ensure_active_todo(
                title="Convert with hls4ml",
                description="Convert model into an HLS project with hls4ml.",
                priority=config_todo.priority + 1,
                assigned_tool="hls4ml.convert",
                dependencies=[config_todo.id],
                inputs={"task": state.task},
                tool_names={"hls4ml.convert", "hls4ml.convert_with_hls4ml"},
            )
            self._add_dependency_to_tool(state, {"vivado.create_project", "vivado.run_csynth"}, convert_todo.id)
            state.todos = self.todo_manager.todo_list.items
        elif is_graph_rewrite:
            rewrite_result = observation.get("observation", {}) or {}
            if rewrite_result.get("status") == "success" and rewrite_result.get("implemented") and rewrite_result.get("rewritten_model_path"):
                state.task["original_model_path"] = state.task.get("original_model_path") or state.task.get("model_path")
                state.task["model_path"] = rewrite_result["rewritten_model_path"]
                state.artifacts["rewritten_model"] = rewrite_result["rewritten_model_path"]
                retry_todo = self.todo_manager.append_item(
                    title="Check hls4ml support",
                    description="Re-check hls4ml support after graph rewrite.",
                    priority=todo.priority + 1,
                    assigned_tool="hls4ml.check_support",
                    dependencies=[todo.id],
                    inputs={"task": state.task},
                )
                config_todo = self._ensure_active_todo(
                    title="Generate hls4ml config",
                    description="Create hls4ml config after graph rewrite.",
                    priority=retry_todo.priority + 1,
                    assigned_tool="hls4ml.generate_config",
                    dependencies=[retry_todo.id],
                    inputs={"task": state.task},
                    tool_names={"hls4ml.generate_config", "hls4ml.generate_hls4ml_config"},
                )
                self._replace_dependencies(config_todo.id, [retry_todo.id])
                convert_todo = self._ensure_active_todo(
                    title="Convert with hls4ml",
                    description="Convert rewritten model into an HLS project.",
                    priority=config_todo.priority + 1,
                    assigned_tool="hls4ml.convert",
                    dependencies=[config_todo.id],
                    inputs={"task": state.task},
                    tool_names={"hls4ml.convert", "hls4ml.convert_with_hls4ml"},
                )
                self._replace_dependencies(convert_todo.id, [config_todo.id])
                vivado_todo = self._ensure_active_todo(
                    title="Run Vivado HLS synthesis",
                    description="Run synthesis on the recovered HLS project.",
                    priority=convert_todo.priority + 1,
                    assigned_tool="vivado.run_csynth",
                    dependencies=[convert_todo.id],
                    inputs={"task": state.task},
                    tool_names={"vivado.create_project", "vivado.run_csynth"},
                )
                self._replace_dependencies(vivado_todo.id, [convert_todo.id])
                parse_todo = self._ensure_active_todo(
                    title="Parse synthesis report",
                    description="Parse synthesis report after recovered Vivado run.",
                    priority=vivado_todo.priority + 1,
                    assigned_tool="vivado.parse_report",
                    dependencies=[vivado_todo.id],
                    inputs={"task": state.task},
                    tool_names={"vivado.parse_report", "vivado.parse_csynth_report"},
                )
                self._replace_dependencies(parse_todo.id, [vivado_todo.id])
                self._switch_finalization_to_terminal(state, parse_todo.id)
                state.todos = self.todo_manager.todo_list.items
            elif state.task["task_type"] == "model":
                reason = (
                    rewrite_result.get("recommendation")
                    or "hls4ml unsupported and no safe automatic graph rewrite was applied."
                )
                unsupported_todo = self._ensure_active_todo(
                    title="Generate unsupported report",
                    description="Write actionable unsupported report after graph rewrite could not safely repair the model.",
                    priority=todo.priority + 1,
                    assigned_tool="report.write_unsupported",
                    dependencies=[todo.id],
                    inputs={"reason": reason},
                    tool_names={"report.write_unsupported"},
                )
                if not isinstance(unsupported_todo.inputs, dict):
                    unsupported_todo.inputs = {}
                unsupported_todo.inputs.setdefault("reason", reason)
                self.todo_manager.save(state.run_id, self.todo_manager.todo_list)
                self._add_dependency_to_title(state, "Write run summary", unsupported_todo.id)
                self._switch_finalization_to_terminal(state, unsupported_todo.id)
                self._add_dependency_to_tool(
                    state,
                    {"suggestion.suggest_optimization", "summary.write_summary", "memory.promote_to_long_term"},
                    unsupported_todo.id,
                )
                for item in self.todo_manager.todo_list.items:
                    if item.title in {"Generate hls4ml config", "Convert with hls4ml", "Run Vivado HLS synthesis", "Parse synthesis report"}:
                        if item.status in {"pending", "blocked"}:
                            self.todo_manager.mark_cancelled(item.id, "No safe graph rewrite was available.")
                self._mark_blocked(state, "No safe graph rewrite was available.")
                if state.report is None:
                    state.report = empty_report("missing")
                state.todos = self.todo_manager.todo_list.items
        elif is_hls4ml_config_or_convert and observation.get("error_type") in {
            "HLS4MLConversionError",
            "HLS4MLNotInstalledError",
        }:
            if state.task.get("original_model_path") or str(state.task.get("model_path", "")).endswith("_gemm_rewritten.onnx"):
                reason = (
                    observation.get("observation", {})
                    .get("errors", [{}])[0]
                    .get("message")
                    or "hls4ml config/conversion failed after graph rewrite."
                )
                unsupported_todo = self._ensure_active_todo(
                    title="Generate unsupported report",
                    description="Write actionable unsupported report after recovered hls4ml path failed.",
                    priority=todo.priority + 1,
                    assigned_tool="report.write_unsupported",
                    dependencies=[todo.id],
                    inputs={"reason": reason},
                    tool_names={"report.write_unsupported"},
                )
                if not isinstance(unsupported_todo.inputs, dict):
                    unsupported_todo.inputs = {}
                unsupported_todo.inputs.setdefault("reason", reason)
                self.todo_manager.save(state.run_id, self.todo_manager.todo_list)
                self._add_dependency_to_title(state, "Write run summary", unsupported_todo.id)
                self._switch_finalization_to_terminal(state, unsupported_todo.id)
                self._add_dependency_to_tool(
                    state,
                    {"suggestion.suggest_optimization", "summary.write_summary", "memory.promote_to_long_term"},
                    unsupported_todo.id,
                )
                for item in self.todo_manager.todo_list.items:
                    if item.status in {"pending", "blocked"} and (
                        (item.assigned_tool or "").startswith("vivado.")
                        or item.assigned_tool
                        in {
                            "hls4ml.generate_config",
                            "hls4ml.generate_hls4ml_config",
                            "hls4ml.convert",
                            "hls4ml.convert_with_hls4ml",
                        }
                    ):
                        self.todo_manager.mark_cancelled(item.id, "Recovered hls4ml path failed; switching to unsupported report.")
                self._mark_blocked(state, "Recovered hls4ml path failed.")
            else:
                graph_todo = self.todo_manager.append_item(
                    title="Try graph rewrite",
                    description="Attempt graph rewrite rules for unsupported hls4ml model patterns.",
                    priority=todo.priority + 1,
                    assigned_tool="graph_rewrite.rewrite",
                    dependencies=[todo.id],
                    inputs={"task": state.task},
                )
                self._add_dependency_to_tool(state, {"hls4ml.generate_config", "hls4ml.generate_hls4ml_config"}, graph_todo.id)
                self._add_dependency_to_tool(state, {"hls4ml.convert", "hls4ml.convert_with_hls4ml"}, graph_todo.id)
                self._add_dependency_to_tool(state, {"vivado.create_project", "vivado.run_csynth", "vivado.parse_report"}, graph_todo.id)
                for item in self.todo_manager.todo_list.items:
                    if item.id == todo.id:
                        continue
                    if item.status in {"pending", "blocked"} and item.assigned_tool in {
                        "hls4ml.generate_config",
                        "hls4ml.generate_hls4ml_config",
                        "hls4ml.convert",
                        "hls4ml.convert_with_hls4ml",
                        "vivado.create_project",
                        "vivado.run_csynth",
                        "vivado.parse_report",
                        "vivado.parse_csynth_report",
                    }:
                        self.todo_manager.mark_cancelled(
                            item.id,
                            "hls4ml conversion path failed; waiting for graph rewrite recovery.",
                        )
            if state.report is None:
                state.report = empty_report("missing")
            state.todos = self.todo_manager.todo_list.items
        elif is_fallback_template and status == "completed_with_warning":
            existing = next(
                (
                    item
                    for item in self.todo_manager.todo_list.items
                    if item.assigned_tool == "llm.generate_candidate" and item.status in {"pending", "blocked", "in_progress", "completed"}
                ),
                None,
            )
            if existing is None:
                llm_todo = self.todo_manager.append_item(
                    title="Generate LLM candidate",
                    description="Fallback template is unavailable; generate a candidate implementation for verification.",
                    priority=todo.priority + 1,
                    assigned_tool="llm.generate_candidate",
                    dependencies=[todo.id],
                    inputs={"task": state.task},
                )
                self._replace_dependencies(llm_todo.id, [todo.id])
            state.todos = self.todo_manager.todo_list.items
        elif todo.title == "Run Vivado HLS synthesis" and observation.get("status") == "blocked" and not state.hls_project_dir:
            existing = next(
                (
                    item
                    for item in self.todo_manager.todo_list.items
                    if item.title == "Generate LLM candidate" and item.status in {"pending", "blocked", "in_progress", "completed"}
                ),
                None,
            )
            if existing is None:
                llm_todo = self.todo_manager.append_item(
                    title="Generate LLM candidate",
                    description="Fallback templates were unavailable; try mock LLM candidate generation.",
                    priority=todo.priority + 1,
                    assigned_tool="llm.generate_candidate",
                    dependencies=todo.dependencies[:],
                    inputs={"task": state.task},
                )
                self.todo_manager.add_dependency(todo.id, llm_todo.id)
            else:
                self.todo_manager.add_dependency(todo.id, existing.id)
            state.todos = self.todo_manager.todo_list.items
        elif self._is_llm_candidate_timing_not_met(state, todo, observation):
            self._append_llm_candidate_repair_chain(
                state,
                todo,
                repair_reason="timing_not_met",
                details={
                    "report": state.report,
                    "timing": (state.report or {}).get("timing") if isinstance(state.report, dict) else None,
                    "summary": "Candidate passed functional verification, but Vivado timing was not met.",
                },
            )
        elif todo.title == "Run Vivado HLS synthesis" and observation.get("error_type") == "VivadoNotFoundError":
            state.status = "partial_success"
        elif self._is_llm_candidate_verification_failure(todo, observation):
            self._append_llm_candidate_verification_repair_chain(state, todo, observation)
        elif self._is_llm_candidate_generation_failure(todo, observation):
            self._append_llm_candidate_generation_retry(state, todo, observation)
        update_status_from_todos(state)
        return state

    def finalize(self, state: AgentState) -> AgentState:
        """Execute finalize at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        owner_review = bool(state.telemetry.get('project_handoff') or any(
            error.get('error_type') == 'ProjectStagnationError' for error in state.errors))
        if owner_review:
            self.context['hooks'].emit('ProjectFinalizationWithoutInference', {
                'run_id': state.run_id, 'reason': 'owner_review_required',
                'skipped': ['suggestions', 'parameter_advice', 'memory_extraction', 'memory_promotion']})
        if not state.report:
            state.report = empty_report("missing")
        state.pipeline_status = compute_pipeline_status(state)
        message_path = self.context["run_dir"] / "agent_messages.jsonl"
        if message_path.exists():
            self.context["artifact_manager"].register_file(message_path, "agent_messages")
            state.artifacts["agent_messages"] = str(message_path)
        report_path = self.context["artifact_manager"].write_json("report.json", state.report, "report_json")
        state.artifacts["report_json"] = str(report_path)
        if state.verification:
            verification_path = self.context["artifact_manager"].write_json(
                "verification.json",
                state.verification,
                "verification",
            )
            state.artifacts["verification"] = str(verification_path)
        state.artifacts["trace"] = str(self.context["run_dir"] / "trace.jsonl")
        self.context["artifact_manager"].write_json("state.json", state.to_dict(), "state")
        if not state.artifacts.get("compressed_context"):
            compressed_result = self._call_tool(state, "memory.compress_run_context", {"run_id": state.run_id})
            state.artifacts["compressed_context"] = compressed_result.get("path")
        compressed_payload = self._compress_outputs(state)
        compressed_logs_path = self.context["artifact_manager"].write_json("compressed_logs.json", compressed_payload, "report_json")
        state.artifacts["compressed_logs"] = str(compressed_logs_path)
        update_status_from_todos(state)
        state.pipeline_status = compute_pipeline_status(state)
        if isinstance(state.memory_candidates, dict):
            state.memory_candidates = [state.memory_candidates]
        if state.memory_candidates and not state.artifacts.get("memory_candidates"):
            candidates_path = self.context["artifact_manager"].write_json(
                "memory/memory_candidates.json",
                {"run_id": state.run_id, "candidates": state.memory_candidates},
                "memory_candidates",
            )
            state.artifacts["memory_candidates"] = str(candidates_path)
        from ..core.memory_access import memory_disabled
        coordinated = self.context.get("project_coordination") is True
        if coordinated:
            from .project_coordinator import ProjectCoordinator
            coordinator = ProjectCoordinator(self, state)
            coordinator.aux_memory('terminal_retention', coordinator.retain_experience)
        if not coordinated and not owner_review and not state.memory_candidates and not memory_disabled(self.context):
            state_path = self._write_memory_ready_state_snapshot(state)
            state.artifacts["state"] = str(state_path)
            candidates_result = self._call_tool(state, "memory.extract_memory_candidates", {"run_id": state.run_id})
            state.memory_candidates = candidates_result.get("candidates", [])
            if candidates_result.get("path"):
                state.artifacts["memory_candidates"] = candidates_result["path"]
        if not coordinated and not owner_review and not state.promoted_memories and not memory_disabled(self.context):
            promote_result = self._call_tool(
                state,
                "memory.promote_to_long_term",
                {"run_id": state.run_id, "candidates": state.memory_candidates},
            )
            state.promoted_memories = promote_result.get("promoted_memories", [])
            if promote_result.get("path"):
                state.artifacts["promoted_memories"] = promote_result["path"]
        if not coordinated and not owner_review and not state.parameter_advice and not memory_disabled(self.context):
            state.parameter_advice = self._call_tool(
                state,
                "parameter_advisor.recommend",
                {"state": state.to_dict()},
            )
        if not coordinated and not owner_review and not state.suggestions:
            suggestion_result = self._call_tool(
                state,
                "suggestion.suggest_optimization",
                {
                    "state": state.to_dict(),
                    "report": state.report,
                    "rag_context": state.rag_context,
                    "objective": state.objective,
                },
            )
            state.suggestions = suggestion_result.get("suggestions", [])
            if suggestion_result.get("path"):
                state.artifacts["suggestions"] = suggestion_result["path"]
        self._verify_rag_claims(state)
        summary_result = self._call_tool(state, "summary.write_summary", {"state": state.to_dict()})
        if summary_result.get("path"):
            state.artifacts["summary"] = summary_result["path"]
        artifact_paths = [
            path
            for path in [
                state.artifacts.get("summary"),
                state.artifacts.get("suggestions"),
                state.artifacts.get("compressed_context"),
                state.artifacts.get("report_json"),
                state.artifacts.get("verification"),
                state.artifacts.get("parameter_advice"),
                state.artifacts.get("compressed_logs"),
                state.artifacts.get("unsupported_report"),
            ]
            if path
        ]
        if artifact_paths and not coordinated and not memory_disabled(self.context):
            self._call_tool(state, "rag.index_artifact", {"run_id": state.run_id, "artifact_paths": artifact_paths})
        update_status_from_todos(state)
        state.pipeline_status = compute_pipeline_status(state)
        self._apply_completion_gate(state)
        self._call_tool(
            state,
            "db.save_experiment",
            {
                "run_id": state.run_id,
                "task_type": state.task["task_type"],
                "name": state.task["name"],
                "objective": state.objective,
                "selected_path": state.selected_path,
                "status": state.status,
            },
        )
        run_budget = self.context.get("run_budget")
        if run_budget is not None:
            budget_path = self.context["artifact_manager"].write_json("run_budget.json", run_budget.to_dict(), "run_budget")
            state.artifacts["run_budget"] = str(budget_path)
        self.todo_manager.save(state.run_id, self.todo_manager.todo_list)
        state.todos = self.todo_manager.todo_list.items
        return state

    def _record_memory_outcome(self, state: AgentState) -> None:
        """Persist terminal failures and link declarations to current verification."""
        from ..core.memory_access import memory_disabled
        if self.context.get("project_coordination"):
            return
        if memory_disabled(self.context):
            self.context["hooks"].emit("MemoryAccessSkipped", {"run_id": state.run_id, "phase": "outcome", "policy": "disabled"})
            return
        if state.status == "interrupted":
            return
        from ..memory.experience import verified_state
        root = self.context["run_dir"]
        self.context["artifact_manager"].write_json("state.json", state.to_dict(), "state")
        manager = self.context["memory_manager"]
        candidates = manager.extract_memory_candidates(state.run_id)
        # A successful MemorySpecialist already stored the card. Terminal errors
        # can bypass that Todo, so retain their observations deterministically.
        known = {item.get("key") for item in state.promoted_memories}
        pending = [item for item in candidates if item.get("key") not in known
                   and (item.get("kind") == "failure" or
                        (item.get("kind") == "experience_card" and not state.promoted_memories))]
        if pending:
            saved = manager.promote_to_long_term(state.run_id, pending, self.context.get("memory_identity"))
            state.promoted_memories.extend(saved.get("promoted_memories", []))
        refs = []
        independent = (state.verification or {}).get("independent_reference") or {}
        if independent.get("path"):
            refs.append(independent)
        receipt = (state.report or {}).get("evidence_receipt") or {}
        if receipt.get("evidence_assessment"):
            refs.append(receipt["evidence_assessment"])
        from ..memory.experience import digest
        injected, declarations, events = set(), [], []
        trace = root / "trace.jsonl"
        if trace.is_file():
            for line in trace.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                events.append(event)
                if event.get("event") == "MemoryInjected" and event.get("stage") == "candidate_generation":
                    path = Path(event.get("artifact_path") or "")
                    if path.is_file() and root.resolve() in path.resolve().parents:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        if digest(payload) == event.get("payload_sha256"):
                            injected.update(str(item["id"]) for item in payload["items"])
                            refs.append({"path": str(path), "payload_sha256": event["payload_sha256"]})
                if event.get("event") == "MemoryUseDeclared":
                    declarations.append({key: event.get(key) for key in ("memory_id", "decision", "candidate_revision", "declaration_only")})
        from ..memory.design_experience import application_outcomes
        verified = verified_state(state.to_dict(), root)
        applications = application_outcomes(root, events, verified=verified)
        self.context["hooks"].emit("MemoryOutcomeRecorded", {"run_id": state.run_id,
            "memory_refs": sorted(injected), "declarations": declarations,
            "verified_current_run": verified, "applications": applications,
            "evidence_refs": refs, "outcome": state.status, "causal_improvement_proven": False,
            "reputation_update": "requires_review"})

    def _verify_rag_claims(self, state: AgentState) -> dict[str, Any]:
        """Implement the internal _verify_rag_claims helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        claims = [
            str(item)
            for item in state.suggestions
            if any(marker in str(item).lower() for marker in ["prior experience", "historical", "retrieved memory"])
        ]
        verification = ClaimEvidenceVerifier().verify(claims, state.rag_context)
        state.rag_evidence_report = {
            **(state.rag_evidence_report or {}),
            "claim_verification": verification,
        }
        if claims and not verification["passed"]:
            unsupported = {item["claim"] for item in verification["checks"] if not item["supported"]}
            state.suggestions = [item for item in state.suggestions if str(item) not in unsupported]
        path = self.context["artifact_manager"].write_json(
            "rag_claim_verification.json", verification, "rag_claim_verification"
        )
        state.artifacts["rag_claim_verification"] = str(path)
        self.context["hooks"].emit(
            "RagClaimsVerified",
            {
                "run_id": state.run_id,
                "claim_count": verification["claim_count"],
                "supported_count": verification["supported_count"],
                "passed": verification["passed"],
            },
        )
        return verification

    def _apply_completion_gate(self, state: AgentState) -> dict[str, Any]:
        """Implement the internal _apply_completion_gate helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        state.evidence_receipts = list(self.context.get("evidence_receipts") or [])
        evidence_path = self.context["artifact_manager"].write_json(
            "tool_evidence.json",
            {"run_id": state.run_id, "receipts": state.evidence_receipts},
            "tool_evidence",
        )
        state.artifacts["tool_evidence"] = str(evidence_path)
        completion = self.completion_gate.apply(state, state.goal_contract, state.evidence_receipts)
        completion_path = self.context["artifact_manager"].write_json(
            "completion_gate.json", completion, "completion_gate"
        )
        state.artifacts["completion_gate"] = str(completion_path)
        self.context["hooks"].emit(
            "CompletionGateEvaluated",
            {
                "run_id": state.run_id,
                "passed": completion["passed"],
                "recommended_status": completion["recommended_status"],
                "stop_reason": completion["stop_reason"],
                "false_success_prevented": completion["false_success_prevented"],
                "evidence_level": completion["evidence_level"],
                "production_ready": completion["production_ready"],
                "missing_required": completion["missing_required"],
            },
        )
        return completion

    def _create_session_checkpoint(self, state: AgentState, reason: str) -> None:
        """Implement the internal _create_session_checkpoint helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            reason: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        session_id = self.context.get("session_id") if self.context else None
        manager = self.context.get("session_manager") if self.context else None
        if not session_id or manager is None:
            return
        state.todos = self.todo_manager.todo_list.items if self.todo_manager and self.todo_manager.todo_list else state.todos
        budget = self.context.get("run_budget") if self.context else None
        runtime_snapshot = {"run_budget": budget.to_dict()} if budget is not None else {}
        checkpoint = manager.create_checkpoint(session_id, state.to_dict(), reason, runtime=runtime_snapshot)
        self.context["hooks"].emit(
            "SessionCheckpointCreated",
            {"run_id": state.run_id, "session_id": session_id, "checkpoint_id": checkpoint["checkpoint_id"], "reason": reason},
        )

    def _interrupt_if_requested(self, state: AgentState) -> bool:
        """Implement the internal _interrupt_if_requested helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        session_id = self.context.get("session_id") if self.context else None
        manager = self.context.get("session_manager") if self.context else None
        token = self.context.get("cancellation_token") if self.context else None
        if not (token and token.cancelled) and not (session_id and manager and manager.pause_requested(session_id)):
            return False
        state.status = "interrupted"
        reason = token.reason if token else manager.get(session_id).get("interrupt_reason") or "User requested interruption"
        close_owned_processes(token)
        for client in getattr(self.agent, "_mcp_clients", []):
            client.close()
        for todo in state.todos:
            error = todo.error or {}
            if todo.status == "in_progress" or error.get("error_type") in {"ApprovalRequiredError", "UserInterruptError"} or "requires explicit session approval" in str(error.get("message", "")):
                todo.status = "pending"
                todo.error = None
                todo.outputs = None
        state.errors = [item for item in state.errors if item.get("error_type") not in {"ApprovalRequiredError", "UserInterruptError"}]
        self._create_session_checkpoint(state, "interrupt_boundary")
        if session_id and manager:
            manager.mark_interrupted(session_id, reason)
        self.context["hooks"].emit(
            "SessionInterrupted",
            {"run_id": state.run_id, "session_id": session_id, "reason": reason},
        )
        return True

    def _stop_run(self, state: AgentState, reason: str) -> None:
        """Preserve resumable state after Ctrl+C and terminate owned tool processes."""
        if self.session_id:
            self.agent.session_manager.request_interrupt(self.session_id, reason)
            self._interrupt_if_requested(state)
        else:
            close_owned_processes((self.context or {}).get("cancellation_token"))
            for client in getattr(self.agent, "_mcp_clients", []):
                client.close()
            state.status = "interrupted"

    def _write_memory_ready_state_snapshot(self, state: AgentState) -> Path:
        """Implement the internal _write_memory_ready_state_snapshot helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        state.todos = self.todo_manager.todo_list.items
        unfinished_non_memory_todos = [
            item
            for item in state.todos
            if item.title != "Promote memories" and item.status in {"pending", "blocked", "in_progress"}
        ]
        if (
            not unfinished_non_memory_todos
            and not state.errors
            and state.report
            and state.report.get("status") == "success"
            and state.report.get("timing", {}).get("met") is not False
            and state.selected_path in {"fallback_template_path", "hls4ml_path", "existing_hls_project_path", "llm_candidate_path"}
        ):
            state.status = "success"
        else:
            update_status_from_todos(state)
        state.pipeline_status = compute_pipeline_status(state)
        return self.context["artifact_manager"].write_json("state.json", state.to_dict(), "state")

    def should_stop(self, state: AgentState) -> bool:
        """Execute should_stop at the runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if state.status == "failed":
            return True
        terminal_todos = [item for item in state.todos if item.status in {"pending", "in_progress", "blocked"}]
        return bool(state.terminal_outcome == "blocked" and not terminal_todos)

    @staticmethod
    def _mark_blocked(state: AgentState, reason: str, details: dict[str, Any] | None = None, *, kind="capability_gate") -> None:
        """Record a capability-gate outcome without fabricating an implementation path."""
        state.selected_path = None
        state.terminal_outcome = "blocked"
        state.terminal_reason = {
            "kind": kind,
            "reason": str(reason),
            "details": details or {},
        }
        if state.status not in {"failed", "interrupted"}:
            state.status = "partial_success" if kind == "capability_gate" else "failed"

    def _max_candidate_repair_attempts(self, state: AgentState) -> int:
        """Return the verification-failure budget before switching to unsupported."""

        candidate_cfg = state.task.get("llm_candidate") if isinstance(state.task.get("llm_candidate"), dict) else {}
        raw_value = state.task.get("max_repair_attempts") or candidate_cfg.get("max_repair_attempts")
        if raw_value is None and self.selected_skill is not None:
            policy = self.selected_skill.failure_policy.get("VerificationFailedError", {})
            if isinstance(policy, dict):
                raw_value = policy.get("max_repair_attempts")
        raw_value = raw_value or os.environ.get("DL_OP_TO_HLS_LLM_MAX_REPAIR_ATTEMPTS") or "2"
        try:
            return max(0, int(raw_value))
        except (TypeError, ValueError):
            return 2

    def _llm_candidate_repair_count(self) -> int:
        """Implement the internal _llm_candidate_repair_count helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Returns:
            The structured value promised by the function signature.
        """
        return sum(
            1
            for item in self.todo_manager.todo_list.items
            if item.assigned_tool in {"llm.generate_candidate", "llm.generate_hls_candidate"}
            and isinstance(item.inputs, dict)
            and bool(item.inputs.get("repair_reason"))
        )

    def _is_llm_candidate_timing_not_met(self, state: AgentState, todo: TodoItem, observation: dict[str, Any]) -> bool:
        """Implement the internal _is_llm_candidate_timing_not_met helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if state.selected_path != "llm_candidate_path":
            return False
        if todo.assigned_tool not in {"vivado.run_csynth", "vivado.parse_report", "vivado.parse_csynth_report",
                                      "verify_candidate.run", "verify.run_csim"}:
            return False
        if observation.get("status") not in {"completed", "completed_with_warning"}:
            return False
        timing = (state.report or {}).get("timing") if isinstance(state.report, dict) else None
        if isinstance(timing, dict) and timing.get("met") is False:
            return True
        error_timing = (todo.error or {}).get("timing") if isinstance(todo.error, dict) else None
        return isinstance(error_timing, dict) and error_timing.get("met") is False

    def _append_llm_candidate_repair_chain(
        self,
        state: AgentState,
        todo: TodoItem,
        *,
        repair_reason: str,
        details: dict[str, Any],
    ) -> None:
        """Implement the internal _append_llm_candidate_repair_chain helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            repair_reason: Value supplied by the caller and validated by the surrounding schema.
            details: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        repair_count = self._llm_candidate_repair_count()
        max_attempts = self._max_candidate_repair_attempts(state)
        repair_evidence = self._prepare_repair_evidence(state, todo.error, {"observation": details}, todo)
        self._cancel_pending_tools(
            {"vivado.parse_report", "vivado.parse_csynth_report"},
            "A timing repair candidate will replace the previous Vivado report.",
        )
        if repair_count >= max_attempts:
            unsupported_todo = self.todo_manager.append_item(
                title="Generate unsupported report",
                description="LLM candidate repair budget exhausted before timing closure.",
                priority=todo.priority + 1,
                assigned_tool="report.write_unsupported",
                dependencies=[todo.id],
                inputs={
                    "reason": (
                        f"LLM candidate did not meet timing after {max_attempts} repair attempt(s). "
                        "Functional verification passed, but the design is not deployment-ready."
                    ),
                    "details": details,
                },
            )
            self._switch_finalization_to_terminal(state, unsupported_todo.id)
            state.status = "partial_success"
            state.todos = self.todo_manager.todo_list.items
            return

        repair_todo = self.todo_manager.append_item(
            title="Repair LLM candidate after timing failure",
            description="Regenerate the candidate with timing-closure guidance from the latest Vivado report.",
            priority=todo.priority + 1,
            assigned_tool="llm.generate_candidate",
            dependencies=[todo.id],
            inputs={
                "task": state.task,
                "repair_attempt": repair_count + 1,
                "repair_reason": repair_reason,
                "last_report": state.report,
                "timing": details.get("timing"),
                "repair_evidence": repair_evidence,
                "instruction": (
                    "The previous candidate passed golden functional verification but failed timing. "
                    "Preserve the same top_function signature and testbench contract, but reduce the critical path. "
                    "Use the bounded Vivado evidence to change one scheduling hypothesis at a time."
                ),
            },
        )
        verify_todo = self.todo_manager.append_item(
            title="Verify repaired LLM candidate",
            description="Run golden csim and csynth verification for the repaired candidate.",
            priority=repair_todo.priority + 1,
            assigned_tool="verify_candidate.run",
            assigned_specialist="VerificationSpecialist",
            dependencies=[repair_todo.id],
            inputs={},
        )
        synth_todo = self.todo_manager.append_item(
            title="Run Vivado synthesis on repaired candidate",
            description="Run Vivado HLS after repaired candidate verification.",
            priority=verify_todo.priority + 1,
            assigned_tool="vivado.run_csynth",
            assigned_specialist="VivadoSpecialist",
            dependencies=[verify_todo.id],
            inputs={"task": state.task},
        )
        parse_todo = self.todo_manager.append_item(
            title="Parse repaired synthesis report",
            description="Parse Vivado HLS report for the repaired candidate.",
            priority=synth_todo.priority + 1,
            assigned_tool="vivado.parse_report",
            assigned_specialist="VivadoSpecialist",
            dependencies=[synth_todo.id],
            inputs={"task": state.task},
        )
        self._switch_finalization_to_terminal(state, parse_todo.id)
        state.status = "partial_success"
        state.todos = self.todo_manager.todo_list.items

    def _is_llm_candidate_generation_failure(self, todo: TodoItem, observation: dict[str, Any]) -> bool:
        """Implement the internal _is_llm_candidate_generation_failure helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if todo.assigned_tool not in {"llm.generate_candidate", "llm.generate_hls_candidate"}:
            return False
        if observation.get("status") == "failed":
            return True
        observed = observation.get("observation") if isinstance(observation.get("observation"), dict) else {}
        return observed.get("status") == "failed"

    def _is_llm_candidate_verification_failure(self, todo: TodoItem, observation: dict[str, Any]) -> bool:
        """Implement the internal _is_llm_candidate_verification_failure helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if todo.assigned_tool not in {"verify_candidate.run", "verify.run_csim", "verify.compare_reference"}:
            return False
        if observation.get("error_type") in {"VerificationFailedError", "VivadoSynthesisError"}:
            return True
        observed = observation.get("observation") if isinstance(observation.get("observation"), dict) else {}
        error = observed.get("error") if isinstance(observed.get("error"), dict) else {}
        return error.get("error_type") in {"VerificationFailedError", "VivadoSynthesisError"}

    def _append_llm_candidate_verification_repair_chain(
        self,
        state: AgentState,
        todo: TodoItem,
        observation: dict[str, Any],
    ) -> None:
        """Implement the internal _append_llm_candidate_verification_repair_chain helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        observed = observation.get("observation") if isinstance(observation.get("observation"), dict) else {}
        error = observed.get("error") or observation.get("error") or todo.error or {}
        repair_evidence = self._prepare_repair_evidence(state, error, observation, todo)
        repair_count = self._llm_candidate_repair_count()
        max_attempts = self._max_candidate_repair_attempts(state)
        self._cancel_pending_tools(
            {"vivado.run_csynth", "vivado.parse_report", "vivado.parse_csynth_report"},
            "Verification failed; a repaired LLM candidate must be generated before synthesis.",
        )
        if repair_count >= max_attempts:
            unsupported_todo = self.todo_manager.append_item(
                title="Generate unsupported report",
                description="LLM candidate verification repair budget exhausted.",
                priority=todo.priority + 1,
                assigned_tool="report.write_unsupported",
                dependencies=[],
                inputs={
                    "reason": f"LLM candidate failed verification after {max_attempts} repair attempt(s).",
                    "error": error,
                    "repair_evidence": repair_evidence,
                },
            )
            self._switch_finalization_to_terminal(state, unsupported_todo.id)
            state.status = "partial_success"
            state.todos = self.todo_manager.todo_list.items
            return

        self.todo_manager.mark_completed_with_warning(
            todo.id,
            todo.outputs or observed or {"status": "failed"},
            {
                "message": "LLM candidate verification failed but a repair generation was scheduled.",
                "original_error": error,
            },
        )
        self._remove_recovered_error(state, error)
        repair_todo = self.todo_manager.append_item(
            title="Repair LLM candidate after verification failure",
            description="Regenerate candidate using verification failure details.",
            priority=todo.priority + 1,
            assigned_tool="llm.generate_candidate",
            dependencies=[],
            inputs={
                "task": state.task,
                "repair_attempt": repair_count + 1,
                "repair_reason": "verification_failed",
                "last_error": error,
                "repair_evidence": repair_evidence,
                "instruction": (
                    "The previous candidate failed golden verification or csim. "
                    "Regenerate the same top_function contract and fix the design/testbench mismatch. "
                    "For fixed-point math, compute golden values with matching fixed-point accumulation or an explicitly justified tolerance. "
                    "Use the bounded raw tool evidence to identify the failing stage. Preserve operator semantics, "
                    "change one evidenced scheduling or source hypothesis at a time, and do not claim verification."
                ),
            },
        )
        verify_todo = self.todo_manager.append_item(
            title="Verify repaired LLM candidate",
            description="Verify repaired candidate through golden csim/csynth.",
            priority=repair_todo.priority + 1,
            assigned_tool="verify_candidate.run",
            assigned_specialist="VerificationSpecialist",
            dependencies=[repair_todo.id],
            inputs={},
        )
        synth_todo = self.todo_manager.append_item(
            title="Run Vivado synthesis on repaired candidate",
            description="Run Vivado HLS after repaired candidate verification.",
            priority=verify_todo.priority + 1,
            assigned_tool="vivado.run_csynth",
            assigned_specialist="VivadoSpecialist",
            dependencies=[verify_todo.id],
            inputs={"task": state.task},
        )
        parse_todo = self.todo_manager.append_item(
            title="Parse repaired synthesis report",
            description="Parse Vivado HLS report for the repaired candidate.",
            priority=synth_todo.priority + 1,
            assigned_tool="vivado.parse_report",
            assigned_specialist="VivadoSpecialist",
            dependencies=[synth_todo.id],
            inputs={"task": state.task},
        )
        self._switch_finalization_to_terminal(state, parse_todo.id)
        state.status = "partial_success"
        state.todos = self.todo_manager.todo_list.items

    def _prepare_repair_evidence(
        self,
        state: AgentState,
        error: dict[str, Any] | None,
        observation: dict[str, Any],
        todo: TodoItem,
    ) -> dict[str, Any]:
        """Escalate from compressed failure metadata to bounded raw tool evidence."""

        details = error.get("details") if isinstance(error, dict) else {}
        evidence = details.get("repair_evidence") if isinstance(details, dict) else None
        if not isinstance(evidence, dict) or evidence.get("status") != "available":
            evidence = collect_repair_evidence(error or {}, observation, todo.outputs or {})
        evidence = dict(evidence)
        from ..memory.experience import file_digest
        timing = (state.report or {}).get("timing") or {}
        if timing.get("met") is False and (state.verification or {}).get("passed") is True:
            evidence.update(status="available", diagnosis="timing_constraint_violation", phase="csynth",
                timing_met=False, repair_hint="Functional verification passed, but the measured timing target failed. Inspect the critical arithmetic/schedule path and revalidate timing after a bounded implementation change.",
                measured_timing=dict(timing))
            assessment = ((state.report or {}).get("evidence_receipt") or {}).get("evidence_assessment") or {}
            source = Path(assessment.get("artifact_path") or "")
            if source.is_file() and file_digest(source) == assessment.get("sha256"):
                saved = self.context["artifact_manager"].write_text(
                    f"repair/csynth_{assessment['sha256']}.rpt", source.read_text(encoding="utf-8", errors="replace"), "repair_report_snapshot")
                evidence["report_evidence"] = {"path": str(saved), "sha256": file_digest(saved)}
        evidence_path = self.context["artifact_manager"].write_json(
            f"repair/repair_evidence_{todo.id}.json", evidence, "repair_evidence"
        )
        state.artifacts["repair_evidence"] = str(evidence_path)
        if isinstance(error, dict):
            error.setdefault("details", {})["repair_evidence"] = evidence
        failure = {"error_type": (error or {}).get("error_type", "VerificationError"),
                   "tool": todo.assigned_tool, "message": (error or {}).get("error_message") or (error or {}).get("message", ""),
                   "diagnosis": evidence.get("diagnosis"), "diagnostic_lines": evidence.get("matched_lines", [])}
        failure.update({key: evidence[key] for key in ("phase", "bottleneck", "timing_met") if key in evidence})
        failure["evidence_ref"] = {"path": str(evidence_path), "sha256": file_digest(evidence_path)}
        self.context["memory_incident"] = dict(failure)
        state.telemetry["memory_incident"] = dict(failure)
        self.context["hooks"].emit("FailureObservationRecorded", {"run_id": state.run_id,
            "todo_id": todo.id, "tool": todo.assigned_tool, **failure,
            "evidence_ref": {"path": str(evidence_path), "sha256": file_digest(evidence_path)},
            "evidence_refs": [str(evidence_path)]})
        from ..core.memory_access import memory_disabled
        if memory_disabled(self.context):
            self.context["hooks"].emit("MemoryAccessSkipped", {"run_id": state.run_id, "phase": "repair", "policy": "disabled"})
            return {**evidence, "artifact_path": str(evidence_path)}
        recalled = self._call_tool(state, "memory.retrieve_context", {"task": state.task, "failure": failure, "defer_packing": True})
        from ..memory.context import select_context
        extra = []
        pinned = state.release_manifest.get("evolution_snapshot")
        evolution = getattr(self.agent, "evolution_manager", None)
        if pinned and evolution is not None:
            if file_digest(pinned["path"]) != pinned["sha256"]:
                raise ValueError("Pinned procedure candidate changed during the run")
            candidate = _load_json(pinned["path"])
            extra = evolution.guidance(state.task, candidate, failure=failure,
                experimental=state.release_manifest.get("evolution_admission") != "released", defer_packing=True)
            versions = sorted({item["source"] for item in extra + self.context.get("evolution_guidance", [])})
            state.release_manifest["evolution"] = versions
            self.context["release_manifest"] = dict(state.release_manifest)
            self.context["evolution_guidance"] = extra
            self.context["hooks"].emit("EvolutionGuidanceSelected", {"run_id": state.run_id, "phase": "failure",
                "versions": versions, "rule_count": len(extra), "selection": evolution.last_selection,
                "evidence_refs": [pinned["path"], str(evidence_path)]})
        combined, selection = select_context(state.task, state.rag_context + recalled.get("results", []) + extra, None, failure)
        state.rag_context = combined
        self.context["memory_context"] = list(combined)
        self.context["hooks"].emit("MemoryRetrieved", {"run_id": state.run_id, "phase": "failure",
            "todo_id": todo.id, "memory_refs": [item["id"] for item in combined], "selection": selection,
            "evidence_refs": [str(evidence_path)]})
        return {**evidence, "artifact_path": str(evidence_path)}

    def _append_llm_candidate_generation_retry(
        self,
        state: AgentState,
        todo: TodoItem,
        observation: dict[str, Any],
    ) -> None:
        """Implement the internal _append_llm_candidate_generation_retry helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        observed = observation.get("observation") if isinstance(observation.get("observation"), dict) else {}
        error = observed.get("error") or observation.get("error") or todo.error or {}
        repair_count = self._llm_candidate_repair_count()
        max_attempts = self._max_candidate_repair_attempts(state)
        if repair_count >= max_attempts:
            unsupported_todo = self.todo_manager.append_item(
                title="Generate unsupported report",
                description="LLM candidate generation repair budget exhausted.",
                priority=todo.priority + 1,
                assigned_tool="report.write_unsupported",
                dependencies=[],
                inputs={
                    "reason": "LLM candidate generation failed after repair attempts and no verified implementation is available.",
                    "error": error,
                },
            )
            self._switch_finalization_to_terminal(state, unsupported_todo.id)
            self._cancel_pending_tools(
                {"verify_candidate.run", "vivado.run_csynth", "vivado.parse_report", "vivado.parse_csynth_report"},
                "No valid HLS candidate was available after the repair budget was exhausted.",
            )
            self._mark_blocked(state, "LLM candidate generation repair budget was exhausted.")
            if state.report is None:
                state.report = empty_report("missing")
            state.status = "partial_success"
            state.todos = self.todo_manager.todo_list.items
            return

        self.todo_manager.mark_completed_with_warning(
            todo.id,
            todo.outputs or observed or {"status": "failed"},
            {
                "message": "LLM candidate generation failed but a repair generation was scheduled.",
                "original_error": error,
            },
        )
        self._remove_recovered_error(state, error)
        retry_todo = self.todo_manager.append_item(
            title="Repair LLM candidate generation",
            description="Regenerate a candidate after guard or sandbox rejection.",
            priority=todo.priority + 1,
            assigned_tool="llm.generate_candidate",
            dependencies=list(todo.dependencies or []),
            inputs={
                "task": state.task,
                "repair_attempt": repair_count + 1,
                "repair_reason": "candidate_generation_failed",
                "last_error": error,
                "instruction": (
                    "The previous LLM candidate was rejected before verification. "
                    "Regenerate strict JSON with candidate_name, complete file contents, paths under candidate/, "
                    "and avoid any sandbox-prohibited APIs or includes."
                ),
            },
        )
        for item in self.todo_manager.todo_list.items:
            if item.assigned_tool in {"verify_candidate.run", "verify.run_csim"} and item.status in {"pending", "blocked"}:
                self._replace_dependencies(item.id, [retry_todo.id])
        state.status = "partial_success"
        state.todos = self.todo_manager.todo_list.items

    def _remove_recovered_error(self, state: AgentState, error: dict[str, Any]) -> None:
        """Implement the internal _remove_recovered_error helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            error: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if not error:
            return
        error_type = error.get("error_type")
        message = error.get("message")
        source = error.get("source")
        state.errors = [
            item
            for item in state.errors
            if not (
                item.get("error_type") == error_type
                and item.get("message") == message
                and item.get("source") == source
            )
        ]

    def _resolve_errors_after_success(self, state: AgentState, todo: TodoItem) -> None:
        """Implement the internal _resolve_errors_after_success helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        from ..core.errors import mark_errors_resolved

        tool_name = todo.assigned_tool or ""
        error_types: set[str] = set()
        eligible_errors = state.errors
        if tool_name == "project.accept":
            from ..core.project_workspace import project_service
            proof = project_service(self.context).accept()
            recorded = (state.verification or {}).get("project_contract_evidence", {})
            if not proof.get("passed") or not recorded.get("passed") or proof.get("revision") != recorded.get("revision"):
                return
            from ..core.incidents import resolve_incidents
            for incident_error in resolve_incidents(state, todo, proof, recorded):
                self.context['hooks'].emit('IncidentResolved', {'run_id':state.run_id,
                    'todo_id':todo.id, 'incident':incident_error['incident']})
            error_types = {"ProjectOptimizationError", "VerificationFailedError"}
            eligible_errors = [e for e in state.errors if e.get("source") in {"project.optimize", "project.accept"}]
        elif tool_name in {"verify_candidate.run", "verify.run_csim", "verify.compare_reference"}:
            error_types = {"VerificationFailedError", "VivadoSynthesisError"}
        elif tool_name in {"vivado.run_csim", "vivado.run_csynth", "vivado.parse_report", "vivado.parse_csynth_report"}:
            error_types = {"VivadoSynthesisError", "ReportMissingError", "ReportParseError"}
        elif tool_name in {"llm.generate_candidate", "llm.generate_hls_candidate"}:
            error_types = {"LLMGenerationError"}
        if not error_types:
            return
        resolved = mark_errors_resolved(
            eligible_errors,
            error_types=error_types,
            resolved_by_todo_id=todo.id,
            resolution=f"Recovered by successful {tool_name} execution.",
        )
        for item in resolved:
            self.context["hooks"].emit(
                "ErrorResolved",
                {
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "tool": tool_name,
                    "error_type": item.get("error_type"),
                    "original_source": item.get("source"),
                },
            )

    def _call_tool(self, state: AgentState, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Implement the internal _call_tool helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            tool_name: Value supplied by the caller and validated by the surrounding schema.
            arguments: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        return self.executor.call_and_record(state, tool_name, arguments)

    def _reason_for_todo(self, state: AgentState, todo: TodoItem) -> str:
        """Implement the internal _reason_for_todo helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        return f"Need to execute '{todo.title}' for task {state.task.get('name')} with current path {state.selected_path or 'unselected'}."

    def _execute_todo_actions(self, state: AgentState, todo: TodoItem) -> dict[str, Any]:
        """Implement the internal _execute_todo_actions helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if todo.title == "Validate task schema" or todo.assigned_tool == "task.validate_schema":
            result = self._call_tool(state, "task.validate_schema", {"task": state.task})
            self.todo_manager.mark_completed(todo.id, result)
            return {"status": "completed", "action": {"tool": "task.validate_schema"}, "observation": result}

        if todo.title == "Inspect model structure" or todo.assigned_tool == "hls4ml.inspect_model":
            result = self._call_tool(
                state,
                "hls4ml.inspect_model",
                {"model_path": state.task["model_path"], "frontend": state.task.get("frontend", "onnx")},
            )
            if result.get("status") == "success":
                self.todo_manager.mark_completed(todo.id, result)
                return {"status": "completed", "action": {"tool": "hls4ml.inspect_model"}, "observation": result}
            self.todo_manager.mark_failed(todo.id, result.get("error", {}))
            state.errors.append(result.get("error", {}))
            return {"status": "failed", "action": {"tool": "hls4ml.inspect_model"}, "observation": result}

        if todo.title == "Check hls4ml support" or todo.assigned_tool == "hls4ml.check_support":
            result = self._call_tool(state, "hls4ml.check_support", {"task": state.task})
            state.hls4ml_support = result
            if result.get("status") == "supported":
                self.todo_manager.mark_completed(todo.id, result)
                return {"status": "completed", "hls4ml_status": "supported", "action": {"tool": "hls4ml.check_support"}, "observation": result}
            self.todo_manager.mark_completed_with_warning(todo.id, result, {"message": result.get("recommendation")})
            return {"status": "completed_with_warning", "hls4ml_status": "unsupported", "action": {"tool": "hls4ml.check_support"}, "observation": result}

        if todo.title == "Try graph rewrite" or todo.assigned_tool == "graph_rewrite.rewrite":
            result = self._call_tool(state, "graph_rewrite.rewrite", {"task": state.task})
            if result.get("status") == "success" and result.get("implemented") and result.get("rewritten_model_path"):
                state.task["original_model_path"] = state.task.get("original_model_path") or state.task.get("model_path")
                state.task["model_path"] = result["rewritten_model_path"]
                state.artifacts["rewritten_model"] = result["rewritten_model_path"]
            self.todo_manager.mark_completed(todo.id, result)
            return {"status": "completed", "action": {"tool": "graph_rewrite.rewrite"}, "observation": result}

        if todo.title == "Generate hls4ml config" or todo.assigned_tool == "hls4ml.generate_config":
            hls4ml_args = {
                "model_path": state.task["model_path"],
                "frontend": state.task.get("frontend", "onnx"),
                "backend": state.task.get("target", {}).get("backend", "Vivado"),
                "part": state.task.get("target", {}).get("part", "xc7z020clg400-1"),
                "clock_period": state.task.get("target", {}).get("clock_period", 5),
                "precision": state.task.get("hls4ml", {}).get("precision", "fixed<16,6>"),
                "reuse_factor": state.task.get("hls4ml", {}).get("reuse_factor", 1),
                "strategy": state.task.get("hls4ml", {}).get("strategy", "Latency"),
                "output_dir": str(self.context["artifact_manager"].run_dir),
            }
            io_type = state.task.get("hls4ml", {}).get("io_type") or state.task.get("hls4ml", {}).get("IOType")
            if io_type:
                hls4ml_args["io_type"] = io_type
            accumulator_precision = (
                state.task.get("hls4ml", {}).get("accumulator_precision")
                or state.task.get("hls4ml", {}).get("accum_precision")
            )
            if accumulator_precision:
                hls4ml_args["accumulator_precision"] = accumulator_precision
            layer_overrides = (
                state.task.get("hls4ml", {}).get("layer_overrides")
                or state.task.get("hls4ml", {}).get("LayerName")
                or {}
            )
            if layer_overrides:
                hls4ml_args["layer_overrides"] = layer_overrides
            model_overrides = (
                state.task.get("hls4ml", {}).get("model_overrides")
                or state.task.get("hls4ml", {}).get("Model")
                or {}
            )
            if model_overrides:
                hls4ml_args["model_overrides"] = model_overrides
            result = self._call_tool(
                state,
                "hls4ml.generate_config",
                hls4ml_args,
            )
            state.hls4ml_config_path = result.get("config_path")
            if result.get("status") == "success":
                if state.hls4ml_config_path:
                    self.context["artifact_manager"].register_file(state.hls4ml_config_path, "hls4ml_config")
                self.todo_manager.mark_completed(todo.id, result)
                return {"status": "completed", "action": {"tool": "hls4ml.generate_config"}, "observation": result}
            self.todo_manager.mark_failed(todo.id, result.get("error", {}))
            state.errors.append(result.get("error", {}))
            return {"status": "failed", "action": {"tool": "hls4ml.generate_config"}, "observation": result}

        if todo.title == "Convert with hls4ml" or todo.assigned_tool == "hls4ml.convert":
            result = self._call_tool(
                state,
                "hls4ml.convert",
                {
                    "model_path": state.task["model_path"],
                    "frontend": state.task.get("frontend", "onnx"),
                    "config_path": state.hls4ml_config_path,
                    "output_dir": str(self.context["artifact_manager"].run_dir / "hls_project"),
                },
            )
            if result.get("status") == "success":
                state.selected_path = "hls4ml_path"
                state.hls_project_dir = result.get("hls_project_dir")
                self.todo_manager.mark_completed(todo.id, result)
                return {"status": "completed", "action": {"tool": "hls4ml.convert"}, "observation": result}
            self.todo_manager.mark_failed(todo.id, result.get("error", {}))
            state.errors.append(result.get("error", {}))
            return {"status": "failed", "action": {"tool": "hls4ml.convert"}, "observation": result}

        if todo.title == "Generate fallback HLS template" or todo.assigned_tool == "fallback.generate_operator_hls":
            generated_dir = self.context["artifact_manager"].run_dir / "generated"
            result = self._call_tool(state, "fallback.generate_operator_hls", {"task": state.task, "output_dir": str(generated_dir)})
            if result.get("status") == "success":
                state.selected_path = "fallback_template_path"
                state.hls_project_dir = str(generated_dir)
                self._call_tool(
                    state,
                    "db.save_implementation",
                    {
                        "run_id": state.run_id,
                        "operator_id": None,
                        "source": "fallback_template",
                        "status": "generated",
                        "hls_project_dir": state.hls_project_dir,
                        "hls_file_path": next((str(path) for path in Path(state.hls_project_dir).glob("*.cpp") if path.name != "testbench.cpp"), None),
                        "testbench_path": next((str(path) for path in Path(state.hls_project_dir).glob("testbench.cpp")), None),
                        "tcl_path": next((str(path) for path in Path(state.hls_project_dir).glob("*.tcl")), None),
                        "notes": "Generated from fallback template.",
                    },
                )
                self.todo_manager.mark_completed(todo.id, result)
                return {"status": "completed", "action": {"tool": "fallback.generate_operator_hls"}, "observation": result}
            self.todo_manager.mark_completed_with_warning(todo.id, result, result.get("error", {}))
            return {"status": "completed_with_warning", "action": {"tool": "fallback.generate_operator_hls"}, "observation": result}

        if todo.title == "Generate LLM candidate" or todo.assigned_tool in {"llm.generate_candidate", "llm.generate_hls_candidate"}:
            candidate_dir = self.context["artifact_manager"].run_dir / "candidate"
            op_spec = dict(state.task)
            if todo.inputs:
                op_spec["candidate_generation_context"] = {
                    "repair_attempt": todo.inputs.get("repair_attempt", 0),
                    "repair_reason": todo.inputs.get("repair_reason"),
                    "last_error": todo.inputs.get("last_error"),
                    "repair_evidence": self.context_builder._todo_inputs(state, todo).get("repair_evidence"),
                    "recent_errors": state.errors,
                    "previous_candidate_dir": state.hls_project_dir,
                    "last_report": self.context_builder._report_view(todo.inputs.get("last_report")),
                    "timing": todo.inputs.get("timing"),
                    "instruction": todo.inputs.get(
                        "instruction",
                        "Regenerate a complete candidate if prior verification failed; preserve the same top_function contract.",
                    ),
                }
            result = self._call_tool(
                state,
                "llm.generate_candidate",
                {"op_spec": op_spec, "rag_context": state.rag_context, "output_dir": str(candidate_dir)},
            )
            if result.get("status") == "candidate_generated":
                state.verification = None
                state.report = None
                state.selected_path = "llm_candidate_path"
                state.hls_project_dir = str(candidate_dir)
                self.todo_manager.mark_completed(todo.id, result)
                verify_todo = self._first_active_tool({"verify_candidate.run", "verify.run_csim"})
                if verify_todo is not None:
                    verify_todo.inputs = {**(verify_todo.inputs or {}), "candidate_dir": str(candidate_dir)}
                    self._replace_dependencies(verify_todo.id, [todo.id])
                else:
                    verify_todo = self.todo_manager.append_item(
                        title="Verify LLM candidate",
                        description="Verify candidate with csim/csynth flow.",
                        priority=todo.priority + 1,
                        assigned_tool="verify_candidate.run",
                        dependencies=[todo.id],
                        inputs={"candidate_dir": str(candidate_dir)},
                    )
                self._rewire_vivado_chain_after_implementation(state, verify_todo.id)
                self._candidate_generation_completed(state, todo)
                state.todos = self.todo_manager.todo_list.items
                return {"status": "completed", "action": {"tool": "llm.generate_candidate"}, "observation": result}
            self.todo_manager.mark_failed(todo.id, result.get("error", {}))
            state.errors.append(result.get("error", {}))
            return {"status": "failed", "action": {"tool": "llm.generate_candidate"}, "observation": result}

        if todo.title == "Verify LLM candidate" or todo.assigned_tool == "verify_candidate.run":
            report_dir = self.context["artifact_manager"].run_dir / "reports"
            result = self._call_tool(
                state,
                "verify_candidate.run",
                {
                    "candidate_dir": state.hls_project_dir,
                    "report_dir": str(report_dir),
                    "force_fail": bool(state.task.get("force_fail")),
                    "top_function": state.task.get("top_function") or state.task.get("name"),
                    "part": state.task.get("target", {}).get("part", "xc7z020clg400-1"),
                    "clock_period": state.task.get("target", {}).get("clock_period", 5),
                    "candidate_contract": state.task.get("candidate_contract", {}),
                },
            )
            if result.get("status") == "verified":
                report_path = result.get("csynth", {}).get("report_path")
                if report_path:
                    state.report = self._call_tool(state, "vivado.parse_report", {"report_path": report_path})
                self.todo_manager.mark_completed(todo.id, result)
                return {"status": "completed", "action": {"tool": "verify_candidate.run"}, "observation": result}
            self.todo_manager.mark_completed_with_warning(todo.id, result, result.get("error", {}))
            state.errors.append(result.get("error", {}))
            return {"status": "completed_with_warning", "error_type": result.get("error", {}).get("error_type"), "action": {"tool": "verify_candidate.run"}, "observation": result}

        if todo.title == "Prepare existing HLS project" or todo.assigned_tool == "task.prepare_existing_project":
            state.selected_path = "existing_hls_project_path"
            state.hls_project_dir = state.task["hls_project_dir"]
            self._call_tool(
                state,
                "db.save_implementation",
                {
                    "run_id": state.run_id,
                    "operator_id": None,
                    "source": "existing_hls_project",
                    "status": "generated",
                    "hls_project_dir": state.hls_project_dir,
                    "hls_file_path": next((str(path) for path in Path(state.hls_project_dir).glob("*.cpp") if path.name != "testbench.cpp"), None),
                    "testbench_path": next((str(path) for path in Path(state.hls_project_dir).glob("testbench.cpp")), None),
                    "tcl_path": next((str(path) for path in Path(state.hls_project_dir).glob("*.tcl")), None),
                    "notes": "Using existing HLS project.",
                },
            )
            result = {"status": "success", "hls_project_dir": state.hls_project_dir}
            self.todo_manager.mark_completed(todo.id, result)
            return {"status": "completed", "action": {"tool": "task.prepare_existing_project"}, "observation": result}

        if todo.title == "Run Vivado HLS synthesis" or todo.assigned_tool == "vivado.run_csynth":
            if not state.hls_project_dir and state.task["task_type"] == "operator":
                llm_todo = self.todo_manager.append_item(
                    title="Generate LLM candidate",
                    description="Fallback templates were unavailable; try mock LLM candidate generation.",
                    priority=todo.priority - 1 if todo.priority > 1 else 1,
                    assigned_tool="llm.generate_candidate",
                    dependencies=todo.dependencies[:],
                    inputs={"task": state.task},
                )
                self.todo_manager.add_dependency(todo.id, llm_todo.id)
                self.todo_manager.mark_blocked(todo.id, "Waiting for a generated HLS implementation path.")
                state.todos = self.todo_manager.todo_list.items
                return {"status": "blocked", "action": {"tool": None}, "observation": {"status": "blocked"}}
            if not state.hls_project_dir:
                self.todo_manager.mark_skipped(todo.id, "No HLS project directory was available.")
                return {"status": "skipped", "action": {"tool": None}, "observation": {"status": "skipped"}}
            create_result = self._call_tool(
                state,
                "vivado.create_project",
                {
                    "hls_project_dir": state.hls_project_dir,
                    "top_function": state.task.get("top_function") or state.task.get("name"),
                    "part": state.task.get("target", {}).get("part", "xc7z020clg400-1"),
                    "clock_period": state.task.get("target", {}).get("clock_period", 5),
                    "work_dir": str(self.context["artifact_manager"].run_dir / "vivado_hls"),
                },
            )
            if create_result.get("status") != "success":
                self.todo_manager.mark_failed(todo.id, create_result.get("error", {}))
                state.errors.append(create_result.get("error", {}))
                return {"status": "failed", "action": {"tool": "vivado.create_project"}, "observation": create_result}
            state.vivado_work_dir = create_result.get("work_dir")
            tcl_path = create_result.get("tcl_path")
            csynth_result = self._call_tool(
                state,
                "vivado.run_csynth",
                {"work_dir": state.vivado_work_dir, "tcl_path": tcl_path, "top_function": create_result.get("top_function")},
            )
            if csynth_result.get("verification"):
                state.verification = csynth_result["verification"]
            if csynth_result.get("status") == "success":
                if state.verification and state.verification.get("passed") is False:
                    error = build_error(
                        "VerificationFailedError",
                        "Vivado C simulation functional verification failed.",
                        recoverable=True,
                        source="vivado.run_csynth",
                        suggested_action="Inspect reference/output mismatch before trusting synthesis metrics.",
                        details={"verification": state.verification},
                    ).to_dict()
                    state.errors.append(error)
                    self.todo_manager.mark_failed(todo.id, error)
                    return {"status": "failed", "action": {"tool": "vivado.run_csynth"}, "observation": csynth_result}
                report_path = csynth_result.get("report_path")
                if report_path and Path(report_path).exists():
                    self.context["artifact_manager"].register_file(report_path, "vivado_report")
                    state.report = self._call_tool(state, "vivado.parse_report", {"report_path": report_path})
                    self._call_tool(
                        state,
                        "db.save_synthesis_run",
                        {
                            "run_id": state.run_id,
                            "implementation_id": None,
                            "tool": "vivado_hls",
                            "tool_version": "mock" if "solution1" in report_path else "unknown",
                            "part": state.task.get("target", {}).get("part"),
                            "clock_period": state.task.get("target", {}).get("clock_period"),
                            "latency_min": state.report.get("latency", {}).get("min_cycles"),
                            "latency_max": state.report.get("latency", {}).get("max_cycles"),
                            "ii_min": state.report.get("interval", {}).get("min_ii"),
                            "ii_max": state.report.get("interval", {}).get("max_ii"),
                            "dsp": state.report.get("resources", {}).get("dsp"),
                            "bram": state.report.get("resources", {}).get("bram"),
                            "lut": state.report.get("resources", {}).get("lut"),
                            "ff": state.report.get("resources", {}).get("ff"),
                            "timing_met": 1 if state.report.get("timing", {}).get("met") else 0 if state.report.get("timing", {}).get("met") is False else None,
                            "report_path": report_path,
                        },
                    )
                self.todo_manager.mark_completed(todo.id, csynth_result)
                return {
                    "status": "completed",
                    "action": {"tool": "vivado.run_csynth", "args_hash": csynth_result.get("log_path")},
                    "observation": csynth_result,
                }
            error = csynth_result.get("error", {})
            if error.get("error_type") == "VivadoNotFoundError":
                state.errors.append(error)
                self._call_tool(
                    state,
                    "db.save_failure",
                    {
                        "run_id": state.run_id,
                        "implementation_id": None,
                        "error_type": error.get("error_type"),
                        "error_message": error.get("message"),
                        "log_summary": error.get("message"),
                        "suggested_fix": error.get("suggested_action"),
                    },
                )
                state.report = empty_report("skipped")
                self.todo_manager.mark_skipped(todo.id, error.get("message", "Vivado synthesis skipped."))
                return {"status": "skipped", "error_type": error.get("error_type"), "action": {"tool": "vivado.run_csynth"}, "observation": csynth_result}
            self.todo_manager.mark_failed(todo.id, error)
            state.errors.append(error)
            return {"status": "failed", "action": {"tool": "vivado.run_csynth"}, "observation": csynth_result}

        if todo.title == "Parse synthesis report" or todo.assigned_tool == "vivado.parse_report":
            if state.report and state.report.get("status") == "success":
                self.todo_manager.mark_completed(todo.id, state.report)
                return {"status": "completed", "action": {"tool": "vivado.parse_report"}, "observation": state.report}
            if state.vivado_work_dir:
                log_result = self._call_tool(state, "vivado.parse_log", {"log_path": str(Path(state.vivado_work_dir) / "csynth.log")})
                if log_result.get("warnings"):
                    self.todo_manager.mark_completed_with_warning(todo.id, log_result, {"message": log_result.get("summary")})
                    return {"status": "completed_with_warning", "action": {"tool": "vivado.parse_log"}, "observation": log_result}
                self.todo_manager.mark_skipped(todo.id, "Report unavailable; log summary captured instead.")
                return {"status": "skipped", "action": {"tool": "vivado.parse_log"}, "observation": log_result}
            self.todo_manager.mark_skipped(todo.id, "No Vivado work directory was available.")
            return {"status": "skipped", "action": {"tool": None}, "observation": {"status": "skipped"}}

        if todo.title == "Generate unsupported report" or todo.assigned_tool == "report.write_unsupported":
            result = self._call_tool(
                state,
                "report.write_unsupported",
                {"reason": todo.inputs.get("reason") or "No safe path was available for this task."},
            )
            self._mark_blocked(state, todo.inputs.get("reason") or "No safe implementation path was available.")
            if result.get("path"):
                state.artifacts["unsupported_report"] = result["path"]
            self.todo_manager.mark_completed(todo.id, result)
            return {"status": "completed", "action": {"tool": "report.write_unsupported"}, "observation": result}

        if todo.title == "Generate optimization suggestions" or todo.assigned_tool == "suggestion.suggest_optimization":
            result = self._call_tool(
                state,
                "suggestion.suggest_optimization",
                {
                    "state": state.to_dict(),
                    "report": state.report or empty_report("missing"),
                    "rag_context": state.rag_context,
                    "objective": state.objective,
                },
            )
            state.suggestions = result.get("suggestions", [])
            if result.get("path"):
                state.artifacts["suggestions"] = result["path"]
            if result.get("status") == "skipped":
                self.todo_manager.mark_skipped(todo.id, result.get("reason", "Optimization suggestions were skipped."))
                return {"status": "skipped", "action": {"tool": "suggestion.suggest_optimization"}, "observation": result}
            self.todo_manager.mark_completed(todo.id, result)
            return {"status": "completed", "action": {"tool": "suggestion.suggest_optimization"}, "observation": result}

        if todo.title == "Write run summary" or todo.assigned_tool == "summary.write_summary":
            result = self._call_tool(state, "summary.write_summary", {"state": state.to_dict()})
            if result.get("path"):
                state.artifacts["summary"] = result["path"]
            self.todo_manager.mark_completed(todo.id, result)
            return {"status": "completed", "action": {"tool": "summary.write_summary"}, "observation": result}

        if todo.title == "Promote memories" or todo.assigned_tool == "memory.promote_to_long_term":
            self.todo_manager.mark_skipped(todo.id, "Memory promotion is handled during runtime finalization.")
            return {"status": "skipped", "action": {"tool": "memory.promote_to_long_term"}, "observation": {"status": "skipped"}}

        self.todo_manager.mark_skipped(todo.id, "No action mapped for this todo.")
        return {"status": "skipped", "action": {"tool": None}, "observation": {"status": "skipped"}}

    def _decision_from_observation(self, state: AgentState, todo: TodoItem, observation: dict) -> str:
        """Implement the internal _decision_from_observation helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        status = observation.get("status")
        if status == "completed":
            return "Mark todo as completed and continue."
        if status == "completed_with_warning":
            return "Mark todo as completed_with_warning and let the reflector decide follow-up todos."
        if status == "skipped":
            return "Mark todo as skipped and continue remaining ready todos."
        if status == "blocked":
            return "Keep todo blocked until a prerequisite implementation path is produced."
        return "Mark todo as failed and surface the structured error."

    def _write_short_term_for_todo(self, state: AgentState, todo: TodoItem, observation: dict) -> None:
        """Implement the internal _write_short_term_for_todo helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        entry = build_short_term_entry(
            todo.id,
            {
                "title": todo.title,
                "status": observation.get("status"),
                "summary": (todo.outputs or {}).get("summary") or (todo.error or {}).get("message") or todo.title,
                "error": todo.error,
                "selected_path": state.selected_path,
            },
        )
        result = self._call_tool(state, "memory.write_short_term", {"run_id": state.run_id, "key": entry["key"], "value": entry["value"]})
        state.short_term_memory = result.get("short_term", {}).get("entries", state.short_term_memory)
        if result.get("path"):
            state.artifacts["short_term_memory"] = result["path"]

    def _ensure_active_todo(
        self,
        *,
        title: str,
        description: str,
        priority: int,
        assigned_tool: str,
        dependencies: list[str],
        inputs: dict[str, Any],
        tool_names: set[str],
    ) -> TodoItem:
        """Implement the internal _ensure_active_todo helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            title: Value supplied by the caller and validated by the surrounding schema.
            description: Value supplied by the caller and validated by the surrounding schema.
            priority: Value supplied by the caller and validated by the surrounding schema.
            assigned_tool: Value supplied by the caller and validated by the surrounding schema.
            dependencies: Value supplied by the caller and validated by the surrounding schema.
            inputs: Value supplied by the caller and validated by the surrounding schema.
            tool_names: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        for item in self.todo_manager.todo_list.items:
            if item.assigned_tool in tool_names and item.status in {"pending", "blocked"}:
                for dependency_id in dependencies:
                    self.todo_manager.add_dependency(item.id, dependency_id)
                return item
        return self.todo_manager.append_item(
            title=title,
            description=description,
            priority=priority,
            assigned_tool=assigned_tool,
            dependencies=dependencies,
            inputs=inputs,
        )

    def _add_dependency_to_tool(self, state: AgentState, tool_names: set[str], dependency_id: str) -> None:
        """Implement the internal _add_dependency_to_tool helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            tool_names: Value supplied by the caller and validated by the surrounding schema.
            dependency_id: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        for item in self.todo_manager.todo_list.items:
            if item.assigned_tool in tool_names and item.id != dependency_id and item.status in {"pending", "blocked"}:
                self.todo_manager.add_dependency(item.id, dependency_id)
        state.todos = self.todo_manager.todo_list.items

    def _add_dependency_to_title(self, state: AgentState, title: str, dependency_id: str) -> None:
        """Implement the internal _add_dependency_to_title helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            title: Value supplied by the caller and validated by the surrounding schema.
            dependency_id: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        for item in self.todo_manager.todo_list.items:
            if item.title == title and item.id != dependency_id:
                self.todo_manager.add_dependency(item.id, dependency_id)
        state.todos = self.todo_manager.todo_list.items

    def _replace_dependencies(self, todo_id: str, dependency_ids: list[str]) -> None:
        """Implement the internal _replace_dependencies helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            todo_id: Value supplied by the caller and validated by the surrounding schema.
            dependency_ids: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        item = self.todo_manager._find(todo_id)
        item.dependencies = list(dict.fromkeys(dep for dep in dependency_ids if dep != todo_id))
        blocked_message = str((item.error or {}).get("message") or "")
        if item.status == "blocked" and (
            blocked_message == "Dependencies are not completed yet."
            or "requires an HLS project directory" in blocked_message
        ):
            item.status = "pending"
            item.error = None
        self.todo_manager.save(self.todo_manager.todo_list.run_id, self.todo_manager.todo_list)

    def _first_active_tool(self, tool_names: set[str]):
        """Implement the internal _first_active_tool helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            tool_names: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        for item in self.todo_manager.todo_list.items:
            if item.assigned_tool in tool_names and item.status in {"pending", "blocked"}:
                return item
        return None

    def _pending_candidate_work(self, exclude_id: str) -> list[str]:
        """Keep finalization behind every scheduled candidate mutation and verification."""
        tools = {"llm.generate_candidate", "llm.generate_hls_candidate", "verify_candidate.run", "verify.run_csim"}
        return [item.id for item in self.todo_manager.todo_list.items
                if item.id != exclude_id and item.status in {"pending", "blocked", "in_progress"}
                and item.assigned_tool in tools]

    def _candidate_generation_completed(self, state: AgentState, todo: TodoItem) -> None:
        """Invalidate prior evidence and require verification after the current source revision."""
        state.verification = None
        state.report = None
        state.completion = {}
        verify = next((item for item in self.todo_manager.todo_list.items
                       if item.status in {"pending", "blocked"}
                       and item.assigned_tool in {"verify_candidate.run", "verify.run_csim"}
                       and todo.id in item.dependencies), None)
        if verify is None:
            verify = self.todo_manager.append_item(
                title="Verify current candidate revision", description="Verify sources after the latest generation.",
                priority=todo.priority + 1, assigned_tool="verify_candidate.run",
                assigned_specialist="VerificationSpecialist", dependencies=[todo.id], inputs={})
        verify.inputs = {**(verify.inputs or {}), "candidate_dir": state.hls_project_dir}
        pending = self._pending_candidate_work(todo.id)
        self._switch_finalization_to_terminal(state, verify.id, pending)
        self.context["hooks"].emit("CandidateEvidenceInvalidated", {
            "run_id": state.run_id, "todo_id": todo.id, "verification_todo_id": verify.id,
            "reason": "candidate sources generated; prior verification cannot certify this revision"})

    def _switch_finalization_to_terminal(self, state: AgentState, terminal_id: str,
                                         additional_dependencies: list[str] | None = None) -> None:
        """Implement the internal _switch_finalization_to_terminal helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            terminal_id: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        suggest = self._first_active_tool({"suggestion.suggest_optimization", "suggestion.generate"})
        summary = self._first_active_tool({"summary.write_summary"})
        memory = self._first_active_tool({"memory.promote_to_long_term"})
        dependencies = list(dict.fromkeys([terminal_id, *(additional_dependencies or [])]))
        if suggest is not None:
            self._replace_dependencies(suggest.id, dependencies)
            dependencies = [suggest.id]
        if summary is not None:
            self._replace_dependencies(summary.id, dependencies)
            dependencies = [summary.id]
        if memory is not None:
            self._replace_dependencies(memory.id, dependencies)
        state.todos = self.todo_manager.todo_list.items

    def _rewire_vivado_chain_after_implementation(self, state: AgentState, implementation_todo_id: str) -> None:
        """Implement the internal _rewire_vivado_chain_after_implementation helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            implementation_todo_id: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        create = self._first_active_tool({"vivado.create_project", "vivado.create_vivado_project"})
        synth = self._first_active_tool({"vivado.run_csynth"})
        parse = self._first_active_tool({"vivado.parse_report", "vivado.parse_csynth_report"})
        terminal_id = implementation_todo_id
        if create is not None:
            self._replace_dependencies(create.id, [implementation_todo_id])
            terminal_id = create.id
        if synth is not None:
            self._replace_dependencies(synth.id, [terminal_id])
            terminal_id = synth.id
        if parse is not None:
            self._replace_dependencies(parse.id, [terminal_id])
            terminal_id = parse.id
        self._switch_finalization_to_terminal(state, terminal_id)

    def _has_pending_generation_ancestor(self, item: TodoItem) -> bool:
        """Distinguish duplicate checks from checks of a future candidate revision."""
        by_id = {todo.id: todo for todo in self.todo_manager.todo_list.items}
        pending, seen = list(item.dependencies), set()
        while pending:
            identity = pending.pop()
            if identity in seen or identity not in by_id:
                continue
            seen.add(identity)
            ancestor = by_id[identity]
            if (ancestor.assigned_tool in {"llm.generate_candidate", "llm.generate_hls_candidate"}
                    and ancestor.status in {"pending", "blocked", "in_progress"}):
                return True
            pending.extend(ancestor.dependencies)
        return False

    def _cancel_pending_tools(self, tool_names: set[str], reason: str, *, preserve_after_generation=False) -> None:
        """Implement the internal _cancel_pending_tools helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            tool_names: Value supplied by the caller and validated by the surrounding schema.
            reason: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        for item in self.todo_manager.todo_list.items:
            if item.status in {"pending", "blocked"} and item.assigned_tool in tool_names:
                if preserve_after_generation and self._has_pending_generation_ancestor(item):
                    continue
                self.todo_manager.mark_cancelled(item.id, reason)

    def _compress_outputs(self, state: AgentState) -> dict[str, Any]:
        """Implement the internal _compress_outputs helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        compressed = {"logs": [], "reports": []}
        for item in state.tool_results:
            result = item["result"]
            if isinstance(result, dict):
                log_path = result.get("log_path")
                report_path = result.get("report_path")
                if log_path:
                    compressed["logs"].append(self.compressor.compress_vivado_log(log_path))
                if report_path:
                    compressed["reports"].append(self.compressor.compress_csynth_report(report_path))
        return compressed
