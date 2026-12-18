"""main_agent layer implementation for llm_runtime.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import json
from copy import deepcopy
from contextlib import nullcontext
from ..core.project_lease import project_lease
from pathlib import Path
from typing import Any

from ..core.budgets import RunBudget, BudgetExceededError
from ..core.errors import AgentRuntimeError, build_error
from ..llm.actions import MAIN_AGENT_ACTIONS, build_layered_tool_view
from ..llm.client import LLMClient
from ..llm.controller import LLMController
from ..llm.guards import LLMGuard
from ..llm.trace import emit_llm_event
from ..schemas.task_schema import load_task
from ..skills.expander import SkillExpander
from ..skills.policy import SkillPolicy
from ..skills.prompt_context import SkillPromptContextBuilder
from ..skills.registry import SkillRegistry
from .reflector import reflect_on_errors, update_status_from_todos
from .runtime import PlanExecuteReactRuntime, _normalize_task
from .state import AgentState
from .status import build_failure_diagnosis
from .todo import TodoList
from .project_coordinator import ProjectCoordinator, applies as coordinated_project
from ..specialists.project_assignment import POLICY as PROJECT_POLICY
from .replanning import prepare_replan
from ..skills.task_scope import bind_task_skill
from ..skills.applicability import runtime_task


class LLMFirstRuntime(PlanExecuteReactRuntime):
    """Coordinate LLMFirstRuntime within the llm_runtime boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    def __init__(
        self,
        agent,
        llm_client: LLMClient | None = None,
        session_id: str | None = None,
        user_id: str = "local-user",
        project_id: str | None = None,
    ):
        """Implement the internal __init__ helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            agent: Value supplied by the caller and validated by the surrounding schema.
            llm_client: Value supplied by the caller and validated by the surrounding schema.
            session_id: Value supplied by the caller and validated by the surrounding schema.
            user_id: Value supplied by the caller and validated by the surrounding schema.
            project_id: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        super().__init__(agent, session_id=session_id)
        self.llm_client = llm_client or LLMClient()
        self.controller = LLMController()
        self.guard = LLMGuard()
        self.skill_registry = SkillRegistry(agent.config.workspace_root / "skills")
        self.context_builder.skill_registry = self.skill_registry
        self.context_builder.llm_client = self.llm_client
        self.skill_policy = SkillPolicy()
        self.skill_prompt_builder = SkillPromptContextBuilder()
        self.skill_expander = SkillExpander()
        self.selected_skill = None
        self.user_id = user_id
        self.project_id = project_id or agent.config.workspace_root.name

    def run(self, input_data: str | dict[str, Any]) -> AgentState:
        """Execute run at the llm_runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            input_data: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        session = self.agent.session_manager.create(
            input_data,
            self.session_id,
            user_id=self.user_id,
            project_id=self.project_id,
        )
        self.session_id = session["session_id"]
        session_context = self.agent.session_manager.compact_messages(self.session_id)
        session_context["last_task"] = (session.get("metadata") or {}).get("last_task")
        self.llm_client.set_context({"session_id": self.session_id, "session_context": session_context})
        state = self.initialize(input_data)
        self.agent.session_manager.bind_run(self.session_id, state.run_id)
        self.agent.session_manager.set_metadata(self.session_id, last_task=state.task)
        self.llm_client.set_context(self.context)
        hooks = self.context["hooks"]
        hooks.emit(
            "RunStarted",
            {"run_id": state.run_id, "session_id": self.session_id, "message": f"Starting LLM-first run for {state.task.get('name')}"},
        )
        lease = project_lease(self.context["run_dir"]) if self.context.get("project_coordination") else nullcontext()
        with lease:
            try:
                self._ensure_llm_enabled()
                state = self.retrieve_initial_memory(state)
                state = self.build_skill_context(state)
                state = self.plan_todos(state)
                self._create_session_checkpoint(state, "llm_plan_accepted")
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
                    build_error("InvalidTaskError", str(exc), recoverable=True, source="llm_runtime.run").to_dict()
                )
                state.status = "failed"
            finally:
                self._close_run(state, hooks, resumed=False)
        return state

    def resume(self, session_id: str) -> AgentState:
        """Execute resume at the llm_runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            session_id: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        checkpoint = self.agent.session_manager.load_active_checkpoint(session_id)
        saved = checkpoint["state"]
        if (saved.get("telemetry") or {}).get("project_coordination"):
            with project_lease(saved["artifacts"]["run_dir"]):
                return self._resume_session(session_id)
        return self._resume_session(session_id)

    def _resume_session(self, session_id):
        """Restore the active checkpoint under the project's controller lease."""
        self.session_id = session_id
        session = self.agent.session_manager.get(session_id)
        if (session.get("metadata") or {}).get("replan_required"):
            raise ValueError("The last user turn was retracted; submit replacement input with the same session_id to create a new plan.")
        if session.get("status") == "completed":
            raise ValueError("Completed session must be rolled back before it can be resumed")
        checkpoint = self.agent.session_manager.load_active_checkpoint(session_id)
        state = AgentState.from_dict(checkpoint["state"])
        if coordinated_project(state.task):
            board = state.telemetry.get("project_coordination")
            if not board or board.get("policy") != PROJECT_POLICY:
                raise ValueError("Resume this historical project with its original release")
            if (board.get("stage") == "closed" or checkpoint.get("reason") == "run_finished"
                    or (Path(state.artifacts["run_dir"]) / "project_handoff.json").exists()):
                raise ValueError("Terminal project or owner handoff cannot resume")
        state.session_id = session_id
        run_id = str(checkpoint.get("run_id") or state.run_id)
        self.context = self.agent.create_run_context(run_id, session_id)
        self.context["llm_client"] = self.llm_client
        self._record_context_modes()
        if state.release_manifest:
            self.context["release_manifest"] = dict(state.release_manifest)
        if coordinated_project(state.task):
            self.context["project_coordination"] = True
            self.context["evidence_receipts"] = list(state.evidence_receipts)
        self.context["memory_context"] = list(state.rag_context)
        if state.telemetry.get("memory_incident"):
            self.context["memory_incident"] = dict(state.telemetry["memory_incident"])
        self.context["evolution_guidance"] = [
            item for item in state.rag_context if item.get("memory_type") == "evaluated_experience"
        ]
        self._initialize_governance(state)
        self._restore_run_budget(checkpoint)
        self.llm_client.set_context(self.context)
        self.executor = self._build_executor()
        self.todo_manager = self._build_todo_manager()
        self.compressor = self._build_compressor(run_id)
        self.specialist_router = self._build_router()
        self.todo_manager.todo_list = TodoList(run_id=run_id, items=state.todos)
        for todo in state.todos:
            if todo.status == "in_progress":
                todo.status = "pending"
        self.todo_manager.save(run_id, self.todo_manager.todo_list)
        self.skill_registry.load_all()
        self.skill_registry.pin_release_manifest(state.release_manifest)
        if state.selected_skill:
            try:
                self.selected_skill = self.skill_registry.get(state.selected_skill)
            except KeyError:
                self.selected_skill = None
        state.status = "initialized"
        self.agent.session_manager.mark_running(session_id)
        self.agent.session_manager.append_message(
            session_id,
            "system",
            f"Resumed from {checkpoint['checkpoint_id']}",
            {"kind": "resume", "checkpoint_id": checkpoint["checkpoint_id"]},
        )
        hooks = self.context["hooks"]
        hooks.emit(
            "RunResumed",
            {"run_id": run_id, "session_id": session_id, "checkpoint_id": checkpoint["checkpoint_id"]},
        )
        try:
            self._ensure_llm_enabled()
            state = self.execute_todos(state)
            if state.status != "interrupted":
                state = self.finalize(state)
        except (KeyboardInterrupt, InterruptedError) as exc:
            self._stop_run(state, str(exc) or "User interrupted with Ctrl+C")
        except AgentRuntimeError as exc:
            state.errors.append(exc.error.to_dict())
            state.status = "failed"
        except Exception as exc:  # pragma: no cover - defensive
            state.errors.append(build_error("InvalidTaskError", str(exc), recoverable=True, source="llm_runtime.resume").to_dict())
            state.status = "failed"
        finally:
            self._close_run(state, hooks, resumed=True)
        return state

    def _restore_run_budget(self, checkpoint: dict[str, Any]) -> None:
        """Implement the internal _restore_run_budget helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            checkpoint: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        budget_payload = ((checkpoint.get("runtime") or {}).get("run_budget") or {})
        if not budget_payload:
            budget_path = self.context["run_dir"] / "run_budget.json"
            if budget_path.exists():
                budget_payload = json.loads(budget_path.read_text(encoding="utf-8"))
        # A provider response can precede the next durable Todo checkpoint.
        # Reconcile newer Trace usage even when a checkpoint budget exists.
        trace_path = self.context["run_dir"] / "trace.jsonl"
        events = []
        if trace_path.exists():
            for line in trace_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        budget_payload = {**self.context["run_budget"].to_dict(), **budget_payload}
        usage_events = [item for item in events if item.get("event") == "LLMUsageRecorded"
                        and item.get('token_source') != 'estimated'
                        and item.get('reservation_settled', True)]
        request_calls = {item['call_id'] for item in events
                         if item.get('event') == 'LLMRequestStarted' and item.get('call_id')}
        observed = {
            "llm_calls": len(request_calls) if request_calls else sum(item.get("event") == "LLMCallStarted" for item in events),
            "tool_calls": sum(item.get("event") == "PreToolUse" and int(item.get("attempt") or 1) == 1 for item in events),
            "input_tokens": sum(int(item.get("input_tokens") or 0) for item in usage_events),
            "output_tokens": sum(int(item.get("output_tokens") or 0) for item in usage_events),
            "cache_hits": sum(item.get("event") == "ToolCacheHit" for item in events),
        }
        for key, value in observed.items():
            budget_payload[key] = max(int(budget_payload.get(key) or 0), value)
        # Keep unresolved sent requests encumbered, including attempts newer
        # than the checkpoint. Only verified usage or an unsent release clears
        # a reservation; a timeout must not silently restore spending capacity.
        reservations = dict(budget_payload.get('llm_reservations') or {})
        work = dict(budget_payload.get('work_reservations') or {})
        quotes = dict(budget_payload.get('stage_quotes') or {})
        for event in events:
            request_id = event.get('request_id')
            if event.get('event') in {'RecoveryWorkReserved', 'RecoveryWorkBound'}:
                work[event['reservation']['id']] = event['reservation']
            elif event.get('event') == 'RecoveryWorkReleased':
                work.pop(event['reservation_id'], None)
            elif event.get('event') == 'LLMBudgetReserved' and request_id:
                reservations[request_id] = event['reservation']
                held = event['reservation'].get('consumed_work')
                if held:
                    remaining = event['reservation'].get('remaining_work')
                    if remaining:
                        work[held['id']] = dict(remaining)
                    else:
                        work.pop(held['id'], None)
                stage = event['reservation'].get('stage') or event.get('stage')
                if stage:
                    quote = quotes.setdefault(stage, {'input_estimate': 0, 'output_limit': 0})
                    for field in quote:
                        quote[field] = max(quote[field], event['reservation'].get(field) or 0)
            elif request_id and (event.get('event') == 'LLMBudgetReleased' or
                  event.get('event') == 'LLMUsageRecorded' and event.get('reservation_settled')):
                pending = reservations.pop(request_id, None)
                if pending and event.get('event') == 'LLMBudgetReleased' and pending.get('consumed_work'):
                    held = pending['consumed_work']
                    current = work.get(held['id'])
                    work[held['id']] = {**held,
                        'tokens':held['tokens'] + (current or {}).get('tokens',0),
                        'llm_calls':held['llm_calls'] + (current or {}).get('llm_calls',0)}
                    if 'slots' in held:
                        work[held['id']]['slots'] = deepcopy((current or {}).get('slots', []) + held['slots'])
                if event.get('event') == 'LLMUsageRecorded' and event.get('stage'):
                    quote = quotes.setdefault(event['stage'], {'input_estimate': 0, 'output_limit': 0})
                    quote['input_estimate'] = max(quote['input_estimate'], int(event.get('input_tokens') or 0))
                    quote['output_limit'] = max(quote['output_limit'], int(event.get('output_tokens') or 0))
        budget_payload['llm_reservations'] = reservations
        budget_payload['work_reservations'] = work
        budget_payload['stage_quotes'] = quotes
        budget_payload['global_admission_denied'] = bool(budget_payload.get('global_admission_denied') or
            any(e.get('event') == 'BudgetExceeded' and e.get('budget_type') in {'llm', 'tokens'} for e in events))
        self.context["run_budget"] = RunBudget.from_dict(budget_payload)

    def _ensure_llm_enabled(self) -> None:
        """Implement the internal _ensure_llm_enabled helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Returns:
            The structured value promised by the function signature.
        """
        if self.llm_client.is_enabled():
            return
        raise AgentRuntimeError(
            build_error(
                "LLMGenerationError",
                "LLM is not enabled or API key is missing.",
                recoverable=True,
                source="llm_runtime.run",
                suggested_action="Set DL_OP_TO_HLS_LLM_ENABLED=1 and DL_OP_TO_HLS_LLM_API_KEY.",
            )
        )

    def _close_run(self, state: AgentState, hooks, *, resumed: bool) -> None:
        """Implement the internal _close_run helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            hooks: Value supplied by the caller and validated by the surrounding schema.
            resumed: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        # Planning can fail before the LLM plan creates a TodoList. Finalization
        # still has to preserve the original planning error and emit durable
        # state/checkpoint artifacts instead of replacing it with a secondary
        # "TodoList not initialized" error.
        if self.todo_manager is not None and self.todo_manager.todo_list is None:
            self.todo_manager.todo_list = TodoList(run_id=state.run_id, items=list(state.todos))
        reflect_on_errors(state)
        update_status_from_todos(state)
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
        budget = self.context.get("run_budget")
        if budget is not None:
            if state.status != 'interrupted':
                for reservation_id in list(budget.to_dict()['work_reservations']):
                    self._release_recovery_work(state, reservation_id, 'run_terminal')
            budget_path = self.context["artifact_manager"].write_json("run_budget.json", budget.to_dict(), "run_budget")
            state.artifacts["run_budget"] = str(budget_path)
        self._record_memory_outcome(state)
        state_path = self.context["artifact_manager"].write_json("state.json", state.to_dict(), "state")
        state.artifacts["state"] = str(state_path)
        Path(state_path).write_text(json.dumps(state.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self._create_session_checkpoint(state, "run_interrupted" if state.status == "interrupted" else "run_finished")
        if state.status != "interrupted":
            self.agent.session_manager.append_message(
                self.session_id,
                "assistant",
                f"Run {state.run_id} finished with status {state.status}.",
                {"kind": "run_result", "run_id": state.run_id, "status": state.status, "resumed": resumed},
            )
            self.agent.session_manager.mark_finished(self.session_id, state.status)
            compacted = self.agent.session_manager.compact_messages(self.session_id)
            memory_identity = dict(self.context.get("memory_identity") or {})
            memory_identity["namespace"] = "user"
            from ..core.memory_access import memory_disabled
            if not self.context.get("project_coordination") and not memory_disabled(self.context):
                self.context["memory_manager"].remember_conversation(
                    summary=(compacted.get("summary") or f"Run {state.run_id} completed with status {state.status}."),
                    identity=memory_identity,
                    key=f"conversation.{self.session_id}.{state.run_id}",
                    preferences={"objective": state.objective, "selected_path": state.selected_path},
                )
        hooks.emit(
            "RunFinished",
            {"run_id": state.run_id, "session_id": self.session_id, "status": state.status, "resumed": resumed},
        )

    def initialize(self, input_data: str | dict[str, Any]) -> AgentState:
        """Execute initialize at the llm_runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            input_data: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        task = self._interpret_or_load_task(input_data)
        task = self._apply_generation_policy(task)
        run_id = self.agent.make_run_id(task)
        self.context = self.agent.create_run_context(run_id, self.session_id)
        # Planner, Main ReAct and Specialist-local LLM work must share the
        # exact same run-scoped client, release config and usage accounting.
        self.context["llm_client"] = self.llm_client
        self._record_context_modes()
        self.skill_registry.pin_release_manifest(self.context.get("release_manifest") or {})
        self.llm_client.set_context(self.context)
        self.executor = self.executor or self._build_executor()
        self.todo_manager = self.todo_manager or self._build_todo_manager()
        self.compressor = self.compressor or self._build_compressor(run_id)
        self.specialist_router = self.specialist_router or self._build_router()

        state = AgentState(run_id=run_id, task=task, session_id=self.session_id, objective=task.get("objective"))
        state.release_manifest = dict(self.context.get("release_manifest") or {})
        state.telemetry = {"format": "otlp-jsonl", "path": str(self.context["run_dir"] / "otel_spans.jsonl")}
        if coordinated_project(task):
            self.skill_registry.load_all()
            if self.skill_registry.get("project_optimization_flow").intent != "continuous_todoplan_project":
                raise ValueError('Contract project requires the continuing TodoPlan workflow; implicit legacy fallback is forbidden')
        from ..core.role_capabilities import WORKFLOW_ADAPTERS
        state.telemetry['workflow_adapter'] = WORKFLOW_ADAPTERS['contract_project' if coordinated_project(task) else 'legacy_task_family']
        if coordinated_project(task) and self.skill_registry.get("project_optimization_flow").intent == "continuous_todoplan_project":
            self.context["project_coordination"] = True
            self.specialist_router = self._build_router()
            state.telemetry["project_coordination"] = {"policy": dict(PROJECT_POLICY), "stage": "decide",
                "review_due": "initial_plan", "round": 0, "results": [], "milestone_dag": True,
                "parallel_dag": 'agent.inbox' in self.skill_registry.get('project_optimization_flow').allowed_tools}
        state.artifacts["run_dir"] = str(self.context["run_dir"])
        state.artifacts["telemetry"] = state.telemetry["path"]
        self._initialize_governance(state)
        self.context["artifact_manager"].write_json("input.json", task, "input_task")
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

    def execute_todos(self, state):
        """Dispatch contract projects through the continuing TodoPlan coordinator."""
        if self.context.get("project_coordination"):
            return ProjectCoordinator(self, state).run()
        return super().execute_todos(state)

    def retrieve_initial_memory(self, state):
        """Retrieve permitted experience before the first plan."""
        if self.context.get("project_coordination"):
            coordinator = ProjectCoordinator(self, state)
            coordinator.aux_memory('initial_recall', lambda: coordinator.recall('planning'))
            return state
        return super().retrieve_initial_memory(state)

    def _apply_generation_policy(self, task: dict[str, Any]) -> dict[str, Any]:
        """Make the configured operator path explicit before skill selection."""

        if task.get("task_type") == "model":
            normalized = dict(task)
            normalized["llm_candidate"] = {
                "required": False,
                "eligible": False,
                "rejection_reasons": [
                    "Full-model LLM candidate generation is not implemented with an independent candidate contract."
                ],
            }
            normalized["generation_policy"] = {
                "primary_path": "capability_gate",
                "hls4ml_allowed": False,
                "template_role": "disabled",
            }
            normalized["capability_boundary"] = {
                "kind": "model_candidate_not_supported",
                "reasons": normalized["llm_candidate"]["rejection_reasons"],
                "decision": "reject_before_llm_or_vivado",
            }
            demo = dict(normalized.get("demo") or {})
            demo["expected_path"] = "unsupported_report"
            normalized["demo"] = demo
            return normalized

        if task.get("task_type") != "operator":
            return task
        if self.agent.config.operator_generation_path != "llm_candidate":
            return task
        normalized = dict(task)
        from ..llm.candidate_generator import candidate_generation_contract_errors

        contract_errors = candidate_generation_contract_errors(normalized)
        if contract_errors:
            candidate = dict(normalized.get("llm_candidate") or {})
            candidate["required"] = False
            candidate["eligible"] = False
            candidate["rejection_reasons"] = contract_errors
            normalized["llm_candidate"] = candidate
            demo = dict(normalized.get("demo") or {})
            demo["expected_path"] = "unsupported_report"
            normalized["demo"] = demo
            normalized["capability_boundary"] = {
                "kind": "unverifiable_operator_semantics",
                "reasons": contract_errors,
                "decision": "reject_before_llm_or_vivado",
            }
            normalized["generation_policy"] = {
                "primary_path": "capability_gate",
                "hls4ml_allowed": False,
                "template_role": "not_applicable",
            }
            return normalized
        candidate = dict(normalized.get("llm_candidate") or {})
        candidate["required"] = True
        candidate.setdefault("reuse_verified_implementations", self.agent.config.reuse_verified_implementations)
        candidate.setdefault("reason", "Runtime generation policy requires the verified LLM candidate path.")
        normalized["llm_candidate"] = candidate
        normalized["generation_policy"] = {
            "primary_path": "llm_candidate",
            "hls4ml_allowed": self.agent.config.allow_hls4ml_generation,
            "template_role": "fair_baseline_only",
        }
        return normalized

    @staticmethod
    def _candidate_only_tool_view(layered_tool_view: dict[str, Any]) -> dict[str, Any]:
        """Remove retired implementation paths from the planner's contract."""
        retired_prefixes = ("hls4ml.", "fallback.", "graph_rewrite.")

        def allowed(name: str) -> bool:
            """Check whether a proposed tool exists and is allowed by the active skill."""
            return not str(name).startswith(retired_prefixes)

        view = dict(layered_tool_view)
        view["direct_tools"] = [name for name in layered_tool_view.get("direct_tools", []) if allowed(name)]
        view["direct_tool_specs"] = [
            spec for spec in layered_tool_view.get("direct_tool_specs", []) if allowed(spec.get("name", ""))
        ]
        view["specialists"] = []
        for specialist in layered_tool_view.get("specialists", []):
            filtered = dict(specialist)
            filtered["capability_tools"] = [
                name for name in specialist.get("capability_tools", []) if allowed(name)
            ]
            if filtered["capability_tools"]:
                view["specialists"].append(filtered)
        return view

    def _enforce_candidate_only_plan(self, plan: dict[str, Any], task: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Repair an accepted LLM plan so deprecated generators are unreachable."""
        if task.get("task_type") != "operator" or (task.get("generation_policy") or {}).get("primary_path") != "llm_candidate":
            return plan, []
        todos = [dict(item) for item in plan.get("todos", []) if isinstance(item, dict)]
        retired = ("hls4ml.", "fallback.", "graph_rewrite.")
        removed = [str(item.get("assigned_tool")) for item in todos if str(item.get("assigned_tool") or "").startswith(retired)]
        todos = [item for item in todos if not str(item.get("assigned_tool") or "").startswith(retired)]
        tools = {str(item.get("assigned_tool") or "") for item in todos}

        def add(title: str, tool: str, dependencies: list[str], description: str) -> None:
            """Append a missing required stage with explicit dependencies and ownership."""
            if tool in tools:
                return
            todos.append({
                "title": title,
                "description": description,
                "assigned_tool": tool,
                "dependencies": dependencies,
                "inputs": {"task": task},
            })
            tools.add(tool)

        candidate = next((item for item in todos if item.get("assigned_tool") in {"llm.generate_candidate", "llm.generate_hls_candidate"}), None)
        validate = next((item for item in todos if item.get("assigned_tool") == "task.validate_schema"), None)
        if candidate is None:
            add("Generate LLM candidate", "llm.generate_candidate", [validate.get("title")] if validate else [], "Generate a sandbox-checked candidate implementation.")
            candidate = todos[-1]
        verify = next((item for item in todos if item.get("assigned_tool") == "verify_candidate.run"), None)
        if verify is None:
            add("Verify LLM candidate", "verify_candidate.run", [candidate.get("title")], "Run the independent candidate verification contract.")
        synth = next((item for item in todos if item.get("assigned_tool") == "vivado.run_csynth"), None)
        if synth is None:
            add("Run Vivado HLS synthesis", "vivado.run_csynth", ["Verify LLM candidate"], "Run synthesis on the verified candidate when the toolchain is available.")
        parse = next((item for item in todos if item.get("assigned_tool") in {"vivado.parse_report", "vivado.parse_csynth_report"}), None)
        if parse is None:
            add("Parse synthesis report", "vivado.parse_report", ["Run Vivado HLS synthesis"], "Parse the current-run synthesis report.")
        return {**plan, "todos": todos}, sorted(set(removed))

    def _build_executor(self):
        """Implement the internal _build_executor helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Returns:
            The structured value promised by the function signature.
        """
        from .executor import AgentExecutor

        return AgentExecutor(self.agent.registry, self.context)

    def _build_todo_manager(self):
        """Implement the internal _build_todo_manager helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Returns:
            The structured value promised by the function signature.
        """
        from .todo import TodoManager

        return TodoManager(self.context["run_dir"], hooks=self.context["hooks"], artifact_manager=self.context["artifact_manager"])

    def _build_compressor(self, run_id: str):
        """Implement the internal _build_compressor helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            run_id: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        from ..core.context import ContextCompressor

        return ContextCompressor(hooks=self.context["hooks"], run_id=run_id)

    def _build_router(self):
        """Implement the internal _build_router helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Returns:
            The structured value promised by the function signature.
        """
        from ..specialists.router import build_default_router

        return build_default_router(self.context)

    def _interpret_or_load_task(self, input_data: str | dict[str, Any]) -> dict[str, Any]:
        """Implement the internal _interpret_or_load_task helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            input_data: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        try:
            interpreted = self.controller.task_interpreter.interpret(input_data, self.llm_client)
            task = load_task(interpreted["task"])
            return _normalize_task(task)
        except AgentRuntimeError:
            if isinstance(input_data, str):
                path = Path(input_data)
                if path.exists():
                    return _normalize_task(load_task(path))
            if isinstance(input_data, dict):
                return _normalize_task(load_task(input_data))
            raise

    def build_skill_context(self, state: AgentState) -> AgentState:
        """Execute build_skill_context at the llm_runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        self.skill_registry.load_all()
        skill_context = self.skill_prompt_builder.build(state.task, self.skill_registry, top_k=5)
        if self.context.get("project_coordination"):
            playbook = self.skill_registry.get("project_optimization_flow")
            skill_context = {"available_skills": [playbook.to_catalog_summary()],
                             "selection_notes": ["TodoPlan owns global decisions. Only Codegen and Verification are delegated; Goal Feedback and Memory run at project lifecycle boundaries."]}
        state.artifacts["skill_context"] = str(
            self.context["artifact_manager"].write_json("skill_context.json", skill_context, "summary")
        )
        emit_llm_event(
            self.context,
            "LLMSkillContextBuilt",
            {
                "run_id": state.run_id,
                "skill_count": len(skill_context.get("available_skills", [])),
            },
        )
        return state

    def plan_todos(self, state: AgentState) -> AgentState:
        """Execute plan_todos at the llm_runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if isinstance(state.task.get("capability_boundary"), dict):
            boundary = state.task["capability_boundary"]
            reason = "; ".join(str(item) for item in boundary.get("reasons", [])) or str(
                boundary.get("kind") or "The task cannot be independently verified."
            )
            # A capability gate is a terminal plan in its own right. Initialize
            # the durable todo container before appending the evidence-backed
            # unsupported report, so unsupported model/operator requests do not
            # fail with an unrelated TodoList initialization error.
            if self.todo_manager.todo_list is None:
                self.todo_manager.todo_list = TodoList(run_id=state.run_id, items=[])
            self._mark_blocked(state, reason, {"decision": boundary.get("decision")})
            state.plan = ["Capability gate: record an evidence-backed blocked outcome."]
            gate_todo = self.todo_manager.append_item(
                title="Record capability gate outcome",
                description="Write an actionable report without selecting an implementation Skill or path.",
                priority=1,
                assigned_tool="report.write_unsupported",
                inputs={"reason": reason},
            )
            report_result = self._call_tool(state, "report.write_unsupported", {"reason": reason})
            self.todo_manager.mark_completed(gate_todo.id, report_result)
            if report_result.get("path"):
                state.artifacts["unsupported_report"] = report_result["path"]
            state.todos = self.todo_manager.todo_list.items
            state.plan_coverage = {"status": "terminal_gate", "covered_requirements": []}
            emit_llm_event(
                self.context,
                "CapabilityGateBlocked",
                {"run_id": state.run_id, "reason": reason, "report": report_result.get("path")},
            )
            return state

        if self.context.get("project_coordination"):
            # The project has one continuing planner, not an initial DAG planner
            # followed by a second decision protocol. Todo rows are display/adapters.
            self.selected_skill = self.skill_registry.get("project_optimization_flow")
            state.selected_skill = self.selected_skill.name
            state.skill_usage_mode = "adapted"
            if self.todo_manager.todo_list is None:
                self.todo_manager.todo_list = TodoList(run_id=state.run_id, items=[])
            state.todos = self.todo_manager.todo_list.items
            skill = self.selected_skill
            self.context['run_budget'].tighten(max_llm_calls=skill.budget_policy.get('max_llm_calls'),
                max_tool_calls=skill.budget_policy.get('max_tool_calls'), max_total_tokens=skill.budget_policy.get('max_tokens'))
            self.context['scheduler'].apply_limits(max_workers=skill.concurrency_policy.get('max_parallel_tools'),
                max_parallel_llm_calls=skill.concurrency_policy.get('max_parallel_llm_calls'))
            state.artifacts['skill_invocation'] = str(self.context['artifact_manager'].write_json(
                'skill_invocation.json', {'skill': skill.name, 'version': skill.version,
                    'usage_mode': state.skill_usage_mode, 'allowed_tools': skill.allowed_tools,
                    'allowed_specialists': skill.allowed_specialists, 'context_policy': skill.context_policy,
                    'budget_policy': skill.budget_policy, 'concurrency_policy': skill.concurrency_policy}, 'skill_invocation'))
            coordinator = ProjectCoordinator(self, state)
            if not coordinator.board.get('task_validated'):
                todo = self.todo_manager.append_item(title='Validate owner task', description='Runtime schema gate',
                    priority=1, assigned_tool='task.validate_schema', inputs={})
                coordinator.validate_task(todo)
                coordinator.board['task_validated'] = True
                state.todos = self.todo_manager.todo_list.items
                coordinator.checkpoint('owner_task_validated')
            state.plan_coverage = {'status': 'runtime_acceptance_invariant', 'covered_requirements': [],
                                   'note': 'Independent same-revision acceptance is checked at finish; plans are not proof.'}
            return state

        layered_tool_view = build_layered_tool_view(self.agent.registry, self.specialist_router)
        planner_tool_view = layered_tool_view
        if (state.task.get("generation_policy") or {}).get("primary_path") == "llm_candidate":
            planner_tool_view = self._candidate_only_tool_view(layered_tool_view)
        available_tools = list(planner_tool_view["direct_tools"])
        available_specialists = [item["name"] for item in planner_tool_view["specialists"]]
        skill_context = json.loads(Path(state.artifacts["skill_context"]).read_text(encoding="utf-8"))
        errors: list[str] = []
        last_plan: dict[str, Any] | None = None
        for attempt in range(2):
            try:
                plan = self.controller.planner.plan(
                    task=state.task,
                    skill_context=skill_context,
                    available_tools=available_tools,
                    available_specialists=available_specialists,
                    layered_tool_view=planner_tool_view,
                    retrieved_memories=state.retrieved_memories,
                    goal_contract=state.goal_contract,
                    client=self.llm_client,
                )
            except AgentRuntimeError as exc:
                errors = [exc.error.message]
                emit_llm_event(
                    self.context,
                    "LLMPlanRejected",
                    {"run_id": state.run_id, "attempt": attempt + 1, "errors": errors},
                )
                continue
            last_plan = plan
            selected_skill = None
            if plan.get("selected_skill"):
                try:
                    selected_skill = self.skill_registry.get(plan["selected_skill"])
                except KeyError:
                    pass
            plan, retired_tools = self._enforce_candidate_only_plan(plan, state.task)
            if retired_tools:
                emit_llm_event(
                    self.context,
                    "LLMPlanPathRepaired",
                    {
                        "run_id": state.run_id,
                        "attempt": attempt + 1,
                        "removed_retired_tools": retired_tools,
                        "policy": "llm_candidate_only",
                    },
                )
            plan, coverage_repair = self.plan_coverage_validator.repair_with_skill(
                plan,
                selected_skill,
                state.goal_contract,
            )
            if coverage_repair["repaired"]:
                emit_llm_event(
                    self.context,
                    "LLMPlanCoverageRepaired",
                    {
                        "run_id": state.run_id,
                        "attempt": attempt + 1,
                        "added_tools": coverage_repair["added_tools"],
                        "missing_before": [
                            item["requirement_id"] for item in coverage_repair["before"]["missing_requirements"]
                        ],
                    },
                )
            plan, post_repair_retired = self._enforce_candidate_only_plan(plan, state.task)
            if post_repair_retired:
                emit_llm_event(
                    self.context,
                    "LLMPlanPathRepaired",
                    {
                        "run_id": state.run_id,
                        "attempt": attempt + 1,
                        "removed_retired_tools": post_repair_retired,
                        "policy": "llm_candidate_only_post_coverage",
                    },
                )
            terminal_tools = self._append_skill_terminal_todos(plan, selected_skill)
            if terminal_tools:
                emit_llm_event(
                    self.context,
                    "LLMPlanTerminalTodosAdded",
                    {"run_id": state.run_id, "attempt": attempt + 1, "added_tools": terminal_tools},
                )
            ownership_repair = self._repair_specialist_ownership(plan, planner_tool_view)
            if ownership_repair:
                emit_llm_event(
                    self.context,
                    "LLMPlanOwnershipRepaired",
                    {"run_id": state.run_id, "attempt": attempt + 1, "repairs": ownership_repair},
                )
            guard = self.guard.validate_todo_plan(plan, self.agent.registry, self.specialist_router, self.skill_registry)
            coverage = self.plan_coverage_validator.validate(state.goal_contract, plan.get("todos", []))
            skill_policy_result = self.skill_policy.validate_llm_plan_against_skill(plan, selected_skill, state.task)
            coverage_errors = [
                f"Plan does not cover required goal {item['requirement_id']}."
                for item in coverage["missing_requirements"]
            ]
            errors = guard["errors"] + skill_policy_result["errors"] + coverage_errors
            if not errors:
                emit_llm_event(
                    self.context,
                    "LLMPlanAccepted",
                    {
                        "run_id": state.run_id,
                        "selected_skill": plan.get("selected_skill"),
                        "todo_count": len(plan.get("todos", [])),
                    },
                )
                state.selected_skill = plan.get("selected_skill")
                state.skill_usage_mode = plan.get("skill_usage")
                state.plan_coverage = coverage
                state.llm_decisions.append(
                    {
                        "phase": "plan",
                        "reason_summary": plan.get("reason_summary"),
                        "selected_skill": state.selected_skill,
                    }
                )
                self.selected_skill = selected_skill
                if selected_skill is not None:
                    budget_policy = selected_skill.budget_policy
                    self.context["run_budget"].tighten(
                        max_llm_calls=budget_policy.get("max_llm_calls"),
                        max_tool_calls=budget_policy.get("max_tool_calls"),
                        max_total_tokens=budget_policy.get("max_tokens"),
                    )
                    concurrency_policy = selected_skill.concurrency_policy
                    self.context["scheduler"].apply_limits(
                        max_workers=concurrency_policy.get("max_parallel_tools"),
                        max_parallel_llm_calls=concurrency_policy.get("max_parallel_llm_calls"),
                    )
                    invocation = {
                        "skill": selected_skill.name,
                        "version": selected_skill.version,
                        "status": selected_skill.status,
                        "usage_mode": state.skill_usage_mode,
                        "allowed_tools": selected_skill.allowed_tools,
                        "allowed_specialists": selected_skill.allowed_specialists,
                        "context_policy": selected_skill.context_policy,
                        "budget_policy": selected_skill.budget_policy,
                        "concurrency_policy": selected_skill.concurrency_policy,
                        "guidance": {
                            name: selected_skill.to_execution_guidance(name)
                            for name in selected_skill.allowed_specialists
                        },
                    }
                    path = self.context["artifact_manager"].write_json("skill_invocation.json", invocation, "skill_invocation")
                    state.artifacts["skill_invocation"] = str(path)
                self._create_todos_from_llm_plan(state, plan)
                return state
            emit_llm_event(
                self.context,
                "LLMPlanRejected",
                {"run_id": state.run_id, "attempt": attempt + 1, "errors": errors},
            )
        raise AgentRuntimeError(
            build_error(
                "LLMGenerationError",
                "LLM plan validation failed: " + "; ".join(errors),
                recoverable=True,
                source="llm_runtime.plan_todos",
                suggested_action="Fix the planner prompt, tool exposure, specialist routing, or plan validator contract.",
                details={"last_plan": last_plan or {}},
            )
        )

    @staticmethod
    def _append_skill_terminal_todos(plan: dict[str, Any], skill: Any) -> list[str]:
        """Implement the internal _append_skill_terminal_todos helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            plan: Value supplied by the caller and validated by the surrounding schema.
            skill: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if skill is None:
            return []
        terminal_tools = {"suggestion.suggest_optimization", "memory.promote_to_long_term"}
        existing = {item.get("assigned_tool") for item in plan.get("todos", [])}
        added: list[str] = []
        for item in getattr(skill, "recommended_todos", []) or []:
            tool_name = item.get("assigned_tool") if isinstance(item, dict) else None
            if tool_name in terminal_tools and tool_name not in existing:
                plan.setdefault("todos", []).append(dict(item))
                existing.add(tool_name)
                added.append(str(tool_name))
        return added

    @staticmethod
    def _repair_specialist_ownership(plan: dict[str, Any], layered_tool_view: dict[str, Any]) -> list[dict[str, str]]:
        """Implement the internal _repair_specialist_ownership helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            plan: Value supplied by the caller and validated by the surrounding schema.
            layered_tool_view: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        owners: dict[str, list[str]] = {}
        for specialist in layered_tool_view.get("specialists", []):
            for tool_name in specialist.get("capability_tools", []):
                owners.setdefault(tool_name, []).append(str(specialist["name"]))
        preferred = {
            "fallback.generate_testbench": "VerificationSpecialist",
            "vivado.run_csim": "VerificationSpecialist",
            "vivado.run_csynth": "VivadoSpecialist",
            "vivado.parse_report": "VivadoSpecialist",
            "vivado.parse_log": "VivadoSpecialist",
            "suggestion.suggest_optimization": "OptimizationSpecialist",
            "memory.promote_to_long_term": "MemorySpecialist",
        }
        repairs: list[dict[str, str]] = []
        for todo in plan.get("todos", []):
            tool_name = todo.get("assigned_tool")
            candidates = owners.get(tool_name, [])
            current = todo.get("assigned_specialist")
            if not candidates or current in candidates:
                continue
            selected = preferred.get(tool_name)
            if selected not in candidates:
                selected = candidates[0]
            todo["assigned_specialist"] = selected
            repairs.append({"title": str(todo.get("title") or ""), "tool": str(tool_name), "specialist": selected})
        return repairs

    def _create_todos_from_llm_plan(self, state: AgentState, plan: dict[str, Any]) -> None:
        """Implement the internal _create_todos_from_llm_plan helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            plan: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        expanded = list(plan.get("todos", []))
        if self.selected_skill is not None and not expanded:
            expanded = self.skill_expander.expand_recommended_todos(self.selected_skill, state.task)
        titles = [str(item.get("title", f"Todo {idx+1}")) for idx, item in enumerate(expanded)]
        todo_list = self.todo_manager.create_from_plan(state.run_id, titles, state.task)
        id_by_title = {item.title: item.id for item in todo_list.items}
        for index, item in enumerate(todo_list.items):
            spec = expanded[index] if index < len(expanded) else {}
            item.assigned_tool = spec.get("assigned_tool", item.assigned_tool)
            item.assigned_specialist = spec.get("assigned_specialist", item.assigned_specialist)
            item.description = spec.get("description", item.description)
            raw_inputs = spec.get("inputs", item.inputs)
            item.inputs = raw_inputs if isinstance(raw_inputs, dict) else {}
            if self.selected_skill is not None:
                max_context = self.selected_skill.context_policy.get("max_context_tokens")
                if max_context:
                    item.context_scope = {**item.context_scope, "max_context_tokens": int(max_context)}
            self._coerce_unsupported_recovery_todo(item)
            raw_dependencies = spec.get("dependencies")
            if isinstance(raw_dependencies, list):
                normalized: list[str] = []
                for dep in raw_dependencies:
                    if dep in id_by_title:
                        normalized.append(id_by_title[dep])
                    elif any(dep == todo.id for todo in todo_list.items):
                        normalized.append(dep)
                item.dependencies = normalized
        self._normalize_llm_plan_dependencies(todo_list, state.task)
        self.todo_manager.save(state.run_id, todo_list)
        state.todos = todo_list.items
        self._update_plan_coverage(state)
        state.artifacts["todos"] = str(self.context["run_dir"] / "todos.json")

    def _coerce_unsupported_recovery_todo(self, item) -> None:
        """Implement the internal _coerce_unsupported_recovery_todo helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            item: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if item.assigned_tool:
            return
        inputs = item.inputs if isinstance(item.inputs, dict) else {}
        text = " ".join(str(value or "") for value in [item.title, item.description, inputs.get("reason"), inputs.get("action")]).lower()
        if "unsupported" not in text:
            return
        action = str(inputs.get("action") or "").lower()
        if action not in {"mark_failed", "mark_unsupported", "write_unsupported_report", ""} and "recover" not in text:
            return
        item.assigned_tool = "report.write_unsupported"
        reason = inputs.get("reason") or item.description or item.title
        item.inputs = {**inputs, "reason": reason}

    def _normalize_llm_plan_dependencies(self, todo_list, task: dict[str, Any]) -> None:
        """Project an LLM todo graph onto a valid acyclic workflow DAG.

        The LLM is allowed to propose task-specific titles and local ordering, but
        core HLS milestones have a fixed dependency contract. We keep the selected
        skill/path semantics, then normalize terminal edges so summary/memory
        finalization cannot form hidden cycles such as memory -> summary -> memory.
        """

        def first_by_tool(*tool_names: str):
            """Execute first_by_tool at the llm_runtime boundary.

            This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

            Returns:
                The structured value promised by the function signature.
            """
            for item in todo_list.items:
                if item.assigned_tool in tool_names:
                    return item
            return None

        def require(item, dependency) -> None:
            """Execute require at the llm_runtime boundary.

            This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

            Args:
                item: Value supplied by the caller and validated by the surrounding schema.
                dependency: Value supplied by the caller and validated by the surrounding schema.

            Returns:
                The structured value promised by the function signature.
            """
            if item is None or dependency is None or item.id == dependency.id:
                return
            if dependency.id not in item.dependencies:
                item.dependencies.append(dependency.id)

        def replace(item, dependencies) -> None:
            """Execute replace at the llm_runtime boundary.

            This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

            Args:
                item: Value supplied by the caller and validated by the surrounding schema.
                dependencies: Value supplied by the caller and validated by the surrounding schema.

            Returns:
                The structured value promised by the function signature.
            """
            if item is None:
                return
            item.dependencies = list(
                dict.fromkeys(
                    dependency.id
                    for dependency in dependencies
                    if dependency is not None and dependency.id != item.id
                )
            )

        validate = first_by_tool("task.validate_schema")
        inspect = first_by_tool("hls4ml.inspect_model")
        support = first_by_tool("hls4ml.check_support", "hls4ml.check_hls4ml_support")
        graph = first_by_tool("graph_rewrite.rewrite")
        fallback = first_by_tool("fallback.generate_operator_hls")
        candidate = first_by_tool("llm.generate_candidate", "llm.generate_hls_candidate", "project.optimize")
        verify = first_by_tool("verify_candidate.run", "verify.run_csim", "project.accept")
        config = first_by_tool("hls4ml.generate_config", "hls4ml.generate_hls4ml_config")
        convert = first_by_tool("hls4ml.convert", "hls4ml.convert_with_hls4ml")
        prepare_existing = first_by_tool("task.prepare_existing_project")
        vivado_create = first_by_tool("vivado.create_project", "vivado.create_vivado_project")
        vivado_synth = first_by_tool("vivado.run_csynth")
        parse = first_by_tool("vivado.parse_report", "vivado.parse_csynth_report")
        unsupported = first_by_tool("report.write_unsupported")
        suggest = first_by_tool("suggestion.suggest_optimization", "suggestion.generate")
        summary = first_by_tool("summary.write_summary")
        memory = first_by_tool("memory.promote_to_long_term")

        # Coverage repair may append validation after implementation. Its input
        # is the original task, never a downstream build result; remove that
        # synthetic backward edge before resolving the remaining DAG.
        replace(validate, [])
        require(inspect, validate)
        require(support, inspect or validate)
        require(graph, support)
        require(fallback, graph or support)
        require(candidate, validate)
        require(verify, candidate)
        require(config, support)
        require(convert, config)
        require(prepare_existing, validate)

        implementation_source = verify or candidate or convert or fallback or prepare_existing
        require(vivado_create, implementation_source)
        require(vivado_synth, vivado_create or implementation_source)
        require(parse, vivado_synth)
        require(unsupported, graph or support)

        terminal = unsupported or parse or vivado_synth or implementation_source
        self._remove_dependency_cycles(todo_list)

        # Finalization has a canonical order because MemorySpecialist needs the
        # compressed summary/suggestion artifacts as inputs. Replace, do not append,
        # to remove LLM-introduced backward edges.
        replace(suggest, [terminal])
        replace(summary, [suggest or terminal])
        replace(memory, [summary or suggest or terminal])
        self._remove_dependency_cycles(todo_list)

    def _remove_dependency_cycles(self, todo_list) -> None:
        """Implement the internal _remove_dependency_cycles helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            todo_list: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        id_to_item = {item.id: item for item in todo_list.items}

        def visit(item, stack: set[str]) -> None:
            """Execute visit at the llm_runtime boundary.

            This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

            Args:
                item: Value supplied by the caller and validated by the surrounding schema.
                stack: Value supplied by the caller and validated by the surrounding schema.

            Returns:
                The structured value promised by the function signature.
            """
            clean: list[str] = []
            for dep_id in item.dependencies:
                if dep_id not in id_to_item or dep_id == item.id:
                    continue
                if dep_id in stack:
                    continue
                visit(id_to_item[dep_id], stack | {item.id})
                if dep_id not in clean:
                    clean.append(dep_id)
            item.dependencies = clean

        for item in todo_list.items:
            visit(item, set())

    def _reserve_recovery_work(self, state):
        budget = self.context['run_budget']
        current = state.telemetry.get('recovery_work_id')
        if current in budget.to_dict()['work_reservations']:
            return current
        allowed = getattr(self.selected_skill, 'allowed_tools', None)
        stages = sorted({s.recovery_stage for s in self.agent.registry.list_tools()
                         if s.recovery_stage and (allowed is None or s.name in allowed)})
        for stage in stages:
            reservation_id = f"recovery:{state.current_todo_id}:{state.telemetry.get('replan_attempts', 0)}:{stage}"
            try:
                if getattr(state, 'task', {}).get('task_type') == 'hls_project':
                    reservation = budget.reserve_recovery_cycle(reservation_id, stage=stage)
                else:
                    reservation = budget.reserve_recovery_work(reservation_id, stage=stage)
            except BudgetExceededError as exc:
                emit_llm_event(self.context, 'RecoveryAdmissionDenied', {'run_id': state.run_id,
                    'todo_id': state.current_todo_id, 'stage': stage, 'reason': str(exc), 'budget': budget.to_dict()})
                self._create_session_checkpoint(state, 'recovery_not_funded')
                raise
            if reservation:
                state.telemetry['recovery_work_id'] = reservation_id
                emit_llm_event(self.context, 'RecoveryWorkReserved', {'run_id': state.run_id, 'reservation': reservation})
                self._create_session_checkpoint(state, 'recovery_work_reserved')
                return reservation_id
        # No prior execution quote: do not invent a task-specific threshold.
        return None

    def _release_recovery_work(self, state, reservation_id, reason):
        if reservation_id and self.context['run_budget'].release_recovery_work(reservation_id):
            emit_llm_event(self.context, 'RecoveryWorkReleased', {'run_id': state.run_id,
                'reservation_id': reservation_id, 'reason': reason})

    def replan_remaining(self, state: AgentState, reason: str, *, recovery_intent: list[dict] | None = None) -> dict[str, Any]:
        memory = self._project_experiment_memory(state)
        if memory.get('handoff'):
            return {'status':'blocked', 'action':{'type':'request_replan'},
                    'observation':{'summary':'Owner review required; automatic Replan cannot reset a project experiment handoff.',
                                   'handoff':memory['handoff']}}
        if self.context.get("project_coordination"):
            board = state.telemetry["project_coordination"]
            if board["stage"] == "closed":
                return {"status": "blocked", "reason": "Project control is terminal"}
            board["review_due"] = "requested_strategy_review"
            board["strategy_review_reason"] = str(reason)[:1200]
            self._create_session_checkpoint(state, "strategy_review_requested")
            return {"status": "pending", "owner": "TodoPlan"}
        try:
            reservation_id = self._reserve_recovery_work(state)
        except BudgetExceededError as exc:
            return {'status': 'blocked', 'action': {'type': 'request_replan'}, 'observation': {'summary': str(exc)}}
        result = None
        try:
            with self.context['run_budget'].recovery_control_scope(reservation_id):
                result = self._replan_remaining(state, reason, recovery_intent=recovery_intent, reservation_id=reservation_id)
            return result
        finally:
            # Interrupted planning retains the hold in its checkpoint. A normal
            # rejected proposal releases earmarked, unspent execution funds.
            if result and result['status'] != 'replanned':
                self._release_recovery_work(state, reservation_id, 'replan_not_committed')

    def _replan_remaining(self, state: AgentState, reason: str, *, recovery_intent=None, reservation_id=None) -> dict[str, Any]:
        """Correct at most one invalid proposal, charging each to the existing budget."""
        from ..llm.schemas import TODO_PLAN_SCHEMA
        from ..llm.plan_contract import constrained_plan_schema
        from .replanning import validate_mutation_dependencies
        attempts = int(state.telemetry.get("replan_attempts", 0))
        limit = int((getattr(self.selected_skill, "budget_policy", {}) or {}).get("max_replans", 3))
        if attempts >= limit:
            return {"status": "blocked", "action": {"type": "request_replan"},
                    "observation": {"summary": "Explicit replanning budget exhausted"}}
        payload = {"task": state.task, "goal_contract": state.goal_contract,
                   "selected_skill": state.selected_skill, "reason": reason,
                   "completed_dependency_ids": [t.id for t in state.todos if t.status == "completed"],
                   "excluded_dependency_ids": [t.id for t in state.todos if t.status != "completed"],
                   "run_budget": self.context["run_budget"].to_dict(),
                   "tasks": [{"id": t.id, "title": t.title, "status": t.status,
                              "assigned_tool": t.assigned_tool, "error": t.error}
                             for t in state.todos if t.status != "cancelled"],
                   "available_actions": self._reflection_actions(),
                   "report": state.report, "verification": state.verification,
                   "instructions": ["Return a TodoPlan replacing only unfinished work.",
                       "Keep selected_skill unchanged; use skill_usage adapted.",
                       "Dependencies may name replacement titles or completed task IDs.",
                       "Never depend on an excluded old task ID. Replace its unfinished work with new nodes and dependencies between their titles.",
                       "Describe the changed strategy in each replacement task description; do not merely restart the failed strategy.",
                       "Preserve the user goal, numerical semantics and all acceptance criteria.",
                       "Every code mutation must lead to fresh independent verification, then synthesis."]}
        from ..core.prompt_projection import project_payload, source_reference
        if recovery_intent:
            payload["recovery_intent"] = project_payload(
                {"proposals": recovery_intent,
                 "instruction": "Advisory hypotheses only, not executable tasks or verified facts. Translate into available DAG entrypoints and preserve fresh independent acceptance."},
                self.context, "reflection_recovery_intent", 1800, protected=("instruction",))
        if state.task.get('task_type') == 'hls_project':
            payload['candidate'] = self._project_candidate_snapshot(state)
            payload['tasks'] = [{"id":t.id,"title":t.title,"status":t.status,"assigned_tool":t.assigned_tool,
                "error":{k:(t.error or {}).get(k) for k in ('error_type','message')}}
                for t in state.todos if t.status != 'cancelled']
            payload['instructions'].append('Use candidate.requirements to identify exact failed/unverified constraints. Stage success alone is not acceptance. Include a legal producer for every uncovered plan goal, then independent acceptance; context rotation does not erase failed hardware requirements.')
        if state.telemetry.get("last_replan_rejection"):
            payload["validation_feedback"] = state.telemetry["last_replan_rejection"]
        for proposal_index in range(min(2, limit - attempts)):
            attempt = attempts + proposal_index + 1
            state.telemetry["replan_attempts"] = attempt
            payload["run_budget"] = self.context["run_budget"].to_dict()
            self._create_session_checkpoint(state, "replan_requested")
            emit_llm_event(self.context, "ReplanRequested", {"run_id": state.run_id, "attempt": attempt, "reason": reason,
                           "correcting_rejection": proposal_index > 0})
            # Provider/budget failures are not invalid plans: do not automatically
            # send another paid request. The shared client owns all call accounting.
            try:
                plan = self.llm_client.complete_json(
                    system_prompt="You are the global planner. Replace unfinished work using current evidence. Correct validation_feedback if present without changing the goal or permissions. Return only the requested JSON contract.",
                    user_prompt=json.dumps(payload, ensure_ascii=False, default=str),
                    schema=constrained_plan_schema(payload['available_actions']) if state.task.get('task_type') == 'hls_project' else TODO_PLAN_SCHEMA, temperature=0.0)
            except AgentRuntimeError as exc:
                emit_llm_event(self.context, "ReplanRejected", {"run_id": state.run_id, "attempt": attempt, "reason": str(exc),
                               "stage": "model_request"})
                self._create_session_checkpoint(state, "replan_request_failed")
                return {"status": "blocked", "action": {"type": "request_replan"}, "observation": {"summary": str(exc)}}
            proposal_ref = source_reference(plan, self.context, f"replan_proposal_{attempt}")
            if state.task.get('task_type') == 'hls_project' and any(a['assigned_tool'] == 'project.accept' for a in payload['available_actions']):
                from ..llm.plan_contract import compile_project_acceptance
                plan = compile_project_acceptance(plan)
            errors = []
            coverage = None
            stage = "authority"
            try:
                if plan.get("selected_skill") != state.selected_skill:
                    raise ValueError("Replanning cannot widen or replace the run skill contract")
                errors = self.guard.validate_todo_plan(plan, self.agent.registry, self.specialist_router, self.skill_registry)["errors"]
                errors += self.skill_policy.validate_llm_plan_against_skill(plan, self.selected_skill, state.task)["errors"]
                if any(str(t.get("assigned_tool", "")).startswith(("hls4ml.", "fallback.", "graph_rewrite.")) for t in plan["todos"]):
                    errors.append("Replanning cannot reactivate retired implementation paths")
                stage = "dependencies"
                replacement = prepare_replan(self.todo_manager.todo_list, plan["todos"], revision=attempt)
                active = [t.to_dict() for t in replacement.items if t.status != "cancelled"]
                coverage = self.plan_coverage_validator.validate(state.goal_contract, active)
                errors += [f"Missing goal: {item['requirement_id']}" for item in coverage["missing_requirements"]]
                stage = "authority_and_goal_coverage"
                if errors:
                    raise ValueError("; ".join(errors))
                stage = "verification_dependencies"
                validate_mutation_dependencies(replacement)
                stage = "task_skill"
                for item in replacement.items:
                    if item.status == "pending" and not item.dependencies:
                        bind_task_skill(self.skill_registry, item, self.selected_skill, has_report=bool(state.report), task=runtime_task(state))
            except (ValueError, KeyError, AgentRuntimeError) as exc:
                if str(exc) not in errors:
                    errors.append(str(exc))
                missing = {r['requirement_id'] for r in (coverage or {}).get('missing_requirements', [])}
                feedback = {"attempt": attempt, "stage": stage, "errors": errors,
                    "missing_requirements":[{k:r.get(k) for k in ('requirement_id','description','accepted_tools')}
                        for r in state.goal_contract.get('requirements',[]) if r['requirement_id'] in missing],
                    "previous_proposal":{"selected_skill":plan.get('selected_skill'),
                        "todos":[{k:t.get(k) for k in ('title','assigned_tool','assigned_specialist','dependencies')} for t in plan.get('todos',[])]},
                    "proposal_ref":proposal_ref,
                    "instruction":"Change the rejected strategy to satisfy these requirements using allowed tools. Return a complete replacement plan; the active DAG is unchanged."}
                payload["validation_feedback"] = feedback
                state.telemetry["last_replan_rejection"] = payload["validation_feedback"]
                self._create_session_checkpoint(state, "replan_rejected")
                emit_llm_event(self.context, "ReplanRejected", {"run_id": state.run_id, "attempt": attempt,
                               "reason": str(exc), "stage": stage, "errors": errors})
                if proposal_index == min(2, limit - attempts) - 1:
                    return {"status": "blocked", "action": {"type": "request_replan"}, "observation": {"summary": str(exc)}}
            else:
                break
        from ..core.incidents import record_replacements
        record_replacements(state, state.todos, replacement.items)
        self.todo_manager.todo_list = replacement
        state.telemetry.pop("last_replan_rejection", None)
        state.todos = replacement.items
        state.telemetry["plan_revision"] = attempt
        state.plan_coverage = coverage
        state.llm_decisions.append({"phase": "replan", "revision": attempt, "reason_summary": plan.get("reason_summary")})
        if reservation_id:
            grant = self.context['run_budget'].to_dict()['work_reservations'][reservation_id]
            eligible = [t.id for t in replacement.items if t.status == 'pending' and t.assigned_tool and
                        self.agent.registry.get(t.assigned_tool).recovery_stage == grant['stage']]
            if eligible:
                bound = self.context['run_budget'].bind_recovery_work(reservation_id, eligible)
                emit_llm_event(self.context, 'RecoveryWorkBound', {'run_id': state.run_id, 'reservation': bound})
            else:
                self._release_recovery_work(state, reservation_id, 'replacement_needs_no_matching_model_stage')
        self._create_session_checkpoint(state, "replan_committed")
        self.todo_manager.save(state.run_id, replacement)
        emit_llm_event(self.context, "ReplanCommitted", {"run_id": state.run_id, "revision": attempt,
                       "new_task_ids": [t.id for t in replacement.items if t.status == "pending"]})
        return {"status": "replanned", "action": {"type": "request_replan"},
                "observation": {"summary": plan.get("reason_summary"), "revision": attempt}}

    def execute_todo_with_react(self, state: AgentState, todo) -> dict[str, Any]:
        """Execute execute_todo_with_react at the llm_runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        state.current_todo_id = todo.id
        try:
            if todo.assigned_tool and not self.agent.registry.get(todo.assigned_tool).dag_entrypoint:
                raise ValueError(f"Specialist-local tool {todo.assigned_tool} cannot be dispatched as a DAG task")
            bind_task_skill(self.skill_registry, todo, self.selected_skill, has_report=bool(state.report), task=runtime_task(state))
        except (ValueError, KeyError) as exc:
            error = build_error("PermissionDeniedError", str(exc), recoverable=False, source="task_skill").to_dict()
            self.todo_manager.mark_failed(todo.id, error)
            state.errors.append(error)
            return {"status": "failed", "observation": {"error": error}}
        if todo.context_scope.get("task_skill"):
            emit_llm_event(self.context, "TaskSkillBound", {"run_id": state.run_id, "todo_id": todo.id,
                           **todo.context_scope["task_skill"]})
            self._create_session_checkpoint(state, f"task_skill_bound:{todo.id}")
        self.todo_manager.mark_started(todo.id)
        specialist = self.specialist_router.route(todo) if self.specialist_router else None
        if specialist is not None and todo.assigned_tool and todo.assigned_tool not in set(specialist.allowed_tools):
            error = build_error(
                "PermissionDeniedError",
                f"Todo assigns tool {todo.assigned_tool} to specialist {specialist.name}, but the tool is outside the specialist allowed_tools.",
                recoverable=False,
                source="llm_runtime.execute_todo_with_react",
                suggested_action="Repair the LLM plan so each specialist only receives tools in its scoped tool list.",
                details={"todo_id": todo.id, "specialist": specialist.name, "assigned_tool": todo.assigned_tool},
            ).to_dict()
            emit_llm_event(
                self.context,
                "LLMSpecialistMismatchRejected",
                {
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "specialist": specialist.name,
                    "assigned_tool": todo.assigned_tool,
                },
            )
            state.errors.append(error)
            self.todo_manager.mark_failed(todo.id, error)
            observation = {"status": "failed", "action": {"tool": todo.assigned_tool}, "observation": {"error": error}}
            self._write_short_term_for_todo(state, todo, observation)
            return observation
        if specialist is not None and self._should_auto_delegate_specialist(todo, specialist):
            emit_llm_event(
                self.context,
                "LLMReActAutoDelegated",
                {
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "specialist": specialist.name,
                    "assigned_tool": todo.assigned_tool,
                },
            )
            observation = self._execute_todo_with_specialist(state, todo, specialist)
            todo.react_steps.append(
                {
                    "reason_summary": "Planner already assigned a scoped specialist; deterministic delegation avoids a no-op Main Agent LLM call.",
                    "action": {
                        "type": "delegate_to_specialist",
                        "tool_name": todo.assigned_tool,
                    },
                    "observation_summary": (
                        observation.get("observation", {}).get("summary")
                        or observation.get("observation", {}).get("status")
                        or observation.get("status")
                    ),
                    "decision": self._decision_from_observation(state, todo, observation),
                }
            )
            self._write_short_term_for_todo(state, todo, observation)
            return observation
        if specialist is None and todo.assigned_tool:
            emit_llm_event(
                self.context,
                "LLMReActAutoDirect",
                {
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "assigned_tool": todo.assigned_tool,
                },
            )
            observation = self._execute_todo_actions(state, todo)
            todo.react_steps.append(
                {
                    "reason_summary": "The validated plan already assigned an atomic tool; execute it without a redundant Main Agent LLM decision.",
                    "action": {
                        "type": "direct_tool_only_when_no_specialist",
                        "tool_name": todo.assigned_tool,
                    },
                    "observation_summary": (
                        observation.get("observation", {}).get("summary")
                        or observation.get("observation", {}).get("status")
                        or observation.get("status")
                    ),
                    "decision": self._decision_from_observation(state, todo, observation),
                }
            )
            self._write_short_term_for_todo(state, todo, observation)
            return observation
        envelope = None
        if specialist is not None:
            envelope = self.context_builder.build_for_specialist(state=state, todo=todo, specialist_name=specialist.name)
            emit_llm_event(
                self.context,
                "ContextEnvelopeCreated",
                {
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "specialist": specialist.name,
                    "max_context_tokens": envelope.max_context_tokens,
                },
            )
            allowed_actions = ["delegate_to_specialist", "request_replan", "mark_blocked", "mark_failed"]
            allowed_tools = []
            scoped_state = envelope.scoped_state
        else:
            allowed_actions = ["direct_tool_only_when_no_specialist", "request_replan", "mark_blocked", "mark_failed"]
            allowed_tools = [todo.assigned_tool] if todo.assigned_tool else []
            scoped_state = {"task": state.task, "selected_path": state.selected_path}

        try:
            decision = self.controller.react.decide(
                todo=todo.to_dict(),
                scoped_state=scoped_state,
                allowed_tools=allowed_tools,
                allowed_actions=allowed_actions,
                recent_observations=state.tool_results,
                client=self.llm_client,
            )
        except AgentRuntimeError as exc:
            state.errors.append(exc.error.to_dict())
            emit_llm_event(
                self.context,
                "LLMReActFailed",
                {
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "error_type": exc.error.error_type,
                    "message": exc.error.message,
                },
            )
            self.todo_manager.mark_failed(todo.id, exc.error.to_dict())
            observation = {"status": "failed", "action": {}, "observation": {"error": exc.error.to_dict()}}
            self._write_short_term_for_todo(state, todo, observation)
            return observation
        guard = self.guard.validate_react_decision(decision, allowed_tools=allowed_tools, allowed_actions=allowed_actions)
        if guard["status"] != "valid":
            emit_llm_event(
                self.context,
                "LLMGuardRejected",
                {"run_id": state.run_id, "todo_id": todo.id, "errors": guard["errors"]},
            )
            error = build_error(
                "PermissionDeniedError",
                "LLM ReAct decision was rejected by guard: " + "; ".join(guard["errors"]),
                recoverable=False,
                source="llm_runtime.execute_todo_with_react",
                suggested_action="Repair the ReAct prompt or allowed_tools scope instead of executing an unapproved action.",
                details={"todo_id": todo.id, "decision": decision},
            ).to_dict()
            state.errors.append(error)
            self.todo_manager.mark_failed(todo.id, error)
            observation = {"status": "failed", "action": decision.get("action", {}), "observation": {"error": error}}
            self._write_short_term_for_todo(state, todo, observation)
            return observation

        action = decision.get("action", {}) or {}
        decision_name = decision.get("decision")
        if specialist is not None and decision_name == "delegate_to_specialist":
            observation = self._execute_todo_with_specialist(state, todo, specialist)
        elif decision_name == "direct_tool_only_when_no_specialist":
            selected_tool = action.get("tool_name") or action.get("tool") or todo.assigned_tool
            if selected_tool != todo.assigned_tool and selected_tool is not None:
                result = self._call_tool(state, selected_tool, action.get("arguments", todo.inputs or {}))
                if result.get("status") in {"success", "candidate_generated", "verified"}:
                    self.todo_manager.mark_completed(todo.id, result)
                    observation = {"status": "completed", "action": {"tool": selected_tool}, "observation": result}
                elif result.get("status") == "skipped":
                    self.todo_manager.mark_skipped(todo.id, result.get("error", {}).get("message", "Skipped by tool result."))
                    observation = {"status": "skipped", "action": {"tool": selected_tool}, "observation": result}
                else:
                    self.todo_manager.mark_failed(todo.id, result.get("error", {}))
                    observation = {"status": "failed", "action": {"tool": selected_tool}, "observation": result}
            else:
                observation = self._execute_todo_actions(state, todo)
        elif decision_name == "request_replan":
            reason = action.get("reason") or decision.get("reason_summary") or "Replan requested by LLM decision."
            self.todo_manager.mark_blocked(todo.id, reason)
            observation = self.replan_remaining(state, reason)
        elif decision_name == "mark_blocked":
            reason = action.get("reason") or decision.get("reason_summary") or "Blocked by LLM decision."
            self.todo_manager.mark_blocked(todo.id, reason)
            observation = {"status": "blocked", "action": {"tool": None}, "observation": {"summary": reason}}
        elif decision_name == "mark_failed":
            reason = action.get("reason") or decision.get("reason_summary") or "Failed by LLM decision."
            self.todo_manager.mark_failed(todo.id, {"error_type": "LLMGenerationError", "message": reason})
            observation = {"status": "failed", "action": {"tool": None}, "observation": {"summary": reason}}
        else:
            error = build_error(
                "LLMGenerationError",
                f"Unsupported Main Agent action: {decision_name}",
                recoverable=False,
                source="llm_runtime.execute_todo_with_react",
                details={"allowed_actions": allowed_actions, "decision": decision},
            ).to_dict()
            state.errors.append(error)
            self.todo_manager.mark_failed(todo.id, error)
            observation = {"status": "failed", "action": action, "observation": {"error": error}}

        todo.react_steps.append(
            {
                "reason_summary": decision.get("reason_summary", ""),
                "action": {
                    "type": decision_name,
                    "tool_name": action.get("tool_name") or action.get("tool") or todo.assigned_tool,
                },
                "observation_summary": (
                    observation.get("observation", {}).get("summary")
                    or observation.get("observation", {}).get("status")
                    or observation.get("status")
                ),
                "decision": self._decision_from_observation(state, todo, observation),
            }
        )
        state.llm_decisions.append(
            {
                "phase": "react",
                "todo_id": todo.id,
                "reason_summary": decision.get("reason_summary"),
                "decision": decision.get("decision"),
            }
        )
        self._write_short_term_for_todo(state, todo, observation)
        return observation

    def _should_auto_delegate_specialist(self, todo, specialist) -> bool:
        """Avoid spending an external LLM call to rediscover an already-scoped delegation."""
        return specialist is not None and bool(todo.assigned_specialist)

    def reflect(self, state: AgentState, todo, observation: dict) -> AgentState:
        memory = self._project_experiment_memory(state)
        if memory.get('handoff') or (todo.error or {}).get('error_type') == 'ProjectStagnationError':
            state.telemetry['project_handoff'] = memory.get('handoff') or (todo.error or {}).get('details')
            emit_llm_event(self.context, 'ProjectOwnerReviewRequired', {'run_id':state.run_id,
                'todo_id':todo.id, 'handoff':state.telemetry['project_handoff']})
            # Keep normal error/checkpoint bookkeeping, without a paid advisory
            # reflection or a new plan that merely restarts the same plateau.
            return super().reflect(state, todo, observation)
        if self.context.get("project_coordination"):
            return state  # Project results are reviewed by the persistent planner.
        managed = (self._is_llm_candidate_verification_failure(todo, observation)
                   or self._is_llm_candidate_generation_failure(todo, observation)
                   or self._is_llm_candidate_timing_not_met(state, todo, observation))
        if managed or (observation.get('status') in {'completed', 'skipped'} and not observation.get('error_type')):
            return self._reflect_with_recovery(state, todo, observation)
        try:
            reservation_id = self._reserve_recovery_work(state)
        except BudgetExceededError:
            return super().reflect(state, todo, observation)
        interrupted = False
        try:
            with self.context['run_budget'].recovery_control_scope(reservation_id):
                return self._reflect_with_recovery(state, todo, observation)
        except (KeyboardInterrupt, InterruptedError):
            interrupted = True
            raise
        finally:
            grant = self.context['run_budget'].to_dict()['work_reservations'].get(reservation_id)
            if not interrupted and grant and not grant['eligible_todo_ids']:
                self._release_recovery_work(state, reservation_id, 'reflection_did_not_schedule_execution')

    def _reflect_with_recovery(self, state: AgentState, todo, observation: dict) -> AgentState:
        """Execute reflect at the llm_runtime boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            state: Value supplied by the caller and validated by the surrounding schema.
            todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if observation.get("action", {}).get("type") == "request_replan":
            return state
        if observation.get("status") in {"completed", "skipped"} and not observation.get("error_type"):
            return super().reflect(state, todo, observation)
        try:
            reflection = self.controller.reflector.reflect(
                current_todo=todo.to_dict(),
                observation=observation,
                current_skill=state.selected_skill,
                state_summary={
                    "run_id": state.run_id,
                    "status": state.status,
                    "selected_path": state.selected_path,
                    "errors": state.errors,
                    "available_actions": self._reflection_actions(),
                    "recovery_policy": self._reflection_recovery_policy(state, todo, observation),
                    "task": state.task,
                    "goal_contract": state.goal_contract,
                },
                client=self.llm_client,
            )
        except (AgentRuntimeError, ValueError, OSError) as exc:
            error = exc.error if isinstance(exc, AgentRuntimeError) else build_error(
                "ReflectionContextError", str(exc), recoverable=True, source="reflection.context")
            emit_llm_event(
                self.context,
                "LLMReflectFailed",
                {
                    "run_id": state.run_id,
                    "todo_id": todo.id,
                    "error_type": error.error_type,
                    "message": error.message,
                },
            )
            state.llm_decisions.append({
                "phase": "reflect_guard", "todo_id": todo.id,
                "decision": "reject_invalid_reflection", "status": "contained",
                "error": error.to_dict(),
            })
            # Reflection is advisory. Its malformed output or unavailable provider
            # must not erase the original failure or bypass deterministic recovery.
            return super().reflect(state, todo, observation)
        guard = self.guard.validate_reflection(reflection, state.selected_skill)
        if guard["status"] != "valid":
            emit_llm_event(
                self.context,
                "LLMGuardRejected",
                {"run_id": state.run_id, "todo_id": todo.id, "errors": guard["errors"]},
            )
            return super().reflect(state, todo, observation)
        state.llm_decisions.append(
            {
                "phase": "reflect",
                "todo_id": todo.id,
                "reason_summary": reflection.get("reason_summary"),
                "decision": reflection.get("decision"),
            }
        )
        managed_repair = self._reflection_recovery_policy(state, todo, observation)["owner"] == "runtime_candidate_chain"
        recovery_intent = []
        for new_todo in reflection.get("new_todos", []):
            title = new_todo.get("title")
            if not title:
                continue
            # A permitted local primitive may describe recovery intent. It must
            # never be executed directly or appended behind a failed predecessor.
            validation = self._validate_reflection_todo(new_todo, require_entrypoint=False)
            if managed_repair:
                validation = {"status": "invalid", "errors": ["Recovery is owned by the runtime's bounded repair chain; duplicate mutation or verification rejected."]}
            if validation["status"] != "valid":
                emit_llm_event(
                    self.context,
                    "LLMReflectionTodoRejected",
                    {
                        "run_id": state.run_id,
                        "todo_id": todo.id,
                        "title": title,
                        "errors": validation["errors"],
                    },
                )
                # The guard has contained this proposal before execution. Keep it in
                # the decision audit, but do not misclassify it as an unresolved run error.
                state.llm_decisions.append(
                    {
                        "phase": "reflect_todo_guard",
                        "todo_id": todo.id,
                        "decision": "reject_invalid_todo",
                        "status": "contained",
                        "proposed_todo": {
                            "title": title,
                            "assigned_tool": new_todo.get("assigned_tool"),
                            "assigned_specialist": new_todo.get("assigned_specialist"),
                        },
                        "errors": validation["errors"],
                    }
                )
                continue
            recovery_intent.append(new_todo)
        state.memory_candidates.extend(reflection.get("memory_candidates", []))
        if not managed_repair and (reflection.get("decision") == "request_replan" or recovery_intent):
            emit_llm_event(self.context, "ReflectionRecoveryRouted", {
                "run_id": state.run_id, "todo_id": todo.id, "decision": reflection.get("decision"),
                "proposal_count": len(recovery_intent), "route": "transactional_replan"})
            result = self.replan_remaining(state,
                reflection.get("reason_summary") or "Reflection proposed recovery work",
                recovery_intent=recovery_intent)
            # A rejected/unaffordable replan leaves the active DAG unchanged. Never
            # fall through to appending the same unchecked proposals.
            if result["status"] == "replanned":
                return state
        elif managed_repair and reflection.get("decision") == "request_replan":
            emit_llm_event(self.context, "ReflectionRecoveryRouted", {
                "run_id": state.run_id, "todo_id": todo.id, "decision": "request_replan",
                "proposal_count": 0, "route": "runtime_candidate_chain"})
        state.todos = self.todo_manager.todo_list.items
        return super().reflect(state, todo, observation)

    def _reflection_recovery_policy(self, state, todo, observation):
        managed = (self._is_llm_candidate_verification_failure(todo, observation)
                   or self._is_llm_candidate_generation_failure(todo, observation)
                   or self._is_llm_candidate_timing_not_met(state, todo, observation))
        local_outcome = dict((todo.error or {}).get("details", {}))
        if state.task.get('task_type') == 'hls_project':
            local_outcome['candidate'] = self._project_candidate_snapshot(state)
            for key in ('budget_scope', 'journal_path'):
                local_outcome.pop(key, None)
        return {"owner": "runtime_candidate_chain" if managed else "global_planner",
                "automatic_repair": "bounded_by_candidate_repair_budget" if managed else "none",
                "new_todos_semantics": "advisory_only; runtime repair owns recovery" if managed else "advisory_recovery_intent_via_transactional_replan",
                "local_outcome": local_outcome,
                "run_budget": self.context["run_budget"].to_dict(),
                "replan_attempts_used": int(state.telemetry.get("replan_attempts", 0))}

    def _project_experiment_memory(self, state):
        task = getattr(state, 'task', {})
        if task.get('task_type') != 'hls_project' or not task.get('project_contract'):
            return {}
        import hashlib
        from ..core.project_workspace import project_service
        from ..core.model_context import project_inputs
        from ..core.task_working_set import load_handoff
        project = project_inputs(project_service(self.context).inspect(), None, {})['project']
        identity = hashlib.sha256(json.dumps(project, sort_keys=True).encode()).hexdigest()
        return load_handoff(self.context['run_dir'], identity).get('experiments') or {}

    def _project_candidate_snapshot(self, state):
        from ..core.project_workspace import project_service
        from ..core.model_context import candidate_snapshot
        if not state.task.get('project_contract'):
            return {}
        # Re-read immutable artifacts, so an old failed Todo cannot certify a new edit.
        result = candidate_snapshot(project_service(self.context).accept())
        memory = self._project_experiment_memory(state)
        if memory:
            from ..core.experiment_memory import experiment_view
            result['experiments'] = experiment_view(memory)
        for todo in reversed(state.todos):
            previous = (todo.error or {}).get('details', {}).get('candidate', {})
            if 'recent_attempts' in previous:
                # Historical operations are context, never current acceptance proof.
                result['recent_attempts'] = previous['recent_attempts'][-8:]
                if previous.get('continuity'):
                    result['continuity'] = previous['continuity']
                break
        return result

    def _reflection_actions(self) -> list[dict[str, Any]]:
        """Expose actual active tool ownership within the selected skill to reflection."""
        allowed = getattr(self.selected_skill, "allowed_tools", None)
        tools = {spec.name for spec in self.agent.registry.list_tools(include_aliases=False)
                 if not spec.name.startswith(("hls4ml.", "fallback.", "graph_rewrite."))
                 and getattr(spec, "dag_entrypoint", True)
                 and (allowed is None or spec.name in allowed)}
        owners: dict[str, list[str]] = {}
        for specialist in self.specialist_router.list_specialists():
            for name in specialist.get("allowed_tools", []):
                owners.setdefault(name, []).append(specialist["name"])
        from ..llm.plan_contract import PROJECT_ACTIONS
        semantics = {a['assigned_tool']:a['effect'] for a in PROJECT_ACTIONS}
        return [{"assigned_tool": name, "assigned_specialist": owner,
                 **({'effect':semantics[name]} if name in semantics else {})}
                for name in sorted(tools) for owner in owners.get(name, [None])]

    def _validate_reflection_todo(self, todo_spec: dict[str, Any], *, require_entrypoint: bool = True) -> dict[str, Any]:
        """Implement the internal _validate_reflection_todo helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            todo_spec: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        errors: list[str] = []
        tool_name = todo_spec.get("assigned_tool")
        specialist_name = todo_spec.get("assigned_specialist")
        tools = {spec.name: spec for spec in self.agent.registry.list_tools()}
        specialist_specs = {item["name"]: item for item in self.specialist_router.list_specialists()}
        if tool_name and tool_name not in tools:
            errors.append(f"Unknown tool: {tool_name}")
        if tool_name in tools and require_entrypoint and not tools[tool_name].dag_entrypoint:
            errors.append(f"Specialist-local tool {tool_name} cannot be scheduled as a DAG entrypoint.")
        allowed_tools = getattr(self.selected_skill, "allowed_tools", None)
        allowed_specialists = getattr(self.selected_skill, "allowed_specialists", None)
        if tool_name and allowed_tools is not None and tool_name not in allowed_tools:
            errors.append(f"Tool {tool_name} is outside the selected Skill contract.")
        if specialist_name and allowed_specialists is not None and specialist_name not in allowed_specialists:
            errors.append(f"Specialist {specialist_name} is outside the selected Skill contract.")
        if str(tool_name or "").startswith(("hls4ml.", "fallback.", "graph_rewrite.")):
            errors.append("Recovery cannot reactivate a retired implementation path.")
        if specialist_name and specialist_name not in specialist_specs:
            errors.append(f"Unknown specialist: {specialist_name}")

        private_tool_owners: dict[str, list[str]] = {}
        for name, spec in specialist_specs.items():
            for allowed_tool in spec.get("allowed_tools", []):
                private_tool_owners.setdefault(allowed_tool, []).append(name)
        if tool_name in private_tool_owners and not specialist_name:
            errors.append(
                f"Specialist-private tool {tool_name} must be delegated to one of {private_tool_owners[tool_name]}."
            )
        if specialist_name and tool_name and specialist_name in specialist_specs:
            allowed_tools = set(specialist_specs[specialist_name].get("allowed_tools", []))
            if tool_name not in allowed_tools:
                errors.append(
                    f"Tool {tool_name} is outside allowed_tools for specialist {specialist_name}."
                )
        return {"status": "invalid" if errors else "valid", "errors": errors}
