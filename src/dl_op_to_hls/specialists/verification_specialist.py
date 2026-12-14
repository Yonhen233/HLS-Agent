"""specialists layer implementation for verification_specialist.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BaseSpecialist
from .context import ContextEnvelope
from .result import SpecialistResult


class VerificationSpecialist(BaseSpecialist):
    """Coordinate VerificationSpecialist within the verification_specialist boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    name = "VerificationSpecialist"
    description = "Verifies generated HLS candidates through explicit mock or real Vivado-backed verification modes."
    from ..core.role_capabilities import ROLE_TOOLS
    allowed_tools = list(ROLE_TOOLS['VerificationSpecialist'])

    def can_handle(self, todo) -> bool:
        """Execute can_handle at the verification_specialist boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            todo: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        return bool(todo.assigned_tool and (todo.assigned_tool.startswith("verify") or todo.assigned_tool == "project.accept"))

    def handle(self, envelope: ContextEnvelope, tool_registry, permission_gate) -> SpecialistResult:
        """Execute handle at the verification_specialist boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            envelope: Value supplied by the caller and validated by the surrounding schema.
            tool_registry: Value supplied by the caller and validated by the surrounding schema.
            permission_gate: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if envelope.task_summary.get("assigned_tool") == "project.accept":
            return self._accept_project(envelope, tool_registry, permission_gate)
        scoped = envelope.scoped_state
        run_dir = Path(self.runtime_context.get("run_dir", "."))
        observations: list[dict[str, Any]] = []
        args = {
            "candidate_dir": scoped.get("candidate_dir"),
            "report_dir": str(run_dir / "reports"),
            "force_fail": bool(scoped.get("force_fail")),
            "top_function": scoped.get("top_function"),
            "part": scoped.get("part"),
            "clock_period": scoped.get("clock_period"),
            "candidate_contract": scoped.get("candidate_contract") or {},
            "tolerance": scoped.get("tolerance", 0.0),
        }
        args.update({key: value for key, value in (scoped.get("todo_inputs") or {}).items() if value is not None})
        trusted_args = {key: value for key, value in {
            "candidate_dir": scoped.get("candidate_dir"),
            "report_dir": str(run_dir / "reports"),
            "top_function": scoped.get("top_function"),
            "part": scoped.get("part"), "clock_period": scoped.get("clock_period"),
            "candidate_contract": scoped.get("candidate_contract"),
        }.items() if value is not None}
        args.update(trusted_args)
        decision = self._local_react_step(envelope, observations, "verify_candidate.run", args)
        if decision["decision"] == "mark_blocked":
            return self._finalize_result(envelope, self._blocked_result_from_decision(envelope, observations, decision))
        if decision["decision"] == "mark_failed":
            return self._finalize_result(envelope, self._failed_result_from_decision(envelope, observations, decision))
        action = decision.get("action") or {}
        result = self._call_tool(
            action.get("tool_name") or action.get("tool") or "verify_candidate.run",
            {**(action.get("arguments") or args), **trusted_args},
            envelope,
            tool_registry,
            permission_gate,
        )
        status = "success" if result.get("status") == "verified" else "failed"
        errors = [result["error"]] if result.get("error") else []
        metrics = result.get("report") if result.get("report") else None
        receipt = result.get("evidence_receipt")
        if metrics is not None and receipt is not None:
            metrics = {**metrics, "evidence_receipt": receipt}
        verification = None
        artifacts = []
        if status == "success":
            verification = {
                "status": "verified",
                "passed": True,
                "mode": "golden_testbench",
                "csim_executed": True,
                "log_path": (result.get("csim") or {}).get("log_path"),
                "independent_reference": result.get("independent_reference"),
                "evidence_receipt": receipt,
                "comparison": None,
            }
            report_path = (result.get("csynth") or {}).get("report_path")
            if report_path:
                artifacts.append({"type": "vivado_report", "path": report_path})
        memory_candidates = []
        if status == "success":
            memory_candidates.append(
                {
                    "kind": "implementation",
                    "key": f"implementation.{envelope.run_id}.{envelope.todo_id}",
                    "summary": "Candidate passed verification.",
                    "value": {"candidate_dir": scoped.get("candidate_dir"), "verification": result},
                }
            )
        specialist_result = SpecialistResult(
            specialist_name=self.name,
            todo_id=envelope.todo_id,
            status=status,
            summary="Candidate passed configured verification." if status == "success" else "Candidate verification failed.",
            observations=[*observations, {"tool": "verify_candidate.run", "result": result}],
            metrics=metrics,
            artifacts=artifacts,
            errors=errors,
            memory_candidates=memory_candidates,
            verification=verification,
        )
        return self._finalize_result(envelope, specialist_result)

    def _accept_project(self, envelope, tool_registry, permission_gate):
        from ..core.errors import build_error
        checks_run = []
        inbox = self.runtime_context.get('project_inbox')
        assignment = envelope.scoped_state.get('todo_inputs', {})
        stage_only = assignment.get('stage', 'csim') if assignment.get('intent') == 'stage_check' else None
        if self.runtime_context.get("project_coordination"):
            from ..core.project_workspace import project_service
            from ..core.project_control import bound_contract
            bound_contract(self.runtime_context, assignment, role=self.name, identifier=envelope.todo_id,
                           allowed_tools=envelope.allowed_tools)
            workspace = project_service(self.runtime_context)
            original = workspace.accept()
            if any(original.get(stage, {}).get("reason") == "Build evidence is missing or modified"
                   for stage in ("csim", "csynth")):
                from ..core.errors import AgentRuntimeError
                raise AgentRuntimeError(build_error("ProjectEvidenceIntegrityError",
                    "Current revision evidence changed", recoverable=False, source="project.accept"))
            for stage in ("csim", "csynth"):
                if stage_only == 'csim' and stage != 'csim':
                    continue
                current = workspace.accept()
                if current["revision"] != original["revision"]:
                    raise ValueError("Candidate changed during independent verification")
                if stage == "csynth" and not current["csim"].get("passed"):
                    break
                if current[stage]:
                    continue
                result = self._call_tool("project.check", {"stage": stage}, envelope, tool_registry, permission_gate)
                checks_run.append({"tool": "project.check", "result": result})
                if result.get("error") or not result.get("passed"):
                    break
        proof = self._call_tool("project.accept", {}, envelope, tool_registry, permission_gate)
        if self.runtime_context.get("project_coordination") and not proof.get("error") and proof.get("revision") != original["revision"]:
            raise ValueError("Independent acceptance returned a different candidate revision")
        passed = not stage_only and proof.get("status") == "verified" and proof.get("passed") is True
        stage_passed = bool(stage_only and proof.get(stage_only, {}).get('passed') is True
                            and proof[stage_only].get('revision') == proof.get('revision'))
        values = proof.get("metrics") or {}
        report = {"status": "success" if passed or stage_passed else "failed", "latency": {"max": values.get("latency_cycles")},
                  "resources": {k: values.get(k) for k in ("dsp", "bram_18k", "lut", "ff")},
                  "timing": {"met": proof.get("checks", {}).get("estimated_clock_ns", False),
                             "estimated_clock_period": values.get("estimated_clock_ns")},
                  "project_contract_evidence": proof}
        failures = [row["result"]["error"] for row in checks_run if row["result"].get("error")]
        if proof.get("error"):
            failures.append(proof["error"])
        classification = "evidence_incomplete"
        if passed:
            classification = "verified"
        elif failures or any(item["result"].get("status") in {"timeout", "error", "cancelled"} for item in checks_run):
            classification = "tool_failure"
        else:
            stage_failures = [proof[s]["failure_class"] for s in ("csim", "csynth") if proof.get(s, {}).get("failure_class")]
            if stage_failures:
                classification = stage_failures[0]
            elif any(row["status"] == "failed" for row in proof.get("requirement_coverage", {}).get("requirements", [])):
                classification = "design_failed"
        report["validation_outcome"] = 'stage_passed' if stage_passed else classification
        if self.runtime_context.get('project_coordination'):
            from ..core.project_control import assignment_result
            report['assignment_result'] = assignment_result(assignment['binding'], lifecycle='returned',
                goal_met=passed or stage_passed, revision=proof.get('revision'), reason=report['validation_outcome'],
                evidence={'checks': checks_run, 'acceptance_receipt': proof.get('evidence_receipt'),
                          'scope': 'stage_check' if stage_only else 'acceptance'},
                kind='completed' if passed or stage_passed else 'technical_blocker',
                goal_scope='stage_check' if stage_only else 'independent_acceptance')
            # Verification is deterministic receipt evaluation: do not invent an authored note.
            report['assignment_result']['summary_freshness'] = 'not_applicable'
        inbox_observations = []
        if inbox is not None and 'agent.inbox' in envelope.allowed_tools:
            # The deterministic verifier records peer context separately from its acceptance proof.
            inbox_observations.append({'tool': 'agent.inbox', 'result': self._call_tool(
                'agent.inbox', {}, envelope, tool_registry, permission_gate)})
        result = SpecialistResult(specialist_name=self.name, todo_id=envelope.todo_id,
            status="success" if passed or stage_passed else "failed", summary=(f"Independent {stage_only} stage completed; final acceptance remains separate." if stage_passed else
                "Current project revision independently accepted." if passed else "Current project revision lacks valid acceptance evidence."),
            observations=[*checks_run, {"tool": "project.accept", "result": proof}, *inbox_observations], metrics=report,
            verification={"status": "verified" if passed else "failed", "passed": passed,
                          "scope": 'stage_check' if stage_only else 'acceptance', "stage": stage_only,
                          "mode": "pinned_project_testbench", "csim_executed": bool(proof.get("csim", {}).get("artifacts")),
                          "project_contract_evidence": proof},
            errors=failures or ([] if passed or stage_passed else [build_error("VerificationFailedError", "Project acceptance failed.", recoverable=True, source="project.accept").to_dict()]))
        return self._finalize_result(envelope, result)
