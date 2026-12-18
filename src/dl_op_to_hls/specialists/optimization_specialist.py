"""specialists layer implementation for optimization_specialist.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

from typing import Any

from .base import BaseSpecialist
from .context import ContextEnvelope
from .result import SpecialistResult


class OptimizationSpecialist(BaseSpecialist):
    """Coordinate OptimizationSpecialist within the optimization_specialist boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    name = "OptimizationSpecialist"
    description = "Generates latency/resource/timing suggestions from metrics and scoped memory summaries."
    from ..core.role_capabilities import ROLE_TOOLS
    allowed_tools = list(ROLE_TOOLS['OptimizationSpecialist'])

    def can_handle(self, todo) -> bool:
        """Execute can_handle at the optimization_specialist boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            todo: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        return bool(todo.assigned_tool and todo.assigned_tool.startswith("suggestion."))

    def handle(self, envelope: ContextEnvelope, tool_registry, permission_gate) -> SpecialistResult:
        """Execute handle at the optimization_specialist boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            envelope: Value supplied by the caller and validated by the surrounding schema.
            tool_registry: Value supplied by the caller and validated by the surrounding schema.
            permission_gate: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        scoped = envelope.scoped_state
        observations: list[dict[str, Any]] = []
        memory_args = {"task": (scoped.get("state_summary") or {}).get("task") or envelope.task_summary, "defer_packing": True}
        if self.runtime_context.get("memory_incident"):
            memory_args["failure"] = self.runtime_context["memory_incident"]
        memory_decision = self._local_react_step(
            envelope,
            observations,
            "memory.retrieve_context",
            memory_args,
            force_deterministic=True,
        )
        if memory_decision["decision"] == "mark_blocked":
            return self._finalize_result(envelope, self._blocked_result_from_decision(envelope, observations, memory_decision))
        if memory_decision["decision"] == "mark_failed":
            return self._finalize_result(envelope, self._failed_result_from_decision(envelope, observations, memory_decision))
        memory_action = memory_decision.get("action") or {}
        memory_result = self._call_tool(
            memory_action.get("tool_name") or memory_action.get("tool") or "memory.retrieve_context",
            memory_action.get("arguments") or memory_args,
            envelope,
            tool_registry,
            permission_gate,
        )
        from ..memory.context import select_context
        rag_context = select_context(memory_args["task"], list(scoped.get("rag_context") or []) + memory_result.get("results", []),
                                     2200, self.runtime_context.get("memory_incident"))[0]
        suggest_args = {
            "state": scoped.get("state_summary", {}),
            "report": scoped.get("report") or {},
            "rag_context": rag_context,
            "objective": scoped.get("objective"),
        }
        suggest_decision = self._local_react_step(
            envelope,
            observations,
            "suggestion.suggest_optimization",
            suggest_args,
            force_deterministic=True,
        )
        if suggest_decision["decision"] == "mark_blocked":
            return self._finalize_result(envelope, self._blocked_result_from_decision(envelope, observations, suggest_decision))
        if suggest_decision["decision"] == "mark_failed":
            return self._finalize_result(envelope, self._failed_result_from_decision(envelope, observations, suggest_decision))
        suggest_action = suggest_decision.get("action") or {}
        suggest_result = self._call_tool(
            suggest_action.get("tool_name") or suggest_action.get("tool") or "suggestion.suggest_optimization",
            suggest_action.get("arguments") or suggest_args,
            envelope,
            tool_registry,
            permission_gate,
        )
        artifacts = []
        if suggest_result.get("path"):
            artifacts.append({"type": "suggestions", "path": suggest_result["path"]})
        memory_candidates = [
            {
                "kind": "optimization",
                "key": f"optimization.{envelope.run_id}.{envelope.todo_id}",
                "summary": "Optimization suggestions were generated from current metrics and scoped memory.",
                "value": {"suggestions": suggest_result.get("suggestions", []), "objective": scoped.get("objective")},
            }
        ]
        result_status = suggest_result.get("status")
        specialist_status = "success" if result_status == "success" else "skipped" if result_status == "skipped" else "failed"
        specialist_result = SpecialistResult(
            specialist_name=self.name,
            todo_id=envelope.todo_id,
            status=specialist_status,
            summary=(
                suggest_result.get("reason")
                if result_status == "skipped"
                else "Generated optimization suggestions based on current metrics and retrieved memories."
            ),
            observations=[
                *observations,
                {"tool": "memory.retrieve_optimization_rules", "result": self._compress_result(memory_result)},
                {"tool": "suggestion.suggest_optimization", "result": self._compress_result(suggest_result)},
            ],
            metrics={"suggestions": suggest_result.get("suggestions", [])},
            artifacts=artifacts,
            errors=[suggest_result["error"]] if suggest_result.get("error") else [],
            memory_candidates=memory_candidates,
        )
        return self._finalize_result(envelope, specialist_result)

    def _compress_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Implement the internal _compress_result helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            result: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        return {key: value for key, value in result.items() if key not in {"markdown", "stdout", "stderr", "raw_log"}}
