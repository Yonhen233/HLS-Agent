"""schemas layer implementation for task_schema.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

from typing import Any

from ..core.errors import AgentRuntimeError, build_error


def local_execution_budget(payload: dict[str, Any]) -> dict[str, int | None]:
    """Validate owner-supplied local limits; omitted limits preserve old defaults."""
    defaults = {"max_decisions": 12, "max_tool_calls": 24}
    value = payload.get("local_execution_budget", {})
    if not isinstance(value, dict) or set(value) - set(defaults):
        raise ValueError("local_execution_budget only accepts max_decisions and max_tool_calls")
    if any(limit is not None and (type(limit) is not int or limit <= 0) for limit in value.values()):
        raise ValueError("local_execution_budget limits must be positive integers or explicit null")
    return {**defaults, **value}


def load_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute load_task at the task_schema boundary.

    This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

    Args:
        payload: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    task_type = payload.get("task_type")
    if task_type not in {"model", "operator", "hls_project"}:
        raise AgentRuntimeError(
            build_error(
                "InvalidTaskError",
                "task_type must be one of model, operator, or hls_project.",
                recoverable=False,
                source="schemas.task_schema",
                suggested_action="Check the example JSON files and provide a supported task_type.",
                details={"task_type": task_type},
            )
        )
    local_execution_budget(payload)
    return payload

