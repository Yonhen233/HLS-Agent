"""schemas layer implementation for hls_project_schema.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

from ..core.design_objectives import normalize_objective_mode


def normalize_hls_project_task(task: dict) -> dict:
    """Execute normalize_hls_project_task at the hls_project_schema boundary.

    This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

    Args:
        task: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    normalized = dict(task)
    normalized["objective"] = normalize_objective_mode(task.get("objective", "resource"), default="resource")
    normalized.setdefault("name", "existing_hls_project")
    if task.get('project_contract'):
        from ..core.project_requirements import compile_project_contract
        normalized['project_contract'] = compile_project_contract(task)
        unknown = normalized['project_contract']['compiled_requirements']['unverified_required']
        if unknown:
            boundary = dict(normalized.get('capability_boundary') or {
                'kind': 'unverified_project_requirements', 'decision': 'needs_requirement_checker',
                'reasons': []})
            boundary['reasons'] = list(dict.fromkeys([*boundary.get('reasons', []),
                *[f'Required project constraint has no reliable checker: {name}' for name in unknown]]))
            boundary['unverified_project_requirements'] = unknown
            normalized['capability_boundary'] = boundary
    return normalized
