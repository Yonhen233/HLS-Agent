"""Pin a least-privilege playbook to a Todo without widening run authority."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json


def skill_digest(skill) -> str:
    fields = asdict(skill)
    if not fields.get("role_playbooks"):
        fields.pop("role_playbooks", None)  # preserve historical playbook digests
    return hashlib.sha256(json.dumps(fields, sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()


def bind_task_skill(registry, todo, parent, *, has_report=False, task=None):
    """Choose guidance by actual tool/role; persisted bindings fail closed on drift."""
    scope = dict(todo.context_scope or {})
    pinned = scope.get("task_skill")
    if pinned:
        skill = registry.get(pinned["name"], pinned["version"])
        if skill.status != "approved" or skill_digest(skill) != pinned["digest"]:
            raise ValueError("Pinned task skill changed; resume requires the original contract")
        if todo.assigned_tool and todo.assigned_tool not in pinned["allowed_tools"]:
            raise ValueError("Todo tool changed after its skill was pinned")
        if pinned.get("specialist") != todo.assigned_specialist:
            raise ValueError("Todo specialist changed after its skill was pinned")
        if parent and not set(pinned["allowed_tools"]).issubset(parent.allowed_tools):
            raise ValueError("Pinned task skill exceeds current run authority")
        if not set(pinned["allowed_tools"]).issubset(skill.allowed_tools):
            raise ValueError("Pinned tools exceed the task skill contract")
        return skill
    if parent is None or not todo.assigned_tool or not todo.assigned_specialist:
        return parent
    candidates = []
    from .applicability import applicable
    from ..core.role_capabilities import ROLE_TOOLS
    for listed in registry.list_skills():
        skill = registry.get(listed.name)  # honor release-pinned version
        if skill.status != "approved" or "safety_only" in skill.tags:
            continue
        if todo.assigned_tool not in skill.allowed_tools:
            continue
        if todo.assigned_specialist not in skill.allowed_specialists:
            continue
        if task is not None and not applicable(registry, skill, task, has_report=has_report,
                                              intent=(todo.inputs or {}).get('intent')):
            continue
        # Legacy callers without a task can only reuse their already selected parent;
        # they cannot select an unrelated narrow playbook by tool count.
        if task is None and skill.name != parent.name:
            continue
        candidates.append(skill)
    if not candidates:
        raise ValueError("No approved task skill covers the delegated tool and role")
    skill = max(candidates, key=lambda s: (registry._match_score(s, task or {}),
                                         s.intent == parent.intent, len(s.trigger.get('conditions', [])), s.name))
    allowed = sorted(set(parent.allowed_tools) & set(skill.allowed_tools) &
                     set(ROLE_TOOLS.get(todo.assigned_specialist, ())))
    if todo.assigned_tool not in allowed or todo.assigned_specialist not in parent.allowed_specialists:
        raise ValueError("Task skill cannot widen the parent run contract")
    scope["task_skill"] = {"name": skill.name, "version": skill.version,
                           "digest": skill_digest(skill), "allowed_tools": allowed,
                           "specialist": todo.assigned_specialist}
    limit = skill.context_policy.get("max_context_tokens")
    if limit:
        scope["max_context_tokens"] = min(int(scope.get("max_context_tokens", limit)), int(limit))
    todo.context_scope = scope
    return skill
