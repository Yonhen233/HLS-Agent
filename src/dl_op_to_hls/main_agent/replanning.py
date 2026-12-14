"""Prepare a replacement DAG without modifying the live graph or completed work."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone

from .todo import TodoItem, TodoList


def prepare_replan(current: TodoList, specs: list[dict], *, revision: int) -> TodoList:
    """Keep completed evidence and replace unfinished nodes after strict DAG checks."""
    if not specs or len(specs) > 64:
        raise ValueError("A replan needs between 1 and 64 replacement tasks")
    preserved = [deepcopy(t) for t in current.items]
    completed = {t.id: t for t in preserved if t.status == "completed"}
    titles = [s.get("title") for s in specs]
    if any(not isinstance(t, str) or not t.strip() for t in titles) or len(set(titles)) != len(titles):
        raise ValueError("Replacement titles must be nonempty and unique")
    ids = {title: f"replan_{revision}_{i + 1:03d}" for i, title in enumerate(titles)}
    if set(ids.values()) & {t.id for t in preserved}:
        raise ValueError("Replan revision would reuse existing task IDs")
    now = datetime.now(timezone.utc).isoformat()
    added = []
    for spec in specs:
        deps = spec.get("dependencies", [])
        if not isinstance(deps, list) or any(not isinstance(dep, str) for dep in deps):
            raise ValueError("Dependencies must be a list of task IDs or replacement titles")
        resolved = []
        for dep in deps:
            if dep in ids:
                resolved.append(ids[dep])
            elif dep in completed:
                resolved.append(dep)
            else:
                raise ValueError(f"Dependency is not completed or part of replacement DAG: {dep}")
        if not isinstance(spec.get("inputs", {}), dict):
            raise ValueError("Task inputs must be an object")
        added.append(TodoItem(id=ids[spec["title"]], title=spec["title"],
            description=spec.get("description", spec["title"]), status="pending",
            priority=int(spec.get("priority", len(added) + 1)), dependencies=resolved,
            assigned_tool=spec.get("assigned_tool"), assigned_specialist=spec.get("assigned_specialist"),
            inputs=deepcopy(spec.get("inputs", {})), outputs=None, error=None,
            context_scope={}, created_at=now, updated_at=now))
    graph = {t.id: t.dependencies for t in added}
    visiting, visited = set(), set()

    def visit(node):
        if node in visiting:
            raise ValueError("Replacement DAG contains a dependency cycle")
        if node in visited or node not in graph:
            return
        visiting.add(node)
        for dep in graph[node]:
            visit(dep)
        visiting.remove(node)
        visited.add(node)

    for node in graph:
        visit(node)
    for todo in preserved:
        if todo.status not in {"completed", "cancelled"}:
            todo.status = "cancelled"
            todo.error = {"message": f"Superseded by replan revision {revision}",
                          "previous_error": todo.error}
            todo.updated_at = now
    return TodoList(run_id=current.run_id, items=preserved + added)


def validate_mutation_dependencies(graph: TodoList) -> None:
    """Every replacement generation must lead to fresh verification and synthesis."""
    active = {t.id: t for t in graph.items if t.status != "cancelled"}

    def depends_on(item, ancestor, seen=None):
        seen = set() if seen is None else seen
        if item.id in seen:
            return False
        seen.add(item.id)
        return ancestor in item.dependencies or any(depends_on(active[d], ancestor, seen)
                 for d in item.dependencies if d in active)

    for item in active.values():
        if item.status != "pending" or item.assigned_tool not in {"llm.generate_candidate", "llm.generate_hls_candidate", "project.optimize"}:
            continue
        if item.assigned_tool == "project.optimize":
            if not any(t.status == "pending" and t.assigned_tool == "project.accept" and
                       t.assigned_specialist == "VerificationSpecialist" and depends_on(t, item.id) for t in active.values()):
                raise ValueError("Project mutation lacks downstream independent acceptance")
            continue
        verifiers = [t for t in active.values() if t.status == "pending" and
                     t.assigned_tool in {"verify_candidate.run", "verify.run_csim"} and depends_on(t, item.id)]
        if not verifiers:
            raise ValueError("New candidate lacks downstream independent verification")
        if not any(t.status == "pending" and t.assigned_tool == "vivado.run_csynth" and
                   any(depends_on(t, v.id) for v in verifiers) for t in active.values()):
            raise ValueError("New candidate lacks synthesis dependent on fresh verification")
