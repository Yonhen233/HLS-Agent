"""Evidence-scoped recovery of protocol incidents; historical errors stay in Trace."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json

POLICY = {'version': 1, 'resolution': 'replacement_completion_and_independent_revision_proof'}
KINDS = {'native_action_protocol', 'decision_regeneration_required', 'empty_output', 'incomplete_output'}


def scope_id(state):
    return hashlib.sha256(json.dumps({'run':state.run_id,'task':state.task}, sort_keys=True).encode()).hexdigest()


def attach_incident(error, state, todo, revision):
    value = deepcopy(error)
    details = value.get('details') or {}
    if (todo.assigned_tool != 'project.optimize' or state.task.get('task_type') != 'hls_project'
            or value.get('error_type') != 'LLMGenerationError' or value.get('recoverable') is not True
            or details.get('failure_kind') not in KINDS or not revision
            or value.get('source') not in {'llm.complete_action','llm.complete_json','llm.complete_text'}):
        return value
    attempt = 1 + sum((e.get('incident') or {}).get('origin_todo') == todo.id for e in state.errors if isinstance(e,dict))
    identity = {'run_id':state.run_id, 'origin_todo':todo.id, 'attempt':attempt,
                'revision':revision, 'scope':scope_id(state), 'requirement':'project.constraints_verified'}
    value['incident'] = {**identity, 'id':hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(),
                         'policy':POLICY, 'state':'open'}
    return value


def record_replacements(state, previous, replacement):
    """Runtime records validated graph replacement; a model cannot resolve errors."""
    old = [t.id for t in previous if t.status not in {'completed','cancelled'} and t.assigned_tool=='project.optimize']
    new = [t.id for t in replacement if t.status=='pending' and t.assigned_tool=='project.optimize']
    edges = state.telemetry.setdefault('incident_replacements', [])
    for origin in old:
        for target in new:
            edge = {'origin':origin,'replacement':target,'scope':scope_id(state)}
            if edge not in edges: edges.append(edge)


def resolve_incidents(state, verifier, proof, recorded):
    if (verifier.assigned_tool != 'project.accept' or verifier.assigned_specialist != 'VerificationSpecialist'
            or not proof.get('passed') or not recorded.get('passed') or not proof.get('revision')
            or proof['revision'] != recorded.get('revision')):
        return []
    tasks = {t.id:t for t in state.todos}
    def depends_on(node, ancestor, seen=None):
        seen = set() if seen is None else seen
        if node in seen or node not in tasks: return False
        seen.add(node)
        return ancestor in tasks[node].dependencies or any(depends_on(d,ancestor,seen) for d in tasks[node].dependencies)
    edges = state.telemetry.get('incident_replacements', [])
    scope = scope_id(state)
    resolved = []
    for error in state.errors:
        incident = error.get('incident') if isinstance(error,dict) else None
        if (not incident or error.get('resolved') or error.get('recoverable') is not True
                or error.get('error_type') != 'LLMGenerationError' or incident.get('scope') != scope
                or (error.get('details') or {}).get('failure_kind') not in KINDS):
            continue
        reachable = {incident['origin_todo']}
        for _ in range(len(edges)+1):
            expanded = reachable | {e['replacement'] for e in edges if e['origin'] in reachable and e['scope']==scope}
            if expanded == reachable: break
            reachable = expanded
        recovered = None
        for identity in sorted(reachable):
            task = tasks.get(identity)
            if (not task or task.status != 'completed' or task.assigned_tool!='project.optimize'
                    or not depends_on(verifier.id, identity)):
                continue
            for observation in (task.specialist_result or {}).get('observations',[]):
                result = observation.get('result') or {}
                completed = result.get('completion') or {}
                local = (bool(state.telemetry.get("project_coordination")) and result.get("milestone_met") is True
                         and isinstance(result.get("assignment"), dict)
                         and result["assignment"].get("milestone") in {"functional", "synthesis", "metric"})
                if (observation.get('tool') == 'project.optimize' and (completed.get('passed') or local)
                        and completed.get('revision') == proof['revision']):
                    recovered = task.id
        if not recovered: continue
        timestamp = datetime.now(timezone.utc).isoformat()
        error.update(resolved=True, resolved_at=timestamp, resolved_by_todo_id=verifier.id,
            resolution='Scoped replacement completed and independent acceptance passed for the same revision.')
        incident.update(state='resolved', replacement_todo=recovered, verifier_todo=verifier.id,
                        resolution_revision=proof['revision'], resolved_at=timestamp)
        resolved.append(error)
    return resolved
