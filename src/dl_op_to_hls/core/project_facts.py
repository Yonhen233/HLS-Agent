"""Small measured facts shared across roles; prose and large artifacts stay separate."""
from copy import deepcopy

from .prompt_projection import project_payload, source_reference


def work_context(value):
    """One derived coordinate map, never another mutable task ledger.

    Roles keep their capability-scoped content. These pointers distinguish
    measured facts, ongoing work and author interpretation without copying them.
    """
    import hashlib
    from .context_lifecycle import stable_json
    active = value.get('active_work') or value
    prefix = '/active_work' if value.get('active_work') else ''
    measured = active.get('measured_evidence') or {}
    note = ((active.get('continuity') or {}).get('work_summary') or
            (active.get('expert_interpretation') or {}).get('value'))
    identity = {'revision': active.get('revision') or (value.get('candidate') or {}).get('revision'),
        'receipts': [c.get('receipt_sha256') for c in measured.get('checks', [])],
        'author_memory': note}
    pointers = {k:prefix+'/'+k for k in ('measured_evidence', 'working_set', 'local_work',
        'continuity', 'expert_interpretation', 'planner_instruction', 'return_requested') if k in active}
    return {'version':1, 'basis_sha256':hashlib.sha256(stable_json(identity).encode()).hexdigest(),
        'revision':identity['revision'], 'locations':pointers,
        'rule':'Measurements are receipt-backed facts. Local work is pending investigation. Author notes and predictions are interpretations, never acceptance. Use complete active dependencies; archives are optional history.'}


def measured_checks(events, context):
    """No derived passing-case count or causal claim. Each row retains receipt identity."""
    checks = [e for e in events if e.get('tool') == 'project.check']
    source = source_reference(checks, context, 'measured_checks')
    source['planner_read'] = {'action': 'read', 'query': {'reference': source['sha256'], 'pointer': '', 'offset': 0, 'limit': 8}}
    if context.get('todo_id') and context.get('run_dir'):
        from .observation_store import ObservationStore, encode, OBSERVATION_POLICY
        # Do not enlarge the existing source limit to support an accumulating list.
        if len(encode(checks)) <= OBSERVATION_POLICY['max_source_bytes']:
            source['expert_read'] = {'reference': ObservationStore(context).seal(checks), 'pointer': '',
                                     'format': 'inspect', 'item_offset': 0, 'item_limit': 8}
        else:
            source['expert_read_unavailable'] = 'Full collection exceeds the existing source bound; individual receipt references remain in the experiment history.'
    rows = []
    for index, event in enumerate(checks):
        diagnostic = event.get('diagnostic') or {}
        row = {k: deepcopy(event[k]) for k in
               ('id', 'revision', 'stage', 'passed', 'receipt_sha256', 'comparison_scope') if k in event}
        row['source_pointer'] = '/' + str(index)
        row['observations'] = {
            'mismatches': {'value': diagnostic.get('mismatch_count'), 'unit': 'mismatched_elements'},
            'test_cases': {'value': diagnostic.get('test_cases'), 'unit': 'test_calls'}}
        metrics = event.get('metrics') or {}
        if metrics:
            row['metrics'] = project_payload(metrics, context, 'check_metrics', 250)
        rows.append(row)
    selected = rows[-8:]
    return {'kind': 'measured_tool_receipts', 'checks_total': len(rows),
            'selected_count': len(selected), 'omitted_count': len(rows) - len(selected),
            'selection': 'latest_eight_in_chronological_order', 'checks': selected,
            'source': source, 'interpretation_certified': False,
            'units_rule': 'Mismatch elements and test calls are different units; do not subtract them. Null means unavailable.'}


def checkpoint_view(packet, context):
    """Keep mandatory measured evidence inline before paging author notes/artifacts."""
    original = source_reference(packet, context, 'expert_work_checkpoint')
    value = deepcopy(packet)
    value['measured_evidence'] = measured_checks(value.pop('check_trend', []), {**context, 'todo_id': packet['todo_id']})
    value['checkpoint_source'] = original
    summary = value.pop('work_summary', None)
    coverage = {'based_on_revision': (summary or {}).get('revision'), 'current_revision': packet.get('revision'),
        'covered_receipts': (summary or {}).get('receipt_count'), 'current_receipts': packet.get('receipt_count'),
        'interpretation_certified': False,
        'instruction': 'A retained interpretation may predate later measurements. Check current receipts; a revision change alone does not disprove every prior observation.'}
    value['expert_interpretation'] = {'kind': 'author_working_memory', 'certified': False,
        'coverage': coverage,
        'value': deepcopy(summary)}
    value['work_context'] = work_context(value)
    # This is an in-process work handoff, not a model request. The receiving
    # role meters its whole system/schema/context together. A nested 4000-token
    # quota can discard the very note needed to interpret surviving receipts.
    return value
