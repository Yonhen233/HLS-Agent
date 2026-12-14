"""Advisory action follow-through, resolved only by committed tool evidence.

This never dispatches a reviewer's action. The executor still chooses actions
through its normal protocol and Gateway; unhandled advice becomes a handoff.
"""
from copy import deepcopy

from .experiment_memory import digest


OPEN = {'pending', 'executing'}


def current_action(memory):
    rows = memory.get('diagnostic_actions', [])
    return rows[-1] if rows else None


def propose_action(memory, review, *, revision, todo_id, turn):
    action = review.get('next_action')
    if review.get('decision') not in {'continue', 'change_strategy'} or not action:
        return
    prior = current_action(memory)
    if prior and prior['status'] in OPEN | {'blocked'}:
        # Repeating/rewording advice or starting another Todo cannot replace
        # an outstanding action or reset its decision opportunities.
        raise ValueError('Unresolved diagnostic action cannot be overwritten')
    row = {'action': deepcopy(action), 'revision': revision, 'todo_id': todo_id,
           'turn': turn, 'status': 'pending', 'decisions': [], 'receipt': None}
    row['id'] = digest({'action': action, 'revision': revision, 'todo_id': todo_id,
                        'turn': turn, 'ordinal': len(memory.get('diagnostic_actions', []))})
    memory.setdefault('diagnostic_actions', []).append(row)


def record_action_decision(memory, program_id, decision):
    """Persist with native intent, before effects; replay is not a new turn."""
    row = current_action(memory)
    if not row or row['status'] not in OPEN or program_id in row['decisions']:
        return
    row['decisions'].append(program_id)
    calls = decision.get('requests', []) if decision.get('action') == 'batch_tool_calls' else [decision]
    if any({'tool': c.get('tool'), 'arguments': c.get('arguments', {})} == row['action'] for c in calls):
        row['status'] = 'executing'


def record_action_receipt(memory, record, *, revision_before):
    row = current_action(memory)
    if not row:
        return
    receipt = {'call_id': record['call_id'], 'sha256': digest(record),
               'tool': record['tool'], 'revision_before': revision_before,
               'revision': record['result'].get('revision')}
    if row.get('receipt') and row['receipt']['call_id'] == receipt['call_id']:
        if row['receipt'] != receipt:
            raise ValueError('Diagnostic action receipt identity/hash conflict')
        return
    if row['status'] not in OPEN:
        return
    result = record['result']
    exact = {'tool': record['tool'], 'arguments': record.get('arguments', {})} == row['action']
    patch = (record['tool'] == 'project.patch' and result.get('status') == 'success'
             and result.get('revision') and result['revision'] != revision_before
             and not result.get('reused'))
    check = (record['tool'] == 'project.check' and result.get('revision')
             and result.get('stage') in {'csim', 'csynth'} and type(result.get('passed')) is bool
             and result.get('status') in {'success', 'failed'})
    observed = check or (result.get('status') == 'success'
                        and (record['tool'] != 'project.patch' or patch))
    if exact:
        row.update(status='executed' if observed else 'blocked', receipt=receipt,
                   resolution='committed_requested_action' if observed else 'requested_action_failed_or_had_no_effect')
    elif revision_before == row['revision']:
        # A real revision change or a first check on this revision is an
        # auditable alternative experiment, not proof that the task passed.
        event = next((e for e in memory['events'] if e['id'] == record['call_id']), {})
        new_check = check and not event.get('repeat_revision', True)
        if patch or new_check:
            row.update(status='replaced', receipt=receipt, resolution='committed_alternative_experiment',
                       replacement={'tool': record['tool'], 'arguments': deepcopy(record.get('arguments', {}))})


def action_handoff(memory, interval):
    row = current_action(memory)
    if not row:
        return None
    if row['status'] == 'blocked' or row['status'] in OPEN and len(row['decisions']) >= interval:
        return {'reason': 'diagnostic_action_blocked' if row['status'] == 'blocked' else 'diagnostic_action_not_followed',
                'action_id': row['id'], 'revision': row['revision'], 'status': row['status'],
                'decision_opportunities': len(row['decisions']), 'receipt': deepcopy(row['receipt']),
                'automatic_resume_allowed': False,
                'required_resolution': 'Owner review of unresolved advisory action and actual tool receipts. Further reads, a new Todo or a new hypothesis cannot reset follow-through.'}
    return None


def action_view(memory):
    row = current_action(memory)
    if not row:
        return None
    return {k: deepcopy(v) for k, v in row.items() if k != 'decisions'} | {
        'decision_opportunities': len(row['decisions']),
        'instruction': 'Advice is not tool authority. Execute via the declared action protocol, choose a verifiable alternative experiment, or hand off a blocked action. Repeated unrelated reads do not resolve it.'}
