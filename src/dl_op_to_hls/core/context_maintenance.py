"""Durable, effect-free context maintenance owned by the execution Runtime.

The transport never chooses a phase. Failed drafts do not move a history cursor.
Author notes remain interpretations; fallback preserves facts without inventing one.
"""
from copy import deepcopy
import hashlib

from .context_lifecycle import stable_json
from .context_budget import CONTEXT_BUDGET_POLICY, pressure_policy

POLICY = {'version': 2, 'repair_attempts': 2, 'phase_owner': 'runtime',
          'fallback': 'receipt_state_and_prior_author_note', 'draft_preview_chars': 12000}


def execution_room(total, limit, growth=0):
    return total + max(0, growth) <= limit


def phase_system(phase):
    action = 'runtime_update_work_note' if phase == 'checkpoint' else 'runtime_return'
    return ('You are the same delegated expert at a completed tool boundary. This is an effect-free '
            'working-memory/return phase, not a new investigation or strategy decision. '
            f'Call only {action}. Preserve checked facts with their source locations and receipts; '
            'keep interpretations and uncertainty separate. Record the intended next step without executing it. '
            'The entire author note must fit 6000 characters; display previews are not complete sources. '
            'Never claim acceptance from a summary or infer facts from missing evidence. '
            'Use the supplied native function; no content or reasoning-to-action fallback.')


def choose_phase(state, system, payload, tools, limit):
    from ..llm.native_actions import estimate_messages, native_messages, native_snapshot, group_messages
    active = state.get('context_maintenance')
    if active:
        return active
    groups = state.get('protocol_groups', [])
    prompt = stable_json(native_snapshot(payload, groups))
    size = estimate_messages(native_messages(system, prompt, groups), tools)
    recent = [estimate_messages(group_messages([group]), []) - estimate_messages([], [])
              for group in groups[-CONTEXT_BUDGET_POLICY['growth_samples']:]
              if not any(c['function']['name'] in {'runtime_update_work_note', 'runtime_return'}
                         for c in group['assistant']['tool_calls'])]
    pressure = pressure_policy(size, limit, recent)
    # Recall is one return transaction, never a separate summary followed by return.
    phase = 'return' if state.get('return_requested') else 'checkpoint' if (
        bool(groups) and (len(groups) > CONTEXT_BUDGET_POLICY['recent_groups'] or pressure['hard_overflow'])
        and pressure['requested']) else None
    prior = state.get('context_maintenance_history', [])
    if (phase == 'checkpoint' and prior and prior[-1]['receipts'] == len(state['records'])
            and prior[-1]['status'] in {'committed', 'receipt_fallback'} and execution_room(size, limit)):
        # High water starts maintenance; the hard envelope admits the first
        # productive exchange after it. Do not immediately re-trigger against
        # the same receipts when the staged next window is already usable.
        return None
    if phase is None:
        return None
    boundary = {'turn': state['turn'], 'epoch': state['context_epoch'], 'receipts': len(state['records']),
                'revision': payload.get('candidate', {}).get('revision'), 'phase': phase}
    control = {**boundary, 'id': hashlib.sha256(stable_json(boundary).encode()).hexdigest(),
               'attempt': 0, 'failures': [], 'pressure': pressure, 'status': 'prepared'}
    state['context_maintenance'] = control
    return control


def phase_request(payload, control, store):
    """Incremental author update: prior note, new receipts, current dependencies.

    Closed reasoning remains in the journal; a maintenance phase never resends
    it as a second investigation. Repairs use this same bounded contract.
    """
    keys = ('goal', 'inputs', 'candidate', 'working_set', 'continuity', 'measured_evidence', 'history', 'receipt_delta',
            'local_work', 'context_memory', 'planner_instruction', 'return_requested', 'experiments')
    result = {k: deepcopy(payload[k]) for k in keys if k in payload}
    prior_turn = ((payload.get('continuity') or {}).get('work_summary') or {}).get('source_turn', -1)
    result['new_observations'] = [deepcopy(v) for v in payload.get('recent_observations', [])
                                  if v.get('turn', 0) > prior_turn]
    result['maintenance_scope'] = 'Update the prior complete note from new committed receipts and active work. Full prior reasoning is archived, not repeated.'
    if control['attempt']:
        result['maintenance_error'] = deepcopy(control['failures'][-1])
        result['repair_scope'] = 'Repair the author draft using retained facts. Preserve uncertainties. Do not investigate, execute actions, or certify acceptance.'
    result['context_control'] = {k: deepcopy(control[k]) for k in ('id', 'phase', 'attempt', 'pressure')}
    if control['phase'] == 'checkpoint':
        result['context_checkpoint'] = {'reason': 'context_pressure', 'instruction':
            'Only runtime_update_work_note is available. Save the current question, checked observations, uncertainties and intended next step. '
            'The entire note must fit 6000 characters. This preserves working memory, not proof; do not continue the investigation in this response.'}
    else:
        result['return_requested'] = result.get('return_requested') or {'reason': 'runtime_return_boundary'}
    return result


def record_failure(control, error, store):
    details = error.details or {}
    group = details.get('rejected_group')
    item = {'reason': error.message, 'effects': 'none', 'response_ref': details.get('response_ref')}
    if group:
        item['rejected_group'] = {'reference': store.seal(group), 'pointer': ''} if store else None
        calls = group['assistant']['tool_calls']
        item['drafts'] = [{'tool': c['function']['name'],
            'arguments': c['function']['arguments'][:POLICY['draft_preview_chars']],
            'complete': len(c['function']['arguments']) <= POLICY['draft_preview_chars']} for c in calls[:2]]
    control['failures'].append(item)
    control['attempt'] += 1
    control['status'] = 'repair' if control['attempt'] <= POLICY['repair_attempts'] else 'fallback'


def finish_phase(state, *, outcome):
    control = state.pop('context_maintenance', None)
    if control:
        state.setdefault('context_maintenance_history', []).append({**control, 'status': outcome})


def next_window(payload, state, store):
    from .context_lifecycle import active_observations, archive_view
    from .task_continuity import continuity_view
    result = deepcopy(payload)
    for key in ('context_control', 'context_checkpoint', 'maintenance_error', 'repair_scope', 'output_feedback'):
        result.pop(key, None)
    result['recent_observations'] = active_observations(state)
    result['continuity'] = continuity_view(state['continuity'], store)
    result['context_memory'] = archive_view(state, store)
    return result


def window_fits(payload, state, store, system, tools, limit):
    from ..llm.native_actions import estimate_messages, native_messages, native_snapshot
    view = next_window(payload, state, store)
    groups = state['protocol_groups']
    used = estimate_messages(native_messages(system, stable_json(native_snapshot(view, groups)), groups), tools)
    # Validate the actual next NORMAL request, including its full tool catalog.
    # Forecast growth chose the suffix; it must not become a second hard limit.
    return execution_room(used, limit)
