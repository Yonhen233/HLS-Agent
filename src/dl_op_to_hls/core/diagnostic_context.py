"""Bounded advisory views; canonical plans and native action messages stay intact."""
from copy import deepcopy

from .observation_store import READER_TOOL, encode


DIAGNOSTIC_CONTEXT_POLICY = {'version': 1, 'inline_action_bytes': 1024,
                             'text_characters': 512, 'items': 8, 'depth': 8}


def _reference(value, store, pointer=''):
    return {'reference': store.seal(value), 'pointer': pointer, 'reader': READER_TOOL}


def _bounded(value, store, depth=0):
    """Only advisory text is previewed; full values remain in the same task scope."""
    policy = DIAGNOSTIC_CONTEXT_POLICY
    if isinstance(value, str) and len(value) > policy['text_characters']:
        return {'preview': value[:policy['text_characters']], 'truncated': True,
                'characters': len(value), 'full_value': _reference(value, store)}
    if isinstance(value, (dict, list)) and depth >= policy['depth']:
        return {'truncated': True, 'items': len(value), 'full_value': _reference(value, store)}
    if isinstance(value, list):
        if len(value) > policy['items']:
            return {'preview': [_bounded(v, store, depth+1) for v in value[:policy['items']]],
                    'truncated': True, 'items': len(value), 'full_value': _reference(value, store)}
        return [_bounded(v, store, depth+1) for v in value]
    if isinstance(value, dict):
        return {k: _bounded(v, store, depth+1) for k, v in value.items()}
    return deepcopy(value)


def project_diagnostics(payload, store):
    """Page large advice, never native messages, receipts, current facts or authority."""
    result = deepcopy(payload)
    experiments = result.get('experiments', {})
    row = experiments.get('diagnostic_action') or {}
    row_action = row.get('action')
    shared = {}

    def action_view(action, revision):
        if not isinstance(action, dict) or 'arguments' not in action:
            return deepcopy(action)
        if len(encode(action)) <= DIAGNOSTIC_CONTEXT_POLICY['inline_action_bytes']:
            return deepcopy(action)
        ref = store.seal(action)
        if ref not in shared:
            shared[ref] = {'tool': action.get('tool'), 'advisory_only': True,
                'action_id': row.get('id') if action == row_action else None,
                'revision': revision, 'action_sha256': ref,
                'full_action': {'reference': ref, 'pointer': '', 'reader': READER_TOOL},
                'arguments_reference': {'reference': ref, 'pointer': '/arguments', 'reader': READER_TOOL},
                'argument_fields': list(action['arguments']),
                'instruction': 'Read exact arguments through this scoped reference before choosing a native action. This advice is not an executable tool call or a receipt.'}
        # Content can be shared across revisions; the advisory identity cannot.
        view = deepcopy(shared[ref])
        view['revision'] = revision
        view['action_id'] = row.get('id') if action == row_action and revision == row.get('revision') else None
        return view

    if row:
        row['action'] = action_view(row_action, row.get('revision'))
        experiments['diagnostic_action'] = _bounded(row, store)
    diagnosis = experiments.get('diagnosis')
    if isinstance(diagnosis, dict):
        pending = diagnosis.get('pending_experiment')
        if isinstance(pending, dict):
            pending['action'] = action_view(pending.get('action'), pending.get('revision'))
        experiments['diagnosis'] = _bounded(diagnosis, store)
    review = result.get('progress_review')
    if isinstance(review, dict):
        # The proposal diagnosis is already represented by the persistent board.
        # Retain a precise reference instead of duplicating all its evidence/text.
        if review.get('diagnosis'):
            review['diagnosis'] = {'full_value': _reference(review['diagnosis'], store),
                                   'current_state': 'experiments.diagnosis', 'advisory_only': True}
        review['next_action'] = action_view(review.get('next_action'), row.get('revision'))
        result['progress_review'] = _bounded(review, store)
    return result
