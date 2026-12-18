"""Shared project contracts and read-only, run-scoped planner evidence access."""
from copy import deepcopy
import hashlib
import json
import re
from pathlib import Path

from .project_workspace import digest
from .prompt_projection import source_reference

INTENTS = ('investigation', 'implementation', 'experiment', 'stage_check', 'acceptance')
FEEDBACK_SCHEDULE = {'decision_interval': 4, 'expert_group_interval': 12,
                     'meaning': 'review opportunity, never a work or read quota'}
PLANNER_WORK_SCHEMA = {'type': 'object', 'additionalProperties': False, 'properties': {
    'strategy': {'type': 'string', 'maxLength': 1600},
    **{k: {'type': 'array', 'maxItems': 16, 'items': {'type': 'string', 'maxLength': 600}}
       for k in ('support', 'counterevidence', 'excluded_routes', 'open_questions', 'needed_evidence')},
    'next_decision_basis': {'type': 'string', 'maxLength': 1200}}}
QUERY_SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['reference'],
    'properties': {'reference': {'type': 'string', 'description': 'Exact sha256 of a supplied context source'},
                   'pointer': {'type': 'string'}, 'offset': {'type': 'integer', 'minimum': 0},
                   'limit': {'type': 'integer', 'minimum': 1, 'maximum': 64},
                   'search': {'type': 'string', 'maxLength': 200}}}


class PlannerReadError(ValueError):
    """A valid scoped source was selected with an invalid local selector."""


def proposal_identity(choice, *, revision, contract):
    """Include all semantic branch, assignment and contract fields, excluding prose rationale."""
    return digest({'decision': {k: v for k, v in choice.items() if k not in {'reason', 'work_state', 'plan_update'}},
                   'revision': revision, 'contract': digest(contract)})


def planner_history(board, context):
    """The recent view is a convenience; the complete history remains directly queryable."""
    history = board.get('results', [])
    return {'recent': deepcopy(history[-8:]), 'total': len(history),
            'source': source_reference(history, context, 'planner_history'),
            'read': {'action': 'read', 'query': {'reference': source_reference(history, context, 'planner_history')['sha256'],
                                               'pointer': '', 'offset': 0, 'limit': 8}}}


def read_planner_source(context, query):
    """Resolve only immutable sources already issued to this run. Never arbitrary files."""
    sha = query['reference']
    if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise PlannerReadError('Use an exact supplied context source hash')
    root = Path(context['run_dir']).resolve() / 'context_inputs'
    if root.resolve() != root:
        raise ValueError('Context source directory was redirected')
    files = list(root.glob('*_' + sha + '.json'))
    if not files:
        raise PlannerReadError('Context source was not issued in this run')
    if files[0].resolve() != files[0]:
        raise ValueError('Context source was redirected')
    raw = files[0].read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError('Context source integrity mismatch')
    value = json.loads(raw)
    pointer = query.get('pointer', '')
    if pointer and not pointer.startswith('/'):
        raise PlannerReadError('Use an RFC6901 pointer relative to the supplied source')
    for part in pointer.split('/')[1:]:
        if re.search(r'~(?![01])', part):
            raise PlannerReadError('Invalid RFC6901 escape')
        key = part.replace('~1', '/').replace('~0', '~')
        if isinstance(value, list):
            if not key.isdecimal() or str(int(key)) != key:
                raise PlannerReadError('Invalid array index')
            value = value[int(key)]
        else:
            value = value[key]
    offset, limit = query.get('offset', 0), query.get('limit', 8)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 64:
        raise PlannerReadError('Invalid read bounds')
    if isinstance(value, str) and len(value.encode('utf-8')) > 32000:
        # Large scalar leaves have no child selector. Expose exact bounded spans,
        # with explicit character coordinates rather than an unreadable reference.
        term = query.get('search')
        if term:
            offset = value.find(term, offset)
            if offset < 0:
                return {'status': 'success', 'reference': sha, 'pointer': pointer, 'matches': [], 'effects': 'none'}
        end = min(len(value), offset + min(limit * 256, 8192))
        return {'status': 'success', 'reference': sha, 'pointer': pointer,
                'text': value[offset:end], 'offset': offset, 'offset_unit': 'characters',
                'limit_unit': '256-character blocks', 'total_characters': len(value),
                'next_offset': end if end < len(value) else None, 'effects': 'none'}
    rows = list(enumerate(value)) if isinstance(value, list) else list(value.items()) if isinstance(value, dict) else [(None, value)]
    term = query.get('search')
    indexed = [(key, row) for key, row in rows if not term or term.casefold() in json.dumps([key, row], ensure_ascii=False).casefold()]
    selected = []
    used = 0
    for index, row in indexed[offset:offset + limit]:
        child_pointer = pointer if index is None else pointer + '/' + str(index).replace('~', '~0').replace('/', '~1')
        size = len(json.dumps(row, ensure_ascii=False).encode('utf-8'))
        if used + size > 32000:
            if not selected:
                return {'reference': sha, 'pointer': pointer, 'status': 'select_child',
                        'reason': 'Select a child field of this large record', 'index': index, 'child_pointer': child_pointer,
                        'keys': list(row) if isinstance(row, dict) else None}
            break
        selected.append({'index': index, 'pointer': child_pointer, 'value': row})
        used += size
    return {'status': 'success', 'reference': sha, 'pointer': pointer, 'rows': selected,
            'total_matches': len(indexed), 'next_offset': offset + len(selected) if offset + len(selected) < len(indexed) else None,
            'effects': 'none'}


def normalize_assignment(inputs):
    """One contract for initial and revised assignments; legacy defaults are explicit."""
    from .project_work import internal_assignment
    result = internal_assignment(inputs)
    result.setdefault('intent', 'experiment' if result.get('experiment') else 'implementation')
    if result['intent'] not in INTENTS:
        raise ValueError('Unsupported assignment intent')
    result.setdefault('return_conditions', ['result obtained', 'technical blocker', 'direction change needed'])
    result.setdefault('context_mode', 'continue')
    return result
