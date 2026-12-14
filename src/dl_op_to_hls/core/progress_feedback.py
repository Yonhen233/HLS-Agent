"""Validate advisory diagnostic actions against the task's actual capabilities."""
from copy import deepcopy
from .json_schema import validate_json_schema
from .observation_store import READER_TOOL
from .observation_bounds import ObservationBoundsError


def validate_review(review, catalog, inputs, store):
    value = deepcopy(review)
    if value['decision'] == 'escalate':
        value['next_action'] = None
        return value
    action = value.get('next_action')
    reason = None
    category = None
    navigation = None
    tools = {t['name']: t for t in catalog}
    if (not isinstance(action, dict) or not isinstance(action.get('tool'), str)
            or not isinstance(action.get('arguments'), dict) or set(action) != {'tool', 'arguments'}):
        category, reason = 'diagnostic_output_format', 'Review did not supply a structured next_action with tool and arguments.'
    elif action['tool'] not in tools:
        category, reason = 'diagnostic_capability_gap', 'Proposed tool is absent from the exact scoped catalog.'
    else:
        try:
            name, args = action['tool'], action.get('arguments')
            category = 'diagnostic_invalid_arguments'
            validate_json_schema(args, tools[name]['input_schema'])
            if name in {'project.read', 'project.patch'}:
                files = (inputs or {}).get('files', [])
                allowed = {f['path'] for f in files if name != 'project.patch' or f.get('editable')}
                if args.get('path') not in allowed:
                    category = 'diagnostic_inaccessible_evidence'
                    raise ValueError('Proposed source path is outside the public task file catalog')
            if name == READER_TOOL:
                if store is None:
                    category = 'diagnostic_capability_gap'
                    raise ValueError('Observation reader unavailable')
                category = 'diagnostic_inaccessible_evidence'
                store.load(args['reference'])
                category = 'diagnostic_invalid_arguments'
                store.read(**args)
        except (ValueError, TypeError, KeyError) as exc:
            reason = str(exc)[:400]
            if isinstance(exc, ObservationBoundsError):
                navigation = deepcopy(exc.feedback)
    if reason:
        value.update(decision='escalate', next_action=None,
            diagnostic_issue={'category':category, 'reason': reason, 'proposed_action': action},
            next_step='Transfer the recorded diagnostic issue for owner review; do not invent actions or bypass tool authority.')
        if navigation:
            value['diagnostic_issue']['navigation'] = navigation
    return value
