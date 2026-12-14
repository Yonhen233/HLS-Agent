"""One model-facing work profile contract; no implicit permission inference."""
from copy import deepcopy

WORK_POLICY = {'version': 4, 'local_failures': 'evidence_not_forced_return',
               'experiments': 'expert_owned_scoped_worktrees'}
PROFILES = {
    'codegen': ('implementation', 'CodegenSpecialist', 'project.optimize'),
    'readonly': ('investigation', 'CodegenSpecialist', 'project.optimize'),
    'verification': ('acceptance', 'VerificationSpecialist', 'project.accept'),
    'stage_verification': ('stage_check', 'VerificationSpecialist', 'project.accept'),
}
READ_TOOLS = {'project.optimize', 'project.inspect', 'project.read', 'context.read_observation',
              'agent.inbox', 'agent.send'}


def internal_assignment(proposal):
    """Explicit adapter for existing execution consumers, never a model schema fallback."""
    value = deepcopy(proposal)
    if 'profile' in value:
        if value['profile'] not in PROFILES:
            raise ValueError('Unknown work profile')
        intent = PROFILES[value['profile']][0]
        if value.get('intent', intent) != intent:
            raise ValueError('Work profile and execution intent disagree')
        value['intent'] = intent
    return value


def observation_catalog(limits):
    rows = {
        'functional_result': {'stage': 'csim', 'pointer': '/passed', 'scope': 'entire_test_suite', 'unit': 'verdict'},
        'functional_mismatches': {'stage': 'csim', 'pointer': '/diagnostic/mismatch_count',
                                  'scope': 'entire_test_suite', 'unit': 'mismatched_elements'},
        'functional_diagnostic': {'stage': 'csim', 'pointer': '/diagnostic_tail', 'scope': 'public_log', 'unit': 'text'},
        'synthesis_diagnostic': {'stage': 'csynth', 'pointer': '/diagnostic_tail', 'scope': 'public_log', 'unit': 'text'},
    }
    rows.update({name: {'stage': 'csynth', 'pointer': '/metrics/' + name,
                       'scope': 'synthesized_design', 'unit': 'declared_metric'} for name in limits})
    return rows


def experiment_schema(base, context):
    """Advertise exactly the same observable names as LocalWork.begin validates."""
    from pathlib import Path
    import json
    workspace = context.get('project_workspace')
    contract = workspace.contract if workspace else (context.get('task') or {}).get('project_contract', {})
    if not contract and context.get('run_dir'):
        path = Path(context['run_dir']) / 'normalized_task.json'
        if path.is_file():
            contract = json.loads(path.read_text(encoding='utf-8'))['project_contract']
    catalog = observation_catalog(contract.get('limits', {}))
    result = deepcopy(base)
    selector = {'type': 'string', 'enum': list(catalog),
                'description': 'Exact public observation name, not a natural-language outcome.'}
    result['description'] = 'Available public measurements: ' + json.dumps(catalog)
    result['properties']['observable'] = selector
    result['properties']['additional_observables']['items'] = deepcopy(selector)
    for branch in result.get('oneOf', []):
        for key in ('observable', 'additional_observables'):
            if key in branch['properties']:
                branch['properties'][key] = deepcopy(result['properties'][key])
    return result


def assignment_schema():
    from .project_control import object_schema
    text = lambda n: {'type': 'string', 'minLength': 1, 'maxLength': n}
    context = {'oneOf': [object_schema({'mode': {'const': 'new'}}, ['mode']),
        object_schema({'mode': {'const': 'resume'}, 'assignment_id': text(128)}, ['mode', 'assignment_id'])]}
    source = {'oneOf': [object_schema({'kind': {'enum': ['working', 'retained']}, 'fork': {'type': 'boolean'}}, ['kind']),
        object_schema({'kind': {'enum': ['candidate', 'branch']}, 'id': text(128)}, ['kind', 'id'])]}
    common = {'goal': text(1000), 'source': source, 'context': context,
              'return_conditions': {'type': 'array', 'minItems': 1, 'maxItems': 8, 'items': text(300)}}
    branches = []
    for profile in PROFILES:
        props = {**deepcopy(common), 'profile': {'const': profile}}
        required = ['goal', 'source', 'context', 'return_conditions', 'profile']
        if profile == 'codegen':
            props.update(milestone={'enum': ['functional', 'synthesis', 'metric']}, metric=text(128),
                exploration=object_schema({'rationale': text(600), 'next_measurement': text(600),
                    'temporary_regression_expected': {'type': 'boolean'}},
                    ['rationale', 'next_measurement', 'temporary_regression_expected']))
        elif profile in {'verification', 'stage_verification'}:
            props['context'] = object_schema({'mode': {'const': 'new'}}, ['mode'])
            if profile == 'stage_verification':
                props['stage'] = {'enum': ['csim', 'csynth']}
                required.append('stage')
        branches.append(object_schema(props, required))
    return {'oneOf': branches}
