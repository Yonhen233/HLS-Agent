"""Compile legal planner actions and mandatory project acceptance dependencies."""
from copy import deepcopy
from .schemas import TODO_PLAN_SCHEMA

PROJECT_ACTIONS = [
    {'assigned_tool':'task.validate_schema', 'assigned_specialist':None,
     'effect':'Validate task shape only; no source editing or HLS execution.'},
    {'assigned_tool':'project.optimize', 'assigned_specialist':'CodegenSpecialist',
     'effect':'Delegate one bounded technical objective to Codegen. Set inputs.milestone to functional, synthesis or metric (with inputs.metric naming a declared limit). For diagnostic work supply experiment.stage and its public pointer instead of a hardware metric. Codegen owns the temporary intervention and measurement.'},
    {'assigned_tool':'project.accept', 'assigned_specialist':'VerificationSpecialist',
     'effect':'Independent acceptance on immutable source. Checks existing evidence and requests missing approved stages.'}]


def constrained_plan_schema(actions):
    schema = deepcopy(TODO_PLAN_SCHEMA)
    schema.pop('examples', None)
    item = schema['properties']['todos']['items']
    item['oneOf'] = [{'properties': {'assigned_tool': {'enum':[a['assigned_tool']]},
                                   'assigned_specialist': {'enum':[a['assigned_specialist']]}}} for a in actions]
    return schema


def compile_project_acceptance(plan):
    """Add only the required read-only gate, never execute or bless a candidate."""
    result = deepcopy(plan)
    edits = [t for t in result['todos'] if t.get('assigned_tool') == 'project.optimize']
    if not edits:
        return result
    accept = [t for t in result['todos'] if t.get('assigned_tool') == 'project.accept'
              and t.get('assigned_specialist') == 'VerificationSpecialist']
    if not accept:
        title = 'Independently accept final project revision'
        titles = {t['title'] for t in result['todos']}
        while title in titles:
            title += ' final'
        accept = [{'title':title, 'assigned_tool':'project.accept', 'assigned_specialist':'VerificationSpecialist',
                   'dependencies':[], 'inputs':{}, 'description':'Read-only final acceptance; requires current CSim and synthesis evidence.'}]
        result['todos'].extend(accept)
    gate = accept[-1]
    gate['dependencies'] = list(dict.fromkeys([*gate.get('dependencies', []), *[t['title'] for t in edits]]))
    return result
