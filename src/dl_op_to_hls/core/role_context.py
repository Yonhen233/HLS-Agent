"""One bounded structured-role envelope shared by generation and recovery."""
import json
from .context_budget import input_budget
from .prompt_projection import project_payload
from .observation_store import ContextCapacityError
from ..llm.native_actions import estimate_messages
from ..llm.structured_recovery import RECOVERY_POLICY
from .context_lifecycle import stable_json


def fit_json_prompt(client, context, system, user, schema):
    if not context.get('project_coordination') or schema.get('title') == 'ToolProgramDecision':
        return user
    try:
        value = json.loads(user)
    except (ValueError, TypeError):
        value = {'content': user}
    if not isinstance(value, dict):
        value = {'content': value}
    from .project_facts import work_context
    value['work_context'] = work_context(value)
    contract = {k: v for k, v in schema.items() if k not in {'examples', 'x-inference-role'}}
    full_system = system + '\nRequired JSON output contract:\n' + json.dumps(contract, ensure_ascii=False)
    maximum = input_budget(context, client)
    limit = min(maximum, RECOVERY_POLICY['max_context_bytes'] // 4)
    protected = ('objective', 'limits', 'active_work', 'measured_evidence', 'goal_feedback', 'feedback_basis', 'command_feedback', 'work_context')
    while True:
        try:
            projected = project_payload(value, context, schema['title'] + '_input', limit, protected=protected)
        except ValueError as error:
            if str(error).startswith('Prompt contract requires'):
                raise ContextCapacityError(str(error)) from error
            raise
        prompt = stable_json(projected)
        size = len(prompt.encode('utf-8'))
        estimate = estimate_messages([{'role': 'system', 'content': full_system},
                                     {'role': 'user', 'content': prompt}], [])
        # Leave room inside the existing repair-input bound; final repair requests
        # still pass the same complete-message meter in the client.
        if size <= RECOVERY_POLICY['max_context_bytes'] * 3 // 4 and estimate <= maximum:
            hooks = context.get('hooks')
            if hooks:
                hooks.emit('RoleContextPrepared', {'role': schema['title'], 'policy_version': 1,
                    'context_bytes': size, 'estimated_input_tokens': estimate,
                    'max_input_tokens': maximum, 'context_source': projected.get('context_source')})
            return prompt
        limit = min(limit - 1, int(limit * .75))
        if limit < 512:
            raise ContextCapacityError('Required role context cannot fit generation and recovery envelope')
