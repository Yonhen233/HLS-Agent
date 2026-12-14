"""Explicit provider tool protocol; text and reasoning never supply authority."""
from copy import deepcopy
import json
import re

from ..core.json_schema import validate_json_schema

POLICY = {'version': 9, 'protocol': 'native_tools_v1', 'max_calls': 32,
          'context': 'complete_tool_groups', 'content_fallback': False,
          'names': 'readable_dotted_to_underscore_or_exact_scoped_registry_name'}
FINISH = 'runtime_finish'
RETURN = 'runtime_return'
WORK_NOTE = 'runtime_update_work_note'


class ActionProtocolError(ValueError):
    pass


class ActionAuthorityError(ActionProtocolError):
    pass


class ActionIntegrityError(ActionProtocolError):
    pass


def _object(pairs):
    value = {}
    for key, item in pairs:
        if key in value: raise ActionProtocolError('Duplicate argument key')
        value[key] = item
    return value


def _constant(value):
    raise ActionProtocolError('Non-finite JSON argument')


def wire_name(name):
    """Expose a stable readable function name; reject unsupported identifiers."""
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]*', name):
        raise ActionProtocolError('Invalid tool catalog name')
    alias = name.replace('.', '_')
    if len(alias) > 64 or alias in {FINISH, RETURN, WORK_NOTE}:
        raise ActionProtocolError('Tool name is too long or reserved')
    return alias


def decode_packet(packet, mapping, mode, seen_call_ids=()):
    """One validation path for live and durably recovered native replies."""
    message, retained, stats = packet['message'], packet['retained'], packet['stats']
    previous = set(seen_call_ids) | {c['id'] for g in retained for c in g['assistant']['tool_calls']}
    if previous.intersection(c.get('id') for c in message.get('tool_calls', [])):
        raise ActionIntegrityError('Provider reused a prior tool-call identity')
    # A stage mismatch is recoverable only for an otherwise authorized role tool.
    for c in message.get('tool_calls', []):
        name = c.get('function', {}).get('name')
        if name not in mapping and name not in {WORK_NOTE, FINISH}:
            raise ActionAuthorityError('Tool is absent from the scoped action catalog')
    if stats.get('compaction_requested') and any(
            c.get('function', {}).get('name') != WORK_NOTE for c in message.get('tool_calls', [])):
        raise ActionProtocolError('Context checkpoint accepts only an explicit work summary')
    if stats.get('return_requested') and not stats.get('compaction_requested') and any(
            c.get('function', {}).get('name') != RETURN for c in message.get('tool_calls', [])):
        raise ActionProtocolError('The completed assignment boundary accepts only runtime_return with its work summary')
    decision = decode_action(message, mapping, mode)
    assistant = deepcopy({k: v for k, v in message.items()
                          if k in ('role', 'content', 'tool_calls', 'reasoning_content')})
    assistant['role'] = 'assistant'
    if 'reasoning_content' not in assistant and message.get('reasoning') is not None:
        assistant['reasoning_content'] = deepcopy(message['reasoning'])
    for call in assistant['tool_calls']:
        name = call['function']['name']
        if name not in {FINISH, RETURN, WORK_NOTE}:
            call['function']['name'] = wire_name(mapping[name]['name'])
    decision['_native'] = {'assistant': assistant, 'retained_groups': retained,
                           'context_stats': stats, 'response_ref': packet.get('response_ref')}
    return decision


def rejection_error(error, message=None, response_ref=None, seen_call_ids=()):
    """Keep recoverable protocol refusal distinct from real authority failure."""
    from ..core.errors import build_error
    capacity = str(error).startswith('Mandatory native action context')
    authority = isinstance(error, ActionAuthorityError)
    integrity = isinstance(error, ActionIntegrityError)
    return build_error('ProjectEvidenceIntegrityError' if integrity else 'PermissionDeniedError' if authority else 'ContextCapacityError' if capacity else 'LLMGenerationError',
        str(error), recoverable=not (authority or integrity), source='llm.complete_action', details={
            'failure_kind': 'native_action_integrity' if integrity else 'native_action_authority' if authority else 'native_context_capacity' if capacity else 'native_action_protocol',
            'response_ref': response_ref, 'effects': 'none',
            'rejected_group': rejected_group(message, str(error), seen_call_ids)})


def catalog_tools(catalog, *, assignment_return=False):
    mapping, tools = {}, []
    for spec in catalog:
        name = spec['name']
        if not isinstance(name,str) or not name or name in {FINISH, RETURN, WORK_NOTE}:
            raise ActionProtocolError('Invalid or reserved tool catalog name')
        alias = wire_name(name)
        if alias in mapping:
            raise ActionProtocolError('Duplicate tool in action catalog')
        mapping[alias] = spec
        tools.append({'type': 'function', 'function': {'name': alias,
            'description': alias + ': ' + spec['description'], 'parameters': spec['input_schema']}})
    # Exact registry identifiers are already present in semantic observations.
    # Accept them only when this very scoped catalog resolves them uniquely;
    # there is no global registry lookup, fuzzy match or content parser here.
    for spec in catalog:
        name=spec['name']
        if name in mapping and mapping[name]['name']!=name:
            raise ActionProtocolError('Ambiguous registry/wire name collision')
        mapping[name]=spec
    finish_schema = {"type": "object", "properties": {}, "additionalProperties": False}
    description = "Ask Runtime to check completion. This does not certify success."
    if assignment_return:
        from ..core.task_continuity import WORK_NOTE_SCHEMA
        finish_schema["properties"]["summary"] = {"type": "string", "maxLength": 1200}
        finish_schema["properties"]["work_summary"] = deepcopy(WORK_NOTE_SCHEMA)
        finish_schema["properties"]["return_kind"] = {"enum": ["completed", "technical_blocker", "direction_change", "observation_unavailable"]}
        description = "Return the local milestone or blocker to TodoPlan with a short technical summary. Runtime determines completion."
        finish_schema['required'] = ['summary', 'work_summary', 'return_kind']
        mapping[RETURN] = {"input_schema": finish_schema}
    tools.append({"type": "function", "function": {"name": RETURN if assignment_return else FINISH, "description": description, "parameters": finish_schema}})
    from ..core.task_continuity import WORK_NOTE_SCHEMA
    tools.append({'type':'function','function':{'name':WORK_NOTE,
        'description':'Save your concise local work summary when conclusions change or context compression is requested. Record the question, observed results, uncertainties and intended next step. Not proof, shared experience, an executable plan or a task return. Call separately.',
        'parameters':deepcopy(WORK_NOTE_SCHEMA)}})
    mapping[WORK_NOTE] = {'input_schema':WORK_NOTE_SCHEMA}
    # Role-local tool order is stable even if registry construction order changes.
    tools.sort(key=lambda tool: tool['function']['name'])
    return tools, mapping


def decode_action(message, mapping, mode):
    calls = message.get('tool_calls')
    if not isinstance(calls, list) or not 1 <= len(calls) <= POLICY['max_calls']:
        raise ActionProtocolError('A complete native tool_calls response is required; content is not executable')
    if mode == 'direct' and len(calls) != 1:
        raise ActionProtocolError('Multiple calls are unavailable in direct mode')
    ids, requests = set(), []
    for call in calls:
        if not isinstance(call, dict) or call.get('type') != 'function':
            raise ActionProtocolError('Unsupported tool-call type')
        cid, fn = call.get('id'), call.get('function') or {}
        if not isinstance(fn,dict):raise ActionProtocolError('Tool function must be an object')
        if not isinstance(cid, str) or not cid or cid in ids:
            raise ActionProtocolError('Missing or duplicate provider call identity')
        ids.add(cid)
        name, text = fn.get('name'), fn.get('arguments')
        if not isinstance(name,str) or not name:raise ActionProtocolError('Missing native tool name')
        if not isinstance(text, str):
            raise ActionProtocolError('Tool arguments must be a complete JSON string')
        try:
            args = json.loads(text, object_pairs_hook=_object, parse_constant=_constant)
        except ValueError as exc:
            raise ActionProtocolError('Incomplete tool arguments') from exc
        if not isinstance(args, dict):
            raise ActionProtocolError('Tool arguments must be an object')
        if name == WORK_NOTE:
            if len(calls) != 1:
                raise ActionProtocolError('Work summary must be a separate native call')
            from ..core.task_continuity import validate_work_note
            try:
                validate_work_note(args)
            except ValueError as exc:
                raise ActionProtocolError(str(exc)) from exc
            return {'action':'work_note','summary':'Expert work summary updated','work_note':args}
        if name == FINISH and RETURN in mapping:
            raise ActionProtocolError('Use runtime_return with a work summary for an assignment')
        if name == RETURN and name not in mapping:
            raise ActionAuthorityError('Assignment return is absent from this scoped catalog')
        if name in {FINISH, RETURN}:
            if name in mapping and len(calls) == 1:
                validate_json_schema(args, mapping[name]["input_schema"])
                if name == RETURN:
                    from ..core.task_continuity import validate_work_note
                    try:
                        validate_work_note(args['work_summary'])
                    except ValueError as exc:
                        raise ActionProtocolError(str(exc)) from exc
                summary = args.get("summary", "Specialist returned the assignment for review")
                if not summary.strip() or len(summary) > 1200:
                    raise ActionProtocolError("An assignment return needs a bounded summary")
                return {"action": "finish", "summary": summary,
                        **{k: args[k] for k in ('work_summary', 'return_kind') if k in args}}
            if len(calls) != 1 or args:
                raise ActionProtocolError('Finish must be a separate argument-free call')
            return {'action': 'finish', 'summary': 'Runtime acceptance requested'}
        if name not in mapping:
            raise ActionAuthorityError('Tool is absent from the scoped action catalog')
        spec = mapping[name]
        # Validate the entire batch before any call can have effects.
        validate_json_schema(args, spec['input_schema'])
        if len(calls) > 1 and not spec.get('parallel_safe'):
            raise ActionProtocolError('Only independent parallel-safe tools may share a batch')
        requests.append({'tool': spec['name'], 'arguments': args})
    if len(requests) == 1:
        return {'action': 'call_tool', 'summary': 'Native tool request', **requests[0]}
    return {'action': 'batch_tool_calls', 'summary': 'Native parallel requests', 'requests': requests}


def rejected_group(message, reason, seen=()):
    """Preserve a legal provider envelope with zero-effect receipts; never fabricate IDs."""
    if not isinstance(message, dict):
        return None
    calls = message.get('tool_calls')
    if not isinstance(calls, list) or not calls:
        return None
    ids = [c.get('id') for c in calls if isinstance(c, dict)]
    if len(ids) != len(calls) or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids) or set(ids) & set(seen):
        return None
    if any(c.get('type') != 'function' or not isinstance(c.get('function'), dict)
           or not isinstance(c['function'].get('name'), str) or not isinstance(c['function'].get('arguments'), str)
           for c in calls):
        return None
    return complete_group(message, [], error=reason)


def complete_group(message, records, *, finish=None, error=None, start_ordinal=1):
    """Close every requested call, including unexecuted calls after rejection."""
    assistant = deepcopy(message)
    assistant['role'] = 'assistant'
    results = []
    ordered = {int(r['call_id'].rsplit(':',1)[1])-start_ordinal:r for r in records}
    for index, call in enumerate(assistant['tool_calls']):
        value = finish if finish is not None else (ordered[index]['result'] if index in ordered else
            {'status': 'not_executed', 'reason': error or 'No completed receipt for this call'})
        if index in ordered and ordered[index].get('tool')=='context.read_observation':
            from ..core.observation_delivery import model_read_view
            value=model_read_view(value)
        text = json.dumps(value, ensure_ascii=False)
        if len(text.encode()) > min(32768, max(5000, value.get('delivery_budget_bytes', 5000))):
            # Exact results remain in the owning program journal. The current
            # context snapshot contains the bounded semantic view and references.
            text = json.dumps({'status': value.get('status'), 'externalized': True,
                'receipt_call_id': ordered[index]['call_id'] if index in ordered else None,
                'instruction': 'Read the current task snapshot and referenced observation for exact data.'})
        results.append({'role': 'tool', 'tool_call_id': call['id'], 'content': text})
    return {'assistant': assistant, 'results': results}


def group_messages(groups):
    messages, all_ids = [], set()
    for group in groups:
        assistant, results = group['assistant'], group['results']
        ids = [c['id'] for c in assistant['tool_calls']]
        if (len(set(ids)) != len(ids) or all_ids.intersection(ids) or
                [r.get('tool_call_id') for r in results] != ids or
                any(r.get('role') != 'tool' for r in results)):
            raise ActionIntegrityError('Incomplete or conflicting persisted tool group')
        all_ids.update(ids)
        messages.extend([assistant, *results])
    return messages


def completed_history_checkpoint(group):
    """Only a successful Runtime acknowledgement proves history was checkpointed.

    A requested, rejected or merely saved note is not proof that its preceding
    native history was archived. Never infer that from the function name alone.
    """
    calls = group['assistant']['tool_calls']
    if not calls or any(c['function']['name'] != WORK_NOTE for c in calls):
        return False
    group_messages([group])
    for result in group['results']:
        try:
            value = json.loads(result['content'])
        except (ValueError, TypeError):
            return False
        if not isinstance(value, dict) or not (
                value.get('status') == 'success' and value.get('kind') == 'local_work_summary'
                and value.get('history_checkpoint') is True):
            return False
    return True


def native_snapshot(snapshot, groups=()):
    result = deepcopy(snapshot)
    from ..core.project_facts import work_context
    result['work_context'] = work_context(snapshot)
    def direct_archives(value):
        if isinstance(value, dict):
            if value.get('total_pages') is not None and value.get('first_page_read'):
                value['directory_read'] = {k:value[k] for k in
                    ('reference','pointer','format','item_offset','item_limit') if k in value}
                value.update(value['first_page_read'])
                value['instruction'] = 'This read returns records directly. Follow next_read for more records; directory_read is only for selecting another page.'
            for child in list(value.values()):
                direct_archives(child)
        elif isinstance(value, list):
            for child in value: direct_archives(child)
    direct_archives(result)
    # Only deduplicate exact bytes already present in a complete retained group.
    # Source focus, identity and retrieval handles stay in the current snapshot.
    delivered = {}
    receipt_contents = {}
    for group in groups:
        for receipt in group['results']:
            try:
                value = json.loads(receipt['content'])
            except (ValueError, TypeError):
                continue
            from ..core.observation_store import encode
            import hashlib
            receipt_contents[hashlib.sha256(encode(value)).hexdigest()] = receipt['tool_call_id']
            if isinstance(value, dict) and isinstance(value.get('content'), str) and value.get('sha256'):
                delivered[(value.get('path'), value['sha256'], value.get('start'), value['content'])] = receipt['tool_call_id']
    for source in result.get('working_set', {}).get('sources', []):
        key = (source.get('path'), source.get('sha256'), source.get('start'), source.get('content'))
        if key in delivered:
            source.pop('content')
            source['content_in_retained_tool_call'] = delivered[key]
    def type_view(value):
        if isinstance(value,dict):
            if set(value)=={'type'}:return value['type']
            return {k:type_view(v) for k,v in value.items()}
        if isinstance(value,list):return [type_view(v) for v in value]
        return value
    result['tools'] = [{k:v for k,v in t.items() if k not in ('input_schema','description')}
                       for t in result.get('tools', [])]
    for tool in result['tools']:
        tool['name'] = wire_name(tool['name'])
        if 'returns' in tool:tool['returns'] = type_view(tool['returns'])
    if result.get('diagnostic_step', {}).get('tools') is not None:
        result['diagnostic_step']['tools'] = [wire_name(name) for name in result['diagnostic_step']['tools']]
    candidate = deepcopy(result.get('candidate') or {})
    if 'candidate' in result:result['candidate'] = candidate
    for observation in result.get('recent_observations', []):
        if any(a.get('intent') == observation.get('intent') for a in (result.get('continuity') or {}).get('attempts', [])):
            observation.pop('intent',None)
        for tool in observation.get('tools', []):
            reference = tool.get('artifact', {}).get('reference')
            if reference in receipt_contents:
                tool['value'] = {'content_in_retained_tool_call': receipt_contents[reference],
                                 'instruction': 'Exact receipt above; artifact retrieves the same value.'}
                continue
            value = tool.get('value') or {}
            if not candidate.get('revision') or value.get('revision') != candidate['revision']:
                continue
            stage = value.get('stage')
            locations = {'requirements':(candidate.get('requirements'),'candidate.requirements'),
                         'metrics':(candidate.get('metrics'),'candidate.metrics'),
                         'diagnostic_feedback':((candidate.get('checks',{}).get(stage) or {}).get('diagnostic'),
                                                f'candidate.checks.{stage}.diagnostic')}
            for key,(canonical,location) in locations.items():
                if key in value and canonical is not None and value[key] == canonical:
                    value.pop(key)
                    value.setdefault('same_revision_fields', {})[key] = location
            project = (result.get('inputs') or {}).get('project') or {}
            shared = [key for key in ('top','part','clock_period','limits') if key in value and value[key]==project.get(key)]
            if shared:
                for key in shared:value.pop(key)
                value['project_fields_from_inputs'] = shared
    for check in candidate.get('checks', {}).values():
        diagnostic = check.get('diagnostic') or {}
        samples = diagnostic.get('failure_samples')
        if samples and diagnostic.get('representative_failures') == [s.get('text') for s in samples]:
            diagnostic.pop('representative_failures')  # Exact same samples retain their line numbers.
    missing = candidate.get('unverified_required')
    derived = [r['id'] for r in candidate.get('requirements', []) if r.get('required') and r.get('status')=='unverified']
    if missing and missing == derived:
        candidate['unverified_required'] = {'source':'candidate.requirements', 'select':'required and status=unverified'}
    return result


def native_messages(system, prompt, groups):
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': 'Continue the assigned task; the latest authoritative snapshot follows the completed tool groups.'},
            *group_messages(groups), {'role': 'user', 'content': prompt}]


def estimate_native(system, snapshot, tools):
    messages = native_messages(system, json.dumps(native_snapshot(snapshot), ensure_ascii=False), [])
    return estimate_messages(messages, tools)


def estimate_messages(messages, tools):
    # Count the text delivered to the model, not HTTP JSON escaping of that
    # text. Include native schemas, call arguments, opaque reasoning and roles.
    size = len(json.dumps(tools, ensure_ascii=False).encode())
    for message in messages:
        for key in ('content', 'reasoning_content'):
            value = message.get(key)
            if value is not None:
                size += len((value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)).encode())
        size += len(json.dumps({k:v for k,v in message.items() if k not in ('content','reasoning_content')},ensure_ascii=False).encode())
    return (size+2)//3 + 128 + 16*len(messages)


def bounded_messages(system, prompt, tools, groups, max_tokens, *, allow_eviction=True):
    """Trim whole, completed groups only; current task evidence is mandatory."""
    groups = list(groups)
    group_messages(groups)  # Reject corrupt state, never discard it to pass the cap.
    removed = 0
    while True:
        messages = native_messages(system, prompt, groups)
        estimate = estimate_messages(messages, tools)
        if estimate <= max_tokens:
            return messages, groups, {'estimated_input_tokens': estimate, 'discarded_complete_groups': removed}
        if not groups or not allow_eviction:
            raise ActionProtocolError('Mandatory native action context exceeds its input allocation')
        groups.pop(0); removed += 1
