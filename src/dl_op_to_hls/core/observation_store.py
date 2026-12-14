"""Immutable, task-scoped observations with bounded reads, not filesystem access."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

from .tool_registry import ToolSpec
from .observation_bounds import ObservationBoundsError, ObservationArgumentError


READER_TOOL = 'context.read_observation'
OBSERVATION_POLICY = {'version': 11, 'inline_bytes': 1536, 'working_value_bytes': 1024,
                      'max_source_bytes': 2 * 1024 * 1024,
                      'max_read_chars': 512, 'max_value_bytes': 1024,
                      'max_query_bytes': 65536, 'max_query_items': 128,
                      'prompt_estimator': 'ceil(utf8_system_contract_and_user_bytes/3)+128'}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')


class ContextCapacityError(ValueError):
    """Mandatory input and fresh evidence do not fit the declared context cap."""
    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = details or {}


class ObservationPointerError(ValueError):
    def __init__(self, pointer, resolved_pointer, value):
        super().__init__('JSON pointer does not select an observation value')
        shape = {'type':type(value).__name__}
        if isinstance(value, dict):
            keys = [key for key in value if len(key.encode('utf-8')) <= 64][:8]
            shape.update(keys=keys, total_keys=len(value), keys_complete=len(keys)==len(value))
        elif isinstance(value, list):
            shape.update(length=len(value))
        self.feedback = {'requested_pointer':pointer[:96], 'resolved_pointer':resolved_pointer[:96],
                         'pointers_truncated':len(pointer)>96 or len(resolved_pointer)>96, 'available_structure':shape}


class ObservationStore:
    def __init__(self, context):
        scope = context.get('observation_scope') or context.get('todo_id')
        if not isinstance(scope, str) or not scope:
            raise ValueError('An observation reader requires an owner task scope')
        run = Path(context['run_dir']).resolve()
        root = run / 'observations' / hashlib.sha256(scope.encode()).hexdigest()
        # Do not follow a substituted directory/junction into another scope.
        if root.resolve() != root:
            raise ValueError('Observation directory was redirected')
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        from .context_budget import delivery_bytes
        self.delivery_budget = delivery_bytes(context)

    def _path(self, reference):
        if not isinstance(reference, str) or not re.fullmatch(r'[0-9a-f]{64}', reference):
            raise ValueError('Expected an observation handle, not a path')
        path = self.root / (reference + '.json')
        if path.resolve() != path:
            raise ValueError('Observation reference was redirected')
        return path

    def seal(self, value):
        raw = encode(value)
        if len(raw) > OBSERVATION_POLICY['max_source_bytes']:
            raise ValueError('Observation source exceeds the storage limit')
        reference = hashlib.sha256(raw).hexdigest()
        path = self._path(reference)
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError('Observation source integrity mismatch')
            return reference
        # Publish only a complete source. A crash while writing an unpublished
        # temporary cannot poison this content-addressed handle on resume.
        temporary = self.root / f'.{reference}.{uuid.uuid4().hex}.tmp'
        try:
            with temporary.open('xb') as output:
                output.write(raw)
                output.flush()
                os.fsync(output.fileno())
            if path.exists() and path.read_bytes() != raw:
                raise ValueError('Observation source integrity mismatch')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return reference

    def load(self, reference):
        path = self._path(reference)
        if not path.is_file():
            raise ValueError('Observation is unavailable in this task scope')
        if path.stat().st_size > OBSERVATION_POLICY['max_source_bytes']:
            raise ValueError('Observation source exceeds the storage limit')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != reference:
            raise ValueError('Observation source integrity mismatch')
        return json.loads(raw)

    def read(self, reference, pointer='', offset=None, limit=None, format='preview', item_offset=None, item_limit=None, fields=None, search=None):
        incompatible = ([k for k, v in (('item_offset', item_offset), ('item_limit', item_limit), ('fields', fields), ('search', search)) if v is not None]
                        if format == 'preview' else [k for k, v in (('offset', offset), ('limit', limit)) if v is not None])
        if incompatible:
            raise ObservationArgumentError('Pagination arguments do not apply to selected format', format=format, incompatible=incompatible)
        offset, limit = (0 if offset is None else offset), (512 if limit is None else limit)
        item_offset, item_limit = (0 if item_offset is None else item_offset), (64 if item_limit is None else item_limit)
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= OBSERVATION_POLICY['max_read_chars']:
            raise ValueError('Invalid observation page bounds')
        if not isinstance(pointer, str) or len(pointer) > 1024 or pointer and not pointer.startswith('/'):
            raise ValueError('Expected an RFC 6901 JSON pointer')
        value = self.load(reference)
        resolved_pointer = ''
        for encoded_key in pointer.split('/')[1:] if pointer else []:
            if re.search(r'~(?![01])', encoded_key):
                raise ValueError('Invalid JSON pointer escape')
            key = encoded_key.replace('~1', '/').replace('~0', '~')
            if isinstance(value, dict) and key in value:
                value = value[key]
            elif isinstance(value, list) and re.fullmatch(r'0|[1-9][0-9]*', key) and int(key) < len(value):
                value = value[int(key)]
            else:
                raise ObservationPointerError(pointer, resolved_pointer, value)
            resolved_pointer += '/' + encoded_key
        base = {'status': 'success', 'reference': reference, 'pointer': pointer,
                'source_sha256': reference, 'untrusted_observation': True, 'delivery_budget_bytes': self.delivery_budget}
        if search is not None:
            if not isinstance(search, str) or not 1 <= len(search) <= 200:
                raise ValueError('Search needs a bounded literal string')
            if format != 'inspect':
                raise ValueError('Search uses inspect format')
            rows = value.splitlines() if isinstance(value, str) else value if isinstance(value, list) else list(value.items()) if isinstance(value, dict) else [value]
            matches = [{'index': i, 'value': row} for i, row in enumerate(rows)
                       if search.casefold() in json.dumps(row, ensure_ascii=False).casefold()]
            from .observation_delivery import inspect_value
            result = inspect_value(matches, base, offset=item_offset, item_limit=item_limit)
            # Navigation of a search result repeats the literal query; it never invents source pointers.
            result['search'] = search
            result['total_matches'] = len(matches)
            if result.get('next_read'):
                result['next_read']['search'] = search
            if result.get('entries'):
                result['status'] = 'narrow_query'
                result.pop('entries', None)
                result['reason'] = 'Matched records exceed delivery size; select a narrower source pointer or query'
            return result
        if format not in {'preview', 'value', 'inspect'}:
            raise ValueError('Unknown observation read format')
        if format == 'inspect':
            from .observation_delivery import inspect_value
            return inspect_value(value,base,offset=item_offset,item_limit=item_limit,fields=fields)
        if format == 'value':
            if type(item_offset) is not int or item_offset < 0 or type(item_limit) is not int or not 1 <= item_limit <= OBSERVATION_POLICY['max_query_items']:
                raise ValueError('Invalid value chunk bounds')
            if fields is not None and (not isinstance(fields, list) or len(fields) > 32 or any(not isinstance(f, str) for f in fields)):
                raise ValueError('Value fields must be a bounded list of exact keys')
            is_array = isinstance(value, list)
            if item_offset > (len(value) if is_array else 0):
                raise ObservationBoundsError('Value offset exceeds selected array', reference=reference,
                    pointer=pointer, requested=item_offset, total=len(value) if is_array else 0,
                    unit='array_item' if is_array else 'non_array_value')
            selected = value[item_offset:item_offset + item_limit] if is_array else value
            if fields:
                def project(row):
                    if not isinstance(row, dict):
                        raise ValueError('Field projection requires object values')
                    return {k: row[k] for k in fields if k in row}
                selected = [project(row) for row in selected] if is_array else project(selected)
            if len(encode(selected)) > OBSERVATION_POLICY['max_query_bytes']:
                raise ValueError('Selected value exceeds query bound; select fewer fields/items or a narrower pointer')
            end = min(len(value), item_offset + item_limit) if is_array else None
            return {**base, 'kind': 'value_chunk' if is_array else 'value', 'value': selected,
                    **({'selected_fields':deepcopy(fields)} if fields is not None else {}),
                    'offset': item_offset, 'total_items': len(value) if is_array else None,
                    'complete': not is_array or item_offset == 0 and end == len(value),
                    'next_offset': end if is_array and end < len(value) else None,
                    'next_read': ({'reference': reference, 'pointer': pointer, 'format': 'value',
                                   'item_offset': end, 'item_limit': item_limit,
                                   **({'fields': deepcopy(fields)} if fields is not None else {})}
                                  if is_array and end < len(value) else None)}
        raw = encode(value)
        if offset == 0 and len(raw) <= OBSERVATION_POLICY['max_value_bytes']:
            return {**base, 'kind': 'value', 'value': value, 'complete': True, 'next_offset': None}
        text = value if isinstance(value, str) else raw.decode('utf-8')
        if offset > len(text):
            raise ObservationBoundsError('Observation offset exceeds selected text', reference=reference,
                pointer=pointer, requested=offset, total=len(text), unit='text_character')
        end = min(len(text), offset + limit)
        return {**base, 'kind': 'text_page', 'format': 'text' if isinstance(value, str) else 'json_fragment',
                'text': text[offset:end], 'offset': offset, 'total_chars': len(text),
                'complete': offset == 0 and end == len(text), 'next_offset': end if end < len(text) else None,
                'next_read': ({'reference': reference, 'pointer': pointer, 'format': 'preview',
                               'offset': end, 'limit': limit} if end < len(text) else None)}


def register_observation_tools(registry):
    def read(arguments, context):
        arguments = dict(arguments)
        arguments.setdefault('format', 'preview' if 'offset' in arguments or 'limit' in arguments else 'inspect')
        try:
            result = ObservationStore(context).read(**arguments)
        except ObservationArgumentError as exc:
            result = {'status':'error', 'kind':'argument_error', 'reference':arguments['reference'],
                'pointer':arguments.get('pointer',''), 'complete':False, 'next_offset':None, 'effects':'none',
                'error':{'error_type':'ObservationArgumentError', 'message':str(exc), **exc.feedback}}
        except ObservationPointerError as exc:
            result = {'status':'error', 'kind':'pointer_error', 'reference':arguments['reference'],
                'pointer':arguments.get('pointer','')[:96], 'complete':False, 'next_offset':None,
                'error':{'error_type':'ObservationPointerError', 'message':str(exc), **exc.feedback}}
        except ObservationBoundsError as exc:
            result = {'status':'error', 'kind':'bounds_error', 'reference':arguments['reference'],
                'pointer':arguments.get('pointer',''), 'complete':False, 'next_offset':None,
                'error':{'error_type':'ObservationBoundsError', 'message':str(exc), **exc.feedback}}
        if context.get('hooks'):
            context['hooks'].emit('ContextReferenceRead' if result['status']=='success' else 'ContextReferenceRejected', {'run_id': context.get('run_id'), 'todo_id': context.get('todo_id'),
                **{key: result[key] for key in ('reference', 'pointer', 'kind', 'complete')},
                # Result variants share identity and coverage, not a cursor type.
                # Do not turn a successful inspect into an error while tracing it.
                **{key: deepcopy(result[key]) for key in ('next_offset', 'next_read', 'offset', 'total_chars', 'total_entries') if key in result}})
        return result
    registry.register(ToolSpec(READER_TOOL,
        'Read immutable task JSON at its exact RFC6901 pointer. Default inspect returns bounded records with next_read, or exact entry reads for oversized objects. Follow next_read; use the direct record reference in archive handles. Explicit preview (or legacy offset/limit) returns <=512 characters. format=value is full program data up to 65536 bytes and may be projected for delivery; arrays use item_offset/item_limit (<=128), fields selects object keys. /pages counts directory descriptors, not records. Bounds errors reject without guessing a new coordinate. No arbitrary paths or other tasks.',
        {'type':'object', 'required':['reference'], 'additionalProperties':False, 'properties':{
            'reference':{'type':'string'}, 'pointer':{'type':'string'}, 'offset':{'type':'integer','minimum':0,'description':'preview only: character offset; rejected with inspect/value'}, 'limit':{'type':'integer','minimum':1,'maximum':512,'description':'preview only: character count'},
            'format':{'type':'string','enum':['preview','value','inspect']}, 'item_offset':{'type':'integer','minimum':0,'description':'inspect/value only: item coordinate, not character offset'}, 'item_limit':{'type':'integer','minimum':1,'maximum':128,'description':'inspect/value only'},
            'fields':{'type':'array','items':{'type':'string'}},
            'search':{'type':'string','minLength':1,'maxLength':200,
                      'description':'Literal search within the selected public value; use inspect, item_offset and item_limit.'}}},
        {'type':'object', 'description':'kind=value includes the exact selected JSON value. kind=text_page includes text, format, offset and next_offset; JSON fragments are not complete JSON.',
         'properties':{'status':{'type':'string'}, 'kind':{'type':'string'}, 'value':{}, 'text':{'type':'string'},
                       'reference':{'type':'string'}, 'pointer':{'type':'string'}, 'next_offset':{}, 'complete':{'type':'boolean'},
                       'entries':{'type':'array'},'next_read':{'type':['object','null']}}},
        'read', read, parallel_safe=True, idempotent=True, required_capabilities=['context.read'], dag_entrypoint=False,
        model_view='observation_read'))


def receipt_facts(records, store=None):
    """Project canonical receipts, never program-mutated return values."""
    result = []
    for record in records:
        value = record.get('result') or {}
        row = {'tool': record['tool'], 'call_id': record['call_id']}
        for key in ('status', 'passed', 'revision', 'sha256', 'path', 'stage', 'reused', 'error_type'):
            if key in value and len(encode(value[key])) <= 256:
                row[key] = deepcopy(value[key])
        if isinstance(value.get('metrics'), dict) and len(encode(value['metrics'])) <= 1024:
            row['metrics'] = deepcopy(value['metrics'])
        if store:
            row['receipt_ref'] = {'reference':store.seal(value), 'pointer':'', 'reader':READER_TOOL, 'kind':'tool_result'}
        if record['tool'] == READER_TOOL:
            # An explicit read must reach the model, even when a program omits
            # it from emit(). The reader bounds this canonical result itself.
            row['retrieved'] = deepcopy(value)
        else:
            # The runtime's audit envelope can dwarf a short, explicitly
            # requested source/diagnostic/value. Size the tool payload alone.
            payload = {key:item for key,item in value.items() if key != 'evidence_receipt'}
            if len(encode(payload)) <= OBSERVATION_POLICY['working_value_bytes']:
                row['working_value'] = deepcopy(payload)
        result.append(row)
    return result


def compact_observation(value, reference, *, keep_retrieved=False, store=None):
    result = {key: deepcopy(value[key]) for key in ('status', 'action', 'summary', 'message', 'diagnostic', 'recovery_note', 'tool_outcomes', 'program_ref') if key in value}
    if isinstance(value.get('completion'), dict):
        result['completion_passed'] = value['completion'].get('passed')
    if not keep_retrieved:
        for receipt in result.get('tool_outcomes', []):
            receipt.pop('retrieved', None)
            receipt.pop('working_value', None)
    # Program-selected output is useful task data, but never verification proof.
    output = (value.get('result') or {}).get('output') if isinstance(value.get('result'), dict) else None
    if keep_retrieved and output is not None and len(encode(output)) <= OBSERVATION_POLICY['working_value_bytes']:
        result['selected_output'] = deepcopy(output)
    result['observation_ref'] = {'reference': reference, 'pointer': '', 'reader': READER_TOOL}
    result['result_ref'] = {'reference':store.seal(value['result']), 'pointer':'', 'reader':READER_TOOL, 'kind':'action_result'} if store and 'result' in value else None
    result['projected'] = True
    return result


def receipt_digest(value, reference, *, keep_retrieved=False, store=None):
    """Final packing tier: keep receipt facts; put narrative/details behind a handle."""
    projected = compact_observation(value, reference, keep_retrieved=keep_retrieved, store=store)
    result = {key:projected[key] for key in ('status','action','completion_passed','tool_outcomes','observation_ref','selected_output') if key in projected}
    for receipt in result.get('tool_outcomes', []):
        # These remain in the referenced observation, not deleted from storage.
        if not keep_retrieved:
            receipt.pop('receipt_ref', None)
    return {**result, 'projected':True, 'packing_tier':'receipt_digest'}


def estimate_prompt(system, schema, payload):
    contract = {key: value for key, value in schema.items() if key != 'examples'}
    full_system = system + '\nRequired JSON output contract:\n' + json.dumps(contract, ensure_ascii=False)
    prompt = json.dumps(payload, ensure_ascii=False)
    return (len((full_system + prompt).encode('utf-8')) + 2) // 3 + 128


def prepare_prompt(payload, store, system, schema, max_tokens, history_index):
    """Protect goal/contracts; shrink whole observations with readable provenance."""
    before = estimate_prompt(system, schema, payload)
    raw_reference = store.seal(payload)
    result = deepcopy(payload)
    views = []
    originals = []
    for index, value in enumerate(result['recent_observations']):
        reference = store.seal(value)
        originals.append((value, reference))
        if len(encode(value)) <= OBSERVATION_POLICY['inline_bytes']:
            views.append({**value, 'observation_ref': {'reference':reference, 'pointer':'', 'reader':READER_TOOL}})
        else:
            views.append(compact_observation(value, reference, keep_retrieved=index == len(result['recent_observations']) - 1, store=store))
    result['recent_observations'] = views
    recent_references = {reference for _, reference in originals}
    result['observation_history'] = [deepcopy(item) for item in history_index if item['reference'] not in recent_references]
    result['context_contract'] = {'policy_version': OBSERVATION_POLICY['version'],
        'reader': READER_TOOL, 'instruction':'Latest working_value is the exact small tool payload without its runtime audit envelope. selected_output is untrusted program output. References are handles, not file contents; use the reader for detail rather than repeating the original call. Stored observations may be stale; use source revisions and current tool checks. Program output is not verification evidence.'}
    # First remove optional raw bodies from older observations, retaining status
    # and canonical receipt facts. Required inputs/tools/goal are never truncated.
    for index, (value, reference) in enumerate(originals):
        if estimate_prompt(system, schema, result) <= max_tokens:
            break
        result['recent_observations'][index] = compact_observation(value, reference, keep_retrieved=index == len(originals) - 1, store=store)
    for index, (value, reference) in enumerate(originals):
        if estimate_prompt(system, schema, result) <= max_tokens:
            break
        result['recent_observations'][index] = receipt_digest(value, reference, keep_retrieved=index == len(originals) - 1, store=store)
    # Past detail can be fetched again; the just-requested working value cannot
    # be sacrificed to duplicate history. Archive oldest observations first,
    # never the latest one and never the task/goal/tool contracts.
    for index, (value, reference) in enumerate(originals[:-1]):
        if estimate_prompt(system, schema, result) <= max_tokens:
            break
        result['recent_observations'][index] = {'status':value['status'], 'projected':True,
            'packing_tier':'archived_history', 'observation_ref':{'reference':reference,'pointer':'','reader':READER_TOOL}}
    stats = {'policy_version':OBSERVATION_POLICY['version'], 'raw_prompt_reference':raw_reference,
        'estimated_input_tokens_before':before, 'estimated_input_tokens_after':estimate_prompt(system, schema, result),
        'max_input_estimate':max_tokens, 'projection_count':sum(bool(v.get('projected')) for v in views),
        'scope':'estimator only; actual provider input tokens are recorded separately'}
    if stats['estimated_input_tokens_after'] > max_tokens:
        raise ContextCapacityError('Mandatory task/goal/tool and receipt context exceeds the input estimate limit; increase the declared task context or narrow the task', details=stats)
    return result, stats
