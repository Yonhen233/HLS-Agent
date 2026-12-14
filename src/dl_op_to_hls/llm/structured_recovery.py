"""Bounded, lossless repair inputs and preservation of executable control fields."""
import json

RECOVERY_POLICY = {'version': 7, 'max_response_bytes': 65536, 'max_context_bytes': 65536,
                   'structural_validation': 'shared_with_execution',
                   'action_alias':'A tool name used as action may canonicalize to call_tool only when tool and arguments are preserved.'}
CONTROL_FIELDS = {'assigned_tool', 'assigned_specialist', 'dependencies', 'tool',
                  'action', 'decision', 'source', 'arguments', 'requests'}


class DecisionRegenerationRequired(ValueError):
    """There is no complete executable intent for a format-only repair to preserve."""


class AdvisoryFormatError(ValueError):
    """A received advisory reply can be archived without another inference."""
    def __init__(self, message, reply):
        """Retain exactly the rejected payload for the durable advisory record."""
        super().__init__(message)
        self.reply = reply


def has_repairable_decision(controls):
    actions = controls.get('action', [])
    if len(actions) != 1:
        return False
    if actions == ['call_tool']:
        return (len(controls.get('tool', [])) == len(controls.get('arguments', [])) == 1
                and isinstance(controls['tool'][0], str) and isinstance(controls['arguments'][0], dict)
                and not controls.get('requests') and not controls.get('source'))
    if actions == ['batch_tool_calls']:
        batches = controls.get('requests', [])
        return (len(batches) == 1 and bool(batches[0]) and isinstance(batches[0], list)
                and all(isinstance(r, dict) and isinstance(r.get('tool'), str)
                        and isinstance(r.get('arguments'), dict) for r in batches[0])
                and not controls.get('source'))
    if actions == ['program']:
        return len(controls.get('source', [])) == 1 and isinstance(controls['source'][0], str)
    return actions == ['finish'] and not any(controls.get(k) for k in ('tool','arguments','requests','source'))


def control_fields(text):
    """Read complete JSON key/value tokens even when enclosing syntax is broken.

    Strings are consumed atomically, so quoted code/prose cannot masquerade as
    control keys. Schema definitions (object-valued tool/action fields) are ignored.
    This extracts constraints for validation; it never manufactures an executable plan.
    """
    decoder, result, pos = json.JSONDecoder(), {}, 0
    while pos < len(text):
        if text[pos] != '"':
            pos += 1
            continue
        try:
            key, end = decoder.raw_decode(text, pos)
        except ValueError:
            break  # An incomplete string is not evidence of another control field.
        cursor = end
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if key in CONTROL_FIELDS and cursor < len(text) and text[cursor] == ':':
            cursor += 1
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            try:
                value, _ = decoder.raw_decode(text, cursor)
            except ValueError:
                value = object()
            valid = isinstance(value, str) or value is None
            if key == 'dependencies':
                valid = isinstance(value, list) and all(isinstance(v, str) for v in value)
            elif key == 'arguments':
                valid = isinstance(value, dict)
            elif key == 'requests':
                valid = isinstance(value, list)
            if valid:
                result.setdefault(key, []).append(value)
        pos = end
    return result


def complete_top_fields(text):
    """Extract only complete top-level JSON values; never search prose or reasoning.

    Missing separators/final outer brace are repairable. An incomplete nested
    assignment, duplicate key or unrecognized suffix cannot establish intent.
    """
    def pairs(rows):
        result = {}
        for key, value in rows:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    decoder = json.JSONDecoder(object_pairs_hook=pairs)
    text, fields = text.strip(), {}
    if not text.startswith('{'):
        raise DecisionRegenerationRequired('No complete top-level JSON decision')
    pos = 1
    try:
        while pos < len(text):
            while pos < len(text) and text[pos] in ' \r\n\t,':
                pos += 1
            if pos == len(text):
                break
            if text[pos] == '}':
                if text[pos + 1:].strip():
                    raise ValueError('Unexpected decision suffix')
                break
            key, pos = decoder.raw_decode(text, pos)
            if not isinstance(key, str) or key in fields:
                raise ValueError('Invalid/duplicate decision key')
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos == len(text) or text[pos] != ':':
                raise ValueError('Incomplete decision field')
            pos += 1
            while pos < len(text) and text[pos].isspace():
                pos += 1
            fields[key], pos = decoder.raw_decode(text, pos)
    except ValueError as error:
        raise DecisionRegenerationRequired('Decision intent is incomplete; no format-only repair is authorized') from error
    return fields


def planner_fields(original, parsed, schema):
    fields = parsed if isinstance(parsed, dict) else complete_top_fields(original)
    branches = schema.get('oneOf') or [schema]
    branch = next((b for b in branches if
        b.get('properties', {}).get('action', {}).get('const') == fields.get('action')), schema)
    properties = branch.get('properties', {}) or schema.get('properties', {})
    from .decision_codec import normalize_payload
    fields = normalize_payload(fields, schema)
    unknown = set(fields) - set(properties)
    if unknown:
        raise DecisionRegenerationRequired('Unknown planner fields cannot be silently removed: ' + ', '.join(sorted(unknown)))
    protected = {k: v for k, v in fields.items() if k != 'reason'}
    # Syntax repair may not invent a missing action, source, assignment or permission.
    required = set(branch.get('required', [])) - {'reason'}
    if not protected.get('action') or not required <= protected.keys():
        raise DecisionRegenerationRequired('No complete planner command to preserve')
    return protected


def repair_input(original, parsed, schema, error, context):
    for value, limit in [(original, 'max_response_bytes'), (context, 'max_context_bytes')]:
        if len(value.encode('utf-8')) > RECOVERY_POLICY[limit]:
            raise ValueError('Structured recovery input exceeds its bound; regenerate explicitly, never repair a truncated control payload')
    controls = control_fields(original)
    enum = schema.get('properties', {}).get('action', {}).get('enum', [])
    if (len(controls.get('action', [])) == 1 and len(controls.get('tool', [])) == 1
            and controls['action'] == controls['tool'] and controls['action'][0] not in enum
            and 'call_tool' in enum and 'arguments' in controls):
        controls['action'] = ['call_tool']
    if schema.get('title') == 'ToolProgramDecision' and not has_repairable_decision(controls):
        raise DecisionRegenerationRequired('No complete tool action to preserve; request a fresh decision from current Runtime evidence')
    # A format repair may remove an undeclared envelope field, but cannot
    # silently replace a planner's supplied goal, candidate branch or experiment.
    decision_fields = (planner_fields(original, parsed, schema)
                       if schema.get('title') == 'TodoPlanDecision' else None)
    return {'schema': schema, 'validation_error': error, 'parsed_payload': parsed,
            'parse_state': 'parsed' if parsed is not None else 'partial' if decision_fields else 'unavailable',
            'raw_response': original, 'context_prompt': context,
            'protected_decision_fields': decision_fields,
            'protected_control_fields': controls, 'recovery_policy': RECOVERY_POLICY,
            'repair_rules': ['Return the instance, not its JSON schema.',
                'Repair syntax/required fields or remove schema-forbidden fields only. Preserve supplied control fields, tools, dependencies, arguments, source and protected_decision_fields.',
                'The original and context are complete within declared bounds. Never replace executable nodes with descriptions or null tool routes.',
                'Do not invent authority, goals or tools. Runtime validates the repaired instance independently.']}


def validate_repair(original_controls, repaired, decision_fields=None):
    actual = control_fields(json.dumps(repaired, ensure_ascii=False))
    for key, values in original_controls.items():
        if actual.get(key) != values:
            raise ValueError(f'Structured recovery changed protected control field: {key}; regenerate explicitly')
    if decision_fields is not None:
        actual_decision = {k: v for k, v in repaired.items() if k != 'reason'}
        if json.dumps(actual_decision, sort_keys=True) != json.dumps(decision_fields, sort_keys=True):
            raise ValueError('Structured recovery changed protected decision fields; regenerate explicitly')
