"""Concrete, source-anchored HLS recipes and observable adaptation parameters.

These are advisory code examples, never executable plugins or proofs of transfer.
The current independent oracle and synthesis constraints remain authoritative.
"""
from __future__ import annotations

import math
import re
from .design_experience import DECISION_SCHEMA


PARAMETERS = {'input_elements', 'output_elements', 'input_rank', 'output_rank',
              'reduction_length', 'independent_outputs', 'bitwidth', 'integer_bits',
              'fractional_bits', 'has_bias', 'weights_constant'}
STRUCTURAL = PARAMETERS | {'arithmetic_contract'}
ACTION_SCHEMA = {'type': 'object', 'required': ['source_snippet', 'parameter_features',
    'adaptation', 'invariants', 'validation'], 'properties': {
    'reuse_mode': {'type': 'string', 'enum': ['arithmetic_recipe', 'schedule_decision', 'design_decision']},
    'decision': DECISION_SCHEMA,
    'source_snippet': {'type': 'string'}, 'before_snippet': {'type': 'string'},
    'parameter_features': {'type': 'array', 'items': {'type': 'string', 'enum': sorted(PARAMETERS)}},
    'adaptation': {'type': 'string'}, 'invariants': {'type': 'array', 'items': {'type': 'string'}},
    'validation': {'type': 'array', 'items': {'type': 'string'}}}}


def task_structure(task):
    """Derive only dimensions and arithmetic stages defined by the supported oracle."""
    from ..core.independent_oracle import SUPPORTED, reference_problem
    if task.get('op_type') not in SUPPORTED:
        return {}
    problem = reference_problem(task)
    op = task['op_type']
    value = {}
    for name in ('input', 'output'):
        shape = task.get(name + '_shape')
        if isinstance(shape, list) and shape and all(type(n) is int and n > 0 for n in shape):
            value[name + '_elements'] = math.prod(shape)
            value[name + '_rank'] = len(shape)
    shape = task.get('input_shape') or []
    if op == 'Dense' and len(shape) == 1:
        value['reduction_length'] = shape[0]
    elif op == 'MatMul' and len(shape) == 2:
        value['reduction_length'] = shape[1]
    elif op == 'Conv2D' and len(shape) == 3:
        params = problem['operator_params']
        kernel = params.get('kernel_size', params.get('kernel', [3, 3]))
        if isinstance(kernel, (list, tuple)) and len(kernel) == 2 and all(type(n) is int and n > 0 for n in kernel):
            value['reduction_length'] = math.prod(kernel) * shape[2]
    if op in {'Dense', 'MatMul', 'Conv2D'} and 'output_elements' in value:
        value['independent_outputs'] = value['output_elements']
    value['has_bias'] = op in {'Dense', 'Conv2D'}
    value['weights_constant'] = bool((problem.get('operator_params') or {}).get('weights')) if op == 'Conv2D' else False
    # Do not merge mathematically different rounding stages under "fixed point".
    value['arithmetic_contract'] = {
        'Dense': 'per_product_floor_then_sum_and_output_wrap',
        'MatMul': 'per_product_floor_then_sum_and_output_wrap',
        'Conv2D': 'per_product_floor_then_sum_and_output_wrap',
        'ScaleShift': 'quantized_constants_product_floor_then_shift_and_wrap',
        'Add': 'sum_then_output_wrap', 'ReLU': 'signed_zero_clamp'}[op]
    return value


def code_tokens(source):
    """Ignore comments and formatting for anchor matching, not C++ semantic proof."""
    stripped = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.S)
    return re.findall(r'[A-Za-z_]\w*|\d+(?:\.\d+)?|\S', stripped)


def anchored(snippet, sources):
    """Require an exact token sequence in an immutable implementation file."""
    needle = code_tokens(snippet)
    if not needle:
        return False
    for text in sources.values():
        haystack = code_tokens(text)
        if any(haystack[i:i+len(needle)] == needle for i in range(len(haystack)-len(needle)+1)):
            return True
    return False


def validate_action(action, packets):
    """Reject generic advice and invented code; retain unproven transfer explicitly."""
    from ..llm.schemas import validate_required
    validate_required(action, ACTION_SCHEMA)
    if set(action) - set(ACTION_SCHEMA['properties']):
        raise ValueError('Actionable procedure contains unsupported fields')
    snippet = action['source_snippet']
    tokens = set(code_tokens(snippet))
    scheduling = action.get('reuse_mode') == 'schedule_decision'
    designing = action.get('reuse_mode') == 'design_decision'
    if not scheduling and '=' not in tokens and not ({'for', '#', 'pragma'} <= tokens):
        raise ValueError('A recipe needs an actual arithmetic/storage implementation, not a validation reminder')
    if not action['parameter_features'] or not set(action['parameter_features']) <= PARAMETERS:
        raise ValueError('A recipe needs observable adaptation parameters')
    if (not action['adaptation'].strip() or not action['invariants'] or not action['validation']
            or any(not value.strip() for value in action['invariants'] + action['validation'])):
        raise ValueError('A recipe needs adaptation, preserved semantics and revalidation steps')
    for packet in packets:
        if not anchored(snippet, packet.get('implementation_after') or {}):
            raise ValueError('Recipe code is absent from a verified source implementation')
        if any(feature not in packet['facts'] for feature in action['parameter_features']):
            raise ValueError('Recipe parameter is not observed in every source')
        if packet.get('source_kind') == 'verified_transition' and not scheduling and not designing:
            before = action.get('before_snippet') or ''
            if not anchored(before, packet.get('implementation_before') or {}):
                raise ValueError('Transformation requires an anchored pre-change implementation')
            if code_tokens(before) == code_tokens(snippet):
                raise ValueError('A transformation cannot just repeat unchanged source')
    if designing:
        from .design_experience import compile_action
        return compile_action(action, packets)
    if 'decision' in action:
        raise ValueError('Concrete decision fields require design_decision mode')
    if scheduling:
        from .scheduling import validate_decision, build_action
        return build_action(action, packets, validate_decision(action, packets))
    return {'schema_version': 1, **action, 'transfer_benefit': 'unmeasured',
            'parameter_binding': 'derive from current task facts; never reuse source tensor constants'}


def covered_by_contract(item, capabilities):
    """Recognize exact known process capabilities already supplied by the harness."""
    method = item.get('method') or {}
    if method.get('actionable'):
        return False
    scope = item.get('transfer_scope') or method.get('scope') or {}
    trigger = method.get('trigger') or {}
    return (scope.get('kind') == 'numerical_contract'
            and trigger.get('verification') == 'independent_integer_reference'
            and 'independent_integer_reference' in capabilities
            and 'quantization_preservation' in capabilities)
