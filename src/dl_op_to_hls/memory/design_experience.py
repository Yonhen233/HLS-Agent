"""Concrete design proposals, source observations and independently checked use.

Recognizing a code structure is not a C++ dependence proof. These records retain
specific methods without granting permission to transplant source arithmetic or
change the target oracle. Source truth, explanatory hypotheses and target effects
are represented separately.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

from .experience import digest


MODE = 'design_decision'
KINDS = ('directive_tuning', 'interleave_outputs', 'loop_reordering', 'storage_layout')
INSPECTIONS = ('dependencies', 'aliasing', 'access_mapping', 'feedback_latency',
               'resource_headroom', 'numerical_order', 'remainder_handling')
DECISION_SCHEMA = {'type': 'object', 'required': ['kind', 'problem', 'mechanism',
    'transformation', 'parameter_strategy', 'tradeoffs', 'inspect'], 'properties': {
    'kind': {'type': 'string', 'enum': list(KINDS)},
    **{key: {'type': 'string'} for key in ('problem', 'mechanism', 'transformation', 'parameter_strategy')},
    'tradeoffs': {'type': 'array', 'items': {'type': 'string'}},
    'inspect': {'type': 'array', 'items': {'type': 'string', 'enum': list(INSPECTIONS)}}}}
INVARIANTS = ['Preserve CURRENT arithmetic, per-output operation order, rounding, overflow and interface.',
              'Source parameters are observations, not target recommendations.',
              'Resolve required inspections before applying a transformation; silence is not evidence.',
              'Independent target functional and synthesis checks remain mandatory; no dependency override.']


def structure(source):
    """Recognize observed syntax only, never infer independence or successful HLS."""
    from .scheduling import observations
    clean = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.S)
    directives = observations({'source.cpp': source})
    loops = re.findall(r'for\s*\(\s*(?:const\s+)?(?:int|unsigned|size_t)\s+(\w+)\s*=', clean)
    # The same iteration counter split by modulus/division is an interleaving
    # witness. It does not establish absence of aliases or floating-point safety.
    modulo = set(re.findall(r'\b(\w+)\s*%\s*(\w+)', clean))
    divide = set(re.findall(r'\b(\w+)\s*/\s*(\w+)', clean))
    interleave = sorted(pair for pair in modulo & divide if pair[0] in loops)
    body = re.sub(r'^\s*#\s*pragma[^\n]*', '', clean, flags=re.M)
    body = re.sub(r'for\s*\([^)]*\)', '', body)
    return {'loops': loops, 'directives': directives,
            'interleaved_counters': [list(pair) for pair in interleave],
            'array_accesses': bool(re.search(r'\w+\s*\[', clean)),
            'has_assignment': bool(re.search(r'(?<![=!<>])=(?!=)', body))}


def compile_action(action, packets):
    """Preserve concrete source-linked method content behind immutable host guards."""
    from ..llm.schemas import validate_required
    from .actionable import anchored
    decision = action.get('decision') or {}
    validate_required(decision, DECISION_SCHEMA)
    if set(decision) != set(DECISION_SCHEMA['properties']):
        raise ValueError('Design decision contains unsupported fields')
    if any(not str(decision[key]).strip() for key in ('problem', 'mechanism', 'transformation', 'parameter_strategy')):
        raise ValueError('Design decision needs a concrete mechanism and parameter strategy')
    if not decision['tradeoffs'] or any(not v.strip() for v in decision['tradeoffs']):
        raise ValueError('Design decision must retain costs and failure boundaries')
    if not decision['inspect'] or not set(decision['inspect']) <= set(INSPECTIONS):
        raise ValueError('Design decision requires observable target inspections')
    snippet = action['source_snippet']
    if re.search(r'\bDEPENDENCE\b[^\n]*\bfalse\b', snippet, re.I):
        raise ValueError('A design label cannot authorize a dependence override')
    shape = structure(snippet)
    kind = decision['kind']
    if not shape['has_assignment'] or not shape['loops']:
        raise ValueError('A concrete design needs its loop/body context, not a bare pragma')
    if kind == 'interleave_outputs' and not shape['interleaved_counters']:
        raise ValueError('No source witness of the claimed interleaved iteration structure')
    if kind == 'directive_tuning' and not shape['directives']:
        raise ValueError('No observed scheduling directive in the source region')
    if kind in {'loop_reordering', 'storage_layout'}:
        before = action.get('before_snippet') or ''
        if not before or before == snippet:
            raise ValueError('Loop/layout transformation needs distinct before and after code')
    observations = []
    for packet in packets:
        measured = packet.get('measured_after') or {}
        if not all(measured.get(key) for key in ('resources', 'timing')):
            raise ValueError('Concrete design requires independently verified source hardware measurements')
        if not anchored(snippet, packet.get('implementation_after') or {}):
            raise ValueError('Concrete design region is not anchored in verified source')
        if kind in {'loop_reordering', 'storage_layout'} and not anchored(action['before_snippet'], packet.get('implementation_before') or {}):
            raise ValueError('Design before-region is not anchored')
        observations.append({'source_id': packet['id'], 'mathematical_problem': packet['mathematical_fingerprint'],
            'task': packet['task'], 'facts': packet['facts'], 'after': packet.get('measured_after'),
            'diagnostic': packet.get('diagnostic'), 'source_kind': packet.get('source_kind'),
            'before_measurement': packet.get('measured_before'), 'before_measurement_known': bool(packet.get('measured_before'))})
    return {**deepcopy(action), 'schema_version': 3, 'source_observations': observations,
            'host_invariants': list(INVARIANTS), 'source_structure': shape,
            'delivery_role': 'concrete_design_proposal', 'application_authorized': False,
            'explanation_status': 'hypothesis', 'transfer_benefit': 'unmeasured'}


def identity(action):
    """Keep different concrete transformations distinct; ignore provenance multiplicity."""
    return {key: action.get(key) for key in ('reuse_mode', 'decision', 'source_snippet', 'before_snippet',
            'parameter_features', 'adaptation', 'invariants', 'validation', 'host_invariants')}


def delivery(method):
    """Render complete execution content once; provenance remains a sealed attachment."""
    action = method['actionable']
    observations = action['source_observations']
    return {'title': method['title'], 'activation': method.get('activation'),
            'action': {'instruction': 'Consider the concrete decision below under its target inspections and host invariants.'},
            'actionable': {key: deepcopy(value) for key, value in action.items()
                          if key not in {'source_observations', 'source_structure'}},
            'source_evidence': {'count': len(observations), 'sha256': digest(observations),
                'independent_problems': len({r['mathematical_problem'] for r in observations}),
                'interpretation': 'Source observations support a hypothesis; target gain is unmeasured.'}}


def contrast_context(packet, packets):
    """Expose related complete decision observations, not an arbitrary last-N history."""
    shape = structure('\n'.join((packet.get('implementation_after') or {}).values()))
    levers = {value['lever'] for value in shape['directives']}
    rows = []
    for other in packets:
        other_shape = structure('\n'.join((other.get('implementation_after') or {}).values()))
        related = (other['mathematical_fingerprint'] == packet['mathematical_fingerprint'] or
                   bool(levers & {value['lever'] for value in other_shape['directives']}) or
                   bool(shape['interleaved_counters'] and other_shape['interleaved_counters']))
        if related:
            rows.append({'source_id': other['id'], 'source_kind': other.get('source_kind'),
                'source_facts': other['facts'], 'diagnostic': other.get('diagnostic'),
                'measured_after': other.get('measured_after'), 'measured_before': other.get('measured_before'),
                'code_sha256': digest(other.get('implementation_after')), 'evidence_refs': other['evidence_refs'],
                'interpretation': 'Related observation, not an isolated causal comparison.'})
    return rows


def check_application(item, declaration, sources):
    """Check model use against actual code; a match remains pending functional proof."""
    action = (item.get('method') or {}).get('actionable') or {}
    if action.get('reuse_mode') != MODE:
        return None
    application = declaration.get('application') or {}
    target = application.get('target_file')
    if isinstance(target, str):
        target = target.replace('\\', '/')
    region = application.get('target_snippet')
    result = {'memory_id': item['id'], 'method_sha256': digest(identity(action)),
              'declaration': declaration.get('decision', 'unresolved'),
              'source_sha256': digest(sources), 'correctness': 'unmeasured', 'benefit': 'unmeasured',
              'target_file': target, 'parameters': application.get('parameters', {}),
              'inspections': application.get('inspections', []), 'inspections_are_declarations': True}
    result['original_declaration'] = deepcopy(declaration)
    if declaration.get('decision') != 'adopted':
        return {**result, 'status': 'not_declared_adopted'}
    if not isinstance(target, str) or target not in sources or not isinstance(region, str) or not region.strip():
        return {**result, 'status': 'missing_code_binding'}
    from .actionable import anchored
    if not anchored(region, {target: sources[target]}):
        return {**result, 'status': 'declared_code_absent'}
    actual = structure(region)
    expected = action['decision']['kind']
    supported = (bool(actual['interleaved_counters']) if expected == 'interleave_outputs' else
                 bool(actual['directives']) if expected == 'directive_tuning' else None)
    result.update(target_snippet_sha256=digest(region), observed_structure=actual)
    if supported is False:
        return {**result, 'status': 'declared_structure_absent'}
    checked = parameter_checks(application.get('parameters') or {}, region, actual)
    result['parameter_checks'] = checked
    if any(row['matches'] is False for row in checked):
        return {**result, 'status': 'declared_parameters_mismatch'}
    # No success/credit is assigned for self-reported inspections or a regex.
    return {**result, 'status': 'structure_observed_pending_verification' if supported else 'code_bound_structure_unmeasured'}


def parameter_checks(parameters, source, observed):
    """Compare literal parameters, leaving expressions and unsupported names unknown."""
    clean = re.sub(r'/\*.*?\*/|//[^\n]*', '', source, flags=re.S)
    constants = dict(re.findall(r'\b(?:const|constexpr)\s+(?:int|unsigned|size_t)\s+(\w+)\s*=\s*(\d+)\s*;', clean))
    results = []
    for name, expected in parameters.items():
        values = []
        if name.lower() in {'factor', 'ii', 'mode'}:
            for row in observed['directives']:
                expression = (r'\b(cyclic|block|complete)\b' if name.lower() == 'mode' else
                              r'\b' + name + r'\s*=\s*(\w+)')
                values.extend(re.findall(expression, row['directive'], flags=re.I))
        elif name.lower() in {'tile', 'lanes'}:
            values = [pair[1] for pair in observed['interleaved_counters']]
        values = [constants.get(value, value) for value in values]
        known = [value for value in values if value.isdigit() or value in {'cyclic', 'block', 'complete'}]
        # Multiple distinct directives/parameters require an exact region, not a
        # lucky match elsewhere in a function. Unknown expressions stay unknown.
        matches = (str(expected) == known[0] if len(set(known)) == 1 and len(known) == len(values) else None)
        results.append({'parameter': name, 'declared': expected, 'observed_literals': sorted(set(known)), 'matches': matches})
    return results


def application_outcomes(root, events, *, verified=False):
    """Recompute code use from HTTP-bound artifacts and the current source revision.

    A functional receipt belongs to current exact files only. Old revisions and
    self-reported inspections cannot inherit a later successful run's credit.
    """
    from .experience import file_digest
    root = Path(root).resolve()
    if not any(event.get('event') == 'MemoryApplicationChecked' for event in events):
        return []

    def artifact(path, expected, *, payload=False):
        """Reject changed or escaped evidence before interpreting its contents."""
        path = Path(path).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError('Application evidence escaped or is missing')
        value = json.loads(path.read_text(encoding='utf-8'))
        if (digest(value) if payload else file_digest(path)) != expected:
            raise ValueError('Application evidence hash changed')
        return value

    bound = {e.get('memory_delivery_sha256') for e in events if e.get('event') == 'LLMRequestStarted'}
    deliveries = {}
    for event in events:
        if event.get('event') == 'MemoryInjected' and event.get('payload_sha256') in bound:
            value = artifact(event['artifact_path'], event['payload_sha256'], payload=True)
            for item in value.get('items', []):
                deliveries[(event['payload_sha256'], str(item['id']))] = item
    rows = []
    for event in events:
        if event.get('event') != 'MemoryApplicationChecked':
            continue
        value = artifact(event['artifact_path'], event['artifact_sha256'])
        revision = artifact(value['candidate_revision'], value['candidate_revision_sha256'])
        item = deliveries.get((value['delivery_sha256'], str(value['memory_id'])))
        if item is None or revision.get('delivery_sha256') != value['delivery_sha256']:
            raise ValueError('Application has no matching actual HTTP delivery')
        sources = revision['implementation_sources']
        expected = check_application(item, value['original_declaration'], sources)
        if expected is None or any(value.get(key) != content for key, content in expected.items()):
            raise ValueError('Application claims do not match the actual revision')
        current = bool(sources)
        for name, code in sources.items():
            path = (root / name).resolve()
            if root not in path.parents:
                raise ValueError('Implementation path escaped the current run')
            current = current and path.is_file() and path.read_text(encoding='utf-8') == code
        observed = value['status'] == 'structure_observed_pending_verification'
        rows.append({'memory_id': value['memory_id'], 'rule_id': item.get('rule_id'),
            'application_status': value['status'], 'current_revision': current,
            'code_sha256': value['source_sha256'], 'delivered': True,
            'functional_pass': True if current and observed and verified else None,
            'synthesis_current': True if current and observed and verified else None,
            'hardware_feasible': None,
            'verification_binding': 'current_verified_run' if current and observed and verified else 'unmeasured_or_superseded',
            'paired_evidence': False, 'causal_improvement_proven': False,
            'evidence_ref': {'path': event['artifact_path'], 'sha256': event['artifact_sha256']}})
    for row in rows:
        row['feedback_category'] = feedback_category(row)
    return rows


def feedback_category(record):
    """Separate delivery, implementation, correctness and measured utility feedback."""
    if not record.get('delivered'):
        return 'delivery_unmeasured'
    if record.get('current_revision') is False:
        return 'superseded_application_unmeasured'
    if record.get('application_status') in {'missing_code_binding', 'declared_code_absent', 'declared_structure_absent', 'declared_parameters_mismatch'}:
        return 'implementation_mismatch'
    if record.get('application_status') != 'structure_observed_pending_verification':
        return 'not_applied_or_unmeasured'
    if record.get('functional_pass') is False:
        return 'functional_regression'
    if record.get('functional_pass') is not True or record.get('hardware_feasible') is not True:
        return 'target_verification_incomplete_or_infeasible'
    if not record.get('paired_evidence'):
        return 'verified_execution_effect_unmeasured'
    return 'measured_improvement' if record.get('improved') is True else 'measured_tradeoff_or_no_gain'
