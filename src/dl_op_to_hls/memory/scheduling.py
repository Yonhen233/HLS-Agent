"""Source-grounded scheduling decisions, without authority to rewrite arithmetic.

The model can select an observed scheduling lever. A host-owned decision policy
defines its transferable meaning; a model's 'structural' label is not a proof of
dependence freedom. Delivered decisions remain inspection proposals, not patches.
"""
from __future__ import annotations

import re


MODE = 'schedule_decision'
DIRECTIVES = {
    'unroll': r'UNROLL(?:\s+factor\s*=\s*(?:[1-9]\d*|[A-Za-z_]\w*))?',
    'pipeline': r'PIPELINE(?:\s+II\s*=\s*(?:[1-9]\d*|[A-Za-z_]\w*))?',
    'array_partition': (r'ARRAY_PARTITION\s+variable\s*=\s*[A-Za-z_]\w*\s+'
                        r'(?:complete|cyclic\s+factor\s*=\s*(?:[1-9]\d*|[A-Za-z_]\w*)|'
                        r'block\s+factor\s*=\s*(?:[1-9]\d*|[A-Za-z_]\w*))'
                        r'(?:\s+dim\s*=\s*\d+)?'),
}


def directive_kind(snippet):
    """Accept one recognized directive, never arbitrary code or dependence overrides."""
    for kind, pattern in DIRECTIVES.items():
        if re.fullmatch(r'\s*#\s*pragma\s+HLS\s+' + pattern + r'\s*', snippet):
            return kind
    raise ValueError('A scheduling decision must cite one recognized source directive, not arithmetic code')


def observations(sources):
    """Expose actual source directives; their presence does not prove an optimal schedule."""
    result = []
    for name, code in sources.items():
        for line, snippet in enumerate(code.splitlines(), 1):
            try:
                kind = directive_kind(snippet)
            except ValueError:
                continue
            result.append({'file': name, 'line': line, 'directive': snippet.strip(), 'lever': kind})
    return result


def validate_decision(action, packets):
    """Ground an inspection decision without accepting model-written safety assertions."""
    from .actionable import anchored
    kind = directive_kind(action['source_snippet'])
    for packet in packets:
        sources = packet.get('implementation_after') or {}
        if not anchored(action['source_snippet'], sources):
            raise ValueError('Scheduling directive is absent from the verified source')
        if not any(item['directive'] == action['source_snippet'].strip() for item in observations(sources)):
            raise ValueError('Scheduling directive must be an actual source line')
        report = packet.get('measured_after') or {}
        if not all(isinstance(report.get(key), dict) and report[key] for key in ('resources', 'timing')):
            raise ValueError('Scheduling decisions require current source resource and timing measurements')
        if report['timing'].get('met') is not True:
            raise ValueError('Source scheduling evidence did not meet timing')
    return kind


def decision_policy(kind):
    """Render bounded actions and abort conditions independently of model prose."""
    shared = [
        'Keep the CURRENT task arithmetic, rounding stages, accumulation order, types and interface unchanged; do not copy source constants or arithmetic.',
        'Inspect the current loop dependencies, pointer aliasing and array access mapping. Unknown essentials authorize inspection only, never a dependence override.',
        'Use current shape, precision, target clock and measured resource headroom; the source factor and resource count are observations, not target recommendations.',
        'After a proposed change require independent functional verification and current synthesis; compare latency/II, timing and resource use. Reject infeasible changes and stop increasing parallelism when measured throughput stops improving.',
    ]
    decisions = {
        'unroll': [
            'Choose an independent iteration/output dimension. If a loop-carried recurrence or unresolved alias exists, abstain from this independent-lane transformation; do not reassociate a reduction.',
            'For each array compute simultaneous accesses from the proposed unroll factor and access stride. Check bank mapping and available ports before increasing lanes; port conflicts require a storage redesign or a smaller factor.',
            'Bound the proposed factor by current trip count, feasible per-cycle accesses and resource headroom. Keep a remainder guard when the trip count is not divisible; use a sequential measured adjustment, not an assumed optimal source factor.',
        ],
        'pipeline': [
            'Read the current achieved II and scheduling diagnostics. Distinguish recurrence latency from memory-port and operator-sharing limits before choosing a requested II.',
            'Preserve true recurrences. Address evidenced access/resource contention first; a lower requested II is a target, not a measured throughput guarantee.',
        ],
        'array_partition': [
            'Derive simultaneous index expressions and bank assignments from the current access pattern. Choose cyclic/block partition only when the mapping services those accesses; unknown indices require inspection, not an assertion of no conflict.',
            'Compare the port demand with available banks/ports and storage resource headroom. Do not copy a complete partition of a small source array into a large target without measuring storage and timing cost.',
        ],
    }
    return {'instruction': 'Use the evidenced scheduling lever as a conditional design decision, not an executable configuration.',
            'steps': shared[:3] + decisions[kind] + shared[3:]}


def build_action(action, packets, kind):
    """Keep provenance and concrete measurements while excluding unverified rewrite prose."""
    from .experience import digest
    # Model explanations remain in the immutable proposal ledger. They cannot
    # bypass numerical guards by calling an arbitrary rewrite a scheduling rule.
    observations_by_value = {}
    for packet in packets:
        value = {'source_packet': packet['id'], 'source_task': packet['task']['op_type'],
                 'source_shape': packet['task'].get('input_shape'),
                 'source_directive': action['source_snippet'].strip(),
                 'measured_after': packet['measured_after']}
        observations_by_value[digest(value)] = value
    return {'schema_version': 2, 'reuse_mode': MODE, 'lever': kind,
            'source_snippet': action['source_snippet'].strip(),
            'parameter_features': ['output_elements'],
            'adaptation': 'Re-derive loop, access and resource decisions from the current task; source directives are examples only.',
            'invariants': ['Preserve current arithmetic and interface; never assert false dependencies.'],
            'validation': ['Independent reference and current synthesis; unknown prerequisites block application.'],
            'source_observations': list(observations_by_value.values()),
            'transfer_benefit': 'unmeasured', 'delivery_role': 'inspection_decision',
            'application_authorized': False}


def conflict(kind, incident):
    """Known current conflicts abstain; missing facts never become application approval."""
    bottleneck = (incident or {}).get('bottleneck')
    conflicts = {'unroll': {'recurrence', 'loop_carried_dependency', 'aliasing', 'bank_conflict', 'resource_exhausted'},
                 'pipeline': {'aliasing', 'resource_exhausted'},
                 'array_partition': {'aliasing', 'resource_exhausted'}}
    return bottleneck in conflicts[kind]


def action_identity(action):
    """Source multiplicity must not turn the same decision into novel advice."""
    if action and action.get('reuse_mode') == 'design_decision':
        from .design_experience import identity
        return identity(action)
    if not action or action.get('reuse_mode') != MODE:
        return action
    return {key:action[key] for key in ('schema_version','reuse_mode','lever','delivery_role','application_authorized')}


def delivery_method(method):
    """Summarize all scheduling observations without a count cutoff or repeated source IDs."""
    if (method.get('actionable') or {}).get('reuse_mode') == 'design_decision':
        from .design_experience import delivery
        return delivery(method)
    from copy import deepcopy
    from .experience import digest
    result = deepcopy({key:value for key,value in method.items() if key != 'evidence_refs'})
    action = result.get('actionable') or {}
    if action.get('reuse_mode') != MODE:
        return result
    rows = action.pop('source_observations')
    metrics = {}
    factors = []
    for row in rows:
        factor = re.search(r'\bfactor\s*=\s*(\d+)\b', row['source_directive'])
        if factor:
            factors.append(int(factor[1]))
        for group, values in row['measured_after'].items():
            if not isinstance(values, dict):
                continue
            for key, value in values.items():
                if type(value) in (int, float):
                    metrics.setdefault(group+'.'+key, []).append(value)
    # The exact anchored excerpt is one policy illustration, not a quota on
    # admitted sources. Every observation remains in the sealed candidate.
    action['source_evidence_summary'] = {
        'observations':len(rows), 'observations_sha256':digest(rows),
        'operators':sorted({row['source_task'] for row in rows}),
        'measured_ranges':{key:{'min':min(values),'max':max(values),'measured':len(values)} for key,values in metrics.items()},
        'explicit_factor_range': {'min':min(factors),'max':max(factors),'observations':len(factors)} if factors else None,
        'interpretation':'All source observations summarized; measurements are not target recommendations or causal gains.',
    }
    result.pop('source_packet_ids', None)
    return result
