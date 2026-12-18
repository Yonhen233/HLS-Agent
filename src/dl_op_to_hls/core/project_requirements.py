"""Source-linked project acceptance constraints; never infer private oracle types.

The prose recognizer deliberately covers a bounded numeric grammar, not arbitrary
natural-language entailment. Task owners can declare additional requirements;
required items without a checker remain unverified and cannot certify success.
"""
from copy import deepcopy
import hashlib
import math
import re


REQUIREMENTS_VERSION = 1
METRICS = {'latency_cycles', 'interval_cycles', 'estimated_clock_ns', 'bram_18k', 'dsp', 'ff', 'lut'}
SCOPE = 'declared_and_recognized_numeric_constraints; not complete prose entailment'


def capability_coverage(contract):
    """Declare supported proof levels without silently adding stages to the owner's contract."""
    rows = [{'requirement': 'functional', 'stage': 'csim', 'supported': True,
             'evidence_scope': 'pinned C simulation suite'},
            {'requirement': 'hardware_estimates', 'stage': 'csynth', 'supported': True,
             'evidence_scope': 'HLS estimated resources, latency, interval and clock'}]
    for item in contract.get('compiled_requirements', {}).get('requirements', []):
        rows.append({'requirement': item['id'], 'stage': 'csynth' if item['checker'] == 'metric_max' else None,
                     'supported': item['checker'] == 'metric_max', 'required': item['required'],
                     'description': item['description'], 'evidence_scope': 'declared checker only'})
    return {'requirements': rows, 'unsupported_backends': ['rtl_cosimulation', 'place_and_route'],
            'blocking_requirements': [r['requirement'] for r in rows if r.get('required') and not r['supported']]}
_NUMBER = r'(\d+(?:\.\d+)?)'
_UPPER = r'\s*(?:<=|≤|(?:at most|no more than)\s+)\s*'
_PATTERNS = [
    ('interval_cycles', rf'\b(?:initiation\s+interval|II){_UPPER}{_NUMBER}(?:\s+cycles?)?'),
    ('latency_cycles', rf'\b(?:maximum\s+)?latency{_UPPER}{_NUMBER}\s+cycles?'),
    ('estimated_clock_ns', rf'\bclock\s+period{_UPPER}{_NUMBER}\s*ns\b'),
    *[(metric, rf'\b{word}(?:\s+(?:usage|count|blocks?))?{_UPPER}{_NUMBER}\b')
      for metric, word in [('dsp', 'DSP'), ('ff', 'FF'), ('lut', 'LUT'), ('bram_18k', 'BRAM_18K')]],
]
_RATE = re.compile(r'\b(one|\d+)\s+(?:sample|input|transaction)s?\s+per\s+(?:(one|\d+)\s+)?clock\s+cycles?\b', re.I)
_MANDATORY_PERFORMANCE = re.compile(r'\b(?:must|shall|required)\b.*\b(?:throughput|latency|interval|clock|DSP|LUT|FF|BRAM|memory banks?|dual.port)\b', re.I)


def finite_bound(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def compile_project_contract(task):
    """Strengthen limits from public/structured goals and pin their provenance."""
    original = task['project_contract']
    contract = deepcopy(original)
    previous = contract.pop('compiled_requirements', None)
    if previous is not None:
        if not isinstance(previous, dict) or 'declared_limits' not in previous:
            raise ValueError('Malformed compiled project requirements')
        contract['limits'] = deepcopy(previous['declared_limits'])
    declared_limits = deepcopy(contract.get('limits') or {})
    description = task.get('description') or ''
    if not isinstance(description, str):
        raise ValueError('Project description must be text')
    description_hash = hashlib.sha256(description.encode('utf-8')).hexdigest()
    limits, rows = {}, []

    def add(identifier, text, metric, maximum, required, source):
        if type(required) is not bool:
            raise ValueError('Requirement required must be a boolean')
        if metric is not None and not isinstance(metric, str):
            raise ValueError('Requirement metric must be text or null')
        if metric in METRICS and not finite_bound(maximum):
            raise ValueError('Requirement maximum must be finite and nonnegative')
        checkable = metric in METRICS
        rows.append({'id': identifier, 'description': text, 'required': required,
                     'checker': 'metric_max' if checkable else 'unverified',
                     'metric': metric, 'maximum': maximum, 'source': source})
        if required and checkable:
            limits[metric] = min(limits.get(metric, maximum), maximum)

    for metric, maximum in declared_limits.items():
        if metric not in METRICS:
            raise ValueError(f'Unknown project metric: {metric}')
        add(f'limit.{metric}', f'{metric} <= {maximum}', metric, maximum, True,
            {'field': f'project_contract.limits.{metric}', 'value': maximum})
    clock = contract['clock_period']
    add('device.clock', 'Meet the requested clock period', 'estimated_clock_ns', clock, True,
        {'field': 'project_contract.clock_period', 'value': clock})

    declarations = contract.get('requirements', [])
    if not isinstance(declarations, list) or len(declarations) > 128:
        raise ValueError('Project requirements must be a list of at most 128 items')
    identifiers = set()
    for index, item in enumerate(declarations):
        if not isinstance(item, dict) or not isinstance(item.get('id'), str) or not item['id'].strip() or item['id'] in identifiers:
            raise ValueError('Declared project requirements need unique nonempty IDs')
        identifiers.add(item['id'])
        source = {'field': f'project_contract.requirements[{index}]'}
        quote = item.get('source_quote')
        if quote is not None:
            if not isinstance(quote, str) or not quote or quote not in description:
                raise ValueError('Requirement source_quote is not present in the public description')
            source = {'field': 'description', 'sha256': description_hash, 'quote': quote,
                      'start': description.index(quote), 'end': description.index(quote) + len(quote)}
        add('declared.' + item['id'], str(item.get('description') or item['id']), item.get('metric'),
            item.get('maximum'), item.get('required', True), source)

    recognized = []
    def prose(match, metric, maximum):
        prefix = description[description.rfind('\n', 0, match.start()) + 1:match.start()]
        if re.search(r'\b(?:baseline|previous|example|measured|observed|not required|need not|no requirement)\b', prefix, re.I):
            return  # Descriptive observations are not new acceptance requirements.
        source = {'field': 'description', 'sha256': description_hash, 'quote': match.group(),
                  'start': match.start(), 'end': match.end()}
        add(f'public.{match.start()}.{metric or "unverified"}', match.group(), metric, maximum, True, source)
        recognized.append((match.start(), match.end()))

    for metric, pattern in _PATTERNS:
        for match in re.finditer(pattern, description, re.I):
            prose(match, metric, float(match.group(1)))
    for match in _RATE.finditer(description):
        count = 1 if match.group(1).lower() == 'one' else int(match.group(1))
        period = 1 if match.group(2) is None or match.group(2).lower() == 'one' else int(match.group(2))
        # Multiple samples/cycle requires an interface/packing interpretation;
        # scalar function II alone cannot prove that requirement.
        prose(match, 'interval_cycles' if count == 1 and period > 0 else None, period if count == 1 else None)
    offset = 0
    for line in description.splitlines(keepends=True):
        if _MANDATORY_PERFORMANCE.search(line) and not any(offset <= a < offset + len(line) for a, b in recognized):
            if not any(r['source'].get('quote') in line for r in rows if r['source'].get('quote')):
                add(f'public.{offset}.unverified', line.strip(), None, None, True,
                    {'field': 'description', 'sha256': description_hash, 'quote': line.rstrip('\r\n'),
                     'start': offset, 'end': offset + len(line.rstrip('\r\n'))})
        offset += len(line)
    contract['limits'] = limits
    contract['compiled_requirements'] = {'version': REQUIREMENTS_VERSION, 'scope': SCOPE,
        'description_sha256': description_hash, 'declared_limits': declared_limits, 'requirements': rows,
        'unverified_required': [r['id'] for r in rows if r['required'] and r['checker'] == 'unverified']}
    if previous is not None and contract != original:
        raise ValueError('Compiled project requirements changed or no longer match the public task')
    return contract


def evaluate_requirements(contract, metrics, *, current_synthesis):
    """Unknown metrics/checkers stay unverified, never zero or implicit success."""
    compiled = contract.get('compiled_requirements')
    if not compiled:
        return {'scope': 'legacy_limits_only', 'requirements': [], 'unverified_required': [], 'passed': True}
    outcomes = []
    for item in compiled['requirements']:
        value = metrics.get(item['metric'])
        status = 'unverified'
        if item['checker'] == 'metric_max' and current_synthesis and finite_bound(value):
            status = 'satisfied' if value <= item['maximum'] else 'failed'
        outcomes.append({**item, 'observed': value, 'status': status})
    return {'scope': compiled['scope'], 'requirements': outcomes,
            'unverified_required': [r['id'] for r in outcomes if r['required'] and r['status'] == 'unverified'],
            'passed': all(not r['required'] or r['status'] == 'satisfied' for r in outcomes)}
