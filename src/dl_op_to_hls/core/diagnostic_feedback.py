"""Bounded failure evidence from full tool logs, independent of benchmark identity."""
import re
from copy import deepcopy

FEEDBACK_POLICY = {'version': 4, 'records': 'validation_messages_only', 'page_bytes': 100000,
                   'navigation': 'page_descriptor_count_and_direct_initial_record_read'}


def diagnostic_feedback(text, *, log_ref=None):
    lines = str(text or '').splitlines()
    errors = [i for i, line in enumerate(lines)
              if re.search(r'\berror:|fatal error:|ERROR:', line, re.I)]
    mismatches = [line for line in lines if re.search(
        r'\bmismatch\b|non.?finite|\bnan\b|\binfinity\b|error at test|expected.*(?:got|actual)|(?:got|actual).*expected', line, re.I)]
    summary = [line for line in lines if re.search(r'Test Failed|Test Passed|\d+ mismatches|compilation error', line, re.I)]
    # Keep representative beginning AND end, never interpret the tail as the population.
    samples = list(dict.fromkeys(mismatches[:3] + mismatches[-2:]))
    # Unknown failing formats retain bounded original evidence instead of an
    # apparently authoritative empty diagnosis. This never exposes oracle code.
    fallback = []
    if summary and any('fail' in s.lower() for s in summary) and not samples:
        at = next(i for i, line in enumerate(lines) if line in summary and 'fail' in line.lower())
        fallback = lines[max(0, at-5):at+2]
    first_error = lines[max(0, errors[0]-1):errors[0]+3] if errors else []
    count = re.search(r'(\d+) mismatches(?: detected)? out of (\d+) cases', str(text), re.I)
    # Expose emitted validation messages, not source listings or arbitrary
    # compiler output which may contain private testbench implementation text.
    public_message = re.compile(r'^\s*(?:Mismatch\b|Error at test\b|Test (?:Failed|Passed)\b|\d+ mismatches\b|Expected\b|(?:got|actual)\b|non.?finite\b)', re.I)
    records = [{'line': i + 1, 'text': line} for i, line in enumerate(lines)
               if public_message.search(line) and (line in mismatches or line in summary)]
    return {'first_error': [s[:500] for s in first_error],
            'representative_failures': [s[:400] for s in samples],
            'summary': [s[:400] for s in list(dict.fromkeys(summary))[-3:]],
            'mismatch_count': int(count[1]) if count else None,
            'test_cases': int(count[2]) if count else None,
            'failure_samples': [{'text': s[:400], 'line': lines.index(s)+1} for s in samples],
            'unparsed_failure_context': [s[:500] for s in fallback],
            'count_scope': 'mismatches may count elements; cases may count cycles; do not divide to infer failure rate',
            'log_ref': log_ref,
            'records': records,
            'record_scope': 'All recognized standalone public validation failure/summary messages. Other formats are not parsed; this is not arbitrary log access or oracle source.',
            'input_vectors': {'available': False, 'reason': 'No structured public input-vector contract is supplied by this validator. Do not infer inputs from mismatch output.'},
            'scope': 'Samples from the full validation log; not exhaustive and not acceptance proof.'}


def feedback_view(feedback, store, *, revision=None, stage=None, log_sha256=None):
    """Reseal approved feedback into the current task scope after every Replan."""
    value = deepcopy(feedback)
    records = value.pop('records', None)
    if records is not None:
        import json
        pages, chunk = [], []
        for record in records:
            if chunk and len(json.dumps([*chunk, record]).encode()) > FEEDBACK_POLICY['page_bytes']:
                pages.append({'reference': store.seal(chunk), 'items': len(chunk)})
                chunk = []
            chunk.append(record)
        if chunk:
            pages.append({'reference': store.seal(chunk), 'items': len(chunk)})
        from .observation_bounds import archive_handle
        value['full_feedback'] = archive_handle(store, pages, metadata={
            'revision': revision, 'stage': stage, 'log_ref': value.get('log_ref'),
            'log_sha256': log_sha256, 'record_count': len(records), 'scope': value.get('record_scope')})
        value['full_feedback']['record_count'] = len(records)
    value['log_access'] = 'log_ref is audit provenance, not a project.read path. Use full_feedback handles for recorded validation messages; custom tests are unavailable unless explicitly in the catalog.'
    return value
