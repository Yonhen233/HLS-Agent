"""Keep complete prompt inputs on disk and pack whole records by actual budget."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from .token_budget import TokenBudgetManager


def source_reference(value, context, label):
    """Seal full input once; never claim an unavailable in-memory source is a file."""
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    sha = hashlib.sha256(raw.encode('utf-8')).hexdigest()
    ref = {'sha256': sha, 'available': False}
    root = context.get('run_dir')
    if root:
        name = re.sub(r'[^a-zA-Z0-9_-]', '_', label)
        path = Path(root) / 'context_inputs' / f'{name}_{sha}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError('Context source integrity mismatch')
        else:
            path.write_text(raw, encoding='utf-8')
        ref.update(path=str(path), available=True)
    if isinstance(value, (list, dict)):
        ref['count'] = len(value)
    return ref


def pack_records(records, max_tokens, estimator=None):
    """Keep complete unique records that fit, including small records after large ones."""
    estimator = estimator or TokenBudgetManager()
    result, seen = [], set()
    for item in records:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
        if key in seen:
            continue
        seen.add(key)
        if estimator.estimate_tokens(result + [item]) <= max_tokens:
            result.append(deepcopy(item))
    return result


def project_payload(payload, context, label, max_tokens, protected=()):
    """Bound the complete user payload without cutting identifiers or evidence strings.

    Lists keep whole records in caller relevance order. Large nested objects become
    references into the sealed input. Required contracts remain exact or fail
    explicitly. Runtime values and actual tool arguments are never changed.
    """
    estimator = TokenBudgetManager()
    result = deepcopy(payload)
    if estimator.estimate_tokens(result) <= max_tokens:
        return result
    reference = source_reference(payload, context, label)
    result['context_source'] = reference
    result['context_projection'] = {'policy': 'whole_records_with_source_reference', 'fields': {}}
    blocked = set(protected) | {'context_source', 'context_projection'}
    lists = {}
    while estimator.estimate_tokens(result) > max_tokens:
        eligible = [key for key in result if key not in blocked]
        if not eligible:
            raise ValueError(f'Prompt contract requires {estimator.estimate_tokens(result)} tokens; budget is {max_tokens}')
        key = max(eligible, key=lambda field: estimator.estimate_tokens(result[field]))
        original = result[key]
        blocked.add(key)
        if isinstance(original, list):
            result[key] = []
            info = {'source_count': len(original), 'selected_count': 0, 'json_pointer': '/' + key.replace('~', '~0').replace('/', '~1')}
            result['context_projection']['fields'][key] = info
            lists[key] = original
        else:
            result[key] = {'context_ref': 'context_source', 'json_pointer': '/' + key.replace('~', '~0').replace('/', '~1')}
    # Refill only after all required metadata fits, so another large field cannot
    # starve a collection that was considered earlier.
    for key in payload:
        if key in lists:
            info = result['context_projection']['fields'][key]
            seen = set()
            for item in lists[key]:
                signature = json.dumps(item, sort_keys=True, ensure_ascii=False, default=str)
                if signature in seen:
                    continue
                seen.add(signature)
                result[key].append(item)
                info['selected_count'] = len(result[key])
                if estimator.estimate_tokens(result) > max_tokens:
                    result[key].pop()
                    info['selected_count'] = len(result[key])
    return result


def error_view(error, context, max_tokens=600):
    """Keep actionable error fields while sealing nested logs and duplicate repair evidence."""
    if not isinstance(error, dict):
        return error
    result = deepcopy(error)
    result['source_reference'] = source_reference(error, context, 'error_input')
    details = result.get('details')
    if isinstance(details, dict):
        if 'repair_evidence' in details:
            details['repair_evidence'] = {'context_ref': 'source_reference', 'json_pointer': '/details/repair_evidence'}
        result['details'] = project_payload(details, context, 'error_details', max_tokens)
    return project_payload(result, context, 'error_view', max_tokens,
                           protected=('error_type', 'recoverable', 'source', 'source_reference'))


def report_view(report):
    """Project measured hardware fields and current receipt identity once per prompt."""
    if not isinstance(report, dict):
        return deepcopy(report)
    keys = ('status', 'latency', 'interval', 'resources', 'timing', 'resource_feasible', 'report_path', 'part', 'clock_period')
    result = {key: deepcopy(report[key]) for key in keys if key in report}
    receipt = report.get('evidence_receipt') or {}
    if receipt:
        assessment = receipt.get('evidence_assessment') or {}
        result['evidence_receipt'] = {key: receipt[key] for key in ('valid', 'evidence_class', 'mock_evidence') if key in receipt}
        result['evidence_receipt']['evidence_assessment'] = {key: assessment[key] for key in ('artifact_path', 'sha256', 'valid') if key in assessment}
    return result
