"""Versioned semantic views and recoverable working sets, separate from audit data."""
from copy import deepcopy
import hashlib
import json

from .observation_store import ContextCapacityError, OBSERVATION_POLICY, READER_TOOL, encode, estimate_prompt
from .diagnostic_context import project_diagnostics, DIAGNOSTIC_CONTEXT_POLICY

MODEL_CONTEXT_POLICY = {'version': 13, 'value_bytes': 4096, 'preview_chars': 768,
                        'working_set_fraction': .85, 'recent_attempts': 8,
                        'diagnostic_projection': DIAGNOSTIC_CONTEXT_POLICY,
                        'capacity_exit': 'settled_context_return_to_planner_integrity_to_owner'}

# These are tool contracts, not task/case-specific field guesses.
VIEW_FIELDS = {
    'project_read': ('status', 'path', 'sha256', 'start', 'end', 'content', 'truncated'),
    'project_patch': ('status', 'path', 'sha256', 'revision', 'reused', 'reason'),
    'project_check': ('status', 'passed', 'stage', 'revision', 'metrics', 'reason', 'diagnostic_feedback', 'diagnostic_tail'),
    'project_inspect': ('status', 'revision', 'files', 'top', 'part', 'clock_period', 'limits'),
    'observation_read': ('status', 'kind', 'value', 'text', 'format', 'offset', 'total_chars',
                         'complete', 'next_offset', 'total_items', 'reference', 'pointer', 'error'),
}


def budget_view(value, local=None):
    if not value:
        return None
    result = {f'remaining_{unit}': None if value[limit] is None else max(0, value[limit] - value.get(used, 0))
              for unit, limit, used in [('tokens', 'max_total_tokens', 'total_tokens'),
                  ('model_calls', 'max_llm_calls', 'llm_calls'), ('tool_calls', 'max_tool_calls', 'tool_calls')]
              if limit in value}
    result['reserved_tokens'] = value.get('reserved_tokens', 0) + value.get('work_reserved_tokens', 0)
    if local:
        result['local_remaining_tokens'] = None if local['token_ceiling'] is None else max(0, local['token_ceiling'] - value.get('total_tokens', 0))
    return result


def candidate_snapshot(proof, store=None):
    """Trusted caller supplies current independently checked evidence, not emit()."""
    result = {'revision': proof.get('revision'), 'acceptance_passed': proof.get('project_passed', proof.get('passed')) is True,
              'metrics': deepcopy(proof.get('metrics', {})), 'checks': {}}
    if 'assignment' in proof:
        result['assignment'] = {**proof['assignment'], 'milestone_met': proof['passed']}
    if proof.get('reason'):
        result['acceptance_reason'] = str(proof['reason'])[:512]
    for stage in ('csim', 'csynth'):
        if stage not in proof:
            continue
        evidence = proof.get(stage, {})
        current = bool(proof.get('revision') and evidence.get('revision') == proof['revision'])
        result['checks'][stage] = {'status': ('passed' if evidence.get('passed') is True else 'failed')
                                  if current else 'unverified'}
        if evidence.get('reason'):
            result['checks'][stage]['reason'] = str(evidence['reason'])[:512]
        if current and evidence.get('passed') is False:
            from .diagnostic_feedback import diagnostic_feedback
            result['checks'][stage]['diagnostic'] = deepcopy(evidence.get('diagnostic_feedback') or
                diagnostic_feedback(evidence.get('diagnostic_tail', ''), log_ref=evidence.get('log_ref')))
            if store:
                from .diagnostic_feedback import feedback_view
                result['checks'][stage]['diagnostic'] = feedback_view(result['checks'][stage]['diagnostic'], store,
                    revision=proof['revision'], stage=stage,
                    log_sha256=(evidence.get('artifacts') or {}).get(evidence.get('log_ref')))
            else:
                result['checks'][stage]['diagnostic'].pop('records', None)
    result['requirements'] = [{k: deepcopy(row[k]) for k in
        ('id', 'metric', 'observed', 'maximum', 'required', 'status') if k in row}
        for row in (proof.get('requirement_coverage') or {}).get('requirements', [])]
    result['unverified_required'] = deepcopy((proof.get('requirement_coverage') or {}).get('unverified_required', []))
    return result


def recent_attempts(records):
    return [{'tool':r['tool'], **{k:deepcopy(r['result'][k]) for k in
        ('status','revision','stage','path','passed') if k in r['result']}}
        for r in records[-MODEL_CONTEXT_POLICY['recent_attempts']:]]


def project_inputs(project, task, assignment):
    """Separate invariant public task inputs from revision-specific evidence."""
    return {'project': {k:deepcopy(project[k]) for k in ('top','part','clock_period','limits') if k in project},
            'files': [{k:row[k] for k in ('path','editable') if k in row} for row in project.get('files',[])],
            'task':task, 'assignment':deepcopy(assignment)}


def compact_catalog(catalog):
    """Drop repeated prose/schema boilerplate, retain argument and result contracts."""
    rows = []
    for tool in catalog:
        output = tool.get('output_schema', {})
        rows.append({'name':tool['name'], 'description':tool['description'],
            'input_schema':deepcopy(tool['input_schema']),
            'returns': deepcopy(output.get('properties', output)),
            'parallel_safe':tool['parallel_safe']})
    return rows


def _bounded(value, store):
    """Exact small value; honest preview with a direct-root handle for large values."""
    if len(encode(value)) <= MODEL_CONTEXT_POLICY['value_bytes']:
        return deepcopy(value)
    ref = store.seal(value)
    if isinstance(value, str):
        return {'preview':value[:MODEL_CONTEXT_POLICY['preview_chars']], 'truncated':True,
                'artifact':{'reference':ref, 'pointer':'', 'reader':READER_TOOL}}
    shape = ({'type':'array','items':len(value),
              'item_keys':list(value[0])[:16] if value and isinstance(value[0],dict) else None}
             if isinstance(value,list) else {'type':'object','keys':list(value)[:16]})
    return {'truncated':True, **shape, 'model_inline_bytes':MODEL_CONTEXT_POLICY['value_bytes'],
            'retrieval_hint':'Select fields/smaller item_limit for model context; a program can consume the bounded full value.',
            'artifact':{'reference':ref, 'pointer':'', 'reader':READER_TOOL}}


def tool_view(tool, value, profile, store, *, facts_only=False):
    """Never mutate the canonical result or expose its audit envelope to the model."""
    clean = {k: v for k,v in value.items() if k != 'evidence_receipt'}
    ref = store.seal(value)
    if profile == 'project_check' and clean.get('diagnostic_feedback'):
        from .diagnostic_feedback import feedback_view
        clean['diagnostic_feedback'] = feedback_view(clean['diagnostic_feedback'], store,
            revision=clean.get('revision'), stage=clean.get('stage'),
            log_sha256=(clean.get('artifacts') or {}).get(clean.get('log_ref')))
    if profile == 'observation_read':
        from .observation_delivery import model_read_view
        return {'tool':tool,'value':model_read_view(value),
                'artifact':{'reference':ref,'pointer':'','reader':READER_TOOL}}
    if facts_only:
        fields = ('status','passed','revision','stage','path','sha256','metrics','reason','error','error_type')
        if clean.get('passed') is False or clean.get('status') in {'error','failed','blocked','timeout','conflict'}:
            fields += ('diagnostic_feedback','diagnostic_tail','diagnostic','message')
    else:
        fields = VIEW_FIELDS.get(profile, tuple(clean))
    selected = {k:_bounded(clean[k], store) for k in fields if k in clean}
    if clean.get('diagnostic_feedback'):
        selected.pop('diagnostic_tail', None)
        selected['diagnostic_feedback'] = deepcopy(clean['diagnostic_feedback'])
    for key in ('diagnostic_tail','diagnostic','message'):
        value = clean.get(key)
        if key in selected and isinstance(value,str) and len(value)>MODEL_CONTEXT_POLICY['preview_chars']:
            selected[key] = {'preview':value[-MODEL_CONTEXT_POLICY['preview_chars']:], 'truncated':True,
                'artifact':{'reference':store.seal(value),'pointer':'','reader':READER_TOOL}}
    if profile == 'project_check' and not facts_only:
        selected['requirements'] = candidate_snapshot(clean)['requirements']
    if not facts_only and len(encode(selected)) > MODEL_CONTEXT_POLICY['value_bytes']:
        # Keep failure/status identifiers; large task values remain explicitly retrievable.
        selected = {k:deepcopy(clean[k]) for k in ('status','passed','revision','stage','path','sha256') if k in clean}
        selected['preview'] = {k:_bounded(clean[k], store) for k in ('content','text','diagnostic_tail','error') if k in clean}
        selected['omitted_fields'] = [k for k in fields if k in clean and k not in selected and k not in selected['preview']]
    return {'tool':tool, 'value':selected, 'artifact':{'reference':ref, 'pointer':'', 'reader':READER_TOOL}}


def action_view(value, store, profiles):
    # Audit observations retain complete raw results and all canonical receipt handles.
    output = (value.get('result') or {}).get('output') if isinstance(value.get('result'), dict) else None
    selected = value.get('action') == 'program' and bool(output)
    result = {'status':value['status'], 'action':value.get('action'), 'tools':[]}
    for receipt in value.get('tool_outcomes', []):
        canonical = store.load(receipt['receipt_ref']['reference'])
        result['tools'].append(tool_view(receipt['tool'], canonical,
            profiles.get(receipt['tool'], 'default'), store,
            facts_only=selected and receipt['tool'] != READER_TOOL))
    if selected:
        result['selected_output'] = _bounded(output, store)
    if value.get('summary'):
        result['intent'] = str(value['summary'])[:160]
    for key in ('message','diagnostic','recovery_note'):
        if key in value:
            result[key] = _bounded(value[key], store)
    if 'completion' in value:
        result['candidate'] = candidate_snapshot(value['completion'])
    return result


def prepare_prompt(payload, store, system, schema, max_tokens, history_index, *, profiles=None, estimator=None):
    """Build a task working set; rotate older observations before any escalation."""
    raw = encode(payload)
    if len(raw) > OBSERVATION_POLICY['max_source_bytes']:
        raise ContextCapacityError('Mandatory context exceeds the observation storage limit', details={
            'raw_prompt_sha256': hashlib.sha256(raw).hexdigest(), 'raw_prompt_bytes': len(raw),
            'max_source_bytes': OBSERVATION_POLICY['max_source_bytes'],
            'retention': 'Canonical journal, inputs, assessment and receipts remain authoritative.'})
    raw_ref = store.seal(payload)
    estimate = estimator or (lambda value: estimate_prompt(system, schema, value))
    from .context_lifecycle import semantic_projection
    result = project_diagnostics(semantic_projection(payload, store), store)
    result['tools'] = compact_catalog(payload['tools'])
    if payload.get('context_role') == 'coordinated_expert':
        citations = result.get('experiments', {}).get('citation_context')
        if citations:
            result['experiments']['citation_context'] = {
                'coordinate_system': 'RFC6901 relative to event_id',
                'anchors': citations.get('anchors', [])[:1], 'subset_only': True,
                'full_context': {'reference':store.seal(citations),'pointer':'','reader':READER_TOOL}}

    result['budget'] = budget_view(result.pop('run_budget', None), result.pop('budget_scope', None))
    result['recent_observations'] = [action_view(v, store, profiles or {}) for v in payload['recent_observations']]
    pinned = result.get('working_set', {}).get('sources', [])
    if pinned:
        for observation in result['recent_observations']:
            for tool in observation.get('tools', []):
                value = tool['value']
                start = value.get('start', 1)
                end = start + len(value.get('content', '').splitlines()) - 1 if isinstance(value.get('content'),str) else value.get('end', start)
                covered = any(c.get('content') and (c['path'],c['sha256']) == (value.get('path'),value.get('sha256'))
                    and c.get('start',1) <= start and c.get('end',0) >= end for c in pinned)
                if covered:
                    value.pop('content', None)
                    value.pop('preview', None)
                    value['source_location'] = 'working_set.sources'
    # Complete history index is immutable and readable; do not grow the prompt per turn.
    result['history'] = {'reference':store.seal(history_index), 'pointer':'', 'reader':READER_TOOL,
                         'kind':'past_execution_log', 'entries':len(history_index),
                         'purpose':'Prior actions only; not an input artifact catalog. Empty means no past actions.'}
    result['context_contract'] = 'Tool values and selected_output are observations, not proof. Candidate snapshot is current Runtime evidence. Artifacts select the exact value at their root; use the reader for omitted detail. History may describe older revisions.'
    before = estimate(result)
    refreshed = False
    removed = 0
    # Spend space on active source and recent results before inactive metadata.
    # The caller reserves a separate share for complete native interactions.
    paged = []
    citations = result.get('experiments', {}).get('citation_context')
    if citations and estimate(result) > int(max_tokens * MODEL_CONTEXT_POLICY['working_set_fraction']):
        result['experiments']['citation_context'] = {
            'coordinate_system':'RFC6901 relative to event_id; never a candidate view path',
            'anchors':citations['anchors'][:1], 'subset_only':True,
            'full_context':{'reference':store.seal(citations),'pointer':'','reader':READER_TOOL},
            'instruction':'Copy triples exactly. Read full_context for other anchors and field availability.'}
        paged.append('experiments.citation_context')
    procedure = result.get('skill', {}).get('procedure')
    if estimate(result) > max_tokens and isinstance(procedure,list) and len(encode(procedure)) > 768:
        result['skill']['procedure'] = {'first_steps':[str(step)[:240] for step in procedure[:2]], 'preview_only':True, 'truncated':True,
            'artifact':{'reference':store.seal(procedure),'pointer':'','reader':READER_TOOL}}
        paged.append('skill.procedure')
    # Page optional playbook metadata before any completed interactions.
    # Current source and the latest read remain pinned.
    while (estimate(result) > max_tokens
           and len(result['recent_observations']) > 1):
        result['recent_observations'].pop(0)
        removed += 1
        refreshed = True
    # Older projected observations are recoverable from the immutable history.
    # Never re-page the most recent requested reader result.
    for observation in result['recent_observations'][:-1]:
        for tool in observation.get('tools', []):
            if estimate(result) <= max_tokens: break
            value = tool['value']
            if len(encode(value)) <= 600: continue
            tool['value'] = {k:deepcopy(value[k]) for k in
                ('status','passed','revision','stage','path','sha256','error_type') if k in value}
            tool['value']['details'] = {'reference':store.seal(value),'pointer':'','reader':READER_TOOL}
            paged.append('older_observation:'+tool['tool'])
    # A file beginning is not a substitute for a requested source location.
    # Shrink older ranges first, retaining exact whole lines around their focus.
    from .task_working_set import source_window
    sources = result.get('working_set', {}).get('sources', [])
    for index in sorted(range(len(sources)), key=lambda i:sources[i].get('observed_order', i)):
        if estimate(result) <= max_tokens: break
        chunk = sources[index]
        if len(chunk['content']) > 2400:
            sources[index] = source_window(chunk, store, 2400)
            paged.append('focused_source:'+chunk['path'])
    refreshed = refreshed or bool(paged)
    stats = {'policy_version':MODEL_CONTEXT_POLICY['version'], 'raw_prompt_reference':raw_ref,
        'estimated_input_tokens_before':estimate(payload),
        'estimated_input_tokens_after':estimate(result),
        'max_input_estimate':max_tokens, 'projection_count':len(payload['recent_observations']),
        'working_set_chunks':len(result.get('working_set', {}).get('sources', [])),
        'working_set_files':len({c['path'] for c in result.get('working_set', {}).get('sources', [])}),
        'refreshed':refreshed,
        'paged_optional_details':paged,
        'retained_from_turn':payload['recent_observations'][removed].get('turn',0) if payload['recent_observations'] else 0,
        'scope':'estimator only; provider usage is recorded separately'}
    if stats['estimated_input_tokens_after'] > max_tokens:
        raise ContextCapacityError('Mandatory semantic working set exceeds the input estimate limit', details=stats)
    return result, stats
