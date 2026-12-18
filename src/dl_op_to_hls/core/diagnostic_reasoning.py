"""Persistent model interpretations tied to actual public check receipts.

Quotes are checked, interpretations are not certified. This module never runs a
tool, grants authority, changes acceptance, or turns an experiment into a pass.
"""
from copy import deepcopy
import json
import re

from .experiment_memory import digest
from .json_schema import validate_json_schema


def obj(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties),
            'additionalProperties': False}


TEXT = {'type': 'string'}
CITATION = obj({'event_id': TEXT, 'pointer': TEXT, 'quote': TEXT})
CITATIONS = {'type': 'array', 'items': CITATION}
OBSERVATION_SCHEMA = obj({
    'source': {'type': 'string', 'enum': ['retained_check', 'future_check']},
    'required_fields': {'type': 'array', 'items': {'type': 'string', 'enum': [
        'verdict', 'metrics', 'validation_messages', 'diagnostic_tail', 'input_vectors']}},
    'evidence': CITATIONS, 'description': TEXT})
DIAGNOSIS_SCHEMA = obj({
    'hypotheses': {'type': 'array', 'items': obj({'id': TEXT, 'claim': TEXT,
        'support': CITATIONS, 'counterevidence': CITATIONS})},
    'experiment': {'type': ['object', 'null'], 'properties': {
        'question': TEXT, 'observation': OBSERVATION_SCHEMA, 'predictions': {'type': 'array', 'items': obj({
            'hypothesis_id': TEXT, 'expected_observation': TEXT})}},
        'required': ['question', 'predictions', 'observation'], 'additionalProperties': False},
    'finding': {'type': ['object', 'null'], 'properties': {
        'experiment_id': TEXT, 'evidence': CITATIONS, 'interpretation': TEXT,
        'outcome': {'type': 'string', 'enum': ['distinguishing', 'inconclusive']}},
        'required': ['experiment_id', 'evidence', 'interpretation', 'outcome'], 'additionalProperties': False},
    'contract_conflict': {'type': ['object', 'null'], 'properties': {
        'task_quote': TEXT, 'evidence': CITATIONS, 'interpretation': TEXT},
        'required': ['task_quote', 'evidence', 'interpretation'], 'additionalProperties': False}})

INSTRUCTION = (
    'After a failed check provide diagnosis: hypotheses=[{id,claim,support,counterevidence}], '
    'experiment={question,predictions:[{hypothesis_id,expected_observation}],observation:{source,required_fields,evidence,description}}, finding=null initially, '
    'contract_conflict=null unless the public task and observed acceptance conflict. Keep stable hypothesis IDs; '
    'never silently rewrite a claim. Citations are {event_id,pointer,quote}: exact public check event leaves '
    'under diagnostic, diagnostic_tail, metrics, passed or acceptance_satisfied, accessible in full_experiments. '
    'Copy exact triples from experiments.citation_context. A pointer is relative to its check event, '
    'for example /diagnostic/summary/0, NEVER /candidate/checks/csim/diagnostic/summary/0. '
    'The anchor revision and receipt_sha256 are provenance, not fields to add to the citation. '
    'Quotes must match; citations and interpretations do not prove the hypothesis. Retain alternatives, '
    'including untested ones. Supply at least two distinct predictions and one exact authorized next_action '
    'that advances the experiment through existing patch/check/read tools. Tools are not auto-executed. '
    'At the next assessment resolve the pending experiment with finding={experiment_id,evidence,interpretation, '
    'outcome:distinguishing|inconclusive}. A successful patch or navigation receipt is not diagnostic information. '
    'Requoting the same leaf, a new revision or hypothesis ID is not new information. Inconclusive experiments '
    'or no new cited observation require owner handoff. If task meaning conflicts with acceptance, cite an exact '
    'task_quote and actual evidence in contract_conflict; do not silently change either. '
    'Declare observation.source=retained_check or future_check and required_fields from verdict, metrics, '
    'validation_messages, diagnostic_tail, input_vectors. Each retained field needs a matching exact citation. '
    'A future_check requires an actual authorized patch/check next_action and the existing project.check tool; '
    'its outputs are only expected, never guaranteed. Input vectors require an explicit public availability contract; '
    'mismatch output does not provide inputs or their lengths. Declare all fields needed by predictions. '
    'If a required observation is unavailable, escalate to owner review, never invent a correlation or a new global plan. '
    'Only existing recorded feedback is available; do not assume hidden inputs, arbitrary logs or custom tests.')


class DiagnosisError(ValueError):
    def __init__(self, category, message):
        super().__init__(message)
        self.category = category


def _text(value, maximum=600):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise DiagnosisError('diagnostic_reasoning_invalid', 'Diagnostic text is empty or exceeds its declared bound')
    return value


def _citations(rows, events):
    if len(rows) > 6:
        raise DiagnosisError('diagnostic_reasoning_invalid', 'At most six exact citations per evidence list')
    out = []
    for row in rows:
        event = next((e for e in events if e['id'] == row['event_id'] and e['tool'] == 'project.check'), None)
        pointer = _text(row['pointer'], 256)
        parts = pointer.split('/')[1:]
        if not pointer.startswith('/') or not parts or parts[0] not in {
                'diagnostic', 'diagnostic_tail', 'metrics', 'passed', 'acceptance_satisfied'}:
            raise DiagnosisError('diagnostic_evidence_invalid', 'Citation must select a public check evidence leaf')
        if event is None or not event.get('revision') or type(event.get('passed')) is not bool:
            raise DiagnosisError('diagnostic_evidence_invalid', 'Citation does not identify a committed check receipt')
        value = event
        try:
            for part in parts:
                if re.search(r'~(?![01])', part):
                    raise ValueError('Invalid RFC6901 escape')
                key = part.replace('~1', '/').replace('~0', '~')
                if isinstance(value, list):
                    if not re.fullmatch(r'0|[1-9][0-9]*', key): raise ValueError('Invalid array index')
                    value = value[int(key)]
                else:
                    value = value[key]
        except (KeyError, IndexError, ValueError, TypeError):
            raise DiagnosisError('diagnostic_evidence_invalid', 'Citation pointer is absent from the retained receipt') from None
        if isinstance(value, (dict, list)):
            raise DiagnosisError('diagnostic_evidence_invalid', 'Citation must select a scalar evidence leaf')
        quote = _text(row['quote'], 400)
        actual = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if (quote not in actual if isinstance(value, str) else quote != actual):
            raise DiagnosisError('diagnostic_evidence_invalid', 'Citation quote does not match the recorded evidence')
        # A different substring, wrapper, revision or call ID is not new data.
        field = '/'.join(parts[:2]) if parts[0] == 'metrics' else parts[0]
        key = digest({'stage': event.get('stage'), 'field': field, 'value': value})
        out.append({**deepcopy(row), 'source_receipt_sha256': event['receipt_sha256'],
                    'revision': event.get('revision'), 'fact_key': key})
    return out


def _validate_observation(observation, events, action, catalog):
    from .citation_context import FIELD_ROOTS, matches_field, field_available
    _text(observation['description'])
    fields = observation['required_fields']
    if not fields or len(fields) > len(FIELD_ROOTS) or len(set(fields)) != len(fields):
        raise DiagnosisError('diagnostic_observation_unavailable', 'Declare distinct required observation fields')
    citations = _citations(observation['evidence'], events)
    if observation['source'] == 'retained_check':
        for field in fields:
            matching = [c for c in citations if matches_field(c['pointer'], field)]
            if not matching or not all(field_available(next(e for e in events if e['id'] == c['event_id']), field) for c in matching):
                raise DiagnosisError('diagnostic_observation_unavailable', 'Required field is not present in cited public check evidence: '+field)
    else:
        tools = {t['name'] for t in (catalog or [])}
        if 'project.check' not in tools or (action or {}).get('tool') not in {'project.patch', 'project.check'}:
            raise DiagnosisError('diagnostic_observation_unavailable', 'Future observation needs an authorized patch/check action and the existing check capability')
        if 'input_vectors' in fields:
            checks = [e for e in events if e['tool'] == 'project.check']
            if not checks or not field_available(checks[-1], 'input_vectors'):
                raise DiagnosisError('diagnostic_observation_unavailable', 'Future checks have no declared public input-vector contract')
    return {**deepcopy(observation), 'evidence': citations, 'availability_check_only_not_semantic_proof': True}


def apply_diagnosis(memory, review, *, revision, inputs, todo_id, turn, catalog=None):
    """Validate then persist one assessment atomically; malformed advice hands off."""
    value = deepcopy(review)
    failed = any(e['tool'] == 'project.check' and e.get('passed') is False for e in memory['events'])
    if value.get('diagnostic_issue') or (not failed and 'diagnosis' not in value):
        return value
    if value.get('decision') == 'escalate' and 'diagnosis' not in value:
        value.update(next_action=None, diagnostic_issue={'category':'diagnostic_owner_review_requested',
            'reason':'Failed validation needs owner review; a new Todo cannot reset the diagnostic history'})
        return value
    try:
        plan = value.get('diagnosis')
        validate_json_schema(plan, DIAGNOSIS_SCHEMA)
        if not 2 <= len(plan['hypotheses']) <= 6:
            raise DiagnosisError('diagnostic_reasoning_invalid', 'Keep two to six competing hypotheses')
        board = deepcopy(memory.get('diagnosis', {'hypotheses': {}, 'experiments': [], 'seen_facts': [], 'reviews': []}))
        old_seen = set(board['seen_facts'])
        events = memory['events']
        pending = board['experiments'][-1] if board['experiments'] and board['experiments'][-1]['status'] == 'awaiting_evidence' else None
        finding = plan['finding']
        reason = None
        if pending:
            if not finding or finding['experiment_id'] != pending['id']:
                raise DiagnosisError('diagnostic_experiment_unresolved', 'The previous experiment needs a finding; executing its action is not a finding')
            evidence = _citations(finding['evidence'], events)
            if not evidence:
                raise DiagnosisError('diagnostic_experiment_unresolved', 'No actual check evidence cited for the previous experiment')
            _text(finding['interpretation'])
            novel = {e['fact_key'] for e in evidence} - old_seen
            pending.update(status='evidence_reviewed', finding={**deepcopy(finding), 'evidence': evidence,
                'new_cited_facts': len(novel), 'interpretation_is_unverified': True})
            if finding['outcome'] == 'inconclusive' or not novel:
                reason = 'diagnostic_experiment_inconclusive' if finding['outcome'] == 'inconclusive' else 'diagnostic_no_new_evidence'
            if reason is None:
                # A new but unrelated scalar cannot fulfill the declared observable.
                observation = pending['observation']
                usable = events
                if observation['source'] == 'future_check':
                    boundary = next(i for i,e in enumerate(events) if e['id'] == pending['after_event'])
                    usable = events[boundary+1:]
                    if any(c['event_id'] not in {e['id'] for e in usable} for c in evidence):
                        raise DiagnosisError('diagnostic_observation_unavailable', 'Future observation needs check evidence recorded after the experiment was proposed')
                _validate_observation({**observation, 'source':'retained_check',
                    'evidence':finding['evidence']}, usable, None, None)
            board['seen_facts'] = sorted(old_seen | {e['fact_key'] for e in evidence})
        elif finding is not None:
            raise DiagnosisError('diagnostic_experiment_unresolved', 'Finding does not match a pending experiment')
        ids, claims = set(), set()
        for hypothesis in plan['hypotheses']:
            identifier, claim = hypothesis['id'], _text(hypothesis['claim'])
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', identifier) or identifier in ids or claim.strip().casefold() in claims:
                raise DiagnosisError('diagnostic_reasoning_invalid', 'Hypotheses need unique stable IDs and distinct claims')
            ids.add(identifier); claims.add(claim.strip().casefold())
            prior = board['hypotheses'].get(identifier)
            if prior and prior['claim'] != claim:
                raise DiagnosisError('diagnostic_reasoning_invalid', 'Existing hypothesis claim changed under the same ID')
            support = _citations(hypothesis['support'], events)
            counter = _citations(hypothesis['counterevidence'], events)
            row = board['hypotheses'].setdefault(identifier, {'id':identifier, 'claim':claim,
                'support':[], 'counterevidence':[], 'interpretation_is_unverified': True})
            for field, citations in [('support', support), ('counterevidence', counter)]:
                for citation in citations:
                    if citation not in row[field]: row[field].append(citation)
            row['testing_status'] = ('experiment_reviewed_not_proof' if row.get('experiment_findings') else
                'cited_evidence_not_proof' if row['support'] or row['counterevidence'] else 'untested')
            board['seen_facts'] = sorted(set(board['seen_facts']) | {c['fact_key'] for c in support + counter})
        if pending and finding:
            for prediction in pending['predictions']:
                row = board['hypotheses'][prediction['hypothesis_id']]
                links = row.setdefault('experiment_findings', [])
                if pending['id'] not in links: links.append(pending['id'])
                row['testing_status'] = 'experiment_reviewed_not_proof'
        conflict = plan['contract_conflict']
        if conflict:
            quote = _text(conflict['task_quote'], 400)
            task = (inputs or {}).get('task', '')
            public = task if isinstance(task, str) else json.dumps(task, ensure_ascii=False, sort_keys=True)
            evidence = _citations(conflict['evidence'], events)
            if quote not in public or not evidence:
                raise DiagnosisError('diagnostic_evidence_invalid', 'Contract conflict needs an exact public task quote and check evidence')
            _text(conflict['interpretation'])
            board['contract_conflict'] = {**deepcopy(conflict), 'evidence': evidence, 'interpretation_is_unverified':True}
            reason = 'diagnostic_contract_conflict'
        if value['decision'] == 'escalate' and reason is None:
            reason = 'diagnostic_owner_review_requested'
        experiment = plan['experiment']
        if not reason and value['decision'] != 'escalate':
            if not experiment:
                raise DiagnosisError('diagnostic_reasoning_invalid', 'Continuation requires a discriminating experiment')
            _text(experiment['question'])
            predictions = experiment['predictions']
            if not 2 <= len(predictions) <= 6 or len({p['hypothesis_id'] for p in predictions}) != len(predictions):
                raise DiagnosisError('diagnostic_reasoning_invalid', 'Experiment needs distinct hypothesis predictions')
            outcomes = set()
            for prediction in predictions:
                if prediction['hypothesis_id'] not in ids:
                    raise DiagnosisError('diagnostic_reasoning_invalid', 'Prediction refers to an unlisted hypothesis')
                outcomes.add(_text(prediction['expected_observation']).strip().casefold())
            if len(outcomes) < 2:
                raise DiagnosisError('diagnostic_reasoning_invalid', 'Identical predictions cannot distinguish alternatives')
            observation = _validate_observation(experiment['observation'], events, value['next_action'], catalog)
            board['experiments'].append({'id': digest({'ordinal':len(board['experiments']), 'todo':todo_id, 'turn':turn, 'revision':revision}),
                'revision': revision, 'todo_id':todo_id, 'turn':turn, 'status':'awaiting_evidence',
                'question': experiment['question'], 'predictions':deepcopy(predictions),
                'observation': observation,
                'action':deepcopy(value['next_action']), 'after_event':events[-1]['id'] if events else None})
        board['reviews'].append({'todo_id':todo_id,'turn':turn,'revision':revision,'proposal':deepcopy(plan)})
        memory['diagnosis'] = board
        if reason:
            raise DiagnosisError(reason, 'Transfer the retained interpretations and exact evidence to the owner; do not restart or silently change task semantics')
    except (ValueError, TypeError, KeyError) as exc:
        value.update(decision='escalate', next_action=None,
            diagnostic_issue={'category':getattr(exc, 'category', 'diagnostic_reasoning_invalid'),
                'reason':str(exc)[:500], 'proposed_diagnosis':deepcopy(value.get('diagnosis'))})
    return value


def diagnosis_view(memory, store=None):
    instruction = ('Hypotheses and interpretations are unverified. A tool receipt is not an experiment finding. '
        'Keep the pending question/predictions; review exact check evidence before proposing another experiment. '
        'No new information, an inconclusive finding or a task/acceptance conflict requires owner review.')
    board = memory.get('diagnosis')
    if not board: return {'pending_experiment':None, 'hypotheses':[], 'instruction':instruction}
    experiments = board['experiments']
    result = {'pending_experiment':deepcopy(experiments[-1]) if experiments else None,
        'hypotheses':[{'id':h['id'], 'claim':h['claim'], 'testing_status':h['testing_status'],
            'support_count':len(h['support']), 'counterevidence_count':len(h['counterevidence'])}
            for h in list(board['hypotheses'].values())[-6:]],
        'total_hypotheses':len(board['hypotheses']), 'total_experiments':len(experiments),
        'contract_conflict':deepcopy(board.get('contract_conflict')), 'instruction':instruction}
    if store:
        from .experiment_memory import _archive
        result['full_hypotheses'] = _archive(list(board['hypotheses'].values()), store)
        result['full_experiments'] = _archive(experiments, store)
        result['full_reviews'] = _archive(board['reviews'], store)
    return result
