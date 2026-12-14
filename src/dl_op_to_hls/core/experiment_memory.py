"""Receipt-derived experiment history, independent of conversational retention.

This is evidence about attempted work, never an acceptance authority. Model
hypotheses are kept separately and cannot advance the measured frontier.
"""
from copy import deepcopy
import hashlib
import json
import math

EXPERIMENT_POLICY = {'version': 4, 'plateau_checks': 4, 'recent_checks': 5,
                     'citation_context': 'bounded_exact_event_coordinates_and_declared_observation_fields',
                     'diagnostic_reasoning': 'persistent_competing_claims_exact_receipt_citations_and_findings',
                     'diagnostic_actions': 'receipt_resolved_persistent_review_interval',
                     'feedback_novelty': 'original_source_delivered_leaf_coverage',
                     'unchanged_review_basis': 'handoff_before_reassessing_identical_evidence',
                     'handoff': 'owner_review_required_no_automatic_replan'}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def new_memory():
    return {'version': EXPERIMENT_POLICY['version'], 'events': [], 'hypotheses': [],
            'frontiers': {}, 'nonprogress': {}, 'handoff': None,
            'feedback_facts_seen': [], 'feedback_coverage': {}, 'diagnostic_actions': [], 'review_basis': None}


def review_basis(memory, proof, sources):
    lines = {}
    for chunk in sources:
        for n, line in enumerate(chunk.get('content', '').splitlines(), chunk.get('start', 1)):
            key = digest([chunk['path'], chunk['sha256'], n])
            if key in lines and lines[key] != line:
                raise ValueError('Source knowledge identity/hash conflict')
            lines[key] = line
    return digest({'revision':proof.get('revision'),
        'checks':{s:proof.get(s, {}) for s in ('csim','csynth')},
        'source_lines':lines, 'feedback_coverage':memory.get('feedback_coverage', {}),
        'legacy_feedback_facts_seen':sorted(memory['feedback_facts_seen'])})


from .feedback_coverage import feedback_handles, record_feedback_read


def record_experiment(memory, record, *, todo_id, turn, revision_before, journal_path, planner_feedback=False):
    """Called at receipt commit; replay of the same call is idempotent."""
    if record['tool'] not in {'project.patch', 'project.check'}:
        return
    identity = str(record['call_id'])
    sha = digest(record)
    prior = next((e for e in memory['events'] if e['id'] == identity), None)
    if prior:
        if prior['receipt_sha256'] != sha:
            raise ValueError('Experiment receipt identity/hash conflict')
        return
    value = record['result']
    event = {'id': identity, 'receipt_sha256': sha, 'journal_path': str(journal_path),
             'todo_id': todo_id, 'turn': turn, 'tool': record['tool'],
             'revision_before': revision_before, 'revision': value.get('revision'),
             'status': value.get('status'),
             'hypothesis_index': len(memory['hypotheses']) - 1 if memory['hypotheses'] else None}
    if record['tool'] == 'project.patch':
        arguments = record.get('arguments') or {}
        event['change'] = {k: arguments[k] for k in ('path', 'expected_sha256', 'before', 'after', 'edits') if k in arguments}
        event['source_sha256'] = value.get('sha256')
        event['reused'] = value.get('reused', False)
        memory['events'].append(event)
        return
    # Rejections, timeouts and missing evidence are still retained, but do not
    # masquerade as a completed numerical experiment or reset a plateau.
    feedback = value.get('diagnostic_feedback') or {}
    if planner_feedback:
        event['requested_stage'] = (record.get('arguments') or {}).get('stage')
        event['failure_class'] = value.get('failure_class')
    event.update(stage=value.get('stage'), passed=value.get('passed'),
                 artifacts=deepcopy(value.get('artifacts', {})), log_ref=value.get('log_ref'),
                 metrics=deepcopy(value.get('metrics', {})),
                 diagnostic={k: deepcopy(v) for k, v in feedback.items() if k != 'records'})
    # This is the same bounded text already returned by project.check, not a
    # newly opened log or private source. Preserve it across rotation/Replan.
    event['diagnostic_tail'] = str(value.get('diagnostic_tail') or '')[-3000:]
    if not event['revision'] or event['stage'] not in {'csim', 'csynth'} or type(event['passed']) is not bool:
        memory['events'].append(event)
        return
    previous = [e for e in memory['events'] if e['tool'] == 'project.check' and e.get('stage') == event['stage']]
    repeat = any(e.get('revision') == event['revision'] for e in previous)
    count, cases = feedback.get('mismatch_count'), feedback.get('test_cases')
    scope = event['stage'] + ':' + str(cases)
    frontier = memory['frontiers'].get(scope)
    # Counts are only comparable within the same run contract/stage/case count;
    # they may count elements and are never converted to a pass rate.
    measured = count if event['stage'] == 'csim' and type(count) is int and count >= 0 else None
    coverage = value.get('requirement_coverage') or {}
    accepted_stage = event['passed'] and (event['stage'] != 'csynth' or coverage.get('passed', True))
    violations = {}
    for row in coverage.get('requirements', []):
        observed, maximum = row.get('observed'), row.get('maximum')
        if row.get('required') and type(observed) in (int,float) and type(maximum) in (int,float) and math.isfinite(observed) and math.isfinite(maximum) and maximum > 0:
            violations[row['id']] = max(0, observed / maximum - 1)
    first_pass = accepted_stage and not any(e.get('acceptance_satisfied') is True for e in previous)
    previous_violations = (frontier or {}).get('violations')
    pareto_improved = bool(violations and (previous_violations is None or
        violations.keys() == previous_violations.keys() and
        all(violations[k] <= previous_violations[k] for k in violations) and
        any(violations[k] < previous_violations[k] for k in violations)))
    improved = not repeat and (first_pass or measured is not None and
        (frontier is None or measured < frontier['mismatch_count']) or pareto_improved)
    if improved and measured is not None:
        memory['frontiers'][scope] = {'mismatch_count': measured, 'test_cases': cases,
            'revision': event['revision'], 'event_id': identity}
    elif improved and violations:
        memory['frontiers'][scope] = {'violations': violations, 'revision':event['revision'], 'event_id':identity}
    frontier = memory['frontiers'].get(scope)
    signature = digest({'stage': event['stage'], 'passed': event['passed'], 'count': measured,
        'cases': cases, 'errors': feedback.get('first_error', []),
        'samples': feedback.get('representative_failures', []), 'metrics': event['metrics'], 'violations':violations})
    recurring = any(e.get('signature') == signature for e in previous)
    event.update(signature=signature, repeat_revision=repeat, measured_improvement=improved,
        acceptance_satisfied=accepted_stage,
        returned_to_best=bool(not improved and frontier and (measured is not None and measured == frontier.get('mismatch_count') or violations and violations == frontier.get('violations'))),
        comparison_scope=scope)
    streak = 0 if improved else memory['nonprogress'].get(event['stage'], 0) + 1
    memory['nonprogress'][event['stage']] = streak
    event['checks_without_improvement'] = streak
    memory['events'].append(event)
    if (not accepted_stage and recurring and streak >= EXPERIMENT_POLICY['plateau_checks']
            and not memory['handoff']):
        if planner_feedback:
            memory['planner_feedback'] = {'reason': 'repeated_validation_without_measured_improvement',
                                          'todo_id': todo_id, 'trigger_event': identity}
            return
        memory['handoff'] = {'reason': 'repeated_validation_without_measured_improvement',
            'trigger_event': identity, 'revision': event['revision'], 'stage': event['stage'],
            'checks_without_improvement': streak, 'frontiers': deepcopy(memory['frontiers']),
            'automatic_resume_allowed': False,
            'required_resolution': 'Owner review of retained experiments and missing evidence/capabilities; changing Todo or hypothesis does not clear this handoff.'}


def record_hypothesis(memory, review, *, revision, todo_id, turn):
    memory['hypotheses'].append({'revision': revision, 'todo_id': todo_id, 'turn': turn,
        'after_event': memory['events'][-1]['id'] if memory['events'] else None,
        'unverified_model_proposal': deepcopy(review)})


def _archive(items, store):
    """Page by encoded bytes, so a long run cannot overflow a single handle."""
    pages, chunk = [], []
    for item in items:
        if chunk and len(json.dumps([*chunk, item], ensure_ascii=False).encode()) > 200000:
            pages.append({'reference': store.seal(chunk), 'items': len(chunk)})
            chunk = []
        chunk.append(item)
    if chunk:
        pages.append({'reference': store.seal(chunk), 'items': len(chunk)})
    from .observation_bounds import archive_handle
    return archive_handle(store, pages)


def experiment_view(memory, store=None):
    from .diagnostic_actions import action_view
    from .diagnostic_reasoning import diagnosis_view
    from .citation_context import citation_context
    checks = [e for e in memory['events'] if e['tool'] == 'project.check']
    rows = [{k: deepcopy(e.get(k)) for k in ('id', 'revision', 'stage', 'passed', 'repeat_revision',
        'measured_improvement', 'returned_to_best', 'checks_without_improvement')} |
        {'mismatch_count': e.get('diagnostic', {}).get('mismatch_count')} for e in checks]
    result = {'total_check_calls': len(checks),
        'distinct_checked_revisions': len({e['revision'] for e in checks if e.get('revision')}),
        'frontiers': deepcopy(memory['frontiers']), 'recent_checks': rows[-EXPERIMENT_POLICY['recent_checks']:],
        'checks_without_improvement': deepcopy(memory['nonprogress']), 'handoff': deepcopy(memory['handoff']),
        'distinct_feedback_pages_consumed': len(memory.get('feedback_coverage', {})),
        'feedback_characters_consumed': sum(b-a for spans in memory.get('feedback_coverage', {}).values() for a,b in spans),
        'diagnostic_action': action_view(memory),
        'diagnosis': diagnosis_view(memory, store),
        'citation_context': citation_context(memory),
        'instruction': 'Cumulative receipt-derived history survives context rotation and Replan. Returning to a known best result is not new progress. Counts are not failure rates. Hypotheses are unverified; only current independent verification proves acceptance.'}
    patches = [e for e in memory['events'] if e['tool'] == 'project.patch']
    result['recent_changes'] = [{'revision': e['revision'], 'path': e.get('change', {}).get('path'),
        'before': str(e.get('change', {}).get('before', ''))[:180],
        'after': str(e.get('change', {}).get('after', ''))[:180],
        'preview_only': True, 'event_id': e['id']} for e in patches[-2:]]
    result['latest_hypothesis'] = [{k: h[k] for k in ('revision', 'todo_id', 'turn', 'after_event')} |
        {'unverified_model_proposal': {k: str(v)[:240] for k, v in h['unverified_model_proposal'].items()
                                      if k in ('decision', 'reason', 'hypothesis', 'next_step')}}
        for h in memory['hypotheses'][-1:]]
    if store:
        result['full_experiments'] = _archive(memory['events'], store)
        result['full_hypotheses'] = _archive(memory['hypotheses'], store)
        result['full_diagnostic_actions'] = _archive(memory.get('diagnostic_actions', []), store)
    return result
