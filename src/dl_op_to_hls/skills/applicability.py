"""Explicit skill prerequisites. Unknown predicates never grant applicability."""
from pathlib import Path


def runtime_task(state):
    """Build skill facts from normalized task and completed Runtime observations."""
    task = dict(state.task)
    receipts = list(state.tool_results)
    for todo in state.todos:
        receipts.extend((todo.specialist_result or {}).get('observations', []))
    names = {r.get('tool') for r in receipts}
    completed = {t.assigned_tool for t in state.todos if t.status == 'completed'}
    if state.hls_project_dir:
        task['hls_project_dir'] = state.hls_project_dir
    task.update(schema_valid='task.validate_schema' in completed,
                vivado_run_attempted=bool(names & {'vivado.run_csim', 'vivado.run_csynth'}),
                run_finalization_started=state.status == 'finalizing',
                support_check_completed=state.hls4ml_support is not None,
                report_metrics=state.report, errors=state.errors)
    # Verified-candidate policy already requires independent verification even
    # when the original task omitted a redundant verification boolean.
    task['verification_required'] = bool(task.get('verification') or task.get('verification_required') or
                                        (task.get('generation_policy') or {}).get('primary_path') == 'llm_candidate')
    # The supported fallback set comes from the actual generator, not model claims.
    from ..tools.fallback_template import FALLBACK_TEMPLATES
    task['fallback_template_supported'] = task.get('op_type') in FALLBACK_TEMPLATES
    return task


def prerequisites(skill, task, *, has_report=False):
    def exists(*keys):
        return any(isinstance(task.get(k), str) and Path(task[k]).exists() for k in keys)
    facts = {
        'hls_project_dir_exists': exists('hls_project_dir', 'project_dir', 'candidate_dir'),
        'hls_project_dir_available': exists('hls_project_dir', 'project_dir', 'candidate_dir'),
        'model_path_exists': exists('model_path'),
        'frontend_supported': task.get('frontend') in {'keras', 'pytorch', 'onnx'},
        'report_metrics_available': has_report or bool(task.get('report_metrics')),
        'candidate_generation_allowed': bool((task.get('llm_candidate') or {}).get('enabled') or
                                             (task.get('llm_candidate') or {}).get('required')),
        'input_shape_static': bool(task.get('input_shape')) and all(type(x) is int and x > 0 for x in task['input_shape']),
        'verification_required': bool(task.get('verification') or task.get('verification_required')),
        'task_schema_valid': task.get('schema_valid') is True,
        'op_type_supported_by_fallback_template': task.get('fallback_template_supported') is True,
        'vivado_run_attempted': task.get('vivado_run_attempted') is True,
        'run_finalization_started': task.get('run_finalization_started') is True,
        'support_check_completed': task.get('support_check_completed') is True,
        'report_or_failure_available': has_report or bool(task.get('errors')),
    }
    return all(facts.get(condition) is True for condition in skill.preconditions)


def applicable(registry, skill, task, *, has_report=False, intent=None):
    if registry._match_score(skill, task) <= 0 or not prerequisites(skill, task, has_report=has_report):
        return False
    intents = skill.trigger.get('assignment_intents')
    return not intents or intent in intents
