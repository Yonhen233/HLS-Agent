"""Project-level review; only evidence-backed change opinions reach TodoPlan."""
import json
from ..llm.structured_recovery import AdvisoryFormatError
from ..core.project_decision import decide_json, UnsettledDecision
from ..core.json_schema import SchemaValidationError, validate_json_schema
from ..core.errors import AgentRuntimeError
from ..core.prompt_projection import project_payload
from ..core.observation_store import ContextCapacityError

SCHEMA = {
    "title": "GoalFeedback", "x-inference-role": "diagnosis", "type": "object",
    "additionalProperties": False, "required": ["assessment", "concerns"], "properties": {
        "assessment": {"enum": ["aligned", "decision_needed"]},
        "concerns": {"type": "array", "maxItems": 4, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["kind", "observation", "basis", "evidence_ids"],
            "properties": {"kind": {"enum": ["goal_drift", "loop", "local_fixation", "plan_gap"]},
                "observation": {"type": "string", "minLength": 1, "maxLength": 400},
                "basis": {"type": "string", "minLength": 1, "maxLength": 400},
                "evidence_ids": {"type": "array", "minItems": 1, "maxItems": 8,
                                 "items": {"type": "string", "maxLength": 100}}}}}}}


def review(client, payload, context):
    """Review an immutable committed project snapshot, never an expert action."""
    try:
        if context.get('advisory_stop') and context['advisory_stop'].is_set():
            return _unavailable(AdvisoryFormatError('Project ended before review request', None), context)
        # The reviewer has no reader tool: facts omitted by projection cannot be cited.
        view = project_payload(payload, context, "goal_feedback", 6000,
                               protected=("objective", "trigger", "plan_version", "state_version", "measured_evidence"))
        facts = {f['id'] for f in view.get('facts', []) if isinstance(f, dict) and 'id' in f}
        if view.get('measured_evidence'):
            facts.add(view['measured_evidence']['id'])
        result = decide_json(client, context, system_prompt=(
            "You are Goal Feedback, an independent PROJECT-level reviewer for TodoPlan. "
            "Check the overall objective, plan completeness, repeated main decisions across assignments, "
            "and sustained local fixation relative to remaining goals. The main agent supervises individual experts. "
            "A failed patch, repeated read, temporary regression or uncompleted future milestone is not itself a project concern. "
            "Use assessment=aligned with empty concerns unless the overall strategy or project progression needs modification. "
            "For decision_needed state the project discrepancy, why it matters, and cite exact visible fact IDs in evidence_ids. "
            "Fact citations prove the observations exist, not your causal interpretation. "
            "measured_evidence is the compact receipt history shared with TodoPlan. Author interpretations, plans and decisions are not measured facts. "
            "A paged or omitted record is unknown here, not evidence that work did not happen. "
            "Judge whether the overall strategy is learning or needs revision, not whether a later stage blocked by a prerequisite is already complete. "
            "Do not give tools, patches, steps, a replacement plan, assignment instructions or generic informational suggestions. "
            "Experiments may intentionally regress and restore; measured counts are not proof of a cause. "
            "Distinguish mismatch elements from test cases. Output a bounded instance, not a schema."),
            user_prompt=json.dumps(view, ensure_ascii=False), schema=SCHEMA, temperature=0.0)
        validate_json_schema(result, SCHEMA)
        if bool(result['concerns']) != (result['assessment'] == 'decision_needed'):
            raise SchemaValidationError('Assessment and project concerns disagree')
        for row in result['concerns']:
            if any(not row[k].strip() or len(row[k]) > 400 for k in ('observation', 'basis')):
                raise SchemaValidationError('Feedback needs bounded nonempty observations')
            if not set(row['evidence_ids']) <= facts:
                raise SchemaValidationError('Project feedback cites facts not present in its snapshot')
        return {**result, 'status': 'change_needed' if result['concerns'] else 'no_change'}
    except (AdvisoryFormatError, SchemaValidationError, UnsettledDecision, ContextCapacityError) as error:
        return _unavailable(error, context)
    except AgentRuntimeError as error:
        if error.error.error_type in {'PermissionDeniedError', 'ProjectEvidenceIntegrityError'} or error.error.recoverable is False:
            raise
        return _unavailable(error, context)
    except ValueError as error:
        if str(error).startswith('Prompt contract requires'):
            return _unavailable(error, context)
        raise


def requires_decision(report):
    return report.get('status') == 'change_needed' and report.get('assessment') == 'decision_needed' and bool(report.get('concerns'))


def _unavailable(error, context):
    return {'status': 'unavailable', 'reason': str(error)[:400], 'concerns': [],
            'receipt': context.get('goal_feedback_receipt')}
