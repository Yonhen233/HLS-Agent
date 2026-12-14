"""The project control contract: explicit commands, bound work and factual returns.

Todo objects are execution adapters/display records, never a project work queue.
Claims in a work summary remain distinct from receipt-backed stage evidence.
"""
from copy import deepcopy

from .json_schema import validate_json_schema
from .project_contracts import INTENTS, PLANNER_WORK_SCHEMA, QUERY_SCHEMA
from .project_workspace import digest

CONTROL_POLICY = {"version": 6, "dispatch": "atomic_plan_and_assignment",
                  "return": "work_separate_from_acceptance", "legacy_queue": False}


class CommandRejected(ValueError):
    """An inapplicable proposal with no execution effects; the planner may correct it."""
    def __init__(self, reason, category="command_rejected"):
        super().__init__(reason)
        self.category = category


def object_schema(properties, required=()):
    return {"type": "object", "additionalProperties": False,
            "properties": properties, "required": list(required)}


def command_schema(available=None, *, milestone_dag=False, parallel_dag=False):
    from .project_work import assignment_schema
    text = lambda size: {"type": "string", "minLength": 1, "maxLength": size}
    assignment = assignment_schema()
    milestone = (object_schema({'id': text(48), 'goal': text(500),
        'depends_on': {'type': 'array', 'maxItems': 64, 'items': text(48)}},
        ['id', 'goal', 'depends_on']) if milestone_dag else text(500))
    common = {"reason": text(1200), "work_state": PLANNER_WORK_SCHEMA,
        "request_project_review": {"type": "boolean", "description": "Ask the read-only project reviewer to inspect the committed project strategy; this does not await approval or direct an expert."},
        "strategy_change": {"type": "boolean", "description": "Explicitly mark a substantive change of technical direction; wording alone is not a change."},
        "plan_update": object_schema({"strategy": text(1600), "milestones": {
            "type": "array", "minItems": 1, "maxItems": 64 if milestone_dag else 16, "items": milestone}},
            ["strategy", "milestones"]),
        "feedback_response": object_schema({'basis': text(64), 'reason': text(1200)}, ['basis', 'reason']),
        "evidence_reads": {"type": "array", "maxItems": 16, "items": QUERY_SCHEMA},
        "memory_feedback": {"type": "array", "maxItems": 6, "items": object_schema({
            "memory_id": {"type": ["integer", "string"]},
            "outcome": {"enum": ["supported", "not_applicable", "counterevidence"]},
            "reason": text(800)}, ["memory_id", "outcome", "reason"])}}
    commands = {
        "delegate": ({"assignment": assignment}, ["assignment"]),
        "continue_work": ({"focus": text(1600)}, []),
        "return_work": ({}, []),
        "read": ({"query": QUERY_SCHEMA}, ["query"]),
        "finish": ({"revision": text(64)}, ["revision"]),
        "handoff": ({}, [])}
    if milestone_dag:
        commands['delegate'] = ({'assignment': assignment, 'milestone_id': text(48),
            'background_reads': {'type': 'array', 'maxItems': 8, 'items': QUERY_SCHEMA,
                'description': 'Issued immutable evidence reads to run during HLS wait, or at the next settled boundary.'}},
            ['assignment', 'milestone_id'])
    if parallel_dag:
        commands['schedule'] = ({'assignments': {'type': 'array', 'minItems': 1, 'maxItems': 64,
            'items': object_schema({'milestone_id': text(48), 'assignment': assignment},
                                   ['milestone_id', 'assignment'])}}, ['assignments'])
    return {"title": "TodoPlanDecision", "x-inference-role": "planning", "oneOf": [
        object_schema({**common, "action": {"const": action}, **properties},
                      ["action", "reason", *required])
        for action, (properties, required) in commands.items() if available is None or action in available]}


def bind_assignment(identifier, proposal, inputs, role, capability):
    contract = {"id": identifier, "goal": proposal["goal"], "intent": inputs['intent'],
                "role": role, "proposal": deepcopy(proposal), "inputs": deepcopy(inputs),
                "capability": deepcopy(capability)}
    contract["sha256"] = digest(contract)
    return contract


def validate_binding(contract, inputs, *, identifier=None, role=None, goal=None):
    if digest({k: v for k, v in contract.items() if k != "sha256"}) != contract.get("sha256"):
        raise ValueError("Assignment contract integrity changed")
    if inputs.get("binding") != {"id": contract["id"], "sha256": contract["sha256"]}:
        raise ValueError("Assignment identity changed between planner and expert")
    if {k: v for k, v in inputs.items() if k != "binding"} != contract["inputs"]:
        raise ValueError("Assignment arguments changed after acceptance")
    if (identifier is not None and identifier != contract["id"] or
            role is not None and role != contract["role"] or
            goal is not None and goal != contract["goal"]):
        raise ValueError("Assignment role, goal or identity differs from accepted command")


def bound_contract(context, inputs, *, role, identifier, allowed_tools=None):
    """Verify the same authority at the specialist entry, not only at dispatch."""
    board = context.get("project_work_state") or {}
    binding = inputs.get("binding") or {}
    contract = board.get("assignments", {}).get(binding.get("id"), {}).get("contract")
    if not contract:
        raise ValueError("Project specialist has no accepted assignment")
    validate_binding(contract, inputs, role=role, identifier=identifier)
    if allowed_tools is not None and not set(allowed_tools).issubset(contract['capability']['allowed_tools']):
        raise ValueError('Expert tools exceed the accepted assignment capability')
    return contract


def assignment_result(binding, *, lifecycle, goal_met, revision, reason, evidence,
                      continuity=None, answer_reported=False, kind=None, finding=None, goal_scope=None):
    """A returned task is never itself a passing stage or a certified explanation."""
    continuity = continuity or {}
    summary = deepcopy(continuity.get("work_summary"))
    freshness = continuity.get("summary_freshness", "missing" if not summary else "stale")
    return {"assignment_id": binding["id"], "assignment_sha256": binding["sha256"],
        "lifecycle": lifecycle, "goal_evidence_met": goal_met is True,
        "goal_evidence_scope": goal_scope,
        "answer_reported": bool(answer_reported), "interpretation_certified": False,
        "revision": revision, "return_reason": reason, "return_kind": kind,
        "evidence": deepcopy(evidence), "work_summary": summary,
        "summary_freshness": freshness,
        "open_questions": (summary or {}).get("note", {}).get("uncertainties", []),
        "finding": deepcopy(finding)}


def validate_result(contract, result, *, run_dir=None):
    if (result.get("assignment_id"), result.get("assignment_sha256")) != (contract["id"], contract["sha256"]):
        raise ValueError("Returned evidence belongs to another assignment")
    if result.get("lifecycle") not in {"returned", "paused", "blocked_owner"}:
        raise ValueError("Invalid assignment return lifecycle")
    if type(result.get("goal_evidence_met")) is not bool:
        raise ValueError("Assignment result must explicitly separate stage evidence from return")
    evidence = result.get('evidence') or {}
    if result['lifecycle'] == 'blocked_owner' and evidence.get('journal_read_error') and not evidence.get('sha256'):
        return  # Explicitly unavailable evidence cannot authorize continued execution.
    if run_dir is not None and evidence.get('journal_path'):
        import hashlib
        import json
        from pathlib import Path
        from .experiment_memory import digest as receipt_digest
        expected = Path(run_dir) / 'programs' / (hashlib.sha256(contract['id'].encode()).hexdigest()[:24] + '.json')
        if expected.resolve() != expected.absolute() or Path(evidence['journal_path']).resolve() != expected.resolve():
            raise ValueError('Assignment return points outside its own journal')
        data = expected.read_bytes()
        if hashlib.sha256(data).hexdigest() != evidence.get('sha256'):
            raise ValueError('Assignment return journal changed before commit')
        if result['lifecycle'] == 'blocked_owner' and evidence.get('journal_read_error'):
            return  # Raw bytes retained as unreadable evidence, never successful work.
        saved = json.loads(data)
        records = saved.get('records', [])
        if (evidence.get('receipt_count') != len(records) or evidence.get('receipts') !=
                [{'call_id': r['call_id'], 'sha256': receipt_digest(r)} for r in records]):
            raise ValueError('Assignment return and committed tool receipts disagree')
        if saved.get('pending') and result['lifecycle'] != 'blocked_owner':
            raise ValueError('An assignment cannot return with unsettled tool effects')


def blocked_result(contract, run_dir, revision, reason, details=None):
    """Seal the last existing note and raw journal; never infer a closing summary."""
    import hashlib
    import json
    from pathlib import Path
    from .experiment_memory import digest as receipt_digest
    path = Path(run_dir) / 'programs' / (hashlib.sha256(contract['id'].encode()).hexdigest()[:24] + '.json')
    saved, evidence = {}, {'journal_path': None, 'details': details}
    if path.is_file():
        evidence['journal_path'] = str(path)
        if path.resolve() != path.absolute():
            evidence['journal_read_error'] = 'redirected_journal'
        else:
            try:
                raw = path.read_bytes()
            except OSError as error:
                evidence['journal_read_error'] = type(error).__name__
                raw = None
            if raw is None:
                return assignment_result({'id': contract['id'], 'sha256': contract['sha256']}, lifecycle='blocked_owner',
                    goal_met=False, revision=revision, reason=reason, evidence=evidence)
            evidence['sha256'] = hashlib.sha256(raw).hexdigest()
            try:
                saved = json.loads(raw)
                if not isinstance(saved, dict):
                    raise ValueError('Invalid journal')
                records = saved.get('records', [])
                evidence.update(receipt_count=len(records), pending=saved.get('pending'),
                    receipts=[{'call_id': r['call_id'], 'sha256': receipt_digest(r)} for r in records])
            except (ValueError, KeyError, TypeError) as error:
                evidence['journal_read_error'] = type(error).__name__
                saved = {}
    continuity = saved.get('continuity', {})
    note = continuity.get('work_summary') if isinstance(continuity, dict) else None
    if (not isinstance(continuity, dict) or
            (note is not None and (not isinstance(note, dict) or not isinstance(note.get('note'), dict)))):
        evidence['journal_read_error'] = 'invalid_work_summary'
        continuity = {}
    continuity = {**continuity, 'summary_freshness': 'stale' if continuity.get('work_summary') else 'missing'}
    return assignment_result({'id': contract['id'], 'sha256': contract['sha256']}, lifecycle='blocked_owner',
        goal_met=False, revision=revision, reason=reason, evidence=evidence, continuity=continuity)
