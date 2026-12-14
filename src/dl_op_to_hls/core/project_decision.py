"""Commit a project control reply before dispatch; retain an ambiguous interrupted call."""
from __future__ import annotations

import json
from pathlib import Path

from .project_workspace import digest, save_json
from ..llm.structured_recovery import AdvisoryFormatError
from .operations import capture_response, transition, recover_reply
from ..llm.decision_codec import ProposalValidationError


class UnsettledDecision(RuntimeError):
    """A control request was submitted but its response is not durably available."""


class InvalidDecisionResponse(UnsettledDecision):
    """The response is known and retained, but invalid; it has no executable authority."""


class DecisionIntegrityError(ValueError):
    """A committed control record no longer matches its request or response."""


def decide_json(client, context, *, system_prompt, user_prompt, schema, temperature=0.0):
    """Return a recorded reply, or claim the decision before sending the request."""
    from .role_context import fit_json_prompt
    user_prompt = fit_json_prompt(client, context, system_prompt, user_prompt, schema)
    request = dict(system_prompt=system_prompt, user_prompt=user_prompt, schema=schema, temperature=temperature)
    if not context.get("run_dir"):
        return client.complete_json(**request)
    key = digest(request)
    folder = Path(context["run_dir"]) / "project_decisions"
    folder.mkdir(exist_ok=True)
    path = folder / (key + ".json")
    record = {"status": "prepared", "request": key, "operation_id": key, "role": schema["title"],
              "transitions": ["prepared", "submitted"]}
    try:
        with path.open("x", encoding="utf-8") as output:
            record['status'] = 'submitted'
            json.dump(record, output)
    except FileExistsError:
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            raise DecisionIntegrityError(f"Cannot read committed {schema['title']} request") from error
        if saved.get('request') != key:
            raise DecisionIntegrityError('Committed request identity changed')
        for value_key, hash_key in (('raw_reply', 'raw_reply_hash'), ('repair_reply', 'repair_reply_hash')):
            if value_key in saved and digest(saved[value_key]) != saved.get(hash_key):
                raise DecisionIntegrityError('Saved original or repaired response integrity changed')
        if saved.get('request') == key and saved.get('status') == 'response_saved':
            if (digest(saved.get('raw_reply')) != saved.get('raw_reply_hash') or
                    ('repair_reply' in saved and digest(saved['repair_reply']) != saved.get('repair_reply_hash'))):
                raise DecisionIntegrityError('Saved original or repaired response integrity changed')
            try:
                reply = recover_reply(saved, schema)
            except ProposalValidationError as error:
                transition(path, saved, 'proposal_rejected', reply=error.proposal,
                           reply_hash=digest(error.proposal), reason=str(error))
            except (ValueError, KeyError) as error:
                raise InvalidDecisionResponse('Original response is retained but invalid; no effects or resend') from error
            else:
                transition(path, saved, 'validated', reply=reply, reply_hash=digest(reply))
                transition(path, saved, 'committed')
        if saved.get("status") not in {"answered", "validated", "committed", "advisory_format_error", "proposal_rejected"}:
            raise UnsettledDecision(f"Unsettled {schema['title']} request; original evidence retained")
        if digest(saved.get("reply")) != saved.get("reply_hash"):
            raise DecisionIntegrityError('Committed response integrity changed')
        if saved['status'] == 'proposal_rejected':
            if schema['title'] != 'TodoPlanDecision':
                raise UnsettledDecision('Unexpected proposal rejection outside main decision')
            raise ProposalValidationError(saved['reason'], saved['reply'])
        if schema["title"] == "GoalFeedback":
            context["goal_feedback_receipt"] = {"request":key, "reply_sha256":saved["reply_hash"]}
        if saved["status"] == "advisory_format_error":
            if schema["title"] != "GoalFeedback":
                raise UnsettledDecision("Unexpected advisory error in a non-advisory decision")
            raise AdvisoryFormatError(saved["reason"], saved["reply"])
        return saved["reply"]
    try:
        with capture_response(path, record, schema):
            reply = client.complete_json(**request)
    except ProposalValidationError as error:
        if schema['title'] != 'TodoPlanDecision':
            raise
        transition(path, record, 'proposal_rejected', reply=error.proposal,
                   reply_hash=digest(error.proposal), reason=str(error))
        raise
    except AdvisoryFormatError as error:
        if schema["title"] != "GoalFeedback":
            raise
        save_json(path, {"status":"advisory_format_error", "request":key, "role":schema["title"],
                         "reason":str(error), "reply":error.reply, "reply_hash":digest(error.reply)})
        context["goal_feedback_receipt"] = {"request":key, "reply_sha256":digest(error.reply)}
        raise
    transition(path, record, 'validated', reply=reply, reply_hash=digest(reply))
    transition(path, record, 'committed')
    if schema["title"] == "GoalFeedback":
        context["goal_feedback_receipt"] = {"request":key, "reply_sha256":digest(reply)}
    return reply
