"""Single, strict structured-response grammar for live, repair and recovery."""
import json
import re
from typing import Any


class ProposalValidationError(ValueError):
    """A known, parsed main proposal has no authority and may be explicitly revised."""
    category = 'proposal_invalid'

    def __init__(self, message, proposal):
        from copy import deepcopy
        super().__init__(message)
        self.proposal = deepcopy(proposal)


class AmbiguousJSONError(ValueError):
    """Complete response with ambiguous keys/nonfinite values; never select a meaning."""

def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AmbiguousJSONError('Ambiguous duplicate JSON key: ' + key)
        result[key] = value
    return result

def parse_object(text):
    match = re.fullmatch(r'\s*```(?:json)?\s*([\s\S]*?)\s*```\s*', text)
    raw = match.group(1) if match else text
    value = json.loads(raw, object_pairs_hook=_pairs,
                       parse_constant=lambda value: (_ for _ in ()).throw(AmbiguousJSONError('Nonfinite JSON')))
    if not isinstance(value, dict):
        raise json.JSONDecodeError('Expected one complete JSON object', text, 0)
    return value

def normalize_payload(payload, schema):
    required = set(schema.get("required", []))
    normalized = dict(payload)
    properties = schema.get("properties", {})
    if schema.get('title') == 'TodoPlanDecision' and normalized.get('title') == 'TodoPlanDecision':
        normalized.pop('title')  # Exact declared schema metadata, never a control field.


    if schema.get('title') == 'ToolProgramDecision':
        # Canonicalize only an unambiguous supplied executable request.
        # Never infer a missing tool, arguments, source or finish decision.
        if 'action' not in normalized:
            direct = isinstance(normalized.get('tool'), str) and isinstance(normalized.get('arguments'), dict)
            batch = isinstance(normalized.get('requests'), list) and bool(normalized['requests'])
            if direct and not batch and 'source' not in normalized:
                normalized['action'] = 'call_tool'
            elif batch and not direct and 'source' not in normalized:
                normalized['action'] = 'batch_tool_calls'
        if normalized.get('action') in {'call_tool','batch_tool_calls','program'}:
            normalized.setdefault('summary', 'Execute the supplied request; runtime validates authority and evidence.')
        if normalized.get('action') == 'call_tool' and not (
                isinstance(normalized.get('tool'), str) and isinstance(normalized.get('arguments'), dict)):
            from .structured_recovery import DecisionRegenerationRequired
            raise DecisionRegenerationRequired('A tool call must supply its tool and complete arguments')

    if schema.get("title") == "CandidateGenerationSchema":
        files = normalized.get("files") if isinstance(normalized.get("files"), list) else []
        if not normalized.get("candidate_name"):
            for item in files:
                if not isinstance(item, dict):
                    continue
                relative_path = str(item.get("relative_path") or "")
                stem = relative_path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
                if stem and stem not in {"testbench", "run_hls"}:
                    normalized["candidate_name"] = stem
                    break
        normalized.setdefault("assumptions", [])
        normalized.setdefault("requires_verification", True)

    if "todos" in properties and not isinstance(normalized.get("todos"), list):
        normalized["todos"] = []
    if isinstance(normalized.get("todos"), list):
        normalized["todos"] = [
            ({**item, "assigned_specialist": item.get("assigned_specialist")} if isinstance(item, dict) else item)
            for item in normalized["todos"]
        ]
    if "new_todos" in properties and not isinstance(normalized.get("new_todos"), list):
        normalized["new_todos"] = []
    if "memory_candidates" in properties and not isinstance(normalized.get("memory_candidates"), list):
        normalized["memory_candidates"] = []

    if "decision" in required and "decision" not in normalized:
        inferred_decision = (
            normalized.get("next_step")
            or normalized.get("action_decision")
            or normalized.get("status_decision")
            or normalized.get("todo_status")
            or normalized.get("run_status")
        )
        if inferred_decision:
            normalized["decision"] = inferred_decision
        elif "todo_status" in required and "run_status" in required:
            normalized["decision"] = "keep_current_flow"
    if "reason_summary" in required and "reason_summary" not in normalized:
        normalized["reason_summary"] = (
            normalized.get("decision_summary")
            or normalized.get("reason")
            or normalized.get("rationale")
            or normalized.get("thought")
            or "LLM did not provide an explicit reason_summary."
        )
    if "new_todos" in required and "new_todos" not in normalized:
        normalized["new_todos"] = []
    if "memory_candidates" in required and "memory_candidates" not in normalized:
        normalized["memory_candidates"] = []
    if "run_status" in required and "run_status" not in normalized:
        normalized["run_status"] = "partial_success"
    if "todo_status" in required and "todo_status" not in normalized:
        normalized["todo_status"] = "completed_with_warning"
    return normalized
