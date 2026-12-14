"""Planner-owned diagnostic questions evaluated against a fresh, public stage receipt."""

import math

from ..core.citation_context import field_available
from ..core.json_schema import validate_json_schema

PREDICTION = {
    "type": "object",
    "required": ["hypothesis", "operator", "expected"],
    "additionalProperties": False,
    "properties": {
        "hypothesis": {"type": "string"},
        "operator": {"enum": ["equals", "contains", "less_than", "between"]},
        "expected": {"type": ["string", "boolean", "number", "array"]},
    },
}
EXPERIMENT = {
    "type": "object",
    "required": ["question", "stage", "pointer", "predictions"],
    "additionalProperties": False,
    "properties": {
        "question": {"type": "string"},
        "stage": {"enum": ["csim", "csynth"]},
        "pointer": {"type": "string"},
        "measurement": {"type": "object", "additionalProperties": False,
            "required": ["tool", "scope", "unit"], "properties": {
                "tool": {"const": "project.check"},
                "scope": {"enum": ["entire_test_suite", "synthesized_design", "public_log"]},
                "unit": {"enum": ["verdict", "mismatched_elements", "text", "declared_metric"]}}},
        "predictions": {"type": "array", "items": PREDICTION},
    },
}
FIELDS = {
    "/passed": "verdict",
    "/diagnostic/mismatch_count": "validation_messages",
    "/diagnostic_tail": "diagnostic_tail",
}


def measurement_contract(plan):
    """Checker capability binds the observation's actual domain, never the question's prose."""
    pointer = plan['pointer']
    if pointer not in FIELDS and not pointer.startswith('/metrics/'):
        raise UnavailableObservation('Unknown observation pointer is unavailable; use an issued public observation')
    scope, unit = ('entire_test_suite', 'mismatched_elements') if pointer == '/diagnostic/mismatch_count' else (
        ('public_log', 'text') if pointer == '/diagnostic_tail' else (
        ('synthesized_design', 'declared_metric') if pointer.startswith('/metrics/') else
        ('entire_test_suite' if plan['stage'] == 'csim' else 'synthesized_design', 'verdict')))
    return {'tool': 'project.check', 'scope': scope, 'unit': unit}


class UnavailableObservation(ValueError):
    """The planner requested a field that no authorized check can supply."""


class InvalidPredictions(ValueError):
    """The experiment needs a revised prediction partition before it can run."""


def _finite(value):
    return type(value) is int or type(value) is float and math.isfinite(value)


def _interval(op, expected):
    if op == "between" and isinstance(expected, list) and len(expected) == 2 and all(map(_finite, expected)):
        if expected[0] <= expected[1]:
            return (*expected, True)
    if _finite(expected):
        if op == "equals":
            return (expected, expected, True)
        if op == "less_than":
            return (-math.inf, expected, False)
    raise InvalidPredictions("Use equals, less_than or an inclusive between interval for a numeric prediction")


def _overlap(a, b):
    first = max(a[0], b[0])
    return all(first < hi or first == hi and closed for _, hi, closed in (a, b))


def validate_experiment(plan, limits):
    """Only allow distinguishable predictions about scalar fields exposed by the existing checker."""
    validate_json_schema(plan, EXPERIMENT)
    if 'measurement' in plan and plan['measurement'] != measurement_contract(plan):
        raise UnavailableObservation('Measurement scope/unit does not match this checker. A single-input question cannot use an entire-suite count.')
    if not plan["question"].strip() or len(plan["question"]) > 600 or not 2 <= len(plan["predictions"]) <= 4:
        raise InvalidPredictions("A diagnostic assignment needs a bounded question and two to four competing predictions")
    pointer = plan["pointer"]
    if len(pointer) > 256:
        raise InvalidPredictions("The diagnostic pointer exceeds its bound")
    metric = pointer.startswith("/metrics/") and pointer[8:] in limits and plan["stage"] == "csynth"
    if (pointer not in FIELDS and not metric) or (
        pointer == "/diagnostic/mismatch_count" and plan["stage"] != "csim"
    ):
        raise UnavailableObservation("Observation is unavailable through the declared public stage")
    claims, predicates, intervals = set(), set(), []
    for row in plan["predictions"]:
        claim, op, expected = row["hypothesis"].strip(), row["operator"], row["expected"]
        if not claim or len(row["hypothesis"]) > 400 or claim.casefold() in claims:
            raise InvalidPredictions("Diagnostic explanations must be bounded and distinct")
        if pointer == "/diagnostic_tail":
            valid = (
                op in {"contains", "equals"} and isinstance(expected, str) and 0 < len(expected.strip()) <= 240
            )
        elif pointer == "/passed":
            valid = op == "equals" and type(expected) is bool
        else:
            interval = _interval(op, expected)
            if pointer == "/diagnostic/mismatch_count":
                first = max(0, math.ceil(interval[0])) if math.isfinite(interval[0]) else 0
                if first > interval[1] or first == interval[1] and not interval[2]:
                    raise InvalidPredictions("A mismatch prediction must include a non-negative integer count")
            if any(_overlap(interval, previous) for previous in intervals):
                raise InvalidPredictions(
                    "Numeric predictions overlap. Use disjoint observable ranges; between includes both ends"
                )
            intervals.append(interval)
            expected = tuple(expected) if isinstance(expected, list) else expected
            valid = True
        if not valid or (op, expected) in predicates:
            raise InvalidPredictions("Predictions must differ and use the type of the observable field")
        claims.add(claim.casefold())
        predicates.add((op, expected))


def experiment_result(plan, events, todo_id, *, preexisting=(), blocker=None):
    """Bind a comparison to this assignment's new check. Matching predictions never certify a cause."""
    event = next(
        (
            e
            for e in reversed(events)
            if e["todo_id"] == todo_id
            and e["tool"] == "project.check"
            and (e.get("stage") or e.get("requested_stage")) == plan["stage"]
        ),
        None,
    )
    finding = {
        "question": plan["question"],
        "predictions": plan["predictions"],
        "outcome": "unavailable",
        "stage": plan["stage"],
        "pointer": plan["pointer"],
        "measurement": measurement_contract(plan),
        "interpretation_certified": False,
        "reason": blocker or "No new stage receipt yet",
    }
    if not event:
        return finding if blocker else None
    finding["evidence"] = {k: event.get(k) for k in ("id", "revision", "receipt_sha256", "journal_path")}
    if (
        event.get("repeat_revision")
        or event.get("revision") in preexisting
        or type(event.get("passed")) is not bool
    ):
        finding["reason"] = "Stage is cached, unchanged or has no measured verdict"
        return finding
    if event.get("failure_class") not in (None, "design_failed"):
        finding['outcome'] = 'execution_failed'
        finding["reason"] = "The check did not establish a design outcome: " + event["failure_class"]
        return finding
    edits = [
        e
        for e in events[: events.index(event)]
        if e["todo_id"] == todo_id
        and e["tool"] == "project.patch"
        and e.get("status") == "success"
        and e.get("revision") == event["revision"]
        and e.get("revision_before")
        and e["revision_before"] != e["revision"]
    ]
    if not edits:
        finding["reason"] = "No changed temporary source revision precedes this check in this assignment"
        return finding
    finding["intervention"] = {
        k: edits[-1].get(k) for k in ("id", "revision_before", "revision", "receipt_sha256")
    }
    pointer = plan["pointer"]
    value = event
    for key in pointer[1:].split("/"):
        value = value.get(key) if isinstance(value, dict) else None
    has_type = (
        isinstance(value, str)
        if pointer == "/diagnostic_tail"
        else type(value) is bool
        if pointer == "/passed"
        else type(value) in (int, float)
    )
    if not has_type or not field_available(event, FIELDS.get(pointer, "metrics")):
        finding["reason"] = "Fresh check did not expose the requested field"
        return finding
    consistent, contradicted = [], []
    for row in plan["predictions"]:
        expected, op = row["expected"], row["operator"]
        if op == "contains":
            fits = isinstance(value, str) and expected in value
        elif op == "less_than":
            fits = type(value) in (int, float) and value < expected
        elif op == "between":
            fits = expected[0] <= value <= expected[1]
        else:
            fits = value == expected and (type(expected) is bool) == (type(value) is bool)
        if fits:
            consistent.append(row["hypothesis"])
        else:
            contradicted.append(row["hypothesis"])
    finding.update(
        outcome="distinguished" if len(consistent) == 1 else "inconclusive",
        interpretation_certified=False,
        consistent=consistent,
        contradicted=contradicted,
        reason="Compared declared predictions with the observed scalar",
        observed=value[:300] if isinstance(value, str) else value,
        observed_truncated=isinstance(value, str) and len(value) > 300,
    )
    return finding


def needs_experiment(events, todo_id):
    """Yield after consecutive failed same-stage attempts stop advancing the measured frontier."""
    checks = [
        e
        for e in events
        if e["todo_id"] == todo_id and e["tool"] == "project.check" and type(e.get("passed")) is bool
    ]
    if not checks:
        return False
    last = checks[-1]
    same = [e for e in checks if e.get("stage") == last.get("stage")]
    return (
        len(same) >= 2
        and not last.get("measured_improvement")
        and all(e.get("acceptance_satisfied") is False for e in same[-2:])
    )


def probe_step(records, progress, plan, proof, preexisting):
    """Report experimental evidence readiness without changing the expert's capabilities."""
    patches = [r for r in records if r["tool"] == "project.patch" and r["result"].get("status") == "success"
               and r["result"].get("revision") == proof.get("revision")]
    changed = bool(patches and patches[-1]["result"].get("revision") not in preexisting
                   and patches[-1]["result"].get("sha256") != patches[-1]["arguments"].get("expected_sha256"))
    return {"phase": "measurement_available" if changed else "investigation", "tools": None,
            "instruction": "Choose technical steps within this assignment. Use current focused source in working_set. "
                "Reading coverage is not understanding. A finding needs a changed revision and a fresh measurement "
                "at the declared scope and unit. Return an explicit blocker or inconclusive result if the contrast "
                "cannot be observed. You may read, revise the intervention or measure; no read count selects an action."}
