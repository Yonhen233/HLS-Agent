"""Disjoint, condition-aware procedure tests and evidence of actual exposure."""
from __future__ import annotations

import json
from pathlib import Path

from .experience import digest, file_digest, task_fingerprint
from .guidance_selection import rule_key
from .procedural import facts, predicate_result, mathematical_fingerprint
from ..core.job_inputs import snapshot_input


def changed_rule_ids(candidate, baseline):
    """Identify changed procedures whose actual exposure must be verified."""
    old = {rule_key(rule) for rule in baseline.get("rules", [])}
    return {rule_key(rule) for rule in candidate.get("rules", [])
            if rule_key(rule) not in old and rule.get("transfer_scope", {}).get("kind") == "procedure"}


def learning_cost(candidate, baseline, load):
    """Account for new ancestry once; already released preparation is a shared sunk cost."""
    def accounts(value):
        """Traverse immutable ancestry without counting the same learning attempt twice."""
        found = {}
        while value:
            account = value.get("learning_accounting")
            if account:
                found[account["trace"]["path"]] = account
            value = load(value["parent_candidate"]) if value.get("parent_candidate") else None
        return found
    old, current = accounts(baseline), accounts(candidate)
    tokens, prices, seconds, complete = 0, [], 0., True
    for identity in sorted(set(current) - set(old)):
        account = current[identity]
        for key in ("trace", "budget"):
            ref = account[key]
            if file_digest(ref["path"]) != ref["sha256"]:
                raise ValueError("Learning accounting evidence changed")
        events = [json.loads(line) for line in Path(identity).read_text(encoding="utf-8").splitlines() if line.strip()]
        starts = [event.get("request_id") for event in events if event.get("event") == "LLMRequestStarted"]
        usage = [event for event in events if event.get("event") == "LLMUsageRecorded"]
        ids = [event.get("request_id") for event in usage]
        budget = json.loads(Path(account["budget"]["path"]).read_text(encoding="utf-8"))
        measured = sum(event.get("input_tokens", 0) + event.get("output_tokens", 0) for event in usage)
        valid = (set(starts) == set(ids) and len(ids) == len(set(ids))
                 and all(event.get("token_source") == "provider" for event in usage)
                 and measured == budget.get("input_tokens", 0) + budget.get("output_tokens", 0))
        complete = complete and valid
        tokens += measured
        prices.extend((event.get("provider_usage") or {}).get("cost") for event in usage)
        seconds += account["wall_seconds"]
    return {"tokens": tokens, "provider_cost": sum(float(value) for value in prices) if complete and all(value is not None for value in prices) else None,
            "wall_seconds": seconds, "usage_complete": complete,
            "learning_attempts": len(set(current) - set(old)), "source_execution_cost_included": False,
            "scope": "incremental candidate creation; source task execution and discarded development attempts reported separately"}


def potentially_applicable(rule, task):
    """A diagnostic may become known later; known task mismatches cannot disappear."""
    scope = rule.get("transfer_scope") or rule.get("applicability") or {}
    if scope.get("kind") != "procedure":
        from .context import compatible
        return compatible(task, scope)
    observed = facts(task)
    return (all(predicate_result(item, observed) is not False for item in scope.get("when", []))
            and not any(predicate_result(item, observed) is True for item in scope.get("unless", [])))


def validate_suite(candidate, suite, workspace):
    """Keep development and release intent explicit, with genuine abstention cases."""
    if suite.get("purpose") not in {"development", "release"}:
        raise ValueError("Procedure evaluation must declare development or release purpose")
    if int(suite.get("repeats", 0)) < 2 or not suite.get("cases"):
        raise ValueError("Procedure evaluation requires paired repetitions and cases")
    if suite.get("primary_metric", "verified_success") not in {
            "verified_success", "hardware_objective", "tokens", "provider_cost", "wall_seconds", "tool_calls"}:
        raise ValueError("Declare a supported primary metric before evaluation")
    source_fps = {source["task_fingerprint"] for source in candidate.get("sources", [])}
    source_math = {mathematical_fingerprint(json.loads((Path(source["run_dir"]) / "state.json").read_text(encoding="utf-8"))["task"])
                   for source in candidate.get("sources", [])}
    rules = {rule_key(rule): rule for rule in candidate.get("rules", [])}
    procedural = {key for key, rule in rules.items() if rule.get("transfer_scope", {}).get("kind") == "procedure"}
    seen, ids, normalized, covered = set(), set(), [], set()
    for case in suite["cases"]:
        if case.get("split") not in {"heldout", "regression"} or not case.get("cluster") or not case.get("family"):
            raise ValueError("Case requires a split, a task family and a statistical cluster")
        frozen = snapshot_input(case["task"], workspace)
        task = frozen["task_input"]
        fingerprint = task_fingerprint(task)
        if fingerprint in source_fps or mathematical_fingerprint(task) in source_math or fingerprint in seen or case["id"] in ids:
            raise ValueError("Duplicate case or learning/evaluation leakage")
        if case.get("transfer") not in {"near", "cross_operator", "abstain", "retention"}:
            raise ValueError("Declare the intended transfer distance")
        abstain = set(case.get("abstain_rule_ids") or [])
        if not abstain.issubset(procedural):
            raise ValueError("Abstention case cites an unknown procedural rule")
        if case["transfer"] == "abstain" and not abstain:
            raise ValueError("Abstention cases must identify which rules should not be injected")
        eligible = {key for key, rule in rules.items() if potentially_applicable(rule, task)}
        if case["transfer"] != "abstain":
            covered.update(eligible)
        if case["transfer"] == "cross_operator":
            source_ops = set()
            for source in candidate.get("sources", []):
                state = json.loads((Path(source["run_dir"]) / "state.json").read_text(encoding="utf-8"))
                source_ops.add(state["task"].get("op_type"))
            if task.get("op_type") in source_ops:
                raise ValueError("Cross-operator label overlaps a learning operator; report it as near transfer")
        seen.add(fingerprint)
        ids.add(case["id"])
        normalized.append({**case, "task": task, "frozen_input": frozen})
    if not procedural.issubset(covered):
        raise ValueError("Evaluation does not cover each retained/new procedure's potential scope")
    if not any(case["transfer"] == "abstain" for case in normalized):
        raise ValueError("Procedure evaluation needs explicit abstention coverage")
    if {case["split"] for case in normalized} != {"heldout", "regression"}:
        raise ValueError("Both transfer and retained capability must be evaluated")
    return {"protocol": suite["protocol"], "purpose": suite["purpose"],
            "repeats": int(suite["repeats"]), "cases": normalized,
            "primary_metric": suite.get("primary_metric", "verified_success"),
            "automatic_promotion": False}


def audit_exposure(payload, candidate, baseline):
    """Require hash-bound actual use; declarations and retrieval counts are insufficient."""
    from .procedural import predicate_result, assess
    rules = {rule_key(rule): rule for rule in candidate.get("rules", [])
             if rule.get("transfer_scope", {}).get("kind") == "procedure"}
    cases = {case["id"]: case for case in payload["suite"]["cases"]}
    observed, incorrect, reasons, rows = set(), [], [], []
    for pair in payload["records"]:
        case = cases[pair["case"]]
        record = pair["candidate"]
        trace = Path(record["trace_path"])
        if file_digest(trace) != record["trace_sha256"]:
            raise ValueError("Procedure exposure Trace changed")
        events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()]
        bound = {event.get("memory_delivery_sha256") for event in events
                 if event.get("event") == "LLMRequestStarted"}
        delivered, decisions_only = set(), set()
        for event in events:
            if event.get("event") != "MemoryInjected" or event.get("payload_sha256") not in bound:
                continue
            path = Path(event["artifact_path"])
            body = json.loads(path.read_text(encoding="utf-8"))
            if digest(body) != event["payload_sha256"]:
                raise ValueError("Procedure delivery hash mismatch")
            current = body.get("applicability_facts") or {}
            if any(current.get(key) != value for key, value in facts(case["task"]).items()):
                raise ValueError("Delivered procedure belongs to a different task")
            incident_ref = body.get("incident_evidence")
            incident = None
            if incident_ref:
                incident_path = Path(incident_ref["path"]).resolve()
                if trace.parent not in incident_path.parents or file_digest(incident_path) != incident_ref["sha256"]:
                    raise ValueError("Procedure incident evidence changed or escaped the current run")
                incident = json.loads(incident_path.read_text(encoding="utf-8"))
                if facts(case["task"], incident) != current:
                    raise ValueError("Procedure facts do not match the original diagnostic")
            elif current != facts(case['task']):
                raise ValueError('Procedure facts without current diagnostic evidence')
            for item in body.get("items", []):
                identity = item.get("rule_id")
                if identity not in rules:
                    continue
                scope = rules[identity]["transfer_scope"]
                if rules[identity]["method"].get("activation", "diagnostic") == "diagnostic" and not incident_ref:
                    raise ValueError("A learned repair was injected without an immutable current diagnostic")
                correct = (all(predicate_result(p, current) is True for p in scope["when"])
                           and all(predicate_result(p, current) is False for p in scope.get("unless", [])))
                if scope.get('decision_family'):
                    correct = correct and assess(scope, case['task'], incident)['matched']
                    from .scheduling import delivery_method
                    expected = delivery_method(rules[identity]['method'])
                    for key in ('action', 'actionable'):
                        if (item.get('method') or {}).get(key) != expected.get(key):
                            raise ValueError('Delivered scheduling decision differs from its bounded candidate policy')
                    decisions_only.add(identity)
                if scope.get('design_kind'):
                    from .design_experience import delivery
                    correct = correct and assess(scope, case['task'], incident)['matched']
                    if item.get('method') != delivery(rules[identity]['method']):
                        raise ValueError('Delivered concrete design differs from its sealed source-backed method')
                if not correct or identity in case.get("abstain_rule_ids", []):
                    incorrect.append({"case": case["id"], "repeat": pair["repeat"], "rule_id": identity})
                delivered.add(identity)
        observed.update(delivered)
        from .design_experience import application_outcomes
        applications = application_outcomes(trace.parent, events)
        rows.append({"case": case["id"], "repeat": pair["repeat"], "delivered_rule_ids": sorted(delivered),
                     'applications': applications,
                     'inspection_decision_rule_ids': sorted(decisions_only),
                     'inspection_decisions_authorize_application': False})
    untested = changed_rule_ids(candidate, baseline) - observed
    if untested:
        reasons.append("Changed procedures were not exercised by actual model requests")
    if incorrect:
        reasons.append("Procedure injected outside its conditions or into an abstention case")
    return {"observed_rule_ids": sorted(observed), "untested_rule_ids": sorted(untested),
            "incorrect_injections": incorrect, "records": rows, "reasons": reasons,
            "declarations_prove_benefit": False}
