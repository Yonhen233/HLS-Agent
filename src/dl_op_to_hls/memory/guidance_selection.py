"""Select complementary evidence under a token budget, without a rule-count quota."""
from __future__ import annotations

import json
import math
from copy import deepcopy

from .experience import applicability, digest
from ..core.token_budget import TokenBudgetManager


def rule_key(rule):
    """Identify the condition/configuration hypothesis independently of its age or support count."""
    identity = {"applicability": rule.get("applicability"), "transfer_scope": rule.get("transfer_scope"),
        "action": (rule.get("method") or {}).get("action"),
        "requested_configuration_in_verified_runs": rule.get("requested_configuration_in_verified_runs")}
    if (rule.get('method') or {}).get('actionable'):
        from .scheduling import action_identity
        identity['actionable'] = action_identity(rule['method']['actionable'])
    return digest(identity)


def merge_rules(rules):
    """Combine support for identical hypotheses while retaining competing observations."""
    combined = {}
    for rule in rules:
        key = rule_key(rule)
        if key not in combined:
            combined[key] = deepcopy(rule)
            continue
        current = combined[key]
        sources = set(current.get("source_tasks", [])) | set(rule.get("source_tasks", []))
        current["source_tasks"] = sorted(sources)
        current["supporting_tasks"] = len(sources)
        current["recurring_failures"] = sorted(set(current.get("recurring_failures", [])) | set(rule.get("recurring_failures", [])))
        observations = {digest(value): value for value in current.get("observations", []) + rule.get("observations", [])}
        current["observations"] = [observations[key] for key in sorted(observations)]
        if current.get("method") and rule.get("method"):
            refs = {digest(ref): ref for ref in current["method"].get("evidence_refs", []) + rule["method"].get("evidence_refs", [])}
            current["method"] = {**current["method"], "evidence_refs": [refs[key] for key in sorted(refs)]}
            if current["method"].get("source_packet_ids") or rule["method"].get("source_packet_ids"):
                current["method"]["source_packet_ids"] = sorted(set(current["method"].get("source_packet_ids", []))
                    | set(rule["method"].get("source_packet_ids", [])))
            action = current['method'].get('actionable') or {}
            other = rule['method'].get('actionable') or {}
            if action.get('reuse_mode') in {'schedule_decision', 'design_decision'}:
                observations = {digest(row):row for row in action['source_observations'] + other['source_observations']}
                action['source_observations'] = [observations[key] for key in sorted(observations)]
    return [combined[key] for key in sorted(combined)]


def _shape_fit(task, rule):
    """Reward measured evidence near the current tensor dimensions, without an arbitrary size cutoff."""
    if (rule.get("transfer_scope") or {}).get("kind"):
        return .5
    shape = task.get("input_shape") or []
    fits = []
    for item in rule.get("observations", []):
        other = item.get("input_shape") or []
        if shape and len(other) == len(shape) and all(isinstance(v, int) and v > 0 for v in shape + other):
            distance = sum(abs(math.log(a / b)) for a, b in zip(shape, other)) / len(shape)
            fits.append(1 / (1 + distance))
    return max(fits, default=.5)


def _features(rule):
    """Represent configuration and failure coverage for marginal information gain."""
    features = {f"config:{key}={json.dumps(value, sort_keys=True)}"
                for key, value in rule.get("requested_configuration_in_verified_runs", {}).items()}
    features.update(f"failure:{value}" for value in rule.get("recurring_failures", []))
    features.add("hypothesis:" + rule_key(rule))
    return features


def _render(rule, task):
    """Summarize complete structured observations instead of truncating serialized rules."""
    observations = [] if (rule.get("transfer_scope") or {}).get("kind") else (rule.get("observations") or [])
    numeric = {}
    for name in ("latency_cycles", "ii_cycles", "resource_pressure"):
        values = [item[name] for item in observations if isinstance(item.get(name), (int, float))]
        if values:
            numeric[name] = {"min": min(values), "max": max(values)}
    return {
        "applicability": rule["applicability"],
        "requested_configuration_in_verified_runs": rule.get("requested_configuration_in_verified_runs", {}),
        "supporting_tasks": rule.get("supporting_tasks", 0),
        "recurring_failures": rule.get("recurring_failures", []),
        "measured_ranges": numeric, "shape_relevance": round(_shape_fit(task, rule), 4),
        "causal_improvement_proven": False,
        "method": ({key: value for key, value in rule["method"].items() if key != "evidence_refs"} if rule.get("method") else None),
    }


def select_guidance(task, rules, version, token_budget=1500, failure=None):
    """Greedily pack evidence by relevance, support and incremental coverage per token.

    No age preference or fixed top-k is used. Incompatible conditions are a
    correctness boundary; conflicting configurations remain labeled alternatives.
    """
    current = applicability(task)
    estimator = TokenBudgetManager()
    candidates, decisions = [], []
    for rule in merge_rules(rules):
        key = rule_key(rule)
        from .context import compatible
        scope = rule.get("transfer_scope") or rule["applicability"]
        if not compatible(task, scope, failure):
            reason = "incompatible_task_conditions"
            if scope.get("kind") == "procedure":
                from .procedural import assess
                reason = assess(scope, task, failure)["reason"]
            decisions.append({"rule_id": key, "selected": False, "reason": reason})
            continue
        support = max(0, int(rule.get("supporting_tasks") or 0))
        evidence = 1 - 1 / (1 + math.log1p(support))
        relevance = _shape_fit(task, rule)
        payload = _render(rule, task)
        # The structured method is delivered once. Its full duplicate in text
        # used to consume the budget before the actual code recipe could fit.
        payload.pop('method', None)
        from .scheduling import delivery_method
        item = {"id": f"evolution:{version}:{key}", "rule_id": key,
                "memory_type": "evaluated_experience", "applicability": rule["applicability"],
                "transfer_scope": rule.get("transfer_scope") or rule["applicability"],
                "evidence_refs": [{"candidate_version": version, "rule_id": key}],
                "method": delivery_method(rule['method']) if rule.get('method') else {},
                "text": "Historical observation; revalidate on current inputs. Alternative configurations are not cumulative instructions. "
                        + json.dumps(payload, ensure_ascii=False, sort_keys=True),
                "source": version, "evidence_grade": "evaluated_advisory"}
        if rule.get("source_tasks"):
            tasks = sorted(set(rule["source_tasks"]))
            item["metadata"] = {"supporting_tasks": len(tasks), "support_digest": digest(tasks), "support_count_mode": "independent_exact"}
        candidates.append({"item": item, "quality": .6 * relevance + .4 * evidence,
                           "features": _features(rule), "cost": estimator.estimate_tokens(item)})
    if token_budget is None:
        return [row['item'] for row in candidates], {'token_budget': None,
            'packing': 'deferred_to_actual_request', 'eligible_count': len(candidates), 'decisions': decisions}
    selected, covered, used = [], set(), 0
    while candidates:
        ranked = []
        for candidate in candidates:
            novelty = len(candidate["features"] - covered) / max(1, len(candidate["features"]))
            gain = candidate["quality"] * (.25 + .75 * novelty)
            ranked.append((gain / candidate["cost"], candidate["item"]["rule_id"], candidate, gain))
        ranked.sort(key=lambda value: (-value[0], value[1]))
        feasible = next((value for value in ranked if used + value[2]["cost"] <= token_budget), None)
        if feasible is None:
            break
        _, key, candidate, gain = feasible
        selected.append(candidate["item"])
        covered.update(candidate["features"])
        used += candidate["cost"]
        decisions.append({"rule_id": key, "selected": True, "reason": "marginal_evidence_value",
                          "utility": round(gain, 6), "estimated_tokens": candidate["cost"]})
        candidates.remove(candidate)
    decisions.extend({"rule_id": item["item"]["rule_id"], "selected": False,
                      "reason": "context_budget", "estimated_tokens": item["cost"]} for item in candidates)
    return selected, {"token_budget": token_budget, "estimated_tokens": used, "decisions": decisions}


def effective_guidance_digest(items):
    """Compare actual advice while excluding version labels and source identifiers."""
    from .scheduling import action_identity
    return digest([{'applicability': item.get('applicability'), 'transfer_scope': item.get('transfer_scope'),
        'text': item.get('text'), 'action': (item.get('method') or {}).get('action'),
        'actionable': action_identity((item.get('method') or {}).get('actionable'))} for item in items])
