"""Versioned multidimensional release policy with explicit objective trade-offs."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import mean

from ..core.design_objectives import normalize_objective_mode


POLICY = {
    "version": "multidimensional-v3-complete-measurements", "minimum_relative_gain": .05,
    "primary_regression_limit": 1.05, "token_regression_limit": 1.20,
    "wall_time_regression_limit": 1.50, "provider_cost_regression_limit": 1.20,
    "tool_call_regression_limit": 1.50, "extra_repairs_limit": 1,
    "correctness": "all_candidate_cases_pass_without_false_success",
    "hardware_tradeoff": "objective_gain_within_all_frozen_task_constraints",
    "gain_confidence": "case_cluster_bootstrap_95_percent_2000_draws",
}


def ratio(after, before):
    """Compare nonnegative measurements including zero-use resources."""
    if before == 0:
        return 1.0 if after == 0 else math.inf
    return after / before


def geometric_mean(values):
    """Aggregate per-case ratios without mixing physical units or task scales."""
    if not values:
        return None
    if any(math.isinf(value) for value in values):
        return math.inf
    if any(value == 0 for value in values):
        return 0.0
    return math.exp(mean(math.log(value) for value in values))


def objective_ratio(task, before, after):
    """Use the declared objective while retaining every raw dimension in the report."""
    mode = normalize_objective_mode((task.get("optimization") or {}).get("objective", task.get("objective", "latency")))
    latency = ratio(after["latency.max_cycles"], before["latency.max_cycles"])
    interval = ratio(after["interval.max_ii"], before["interval.max_ii"])
    area = ratio(after["resource_pressure"], before["resource_pressure"])
    groups = {"latency": [latency], "throughput": [interval], "resource": [area],
              "performance": [latency, interval], "balanced": [latency, interval, area],
              "standard": [latency, interval, area]}
    values = groups.get(mode, groups["balanced"])
    # A zero-cycle combinational result is valid raw data, but its zero ratio
    # cannot annihilate every other case in a geometric aggregate.
    return geometric_mean(values) if all(value > 0 and math.isfinite(value) for value in values) else None


def compare_pair(task, before, after):
    """Gate correctness, hardware objectives and independent execution-cost dimensions."""
    reasons, dimensions = [], {}
    if not after["passed"] or after["false_success"]:
        reasons.append("candidate lacks verified acceptance")
    if before["passed"] and not after["passed"]:
        reasons.append("capability regression")
    primary = None
    if before["passed"] and after["passed"]:
        a, b = before.get('metrics') or {}, after.get('metrics') or {}
        required = {'latency.max_cycles','interval.max_ii','resource_pressure'}
        dimensions = {name: ratio(b[name], value) for name, value in a.items() if name in b}
        if not required <= a.keys() or not required <= b.keys() or a.keys() != b.keys():
            reasons.append('hardware measurement incomplete')
        else:
            primary = objective_ratio(task, a, b)
        if primary is None:
            reasons.append('hardware objective ratio is missing or not log-comparable')
        if primary is not None and primary > POLICY["primary_regression_limit"]:
            reasons.append("declared hardware objective regressed >5%")
        # Cost savings must not conceal hardware regressions. A measured objective
        # win may spend available resources; hard task limits are checked upstream.
        if primary is None or primary > 1 - POLICY["minimum_relative_gain"]:
            for name, value in dimensions.items():
                if value > POLICY["primary_regression_limit"]:
                    reasons.append(f"hardware regressed without an objective trade-off: {name}")
    costs = {}
    for name, limit in (("tokens", "token_regression_limit"), ("wall_seconds", "wall_time_regression_limit"),
                        ("provider_cost", "provider_cost_regression_limit"), ("tool_calls", "tool_call_regression_limit")):
        if before.get(name) is None or after.get(name) is None:
            costs[name] = None
            reasons.append(f'{name} measurement incomplete')
            continue
        costs[name] = ratio(after[name], before[name])
        # One additional orchestration call is tolerated when both baselines are tiny.
        if name == "tool_calls" and after[name] <= before[name] + 1:
            continue
        if costs[name] > POLICY[limit]:
            reasons.append(f"{name} exceeded release cost bound")
    if after.get("repairs", 0) > before.get("repairs", 0) + POLICY["extra_repairs_limit"]:
        reasons.append("repair count regressed")
    return {"reasons": reasons, "objective_ratio": primary, "hardware_ratios": dimensions,
            "cost_ratios": costs, "success_gain": int(after["passed"]) - int(before["passed"])}


def clustered_interval(comparisons, getter, *, geometric=True):
    """Resample cases, keeping repeated runs together instead of inflating sample size."""
    groups = defaultdict(list)
    for index, item in enumerate(comparisons):
        value = getter(item)
        if value is not None:
            groups[item.get("cluster", item.get("case", str(index)))].append(value)
    if not groups:
        return None
    aggregate = geometric_mean if geometric else mean
    values = [aggregate(group) for group in groups.values()]
    rng = random.Random(20261019)
    draws = sorted(aggregate(rng.choices(values, k=len(values))) for _ in range(2000))
    return {"low": draws[49], "high": draws[1949], "case_count": len(values),
            "scope": "empirical case-bootstrap interval; not a universal correctness guarantee"}


def summarize_split(comparisons, require_gain, primary_metric=None):
    """Require heldout improvement and preserve regression capability across all dimensions."""
    primary = geometric_mean([item["objective_ratio"] for item in comparisons if item["objective_ratio"] is not None])
    cost_ratios = {name: geometric_mean([item["cost_ratios"][name] for item in comparisons
                                        if item["cost_ratios"].get(name) is not None])
                   for name in ("tokens", "wall_seconds", "provider_cost", "tool_calls")}
    intervals = {"hardware_objective": clustered_interval(comparisons, lambda item: item["objective_ratio"]),
                 "verified_success": clustered_interval(comparisons, lambda item: item["success_gain"], geometric=False)}
    intervals.update({name: clustered_interval(comparisons, lambda item, n=name: item["cost_ratios"].get(n))
                      for name in cost_ratios})
    if not comparisons or any(item['objective_ratio'] is None for item in comparisons):
        intervals['hardware_objective'] = None
        primary = None
    for name in cost_ratios:
        if any(item["cost_ratios"].get(name) is None for item in comparisons):
            intervals[name] = None  # Missing measurements cannot turn a favorable subset into a release win.
            cost_ratios[name] = None
    wins = []
    if intervals["verified_success"] and intervals["verified_success"]["low"] > 0:
        wins.append("verified_success")
    if intervals["hardware_objective"] and intervals["hardware_objective"]["high"] <= 1 - POLICY["minimum_relative_gain"]:
        wins.append("hardware_objective")
    for name, value in cost_ratios.items():
        if intervals[name] and intervals[name]["high"] <= 1 - POLICY["minimum_relative_gain"]:
            wins.append(name)
    reasons = [reason for item in comparisons for reason in item["reasons"]]
    if not comparisons:
        reasons.append('no paired measurements')
    if require_gain and not wins:
        reasons.append("no heldout improvement in success, hardware objective or execution cost")
    if require_gain and primary_metric is not None and primary_metric not in wins:
        reasons.append(f"no predeclared primary improvement: {primary_metric}")
    return {"passed": not reasons, "reasons": reasons, "improved_dimensions": wins,
            "objective_geomean_ratio": primary, "cost_geomean_ratios": cost_ratios,
            "case_bootstrap_95ci": intervals}
