"""Retain a measured permanent revision independently of the live exploration branch."""

import json
from .errors import AgentRuntimeError, build_error
from .project_requirements import finite_bound
from .durable_process import file_hash
from .project_workspace import save_json


def measured_candidate(workspace, revision, stages):
    """Score only verified stage receipts under the immutable project contract."""
    workspace.snapshot_hashes(revision)
    target = workspace.root / "revisions" / revision
    checks = {}
    refs = {}
    for stage in stages:
        proof = workspace._proof(target, stage)
        if proof.get("revision") != revision or proof.get("stage") != stage:
            raise ValueError("Retained candidate check is missing or has changed")
        checks[stage] = proof
        refs[stage] = file_hash(target / (stage + ".json"))
    sim = checks.get("csim", {})
    synthesis = checks.get("csynth", {})
    candidate = {"revision": revision, "source_dir": str(target / "src"), "receipts": refs}
    if workspace.git:
        candidate["source_control"] = workspace.source_identity(revision)
    if sim.get("passed") is not True:
        feedback = sim.get("diagnostic_feedback") or {}
        count, cases = feedback.get("mismatch_count"), feedback.get("test_cases")
        if (
            sim.get("failure_class") != "design_failed"
            or type(count) != int
            or count < 0
            or type(cases) != int
            or cases <= 0
        ):
            return None
        return {**candidate, "quality": "functional_fail", "mismatch_elements": count, "test_cases": cases}
    if not synthesis.get("passed"):
        return {**candidate, "quality": "functional_pass"}
    metrics = synthesis.get("metrics", {})
    limits = workspace.contract["limits"]
    if not all(finite_bound(metrics.get(key)) for key in limits):
        return {**candidate, "quality": "functional_pass"}
    excess = {key: max(0, metrics[key] - bound) for key, bound in limits.items()}
    covered = (synthesis.get("requirement_coverage") or {}).get("passed", not any(excess.values()))
    return {
        **candidate,
        "quality": "constraints_met" if covered and not any(excess.values()) else "synthesized",
        "limit_excess": excess,
        "metrics": {key: metrics[key] for key in limits},
    }


def preferable(new, old):
    """Protect function first. Keep ties and incomparable hardware trade-offs on the current incumbent."""
    if not old:
        return True
    levels = ("functional_fail", "functional_pass", "synthesized", "constraints_met")
    if new["quality"] != old["quality"]:
        return levels.index(new["quality"]) > levels.index(old["quality"])
    if new["quality"] == "functional_fail":
        return new["test_cases"] == old["test_cases"] and new["mismatch_elements"] < old["mismatch_elements"]
    key = "limit_excess" if new["quality"] == "synthesized" else "metrics"
    a, b = new.get(key, {}), old.get(key, {})
    return a.keys() == b.keys() and all(a[k] <= b[k] for k in a) and any(a[k] < b[k] for k in a)


def retained_candidate(workspace):
    """Re-derive the saved comparison from its pinned source and receipts before any delivery or checkout."""
    path = workspace.root / "retained_candidate.json"
    if not path.exists():
        return None
    saved = json.loads(path.read_bytes())
    if not isinstance(saved, dict) or not isinstance(saved.get("receipts"), dict) or "revision" not in saved:
        raise ValueError("Malformed retained candidate record")
    stages = saved["receipts"]
    if "csim" not in stages or set(stages) - {"csim", "csynth"}:
        raise ValueError("Invalid retained stage identity")
    measured = measured_candidate(workspace, saved["revision"], stages)
    if measured != saved:
        raise ValueError("Retained candidate differs from its pinned measurement")
    return saved


def retain_check(workspace, result):
    """Checkpoint every eligible ordinary check, before the next patch can change the working tree."""
    if type(result.get("passed")) is not bool:
        return
    with workspace.lock:
        if workspace.git and workspace.git.state["branches"][workspace.git.active]["kind"] == "diagnostic":
            return
        old = retained_candidate(workspace)
        revision = result["revision"]
        stages = ["csim"] if result["stage"] == "csim" else ["csim", "csynth"]
        if workspace.git:
            previous = candidate_catalog(workspace).get(revision)
            if previous:
                stages = sorted(set(stages) | set(previous["receipts"]))
        new = measured_candidate(workspace, revision, stages)
        if new:
            if workspace.git:
                catalog = candidate_catalog(workspace)
                catalog[revision] = new
                save_json(workspace.root / "candidate_catalog.json", catalog)
                workspace.git.set_ref("refs/candidates/permanent/" + revision, new["source_control"]["commit"])
            if preferable(new, old):
                save_json(workspace.root / "retained_candidate.json", new)
            if workspace.git:
                update_candidate_refs(workspace)


def pinned_stage(workspace, revision, stage):
    """Validate retained evidence before using or overwriting its revision directory."""
    try:
        saved = retained_candidate(workspace)
        if saved and saved["revision"] == revision and stage in saved["receipts"]:
            return {**workspace._proof(workspace.root / "revisions" / revision, stage), "reused": True}
    except (ValueError, OSError) as error:
        raise AgentRuntimeError(
            build_error("ProjectEvidenceIntegrityError", str(error), recoverable=False, source="project.check")
        ) from error


def candidate_catalog(workspace):
    """Permanent candidates only; every score is re-derived from its source and receipts."""
    path = workspace.root / "candidate_catalog.json"
    if not path.exists():
        return {}
    saved = json.loads(path.read_bytes())
    for revision, candidate in saved.items():
        if revision != candidate["revision"] or measured_candidate(workspace, revision, candidate["receipts"]) != candidate:
            raise ValueError("Candidate catalog differs from its pinned measurement")
    return saved


def frontier(workspace):
    """Keep hardware trade-offs, including different paths to feasibility."""
    measured = candidate_catalog(workspace)
    rows = list(measured.values())
    hardware = [r for r in rows if r["quality"] in {"synthesized", "constraints_met"}]
    return [row for row in hardware if not any(
        other is not row and other["metrics"].keys() == row["metrics"].keys()
        and all(other["metrics"][k] <= row["metrics"][k] for k in row["metrics"])
        and any(other["metrics"][k] < row["metrics"][k] for k in row["metrics"])
        for other in hardware)]


def update_candidate_refs(workspace):
    """Refs aid source retention; Runtime evidence remains the authority for selection."""
    rows = list(candidate_catalog(workspace).values())
    best = retained_candidate(workspace)
    if best:
        workspace.git.set_ref("refs/candidates/retained", best["source_control"]["commit"])
    for name, eligible in (
        ("best_functional", [r for r in rows if r["quality"] != "functional_fail"]),
        ("best_feasible", [r for r in rows if r["quality"] == "constraints_met"]),
    ):
        if eligible:
            chosen = eligible[0]
            for row in eligible[1:]:
                if preferable(row, chosen):
                    chosen = row
            workspace.git.set_ref("refs/candidates/" + name, chosen["source_control"]["commit"])
    # Historical frontier refs deliberately remain reachable after domination.
    for row in frontier(workspace):
        workspace.git.set_ref("refs/candidates/frontier/" + row["revision"], row["source_control"]["commit"])


def candidate_view(workspace):
    """Bounded planner projection; the complete evidence catalog stays on disk."""
    rows = list(candidate_catalog(workspace).values())
    pareto = {row["revision"] for row in frontier(workspace)}
    return {"count": len(rows), "frontier_count": len(pareto),
            "recent": [{k: v for k, v in r.items() if k not in {"source_dir", "receipts"}}
                       for r in rows[-8:]],
            "frontier": [{k: v for k, v in r.items() if k not in {"source_dir", "receipts"}}
                         for r in rows if r["revision"] in pareto][-8:]}
