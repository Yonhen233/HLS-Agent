"""Extract observed implementation and repair methods from immutable run evidence."""
from __future__ import annotations

import difflib
import json
from pathlib import Path
import re

from .experience import applicability, digest, file_digest, receipt_is_current


def extract_methods(state, run_dir, proven):
    """Describe observed actions; a successful run alone never proves causal gain."""
    root = Path(run_dir).resolve()
    task = state.get("task") or {}
    refs = []
    for receipt in (state.get("evidence_receipts") or []) + [(state.get("report") or {}).get("evidence_receipt", {}),
            (state.get("verification") or {}).get("evidence_receipt", {})]:
        assessment = receipt.get("evidence_assessment") or {}
        if receipt_is_current(receipt, root, {"real_csim", "real_csynth", "rtl_cosim"}):
            refs.append({"path": assessment["artifact_path"], "sha256": assessment["sha256"]})
    refs = list({digest(ref): ref for ref in refs}.values())
    source = (state.get("artifacts") or {}).get("hls_cpp")
    code = ""
    if source and root in Path(source).resolve().parents and Path(source).is_file():
        code = Path(source).read_text(encoding="utf-8", errors="replace")
        refs.append({"path": source, "sha256": file_digest(source)})
    methods = []
    backend = (task.get("target") or {}).get("backend")
    if proven and code:
        pragmas = sorted(set(re.findall(r"^\s*#pragma\s+HLS[^\n]*", code, re.M)))
        methods.append({"trigger": {"op_type": task.get("op_type"), "observed_shapes": task.get("input_shape")},
            "scope": applicability(task), "action": {"observed_pragmas": pragmas,
                "loop_count": len(re.findall(r"\bfor\s*\(", code)),
                "instruction": "Reconsider this measured implementation structure for the new tensor dimensions; requested settings are not measured achievements."},
            "outcome": {"latency": (state.get("report") or {}).get("latency"), "interval": (state.get("report") or {}).get("interval")},
            "evidence_refs": refs, "evidence_grade": "verified_observation", "causal_improvement_proven": False})
    independent = (state.get("verification") or {}).get("independent_reference") or {}
    if proven and independent and re.search(r"(?:ap_)?fixed\s*<", str(task.get("dtype", ""))):
        methods.append({"trigger": {"dtype_family": "fixed_point", "verification": "independent_integer_reference"},
            "scope": {"kind": "numerical_contract", "backend": backend},
            "action": {"instruction": "Preserve the CURRENT operator contract's quantization and overflow stages. Inspect intermediate product/accumulator casts, not only the final output cast. Validate against independent integer vectors; do not substitute a floating-point testbench.",
                       "observed_contract": (task.get("candidate_contract") or {}).get("operation")},
            "outcome": {"independent_reference_passed": True, "benefit": "unmeasured"},
            "evidence_refs": [{"path": independent["path"], "sha256": independent["sha256"]}] + refs,
            "evidence_grade": "verified_method", "causal_improvement_proven": False})
    events = []
    trace = root / "trace.jsonl"
    if trace.is_file():
        for line in trace.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    failures = [event for event in events if event.get("event") == "FailureObservationRecorded"]
    if not failures:
        for path in sorted((root / "repair").glob("repair_evidence_*.json")):
            todo_id = path.stem.removeprefix("repair_evidence_")
            original = next((event for event in events if event.get("todo_id") == todo_id
                             and isinstance(event.get("error"), dict) and event["error"].get("error_type")), {})
            failures.append({"error_type": (original.get("error") or {}).get("error_type", "VerificationError"), "tool": "verify_candidate.run",
                "evidence_ref": {"path": str(path), "sha256": file_digest(path)}})
    revisions = [event for event in events if event.get("event") == "CandidateRevisionRecorded"]
    for failure in failures:
        evidence = failure.get("evidence_ref") or {}
        if not evidence.get("path") or not Path(evidence["path"]).is_file() or file_digest(evidence["path"]) != evidence.get("sha256"):
            continue
        diagnostic = json.loads(Path(evidence["path"]).read_text(encoding="utf-8"))
        from ..core.token_budget import TokenBudgetManager
        estimator = TokenBudgetManager()
        observation, used = {}, 0
        for name in ("diagnosis", "repair_hint", "matched_lines"):
            value = diagnostic.get(name)
            if value is not None:
                if isinstance(value, list):
                    packed = []
                    for entry in value:
                        cost = estimator.estimate_tokens(entry)
                        if used + cost <= 600:
                            packed.append(entry)
                            used += cost
                    observation[name] = packed
                    continue
                cost = estimator.estimate_tokens({name: value})
                if used + cost <= 600:
                    observation[name] = value
                    used += cost
        changes = []
        revision_refs = []
        repair_verified = False
        for before, after in zip(revisions, revisions[1:]):
            if before.get("ts", "") <= failure.get("ts", "") <= after.get("ts", ""):
                if any(root not in Path(rev["path"]).resolve().parents or not Path(rev["path"]).is_file()
                       or file_digest(rev["path"]) != rev.get("sha256") for rev in (before, after)):
                    continue
                a, b = (json.loads(Path(rev["path"]).read_text(encoding="utf-8")) for rev in (before, after))
                def implementation(revision):
                    """Exclude model-written testbenches from implementation repair evidence."""
                    values = revision.get("implementation_sources")
                    if values is None:
                        values = {key: value for key, value in revision["sources"].items()
                                  if Path(key).suffix in {".h", ".hpp", ".cpp"} and "testbench" not in key.lower()}
                    return "\n".join(values[key] for key in sorted(values))
                old, new = implementation(a), implementation(b)
                changes = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm=""))
                revision_refs = [{"path": rev["path"], "sha256": rev["sha256"]} for rev in (before, after)]
                final_sources = b.get("implementation_sources") or {name: value for name, value in b["sources"].items()
                    if Path(name).suffix in {".h", ".hpp", ".cpp"} and "testbench" not in name.lower()}
                repair_verified = bool(proven and after is revisions[-1] and final_sources and all(
                    root in (root / name).resolve().parents and (root / name).is_file()
                    and (root / name).read_text(encoding="utf-8") == value for name, value in final_sources.items()))
                break
        if changes:
            methods.append({"trigger": {"error_type": failure.get("error_type"), "tool": failure.get("tool")},
                # The concrete code patch stays inside the original operator scope.
                "scope": {"kind": "repair", **applicability(task), "error_type": failure.get("error_type")}, "action": {"observed_patch": "\n".join(changes),
                    "instruction": ("Inspect the linked failure evidence and observed patch. Revalidate on current inputs; causal benefit is unproven." if repair_verified else "No independent verification is bound to THIS revision. Investigate it as a counterexample or unresolved observation; do not repeat it as an approved fix.")},
                "outcome": {"subsequently_verified": repair_verified, "benefit": "unmeasured"},
                "evidence_refs": [evidence] + revision_refs + (refs if repair_verified else []),
                "evidence_grade": "verified_method" if repair_verified else "failure_observation",
                "causal_improvement_proven": False})
        generation = str(failure.get("tool", "")).startswith("llm.")
        methods.append({"trigger": {"error_type": failure.get("error_type"), "tool": failure.get("tool")},
            "scope": {"kind": "diagnostic", "backend": backend, "error_type": failure.get("error_type"),
                      "tool_kind": "candidate_generation" if generation else "candidate_verification"},
            "action": {"observed_diagnosis": observation.get("diagnosis"), "observed_repair_hint": observation.get("repair_hint"), "instruction": (
                "Read the linked generation error and the violated schema, file contract or sandbox rule. Regenerate complete candidate files meeting the CURRENT contract; do not treat partial source or a model declaration as a verified result. Validate the new sources independently."
                if generation else
                "After this verification-stage failure, read the linked structured diagnostic before changing code. Distinguish an independent-reference mismatch from C++ compilation or synthesis failure. Preserve the current operator contract and validate the revised sources again; a synthesis report alone does not prove functional correctness.")},
            "observation": observation,
            "outcome": {"source_run_verified": proven, "repair_causality": "unknown"},
            # A later successful run proves neither this diagnosis nor its hint.
            # Keep it available for corrective recall, outside verified proposals.
            "evidence_refs": [evidence], "evidence_grade": "failure_observation",
            "causal_improvement_proven": False})
    for method in methods:
        method["method_id"] = digest({"scope": method["scope"], "action": method["action"]})
    return methods
