"""Evidence-linked experience cards; observations never imply a causal win."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..core.memory_hygiene import sanitize_memory_payload
from ..main_agent.status import is_functionally_verified


def digest(value):
    """Hash structured content with deterministic field ordering."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def file_digest(path):
    """Stream a file into SHA-256 without loading the whole artifact."""
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def task_fingerprint(task):
    """Identify equivalent tasks independently of names and evaluation labels."""
    if task.get("task_type") == "operator":
        from ..schemas.operator_schema import normalize_operator_task
        task = normalize_operator_task(task)
        from ..core.independent_oracle import SUPPORTED, reference_problem
        if task.get("op_type") in SUPPORTED:
            return digest(reference_problem(task))
    # Cosmetic names and evaluation grouping cannot create independent examples.
    return digest({k: v for k, v in task.items() if k not in {"name", "description", "family", "evaluation_family"}})


def applicability(task):
    """Extract operator, target, precision and objective conditions for safe recall."""
    scope = {key: task[key] for key in ("task_type", "op_type", "frontend", "target_part", "part", "dtype", "precision", "clock_period") if key in task}
    if isinstance(task.get("target"), dict):
        scope["target"] = {key: task["target"][key] for key in ("part", "clock_period", "backend") if key in task["target"]}
    scope["objective"] = (task.get("optimization") or {}).get("objective", task.get("objective", "latency"))
    return scope


def receipt_is_current(receipt, run_dir, allowed):
    """Check real evidence class, current-run containment and artifact integrity."""
    if not isinstance(receipt, dict) or receipt.get("valid") is not True or receipt.get("mock_evidence") is True:
        return False
    if receipt.get("evidence_class") not in allowed:
        return False
    evidence = receipt.get("evidence_assessment") or {}
    if evidence.get("valid") is not True:
        return False
    path = Path(evidence.get("artifact_path") or "").resolve()
    root = Path(run_dir).resolve()
    return (root in path.parents and path.is_file() and bool(evidence.get("sha256"))
            and file_digest(path) == evidence["sha256"])


def verified_state(state, run_dir):
    """Recheck real functional/synthesis receipts and their artifact hashes."""
    from ..core.independent_oracle import reference_required, reference_is_current
    if reference_required(state) and not reference_is_current(state, run_dir):
        return False
    report = state.get("report") or {}
    verification = state.get("verification") or {}
    receipts = list(state.get("evidence_receipts") or []) + [verification.get("evidence_receipt", {})]
    functional = any((str(r.get("tool_name", "")).startswith(("verify.", "verify_candidate.")) or r.get("tool_name") == "vivado.run_csim")
                     and receipt_is_current(r, run_dir, {"real_csim", "real_csynth", "rtl_cosim"}) for r in receipts)
    return (is_functionally_verified(verification) and functional
            and report.get("status") == "success"
            and receipt_is_current(report.get("evidence_receipt"), run_dir, {"real_csynth"}))


def build_experience_card(state, run_dir):
    """Extract bounded Trace observations without turning correlation into causality."""
    run_dir = Path(run_dir).resolve()
    task = state.get("task") or {}
    trace = run_dir / "trace.jsonl"
    decisions = []
    failures = set()
    if trace.is_file():
        with trace.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if event.get("event") == "DecisionRecorded":
                    decisions.append({k: event.get(k) for k in ("source_event", "todo_id", "decision", "status")})
                error = event.get("error") or {}
                kind = event.get("error_type") or (error.get("error_type") if isinstance(error, dict) else None)
                if kind and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", str(kind)):
                    failures.add(str(kind))
    proven = verified_state(state, run_dir)
    from .methods import extract_methods
    methods = extract_methods(state, run_dir, proven)
    value = {
        "schema_version": 1, "task_fingerprint": task_fingerprint(task),
        "family": task.get("evaluation_family") or task_fingerprint(task),
        "applicability": applicability(task), "task": task,
        "observed_shapes": {key: task[key] for key in ("input_shape", "output_shape", "weight_shape") if key in task},
        "selected_path": state.get("selected_path"), "report": state.get("report") or {},
        "verification": state.get("verification") or {}, "verified": proven,
        "evidence_receipts": [r for r in state.get("evidence_receipts", [])
                              if r.get("tool_name") in {"verify_candidate.run", "verify.run_csim", "vivado.run_csim", "verify.compare_reference"}],
        "observation_type": "verified_outcome" if proven else "unverified_observation",
        "causal_improvement_proven": False,
        "decisions": list(decisions), "failure_signatures": sorted(failures),
        "methods": methods,
        "provenance": {"run_dir": str(run_dir), "trace_path": str(trace),
                       "trace_sha256": file_digest(trace) if trace.is_file() else None},
    }
    value = sanitize_memory_payload(value)
    return {"kind": "experience_card", "key": f"experience.{state['run_id']}",
            "summary": f"{task.get('op_type', task.get('task_type'))}: {value['observation_type']}; input_shape={task.get('input_shape')}; path={state.get('selected_path')}; applicability={applicability(task)}; failures={sorted(failures)}",
            "value": value, "confidence": .95 if proven else .25, "domain": "experience"}
