"""tools layer implementation for parameter_advisor.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..core.design_objectives import normalize_objective_mode


def _tokens(text: str) -> set[str]:
    """Implement the internal _tokens helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        text: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    return {token.lower() for token in re.findall(r"[A-Za-z0-9_]+", text or "") if len(token) >= 3}


def _verified(value: dict[str, Any]) -> bool:
    """Implement the internal _verified helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        value: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    verification = value.get("verification") or {}
    if not isinstance(verification, dict):
        return False
    mode = verification.get("mode")
    if verification.get("passed") is True and mode in {"golden_testbench", "hls4ml_reference_compare", "reference_compare"}:
        return True
    comparison = verification.get("comparison") if isinstance(verification.get("comparison"), dict) else {}
    return verification.get("passed") is True and comparison.get("passed") is True


def _load_value(item: dict[str, Any]) -> dict[str, Any]:
    """Implement the internal _load_value helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        item: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    raw = item.get("value_json") or "{}"
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _timing_is_usable(value: dict[str, Any]) -> bool:
    """Implement the internal _timing_is_usable helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        value: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    report = value.get("report") if isinstance(value.get("report"), dict) else value
    timing = report.get("timing") if isinstance(report, dict) else {}
    return not (isinstance(timing, dict) and timing.get("met") is False)


def _looks_like_sample_fixture(value: dict[str, Any]) -> bool:
    """Guard ParameterAdvisor against mock/sample Vivado reports promoted during demo runs."""
    report = value.get("report") if isinstance(value.get("report"), dict) else value
    if not isinstance(report, dict):
        return False
    resources = report.get("resources") if isinstance(report.get("resources"), dict) else {}
    latency = report.get("latency") if isinstance(report.get("latency"), dict) else {}
    timing = report.get("timing") if isinstance(report.get("timing"), dict) else {}
    sample_resources = resources == {"bram": 0, "dsp": 32, "ff": 2100, "lut": 3500}
    sample_latency = latency.get("min_cycles") == 45 and latency.get("max_cycles") == 45
    sample_timing = float(timing.get("estimated_ns", -1)) == 4.3
    verification = value.get("verification") if isinstance(value.get("verification"), dict) else {}
    model_task = (value.get("task") or {}).get("task_type") == "model"
    return bool(model_task and sample_resources and sample_latency and sample_timing and verification.get("mode") == "golden_testbench")


def _task_signature(task: dict[str, Any]) -> set[str]:
    """Implement the internal _task_signature helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        task: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    shape_text = " ".join(str(item) for item in (task.get("input_shape") or task.get("output_shape") or []))
    return _tokens(
        " ".join(
            str(task.get(key, ""))
            for key in ["name", "op_type", "task_type", "frontend", "objective", "layout"]
        )
        + " "
        + shape_text
    )


def _task_family(task: dict[str, Any]) -> str | None:
    """Implement the internal _task_family helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        task: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    text = " ".join(str(task.get(key, "")) for key in ["name", "op_type", "frontend"]).lower()
    if "resnet" in text or "residual" in text:
        return "residual"
    if "qonnx" in text or "qkeras" in text:
        return "quantized_cnn"
    if "vgg" in text or "cifar" in text:
        return "cnn"
    if "cnn" in text or "conv" in text:
        return "cnn"
    if "mlp" in text or "dense" in text:
        return "mlp"
    if "matmul" in text:
        return "matmul"
    if "relu" in text:
        return "relu"
    if "add" in text:
        return "add"
    return None


def _model_input_profile(task: dict[str, Any]) -> tuple[int, int, int] | None:
    """Return (channels, height, width) for static image models when available."""

    if task.get("task_type") != "model":
        return None
    raw_shape = task.get("input_shape")
    if not isinstance(raw_shape, list) or len(raw_shape) != 3:
        return None
    try:
        shape = [int(value) for value in raw_shape]
    except (TypeError, ValueError):
        return None
    layout = str(task.get("layout") or "").upper()
    if layout == "NCHW":
        channels, height, width = shape
    else:
        height, width, channels = shape
    if min(channels, height, width) < 1:
        return None
    return channels, height, width


def _model_compatibility(task: dict[str, Any], candidate_task: dict[str, Any]) -> tuple[bool, float, str]:
    """Keep automatic parameter reuse inside a proven model/input envelope."""

    if task.get("task_type") != "model" or candidate_task.get("task_type") != "model":
        return True, 0.0, "not a pair of model tasks"
    name = str(task.get("name") or "").lower()
    candidate_name = str(candidate_task.get("name") or "").lower()
    if name and name == candidate_name:
        return True, 3.0, "exact model name match"

    profile = _model_input_profile(task)
    candidate_profile = _model_input_profile(candidate_task)
    if not profile or not candidate_profile:
        return False, 0.0, "model names differ and at least one static input profile is unavailable"
    channels, height, width = profile
    candidate_channels, candidate_height, candidate_width = candidate_profile
    if channels != candidate_channels:
        return False, 0.0, "image channel counts differ"
    if height != candidate_height or width != candidate_width:
        return False, 0.0, "image spatial dimensions differ"

    family = _task_family(task)
    candidate_family = _task_family(candidate_task)
    if family and candidate_family and family == candidate_family:
        return True, 1.5, "same vision family and exact input profile"
    return False, 0.0, "model family differs despite matching input profile"


def _objective(task: dict[str, Any]) -> str:
    """Implement the internal _objective helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        task: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    optimization = task.get("optimization") if isinstance(task.get("optimization"), dict) else {}
    return normalize_objective_mode(task.get("objective") or optimization.get("objective") or "balanced", default="balanced")


def _params_from_task(task: dict[str, Any]) -> dict[str, Any]:
    """Implement the internal _params_from_task helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        task: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    hls4ml = task.get("hls4ml") or {}
    target = task.get("target") or {}
    optimization = task.get("optimization") or {}
    return {
        "precision": hls4ml.get("precision") or task.get("dtype"),
        "reuse_factor": hls4ml.get("reuse_factor") or optimization.get("reuse_factor"),
        "strategy": hls4ml.get("strategy"),
        "clock_period": target.get("clock_period"),
        "pipeline_ii": optimization.get("pipeline_ii"),
    }


def _updates_from_params(params: dict[str, Any]) -> dict[str, Any]:
    """Implement the internal _updates_from_params helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        params: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    updates = {"hls4ml": {}, "target": {}, "optimization": {}}
    if params.get("precision") is not None:
        updates["hls4ml"]["precision"] = params["precision"]
    if params.get("reuse_factor") is not None:
        updates["hls4ml"]["reuse_factor"] = params["reuse_factor"]
        updates["optimization"]["reuse_factor"] = params["reuse_factor"]
    if params.get("strategy") is not None:
        updates["hls4ml"]["strategy"] = params["strategy"]
    if params.get("clock_period") is not None:
        updates["target"]["clock_period"] = params["clock_period"]
    if params.get("pipeline_ii") is not None:
        updates["optimization"]["pipeline_ii"] = params["pipeline_ii"]
    return {key: value for key, value in updates.items() if value}


def _resource_cost(report: dict[str, Any], objective: str) -> float:
    """Implement the internal _resource_cost helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        report: Value supplied by the caller and validated by the surrounding schema.
        objective: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    resources = report.get("resources") if isinstance(report.get("resources"), dict) else {}
    latency = report.get("latency") if isinstance(report.get("latency"), dict) else {}
    interval = report.get("interval") if isinstance(report.get("interval"), dict) else {}
    lut = float(resources.get("lut") if resources.get("lut") is not None else 1_000_000)
    ff = float(resources.get("ff") if resources.get("ff") is not None else 1_000_000)
    dsp = float(resources.get("dsp") if resources.get("dsp") is not None else 10_000)
    bram = float(resources.get("bram") if resources.get("bram") is not None else 10_000)
    latency_cycles = float(latency.get("max_cycles") if latency.get("max_cycles") is not None else 1_000_000)
    ii_cycles = float(interval.get("max_ii") if interval.get("max_ii") is not None else latency_cycles)
    # Weighted cost keeps units comparable enough for ranking verified profiles.
    cost = lut + 0.1 * ff + 100.0 * dsp + 50.0 * bram
    if objective == "latency":
        return latency_cycles + 0.10 * ii_cycles + 0.02 * cost
    if objective == "throughput":
        return ii_cycles + 0.20 * latency_cycles + 0.02 * cost
    if objective == "performance":
        return 0.45 * latency_cycles + 0.45 * ii_cycles + 0.03 * cost
    if objective == "balanced":
        return cost + 0.35 * latency_cycles + 0.35 * ii_cycles
    if objective == "standard":
        return 0.8 * cost + 0.2 * latency_cycles
    return cost


def _recommendation_rows(params: dict[str, Any], reason: str, source: str) -> list[dict[str, Any]]:
    """Implement the internal _recommendation_rows helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        params: Value supplied by the caller and validated by the surrounding schema.
        reason: Value supplied by the caller and validated by the surrounding schema.
        source: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    rows: list[dict[str, Any]] = []
    for key, value in params.items():
        if value is not None:
            rows.append(
                {
                    "parameter": key,
                    "recommended_value": value,
                    "source": source,
                    "reason": reason,
                }
            )
    return rows


def _heuristic_params(task: dict[str, Any]) -> dict[str, Any]:
    """Implement the internal _heuristic_params helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        task: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    family = _task_family(task)
    if family == "mlp":
        return {"precision": "fixed<12,6>", "reuse_factor": 1024, "strategy": "Resource", "clock_period": 10}
    if family == "quantized_cnn":
        return {"precision": "fixed<8,3>", "reuse_factor": 32, "strategy": "Resource", "clock_period": 10}
    if family == "cnn":
        return {"precision": "fixed<10,4>", "reuse_factor": 64, "strategy": "Resource", "clock_period": 10}
    if family == "matmul":
        return {"precision": task.get("dtype") or "ap_fixed<12,4>", "reuse_factor": 8, "clock_period": 10, "pipeline_ii": 2}
    if family in {"add", "relu"}:
        return {"precision": task.get("dtype") or "ap_fixed<16,6>", "reuse_factor": 1, "clock_period": 5, "pipeline_ii": 1}
    return {}


def _activation_calibration_params(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Turn a saved software activation calibration into a conservative HLS precision hint."""

    hls4ml = task.get("hls4ml") if isinstance(task.get("hls4ml"), dict) else {}
    calibration_path = (
        task.get("activation_ranges_path")
        or hls4ml.get("activation_ranges_path")
        or hls4ml.get("calibration_path")
    )
    if not calibration_path:
        return {}, None
    path = Path(str(calibration_path))
    if not path.exists():
        return {}, {"status": "missing", "path": str(path)}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        ranges = payload.get("ranges") if isinstance(payload, dict) else None
        if not isinstance(ranges, dict):
            return {}, {"status": "invalid", "path": str(path), "reason": "No ranges object was found."}
        integer_bits = max(
            int(item.get("suggested_integer_bits", 0))
            for item in ranges.values()
            if isinstance(item, dict)
        )
        if integer_bits < 2:
            return {}, {"status": "invalid", "path": str(path), "reason": "No positive integer-bit recommendations."}
        # Keep ten fractional bits for a first verified conversion. A later
        # resource pass may reduce it only after CSim proves classification is
        # preserved. The cap keeps Vivado HLS 2018.3 simulation practical.
        total_bits = min(24, max(16, integer_bits + 10))
        return (
            {"precision": f"fixed<{total_bits},{integer_bits}>"},
            {
                "status": "success",
                "path": str(path),
                "max_integer_bits": integer_bits,
                "recommended_precision": f"fixed<{total_bits},{integer_bits}>",
                "calibration_samples": payload.get("calibration_samples"),
            },
        )
    except Exception as exc:
        return {}, {"status": "error", "path": str(path), "reason": str(exc)}


def _rag_hints_for_task(task: dict[str, Any], context: dict[str, Any]) -> list[dict[str, Any]]:
    """Implement the internal _rag_hints_for_task helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        task: Value supplied by the caller and validated by the surrounding schema.
        context: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    if "memory_context" in context:
        from ..memory.context import project
        return [project(item) for item in context["memory_context"]]
    rag_memory = context.get("rag_memory")
    if rag_memory is None:
        return []
    query = f"{task.get('name')} {_task_family(task) or ''} precision reuse_factor clock verified parameter"
    metadata_filter = {
        "task_type": task.get("task_type"),
        "objective": _objective(task),
    }
    if task.get("task_type") == "operator" and task.get("op_type"):
        metadata_filter["op_type"] = task.get("op_type")
    try:
        return rag_memory.retrieve(query, top_k=3, domain="parameter", metadata_filter=metadata_filter)
    except TypeError:
        return rag_memory.retrieve(query, top_k=3)


def recommend_parameters(arguments: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Execute recommend_parameters at the parameter_advisor boundary.

    This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

    Args:
        arguments: Value supplied by the caller and validated by the surrounding schema.
        context: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    state = arguments.get("state") or {}
    task = state.get("task") or arguments.get("task") or {}
    current_run_id = state.get("run_id")
    repository = context.get("repository")
    current_params = _params_from_task(task)
    rag_hints = _rag_hints_for_task(task, context)
    if repository is None:
        return {
            "status": "no_repository",
            "mode": "unavailable",
            "recommendations": [],
            "reason": "ParameterAdvisor requires the metadata repository in tool context.",
        }

    task_tokens = _task_signature(task)
    objective = _objective(task)
    calibration_params, calibration_evidence = _activation_calibration_params(task)
    candidates: list[dict[str, Any]] = []
    for item in repository.list_memory_items(["parameter_experience", "verified_implementation", "optimization", "implementation"]):
        if current_run_id and item.get("source_run_id") == current_run_id:
            continue
        value = _load_value(item)
        if not _verified(value):
            continue
        if not _timing_is_usable(value):
            continue
        if _looks_like_sample_fixture(value):
            continue
        candidate_task = value.get("task") or {}
        if task.get("task_type") == "operator":
            # A useful cross-task process lesson does not authorize copying a
            # different numeric format, device or clock into missing fields.
            if candidate_task.get("op_type") != task.get("op_type") or candidate_task.get("dtype") != task.get("dtype"):
                continue
            if any((task.get("target") or {}).get(key) != (candidate_task.get("target") or {}).get(key)
                   for key in ("part", "clock_period", "backend") if (task.get("target") or {}).get(key) is not None):
                continue
        candidate_tokens = _task_signature(candidate_task)
        overlap = len(task_tokens.intersection(candidate_tokens))
        task_family = _task_family(task)
        candidate_family = _task_family(candidate_task)
        same_family = task_family and task_family == candidate_family
        if task_family and candidate_family and task_family != candidate_family:
            continue
        if task_tokens and candidate_tokens and overlap == 0:
            continue
        compatible, compatibility_score, compatibility_reason = _model_compatibility(task, candidate_task)
        if not compatible:
            continue
        report = value.get("report") if isinstance(value.get("report"), dict) else value
        params = _params_from_task(candidate_task)
        if not any(value is not None for value in params.values()):
            continue
        candidates.append(
            {
                "memory_id": item.get("id"),
                "source_run_id": item.get("source_run_id"),
                "score": (
                    overlap
                    + (2.0 if same_family else 0.0)
                    + compatibility_score
                    + float(item.get("importance") or 1) * 0.1
                ),
                "resource_cost": _resource_cost(report, objective),
                "params": params,
                "report": report,
                "verification": value.get("verification"),
                "task_family": candidate_family,
                "compatibility_reason": compatibility_reason,
            }
        )
    candidates.sort(key=lambda item: (-item["score"], item["resource_cost"]))
    if candidates:
        best = candidates[0]
        reason = f"Matched verified run {best.get('source_run_id')} with functional verification passed."
        recommendations = _recommendation_rows(best["params"], reason, "verified_history")
        return {
            "status": "success",
            "mode": "verified_history",
            "confidence": 0.9,
            "source_count": len(candidates),
            "recommendations": recommendations,
            "recommended_updates": _updates_from_params(best["params"]),
            "matched_history": candidates[:5],
            "rag_hints": rag_hints,
            "calibration_evidence": calibration_evidence,
        }

    if calibration_params:
        heuristic = _heuristic_params(task)
        params = {**heuristic, **calibration_params}
        reason = (
            "No compatible verified profile matched. Precision is derived from the saved "
            "software activation calibration; it is a conversion baseline, not a resource optimum."
        )
        return {
            "status": "success",
            "mode": "activation_calibration",
            "confidence": 0.72,
            "source_count": 0,
            "recommendations": _recommendation_rows(params, reason, "activation_calibration"),
            "recommended_updates": _updates_from_params(params),
            "rag_hints": rag_hints,
            "calibration_evidence": calibration_evidence,
            "reason": reason,
        }

    heuristic = _heuristic_params(task)
    if heuristic:
        reason = "No verified history matched; use a conservative task-family heuristic as bootstrap, not as verified evidence."
        return {
            "status": "heuristic_available",
            "mode": "heuristic_bootstrap",
            "confidence": 0.45,
            "source_count": 0,
            "recommendations": _recommendation_rows({**current_params, **heuristic}, reason, "heuristic"),
            "recommended_updates": _updates_from_params({**current_params, **heuristic}),
            "rag_hints": rag_hints,
            "calibration_evidence": calibration_evidence,
            "reason": reason,
        }

    bootstrap = _recommendation_rows(
        current_params,
        "No verified history exists yet; keep current task setting until a verified run is promoted.",
        "current_task",
    )
    return {
        "status": "no_verified_history",
        "mode": "bootstrap",
        "confidence": 0.25,
        "source_count": 0,
        "recommendations": bootstrap,
        "recommended_updates": _updates_from_params(current_params),
        "rag_hints": rag_hints,
        "calibration_evidence": calibration_evidence,
        "reason": "No functionally verified parameter history matched the current task.",
    }
