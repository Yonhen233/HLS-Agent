"""Prepare public interfaces and independent oracles without exposing solutions.

This deliberately supports the benchmark's plain C++ top-level declarations,
not arbitrary C++ parsing. Unsupported declarations fail during preparation,
before model evaluation. Reference bodies are used only by a separate trusted
toolchain calibration, never by ``prepare_suite`` or the candidate tools.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess

from dl_op_to_hls.core.durable_process import file_hash


UPSTREAM_COMMIT = "7fac5b356b0383e9463995e2c6b13a5fee27a62d"
CASES = tuple(f"Prob{i}" for i in range(151, 171))
# Frozen by task coverage before reference or model results, not by pass rate.
DEV_CASES = ("Prob151", "Prob152", "Prob153", "Prob154", "Prob160", "Prob167")
TEST_CASES = tuple(case for case in CASES if case not in DEV_CASES)
PART = "xc7a200tffv1156-1"
CLOCK_NS = 10.0
# Confirmed by the installed tool's AvailableResources report (2022.2).
DEVICE_RESOURCES = {"bram_18k": 730, "dsp": 740, "ff": 269200, "lut": 134600}
DEVICE_LIMITS = {**{k: math.floor(v * .8) for k, v in DEVICE_RESOURCES.items()},
                 "estimated_clock_ns": CLOCK_NS}
SEED = 20261028


def code_mask(text):
    """Mask comments/quoted literals while retaining positions and newlines."""
    pattern = r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
    return re.sub(pattern, lambda m: re.sub(r"[^\n]", " ", m.group()), text)


def public_interface(testbench):
    mask = code_mask(testbench)
    prototypes = list(re.finditer(r"\bvoid\s+TopModule\s*\([^;{}]*\)\s*;", mask))
    if len(prototypes) != 1:
        raise ValueError("Expected one plain void TopModule prototype")
    prototype = prototypes[0]
    signature = " ".join(testbench[prototype.start():prototype.end()].split())
    prefix = mask[:prototype.start()]
    declarations = {}
    # Only constant/type declarations needed by the public signature are copied.
    patterns = (
        (r"(?m)^\s*#define\s+([A-Za-z_]\w*)[ \t]+([^\n\\]+)$", 1),
        (r"\b(?:constexpr|const)\s+(?:unsigned\s+)?(?:int|long|short|size_t)\s+([A-Za-z_]\w*)\s*=\s*[^;{}]+;", 1),
        (r"\btypedef\s+[A-Za-z_][\w :<>]*\s+([A-Za-z_]\w*)\s*;", 1),
        (r"\busing\s+([A-Za-z_]\w*)\s*=\s*[A-Za-z_][\w :<>]*;", 1),
    )
    for pattern, group in patterns:
        for match in re.finditer(pattern, prefix):
            name = match.group(group)
            if name in declarations:
                raise ValueError(f"Ambiguous interface declaration: {name}")
            content = prefix[match.start():match.end()].strip()
            if any(c in content for c in "{}()"):
                raise ValueError("Interface constants must be plain expressions")
            declarations[name] = (match.start(), content)
    needed = set(re.findall(r"\b[A-Za-z_]\w*\b", signature))
    selected = set()
    while True:
        more = (needed & declarations.keys()) - selected
        if not more:
            break
        for name in more:
            needed.update(re.findall(r"\b[A-Za-z_]\w*\b", declarations[name][1]))
        selected.update(more)
    includes = []
    for token, header in (("ap_fixed", "ap_fixed.h"), ("ap_ufixed", "ap_fixed.h"),
                          ("ap_int", "ap_int.h"), ("ap_uint", "ap_int.h"),
                          ("complex", "complex"), ("size_t", "cstddef")):
        if token in needed and header not in includes:
            includes.append(header)
    if any(re.fullmatch(r"u?int\d+_t", name) for name in needed):
        includes.append("cstdint")
    lines = ["#pragma once", *[f"#include <{name}>" for name in includes],
             *[declarations[name][1] for name in sorted(selected, key=lambda n: declarations[n][0])], signature]
    header = "\n".join(lines) + "\n"
    source = '#include "top.h"\n' + signature[:-1] + " {\n#error HARNESS_IMPLEMENTATION_REQUIRED\n}\n"
    return header, source


def _closing_paren(mask, start):
    depth = 0
    for index in range(start, len(mask)):
        if mask[index] == "(":
            depth += 1
        elif mask[index] == ")":
            depth -= 1
            if not depth:
                return index
    raise ValueError("Unbalanced testbench call")


def adapt_oracle(testbench, *, seed=SEED):
    """Fix randomness and reject NaNs that defeat ordinary fabs > epsilon checks."""
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("Seed must be a uint32")
    mask = code_mask(testbench)
    replacements = []
    seed_calls = list(re.finditer(r"\b(?:std::)?srand\s*\(", mask))
    for match in seed_calls:
        start = mask.index("(", match.start())
        end = _closing_paren(mask, start)
        replacements.append((start + 1, end, f"{seed}u"))
    main = list(re.finditer(r"\bint\s+main\s*\([^{}]*\)\s*\{", mask))
    if len(main) != 1:
        raise ValueError("Expected one testbench main")
    # Also seed sources that relied on the C library's implicit initial seed.
    replacements.append((main[0].end(), main[0].end(), f"\n    std::srand({seed}u);\n"))
    abs_calls = list(re.finditer(r"\b(?:std::)?fabs(?=\s*\()", mask))
    for match in abs_calls:
        replacements.append((match.start(), match.end(), "harness_finite_abs"))
    for start, end, content in sorted(replacements, reverse=True):
        testbench = testbench[:start] + content + testbench[end:]
    helper = "#include <cstdlib>\n"
    if abs_calls:
        helper += """#include <cmath>
#include <cstdio>
static double harness_finite_abs(double value) {
    if (!std::isfinite(value)) {
        std::fputs("Test Failed: non-finite comparison\\n", stderr);
        std::exit(86);
    }
    return std::fabs(value);
}
"""
    return helper + testbench, {"seed": seed, "reseed_calls": len(seed_calls),
                               "finite_comparison_guards": len(abs_calls)}


def write_frozen(path, data):
    path = Path(path)
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen input differs: {path.name}")
    else:
        with path.open("xb") as handle:
            handle.write(data)


def assert_upstream(root):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain", "--", "benchmark", "LICENSE"], cwd=root, text=True)
    if commit != UPSTREAM_COMMIT or status.strip():
        raise ValueError("Bench4HLS source must match the clean pinned upstream revision")


def prepare_suite(upstream, output):
    upstream, output = Path(upstream).resolve(), Path(output).resolve()
    if output == upstream or output.is_relative_to(upstream):
        raise ValueError("Prepared data must be outside the upstream source")
    assert_upstream(upstream)
    inputs = json.loads((upstream / "benchmark/input_prompts.json").read_text(encoding="utf-8"))
    prompts = {item["task_n"]: item["input"] for item in inputs}
    rows = []
    for case in CASES:
        original = upstream / f"benchmark/testbenches/{case}_tb.cpp"
        tb = original.read_text(encoding="utf-8")
        header, source = public_interface(tb)
        oracle, changes = adapt_oracle(tb)
        model_root = output / "public" / case
        files = {model_root / "top.h": header, model_root / "top.cpp": source,
                 model_root / "task.txt": prompts[case], output / "private/oracles" / f"{case}.cpp": oracle}
        for path, content in files.items():
            write_frozen(path, content)
        rows.append({"case": case, "split": "development" if case in DEV_CASES else "test",
                     "source_dir": str(model_root), "testbench": str(output / "private/oracles" / f"{case}.cpp"),
                     "original_oracle_sha256": file_hash(original), "adaptations": changes,
                     "files": {p.relative_to(output).as_posix(): file_hash(p) for p in files}})
    manifest = {"schema": "bench4hls-compute-v1", "upstream_commit": UPSTREAM_COMMIT,
                "license": "Apache-2.0", "scope": "20 computational kernels; not the full 170-task benchmark",
                "source_prompt_sha256": file_hash(upstream / "benchmark/input_prompts.json"),
                "development": list(DEV_CASES), "test": list(TEST_CASES), "seed": SEED,
                "part": PART, "clock_period": CLOCK_NS, "device_resources": DEVICE_RESOURCES,
                "primary_limits": DEVICE_LIMITS, "rag_enabled": False,
                "reference_solutions_in_candidate_context": False, "cases": rows}
    write_frozen(output / "LICENSE.Bench4HLS", (upstream / "LICENSE").read_bytes())
    write_frozen(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def project_contract(source_dir, testbench, executable, *, timeout_seconds=600):
    return {"source_dir": str(Path(source_dir).resolve()), "files": ["top.cpp", "top.h"],
            "editable_files": ["top.cpp"], "testbench": str(Path(testbench).resolve()),
            "top": "TopModule", "part": PART, "clock_period": CLOCK_NS,
            "pass_pattern": r"Test Passed\s*:", "fail_pattern": r"(?i)Test Failed|mismatch|ERROR:",
            "executable": str(Path(executable).resolve()), "timeout_seconds": timeout_seconds,
            "limits": dict(DEVICE_LIMITS)}


def latency_profile(metrics):
    """A separately disclosed profile; unknown latency never becomes zero."""
    latency = metrics.get("latency_cycles")
    if isinstance(latency, (int, float)) and not isinstance(latency, bool) and math.isfinite(latency) and latency >= 0:
        return {"available": True, "latency_cycles": max(1, math.ceil(1.25 * latency))}
    return {"available": False, "reason": "Reference has no finite worst-case latency; retain in primary score"}
