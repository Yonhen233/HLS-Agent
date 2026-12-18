"""Harness-owned fixed-point reference vectors for the six supported operators.

Expected values are computed in Python integer arithmetic, never by the model's
testbench. Static shapes, AP_TRN/AP_WRAP and row-major/NHWC layout are explicit.
This is bounded functional testing, not a formal proof or an RTL equivalence test.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
from pathlib import Path

SUPPORTED = {"Dense", "MatMul", "ReLU", "Add", "ScaleShift", "Conv2D"}
VERSION = "integer-reference-v1"


def reference_problem(task):
    """Identify actual operator inputs independently of file names and orchestration policy."""
    fields = ("task_type", "op_type", "input_shape", "weight_shape", "output_shape", "dtype",
              "target", "objective", "acceptance_criteria")
    value = {key: task[key] for key in fields if key in task}
    value["operator_params"] = task.get("operator_params") or task.get("params") or {}
    if task.get("op_type") == "ScaleShift":
        value["operator_params"] = {"scale": value["operator_params"].get("scale", 2),
                                     "shift": value["operator_params"].get("shift", 1)}
    return value


def fixed_point(task):
    """Return width, integer bits and scale for the supported signed fixed-point type."""
    match = re.fullmatch(r"ap_fixed\s*<\s*(\d+)\s*,\s*(\d+)\s*>", task.get("dtype", ""))
    if not match:
        raise ValueError("Independent oracle requires explicit ap_fixed<W,I>")
    width, integer = map(int, match.groups())
    if not 0 < integer < width <= 64:
        raise ValueError("Unsupported oracle fixed-point width")
    return width, integer, 1 << (width - integer)


def wrap(value, width):
    """Apply signed two's-complement AP_WRAP at the destination width."""
    return ((value + (1 << (width - 1))) % (1 << width)) - (1 << (width - 1))


def vectors(task, count=8):
    """Compute deterministic, varied inputs and independent integer expected outputs."""
    op = task["op_type"]
    if op not in SUPPORTED:
        raise ValueError("No independent reference for this operator")
    width, _, scale = fixed_point(task)
    shape, output = task["input_shape"], task["output_shape"]
    params = reference_problem(task)["operator_params"]
    rng = random.Random(104729)
    results = []
    for number in range(count):
        def inputs(n, salt=0):
            """Mix zero, impulse, signed patterns and random exactly representable values."""
            if number == 0:
                return [0] * n
            if number == 1:
                return [scale if i == (n // 2 + salt) % n else 0 for i in range(n)]
            if number == 2:
                return [(-1 if (i + salt) % 2 else 1) * scale for i in range(n)]
            return [rng.randint(-4, 4) * max(1, scale // 4) for _ in range(n)]
        x = [wrap(value, width) for value in inputs(math.prod(shape))]
        arrays = {"input": x}
        if op == "ReLU":
            expected = [max(0, v) for v in x]
        elif op == "Add":
            rhs = [wrap(value, width) for value in inputs(len(x), 1)]
            arrays["rhs"] = rhs
            expected = [wrap(a + b, width) for a, b in zip(x, rhs)]
        elif op == "ScaleShift":
            factor = wrap(math.floor(float(params["scale"]) * scale), width)
            shift = wrap(math.floor(float(params["shift"]) * scale), width)
            expected = [wrap((v * factor) // scale + shift, width) for v in x]
        elif op in {"Dense", "MatMul"}:
            m, k, n = (1, shape[0], output[0]) if op == "Dense" else (shape[0], shape[1], output[1])
            weights = [rng.randint(-2, 2) * max(1, scale // 4) for _ in range(k * n)]
            bias = [rng.randint(-1, 1) * max(1, scale // 4) for _ in range(n)] if op == "Dense" else [0] * n
            arrays["weights"] = weights
            if op == "Dense":
                arrays["bias"] = bias
            expected = [wrap(bias[j] + sum((x[i*k+t] * weights[t*n+j]) // scale for t in range(k)), width)
                        for i in range(m) for j in range(n)]
        else:
            h, w, channels = shape
            oh, ow, out_channels = output
            kh, kw = params.get("kernel_size", params.get("kernel", [3, 3]))
            sh, sw = params.get("stride", [1, 1])
            if params.get("layout", "NHWC") != "NHWC" or params.get("groups", 1) != 1:
                raise ValueError("Independent Conv2D oracle supports NHWC group=1")
            weights = [wrap(math.floor(float(v) * scale), width) for v in params["weights"]]
            bias = [wrap(math.floor(float(v) * scale), width) for v in params["bias"]]
            if len(weights) != kh * kw * channels * out_channels or len(bias) != out_channels:
                raise ValueError("Conv2D constants do not match declared dimensions")
            pad_h = max(0, (oh - 1) * sh + kh - h) // 2 if params.get("padding") == "same" else 0
            pad_w = max(0, (ow - 1) * sw + kw - w) // 2 if params.get("padding") == "same" else 0
            expected = []
            for y in range(oh):
                for z in range(ow):
                    for oc in range(out_channels):
                        total = bias[oc]
                        for dy in range(kh):
                            for dz in range(kw):
                                iy, iz = y * sh + dy - pad_h, z * sw + dz - pad_w
                                if 0 <= iy < h and 0 <= iz < w:
                                    for ic in range(channels):
                                        wi = ((dy * kw + dz) * channels + ic) * out_channels + oc
                                        total += x[(iy * w + iz) * channels + ic] * weights[wi] // scale
                        expected.append(wrap(total, width))
        results.append({"arrays": arrays, "expected": expected})
    return results


def render_testbench(task, header, cases):
    """Render calls and exact expected constants without reusing candidate algorithms."""
    width, integer, scale = fixed_point(task)
    top = task.get("top_function") or task["name"]
    if not re.fullmatch(r"[A-Za-z_]\w*", top) or not re.fullmatch(r"[\w.-]+", header):
        raise ValueError("Invalid oracle C++ identifiers")
    op, shape, output = task["op_type"], task["input_shape"], task["output_shape"]
    shapes = {"input": shape}
    if op == "Add":
        shapes["rhs"] = shape
    if op == "Dense":
        shapes.update(weights=[shape[0], output[0]], bias=output)
    if op == "MatMul":
        shapes["weights"] = task["weight_shape"]
    lines = [f'#include "{header}"', '#include <cstdio>',
             f'typedef char reference_dtype_check[(data_t::width == {width} && data_t::iwidth == {integer}) ? 1 : -1];',
             'int main() {', 'int failures = 0;']
    for index, case in enumerate(cases):
        lines.append('{')
        for name, dims in shapes.items():
            suffix = ''.join(f'[{n}]' for n in dims)
            values = ','.join(format(v / scale, '.17g') for v in case['arrays'][name])
            lines.extend([f'data_t {name}{suffix};', f'const double {name}_values[] = {{{values}}};',
                          f'for(int i=0;i<{math.prod(dims)};++i) ((data_t*){name})[i] = {name}_values[i];'])
        lines.append('data_t output' + ''.join(f'[{n}]' for n in output) + ';')
        lines.append(f'for(int i=0;i<{math.prod(output)};++i) ((data_t*)output)[i] = (data_t)-3;')
        lines.append(f'{top}(' + ', '.join([*shapes, 'output']) + ');')
        expected = ','.join(format(v / scale, '.17g') for v in case['expected'])
        lines.append(f'const double expected[] = {{{expected}}};')
        lines.append(f'for(int i=0;i<{math.prod(output)};++i) {{ double diff=(double)((data_t*)output)[i]-expected[i]; if(diff < -1e-9 || diff > 1e-9) {{ ++failures; std::printf("GOLDEN_CHECK_FAILED vector={index} index=%d expected=%g actual=%g\\n", i, expected[i], (double)((data_t*)output)[i]); }} }}')
        lines.append('}')
    lines.extend(['if(failures) return 1;', 'std::printf("INDEPENDENT_REFERENCE_PASSED\\nGOLDEN_CHECK_PASSED\\n");', 'return 0;', '}'])
    return '\n'.join(lines)


def stage_reference(task, candidate_dir, output_dir):
    """Copy design sources and replace only the staged testbench with the trusted oracle."""
    from ..memory.experience import file_digest, task_fingerprint
    candidate_dir, output_dir = Path(candidate_dir), Path(output_dir)
    if candidate_dir.resolve() == output_dir.resolve():
        raise ValueError('Independent staging must not overwrite candidate sources')
    output_dir.mkdir(parents=True, exist_ok=True)
    headers = sorted(candidate_dir.glob('*.h')) + sorted(candidate_dir.glob('*.hpp'))
    top = task.get('top_function') or task['name']
    header = next((p for p in headers if p.stem == top), headers[0] if len(headers) == 1 else None)
    if header is None:
        raise ValueError('Cannot identify the candidate interface header for independent verification')
    # This is a dedicated Harness-owned staging directory. Remove stale mirrored
    # sources so the compiler cannot silently include a file from an older revision.
    for old in output_dir.iterdir():
        if old.is_file() and old.suffix in {'.h', '.hpp', '.inc', '.cpp', '.cc'}:
            old.unlink()
    sources = {}
    for path in sorted(candidate_dir.iterdir()):
        if path.is_file() and path.suffix in {'.h', '.hpp', '.inc', '.cpp', '.cc'} and 'testbench' not in path.stem.lower() and not path.stem.startswith('tb_') and not path.stem.endswith('_tb'):
            shutil.copy2(path, output_dir / path.name)
            sources[str(path.resolve())] = file_digest(path)
    cases = vectors(task)
    testbench = output_dir / 'testbench.cpp'
    testbench.write_text(render_testbench(task, header.name, cases), encoding='utf-8')
    payload = {'version': VERSION, 'task_fingerprint': task_fingerprint(task), 'vector_count': len(cases),
               'sources': sources, 'testbench_path': str(testbench.resolve()), 'testbench_sha256': file_digest(testbench),
               'vectors_sha256': hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()}
    manifest = output_dir / 'independent_reference.json'
    manifest.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding='utf-8')
    return {'version': VERSION, 'path': str(manifest.resolve()), 'sha256': file_digest(manifest),
            'task_fingerprint': payload['task_fingerprint'], 'vector_count': len(cases)}


def reference_required(state):
    """Require current independent evidence when declared by the task or used by verification."""
    return bool((state.get('verification') or {}).get('independent_reference')
                or ((state.get('task') or {}).get('candidate_contract') or {}).get('requires_independent_golden'))


def reference_is_current(state, run_dir):
    """Recheck the controlled testbench, candidate source hashes and successful CSim marker."""
    from ..memory.experience import file_digest, task_fingerprint
    reference = (state.get('verification') or {}).get('independent_reference') or {}
    try:
        root = Path(run_dir).resolve()
        manifest = Path(reference['path']).resolve()
        if root not in manifest.parents or file_digest(manifest) != reference['sha256']:
            return False
        value = json.loads(manifest.read_text(encoding='utf-8'))
        if value['version'] != VERSION or value['task_fingerprint'] != task_fingerprint(state['task']):
            return False
        staged = {str(manifest.parent / Path(p).name): sha for p, sha in value['sources'].items()}
        paths = {**value['sources'], **staged, value['testbench_path']: value['testbench_sha256']}
        if not paths or any(root not in Path(p).resolve().parents or file_digest(p) != sha for p, sha in paths.items()):
            return False
        log = Path(state['verification']['log_path']).resolve()
        return root in log.parents and 'INDEPENDENT_REFERENCE_PASSED' in log.read_text(encoding='utf-8', errors='replace')
    except (KeyError, OSError, ValueError, TypeError):
        return False
