"""Revision-bound HLS editing and verification for specialist tool programs.

The task owner supplies the source allowlist, independent testbench, device and
acceptance bounds. Tools cannot edit that contract or the testbench. Each build
uses an immutable content revision, so an older successful build cannot certify
new code. This is an editing boundary, not an OS sandbox for arbitrary C++.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import xml.etree.ElementTree as ET

from .candidate_sandbox import CandidateSandbox
from .durable_process import file_hash, run_durable_process
from .tool_registry import ToolSpec
from .project_requirements import evaluate_requirements, finite_bound


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def read_source_range(source, path, start, end):
    if not 1 <= start <= end or end - start >= 400:
        raise ValueError("Read at most 400 lines with 1-based inclusive ranges")
    data = source.read_bytes()
    selected = data.decode("utf-8").splitlines()[start - 1:end]
    lines, size = [], 0
    for line in selected:
        if size + len(line) + bool(lines) > 24000:
            break
        size += len(line) + bool(lines)
        lines.append(line)
    return {"status": "success", "path": path, "sha256": hashlib.sha256(data).hexdigest(),
            "start": start, "end": start + len(lines) - 1, "content": "\n".join(lines),
            "truncated": len(lines) < len(selected)}


def read_metrics(path):
    root = ET.parse(path).getroot()
    def number(query):
        text = root.findtext(query)
        try:
            value = float(text)
            return value if math.isfinite(value) else None
        except (TypeError, ValueError):
            return None
    return {"latency_cycles": number(".//SummaryOfOverallLatency/Worst-caseLatency"),
            "interval_cycles": number(".//SummaryOfOverallLatency/Interval-max"),
            "estimated_clock_ns": number(".//SummaryOfTimingAnalysis/EstimatedClockPeriod"),
            **{name.lower(): number(f".//AreaEstimates/Resources/{name}")
               for name in ("BRAM_18K", "DSP", "FF", "LUT")}}


def stage_project_inputs(target, tcl, files, staging_root):
    """Stable short cwd for Windows HLS, containing only immutable build inputs."""
    target, tcl = Path(target).resolve(), Path(tcl).resolve()
    inputs = [tcl, target / "oracle.cpp", *[target / "src" / name for name in files]]
    identity = {"revision_dir": str(target), "inputs": {
        p.relative_to(target).as_posix(): file_hash(p) for p in inputs}}
    execution = Path(staging_root).resolve() / digest(identity)[:24]
    execution.mkdir(parents=True, exist_ok=True)
    for source in inputs:
        destination = execution / source.relative_to(target)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if file_hash(destination) != file_hash(source):
                raise ValueError("Immutable short-path build input changed")
        else:
            # A competing creation can fail closed; never replace existing input.
            try:
                with destination.open("xb") as output:
                    output.write(source.read_bytes())
            except FileExistsError:
                if file_hash(destination) != file_hash(source):
                    raise ValueError("Concurrent short-path input differs")
    return execution


class ProjectWorkspace:
    def __init__(self, run_dir, contract, *, runner=None):
        self.root = Path(run_dir).resolve() / "project_workspace"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.runner = runner or run_durable_process
        self._native_runner = runner is None
        self.contract_path = self.root / "contract.json"
        # Resume against the pinned task contract, never against changed inputs.
        if self.contract_path.exists():
            pinned = json.loads(self.contract_path.read_text(encoding="utf-8"))
            if pinned["request"] != contract:
                raise ValueError("Project contract changed since initialization")
            self.contract = pinned
            self._open_source_control()
            return
        source_root = Path(contract["source_dir"]).resolve()
        files = list(contract["files"])
        if not files or len(files) != len(set(files)) or len(files) > 64:
            raise ValueError("Expected a unique source allowlist of 1..64 files")
        editable = list(contract.get("editable_files", files))
        if not editable or len(editable) != len(set(editable)) or not set(editable).issubset(files):
            raise ValueError("Editable files must be a nonempty subset of project sources")
        if not re.fullmatch(r"[A-Za-z_]\w*", contract["top"]):
            raise ValueError("Invalid top function")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", contract["part"]):
            raise ValueError("Invalid FPGA part")
        clock = float(contract["clock_period"])
        if not math.isfinite(clock) or clock <= 0:
            raise ValueError("Clock period must be positive and finite")
        bounds = dict(contract.get("limits") or {})
        known_metrics = {"latency_cycles", "interval_cycles", "estimated_clock_ns", "bram_18k", "dsp", "ff", "lut"}
        if any(k not in known_metrics or not isinstance(v, (int, float)) or isinstance(v, bool)
               or not math.isfinite(v) or v < 0 for k, v in bounds.items()):
            raise ValueError("Unknown metric or invalid upper bound")
        bounds.setdefault("estimated_clock_ns", clock)
        for pattern in (contract["pass_pattern"], contract.get("fail_pattern", r"(?i)Test Failed|mismatch|ERROR:")):
            if not pattern:
                raise ValueError("Verification patterns must be nonempty")
            re.compile(pattern)
        initial = {}
        for name in files:
            rel = Path(name)
            if rel.is_absolute() or any(p.lower() in {"..", ".git"} for p in rel.parts) or rel.suffix.lower() not in {".cpp", ".c", ".h", ".hpp"}:
                raise ValueError("Only relative C/C++ source paths can be edited")
            path = (source_root / rel).resolve()
            if not path.is_relative_to(source_root) or not path.is_file():
                raise ValueError("Source path escapes the declared project")
            content = path.read_text(encoding="utf-8")
            self._scan(name, content)
            initial[name] = hashlib.sha256(content.encode()).hexdigest()
            dest = self.root / "candidate" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8", newline="\n")
        testbench = Path(contract["testbench"]).read_bytes()
        (self.root / "oracle.cpp").write_bytes(testbench)
        self.contract = {"request": contract, "files": files, "editable_files": editable, "initial": initial, "limits": bounds,
                         "oracle_sha256": hashlib.sha256(testbench).hexdigest(), "source_control": "git_worktrees_v1"}
        save_json(self.contract_path, self.contract)
        self._open_source_control()

    def _open_source_control(self):
        from .project_git import ProjectGit
        self.git = (ProjectGit(self.root, self.contract["files"])
                    if self.contract.get("source_control") == "git_worktrees_v1" else None)

    @property
    def source_dir(self):
        return self.git.directory() if self.git else self.root / "candidate"

    def source_identity(self, revision):
        self.snapshot_hashes(revision)
        path = self.root / "revisions" / revision / "git_source.json"
        if not self.git:
            return {}
        if not path.exists():
            raise ValueError("Git source binding is missing")
        identity = json.loads(path.read_bytes())
        if identity.get("revision") != revision:
            raise ValueError("Git source revision binding differs")
        blobs = self.git.blobs(identity["commit"])
        hashes = {name: hashlib.sha256(blobs[Path(name).as_posix()]).hexdigest() for name in self.contract["files"]}
        if digest({"contract": self.contract, "sources": hashes}) != revision:
            raise ValueError("Git commit does not match the measured source revision")
        return identity

    def fork_candidate(self, revision, todo_id, purpose):
        with self.lock:
            if not self.git:
                raise ValueError("Legacy project requires explicit source-history migration")
            self._snapshot()
            commit = self.source_identity(revision)["commit"]
            return self.git.fork(todo_id, commit, purpose=purpose)

    @staticmethod
    def _scan(name, content):
        if len(content.encode()) > 262144:
            raise ValueError("Source file exceeds the editing limit")
        violations = CandidateSandbox().scan_text(content, name)
        if violations:
            raise ValueError(f"Candidate policy rejected source: {violations[:3]}")

    def _path(self, name):
        if name not in self.contract["files"]:
            raise ValueError("File is outside the task source allowlist")
        path = (self.source_dir / name).resolve()
        if not path.is_relative_to(self.source_dir.resolve()):
            raise ValueError("Source symlink escapes the candidate directory")
        return path

    def revision(self):
        return digest({"contract": self.contract, "sources": {n: file_hash(self._path(n)) for n in self.contract["files"]}})

    def inspect(self):
        request = self.contract["request"]
        return {"status": "success", "revision": self.revision(),
                "source_control": {"active": self.git.active, "commit": self.git.head()} if self.git else {"mode": "legacy_snapshot"}, "files": [
            {"path": n, "sha256": file_hash(self._path(n)), "editable": n in self.contract.get("editable_files", self.contract["files"]),
             "lines": len(self._path(n).read_text(encoding="utf-8").splitlines())}
            for n in self.contract["files"]], "top": request["top"], "part": request["part"],
            "clock_period": request["clock_period"], "limits": self.contract["limits"],
            "acceptance_contract": request.get("compiled_requirements") or {"scope": "legacy_limits_only"}}

    def read(self, path, start=1, end=400):
        return read_source_range(self._path(path), path, start, end)

    def patch(self, path, expected_sha256, before=None, after=None, *, edits=None, task_id=None):
        """Atomically apply nonoverlapping spans against ONE pinned base file.

        All spans are validated before any write. One replacement/receipt/commit
        represents the whole change; restart recovers that identical transaction.
        """
        with self.lock:
            source = self._path(path)
            if path not in self.contract.get("editable_files", self.contract["files"]):
                raise ValueError("File is read-only under the pinned project contract")
            if edits is not None and (before is not None or after is not None):
                raise ValueError("Use either edits or one before/after pair")
            spans = edits if edits is not None else [{'before': before, 'after': after}]
            if not isinstance(spans, list) or not 1 <= len(spans) <= 32 or any(
                    not isinstance(e, dict) or set(e) != {'before', 'after'} or
                    not isinstance(e['before'], str) or not e['before'] or
                    not isinstance(e['after'], str) for e in spans):
                raise ValueError("Provide 1..32 explicit nonempty base spans and exact replacements")
            if all(e['before'] == e['after'] for e in spans):
                return {"status": "blocked", "reason": "Identical replacement does not change source", "revision": self.revision()}
            operation = digest({"path": path, "expected": expected_sha256, "edits": spans,
                                "branch": self.git.active if self.git else None})
            journal = self.root / "patches" / f"{operation}.json"
            if journal.exists():
                intent = json.loads(journal.read_text(encoding="utf-8"))
                if file_hash(source) == intent["after_sha256"]:
                    if self.git:
                        self.git.sync("Recover source patch " + operation + " for " + str(task_id or "external adapter"))
                    return {**intent['receipt'], "revision": self.revision(), "reused": True}
            if file_hash(source) != expected_sha256:
                return {"status": "conflict", "reason": "Read the current source before editing"}
            content = source.read_text(encoding="utf-8")
            positions = []
            for edit in spans:
                if content.count(edit['before']) != 1:
                    raise ValueError("Each patch must match exactly one span in the same base source")
                start = content.index(edit['before'])
                positions.append((start, start + len(edit['before']), edit['after']))
            positions.sort()
            if any(left[1] > right[0] for left, right in zip(positions, positions[1:])):
                raise ValueError("Atomic source spans must not overlap")
            updated = content
            for start, end, replacement in reversed(positions):
                updated = updated[:start] + replacement + updated[end:]
            self._scan(path, updated)
            from difflib import SequenceMatcher
            old_lines, new_lines = content.splitlines(), updated.splitlines()
            equal = [{'old_start': i+1, 'new_start': j+1, 'count': n}
                     for i,j,n in SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_matching_blocks() if n]
            sha = hashlib.sha256(updated.encode()).hexdigest()
            focus = max(1, content[:positions[0][0]].count('\n') - 4)
            start = 1 if len(updated) <= 24000 and len(new_lines) <= 400 else focus
            end = min(start + 399, len(new_lines))
            visible = new_lines[start-1:end]
            while visible and len('\n'.join(visible)) > 24000:
                visible.pop()
            text = '\n'.join(visible)
            receipt = {'status':'success', 'path':path, 'sha256':sha, 'edit_count':len(spans),
                'source_transition': {'from_sha256': expected_sha256, 'to_sha256': sha, 'equal_ranges': equal},
                'updated_source': {'status':'success', 'path':path, 'sha256':sha, 'start':start,
                    'end':start+len(visible)-1, 'content':text, 'truncated':len(visible)<end-start+1}}
            journal.parent.mkdir(exist_ok=True)
            save_json(journal, {"after_sha256": sha, 'receipt':receipt})
            temporary = source.with_suffix(source.suffix + ".tmp")
            temporary.write_text(updated, encoding="utf-8", newline="\n")
            temporary.replace(source)
            if self.git:
                self.git.sync("Atomic source patch " + operation + " for " + str(task_id or "external adapter"))
            return {**receipt, 'revision':self.revision()}

    def _snapshot(self):
        revision = self.revision()
        commit = self.git.sync("Source checkpoint") if self.git else None
        blobs = self.git.blobs(commit) if self.git else None
        target = self.root / "revisions" / revision
        target.mkdir(parents=True, exist_ok=True)
        for name in self.contract["files"]:
            dest = target / "src" / name
            data = blobs[Path(name).as_posix()] if blobs is not None else self._path(name).read_bytes()
            if data != self._path(name).read_bytes():
                raise ValueError("Source changed during Git export")
            if name not in self.contract.get("editable_files", self.contract["files"]) and hashlib.sha256(data).hexdigest() != self.contract["initial"][name]:
                raise ValueError("Read-only project source changed since initialization")
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError("Immutable source revision was modified")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(data)
        oracle = self.root / "oracle.cpp"
        if file_hash(oracle) != self.contract["oracle_sha256"]:
            raise ValueError("Pinned verification input was modified")
        dest = target / "oracle.cpp"
        if dest.exists() and file_hash(dest) != self.contract["oracle_sha256"]:
            raise ValueError("Revision verification input was modified")
        if not dest.exists():
            dest.write_bytes(oracle.read_bytes())
        if self.git:
            binding = target / "git_source.json"
            if not binding.exists():
                save_json(binding, {"commit": commit, "branch": self.git.active, "revision": revision})
                self.git.set_ref("refs/candidates/revisions/" + revision, commit)
            self.source_identity(revision)
        return revision, target

    def diagnostic_baseline(self, todo_id=None):
        """Pin the ordinary candidate before an explicitly temporary experiment."""
        with self.lock:
            revision = self._snapshot()[0]
            if self.git and todo_id:
                self.git.fork(todo_id, self.git.head(), purpose="Temporary diagnostic " + todo_id, diagnostic=True)
            return revision

    def snapshot_hashes(self, revision):
        """Verify every allowlisted source of an immutable revision."""
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
            raise ValueError("Invalid project revision identity")
        sources = self.root / "revisions" / revision / "src"
        oracle = sources.parent / "oracle.cpp"
        if (
            not oracle.is_file()
            or oracle.resolve() != oracle
            or file_hash(oracle) != self.contract["oracle_sha256"]
        ):
            raise ValueError("Candidate snapshot verification input is missing or modified")
        if any(
            not (sources / name).is_file() or (sources / name).resolve() != sources / name
            for name in self.contract["files"]
        ):
            raise ValueError("Missing or redirected candidate snapshot")
        hashes = {name: file_hash(sources / name) for name in self.contract["files"]}
        if digest({"contract": self.contract, "sources": hashes}) != revision:
            raise ValueError("Candidate snapshot source integrity failure")
        return hashes

    def checkout(self, origin, destination):
        """Resume a planner-pinned switch; never replace unrelated or read-only source."""
        with self.lock:
            if self.git:
                if self.revision() not in {origin, destination}:
                    raise ValueError("Unexpected source change during planned checkout")
                self.fork_candidate(destination, "checkout-" + origin + destination, "Planner-selected candidate")
                return
            before, after = self.snapshot_hashes(origin), self.snapshot_hashes(destination)
            current = {n: file_hash(self._path(n)) for n in before}
            if any(
                current[n] not in {before[n], after[n]}
                or (n not in self.contract["editable_files"] and before[n] != after[n])
                for n in before
            ):
                raise ValueError("Unexpected source change during planned checkout")
            for n in before:
                if current[n] != after[n]:
                    path = self._path(n)
                    temp = path.with_suffix(path.suffix + ".tmp")
                    temp.write_bytes((self.root / "revisions" / destination / "src" / n).read_bytes())
                    temp.replace(path)
            if self.revision() != destination:
                raise ValueError("Planned checkout did not reach its pinned source revision")

    def restore_diagnostic(self, baseline, todo_id, events, *, branch_id=None):
        """Restore only this experiment's recorded edits. Permit resuming a partially applied restore."""
        with self.lock:
            if not re.fullmatch(r"[0-9a-f]{64}", baseline):
                raise ValueError("Invalid diagnostic baseline")
            sources = self.root / "revisions" / baseline / "src"
            if any(not (sources / name).is_file() or (sources / name).resolve() != sources / name
                   for name in self.contract["files"]):
                raise ValueError("Missing or redirected diagnostic baseline")
            hashes = {name:file_hash(sources / name) for name in self.contract["files"]}
            if digest({"contract":self.contract,"sources":hashes}) != baseline:
                raise ValueError("Diagnostic baseline source integrity failure")
            edited = dict(hashes)
            for event in events:
                if event["todo_id"] != todo_id:
                    continue
                if event["tool"] == "project.check" and type(event.get("passed")) is bool:
                    revision, stage = event["revision"], event["stage"]
                    if not re.fullmatch(r"[0-9a-f]{64}", revision) or stage not in {"csim", "csynth"}:
                        raise ValueError("Invalid experimental check identity")
                    proof = self._proof(self.root / "revisions" / revision, stage)
                    if any(proof.get(k) != event[k] for k in ("artifacts", "revision", "stage", "passed")):
                        raise ValueError("Experimental check evidence is missing or modified")
                if event["tool"] != "project.patch" or event["status"] != "success":
                    continue
                path = event["change"]["path"]
                if path not in self.contract["editable_files"]:
                    raise ValueError("Diagnostic receipt exceeds the source allowlist")
                if edited[path] == event["source_sha256"] and event.get("reused"):
                    continue
                if edited[path] != event["change"]["expected_sha256"]:
                    raise ValueError("Diagnostic patch receipt conflicts with the base revision")
                edited[path] = event["source_sha256"]
            diagnostic = self.git.diagnostic(branch_id or todo_id) if self.git else None
            if diagnostic:
                directory = self.root / diagnostic["path"]
                if any(file_hash(directory / n) != edited[n] for n in hashes):
                    raise ValueError("Unexpected candidate change during diagnostic cleanup")
                self.git.finish_diagnostic(branch_id or todo_id)
                if self.revision() != baseline:
                    raise ValueError("Diagnostic origin differs from pinned candidate")
                return
            current = {name:file_hash(self._path(name)) for name in hashes}
            if any(current[n] not in {hashes[n], edited[n]} for n in hashes):
                raise ValueError("Unexpected candidate change during diagnostic cleanup")
            for name in hashes:
                if current[name] != hashes[name]:
                    path = self._path(name)
                    tmp = path.with_suffix(path.suffix + ".tmp")
                    tmp.write_bytes((sources / name).read_bytes())
                    tmp.replace(path)
            if self.git:
                self.git.sync("Restore legacy diagnostic baseline")
            if self.revision() != baseline:
                raise ValueError("Diagnostic cleanup did not restore the pinned candidate")

    def check(self, stage):
        if stage not in {"csim", "csynth"}:
            raise ValueError("Stage must be csim or csynth")
        with self.lock:
            revision, target = self._snapshot()
            if self.git and (target / f"{stage}.json").exists():
                cached = self._proof(target, stage)
                if cached.get("revision") != revision or cached.get("stage") != stage:
                    from .errors import AgentRuntimeError, build_error
                    raise AgentRuntimeError(build_error(
                        "ProjectEvidenceIntegrityError", "Git-bound build evidence has changed",
                        recoverable=False, source="project.check"))
                return {**cached, "reused": True}
            # Once retained, this receipt and its output artifacts are immutable.
            # A later request on the same revision can reuse it, never overwrite it.
            if (self.root / "retained_candidate.json").exists():
                from .project_candidates import pinned_stage
                cached = pinned_stage(self, revision, stage)
                if cached is not None:
                    return cached
            if stage == "csynth" and not self._proof(target, "csim").get("passed"):
                return {"status": "blocked", "reason": "Current revision must pass CSim before synthesis", "revision": revision}
            request = self.contract["request"]
            executable = str(Path(request["executable"]).resolve())
            if not Path(executable).is_file():
                return {"status": "error", "reason": "Configured HLS executable does not exist"}
            # Tcl paths are quoted as single list elements; reject metacharacters.
            if any(re.search(r"[{}\r\n]", name) for name in self.contract["files"]):
                raise ValueError("Source name is not safe for a Tcl list element")
            lines = [f"open_project -reset build_{stage}", f"set_top {request['top']}"]
            for name in self.contract["files"]:
                lines.append(f'add_files {{src/{Path(name).as_posix()}}} -cflags "-Isrc"')
            lines += ['add_files -tb {oracle.cpp} -cflags "-Isrc"', "open_solution -reset solution1",
                      f"set_part {{{request['part']}}}", f"create_clock -period {float(request['clock_period'])}",
                      "csim_design -clean" if stage == "csim" else "csynth_design", "exit"]
            tcl = target / f"{stage}.tcl"
            tcl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            execution = self._execution_target(target, tcl)
            save_json(target / f"build_request_{stage}.json", {
                "source_control": self.source_identity(revision),
                "stage":stage, "revision":revision, "execution_dir":str(execution), "executable":executable, "executable_sha256":file_hash(executable),
                "inputs":{str(p):file_hash(p) for p in [execution / tcl.name, execution / "oracle.cpp",
                          *[execution / "src" / n for n in self.contract["files"]]]}})
            result = self.runner([executable, "-f", tcl.name], cwd=execution, capture_output=True,
                                 text=True, shell=os.name == "nt", timeout=int(request.get("timeout_seconds", 600)),
                                 inputs=[execution / tcl.name, execution / "oracle.cpp", *[execution / "src" / n for n in self.contract["files"]]])
            log = target / f"{stage}.log"
            log.write_text((result.stdout or "") + "\n" + (result.stderr or ""), encoding="utf-8")
            text = log.read_text(encoding="utf-8")
            passed = result.returncode == 0 and not re.search(request.get("fail_pattern", r"(?i)Test Failed|mismatch|ERROR:"), text)
            artifacts = {str(log): file_hash(log)}
            if self.git:
                build_request = target / f"build_request_{stage}.json"
                artifacts[str(build_request)] = file_hash(build_request)
                binding = target / "git_source.json"
                artifacts[str(binding)] = file_hash(binding)
            metrics = {}
            if stage == "csim":
                passed = passed and bool(re.search(request["pass_pattern"], text))
            else:
                xml = execution / f"build_csynth/solution1/syn/report/{request['top']}_csynth.xml"
                passed = passed and xml.is_file()
                if xml.is_file():
                    metrics = read_metrics(xml)
                    artifacts[str(xml)] = file_hash(xml)
            from .diagnostic_feedback import diagnostic_feedback
            proof = {"status": "success" if passed else "failed", "passed": passed, "stage": stage,
                     "revision": revision, "metrics": metrics, "artifacts": artifacts, "log_ref": str(log),
                     "execution_dir": str(execution), "source_control": self.source_identity(revision),
                     "diagnostic_tail": text[-3000:] if not passed else "",
                     "diagnostic_feedback": diagnostic_feedback(text, log_ref=str(log)) if not passed else {}}
            if not passed:
                if re.search(r"(?i)(license checkout|license manager|license.*not available|out of memory|segmentation fault)", text):
                    proof["failure_class"] = "tool_failure"
                elif stage == "csim" and re.search(r"(?i)(mismatch|test failed|(?:fatal )?error:)", text):
                    proof["failure_class"] = "design_failed"
                elif result.returncode:
                    proof["failure_class"] = "execution_failed_unknown_cause"
                else:
                    proof["failure_class"] = "evidence_incomplete"
            proof['requirement_coverage'] = evaluate_requirements(request, metrics,
                current_synthesis=stage == 'csynth' and passed)
            save_json(target / f"{stage}.json", proof)
            return proof

    def _execution_target(self, target, tcl):
        # HLS adds long generated DSP core names below its working directory.
        # Keep durable identity stable across controller restarts, not per retry.
        if not self._native_runner:
            return target
        root = (Path(os.environ.get("DL_OP_TO_HLS_VIVADO_STAGING_ROOT") or (Path(target.anchor) / "hls_staging")) / "p"
                if os.name == "nt" else target / "execution")
        # Separate phases even on platforms without path limits: both HLS phases
        # write vitis_hls.log, so a shared cwd would invalidate prior job receipts.
        return stage_project_inputs(target, tcl, self.contract["files"], root)

    def _proof(self, target, stage):
        path = target / f"{stage}.json"
        if not path.is_file():
            return {}
        result = json.loads(path.read_text(encoding="utf-8"))
        if self.git:
            try:
                request_path = target / f"build_request_{stage}.json"
                request = json.loads(request_path.read_bytes())
                if (request.get("revision") != target.name or request.get("stage") != stage
                        or request.get("source_control") != result.get("source_control")
                        or any(not Path(p).is_file() or file_hash(p) != h for p, h in request["inputs"].items())):
                    raise ValueError("Immutable build inputs changed")
                if result.get("source_control") != self.source_identity(target.name):
                    raise ValueError("Verification source commit differs")
            except (ValueError, OSError):
                return {"passed": False, "reason": "Build evidence is missing or modified"}
        if not result.get("artifacts") or any(not Path(p).is_file() or file_hash(p) != h for p, h in result["artifacts"].items()):
            return {"passed": False, "reason": "Build evidence is missing or modified"}
        # Old receipts only stored samples. Reconstruct the new read-only public
        # feedback projection from the already hashed validator log, without
        # rewriting its original receipt or claiming a fresh validation.
        log_ref = result.get('log_ref')
        feedback = result.get('diagnostic_feedback') or {}
        if (result.get('passed') is False and 'records' not in feedback and log_ref
                and log_ref in result['artifacts']):
            log = Path(log_ref)
            if (log.name != f'{stage}.log' or log.parent.name != result.get('revision')
                    or result.get('revision') != target.name or result.get('stage') != stage):
                raise ValueError('Legacy validator log identity mismatch')
            from .diagnostic_feedback import diagnostic_feedback
            projected = diagnostic_feedback(log.read_text(encoding='utf-8'), log_ref=log_ref)
            for key in ('mismatch_count', 'test_cases'):
                if feedback.get(key) is not None and projected.get(key) != feedback[key]:
                    raise ValueError('Legacy validator feedback contradicts its hashed log')
            projected['projection_origin'] = {'source': 'legacy_hashed_validator_log',
                'sha256': result['artifacts'][log_ref], 'receipt_unchanged': True}
            result['diagnostic_feedback'] = projected
        return result

    def accept(self):
        with self.lock:
            revision, target = self._snapshot()
            return self._assessment(revision, target, {n: file_hash(self._path(n)) for n in self.contract['files']})

    def assess_snapshot(self, revision):
        """Report pinned evidence without promoting the snapshot or running a checker."""
        with self.lock:
            return self._assessment(revision, self.root / "revisions" / revision, self.snapshot_hashes(revision))

    def _assessment(self, revision, target, source_hashes):
        csim, csynth = self._proof(target, "csim"), self._proof(target, "csynth")
        metrics = csynth.get("metrics") or {}
        checks = {
            key: finite_bound(metrics.get(key)) and metrics[key] <= bound
            for key, bound in self.contract["limits"].items()
        }
        current_synthesis = csynth.get("passed") is True and csynth.get("revision") == revision
        coverage = evaluate_requirements(self.contract["request"], metrics, current_synthesis=current_synthesis)
        passed = (
            all(p.get("passed") is True and p.get("revision") == revision for p in (csim, csynth))
            and all(checks.values())
            and coverage["passed"]
        )
        return {
            "status": "verified" if passed else "incomplete",
            "passed": passed,
            "revision": revision,
            "checks": checks,
            "metrics": metrics,
            "csim": csim,
            "csynth": csynth,
            "contract_path": str(self.contract_path),
            "requirement_coverage": coverage,
            "source_hashes": source_hashes,
        }


def project_service(context):
    if "project_workspace" not in context:
        task_path = Path(context["run_dir"]) / "normalized_task.json"
        task = json.loads(task_path.read_text(encoding="utf-8"))
        context["project_workspace"] = ProjectWorkspace(context["run_dir"], task["project_contract"])
    return context["project_workspace"]


def register_project_tools(registry):
    from .project_work import experiment_schema
    # Expose the actual flat response contract to every execution mode. Inputs
    # alone are insufficient for composing conditional multi-tool programs.
    output_fields = {
        "experiment": {"experiment_id":"string", "finding":"object", "active":["object", "null"], "completed":"array"},
        "restore": {"revision":"string", "previous_revision":"string", "reason":"string"},
        "inspect": {"revision":"string", "files":"array", "top":"string", "part":"string", "clock_period":"number", "limits":"object", "acceptance_contract":"object", "source_control":"object"},
        "read": {"path":"string", "sha256":"string", "start":"integer", "end":"integer", "content":"string", "truncated":"boolean"},
        "patch": {"edit_count":"integer", "source_transition":"object", "path":"string", "sha256":"string", "revision":"string", "reused":"boolean", "reason":"string", "updated_source":"object"},
        "check": {"passed":"boolean", "stage":"string", "revision":"string", "metrics":"object", "artifacts":"object",
                  "log_ref":"string", "execution_dir":"string", "diagnostic_tail":"string", "diagnostic_feedback":"object", "reason":"string", "requirement_coverage":"object", "source_control":"object"},
        "accept": {"passed":"boolean", "revision":"string", "checks":"object", "metrics":"object", "csim":"object",
                   "csynth":"object", "contract_path":"string", "requirement_coverage":"object"},
    }
    definitions = {
        "project.experiment": ("Begin an experiment with distinct predictions before changing code. End binds public observations and normally restores baseline. Explicit promote+clean_candidate retains CURRENT functional-pass bytes only; remove probes and recheck before promotion. No automatic causal claims.", {
            "operation": {"enum": ["begin", "end", "status"]},
            "promote": {"type":"boolean"}, "clean_candidate":{"type":"boolean"},
            **{k: {"type": "string", "minLength": 1, "maxLength": 1000} for k in
               ("question", "change", "observable", "unclear_if", "interpretation")},
            "additional_observables": {"type": "array", "maxItems": 6,
                                       "items": {"type": "string", "minLength": 1, "maxLength": 100}},
            "expectations": {"type": "array", "minItems": 1, "maxItems": 4,
                             "items": {"type": "string", "minLength": 1, "maxLength": 600}}}, ["operation"], "experiment"),
        "project.restore": ("Restore an observed source revision from this assignment within its current working branch. Existing candidates and evidence remain.",
            {k: {"type":"string", "pattern":"^[0-9a-f]{64}$"} for k in ("revision", "expected_revision")},
            ["revision", "expected_revision"], "restore"),
        "project.inspect": ("List editable sources, current hashes and immutable hardware constraints.", {}, [], "inspect"),
        "project.read": ("Read a bounded source range. No access to the independent testbench.", {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, ["path"], "read"),
        "project.patch": ("Atomically replace one or multiple nonoverlapping spans in the SAME base file/hash. Use edits for related changes; validate all before writing. Verification becomes stale.",
            {**{k: {"type": "string"} for k in ("path", "expected_sha256", "before", "after")},
             "edits": {"type":"array", "minItems":1, "maxItems":32, "items":{"type":"object", "additionalProperties":False,
                "properties":{"before":{"type":"string", "minLength":1},"after":{"type":"string"}}, "required":["before","after"]}}},
            ["path", "expected_sha256"], "patch"),
        "project.check": ("Run real CSim or CSynth for the current immutable source revision. CSim is required first.", {"stage": {"type": "string", "enum": ["csim", "csynth"]}}, ["stage"], "check"),
        "project.accept": ("Independently check current-source functional, synthesis and joint hardware evidence.", {}, [], "accept"),
    }

    def invoke(method, arguments, context):
        workspace = project_service(context)
        if method in {"experiment", "restore"}:
            from .project_local_work import invoke as local_invoke
            from .errors import AgentRuntimeError, build_error
            try:
                return local_invoke(workspace, context, method, arguments)
            except (ValueError, KeyError, OSError) as error:
                raise AgentRuntimeError(build_error("ProjectEvidenceIntegrityError", str(error),
                    recoverable=False, source="project." + method)) from error
        if method == "patch":
            result = workspace.patch(**arguments, task_id=context.get("todo_id"))
            if context.get('project_coordination') and result.get('status') == 'success':
                workspace._snapshot()  # Every issued local revision can be restored, even before its first check.
            return result
        if method != "check" or not context.get("project_coordination"):
            return getattr(workspace, method)(**arguments)
        with workspace.lock:
            from .project_candidates import retain_check
            from .errors import AgentRuntimeError, build_error

            result = workspace.check(**arguments)
            try:
                temporary = workspace.git and workspace.git.state['branches'][workspace.git.active]['kind'] == 'diagnostic'
                if not temporary and context.get("todo_id") not in (context.get("project_work_state") or {}).get(
                    "diagnostic_baselines", {}
                ):
                    retain_check(workspace, result)
                return result
            except (OSError, ValueError) as error:
                raise AgentRuntimeError(
                    build_error(
                        "ProjectEvidenceIntegrityError", str(error), recoverable=False, source="project.check"
                    )
                ) from error

    for name, (description, properties, required, method) in definitions.items():
        schema = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
        if method == 'patch':
            schema['oneOf'] = [{'type':'object', 'additionalProperties':False,
                'properties':{k:{} for k in ['path','expected_sha256',*fields]},
                'required':['path','expected_sha256',*fields]} for fields in (['before','after'], ['edits'])]
        if method == 'experiment':
            schema['oneOf'] = []
            for operation, fields in {
                'begin': ['question', 'change', 'observable', 'expectations', 'unclear_if'],
                'end': ['interpretation'], 'status': []}.items():
                optional = ['additional_observables'] if operation == 'begin' else ['promote','clean_candidate'] if operation == 'end' else []
                schema['oneOf'].append({'type':'object', 'additionalProperties':False,
                    'properties':{'operation':{'const':operation}, **{k:properties[k] for k in fields+optional}},
                    'required':['operation', *fields]})
        registry.register(ToolSpec(name=name, description=description,
            input_schema=schema,
            input_schema_factory=(lambda context, base=schema: experiment_schema(base, context))
                if method == 'experiment' else None,
            output_schema={"type": "object", "required": ["status"],
                "description":"Flat result object; failure or blocked results may omit success fields. Use passed for verification.",
                "properties":{key:{"type":kind} for key,kind in {"status":"string", **output_fields[method]}.items()}},
            permission_level="read" if method in {"inspect", "read", "accept"} else "write",
            required_capabilities=["hls.inspect"] if method in {"inspect", "read", "accept"} else ["hls.execute"],
            parallel_safe=method in {"inspect", "read"}, idempotent=method != "patch",
            model_view="project_" + method,
            dag_entrypoint=method == "accept",
            handler=lambda arguments, context, method=method: invoke(method, arguments, context)))
    # Scheduling marker: executable only by CodegenSpecialist's local loop.
    registry.register(ToolSpec(name="project.optimize", description="Assign iterative project repair/optimization to CodegenSpecialist, then project.accept to VerificationSpecialist.",
        recovery_stage="ToolProgramDecision",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False}, output_schema={"type": "object"},
        permission_level="write", handler=lambda arguments, context: {"status": "blocked", "reason": "Requires CodegenSpecialist task dispatch"}))
