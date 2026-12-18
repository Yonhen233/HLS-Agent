"""Durable external jobs with transactional claims and detached worker ownership.

A controller crash leaves the worker and its process tree running. A deliberate
cancellation asks that worker to stop its owned tree. Unknown ownership never
causes an automatic duplicate launch. This is at-most-one active execution with
recoverable results, not an exactly-once claim about arbitrary external effects.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from .process_control import current_cancellation, run_process


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def process_identity(pid):
    """Distinguish a live process from PID reuse; None means it is gone."""
    if os.name == "nt":
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            if ctypes.get_last_error() == 87:
                return None
            raise OSError("Cannot inspect durable worker identity")
        try:
            exit_code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                raise OSError("Cannot inspect durable worker status")
            if exit_code.value != 259:
                return None
            stamps = [wintypes.FILETIME() for _ in range(4)]
            if not kernel.GetProcessTimes(handle, *(ctypes.byref(s) for s in stamps)):
                raise OSError("Cannot read durable worker creation time")
            return f"{pid}:{stamps[0].dwHighDateTime}:{stamps[0].dwLowDateTime}"
        finally:
            kernel.CloseHandle(handle)
    try:
        value = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if value[0] == "Z" else f"{pid}:{value[19]}"
    except FileNotFoundError:
        return None


class DurableProcessStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "jobs.sqlite3"
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, state TEXT NOT NULL, "
                       "manifest TEXT NOT NULL, pid INTEGER, identity TEXT, result TEXT, created REAL)")
            db.execute("CREATE TABLE IF NOT EXISTS attempts (job_id TEXT, attempt INTEGER, state TEXT, result TEXT, "
                       "PRIMARY KEY(job_id,attempt))")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=30000")
        return db

    def submit(self, command, *, cwd, inputs, timeout=900, shell=False):
        cwd = Path(cwd).resolve()
        identities = {str(Path(p).resolve()): file_hash(p) for p in inputs}
        executable = Path(command[0])
        if executable.is_file():
            identities[str(executable.resolve())] = file_hash(executable)
        manifest = {"command": list(command), "cwd": str(cwd), "inputs": identities,
                    "timeout": timeout, "shell": bool(shell), "protocol": 1}
        serialized = json.dumps(manifest, sort_keys=True)
        job_id = hashlib.sha256(serialized.encode()).hexdigest()
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO jobs(id,state,manifest,created) VALUES(?,?,?,?)",
                       (job_id, "pending", serialized, time.time()))
        return job_id

    def inspect(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        result = dict(row)
        result["manifest"] = json.loads(result["manifest"])
        if result["result"]:
            result["result"] = json.loads(result["result"])
        if result["state"] == "running" and process_identity(result["pid"]) != result["identity"]:
            with self.connect() as db:
                latest = db.execute("SELECT state,result FROM jobs WHERE id=?", (job_id,)).fetchone()
            result["state"] = latest["state"] if latest["state"] != "running" else "orphaned"
            result["result"] = json.loads(latest["result"]) if latest["result"] else None
        result['progress'] = self.progress(job_id, result)
        return result

    def progress(self, job_id, job):
        """Read bounded worker output; quiet logs are unknown progress, never a stop criterion."""
        import re
        stage, latest, marker_time = 'unknown', None, 0
        for suffix in ('stdout', 'stderr'):
            path = self.root / f'{job_id}.{suffix}'
            if not path.is_file():
                continue
            latest = max(latest or 0, path.stat().st_mtime)
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size - 65536))
                tail = stream.read().decode('utf-8', errors='replace')
            markers = list(re.finditer(r'(?:CSIM\s+212-|Starting C simulation|csynth_design|Starting synthesis|Finished C simulation|COSIM\s+212-)', tail, re.I))
            if markers and path.stat().st_mtime >= marker_time:
                marker = markers[-1].group().lower()
                stage = 'rtl_cosimulation' if 'cosim' in marker else 'csynth' if 'synth' in marker else 'csim'
                marker_time = path.stat().st_mtime
        saved = job.get('result') or {}
        start = saved.get('started_unix')
        return {'stage': stage, 'last_output_unix': latest, 'state': job['state'],
                'deadline_unix': start + job['manifest']['timeout'] if start is not None else None,
                'input_identity': hashlib.sha256(json.dumps(job['manifest']['inputs'], sort_keys=True).encode()).hexdigest(),
                'quiet_log_is_failure': False}

    def launch(self, job_id):
        job = self.inspect(job_id)
        if job["state"] in {"running", "finished", "cancelled", "timeout", "failed"}:
            return job
        if job["state"] == "orphaned":
            raise RuntimeError("Durable worker disappeared without a result; reconcile before retrying")
        with self.connect() as db:
            active = db.execute("SELECT id FROM jobs WHERE state='running' AND id != ?", (job_id,)).fetchone()
        if active:
            raise RuntimeError("Another durable job owns this working directory; wait before changing inputs")
        # Several controllers may launch pending workers. Only one worker can
        # claim the row, before any external effect, under BEGIN IMMEDIATE.
        command = [sys.executable, "-m", "dl_op_to_hls.core.durable_process", str(self.root), job_id]
        env = {k: v for k, v in os.environ.items() if not any(word in k.upper() for word in ("API_KEY", "SECRET", "TOKEN"))}
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        env["PYTHONIOENCODING"] = "utf-8"
        options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS} if os.name == "nt" else {"start_new_session": True}
        with (self.root / f"{job_id}.worker.log").open("ab") as log:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                     cwd=self.root, env=env, **options)
        return {**job, "launched_pid": child.pid}

    def wait(self, job_id, *, cancellation_token=None):
        started = time.monotonic()
        cancellation_sent = None
        while True:
            job = self.inspect(job_id)
            if job["state"] == "orphaned":
                raise RuntimeError("Durable worker lost; refusing duplicate execution")
            if job["state"] not in {"pending", "running"}:
                return job
            if cancellation_token and cancellation_token.cancelled:
                self.cancel(job_id)
                cancellation_sent = cancellation_sent or time.monotonic()
            if cancellation_sent and time.monotonic() - cancellation_sent > 15:
                raise RuntimeError("Cancellation acknowledgement pending; do not relaunch this job")
            if job["state"] == "pending" and time.monotonic() - started > 30:
                raise RuntimeError("Durable worker failed to claim job; inspect its worker log")
            time.sleep(0.1)

    def cancel(self, job_id):
        (self.root / f"{job_id}.cancel").write_text("cancel", encoding="utf-8")

    def resume_cancelled(self, job_id):
        """Retry only an acknowledged cancellation; archive every previous result."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None or row["state"] != "cancelled":
                return
            count = db.execute("SELECT count(*) FROM attempts WHERE job_id=?", (job_id,)).fetchone()[0]
            if count >= 3:
                raise RuntimeError("Durable cancellation restart budget exhausted")
            db.execute("INSERT INTO attempts VALUES(?,?,?,?)", (job_id, count + 1, row["state"], row["result"]))
            for suffix in ("stdout", "stderr"):
                source = self.root / f"{job_id}.{suffix}"
                if source.exists():
                    import shutil
                    shutil.copy2(source, self.root / f"{job_id}.attempt{count + 1}.{suffix}")
            (self.root / f"{job_id}.cancel").unlink(missing_ok=True)
            db.execute("UPDATE jobs SET state='pending',pid=NULL,identity=NULL,result=NULL WHERE id=?", (job_id,))

    def run_worker(self, job_id):
        identity = process_identity(os.getpid())
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute("UPDATE jobs SET state='running',pid=?,identity=? WHERE id=? AND state='pending' "
                                "AND NOT EXISTS (SELECT 1 FROM jobs WHERE state='running')",
                                (os.getpid(), identity, job_id))
            if cursor.rowcount != 1:
                return
        job = self.inspect(job_id)
        manifest = job["manifest"]
        stdout_path, stderr_path = self.root / f"{job_id}.stdout", self.root / f"{job_id}.stderr"
        cancel_path = self.root / f"{job_id}.cancel"
        class Cancellation:
            reason = "Durable job cancellation requested"
            @property
            def cancelled(self):
                return cancel_path.exists()
        state, result = "failed", {"job_id": job_id}
        started = time.time()
        with self.connect() as db:
            db.execute('UPDATE jobs SET result=? WHERE id=? AND identity=?',
                       (json.dumps({'job_id': job_id, 'started_unix': started}), job_id, identity))
        try:
            if any(not Path(p).is_file() or file_hash(p) != digest for p, digest in manifest["inputs"].items()):
                raise ValueError("Input changed before durable job execution")
            with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
                completed = run_process(manifest["command"], cwd=manifest["cwd"], stdout=out, stderr=err,
                    shell=manifest["shell"], timeout=manifest["timeout"], cancellation_token=Cancellation())
            if any(file_hash(p) != digest for p, digest in manifest["inputs"].items()):
                raise ValueError("Input changed while durable job was executing")
            state = "finished"
            result["returncode"] = completed.returncode
        except InterruptedError:
            state = "cancelled"
        except subprocess.TimeoutExpired:
            state = "timeout"
        except Exception as exc:
            result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        finished = time.time()
        result.update({"stdout": str(stdout_path), "stderr": str(stderr_path),
                       "started_unix": started, "finished_unix": finished,
                       "duration_seconds": finished - started})
        try:
            artifacts = [stdout_path, stderr_path]
            if state == "finished":
                artifacts += [p for p in Path(manifest["cwd"]).rglob("*")
                              if p.is_file() and p.suffix in {".rpt", ".xml"}]
            result["artifacts"] = {str(p): file_hash(p) for p in artifacts if p.is_file()}
        except OSError as exc:
            state = "failed"
            result["error"] = {"type": type(exc).__name__, "message": "Failed to commit build artifact hashes: " + str(exc)}
        # The worker records the result only after run_process has acknowledged
        # process-tree termination. SQLite commits result and state together.
        with self.connect() as db:
            db.execute("UPDATE jobs SET state=?,result=? WHERE id=? AND identity=?",
                       (state, json.dumps(result), job_id, identity))


def run_durable_process(command, *, cwd, timeout=900, shell=False, inputs=None, **kwargs):
    """Adapter-compatible synchronous wait over a controller-independent worker."""
    root = Path(cwd).resolve()
    if inputs is None:
        from .hls_inputs import collect_hls_inputs
        inputs = collect_hls_inputs(root)
    store = DurableProcessStore(root / ".durable_jobs")
    job_id = store.submit(command, cwd=root, inputs=inputs, timeout=timeout, shell=shell)
    token = current_cancellation()
    if token is None or not token.cancelled:
        store.resume_cancelled(job_id)
    from .hls_wait import await_job
    job = await_job(store, job_id, token)
    result = job["result"] or {}
    if any(not Path(p).is_file() or file_hash(p) != digest for p, digest in result.get("artifacts", {}).items()):
        raise RuntimeError("Durable result artifacts changed; refusing stale result reuse")
    out = Path(result["stdout"]).read_text(encoding="utf-8", errors="replace") if result.get("stdout") else ""
    err = Path(result["stderr"]).read_text(encoding="utf-8", errors="replace") if result.get("stderr") else ""
    if job["state"] == "timeout":
        raise subprocess.TimeoutExpired(command, timeout, output=out, stderr=err)
    if job["state"] == "cancelled":
        raise InterruptedError("Durable external job was cancelled")
    if job["state"] != "finished":
        raise RuntimeError(f"Durable external job failed: {result.get('error')}")
    return subprocess.CompletedProcess(command, result["returncode"], out, err)


if __name__ == "__main__":
    DurableProcessStore(sys.argv[1]).run_worker(sys.argv[2])
