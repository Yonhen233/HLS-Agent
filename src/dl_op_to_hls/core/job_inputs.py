"""Freeze queued task inputs and reconnect retries to the same durable session."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha256(path):
    """Hash potentially large model/source files with bounded memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot_input(task_input, workspace):
    """Freeze structured input and hash model or HLS source files."""
    root = Path(workspace).resolve()
    task = task_input
    if isinstance(task, str):
        candidate = root / task
        try:
            if candidate.is_file():
                task = json.loads(candidate.read_text(encoding="utf-8-sig"))
        except OSError:
            pass
    files = {}
    if isinstance(task, dict):
        for key in ("model_path", "hls_project_dir"):
            if not task.get(key):
                continue
            path = (root / task[key]).resolve()
            if not path.exists():
                raise FileNotFoundError(path)
            paths = [path] if path.is_file() else [p for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in {".cpp", ".cc", ".cxx", ".c", ".h", ".hh", ".hxx", ".hpp", ".inc", ".ipp", ".tpp", ".tcl"}
                and not any(part in {"solution1", ".git", ".autopilot", "sim", "syn"} for part in p.relative_to(path).parts)]
            for source in sorted(paths):
                files[str(source)] = _sha256(source)
    return {"task_input": task, "input_files": files, "input_workspace": str(root)}


def run_queued_task(agent, payload):
    """Validate frozen input and reconnect a job to its durable session."""
    from ..main_agent.workflow import run_task_llm, resume_task_llm
    if payload.get("input_workspace"):
        fresh = snapshot_input(payload["task_input"], payload["input_workspace"])
        if fresh["input_files"] != payload.get("input_files", {}):
            raise ValueError("Queued input file set or contents changed; submit a new job explicitly.")
    for filename, digest in payload.get("input_files", {}).items():
        path = Path(filename)
        if not path.is_file() or _sha256(path) != digest:
            raise ValueError(f"Queued input changed: {filename}; submit a new job explicitly.")
    session_id = f"queue_{payload['_job_id']}"
    try:
        session = agent.session_manager.get(session_id)
    except KeyError:
        session = None
    if session and session.get("active_checkpoint_id"):
        if session["status"] == "completed":
            saved = agent.session_manager.load_active_checkpoint(session_id)["state"]
            return {"run_id": saved["run_id"], "status": saved["status"], "session_id": session_id, "reconnected": True}
        state = resume_task_llm(session_id, agent=agent)
    else:
        state = run_task_llm(payload["task_input"], agent=agent, session_id=session_id)
    return {"run_id": state.run_id, "status": state.status,
            "selected_path": state.selected_path, "session_id": session_id}
