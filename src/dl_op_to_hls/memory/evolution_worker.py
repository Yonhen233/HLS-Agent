"""One isolated real evaluation arm for evolution and memory-ablation runners."""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path

from ..core.job_inputs import snapshot_input
from ..db.database import ClosingConnection
from .experience import digest


def main(request_path):
    """Run one evaluation arm against an isolated memory snapshot and output directory."""
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    root = Path(request["output"])
    if snapshot_input(request["task"], request["workspace"]) != request["frozen_input"]:
        raise ValueError("Evaluation inputs changed after suite freeze")
    marker = root / 'worker_context.json'
    identity = digest(request)
    session_id = 'evaluation_' + identity[:32]
    if marker.exists():
        if json.loads(marker.read_text(encoding='utf-8'))['request_hash'] != identity:
            raise ValueError('Cannot resume an evaluation worker with changed inputs')
    else:
        source_path = Path(request['memory_snapshot'])
        wal = Path(str(source_path) + '-wal')
        if not wal.exists() or wal.stat().st_size == 0:
            # Parent-owned frozen snapshots are closed and immutable. Native copying
            # avoids a costly page-by-page backup for each isolated evaluation arm.
            shutil.copyfile(source_path, root / 'metadata.db')
        else:
            with sqlite3.connect(source_path, factory=ClosingConnection) as source, sqlite3.connect(root / "metadata.db", factory=ClosingConnection) as target:
                source.backup(target)
        marker.write_text(json.dumps({'request_hash': identity, 'session_id': session_id}), encoding='utf-8')
    from ..main_agent.agent import MainAgent
    from ..main_agent.workflow import run_task_llm, resume_task_llm
    from ..main_agent.state import AgentState
    agent = MainAgent(request["workspace"], console=False)
    try:
        # Mutable memory/indices stay inside each arm. Both start from one snapshot.
        from ..rag.vector_index import FaissHNSWIndex
        engine = agent.rag_memory.semantic_engine
        if engine.vector_index is not None:
            engine.vector_index = FaissHNSWIndex(root / "rag.faiss", model_id=engine.vector_index.model_id)
        if request["guidance"].get("schema_version", 0) >= 4 or request.get("candidate_bundle") is not None:
            agent.evolution_manager.install_candidate_bundle(request["guidance"], request.get("candidate_bundle"))
        agent.evolution_guidance_override = request["guidance"]
        try:
            session = agent.session_manager.get(session_id)
        except KeyError:
            session = None
        if session and session.get('active_checkpoint_id'):
            if session['status'] == 'completed':
                state = AgentState.from_dict(agent.session_manager.load_active_checkpoint(session_id)['state'])
            else:
                state = resume_task_llm(session_id, agent=agent)
        else:
            state = run_task_llm(request["task"], agent=agent, session_id=session_id)
        directory = agent.config.runs_root / state.run_id
        result = {"state_path": str(directory / "state.json"), "budget_path": str(directory / "run_budget.json"),
                  "trace_path": str(directory / "trace.jsonl"), "run_id": state.run_id,
                  "retrieval_diagnostics": engine.diagnostics("evaluation")}
        (root / "result.json").write_text(json.dumps(result), encoding="utf-8")
    finally:
        agent.close()


if __name__ == "__main__":
    main(sys.argv[1])
