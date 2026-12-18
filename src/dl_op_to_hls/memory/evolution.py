"""Bounded, offline experience evolution with paired evaluation and rollback.

No generated Python, tool permissions, verifier or acceptance criteria are mutable.
The only release surface is additive, task-scoped guidance built from real runs.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .experience import (applicability, build_experience_card, digest, file_digest,
                         task_fingerprint, verified_state)
from .guidance_selection import merge_rules, select_guidance, effective_guidance_digest
from .evolution_metrics import POLICY, compare_pair, summarize_split
from ..core.goal_contract import CompletionGate, GoalContractBuilder
from ..core.job_inputs import snapshot_input
from ..core.independent_oracle import reference_is_current
from ..core.process_control import run_process
from ..db.database import ClosingConnection
from ..main_agent.state import AgentState


def _json(value):
    """Serialize a stable, readable evolution payload."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _now():
    """Return an audit timestamp in UTC."""
    return datetime.now(timezone.utc).isoformat()


def _write(path, value):
    """Persist an evaluation artifact in its isolated directory."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(_json(value), encoding="utf-8")


def _raw_report(state):
    """Reparse synthesis evidence and enforce the requested clock target."""
    from ..tools.report_parser import parse_csynth_report_file
    report_state = state.get("report")
    receipt = report_state.get("evidence_receipt") if isinstance(report_state, dict) else None
    assessment = receipt.get("evidence_assessment") if isinstance(receipt, dict) else None
    path = assessment.get("artifact_path") if isinstance(assessment, dict) else None
    if not isinstance(path, str) or not path:
        raise ValueError("Current synthesis report evidence is missing")
    report = parse_csynth_report_file(path)
    report['evidence_receipt'] = state['report']['evidence_receipt']
    target = (state.get("task", {}).get("target") or {}).get("clock_period")
    actual = (report.get("timing") or {}).get("target_ns")
    if target is not None and (actual is None or not math.isclose(float(target), float(actual), rel_tol=1e-6)):
        raise ValueError("Synthesis clock target does not match the frozen task")
    return report


def harness_fingerprint(workspace):
    """Fingerprint executable policy, configuration and nonsecret runtime settings."""
    root = Path(workspace)
    files = {}
    for directory in ("src", "config", "configs", "prompts", "skills", "docs"):
        for path in sorted((root / directory).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".json", ".yaml", ".yml", ".md", ".sql", ".txt", ".jinja2", ".j2", ".cpp", ".h", ".tcl"}:
                files[str(path.relative_to(root))] = file_digest(path)
    for filename in ("permissions.yaml", "pyproject.toml", "requirements.txt", "uv.lock"):
        if (root / filename).is_file():
            files[filename] = file_digest(root / filename)
    config = {k: v for k, v in os.environ.items() if k.startswith("DL_OP_TO_HLS_")
              and not any(word in k for word in ("KEY", "SECRET", "PASSWORD")) and not k.endswith("_TOKEN")
              and k not in {"DL_OP_TO_HLS_RUNS_ROOT", "DL_OP_TO_HLS_DB_PATH"}}
    return digest({"files": files, "runtime": config})


class EvolutionManager:
    """Distill bounded experience rules and gate their deployment with paired evidence."""
    def __init__(self, database, workspace, runs_root):
        """Bind the release store to the workspace and its run evidence root."""
        self.database = database
        self.workspace = Path(workspace).resolve()
        self.runs_root = Path(runs_root).resolve()

    def _fingerprint(self):
        """Bind evaluation to stable Harness and model, prompt and skill release routes."""
        with self.database.connect() as connection:
            routes = [dict(row) for row in connection.execute("SELECT * FROM release_routes ORDER BY component_type,component_name")]
            releases = [dict(row) for row in connection.execute("SELECT * FROM agent_releases ORDER BY component_type,component_name,version")]
        if any(row["canary_percent"] for row in routes):
            raise ValueError("Pin model/prompt/skill releases before paired evaluation; active canaries are unsupported")
        return digest({"harness": harness_fingerprint(self.workspace), "routes": routes, "releases": releases})

    def status(self):
        """Read the active route and available immutable candidate/evaluation identifiers."""
        with self.database.connect() as connection:
            route = dict(connection.execute("SELECT * FROM evolution_route WHERE id=1").fetchone())
            route["candidates"] = [dict(row) for row in connection.execute("SELECT version,created_at FROM evolution_candidates ORDER BY created_at DESC")]
            route["evaluations"] = [dict(row) for row in connection.execute("SELECT evaluation_id,candidate_version,created_at FROM evolution_evaluations ORDER BY created_at DESC")]
        return route

    def get(self, version):
        """Load a candidate and verify its content-addressed identity."""
        if version is None:
            return {"rules": [], "sources": []}
        with self.database.connect() as connection:
            row = connection.execute("SELECT payload_json FROM evolution_candidates WHERE version=?", (version,)).fetchone()
        if row is None:
            raise KeyError(version)
        payload = json.loads(row[0])
        if digest(payload) != version:
            raise ValueError("Evolution candidate integrity check failed")
        return payload

    def propose(self, run_dirs=None):
        """Aggregate independent verified tasks while preserving active guidance rules."""
        base_version = self.status()["active_version"]
        previous = self.get(base_version)
        if not run_dirs:
            with self.database.connect() as connection:
                rows = connection.execute("""SELECT source_run_id, MAX(id) AS latest FROM memory_items
                    WHERE status='active' AND deleted_at IS NULL AND source_run_id IS NOT NULL
                    AND memory_type IN ('experience_card','verified_implementation','parameter_experience')
                    GROUP BY source_run_id ORDER BY latest DESC""").fetchall()
            run_dirs = [self.runs_root / row["source_run_id"] for row in rows
                        if (self.runs_root / row["source_run_id"] / "state.json").is_file()]
        method_groups = defaultdict(dict)
        sources = {}
        for directory in run_dirs:
            root = Path(directory).resolve()
            if self.runs_root not in root.parents:
                raise ValueError("Experience must belong to this workspace's runs directory")
            state_path = root / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            card = build_experience_card(state, root)["value"]
            if (not card["verified"] or not reference_is_current(state, root)
                    or not card.get("provenance", {}).get("trace_sha256")):
                continue
            if state.get("selected_path") != "llm_candidate_path":
                continue
            measured = _raw_report(state)
            if measured.get("resource_feasible") is not True or (measured.get("timing") or {}).get("met") is not True:
                continue
            scope = card["applicability"]
            if not scope.get("op_type"):
                continue  # v1 deliberately limits generalization to explicit operators.
            fingerprint = card["task_fingerprint"]
            sources[fingerprint] = {"run_dir": str(root), "state_sha256": file_digest(state_path),
                                    "trace_sha256": card["provenance"]["trace_sha256"],
                                    "task_fingerprint": fingerprint, "family": card["family"]}
            for method in card.get("methods", []):
                if method.get("evidence_grade") not in {"verified_method", "verified_observation"}:
                    continue
                action = {k: v for k, v in method["action"].items() if k != "observed_contract"}
                key = digest({"scope": method["scope"], "action": action})
                method_groups[key][fingerprint] = {"scope": method["scope"], "action": action,
                    "evidence_refs": method["evidence_refs"], "trigger": method["trigger"],
                    "failures": card.get("failure_signatures", []), "observation": {
                        "input_shape": state["task"].get("input_shape") or [],
                        "latency_cycles": (card["report"].get("latency") or {}).get("max_cycles"),
                        "ii_cycles": (card["report"].get("interval") or {}).get("max_ii")}}
        rules, used = [], set()
        for key in sorted(method_groups):
            group = method_groups[key]
            first = next(iter(group.values()))
            rules.append({"applicability": {} if first["scope"].get("kind") else first["scope"], "transfer_scope": first["scope"],
                "method": {"trigger": first["trigger"], "action": first["action"],
                           "evidence_refs": [ref for item in group.values() for ref in item["evidence_refs"]],
                           "causal_improvement_proven": False},
                "supporting_tasks": len(group), "source_tasks": sorted(group),
                "recurring_failures": sorted({failure for item in group.values() for failure in item["failures"]}),
                "observations": [item["observation"] for item in group.values()], "requested_configuration_in_verified_runs": {}})
            used.update(group)
        if not rules:
            raise ValueError("No independently verified implementation or method has current Trace evidence")
        combined = merge_rules(previous["rules"] + rules)
        all_sources = {source["task_fingerprint"]: source for source in previous["sources"]}
        all_sources.update({key: sources[key] for key in used})
        payload = {"schema_version": 3, "base_version": base_version, "surface": "advisory_experience", "rules": combined,
                   "sources": [all_sources[key] for key in sorted(all_sources)]}
        version = digest(payload)
        with self.database.connect() as connection:
            connection.execute("INSERT OR IGNORE INTO evolution_candidates VALUES (?,?,?)", (version, _json(payload), _now()))
            connection.commit()
        return {"version": version, **payload}

    def candidate_bundle(self, candidate):
        """Seal exactly the private candidate ancestry needed by an isolated worker."""
        if candidate.get("schema_version", 0) < 4:
            return None
        records, seen, current = [], set(), candidate
        while current:
            payload = {key: value for key, value in current.items() if key != "version"}
            version = digest(payload)
            if current.get("version", version) != version or version in seen:
                raise ValueError("Invalid or cyclic candidate ancestry")
            seen.add(version)
            records.append({"version": version, "payload": payload})
            current = self.get(payload["parent_candidate"]) if payload.get("parent_candidate") else None
        self._check_sources(candidate)
        return {"schema_version": 1, "head_version": records[0]["version"], "candidates": records}

    def install_candidate_bundle(self, candidate, bundle):
        """Validate ancestry and current evidence before importing private versions, without routing."""
        if candidate.get("schema_version", 0) < 4:
            if bundle is not None:
                raise ValueError("Unexpected candidate ancestry bundle")
            return
        if not isinstance(bundle, dict) or bundle.get("schema_version") != 1:
            raise ValueError("Procedural candidate requires an ancestry bundle")
        head = digest({key: value for key, value in candidate.items() if key != "version"})
        if bundle.get("head_version") != head or candidate.get("version", head) != head:
            raise ValueError("Candidate ancestry head mismatch")
        ancestors = {}
        for item in bundle.get("candidates", []):
            version, payload = item["version"], item["payload"]
            if digest(payload) != version or version in ancestors:
                raise ValueError("Candidate ancestry integrity mismatch")
            ancestors[version] = payload
        required, version = set(), head
        while version:
            if version in required or version not in ancestors:
                raise ValueError("Incomplete or cyclic candidate ancestry")
            required.add(version)
            version = ancestors[version].get("parent_candidate")
        if required != set(ancestors):
            raise ValueError("Unrelated versions in candidate ancestry bundle")
        for payload in ancestors.values():
            self._check_sources(payload, ancestors=ancestors)
        with self.database.connect() as connection:
            for version, payload in ancestors.items():
                row = connection.execute("SELECT payload_json FROM evolution_candidates WHERE version=?", (version,)).fetchone()
                if row is not None and json.loads(row[0]) != payload:
                    raise ValueError("Existing private candidate changed")
                connection.execute("INSERT OR IGNORE INTO evolution_candidates VALUES (?,?,?)", (version, _json(payload), _now()))
            connection.commit()

    def _check_sources(self, candidate, *, ancestors=None):
        """Reject changed source runs or invalidated functional/synthesis evidence."""
        ancestry, seen = candidate, set()
        while ancestry:
            identity = digest({key: value for key, value in ancestry.items() if key != "version"})
            if identity in seen:
                raise ValueError("Cyclic candidate ancestry")
            seen.add(identity)
            for key in ("learning_evidence", "feedback_evidence"):
                manifest = ancestry.get(key)
                if manifest and (not Path(manifest["path"]).is_file() or file_digest(manifest["path"]) != manifest["sha256"]):
                    raise ValueError("Procedural learning evidence changed")
            parent = ancestry.get("parent_candidate")
            ancestry = (ancestors[parent] if ancestors is not None else self.get(parent)) if parent else None
        mathematical = set()
        for source in candidate["sources"]:
            root = Path(source["run_dir"])
            state = json.loads((root / "state.json").read_text(encoding="utf-8"))
            if (file_digest(root / "state.json") != source["state_sha256"]
                    or file_digest(root / "trace.jsonl") != source["trace_sha256"]
                    or task_fingerprint(state["task"]) != source["task_fingerprint"]
                    or not verified_state(state, root) or not reference_is_current(state, root)):
                raise ValueError("Source experience changed or its evidence is no longer valid")
            from .procedural import mathematical_fingerprint
            mathematical.add(mathematical_fingerprint(state["task"]))
        for rule in candidate.get("rules", []):
            if rule.get("support_unit") == "distinct_mathematical_problem" and (
                    not set(rule["source_tasks"]).issubset(mathematical)
                    or rule["supporting_tasks"] != len(set(rule["source_tasks"]))):
                raise ValueError("Procedural support is not backed by distinct source problems")

    def distill(self, run_dirs, client, *, parent_version=None, output_dir=None, feedback=None):
        """Create a private procedural delta; preserve the full learning account and raw sources."""
        from .procedural import ProcedureDistiller, learning_packets
        packets = []
        for directory in run_dirs:
            root = Path(directory).resolve()
            if self.runs_root not in root.parents:
                raise ValueError("Procedure learning sources must belong to the runs root")
            packets.extend(learning_packets(root))
        if not packets:
            raise ValueError("No current independently verified implementation recipe or repair")
        base = self.status()["active_version"]
        previous = self.get(parent_version if parent_version is not None else base)
        if previous.get("base_version", base) != base:
            raise ValueError("Procedure parent was derived from another active baseline")
        self._check_sources(previous)
        root = Path(output_dir).resolve() if output_dir else self.runs_root / "procedure_learning" / ("learn_" + uuid.uuid4().hex)
        if self.runs_root not in root.parents:
            raise ValueError("Learning output must belong to the isolated runs root")
        if (root / "result.json").is_file():
            old = json.loads((root / "result.json").read_text(encoding="utf-8"))
            payload = self.get(old["version"])
            if payload.get("parent_candidate") != parent_version or old["source_packet_ids"] != sorted({p["id"] for p in packets}):
                raise ValueError("Completed learning inputs changed")
            self._check_sources(payload)
            return {"version": old["version"], **payload, "learning_result_path": str(root / "result.json")}
        if root.exists() and any(root.iterdir()):
            raise ValueError("Incomplete learning attempt exists; preserve its billed usage and inspect it before continuing")
        root.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        (root / "trace.jsonl").write_text("", encoding="utf-8")
        _write(root / "sources.json", packets)
        if feedback:
            _write(root / "feedback.json", feedback)
        from ..core.hooks import HookManager
        hooks = HookManager()
        def record(event):
            """Keep model requests, usage and failures outside the production database."""
            with (root / "trace.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(_json({"ts": _now(), **event}) + "\n")
        # HookManager handlers receive the event payload; subscribe explicitly to
        # the accounting and diagnostics needed to reconstruct every paid request.
        for name in ("LLMCallStarted", "LLMRequestStarted", "LLMUsageRecorded", "LLMCallFinished",
                     "LLMCallFailed", "LLMJsonRepairStarted", "LLMJsonRepairFinished"):
            hooks.register(name, lambda event, name=name: record({"event": name, **event}))
        old_context = client.context
        from ..core.budgets import RunBudget
        config = getattr(client, "config", None)
        budget = RunBudget(max_llm_calls=getattr(config, "max_llm_calls", 30),
                           max_total_tokens=getattr(config, "max_total_tokens", 120000))
        client.set_context({"run_id": root.name, "run_dir": str(root), "hooks": hooks, "run_budget": budget})
        try:
            result = ProcedureDistiller(client).distill(packets, previous, feedback=feedback)
        except BaseException as exc:
            _write(root / "failure.json", {"error_type": type(exc).__name__, "automatic_resume": False})
            raise
        finally:
            _write(root / "run_budget.json", budget.to_dict())
            client.set_context(old_context)
        candidate = result.pop("candidate")
        sources = {source["task_fingerprint"]: source for source in previous.get("sources", [])}
        for packet in packets:
            directory = Path(packet["run_dir"])
            sources[packet["task_fingerprint"]] = {"run_dir": str(directory),
                "state_sha256": file_digest(directory / "state.json"), "trace_sha256": file_digest(directory / "trace.jsonl"),
                "task_fingerprint": packet["task_fingerprint"],
                "mathematical_fingerprint": packet["mathematical_fingerprint"],
                "family": packet["task"].get("evaluation_family") or packet["task_fingerprint"]}
        payload = {**candidate, "base_version": base, "surface": "advisory_experience",
                   "parent_candidate": parent_version, "sources": [sources[key] for key in sorted(sources)],
                   "learning_evidence": {"path": str(root / "sources.json"), "sha256": file_digest(root / "sources.json")}}
        if feedback:
            payload["feedback_evidence"] = {"path": str(root / "feedback.json"), "sha256": file_digest(root / "feedback.json")}
        payload["learning_accounting"] = {key: {"path": str(root / name), "sha256": file_digest(root / name)}
                                          for key, name in (("trace", "trace.jsonl"), ("budget", "run_budget.json"))}
        payload["learning_accounting"]["wall_seconds"] = time.monotonic() - started
        version = digest(payload)
        with self.database.connect() as connection:
            connection.execute("INSERT OR IGNORE INTO evolution_candidates VALUES (?,?,?)", (version, _json(payload), _now()))
            connection.commit()
        _write(root / "result.json", {**result, "version": version, "path": str(root),
                                      "source_manifest": payload["learning_evidence"]})
        return {"version": version, **payload, "learning_result_path": str(root / "result.json")}

    def review(self, evaluation_id, client, *, output_dir=None):
        """Propose revisions from recomputed development outcomes; no credit from self-reports."""
        with self.database.connect() as connection:
            row = connection.execute("SELECT * FROM evolution_evaluations WHERE evaluation_id=?", (evaluation_id,)).fetchone()
        if row is None:
            raise KeyError(evaluation_id)
        payload = json.loads(row["payload_json"])
        if digest(payload) != row["payload_hash"] or payload["suite_hash"] != digest(payload["suite"]):
            raise ValueError("Development feedback integrity check failed")
        if payload["suite"].get("purpose") != "development":
            raise ValueError("Release test outcomes cannot be fed back into candidate learning")
        if self._fingerprint() != payload["harness_fingerprint"]:
            raise ValueError("Development Harness changed; feedback requires its original frozen environment")
        verdict = self._judge(payload)
        candidate = self.get(payload["candidate"])
        self._check_sources(candidate)
        from .procedural import facts
        cases = {case["id"]: case for case in payload["suite"]["cases"]}
        exposures = {(value["case"], value["repeat"]): value for value in
                     (verdict["procedural_audit"] or {}).get("records", [])}
        comparisons = json.loads(_json(verdict["paired_comparisons"]))
        for values in comparisons.values():
            for value in values:
                value["task_facts"] = facts(cases[value["case"]]["task"])
                value["delivered_rule_ids"] = exposures.get((value["case"], value["repeat"]), {}).get("delivered_rule_ids", [])
                value['application_observations'] = exposures.get((value['case'], value['repeat']), {}).get('applications', [])
                value['feedback_scope'] = ('candidate_pair_with_code_binding' if value['application_observations'] else
                                           'candidate_pair_without_checked_code_application')
                value["rule_attribution"] = "exposure_association_only"
        feedback = {"evaluation_id": evaluation_id, "evaluation_payload_sha256": row["payload_hash"],
                    "paired_comparisons": comparisons,
                    "procedural_audit": verdict["procedural_audit"],
                    "attribution": "candidate_version_only; individual rule causality unproven"}
        return self.distill([source["run_dir"] for source in candidate["sources"]], client,
                            parent_version=payload["candidate"], output_dir=output_dir, feedback=feedback)

    def guidance(self, task, candidate=None, *, failure=None, experimental=None, defer_packing=False):
        """Select advice by task fit and marginal evidence value within a token budget."""
        experimental = candidate is not None if experimental is None else experimental
        if candidate is None:
            version = self.status()["active_version"]
            candidate = self.get(version)
        else:
            version = candidate.get("version") or digest(candidate)
        if candidate.get("schema_version", 0) >= 4:
            self._check_sources(candidate)
        budget = max(0, int(os.environ.get("DL_OP_TO_HLS_EXPERIENCE_TOKEN_BUDGET", "1500")))
        if defer_packing and 'DL_OP_TO_HLS_EXPERIENCE_TOKEN_BUDGET' not in os.environ:
            budget = None
        guidance, self.last_selection = select_guidance(task, candidate["rules"], version, budget, failure)
        for item in guidance:
            item["evaluation_status"] = "experimental_candidate" if experimental else "released"
        return guidance

    def _validate_suite(self, candidate, suite):
        """Freeze inputs and reject duplicate, leaking or uncovered evaluation cases."""
        if suite.get("protocol") == "procedure-transfer-v1":
            from .procedure_evaluation import validate_suite
            frozen = validate_suite(candidate, suite, self.workspace)
            if frozen["purpose"] == "release":
                used = set()
                with self.database.connect() as connection:
                    for row in connection.execute("SELECT payload_json,payload_hash FROM evolution_evaluations"):
                        old = json.loads(row["payload_json"])
                        if digest(old) != row["payload_hash"]:
                            raise ValueError("Historical development evaluation integrity failed")
                        if old["suite"].get("purpose") == "development":
                            used.update(task_fingerprint(case["task"]) for case in old["suite"]["cases"])
                if any(task_fingerprint(case["task"]) in used for case in frozen["cases"]):
                    raise ValueError("Development tasks cannot be relabeled as independent release tests")
            return frozen
        cases = suite.get("cases") or []
        if len(cases) < 6 or int(suite.get("repeats", 2)) < 2:
            raise ValueError("Require >=6 cases (>=3 heldout, >=3 regression) and >=2 repetitions")
        trained = {s["task_fingerprint"] for s in candidate["sources"]}
        trained_families = {s["family"] for s in candidate["sources"]}
        seen, ids, families = set(), set(), {"heldout": set(), "regression": set()}
        normalized = []
        for case in cases:
            frozen = snapshot_input(case["task"], self.workspace)
            task = frozen["task_input"]
            if not isinstance(task, dict) or not case.get("family") or case.get("split") not in families:
                raise ValueError("Each case needs a structured task, family and heldout/regression split")
            fp = task_fingerprint(task)
            if fp in seen or fp in trained or case["family"] in trained_families or case["id"] in ids:
                raise ValueError("Duplicate case or proposal/evaluation leakage")
            if not self.guidance(task, candidate) and not case.get("expect_abstain"):
                raise ValueError("Evaluation case is outside the candidate's applicability")
            ids.add(case["id"])
            seen.add(fp)
            families[case["split"]].add(case["family"])
            normalized.append({**case, "task": task, "frozen_input": frozen})
        if families["heldout"] & families["regression"]:
            raise ValueError("Heldout and regression families must be disjoint")
        if any(sum(c["split"] == split for c in cases) < 3 for split in families):
            raise ValueError("Require at least 3 cases in each split")
        for rule in candidate["rules"]:
            from .context import compatible
            if not any(compatible(case["task"], rule.get("transfer_scope") or rule["applicability"]) for case in normalized):
                raise ValueError("Evaluation must cover every retained and new rule's applicability")
        return {"cases": normalized, "repeats": int(suite.get("repeats", 2))}

    def evaluate(self, version, suite, *, timeout=1800):
        """Execute isolated baseline/candidate arms sequentially and record the verdict."""
        candidate = self.get(version)
        self._check_sources(candidate)
        frozen = self._validate_suite(candidate, suite)
        route = self.status()
        if candidate.get("base_version") != route["active_version"]:
            raise ValueError("Candidate was derived from another active baseline; propose again")
        baseline = self.get(route["active_version"])
        changed_cases = [case["id"] for case in frozen["cases"]
                         if effective_guidance_digest(self.guidance(case["task"], candidate))
                         != effective_guidance_digest(self.guidance(case["task"], baseline))]
        if frozen.get("protocol") == "procedure-transfer-v1":
            from .procedure_evaluation import changed_rule_ids
            if changed_rule_ids(candidate, baseline):
                changed_cases = [case["id"] for case in frozen["cases"]]
        if not changed_cases:
            raise ValueError("Candidate produces identical effective guidance on every evaluation case")
        evaluation_id = "evo_" + uuid.uuid4().hex
        root = self.runs_root / "evolution" / evaluation_id
        root.mkdir(parents=True)
        fingerprint = self._fingerprint()
        seed = root / "memory_snapshot.db"
        with self.database.connect() as source, sqlite3.connect(seed, factory=ClosingConnection) as target:
            source.backup(target)
        memory_digest = file_digest(seed)
        # Reject known evaluation examples in persistent memory, not just proposal sources.
        eval_fps = {task_fingerprint(c["task"]) for c in frozen["cases"]}
        eval_families = {c["family"] for c in frozen["cases"]}
        with sqlite3.connect(seed, factory=ClosingConnection) as db:
            for (value_json,) in db.execute("SELECT value_json FROM memory_items"):
                value = json.loads(value_json)
                task = value.get("task") or {}
                if task and (task_fingerprint(task) in eval_fps or (frozen.get("protocol") != "procedure-transfer-v1"
                        and task.get("evaluation_family") in eval_families)):
                    raise ValueError("Evaluation task already appears in historical memory; use unseen cases")
        records = []
        for repeat in range(frozen["repeats"]):
            for index, case in enumerate(frozen["cases"]):
                pair = {"case": case["id"], "family": case["family"], "split": case["split"], "repeat": repeat}
                # Alternate order to reduce temporal/provider drift. No parallel hypotheses.
                arms = [("baseline", baseline), ("candidate", candidate)]
                if (repeat + index) % 2:
                    arms.reverse()
                for arm, guidance in arms:
                    if file_digest(seed) != memory_digest:
                        raise ValueError("Frozen memory snapshot changed during evaluation")
                    directory = root / f"{repeat}_{index}_{arm}"
                    directory.mkdir()
                    request = {"workspace": str(self.workspace), "output": str(directory),
                               "memory_snapshot": str(seed), "task": case["task"],
                               "frozen_input": case["frozen_input"], "guidance": guidance,
                               "candidate_bundle": self.candidate_bundle(guidance)}
                    _write(directory / "request.json", request)
                    env = dict(os.environ)
                    env["DL_OP_TO_HLS_RUNS_ROOT"] = str(directory / "runs")
                    env["DL_OP_TO_HLS_DB_PATH"] = str(directory / "metadata.db")
                    env["DL_OP_TO_HLS_MOCK_TOOLS"] = "0"
                    env["DL_OP_TO_HLS_MOCK_VIVADO"] = "0"
                    env["DL_OP_TO_HLS_MOCK_HLS4ML"] = "0"
                    with (directory / "worker.stdout").open("w", encoding="utf-8") as stdout, (directory / "worker.stderr").open("w", encoding="utf-8") as stderr:
                        run_process([sys.executable, "-m", "dl_op_to_hls.memory.evolution_worker", str(directory / "request.json")],
                                    cwd=self.workspace, env=env, timeout=timeout, stdout=stdout, stderr=stderr, check=True)
                    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
                    if any(directory not in Path(result[key]).resolve().parents for key in ("state_path", "budget_path", "trace_path")):
                        raise ValueError("Worker returned evidence outside its isolated output directory")
                    pair[arm] = {"state_path": result["state_path"], "state_sha256": file_digest(result["state_path"]),
                                 "budget_path": result["budget_path"], "budget_sha256": file_digest(result["budget_path"]),
                                 "trace_path": result["trace_path"], "trace_sha256": file_digest(result["trace_path"])}
                records.append(pair)
        if fingerprint != self._fingerprint():
            raise ValueError("Harness changed during evaluation; results cannot authorize a release")
        if file_digest(seed) != memory_digest:
            raise ValueError("Frozen memory snapshot changed during evaluation")
        payload = {"candidate": version, "baseline": route["active_version"], "route_revision": route["revision"],
                   "harness_fingerprint": fingerprint, "suite": frozen, "suite_hash": digest(frozen),
                   "policy": POLICY, "changed_guidance_cases": changed_cases,
                   "memory_snapshot_path": str(seed), "memory_snapshot_sha256": memory_digest, "records": records}
        if frozen.get("protocol") == "procedure-transfer-v1":
            from .procedure_evaluation import learning_cost
            payload["learning_overhead"] = learning_cost(candidate, baseline, self.get)
        verdict = self._judge(payload)
        with self.database.connect() as connection:
            connection.execute("INSERT INTO evolution_evaluations VALUES (?,?,?,?,?)",
                               (evaluation_id, version, _json(payload), digest(payload), _now()))
            connection.commit()
        _write(root / "evaluation.json", {**payload, "verdict": verdict})
        return {"evaluation_id": evaluation_id, **verdict, "path": str(root / "evaluation.json")}

    def _outcome(self, record, *, allow_partial=False):
        """Recompute acceptance, PPA and provider token usage from pinned artifacts."""
        for kind in ("state", "budget", "trace"):
            if file_digest(record[kind + "_path"]) != record[kind + "_sha256"]:
                raise ValueError("Evaluation artifact changed")
        path = Path(record["state_path"])
        state = json.loads(path.read_text(encoding="utf-8"))
        contract = GoalContractBuilder().build(state["task"])
        gate = CompletionGate().evaluate(AgentState.from_dict(state), contract, state.get("evidence_receipts"))
        report = state.get("report") or {}
        proven = verified_state(state, path.parent) and reference_is_current(state, path.parent)
        metrics = {}
        if proven:
            # Reparse the pinned raw report. State flags cannot substitute for PPA.
            report = _raw_report(state)
            measured_state = AgentState.from_dict({**state, "report": report})
            gate = CompletionGate().evaluate(measured_state, contract, state.get("evidence_receipts"))
            for section, keys in {"latency": ("max_cycles",), "interval": ("max_ii",),
                                  "resources": ("bram", "dsp", "ff", "lut"), "timing": ("estimated_ns",)}.items():
                for key in keys:
                    value = (report.get(section) or {}).get(key)
                    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                        raise ValueError(f"Missing measured PPA field: {section}.{key}")
                    metrics[f"{section}.{key}"] = value
            available = report.get("resource_available") or {}
            if any(not isinstance(available.get(key), (int, float)) or available[key] <= 0 for key in ("bram", "dsp", "ff", "lut")):
                raise ValueError("Measured target resource capacities are required")
            metrics["resource_pressure"] = sum(metrics[f"resources.{key}"] / available[key] for key in ("bram", "dsp", "ff", "lut")) / 4
        passed = (proven and gate["passed"] and report.get("resource_feasible") is True
                  and (report.get("timing") or {}).get("met") is True)
        budget = json.loads(Path(record["budget_path"]).read_text(encoding="utf-8"))
        values = [budget.get("input_tokens"), budget.get("output_tokens")]
        valid_budget = all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values)
        if (not valid_budget or sum(values) <= 0) and not allow_partial:
            raise ValueError("Measured nonzero token usage is required")
        calls, usage, timestamps, tool_calls = set(), {}, [], 0
        with Path(record["trace_path"]).open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("ts"):
                    timestamps.append(datetime.fromisoformat(event["ts"].replace("Z", "+00:00")))
                tool_calls += int(event.get("event") == "PreToolUse")
                if event.get("event") == "LLMRequestStarted":
                    calls.add(event.get("request_id"))
                if event.get("event") == "LLMUsageRecorded":
                    if event.get("token_source") != "provider":
                        raise ValueError("Estimated token usage cannot authorize evolution")
                    if event.get("request_id") in usage:
                        raise ValueError("Duplicate provider usage receipt")
                    usage[event.get("request_id")] = event
        complete = bool(calls and None not in calls and calls == set(usage))
        if not complete and not allow_partial:
            raise ValueError("Incomplete provider usage ledger")
        budget_matches = [sum(event.get(key, 0) for event in usage.values()) for key in ("input_tokens", "output_tokens")] == values
        if not budget_matches and not allow_partial:
            raise ValueError("Budget does not match provider usage ledger")
        complete = complete and valid_budget and budget_matches and sum(values) > 0
        if len(timestamps) < 2 and not allow_partial:
            raise ValueError("Run timestamps are required for execution-time accounting")
        costs = [(event.get("provider_usage") or {}).get("cost") for event in usage.values()]
        provider_cost = sum(float(value) for value in costs) if complete and costs and all(value is not None for value in costs) else None
        if provider_cost is not None and (not math.isfinite(provider_cost) or provider_cost < 0):
            raise ValueError("Invalid provider cost")
        return {"passed": passed, "false_success": state.get("status") == "success" and not passed,
                "tokens": sum(values) if complete else None, "usage_complete": complete,
                "unknown_usage_requests": len(calls - set(usage)),
                "wall_seconds": (max(timestamps) - min(timestamps)).total_seconds() if len(timestamps) >= 2 else None,
                "provider_cost": provider_cost, "tool_calls": tool_calls,
                "repairs": max((int((todo.get("inputs") or {}).get("repair_attempt") or 0) for todo in state.get("todos", [])), default=0),
                "metrics": metrics, "task_fingerprint": task_fingerprint(state["task"])}

    def _judge(self, payload):
        """Require complete pairs, capability retention and aggregate improvement."""
        reasons, comparisons = [], {"heldout": [], "regression": []}
        if payload.get("policy") != POLICY:
            raise ValueError("Release policy changed; reevaluate under the current multidimensional policy")
        cases = {case["id"]: case for case in payload["suite"]["cases"]}
        expected = {(case_id, repeat) for case_id in cases for repeat in range(payload["suite"]["repeats"])}
        seen = [(pair["case"], pair["repeat"]) for pair in payload["records"]]
        if len(seen) != len(set(seen)) or set(seen) != expected:
            raise ValueError("Incomplete or duplicate paired evaluation records")
        totals = {split: {"before_tokens": 0, "after_tokens": 0, "before_pass": 0, "after_pass": 0}
                  for split in ("heldout", "regression")}
        overhead = None
        if payload["suite"].get("protocol") == "procedure-transfer-v1":
            from .procedure_evaluation import learning_cost
            overhead = learning_cost(self.get(payload["candidate"]), self.get(payload["baseline"]), self.get)
            if payload.get("learning_overhead") != overhead:
                raise ValueError("Candidate creation accounting changed")
            if not overhead["usage_complete"] or overhead["provider_cost"] is None:
                reasons.append("Candidate creation cost is incomplete")
        for pair in payload["records"]:
            before, after = self._outcome(pair["baseline"]), self._outcome(pair["candidate"])
            if overhead:
                # The allocation horizon is the frozen paired suite, not an
                # invented future workload that makes a costly method look cheap.
                after = dict(after)
                for field in ("tokens", "provider_cost", "wall_seconds"):
                    if after[field] is not None and overhead[field] is not None:
                        after[field] += overhead[field] / len(expected)
                if before["provider_cost"] is None or after["provider_cost"] is None:
                    reasons.append("Provider cost guard cannot be verified")
            case = cases[pair["case"]]
            if (pair["split"] != case["split"] or pair["family"] != case["family"]
                    or any(outcome["task_fingerprint"] != task_fingerprint(case["task"]) for outcome in (before, after))):
                raise ValueError("Evaluation result does not match its frozen case")
            comparison = compare_pair(case["task"], before, after)
            comparison.update({"case": pair["case"], "repeat": pair["repeat"],
                               "cluster": case.get("cluster", pair["case"])})
            comparisons[pair["split"]].append(comparison)
            total = totals[pair["split"]]
            for label, outcome in (("before", before), ("after", after)):
                total[label + "_tokens"] += outcome["tokens"]
                total[label + "_pass"] += int(outcome["passed"])
        primary = payload["suite"].get("primary_metric") if payload["suite"].get("protocol") == "procedure-transfer-v1" else None
        dimensions = {split: summarize_split(values, require_gain=split == "heldout", primary_metric=primary)
                      for split, values in comparisons.items()}
        for split, result in dimensions.items():
            reasons.extend(f"{split}: {reason}" for reason in result["reasons"])
        procedural = None
        if payload["suite"].get("protocol") == "procedure-transfer-v1":
            from .procedure_evaluation import audit_exposure
            procedural = audit_exposure(payload, self.get(payload["candidate"]), self.get(payload["baseline"]))
            reasons.extend(procedural["reasons"])
        return {"passed": not reasons, "reasons": reasons, "totals": totals, "dimensions": dimensions,
                "paired_comparisons": comparisons, "policy": POLICY, "procedural_audit": procedural,
                "publication_eligible": payload["suite"].get("purpose", "release") == "release",
                "learning_overhead": overhead,
                "scope": "empirical correctness, hardware and execution cost; no universal correctness guarantee"}

    def promote(self, evaluation_id):
        """Recheck evidence and atomically activate the evaluated candidate."""
        with self.database.connect() as connection:
            row = connection.execute("SELECT * FROM evolution_evaluations WHERE evaluation_id=?", (evaluation_id,)).fetchone()
        if row is None:
            raise KeyError(evaluation_id)
        payload = json.loads(row["payload_json"])
        if digest(payload) != row["payload_hash"] or payload["suite_hash"] != digest(payload["suite"]):
            raise ValueError("Evaluation integrity check failed")
        if payload["suite"].get("purpose", "release") != "release":
            raise ValueError("Development evaluation cannot authorize release; use a disjoint frozen release suite")
        if file_digest(payload["memory_snapshot_path"]) != payload["memory_snapshot_sha256"]:
            raise ValueError("Frozen evaluation memory changed; reevaluate before promotion")
        if self._fingerprint() != payload["harness_fingerprint"]:
            raise ValueError("Harness changed; reevaluate before promotion")
        self._check_sources(self.get(payload["candidate"]))
        verdict = self._judge(payload)
        if not verdict["passed"]:
            raise ValueError("Promotion rejected: " + "; ".join(verdict["reasons"]))
        with self.database.connect() as connection:
            updated = connection.execute("UPDATE evolution_route SET previous_version=active_version, active_version=?, revision=revision+1 WHERE id=1 AND revision=? AND active_version IS ?",
                                         (payload["candidate"], payload["route_revision"], payload["baseline"]))
            if updated.rowcount != 1:
                raise ValueError("Active baseline changed; reevaluate against the current release")
            connection.execute("INSERT INTO evolution_events(event,payload_json,created_at) VALUES ('promoted',?,?)", (_json({"evaluation_id": evaluation_id, "version": payload["candidate"]}), _now()))
            connection.commit()
        return self.status()

    def rollback(self):
        """Restore the previous advisory route and record the transition."""
        with self.database.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM evolution_route WHERE id=1").fetchone()
            connection.execute("UPDATE evolution_route SET active_version=previous_version, previous_version=NULL, revision=revision+1 WHERE id=1")
            connection.execute("INSERT INTO evolution_events(event,payload_json,created_at) VALUES ('rolled_back',?,?)", (_json({"from": row["active_version"], "to": row["previous_version"]}), _now()))
            connection.commit()
        return self.status()
