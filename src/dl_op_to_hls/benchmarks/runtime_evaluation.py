"""Accounting and resume decisions for frozen full-runtime evaluations."""
import json
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import sqlite3
import statistics

from dl_op_to_hls.core.durable_process import file_hash
from dl_op_to_hls.core.project_workspace import save_json


def trace_events(path):
    result = []
    path = Path(path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # Retain a crash-truncated final line in the raw trace.
    return result


def measure_trace(events):
    requests = {e.get("request_id") or e.get("call_id") for e in events if e.get("event") == "LLMRequestStarted"}
    records = {e.get("request_id") or e.get("call_id"):e for e in events if e.get("event") == "LLMUsageRecorded"}
    reservations, work = {}, {}
    for event in events:
        if event.get('event') in {'RecoveryWorkReserved', 'RecoveryWorkBound'}:
            work[event['reservation']['id']] = event['reservation']
        elif event.get('event') == 'RecoveryWorkReleased':
            work.pop(event['reservation_id'], None)
        if event.get('event') == 'LLMBudgetReserved':
            reservations[event['request_id']] = event['reservation']
            if event['reservation'].get('consumed_work'):
                key=event['reservation']['consumed_work']['id']
                remaining=event['reservation'].get('remaining_work')
                if remaining:work[key]=dict(remaining)
                else:work.pop(key,None)
        elif event.get('event') == 'LLMBudgetReleased' or (event.get('event') == 'LLMUsageRecorded' and event.get('reservation_settled')):
            pending = reservations.pop(event.get('request_id'), None)
            if pending and event.get('event') == 'LLMBudgetReleased' and pending.get('consumed_work'):
                held = pending['consumed_work']
                current=work.get(held['id'],{})
                work[held['id']]={**held,'tokens':held['tokens']+current.get('tokens',0),
                                  'llm_calls':held['llm_calls']+current.get('llm_calls',0)}
    costs = []
    for event in records.values():
        try:
            cost = Decimal(str((event.get("provider_usage") or {}).get("cost")))
            if cost.is_finite() and cost >= 0:
                costs.append(cost)
        except (ArithmeticError, ValueError):
            pass
    network = {}
    for e in events:
        if e.get("event") in {"LLMResponseReceived", "LLMRequestFailed"} and e.get("network_ms") is not None:
            network[e["request_id"]] = max(network.get(e["request_id"], 0), e["network_ms"])
    inputs = [int(e.get("input_tokens") or 0) for e in records.values()]
    cache_known = sum("prompt_cache_hit_tokens" in (e.get("provider_usage") or {})
                      or "cached_tokens" in ((e.get("provider_usage") or {}).get("prompt_tokens_details") or {})
                      or "cache_read_input_tokens" in (e.get("provider_usage") or {}) for e in records.values())
    return {"model_requests": len(requests),
            "logical_model_calls": len({e.get("call_id") for e in events if e.get("event") == "LLMRequestStarted"}),
            "transport_retries": sum(e.get("event") == "LLMRetryScheduled" for e in events),
            "json_repair_attempts": sum(e.get('event') == 'LLMJsonRepairStarted' for e in events),
            "json_repair_requests": sum(e.get('event') == 'LLMRequestStarted' and e.get('purpose') == 'json_repair' for e in events),
            "native_diagnostic_decisions": sum(e.get('event') == 'ExecutionModeSelected' and e.get('native_diagnostic', False) for e in events),
            "progress_assessments": sum(e.get('event') == 'LocalProgressAssessed' for e in events),
            "progress_escalations": sum(e.get('event') == 'LocalProgressAssessed' and e.get('assessment',{}).get('decision') == 'escalate' for e in events),
            "program_bound_values": sum(e.get('binding_count', 0) for e in events if e.get('event') == 'ProgramPatternObserved'),
            "transport_retry_requests": sum(e.get("event") == "LLMRequestStarted" and e.get("attempt", 1) > 1 for e in events),
            "retry_backoff_seconds": sum(e.get("delay_seconds", 0) for e in events if e.get("event") == "LLMRetryScheduled"),
            "model_throttle_seconds": sum(e.get("seconds", 0) for e in events if e.get("event") == "LLMThrottleWait"),
            "model_network_seconds": sum(network.values()) / 1000,
            "tool_service_seconds_sum": sum(e.get("duration_ms") or 0 for e in events if e.get("event") in {"PostToolUse", "ToolFailed"}) / 1000,
            "registry_tool_attempts":sum(e.get("event") == "PreToolUse" for e in events),
            "tool_retry_attempts":sum(e.get("event") == "PreToolUse" and e.get("attempt", 1) > 1 for e in events),
            "tool_cache_hits":sum(e.get("event") == "ToolCacheHit" for e in events),
            "tool_schema_rejections":sum(e.get("event") == "ToolSchemaRejected" for e in events),
            "cached_input_tokens": sum(int(e.get("cache_hit_tokens") or 0) for e in records.values()),
            "uncached_input_tokens": sum(int(e.get("cache_miss_tokens") or 0) for e in records.values()),
            "cache_usage_known_requests":cache_known,
            "cache_usage_unknown_requests":len(requests) - cache_known,
            "known_provider_cost": str(sum(costs, Decimal(0))) if costs else None,
            "provider_cost_units":"as returned by provider; no currency conversion",
            "unknown_cost_requests": len(requests) - len(costs),
            "peak_input_tokens":max(inputs) if inputs else None,
            "median_input_tokens":statistics.median(inputs) if inputs else None,
            "controller_resumes":sum(e.get("event") == "RunResumed" for e in events),
            "input_tokens": sum(int(e.get("input_tokens") or 0) for e in records.values()),
            "output_tokens": sum(int(e.get("output_tokens") or 0) for e in records.values()),
            "total_tokens": sum(int(e.get("total_tokens") or 0) for e in records.values()),
            "unknown_usage_requests": len(requests - records.keys()),
            "estimated_usage_requests": sum(e.get('token_source') == 'estimated' for e in records.values()),
            "unsettled_token_reservations": sum(r['tokens'] for r in reservations.values()),
            "unsettled_reserved_requests": len(reservations),
            "unspent_execution_reserved_tokens": sum(r['tokens'] for r in work.values()),
            "unspent_execution_reservations": len(work),
            "recovery_execution_reservations": sum(e.get('event') == 'RecoveryWorkReserved' for e in events),
            "recovery_execution_transfers": sum(e.get('event') == 'LLMBudgetReserved' and bool(e.get('reservation', {}).get('consumed_work')) for e in events),
            "recovery_admission_denials": sum(e.get('event') == 'RecoveryAdmissionDenied' for e in events),
            "local_budget_yields": sum(e.get('event') == 'LocalBudgetYielded' for e in events),
            "budget_admission_denials": sum(e.get('event') == 'BudgetExceeded' and e.get('budget_type') in {'llm', 'local_scope'} for e in events),
            "optional_model_calls_skipped": sum(e.get('event') == 'OptionalModelCallSkipped' for e in events),
            "provider_usage_only": bool(records) and all(e.get("token_source") == "provider" for e in records.values()),
            "replans_committed": sum(e.get("event") in {"ReplanCommitted", "TodoPlanRevised"} for e in events),
            "main_project_decisions": sum(e.get("event") == "TodoPlanDecided" for e in events),
            "goal_feedback_reviews": sum(e.get("event") == "GoalFeedbackRecorded" for e in events),
            "project_assignments_returned": sum(e.get("event") == "ProjectAssignmentReturned" for e in events),
            "replans_requested": sum(e.get("event") == "ReplanRequested" for e in events),
            "replans_rejected": sum(e.get("event") == "ReplanRejected" for e in events),
            "reflection_replan_routes": sum(e.get("event") == "ReflectionRecoveryRouted" and e.get("route") == "transactional_replan" for e in events),
            "reflection_runtime_repair_routes": sum(e.get("event") == "ReflectionRecoveryRouted" and e.get("route") == "runtime_candidate_chain" for e in events),
            "local_program_decisions":sum(e.get("event") == "ToolProgramDecisionRecorded" for e in events),
            "native_single_decisions":sum(e.get('event') == 'ToolProgramDecisionRecorded' and e.get('action') == 'call_tool' for e in events),
            "native_batch_decisions":sum(e.get('event') == 'ToolProgramDecisionRecorded' and e.get('action') == 'batch_tool_calls' for e in events),
            "code_program_decisions":sum(e.get('event') == 'ToolProgramDecisionRecorded' and e.get('action') == 'program' for e in events),
            "observation_reference_reads":sum(e.get('event') == 'ContextReferenceRead' for e in events),
            "local_context_preparations":sum(e.get('event') == 'ToolProgramContextPrepared' for e in events),
            "local_context_rejections":sum(e.get('event') == 'ToolProgramContextRejected' for e in events),
            "local_context_yields":sum(e.get('event') == 'LocalContextYielded' for e in events),
            "local_context_refreshes":sum(e.get('event') == 'LocalContextRefreshed' for e in events),
            "evidence_completion_at_limit":sum(e.get('event') == 'LocalCompletionConfirmed' and e.get('reason') != 'trusted_evidence_before_model' for e in events),
            "evidence_completion_before_model":sum(e.get('event') == 'LocalCompletionConfirmed' and e.get('reason') == 'trusted_evidence_before_model' for e in events),
            "observation_reference_rejections":sum(e.get('event') == 'ContextReferenceRejected' for e in events),
            "projected_context_preparations":sum(e.get('event') == 'ToolProgramContextPrepared' and e.get('projection_count', 0) > 0 for e in events),
            "context_estimated_tokens_before":sum(e.get('estimated_input_tokens_before', 0) for e in events if e.get('event') == 'ToolProgramContextPrepared'),
            "context_estimated_tokens_after":sum(e.get('estimated_input_tokens_after', 0) for e in events if e.get('event') == 'ToolProgramContextPrepared'),
            "context_estimate_scope":"preparation estimates, including denied attempts; not billed provider usage",
            "local_program_execution_errors":sum(e.get("event") == "ToolProgramExecutionFailed" for e in events),
            "local_program_telemetry_available":any(e.get("event") == "ToolProgramDecisionRecorded" for e in events),
            "planning_accepted": any(e.get("event") == "LLMPlanAccepted" for e in events),
            "memory_injections": sum(e.get("event") == "MemoryInjected" and bool(e.get("item_count") or e.get("memory_refs")) for e in events)}


def export_measurements(events, jobs, output):
    """Write analysis-ready JSONL without losing the original request/usage records."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    requests, issues = {}, []
    for index, event in enumerate(events):
        if event.get("event") not in {"LLMRequestStarted", "LLMResponseReceived", "LLMRequestFailed", "LLMUsageRecorded"}:
            continue
        key = event.get("request_id") or event.get("call_id")
        row = requests.setdefault(key, {"request_id": key, "events": []})
        row["events"].append({"trace_index": index, **event})
    for key, row in requests.items():
        starts = [e for e in row["events"] if e["event"] == "LLMRequestStarted"]
        usages = [e for e in row["events"] if e["event"] == "LLMUsageRecorded"]
        row.update(start=starts[0] if starts else None, usage=usages[-1] if usages else None,
                   usage_available=bool(usages), time_to_first_token_ms=None,
                   time_to_first_token_availability="not measured by non-streaming client")
        if len(starts) != 1:
            issues.append(f"Request must have exactly one start: {key}")
        if len({json.dumps({k:v for k,v in e.items() if k not in {"ts", "trace_index"}}, sort_keys=True) for e in usages}) > 1:
            issues.append(f"Conflicting usage for request: {key}")
        for event in row["events"]:
            ref = event.get("response_payload")
            if not ref or not Path(ref["path"]).is_file():
                continue
            try:
                archive = json.loads(Path(ref["path"]).read_text(encoding="utf-8"))
                body = json.loads(archive["body_text"])
                row["provider_response_id"] = body.get("id")
                row["provider_reported_model"] = body.get("model")
                row["finish_reasons"] = [c.get("finish_reason") for c in body.get("choices", [])]
                if row["usage"] and body.get("usage") != row["usage"].get("provider_usage"):
                    issues.append(f"Raw response and trace usage disagree: {key}")
            except (ValueError, KeyError, TypeError):
                # An invalid provider body is still a retained, potentially billed failure.
                row["response_parseable"] = False
    tool_events = [{"trace_index":index, **e} for index,e in enumerate(events)
                   if e.get("event") in {"PreToolUse", "PostToolUse", "ToolFailed", "ToolRetryScheduled",
                                          "CodeProgramStarted", "CodeProgramFinished", "CodeProgramFailed",
                                          "ToolProgramDecisionRecorded", "ToolProgramExecutionFailed", "LocalProgressAssessed",
                                          "TodoPlanDecided", "TodoPlanRevised", "GoalFeedbackRecorded", "ProjectAssignmentReturned",
                                          "ProjectHLSWaiting", "ProjectHLSReady", "ProgramToolStarted", "ProgramToolFinished", "ToolSchemaRejected", "ToolRetry",
                                          "ToolCacheHit", "ToolCancelled", "BudgetExceeded", "CredentialDenied", "MemoryAccessDenied"}]
    attempts = []
    for job in jobs:
        versions = [*job["prior_attempts"], {"attempt":len(job["prior_attempts"])+1, "state":job["state"], "result":job["result"]}]
        for index, version in enumerate(versions):
            attempts.append({"job_id":job["job_id"], "stage":job["stage"], "revision":job["revision"], **version,
                             "stage_evidence":job.get("stage_evidence") if index == len(versions)-1 else None})
    paths = []
    for filename, rows in (("model_requests.jsonl", requests.values()), ("tool_events.jsonl", tool_events), ("hls_attempts.jsonl", attempts)):
        path = output / filename
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        paths.append(path)
    stages = sorted({e.get("stage", "unknown") for e in events if e.get("event") == "LLMRequestStarted"})
    by_stage = {stage:measure_trace([e for row in requests.values() if (row.get("start") or {}).get("stage", "unknown") == stage
                                   for e in row["events"]]) for stage in stages}
    path = output / "metrics.json"
    save_json(path, {"overall":measure_trace(events), "by_model_stage":by_stage,
                    "hls_process_attempts":len(attempts),
                    "stage_checks":{stage:{"attempted_jobs":sum(j["stage"] == stage for j in jobs),
                        "passed":sum(j["stage"] == stage and (j.get("stage_evidence") or {}).get("passed") is True for j in jobs),
                        "failed":sum(j["stage"] == stage and (j.get("stage_evidence") or {}).get("passed") is False for j in jobs),
                        "unknown":sum(j["stage"] == stage and (j.get("stage_evidence") or {}).get("passed") is None for j in jobs)}
                        for stage in sorted({j["stage"] for j in jobs})},
                    "definitions":{"cached_input":"Subset of input, never add twice to total tokens",
                                   "null":"Unavailable, not zero", "model_requests":"Actual HTTP generations, including retries",
                                   "hls_attempts":"All durable process attempts, including failed/cancelled attempts",
                                   "tool_service_time":"Nested or parallel calls may overlap; not wall time"}})
    paths.append(path)
    return {"files":{str(p):file_hash(p) for p in paths}, "issues":issues}


def audit_recording(run_dir, output):
    """Seal a complete inventory, including failed revisions and SQLite receipts."""
    run_dir, output = Path(run_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    events = trace_events(run_dir / "trace.jsonl")
    issues, request_ids, terminal_ids = [], set(), set()
    trace = run_dir / "trace.jsonl"
    if trace.exists():
        for number, line in enumerate(trace.read_text(encoding="utf-8").splitlines(), 1):
            try:
                json.loads(line)
            except ValueError:
                issues.append(f"Invalid trace line {number}")
    for e in events:
        name = e.get("event")
        if name == "LLMRequestStarted":
            request_ids.add(e["request_id"])
            ref = e.get("request_payload")
        elif name in {"LLMResponseReceived", "LLMRequestFailed"}:
            terminal_ids.add(e["request_id"])
            ref = e.get("response_payload") or e.get("error_payload")
        else:
            continue
        if not ref or not Path(ref["path"]).is_file() or file_hash(ref["path"]) != ref["sha256"]:
            issues.append(f"Missing/changed {name} payload: {e.get('request_id')}")
    for missing in sorted(request_ids - terminal_ids):
        issues.append(f"Request has no terminal transport record: {missing}")
    for name in ("normalized_task.json", "state.json", "trace.jsonl", "goal_contract.json", "memory_access_policy.json", "run_budget.json"):
        if not (run_dir / name).is_file():
            issues.append(f"Missing run record: {name}")
    jobs, external = [], {}
    for request_path in (run_dir / "project_workspace/revisions").glob("*/build_request_*.json"):
        request = json.loads(request_path.read_text(encoding="utf-8"))
        dbpath = Path(request["execution_dir"]) / ".durable_jobs/jobs.sqlite3"
        if not dbpath.exists():
            issues.append(f"Missing tool job ledger: {request_path}")
            continue
        with sqlite3.connect(f"file:{dbpath.as_posix()}?mode=ro", uri=True) as db:
            rows = db.execute("select id,state,manifest,result,created from jobs").fetchall()
            attempts = db.execute("select job_id,attempt,state,result from attempts").fetchall()
        for job_id, status, manifest, raw_result, created in rows:
            result = json.loads(raw_result) if raw_result else {}
            proof_path = request_path.parent / (request["stage"] + ".json")
            proof = json.loads(proof_path.read_text(encoding="utf-8")) if proof_path.exists() else None
            item = {"job_id":job_id, "state":status, "manifest":json.loads(manifest), "result":result, "created":created,
                    "stage":request["stage"], "revision":request["revision"],
                    "stage_evidence":proof,
                    "prior_attempts":[{"attempt":n,"state":s,"result":json.loads(r) if r else None} for j,n,s,r in attempts if j == job_id]}
            jobs.append(item)
            retained = {**item["manifest"].get("inputs", {}), **result.get("artifacts", {})}
            for prior in item["prior_attempts"]:
                retained.update((prior["result"] or {}).get("artifacts", {}))
            for path, expected in retained.items():
                if not Path(path).is_file() or file_hash(path) != expected:
                    issues.append(f"Missing/changed tool artifact: {path}")
                else:
                    external[path] = expected
            if status not in {"finished", "timeout", "cancelled", "failed"}:
                issues.append(f"Unfinished external job: {job_id}")
    metadata = run_dir.parent.parent / "metadata.db"
    snapshot = output / "metadata_snapshot.sqlite3"
    if metadata.exists():
        with sqlite3.connect(f"file:{metadata.as_posix()}?mode=ro", uri=True) as source, sqlite3.connect(snapshot) as destination:
            source.backup(destination)
    else:
        issues.append("Missing attempt metadata database")
    inventory = {str(p):file_hash(p) for p in run_dir.rglob("*") if p.is_file()}
    if snapshot.exists():
        inventory[str(snapshot)] = file_hash(snapshot)
    exports = export_measurements(events, jobs, output)
    inventory.update(exports["files"])
    issues.extend(exports["issues"])
    result = {"created_at":datetime.now(timezone.utc).isoformat(), "recording_complete":not issues,
              "issues":issues, "request_count":len(request_ids), "run_files":inventory,
              "external_artifacts":external, "jobs":jobs,
              "hls_process_seconds":sum(float(j["result"].get("duration_seconds", 0)) + sum(float((a["result"] or {}).get("duration_seconds",0)) for a in j["prior_attempts"]) for j in jobs),
              "hls_restarts":sum(len(j["prior_attempts"]) for j in jobs)}
    save_json(output / "recording_audit.json", result)
    return result


def attempt_action(record, session, state):
    """Never silently restart a failed or partially billed attempt."""
    if not record:
        return "start"
    if state and state.get("status") in {"success", "failed", "blocked", "partial_success"}:
        return "collect"
    if session and session.get("active_checkpoint_id"):
        return "resume"
    return "unresumable"
