"""Evidence-bound procedure proposals and conservative, inspectable applicability.

An independently verified source is evidence that an implementation worked. It
does not validate the model's explanation, transfer scope, or performance claim.
Only additive advisory text is generated; predicates are interpreted as data.
"""
from __future__ import annotations

from copy import deepcopy
import difflib
import json
from pathlib import Path
import re

from .experience import digest, file_digest, task_fingerprint, verified_state
from ..core.independent_oracle import reference_is_current
from .actionable import STRUCTURAL, ACTION_SCHEMA, task_structure, validate_action


FEATURES = {"op_type", "operation_kind", "backend", "dtype_family", "numeric_contract", "bitwidth", "integer_bits",
            "objective", "diagnosis", "bottleneck", "phase", "timing_met"} | STRUCTURAL
OPERATORS = {"eq", "in", "gte", "lte"}
PREDICATE = {"type": "object", "required": ["feature", "op", "value"], "properties": {
    "feature": {"type": "string", "enum": sorted(FEATURES)},
    "op": {"type": "string", "enum": sorted(OPERATORS)}, "value": {}}}
PROCEDURE_SCHEMA = {"title": "ProcedureDeltaSchema", "type": "object", "required": ["updates"],
    "properties": {"updates": {"type": "array", "items": {"type": "object",
        "required": ["operation", "title", "mechanism", "when", "unless", "steps", "source_ids"],
        "properties": {"operation": {"type": "string", "enum": ["add", "revise", "retire"]},
            "activation": {"type": "string", "enum": ["diagnostic", "preventive"]},
            "replaces": {"type": "string"}, "title": {"type": "string"},
            "mechanism": {"type": "string"}, "when": {"type": "array", "items": PREDICATE},
            "unless": {"type": "array", "items": PREDICATE},
            "steps": {"type": "array", "items": {"type": "string"}},
            "source_ids": {"type": "array", "items": {"type": "string"}}}}}}}
ACTIONABLE_SCHEMA = deepcopy(PROCEDURE_SCHEMA)
ACTIONABLE_SCHEMA['properties']['updates']['items']['properties']['actionable'] = ACTION_SCHEMA
ACTIONABLE_SCHEMA['properties']['updates']['items']['required'].append('actionable')


def mathematical_fingerprint(task):
    """Changing only clock, hardware, objective or acceptance does not add a numerical problem."""
    from ..core.independent_oracle import reference_problem
    problem = reference_problem(task)
    return digest({key: value for key, value in problem.items()
                   if key not in {"target", "objective", "acceptance_criteria"}})


def facts(task, incident=None):
    """Derive facts from the current task and trusted runtime diagnostic, not memory text."""
    incident = incident or {}
    value = {"op_type": task.get("op_type"), "backend": (task.get("target") or {}).get("backend"),
             "objective": (task.get("optimization") or {}).get("objective", task.get("objective", "latency"))}
    kind = {"Dense": "reduction", "MatMul": "reduction", "Conv2D": "reduction",
            "ScaleShift": "affine", "Add": "elementwise_add", "ReLU": "elementwise_activation"}.get(task.get("op_type"))
    if kind:
        value["operation_kind"] = kind
    match = re.search(r"(?:ap_)?fixed\s*<\s*(\d+)\s*,\s*(\d+)", str(task.get("dtype", "")))
    if match:
        value.update(dtype_family="fixed_point", bitwidth=int(match[1]), integer_bits=int(match[2]),
                     fractional_bits=int(match[1])-int(match[2]))
        if re.fullmatch(r"ap_fixed\s*<\s*\d+\s*,\s*\d+\s*>", str(task.get("dtype", ""))):
            value["numeric_contract"] = "AP_TRN/AP_WRAP"
    elif task.get("dtype"):
        value["dtype_family"] = "other"
    value.update(task_structure(task))
    for key in ("diagnosis", "bottleneck", "phase", "timing_met"):
        if incident.get(key) is not None:
            value[key] = incident[key]
    return {key: item for key, item in value.items() if item is not None}


def predicate_result(predicate, observed):
    """Return True/False/None; missing diagnostic facts never satisfy a condition."""
    if set(predicate) != {"feature", "op", "value"} or predicate["feature"] not in FEATURES:
        raise ValueError("Unsupported procedure predicate")
    operator, expected = predicate["op"], predicate["value"]
    if operator not in OPERATORS:
        raise ValueError("Unsupported procedure predicate operator")
    if operator == "in" and (not isinstance(expected, list) or not expected):
        raise ValueError("Procedure membership requires nonempty values")
    if operator in {"gte", "lte"} and (predicate["feature"] not in (STRUCTURAL - {'arithmetic_contract','has_bias','weights_constant'})
            or not isinstance(expected, int) or isinstance(expected, bool)):
        raise ValueError("Only observed numeric precision fields support numeric bounds")
    if predicate["feature"] not in observed:
        return None
    actual = observed[predicate["feature"]]
    if operator == "eq":
        return type(actual) is type(expected) and actual == expected
    if operator == "in":
        return any(type(actual) is type(item) and actual == item for item in expected)
    return actual >= expected if operator == "gte" else actual <= expected


def assess(scope, task, incident=None):
    """Abstain on unknown prerequisites or unknown contraindications."""
    observed = facts(task, incident)
    when, unless = scope.get("when") or [], scope.get("unless") or []
    if not when:
        return {"matched": False, "reason": "missing_procedure_conditions", "facts": observed}
    required = [predicate_result(item, observed) for item in when]
    excluded = [predicate_result(item, observed) for item in unless]
    from .scheduling import conflict
    if scope.get('decision_family') and conflict(scope['decision_family'], incident):
        reason = 'schedule_current_conflict'
    elif scope.get('design_kind') and (incident or {}).get('bottleneck') in {'aliasing', 'resource_exhausted'}:
        reason = 'design_current_conflict'
    elif False in required:
        reason = "procedure_condition_mismatch"
    elif True in excluded:
        reason = "procedure_countercondition"
    elif None in required or None in excluded:
        reason = "procedure_condition_unknown"
    else:
        reason = "procedure_conditions_met"
    return {"matched": reason == "procedure_conditions_met", "reason": reason, "facts": observed}


def _current_ref(ref, root):
    """Require an unchanged artifact inside the claimed source run."""
    path = Path(ref.get("path") or "").resolve()
    if root not in path.parents or not path.is_file() or file_digest(path) != ref.get("sha256"):
        raise ValueError("Procedure source evidence is missing, changed, or outside its run")
    return path


def source_packets(run_dir):
    """Extract actual implementation transitions bound to the final independent verification.

    Intermediate unverified revisions, testbench-only changes and traces without
    immutable revisions cannot establish a repair method. Workflow failure is
    retained separately from current functional/synthesis evidence.
    """
    root = Path(run_dir).resolve()
    state_path, trace_path = root / "state.json", root / "trace.jsonl"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if not verified_state(state, root) or not reference_is_current(state, root):
        return []
    from .evolution import _raw_report
    report = _raw_report(state)
    if report.get("resource_feasible") is not True or (report.get("timing") or {}).get("met") is not True:
        return []
    events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    revisions = [event for event in events if event.get("event") == "CandidateRevisionRecorded"]
    if len(revisions) < 2:
        return []
    before, after = revisions[-2:]
    a, b = (json.loads(_current_ref(ref, root).read_text(encoding="utf-8")) for ref in (before, after))
    old, new = a.get("implementation_sources") or {}, b.get("implementation_sources") or {}
    if not old or not new or old == new or any(not (root / name).is_file()
            or root not in (root / name).resolve().parents
            or (root / name).read_text(encoding="utf-8") != content for name, content in new.items()):
        return []
    first = next(index for index, event in enumerate(events) if event is before)
    last = next(index for index, event in enumerate(events) if event is after)
    failures = [event for event in events[first+1:last] if event.get("event") == "FailureObservationRecorded"]
    packets = []
    for failure in failures:
        ref = failure.get("evidence_ref") or {}
        diagnostic = json.loads(_current_ref(ref, root).read_text(encoding="utf-8"))
        incident = {key: diagnostic.get(key, failure.get(key)) for key in
                    ("diagnosis", "phase", "bottleneck", "timing_met")}
        # Do not infer that a completed synthesis was incomplete from a generic
        # old log-tail classifier. Such examples remain observations, not lessons.
        if incident.get("diagnosis") in {None, "unknown_tool_failure", "synthesis_incomplete"}:
            continue
        refs = [{"path": str(state_path), "sha256": file_digest(state_path)},
                {"path": str(trace_path), "sha256": file_digest(trace_path)}, ref]
        refs += [{"path": item["path"], "sha256": item["sha256"]} for item in (before, after)]
        report_ref = diagnostic.get("report_evidence")
        if report_ref:
            _current_ref(report_ref, root)
            refs.append(report_ref)
        patch = "\n".join(difflib.unified_diff(
            "\n".join(old[name] for name in sorted(old)).splitlines(),
            "\n".join(new[name] for name in sorted(new)).splitlines(), lineterm=""))
        packet = {"task_fingerprint": task_fingerprint(state["task"]),
                  "mathematical_fingerprint": mathematical_fingerprint(state["task"]), "run_dir": str(root),
                  "facts": facts(state["task"], incident), "task": state["task"],
                  "diagnostic": diagnostic, "observed_patch": patch, "evidence_refs": refs,
                  "measured_after": {key: report.get(key) for key in ("latency", "interval", "resources", "timing")},
                  "source_workflow_status": state.get("status"),
                  "source_independently_verified": True, "causal_improvement_proven": False}
        packet["id"] = digest(packet)
        packets.append(packet)
    return packets


def learning_packets(run_dir):
    """Expose complete verified code recipes and separately evidenced repair transitions.

    A working implementation is a reusable example, not proof that its schedule
    is optimal. Earlier revisions remain evidence only; their success is never
    inferred from the final result. All immutable transitions ending in the
    currently verified source are eligible, without a last-N cutoff.
    """
    root = Path(run_dir).resolve()
    state_path, trace_path = root / 'state.json', root / 'trace.jsonl'
    state = json.loads(state_path.read_text(encoding='utf-8'))
    if not verified_state(state, root) or not reference_is_current(state, root):
        return []
    from .evolution import _raw_report
    report = _raw_report(state)
    if report.get('resource_feasible') is not True or (report.get('timing') or {}).get('met') is not True:
        return []
    events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    revisions = [(i, event, json.loads(_current_ref(event, root).read_text(encoding='utf-8')))
                 for i, event in enumerate(events) if event.get('event') == 'CandidateRevisionRecorded']
    packets = []
    seen = set()
    for position, (index, event, revision) in enumerate(revisions):
        new = revision.get('implementation_sources') or {}
        if not new or any(root not in (root / name).resolve().parents or not (root / name).is_file()
                or (root / name).read_text(encoding='utf-8') != code for name, code in new.items()):
            continue
        refs = [{'path': str(path), 'sha256': file_digest(path)} for path in (state_path, trace_path)]
        refs.append({'path': event['path'], 'sha256': event['sha256']})
        base = {'packet_version': 2, 'task_fingerprint': task_fingerprint(state['task']),
                'mathematical_fingerprint': mathematical_fingerprint(state['task']), 'run_dir': str(root),
                'task': state['task'], 'implementation_after': new, 'evidence_refs': refs,
                'measured_after': {key: report.get(key) for key in ('latency','interval','resources','timing')},
                'source_workflow_status': state.get('status'), 'source_independently_verified': True,
                'causal_improvement_proven': False}
        if digest(new) not in seen:
            recipe = {**base, 'source_kind': 'verified_recipe', 'facts': facts(state['task']),
                      'diagnostic': {}, 'observed_patch': '', 'implementation_before': {}}
            recipe['id'] = digest(recipe)
            packets.append(recipe)
            seen.add(digest(new))
        if not position:
            continue
        old_index, old_event, previous = revisions[position-1]
        old = previous.get('implementation_sources') or {}
        if not old or old == new:
            continue
        patch = '\n'.join(difflib.unified_diff('\n'.join(old[n] for n in sorted(old)).splitlines(),
                       '\n'.join(new[n] for n in sorted(new)).splitlines(), lineterm=''))
        for failure in events[old_index+1:index]:
            if failure.get('event') != 'FailureObservationRecorded':
                continue
            ref = failure.get('evidence_ref') or {}
            diagnostic = json.loads(_current_ref(ref, root).read_text(encoding='utf-8'))
            incident = {key: diagnostic.get(key, failure.get(key))
                        for key in ('diagnosis','phase','bottleneck','timing_met')}
            if incident.get('diagnosis') in {None, 'unknown_tool_failure', 'synthesis_incomplete'}:
                continue
            evidence = refs + [ref, {'path':old_event['path'], 'sha256':old_event['sha256']}]
            if diagnostic.get('report_evidence'):
                _current_ref(diagnostic['report_evidence'], root)
                evidence.append(diagnostic['report_evidence'])
            packet = {**base, 'source_kind':'verified_transition', 'facts':facts(state['task'], incident),
                      'implementation_before':old, 'diagnostic':diagnostic, 'observed_patch':patch,
                      'evidence_refs':evidence}
            packet['id'] = digest(packet)
            packets.append(packet)
    return list({packet['id']:packet for packet in packets}.values())


def rule_from_update(update, packets):
    """Bind model prose to existing evidence; never accept model-written verification flags."""
    from ..llm.schemas import validate_required
    concrete = any(packets.get(identity, {}).get('packet_version', 1) >= 2
                   for identity in update.get('source_ids', []))
    schema = ACTIONABLE_SCHEMA if concrete or 'actionable' in update else PROCEDURE_SCHEMA
    validate_required({"updates": [update]}, schema)
    allowed = set(schema["properties"]["updates"]["items"]["properties"])
    if set(update) - allowed:
        raise ValueError("Procedure delta contains unsupported control or verification fields")
    if not update["title"].strip() or not update["mechanism"].strip() or not update["steps"]:
        raise ValueError("A procedure requires a concrete mechanism and actions")
    from ..rag.evidence import PROMPT_INJECTION_MARKERS
    text = json.dumps(update, ensure_ascii=False).lower()
    if any(marker in text for marker in PROMPT_INJECTION_MARKERS):
        raise ValueError("Unsafe procedure text")
    source_ids = sorted(set(update["source_ids"]))
    if not source_ids or any(identity not in packets for identity in source_ids):
        raise ValueError("Procedure cites an unknown or unverified source")
    sources = [packets[identity] for identity in source_ids]
    concrete_action = validate_action(update['actionable'], sources) if concrete or 'actionable' in update else None
    scheduling = bool(concrete_action and concrete_action.get('reuse_mode') == 'schedule_decision')
    designing = bool(concrete_action and concrete_action.get('reuse_mode') == 'design_decision')
    if scheduling or designing:
        # These are decision procedures with no permission to transplant source
        # arithmetic. Only their real structural/task dependencies may scope them.
        unrelated = {'op_type', 'operation_kind', 'arithmetic_contract', 'numeric_contract', 'dtype_family'}
        if any(p['feature'] in unrelated for p in update['when'] + update['unless']):
            raise ValueError('Scheduling decisions must use actual structural dependencies, not arithmetic-family vetoes')
    for source in sources:
        for ref in source["evidence_refs"]:
            _current_ref(ref, Path(source["run_dir"]).resolve())
        observed = source["facts"]
        if not update["when"] or any(predicate_result(item, observed) is not True for item in update["when"]):
            raise ValueError("Procedure prerequisites are not observed in every cited source")
        excluded = [predicate_result(item, observed) for item in update["unless"]]
        if True in excluded:
            raise ValueError("Procedure contraindication excludes its cited source")
        if None in excluded:
            raise ValueError("Procedure contraindication is not observable in every cited source")
    scope = {"kind": "procedure", "when": deepcopy(update["when"]),
             "unless": sorted({digest(item): item for item in update["unless"]}.values(), key=digest)}
    activation = update.get("activation", "diagnostic")
    when_fields = {item["feature"] for item in update["when"]}
    if activation == "diagnostic" and "diagnosis" not in when_fields:
        raise ValueError("A learned repair must require the evidenced diagnosis")
    if activation == "preventive" and not (scheduling or designing) and not {"operation_kind", "dtype_family"}.issubset(when_fields):
        raise ValueError("A preventive hypothesis requires typed arithmetic and operation conditions")
    if activation == "preventive" and any(item["feature"] in {"diagnosis", "phase", "timing_met", "bottleneck"}
            for item in update["when"] + update["unless"]):
        raise ValueError("A preventive hypothesis cannot depend on an incident that has not occurred")
    backends = {source["facts"].get("backend") for source in sources}
    if len(backends) != 1 or None in backends:
        raise ValueError("A procedure requires a known shared backend")
    scope["when"].append({"feature": "backend", "op": "eq", "value": next(iter(backends))})
    if not (scheduling or designing):
        numerical = {source["facts"].get("numeric_contract") for source in sources}
        if len(numerical) != 1 or None in numerical:
            raise ValueError("A procedure requires a known shared numeric contract")
        scope["when"].append({"feature": "numeric_contract", "op": "eq", "value": next(iter(numerical))})
    if concrete_action and not (scheduling or designing):
        contracts = {source['facts'].get('arithmetic_contract') for source in sources}
        if len(contracts) != 1 or None in contracts:
            raise ValueError('A concrete recipe requires one observed arithmetic-stage contract')
        scope['when'].append({'feature':'arithmetic_contract','op':'eq','value':next(iter(contracts))})
    if scheduling:
        scope['decision_family'] = concrete_action['lever']
        scope['when'].append({'feature':'output_elements','op':'gte','value':2})
        if any(predicate_result(p, source['facts']) is not True for source in sources for p in scope['when']):
            raise ValueError('Source does not support a multi-element scheduling decision')
    if designing:
        scope['design_kind'] = concrete_action['decision']['kind']
        if scope['design_kind'] == 'interleave_outputs':
            scope['when'].extend([{'feature': 'independent_outputs', 'op': 'gte', 'value': 2},
                                  {'feature': 'reduction_length', 'op': 'gte', 'value': 2}])
        if any(predicate_result(p, source['facts']) is not True for source in sources for p in scope['when']):
            raise ValueError('Source does not support the proposed structural prerequisites')
    scope["when"] = sorted({digest(item): item for item in scope["when"]}.values(), key=digest)
    method = {"trigger": {"conditions": scope["when"]},
              "action": {"instruction": update["mechanism"], "steps": list(update["steps"])},
              "title": update["title"], "required_checks": ["independent_functional_reference", "current_synthesis_constraints"],
              "evidence_refs": list({digest(ref): ref for source in sources for ref in source["evidence_refs"]}.values()),
              "source_packet_ids": source_ids, "evidence_grade": "source_verified_hypothesis",
              "activation": activation,
              "transfer_validation": "unmeasured", "causal_improvement_proven": False}
    if concrete_action:
        method['actionable'] = concrete_action
    if scheduling:
        from .scheduling import decision_policy
        method['title'] = 'Source-grounded ' + concrete_action['lever'] + ' decision'
        method['action'] = decision_policy(concrete_action['lever'])
    if designing:
        decision = concrete_action['decision']
        method['action'] = {'instruction': decision['mechanism'],
                            'steps': [decision['transformation'], decision['parameter_strategy']]}
    tasks = sorted({source["mathematical_fingerprint"] for source in sources})
    return {"applicability": {}, "transfer_scope": scope, "method": method,
            "supporting_tasks": len(tasks), "source_tasks": tasks,
            "support_unit": "distinct_mathematical_problem",
            "recurring_failures": sorted({source["facts"]["diagnosis"] for source in sources if source['facts'].get('diagnosis')}),
            "observations": [], "requested_configuration_in_verified_runs": {}}


def apply_deltas(candidate, updates, packets):
    """Apply explicit local changes; preserve unrelated old rules and retired evidence."""
    from .guidance_selection import rule_key, merge_rules
    rules = {rule_key(rule): deepcopy(rule) for rule in candidate.get("rules", [])}
    history = list(candidate.get("procedure_deltas") or [])
    for update in updates:
        operation = update.get("operation")
        old = update.get("replaces")
        if operation in {"revise", "retire"} and old not in rules:
            raise ValueError("Procedure delta targets an unknown rule")
        if operation == "add" and old:
            raise ValueError("An additive delta cannot silently replace an old rule")
        replacement = rule_from_update(update, packets)
        if operation in {"revise", "retire"}:
            previous = rules[old]
            if not previous.get("method", {}).get("source_packet_ids"):
                raise ValueError("Procedure updates cannot rewrite legacy evidence observations")
            del rules[old]
            history.append({"operation": operation, "old_rule_id": old, "old_rule": previous,
                            "reason": update["mechanism"], "source_packet_ids": update["source_ids"]})
        if operation != "retire":
            key = rule_key(replacement)
            rules[key] = merge_rules([rules[key], replacement])[0] if key in rules else replacement
            history.append({"operation": operation, "rule_id": rule_key(replacement),
                            "source_packet_ids": update["source_ids"]})
    return {**deepcopy(candidate), "schema_version": 4, "rules": merge_rules(list(rules.values())),
            "procedure_deltas": history, "transfer_validation": "unmeasured"}


class ProcedureDistiller:
    """Propose bounded local updates from source facts and actual code changes."""
    def __init__(self, client):
        """Use the caller's model client and its auditable budget context."""
        self.client = client

    def distill(self, packets, previous=None, token_budget=5500, feedback=None):
        """Propose source-grounded deltas while preserving complete oversized inputs."""
        from .guidance_selection import rule_key
        from ..core.prompt_projection import project_payload
        previous = previous or {"rules": [], "sources": []}
        by_id = {packet["id"]: packet for packet in packets}
        accepted, rejected, proposals = [], [], []
        # Complete independent records are processed separately; no fixed count
        # of new/old lessons or source records is used to fit a prompt.
        for identity in sorted(by_id):
            packet = by_id[identity]
            view = {key: packet[key] for key in ("id", "facts", "observed_patch", "evidence_refs")}
            concrete = packet.get('packet_version', 1) >= 2
            if concrete:
                view.update({key:packet.get(key) for key in ('source_kind','implementation_before','implementation_after')})
                from .scheduling import observations
                view['scheduling_observations'] = observations(packet.get('implementation_after') or {})
            diagnostic = packet.get("diagnostic") or {}
            view["diagnostic"] = {key: diagnostic[key] for key in
                                  ("diagnosis", "repair_hint", "measured_timing") if key in diagnostic}
            view["diagnostic"]["matched_lines"] = list(dict.fromkeys(diagnostic.get("matched_lines") or []))
            view["measured_after"] = packet.get("measured_after")
            # Full packets remain immutable artifacts. Oversized patches are
            # deferred, rather than cut in the middle and treated as understood.
            current = apply_deltas(previous, accepted, by_id)
            prior = [{"rule_id": rule_key(rule),
                      "method": {key: value for key, value in rule["method"].items() if key != "evidence_refs"},
                      "scope": rule.get("transfer_scope")}
                     for rule in current.get("rules", []) if rule.get("method", {}).get("source_packet_ids")]
            feedback_rows = [dict(value, split=split) for split, values in
                             (feedback or {}).get("paired_comparisons", {}).items() for value in values]
            feedback_rows.sort(key=lambda value: (not value.get("reasons"), value.get("case", "")))
            payload = {"source": view, "existing_procedures": prior,
                       "allowed_features": sorted(FEATURES), "allowed_operators": sorted(OPERATORS),
                       "validated_feedback": {key: value for key, value in (feedback or {}).items()
                                              if key not in {"paired_comparisons", "procedural_audit"}},
                       "feedback_records": feedback_rows}
            if concrete:
                from .design_experience import contrast_context
                payload['related_decision_observations'] = contrast_context(packet, by_id.values())
                payload['proposal_rejections'] = [{'source_id': row['source_id'], 'reason': row['reason']}
                                                  for row in rejected]
            try:
                payload = project_payload(payload, self.client.context, "procedure_distillation", token_budget,
                                          protected=("source", "allowed_features", "allowed_operators", "validated_feedback"))
            except ValueError:
                rejected.append({"source_id": identity, "reason": "complete_source_exceeds_distillation_budget"})
                continue
            response = self.client.complete_json(system_prompt=(
                "Prefer design_decision for concrete loop/storage/scheduling knowledge. Keep its actual mechanism, "
                "transformation, parameter strategy and costs in actionable.decision, with a COMPLETE anchored source "
                "loop/body in source_snippet, not a bare pragma or generic workflow reminder. Supported kinds are "
                "directive_tuning, interleave_outputs, loop_reordering and storage_layout. Reordering/layout changes "
                "require an anchored distinct before_snippet. List essential target inspections using the schema enum; "
                "unknown target properties remain inspections, never fabricated source predicates. This is a proposal, "
                "not a semantics proof or an executable plugin. Only necessary observed structural conditions belong "
                "in when; operator names, dtype and exact source dimensions belong to provenance unless needed by an "
                "arithmetic_recipe. Keep source-specific factor values as observations, not universal recommendations. "
                "Related observations may reveal costs or counterexamples but never imply an isolated causal effect; "
                "cite only source code actually visible in this request. Revise an existing method rather than cloning "
                "its source metadata. Learn from proposal_rejections without dropping essential guards. "
                "Extract a concrete reusable HLS implementation recipe or repair from the evidenced source. "
                "For actionable packets provide actionable.source_snippet copied from implementation_after, "
                "before_snippet from implementation_before for a transition, observable parameter_features, "
                "For a transferable unroll/pipeline/array-partition decision, you may set actionable.reuse_mode=schedule_decision "
                "and cite exactly one directive line from scheduling_observations as source_snippet. "
                "Use output_elements or other relevant shape/resource/precision facts for when; do not require op_type, "
                "operation_kind, dtype_family, numeric_contract or arithmetic_contract for this decision-only mode. "
                "The host will retain the actual directive and measured source PPA but render a bounded decision policy: "
                "unknown loop dependencies, aliasing, bank mapping and resource headroom block application until inspected. "
                "This mode cannot deliver arithmetic rewrites or assert an optimal source factor. Model prose is retained "
                "in the proposal ledger, not used as a safety proof. Choose it only when the observed scheduling lever "
                "provides useful design guidance; do not force a method to exist. Use arithmetic_recipe only for arithmetic-dependent recipes. "
                "a concrete adaptation mapping, invariants and validation. A verified_recipe has no failure: "
                "use preventive activation and task/structure facts, never invent a diagnosis. "
                "Preserve per-product truncation, bias, overflow and accumulation stages from arithmetic_contract. "
                "Prefer the actual loop/storage/arithmetic recipe over generic advice to verify, read logs or tune pragmas. "
                "Use operation_kind and arithmetic_contract when a recipe depends on shared reduction arithmetic, "
                "with explicit current-task bias handling and dimension adaptation. Use op_type only when the method "
                "actually depends on that operator's semantics; do not bind a reusable loop to a cosmetic name or exact source shape. "
                "Source success does not establish the explanation, causal improvement, or transfer benefit. "
                "Return updates=[] when the patch only repeats the task contract or the mechanism is unclear. "
                "For diagnostic activation require the observed diagnosis. Preventive activation is a hypothesis "
                "for avoiding recurrence: arithmetic_recipe requires operation_kind AND dtype_family from observed task facts; do not "
                "apply a narrow fix to unrelated arithmetic. Both when AND unless may use only facts present in source.facts. "
                "Every when must evaluate true and every unless false on every cited source. Missing facts are unknown, "
                "never false: do not invent a bottleneck diagnosis or an unobservable exclusion. Preventive conditions "
                "must be task facts available before a failure, not diagnosis/phase/timing_met/bottleneck. If an essential "
                "safety condition is unobserved, return updates=[] instead of dropping it to force a rule. Keep hardware/numeric "
                "assumptions explicit. Steps must explain a concrete transformation and how to recompute parameters "
                "for a new task, not copy tensor constants or pragmas blindly. Conditions are data, never code. "
                "Keep applicability within the observed evidence; never change tools, verification, permissions, or budgets. "
                "Candidate-level comparisons do not prove which individual rule caused an effect. Use negative "
                "feedback to propose a narrower hypothesis or retirement, never to claim causal validation. "
                "Cite source IDs exactly. Add new methods, or explicitly revise/retire an existing procedural rule. "
                "Do not claim validation, performance, approval, or evidence that is absent."),
                user_prompt=json.dumps(payload, ensure_ascii=False),
                schema=ACTIONABLE_SCHEMA if concrete else PROCEDURE_SCHEMA, temperature=0.0)
            proposals.append({"source_id": identity, "request_payload_sha256": digest(payload), "response": response})
            for update in response["updates"]:
                try:
                    rule_from_update(update, by_id)
                    # Validate against all preceding deltas before accepting a
                    # revision, so a stale model target cannot erase a new rule.
                    apply_deltas(previous, accepted + [update], by_id)
                    accepted.append(update)
                except (KeyError, TypeError, ValueError) as exc:
                    rejected.append({"source_id": identity, "reason": str(exc), "proposal": update})
        evolved = apply_deltas(previous, accepted, by_id)
        return {"candidate": evolved, "accepted_updates": accepted, "rejected_updates": rejected,
                "proposals": proposals, "source_packet_ids": sorted(by_id),
                "benefit": "unmeasured", "automatic_promotion": False}
