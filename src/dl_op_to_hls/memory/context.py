"""Typed, evidence-bearing memory delivery with information gain per context token."""
from __future__ import annotations

import copy
import json
import math
import re

from ..core.token_budget import TokenBudgetManager
from .experience import applicability, digest


def task_query(task, failure=None):
    """Search semantic task properties; cosmetic run names never become anchors."""
    fields = [task.get("op_type"), task.get("task_type"), task.get("dtype"),
              (task.get("optimization") or {}).get("objective", task.get("objective")),
              (task.get("target") or {}).get("backend")]
    if failure:
        fields += ["failure", failure.get("error_type"), failure.get("tool"), failure.get("diagnosis"),
            str(failure.get("error_message") or failure.get("message") or "")[:400],
            str(failure.get("diagnostic_lines") or "")[:1200]]
    return " ".join(str(value) for value in fields if value)


def compatible(task, scope, failure=None):
    """Keep hardware recipes narrow; transfer explicitly scoped process lessons."""
    scope = dict(scope or {})
    kind = scope.pop("kind", "hardware")
    if kind == "procedure":
        from .procedural import assess
        return assess(scope, task, failure)["matched"]
    if kind == "numerical_contract":
        if not re.search(r"(?:ap_)?fixed\s*<", str(task.get("dtype", ""))):
            return False
    if kind in {"diagnostic", "repair"} and scope.get("error_type"):
        expected = scope.pop("error_type")
        # Initial risk recall is allowed; a concrete error must match precisely.
        if failure and failure.get("error_type") != expected:
            return False
    tool_kind = scope.pop("tool_kind", None)
    if tool_kind and failure and failure.get("tool"):
        current_kind = "candidate_generation" if str(failure["tool"]).startswith("llm.") else "candidate_verification"
        if current_kind != tool_kind:
            return False
    current = applicability(task)
    backend = scope.pop("backend", None)
    if backend and (task.get("target") or {}).get("backend") != backend:
        return False
    return bool(scope or kind != "hardware") and all(current.get(key) == value for key, value in scope.items())


def project(item):
    """Preserve the same memory identity, conditions and evidence across specialists."""
    keys = ("id", "memory_type", "source", "source_run_id", "text", "summary", "applicability",
            "transfer_scope", "evidence_grade", "evidence_refs", "verification", "metadata",
            "retrieval", "score", "method", "causal_improvement_proven")
    keys += ("evaluation_status", "rule_id")
    return copy.deepcopy({key: item[key] for key in keys if key in item})


def merge_methods(items):
    """Merge identical scoped actions before ranking so storage multiplicity is neutral."""
    merged = {}
    grades = {"verified_method": 3, "verified_observation": 2, "evaluated_advisory": 2, "failure_observation": 1}
    for raw in sorted(items, key=lambda value: (-grades.get(str(value.get("evidence_grade")), 0), str(value.get("id")))):
        item = project(raw)
        scope = item.get("transfer_scope") or item.get("applicability") or {}
        action = (item.get("method") or {}).get("action") or item.get("text")
        if isinstance(action, dict):
            action = {key: value for key, value in action.items() if key != "observed_contract"}
        from .scheduling import action_identity
        key = digest({"scope": scope, "action": action, "actionable": action_identity((item.get('method') or {}).get('actionable'))})
        tasks = set((item.get("metadata") or {}).get("source_tasks") or [])
        if key in merged:
            previous = merged[key]
            tasks.update(previous["metadata"]["source_tasks"])
            previous["metadata"]["source_tasks"] = sorted(tasks)
        else:
            item["metadata"] = {**(item.get("metadata") or {}), "source_tasks": sorted(tasks)}
            merged[key] = item
    return list(merged.values())


def select_context(task, items, token_budget=2200, failure=None, *, current_context=None, capabilities=()):
    """Validate before packing; neither record age nor a fixed item count is a quota."""
    estimator = TokenBudgetManager()
    from .actionable import covered_by_contract
    def information(value):
        """Compare action phrases/code sequences, not novel IDs or condition metadata."""
        words = re.findall(r'[a-z0-9_<>.+*/=-]+', str(value).lower())
        return set(zip(words, words[1:], words[2:])) if len(words) >= 3 else {tuple(words)} if words else set()
    candidates, audit, fingerprints, supports, summaries = [], [], {}, {}, {}
    grade_rank = {"verified_method": 3, "verified_observation": 2, "evaluated_advisory": 2, "failure_observation": 1}
    ordered = sorted(items, key=lambda item: (-grade_rank.get(str(item.get("evidence_grade")), 0),
        -float(item.get("score") or 0), str(item.get("id"))))
    for raw in ordered:
        item = project(raw)
        identity = str(item.get("id") or item.get("source"))
        scope = item.get("transfer_scope") or item.get("applicability") or (item.get("metadata") or {}).get("applicability")
        grade = item.get("evidence_grade")
        grade = grade.get("label") if isinstance(grade, dict) else grade
        if grade not in {"verified_observation", "verified_method", "failure_observation", "evaluated_advisory"}:
            audit.append({"id": identity, "selected": False, "reason": "missing_current_evidence"})
            continue
        from ..rag.evidence import PROMPT_INJECTION_MARKERS
        if any(marker in str(item.get("text", "")).lower() for marker in PROMPT_INJECTION_MARKERS):
            audit.append({"id": identity, "selected": False, "reason": "unsafe_memory_text"})
            continue
        if not compatible(task, scope, failure):
            audit.append({"id": identity, "selected": False, "reason": "incompatible_conditions"})
            continue
        if covered_by_contract(item, capabilities):
            audit.append({'id':identity, 'selected':False, 'reason':'already_in_current_contract'})
            continue
        # Repeated runs or channels carrying the same lesson provide support,
        # rather than occupying another prompt slot.
        method = item.get("method") or {}
        action = method.get("action") or item.get("text")
        if isinstance(action, dict):
            action = {key: value for key, value in action.items() if key != "observed_contract"}
        from .scheduling import action_identity
        intrinsic = action_identity(method.get('actionable'))
        content = {"scope": scope, "action": action, "actionable": intrinsic}
        fingerprint = digest(content)
        metadata = item.get("metadata") or {}
        supporting = set(metadata.get("source_tasks") or [])
        opaque = ({metadata["support_digest"]: (int(metadata.get("supporting_tasks") or 1), metadata.get("support_count_mode", "independent_exact"))}
                  if metadata.get("support_digest") else {})
        if fingerprint in fingerprints:
            supports[fingerprint].update(supporting)
            summaries[fingerprint].update(opaque)
            audit.append({"id": identity, "selected": False, "reason": "duplicate_information", "supports": fingerprints[fingerprint]})
            continue
        fingerprints[fingerprint] = identity
        supports[fingerprint] = supporting
        summaries[fingerprint] = opaque
        features = information(action if (method.get('actionable') or {}).get('reuse_mode') == 'schedule_decision'
                               else method.get('actionable') or action)
        relevance = float(item.get("score") or .1)
        retrieval = item.get("retrieval") or {}
        relevance = max(relevance, float(retrieval.get("hybrid_score") or 0))
        support = max(1, len(supporting), int(metadata.get("supporting_tasks") or 0))
        # Source repetition increases confidence only within a bounded prior;
        # it is not measured transfer value and cannot grow without limit.
        quality = min(1., max(.1, relevance)) * (1 - .5 / (1 + support))
        if grade == "failure_observation":
            quality *= .5
        candidates.append((item, features, max(1, estimator.estimate_tokens(item)), quality, fingerprint))
    packed = []
    for item, features, _, quality, fingerprint in candidates:
        metadata = dict(item.get("metadata") or {})
        metadata.pop("source_tasks", None)
        sealed = dict(summaries[fingerprint])
        if supports[fingerprint]:
            sealed[digest(sorted(supports[fingerprint]))] = (len(supports[fingerprint]), "independent_exact")
        count = max([value[0] for value in sealed.values()] or [1])
        signature = next(iter(sealed)) if len(sealed) == 1 else digest({"support_sets": sorted(sealed)})
        mode = next(iter(sealed.values()))[1] if len(sealed) == 1 else "independent_lower_bound" if sealed else "unattributed_observation"
        metadata.update(supporting_tasks=count, support_digest=signature, support_count_mode=mode)
        item["metadata"] = metadata
        packed.append((item, features, max(1, estimator.estimate_tokens(item)), quality))
    candidates = packed
    if token_budget is None:
        return [c[0] for c in candidates], {'token_budget': None, 'packing': 'deferred_to_actual_request',
                                           'eligible_count': len(candidates), 'decisions': audit}
    selected, covered, used = [], information(current_context) if current_context is not None else set(), 0
    def active_incident(candidate):
        """Prioritize observations matching the current failure over generic advice."""
        trigger = (candidate[0].get("method") or {}).get("trigger") or {}
        return bool(failure and trigger.get("error_type") == failure.get("error_type"))
    while candidates:
        ranked = sorted(candidates, key=lambda c: (not active_incident(c),
            -(c[3] * len(c[1] - covered) / max(1, len(c[1])) / c[2]), str(c[0].get("id"))))
        choice = next((c for c in ranked if used + c[2] <= token_budget and c[1] - covered), None)
        if choice is None:
            break
        item, features, cost, _ = choice
        selected.append(item)
        covered.update(features)
        used += cost
        audit.append({"id": str(item.get("id")), "selected": True, "reason": "marginal_information", "tokens": cost})
        candidates.remove(choice)
    audit.extend({"id": str(c[0].get("id")), "selected": False,
                  "reason": "redundant_information" if not c[1] - covered else "context_budget"} for c in candidates)
    return selected, {"token_budget": token_budget, "estimated_tokens": used, "decisions": audit}


def rank_context(query, items, engine):
    """Fuse lexical, embedding and reranker signals on already eligible records.

    This uses the existing local model/cache but never stores memory IDs as RAG
    chunk IDs. All eligible records compete before the context budget is packed.
    """
    items = merge_methods(items)
    words = set(re.findall(r"\w+", query.lower()))
    for item in items:
        tokens = set(re.findall(r"\w+", item["text"].lower()))
        lexical = len(tokens & words) / max(1, len(words))
        item["score"] = lexical
        item["retrieval"] = {"mode": "lexical", "lexical_score": lexical}
    if not items or engine is None or not engine.config.enabled:
        return items
    try:
        query_vector = engine._encode_query(query)
        vectors = engine._encode_documents([item["text"] for item in items])
        scores, _ = engine.rerank(query, items)
        semantic_scores = {}
        for index, (item, vector) in enumerate(zip(items, vectors)):
            norm = math.sqrt(sum(v*v for v in vector) * sum(v*v for v in query_vector))
            semantic_scores[index] = sum(a*b for a, b in zip(vector, query_vector)) / max(norm, 1e-12)
        def ranks(values):
            """Fuse rankings rather than mixing unrelated raw model-score scales."""
            order = sorted(values, key=lambda index: (-values[index], str(items[index].get("id"))))
            return {index: rank for rank, index in enumerate(order, 1)}
        lexical_ranks = ranks({index: item["score"] for index, item in enumerate(items)})
        semantic_ranks, reranker_ranks = ranks(semantic_scores), ranks(scores)
        k = engine.config.rrf_k
        for index, item in enumerate(items):
            signals = [values[index] for values in (lexical_ranks, semantic_ranks, reranker_ranks) if index in values]
            fused = sum(1 / (k + rank) for rank in signals) / (len(signals) / (k + 1))
            item["score"] = fused
            item["retrieval"].update(mode="hybrid" if index in scores else "embedding_lexical",
                fusion_method="rrf", semantic_score=semantic_scores.get(index), cross_encoder_score=scores.get(index), hybrid_score=fused,
                lexical_rank=lexical_ranks[index], semantic_rank=semantic_ranks.get(index), reranker_rank=reranker_ranks.get(index))
    except Exception:
        if not engine.config.allow_lexical_fallback:
            raise
        for item in items:
            item["retrieval"]["mode"] = "lexical_fallback"
    return items


def record_delivery(context, items, stage, *, request_id=None, selection=None, task=None):
    """Persist exactly the memory payload supplied to a consumer, with hash binding."""
    from ..llm.trace import emit_llm_event
    artifact = context.get("artifact_manager")
    payload = {"stage": stage, "request_id": request_id, "items": [project(item) for item in items], "selection": selection or {}}
    from .procedural import facts
    payload["applicability_facts"] = facts(task or context.get("task") or {}, context.get("memory_incident"))
    if context.get("memory_incident", {}).get("evidence_ref"):
        payload["incident_evidence"] = context["memory_incident"]["evidence_ref"]
    signature = digest(payload)
    context["active_memory_delivery_sha256"] = signature
    context["active_memory_delivery_stage"] = stage
    path = None
    if artifact:
        path = str(artifact.write_json(f"memory/delivery_{signature}.json", payload, "memory_delivery"))
    refs = [{"memory_id": item.get("id"), "source_run_id": item.get("source_run_id"),
             "evidence_refs": item.get("evidence_refs", [])} for item in items]
    emit_llm_event(context, "MemoryInjected", {"run_id": context.get("run_id"), "stage": stage,
                    "request_id": request_id, "payload_sha256": signature, "artifact_path": path,
                    "memory_refs": refs, "evidence_refs": [path] if path else [], "count": len(items)})
    return signature
