"""llm layer implementation for optimizer.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from . import prompts
from .schemas import OPTIMIZATION_SUGGESTION_SCHEMA
from .trace import emit_llm_event


class LLMOptimizationEngine:
    """Coordinate LLMOptimizationEngine within the optimizer boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    def generate(
        self,
        *,
        report: dict[str, Any],
        objective: str | None,
        rag_context: list[dict[str, Any]],
        state_summary: dict[str, Any],
        client,
        fallback: Callable[[], dict[str, Any]],
        allow_rule_fallback: bool = True,
        canonical_task: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute generate at the optimizer boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            report: Value supplied by the caller and validated by the surrounding schema.
            objective: Value supplied by the caller and validated by the surrounding schema.
            rag_context: Value supplied by the caller and validated by the surrounding schema.
            state_summary: Value supplied by the caller and validated by the surrounding schema.
            client: Value supplied by the caller and validated by the surrounding schema.
            fallback: Value supplied by the caller and validated by the surrounding schema.
            allow_rule_fallback: Value supplied by the caller and validated by the surrounding schema.
            canonical_task: Full runtime task, kept separate from the display projection.

        Returns:
            The structured value promised by the function signature.
        """
        if not client.is_enabled():
            if not allow_rule_fallback:
                raise RuntimeError("LLM optimization is disabled and rule fallback is not allowed in strict mode.")
            result = fallback()
            result["llm_fallback_used"] = True
            return result
        from ..core.prompt_projection import project_payload, report_view, source_reference
        from ..core.token_budget import TokenBudgetManager
        from ..core.context_budget import input_budget
        from ..memory.context import select_context, record_delivery
        from copy import deepcopy
        summary = deepcopy(state_summary)
        pinned = client.context.get('task')
        if canonical_task is not None and pinned and canonical_task != pinned:
            raise ValueError('Optimization task conflicts with the pinned runtime task')
        task = deepcopy(canonical_task if canonical_task is not None else pinned or summary.get('task') or {})
        if 'context_ref' in task:
            raise ValueError('Optimization requires the canonical task, not a display reference')
        if 'task' in summary:
            summary['task'] = {'context_ref': 'task'}
        for key in ('report', 'report_json'):
            if key in summary:
                summary[key] = {'context_ref': 'report'}
        # Runtime finalization can pass the entire accumulated state, unlike the
        # specialist path. Keep the source, then remove repeated memory bodies.
        for key in ('rag_context', 'retrieved_memories', 'evolution_guidance'):
            if key in summary:
                summary[key] = {'context_ref': 'rag_context'}
        payload = {
            "task": task,
            "report": report_view(report),
            "objective": objective,
            "rag_context": [],
            "state_summary": summary,
            "input_source": source_reference({'task': task, 'report': report, 'state_summary': state_summary,
                                              'rag_context': rag_context}, client.context, 'optimization_input'),
        }
        max_input_tokens = input_budget(client=client)
        payload = project_payload(payload, client.context, 'optimization_input', max_input_tokens,
                                  protected=('task', 'report', 'objective', 'rag_context', 'input_source'))
        estimator = TokenBudgetManager()
        budget = max(0, max_input_tokens - estimator.estimate_tokens(payload))
        base_context = deepcopy(payload)
        selection_context = {'current_context':base_context,
                             'capabilities':('independent_integer_reference', 'quantization_preservation')}
        chosen, selection = select_context(task, rag_context, budget, client.context.get('memory_incident'), **selection_context)
        payload['rag_context'] = chosen
        while estimator.estimate_tokens(payload) > max_input_tokens and chosen:
            budget = max(0, budget - (estimator.estimate_tokens(payload) - max_input_tokens))
            chosen, selection = select_context(task, rag_context, budget, client.context.get('memory_incident'), **selection_context)
            payload['rag_context'] = chosen
        try:
            record_delivery(client.context, chosen, "optimization", selection=selection, task=task)
            result = client.complete_json(
                system_prompt=prompts.resolve_prompt(client.context, "optimizer"),
                user_prompt=json.dumps(payload, ensure_ascii=False),
                schema=OPTIMIZATION_SUGGESTION_SCHEMA,
                temperature=0.2,
            )
            emit_llm_event(
                client.context,
                "LLMOptimizationGenerated",
                {
                    "run_id": client.context.get("run_id"),
                    "suggestion_count": len(result.get("suggestions", [])),
                },
            )
            result["llm_fallback_used"] = False
            return result
        except Exception:
            if not allow_rule_fallback:
                raise
            result = fallback()
            result["llm_fallback_used"] = True
            return result
