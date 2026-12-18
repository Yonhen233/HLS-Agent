"""llm layer implementation for planner.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import json
from typing import Any

from ..core.context_window import ContextWindowManager
from ..core.context_pack import ContextBlock, ContextPack
from . import prompts
from .schemas import TODO_PLAN_SCHEMA
from .trace import emit_llm_event


class LLMTodoPlanner:
    """Coordinate LLMTodoPlanner within the planner boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    def __init__(self):
        """Implement the internal __init__ helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Returns:
            The structured value promised by the function signature.
        """
        self.context_window = ContextWindowManager()

    def plan(
        self,
        *,
        task: dict[str, Any],
        skill_context: dict[str, Any],
        available_tools: list[str],
        available_specialists: list[str],
        retrieved_memories: list[dict[str, Any]],
        client,
        layered_tool_view: dict[str, Any] | None = None,
        goal_contract: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute plan at the planner boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            task: Value supplied by the caller and validated by the surrounding schema.
            skill_context: Value supplied by the caller and validated by the surrounding schema.
            available_tools: Value supplied by the caller and validated by the surrounding schema.
            available_specialists: Value supplied by the caller and validated by the surrounding schema.
            retrieved_memories: Value supplied by the caller and validated by the surrounding schema.
            client: Value supplied by the caller and validated by the surrounding schema.
            layered_tool_view: Value supplied by the caller and validated by the surrounding schema.
            goal_contract: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        layered_tool_view = layered_tool_view or {}
        candidate_skill_tools = {
            tool
            for skill in skill_context.get("available_skills", [])
            for tool in skill.get("allowed_tools", [])
        }
        candidate_skill_specialists = {
            specialist
            for skill in skill_context.get("available_skills", [])
            for specialist in skill.get("allowed_specialists", [])
        }
        direct_tools = [
            tool
            for tool in layered_tool_view.get("direct_tools", available_tools)
            if not candidate_skill_tools or tool in candidate_skill_tools
        ]
        specialists = []
        for item in layered_tool_view.get("specialists", available_specialists):
            specialist_name = item.get("name") if isinstance(item, dict) else item
            if not candidate_skill_specialists or specialist_name in candidate_skill_specialists:
                specialists.append(item)
        blocks = [
            ContextBlock("task", task, priority=100, pinned=True, source="user"),
            ContextBlock("goal_contract", goal_contract or {}, priority=100, pinned=True, source="acceptance_gate"),
            ContextBlock("skill_context", skill_context, priority=90, pinned=True, source="skill_registry"),
            ContextBlock("main_agent_actions", layered_tool_view.get("main_agent_actions"), priority=80),
            ContextBlock("direct_tools", direct_tools, priority=85),
            ContextBlock("direct_tool_contracts", [
                item
                for item in layered_tool_view.get("direct_tool_specs", [])
                if item.get("name") in direct_tools
            ], priority=75),
            ContextBlock("available_specialists", specialists, priority=80),
            ContextBlock("skill_tool_contracts", [
                {
                    "skill": skill.get("name"),
                    "context_ref": f"skill_context.available_skills[{index}]",
                }
                for index, skill in enumerate(skill_context.get("available_skills", []))
            ], priority=75),
            ContextBlock(
                "retrieved_memories",
                self.context_window.compact_records(retrieved_memories, max_tokens=1200),
                priority=60,
                source="memory",
            ),
            ContextBlock("instructions", [
                "Return selected_skill, skill_usage, reason_summary, and todos.",
                "Each todo should include title, assigned_tool, assigned_specialist, dependencies, and inputs.",
                "Main Agent can only directly use direct_tools and tools listed in the selected skill contract.",
                "For specialist-owned work, assign the specialist and the intended tool, but do not expose or invoke specialist private tools from Main Agent ReAct.",
                "Schedule only direct_tools or specialist capability_tools shown here as DAG entrypoints. A Skill's allowed_tools also includes local primitives for internal loops; these are not separate DAG tasks.",
                "A blocked outcome is owned by runtime capability/recovery gates, not a selectable Skill or implementation path. Do not infer rejection from benchmark labels.",
                "Every plan_required Goal Contract requirement must be covered by at least one todo; the runtime will reject or repair incomplete plans.",
            ], priority=100, pinned=True, source="system"),
        ]
        from ..core.context_budget import input_budget
        max_context_tokens = input_budget(client=client)
        # Catalog prose repeats playbooks that specialists receive after routing.
        # Keep every skill and every authority/acceptance field in the planner;
        # retain the original narrative in a sealed source rather than raising
        # the limit or cutting the catalog to an arbitrary number of skills.
        from ..core.prompt_projection import source_reference
        from copy import deepcopy
        contracts_source = source_reference({'skill_context':skill_context,'goal_contract':goal_contract},
                                            client.context, 'planning_contracts')
        skill_view = deepcopy(skill_context)
        prose = {'purpose','procedure','examples','pitfalls','tags','verification_guidance'}
        skill_view['available_skills'] = [{key:value for key,value in skill.items() if key not in prose}
                                         for skill in skill_context.get('available_skills', [])]
        goal_view = deepcopy(goal_contract or {})
        goal_view['requirements'] = [{key:value for key,value in requirement.items() if key != 'description'}
                                     for requirement in goal_view.get('requirements', [])]
        for block in blocks:
            if block.category == 'skill_context':
                block.content = skill_view
            if block.category == 'goal_contract':
                block.content = goal_view
        compiled = ContextPack(blocks=blocks, token_budget=max_context_tokens, query=json.dumps(task, ensure_ascii=False)).compile()
        user_payload = {item["category"]: item["content"] for item in compiled["blocks"]}
        user_payload["context_ledger"] = compiled["ledger"]
        user_payload['contracts_source'] = contracts_source
        schema = TODO_PLAN_SCHEMA
        if task.get('task_type') == 'hls_project':
            from .plan_contract import PROJECT_ACTIONS, constrained_plan_schema
            actions = [a for a in PROJECT_ACTIONS if not candidate_skill_tools or a['assigned_tool'] in candidate_skill_tools]
            user_payload['available_actions'] = actions
            schema = constrained_plan_schema(actions)
        from ..core.prompt_projection import project_payload
        user_payload = project_payload(user_payload, client.context, 'plan', max_context_tokens,
            protected=('task','goal_contract','skill_context','instructions','contracts_source'))
        emit_llm_event(client.context, "ContextPackBuilt", {"run_id": client.context.get("run_id"), "phase": "plan", **compiled["ledger"]})
        result = client.complete_json(
            system_prompt=prompts.resolve_prompt(client.context, "todo_planner"),
            user_prompt=json.dumps(user_payload, ensure_ascii=False),
            schema=schema,
            temperature=0.0,
        )
        if task.get('task_type') == 'hls_project' and result.get('selected_skill') == 'project_optimization_flow':
            from .plan_contract import compile_project_acceptance
            result = compile_project_acceptance(result)
        emit_llm_event(
            client.context,
            "LLMPlanGenerated",
            {
                "run_id": client.context.get("run_id"),
                "selected_skill": result.get("selected_skill"),
                "skill_usage_mode": result.get("skill_usage"),
                "todo_count": len(result.get("todos", [])),
            },
        )
        return result
