"""llm layer implementation for reflector.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import re
from typing import Any

from ..core.context_budget import input_budget
from ..core.context_pack import ContextBlock, ContextPack
from ..core.token_budget import TokenBudgetManager
from . import prompts
from .schemas import REFLECTION_DECISION_SCHEMA
from .trace import emit_llm_event
from ..core.prompt_projection import project_payload, source_reference


def reflection_grounding(state_summary, context):
    """Supply original semantics and public candidate evidence, never hidden oracles."""
    task = state_summary.get('task') or {}
    goal = {key: task[key] for key in ('name', 'task_type', 'description', 'target', 'op_type', 'input_shape',
                                      'output_shape', 'dtype', 'top_function', 'optimization') if key in task}
    candidate_contract = task.get('candidate_contract') or {}
    goal['candidate_contract'] = {key: candidate_contract[key] for key in ('signature', 'dtype', 'operation', 'top_function')
                                  if key in candidate_contract}
    goal['goal_contract'] = state_summary.get('goal_contract') or {}
    contract = task.get('project_contract') or {}
    goal['hardware_contract'] = {key: contract[key] for key in ('top', 'part', 'clock_period', 'limits') if key in contract}
    goal_ref = source_reference(goal, context, 'reflection_goal')
    goal_view = project_payload(goal, context, 'reflection_goal', 1800)
    result = {'original_goal': {'content': goal_view, 'source': goal_ref,
                               'complete': 'context_projection' not in goal_view},
              'candidate_evidence': {'status': 'unavailable', 'complete': False, 'files': []}}
    root = context.get('run_dir')
    if not contract or not root or not (Path(root) / 'project_workspace' / 'contract.json').is_file():
        return result
    from ..core.project_workspace import project_service
    try:
        service = project_service(context)
        with service.lock:
            manifest = service.inspect()
            files, remaining = [], 8000
            # Prefer editable implementation, then public interface. All reads go
            # through the same source allowlist; oracle paths are never followed.
            for info in sorted(manifest['files'], key=lambda f: not f['editable']):
                if remaining <= 0 or len(files) >= 4:
                    break
                excerpt = service.read(info['path'], 1, 200)
                lines, chars = [], 0
                for line in excerpt['content'].splitlines():
                    if chars + len(line) + 1 > remaining:
                        break
                    lines.append(line)
                    chars += len(line) + 1
                if not lines:
                    continue
                entry = {'path': info['path'], 'sha256': info['sha256'], 'start_line': 1,
                              'end_line': len(lines), 'total_lines': info['lines'], 'content': '\n'.join(lines),
                              'complete': not excerpt['truncated'] and len(lines) == info['lines']}
                while lines and TokenBudgetManager().estimate_tokens(files + [entry]) > 2200:
                    lines.pop()
                    entry.update(content='\n'.join(lines), end_line=len(lines), complete=False)
                if not lines:
                    continue
                files.append(entry)
                remaining -= chars
            result['candidate_evidence'] = {'status': 'available', 'revision': manifest['revision'], 'files': files,
                'source': source_reference(manifest, context, 'reflection_source_manifest'),
                'total_files': len(manifest['files']),
                'complete': len(files) == len(manifest['files']) and all(f['complete'] for f in files)}
    except (ValueError, KeyError, OSError) as exc:
        result['candidate_evidence']['unavailable_reason'] = str(exc)[:500]
    return result


def diagnostic_evidence(*values):
    """Extract deduplicated errors and artifact references without embedding raw tool payloads."""
    errors, references, seen = {}, {}, set()
    pending = list(reversed(values))
    while pending:
        value = pending.pop()
        if isinstance(value, (dict, list)):
            if id(value) in seen:
                continue
            seen.add(id(value))
        if isinstance(value, dict):
            if value.get('error_type') and any(key in value for key in ('message', 'recoverable', 'source')):
                error = {key: value[key] for key in ('error_type', 'recoverable', 'source') if key in value}
                for key in ('message', 'suggested_action'):
                    if key in value:
                        error[key] = str(value[key])[:1200]
                errors.setdefault(json.dumps(error, sort_keys=True), error)
            for key, item in value.items():
                if isinstance(item, str) and (key.endswith('_path') or key in {'path', 'candidate_dir', 'work_dir'}):
                    references.setdefault(item, {'field': key, 'path': item})
                if isinstance(item, (dict, list)):
                    pending.append(item)
        elif isinstance(value, list):
            pending.extend(reversed(value))
    return list(errors.values()), list(references.values())


def reflection_payload(current_todo, observation, current_skill, state_summary, context):
    """Persist complete evidence and provide bounded, actionable reflection context."""
    grounding = reflection_grounding(state_summary, context) if state_summary.get('task') else {}
    original = {'current_todo': current_todo, 'observation': observation,
                'current_skill': current_skill, 'state_summary': state_summary, **grounding}
    original_path = None
    if context.get('run_dir'):
        safe_id = re.sub(r'[^A-Za-z0-9_.-]', '_', str(current_todo.get('id') or 'unknown'))[:100]
        raw = json.dumps(original, ensure_ascii=False, sort_keys=True, default=str)
        identity = hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]
        path = Path(context['run_dir']) / 'reflection_inputs' / f'{safe_id}_{identity}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(raw, encoding='utf-8')
        original_path = str(path)
        if context.get('artifact_manager'):
            context['artifact_manager'].register_file(path, 'reflection_input')
    errors, references = diagnostic_evidence(observation, current_todo, state_summary.get('errors', []))
    result = observation.get('observation') if isinstance(observation.get('observation'), dict) else observation
    metrics = result.get('metrics') or result.get('report') or {}
    metrics = {key: metrics[key] for key in ('status', 'latency', 'interval', 'resources', 'timing', 'resource_feasible')
               if isinstance(metrics, dict) and key in metrics}
    todo = {key: current_todo.get(key) for key in ('id', 'title', 'description', 'status', 'assigned_tool', 'assigned_specialist')}
    todo = {key: value[:500] if isinstance(value, str) else value for key, value in todo.items()}
    summary = {key: state_summary.get(key) for key in ('run_id', 'status', 'selected_path')}
    summary = {key: value[:500] if isinstance(value, str) else value for key, value in summary.items()}
    header = {'status': observation.get('status'), 'error_type': observation.get('error_type'),
              'summary': str(result.get('summary') or '')[:800]}
    contract = {
        'required_output': {'reason_summary': 'brief evidence-based diagnosis',
                            'decision': 'keep_current_flow, add_todos, or request_replan',
                            'todo_status': 'failed or blocked for an unsuccessful observation',
                            'run_status': 'partial_success, failed, or blocked',
                            'new_todos': [], 'memory_candidates': []},
        'new_todo_fields': ['title', 'description', 'assigned_tool', 'assigned_specialist', 'inputs'],
        'rules': ['Return the required_output object directly, without a wrapper.',
                  'Only propose tool/specialist pairs present in available_actions; otherwise keep new_todos empty.',
                  'Consult recovery_policy before assuming a runtime repair exists. Only candidate-chain failures owned by that policy have automatic bounded repair; project editing exhaustion does not.',
                  'For exhausted local work, assess whether a different strategy is justified within the remaining run budget. Request replanning or report a concrete blocker; never assume a fresh local loop is already scheduled.',
                  'Use request_replan when observations invalidate the remaining strategy or dependencies; leave new_todos empty for the global planner.',
                  'After an unsuccessful task, add_todos is advisory recovery intent and is routed through the global planner. It cannot append executable nodes behind a failed dependency or bypass fresh independent acceptance.',
                  'File references are evidence locations, not file contents. Do not claim to have read them.',
                  'Compare original_goal with candidate_evidence and diagnostics: distinguish a failed check, an incorrect strategy, and possible goal drift. Cite supplied file/line evidence for hypotheses; do not invent missing source or hidden verifier semantics.',
                  'If original_goal or candidate_evidence is incomplete, state that limit; do not assert full goal alignment from excerpts. Reflection is advisory and cannot certify correctness or override independent verification.',
                  'Do not change the task, acceptance criteria, trusted verifier, permissions, or current skill.',
                  'Failure hypotheses are not verified memories; keep memory_candidates empty.'],
    }
    budget = input_budget(context)
    compiled = ContextPack(blocks=[
        ContextBlock('response_contract', contract, priority=100, pinned=True),
        ContextBlock('current_todo', todo, priority=100, pinned=True),
        ContextBlock('current_skill', current_skill, priority=100, pinned=True),
        ContextBlock('state_summary', summary, priority=100, pinned=True),
        ContextBlock('recovery_policy', state_summary.get('recovery_policy', {'owner': 'unspecified'}), priority=100, pinned=True),
        ContextBlock('observation', header, priority=100, pinned=True),
        ContextBlock('full_input_reference', original_path, priority=100, pinned=True),
        *[ContextBlock(key, value, priority=100, pinned=True) for key, value in grounding.items()],
        ContextBlock('errors', errors, priority=99),
        ContextBlock('available_actions', state_summary.get('available_actions', []), priority=96),
        ContextBlock('artifact_references', references, priority=90),
        ContextBlock('metrics', metrics, priority=85),
    ], token_budget=budget).compile()
    payload = {block['category']: block['content'] for block in compiled['blocks']}
    payload['context_ledger'] = compiled['ledger']
    payload = project_payload(payload, context, 'reflection_prompt', budget,
        protected=('response_contract','current_todo','current_skill','state_summary','recovery_policy','full_input_reference',
                   'original_goal', 'candidate_evidence'))
    emit_llm_event(context, 'ContextPackBuilt', {'run_id': context.get('run_id'), 'phase': 'reflection',
        'original_estimated_tokens': TokenBudgetManager().estimate_tokens(original), **compiled['ledger']})
    return payload


class LLMReflectionEngine:
    """Coordinate LLMReflectionEngine within the reflector boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    def reflect(
        self,
        *,
        current_todo: dict[str, Any],
        observation: dict[str, Any],
        current_skill: str | None,
        state_summary: dict[str, Any],
        client,
    ) -> dict[str, Any]:
        """Execute reflect at the reflector boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            current_todo: Value supplied by the caller and validated by the surrounding schema.
            observation: Value supplied by the caller and validated by the surrounding schema.
            current_skill: Value supplied by the caller and validated by the surrounding schema.
            state_summary: Value supplied by the caller and validated by the surrounding schema.
            client: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        payload = reflection_payload(current_todo, observation, current_skill, state_summary, client.context)
        result = client.complete_json(
            system_prompt=prompts.resolve_prompt(client.context, "reflection"),
            user_prompt=json.dumps(payload, ensure_ascii=False),
            schema=REFLECTION_DECISION_SCHEMA,
            temperature=0.0,
        )
        emit_llm_event(
            client.context,
            "LLMReflectionDecision",
            {
                "run_id": client.context.get("run_id"),
                "todo_id": current_todo.get("id"),
                "decision": result.get("decision"),
                "todo_status": result.get("todo_status"),
            },
        )
        return result
