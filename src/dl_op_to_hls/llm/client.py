"""llm layer implementation for client.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import json
import hashlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import threading
from copy import copy
from types import MethodType
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..core.budgets import BudgetExceededError, BudgetScopeExceededError
from ..core.errors import AgentRuntimeError, build_error
from . import prompts
from .config import LLMConfig
from .schemas import validate_required
from .trace import emit_llm_event
from .streaming import StreamCapture, StreamProtocolError, StreamDeadlineError
from .transport import route_observation, response_observation, failure_kind


class LLMRecordingError(RuntimeError):
    """Do not retry a billed HTTP request because local recording failed."""


@dataclass
class LLMClient:
    """Coordinate LLMClient within the client boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    config: LLMConfig = field(default_factory=LLMConfig.from_env)
    context: dict[str, Any] = field(default_factory=dict)
    _window_start_ts: float = field(default=0.0, init=False, repr=False)
    _window_bytes_used: int = field(default=0, init=False, repr=False)
    _last_request_ts: float = field(default=0.0, init=False, repr=False)
    _cooldown_until_ts: float = field(default=0.0, init=False, repr=False)
    _adaptive_min_interval_sec: float = field(default=0.0, init=False, repr=False)
    _call_sequence: int = field(default=0, init=False, repr=False)
    _previous_input_tokens: int = field(default=0, init=False, repr=False)
    _rate_lock: Any = field(default_factory=threading.RLock, init=False, repr=False)

    def fork_context(self, context, *, role):
        """Isolate mutable role fields; retain shared budget, recording and rate admission."""
        fork = copy(self)
        allowed = ('run_id', 'run_dir', 'hooks', 'artifact_manager', 'permission_gate',
                   'run_budget', 'release_manifest', 'skill_scope', 'prompt_overrides',
                   'project_coordination', 'record_llm_payloads')
        fork.context = {k: context[k] for k in allowed if k in context}
        fork.context.update(llm_stage=role, specialist_name=role, context_role=role)
        fork._rate_owner = getattr(self, '_rate_owner', self)
        if not hasattr(fork._rate_owner, '_rate_lock'):
            fork._rate_owner._rate_lock = threading.RLock()
        # Test/injected providers can bind a method on the instance, not its class.
        for name, value in vars(self).items():
            if isinstance(value, MethodType) and value.__self__ is self:
                setattr(fork, name, MethodType(value.__func__, fork))
        fork.context['llm_client'] = fork
        return fork

    def set_context(self, context: dict[str, Any]) -> None:
        """Execute set_context at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            context: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        self.context = context

    def active_model(self) -> str:
        """Execute active_model at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        release = (self.context.get("release_manifest") or {}).get("model:main-agent") or {}
        return str(release.get("selected_version") or self.config.model)

    def active_provider(self) -> str:
        """Execute active_provider at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        release = (self.context.get("release_manifest") or {}).get("model:main-agent") or {}
        return str((release.get("selected_config") or {}).get("provider") or self.config.provider)

    def active_base_url(self) -> str:
        """Execute active_base_url at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        release = (self.context.get("release_manifest") or {}).get("model:main-agent") or {}
        return str((release.get("selected_config") or {}).get("base_url") or self.config.base_url)

    def is_enabled(self) -> bool:
        """Execute is_enabled at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        return self.config.configured

    def _sync_window(self, now_ts: float) -> None:
        """Implement the internal _sync_window helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            now_ts: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if self._window_start_ts == 0.0:
            self._window_start_ts = now_ts
            return
        if now_ts - self._window_start_ts >= 60.0:
            self._window_start_ts = now_ts
            self._window_bytes_used = 0

    def _pre_request_throttle(self, request_bytes: int) -> None:
        owner = getattr(self, '_rate_owner', self)
        with owner._rate_lock:
            owner._admit_request(request_bytes)
            owner._window_bytes_used += max(0, request_bytes)
            owner._last_request_ts = time.time()

    def _admit_request(self, request_bytes: int) -> None:
        """Implement the internal _pre_request_throttle helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            request_bytes: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        now_ts = time.time()
        if self._cooldown_until_ts > now_ts:
            time.sleep(self._cooldown_until_ts - now_ts)
            now_ts = time.time()

        self._sync_window(now_ts)

        effective_min_interval = max(self.config.min_request_interval_sec, self._adaptive_min_interval_sec)
        if effective_min_interval > 0 and self._last_request_ts > 0:
            elapsed = now_ts - self._last_request_ts
            if elapsed < effective_min_interval:
                time.sleep(effective_min_interval - elapsed)
                now_ts = time.time()
                self._sync_window(now_ts)

        if self.config.rate_bytes_per_minute > 0:
            projected = self._window_bytes_used + request_bytes
            if projected > self.config.rate_bytes_per_minute:
                wait_s = max(0.0, 60.0 - (now_ts - self._window_start_ts))
                if wait_s > 0:
                    time.sleep(wait_s)
                    now_ts = time.time()
                    self._sync_window(now_ts)

    def _record_usage(self, request_bytes: int, response_bytes: int) -> None:
        owner = getattr(self, '_rate_owner', self)
        with owner._rate_lock:
            owner._sync_window(time.time())
            owner._window_bytes_used += max(0, response_bytes)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        temperature: float = 0.0,
    ) -> dict:
        """Execute complete_json at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            system_prompt: Value supplied by the caller and validated by the surrounding schema.
            user_prompt: Value supplied by the caller and validated by the surrounding schema.
            schema: Value supplied by the caller and validated by the surrounding schema.
            temperature: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if not self.is_enabled():
            raise AgentRuntimeError(
                build_error(
                    "LLMGenerationError",
                    "LLM is not enabled or API key is missing.",
                    recoverable=True,
                    source="llm.complete_json",
                    suggested_action="Set DL_OP_TO_HLS_LLM_ENABLED=1 and provide DL_OP_TO_HLS_LLM_API_KEY.",
                )
            )

        from ..core.role_context import fit_json_prompt
        user_prompt = fit_json_prompt(self, self.context, system_prompt, user_prompt, schema)
        policy = self._json_request_policy(schema)
        previous_policy = self.context.get("_llm_request_policy")
        previous_stage = self.context.get("llm_stage")
        self.context["_llm_request_policy"] = policy
        self.context["llm_stage"] = policy["stage"]
        emit_llm_event(
            self.context,
            "LLMCallStarted",
            {
                "run_id": self.context.get("run_id"),
                "prompt_type": "json",
                "model": self.active_model(),
                "schema_name": schema.get("title", "unnamed_schema"),
            },
        )
        try:
            # json_object only guarantees parseable JSON. Supply the actual
            # contract on the first request, not just during a repair call.
            contract = {key: value for key, value in schema.items() if key not in {"examples", "x-inference-role"}}
            structured_prompt = system_prompt + "\nRequired JSON output contract:\n" + json.dumps(contract, ensure_ascii=False)
            text = self.complete_text(structured_prompt, user_prompt, temperature=temperature, force_json=True)
            from ..core.operations import response_saved
            response_saved(text, schema['title'])
            repaired = False
            try:
                payload = self._parse_json_payload(text)
            except json.JSONDecodeError as parse_exc:
                if schema.get("title") == "CandidateGenerationSchema":
                    artifact_path = self._write_llm_debug_artifact(
                        schema=schema,
                        error=str(parse_exc),
                        raw_text=text,
                        parsed_payload=None,
                    )
                    raise AgentRuntimeError(
                        build_error(
                            "LLMGenerationError",
                            "Candidate response was incomplete or malformed; regenerate the complete candidate instead of repairing partial source code.",
                            recoverable=True,
                            source="llm.complete_json",
                            suggested_action="Regenerate the candidate with a compact implementation and complete JSON payload.",
                            details={
                                "failure_kind": "candidate_payload_incomplete",
                                **({"llm_debug_artifact": artifact_path} if artifact_path else {}),
                            },
                        )
                    ) from parse_exc
                repaired = True
                payload = self._repair_json_payload(
                    original_text=text,
                    parsed_payload=None,
                    schema=schema,
                    validation_error=str(parse_exc),
                    context_prompt=user_prompt,
                )
            try:
                payload = self._normalize_payload(payload, schema)
                validate_required(payload, schema)
            except Exception as validation_exc:
                if schema.get('title') == 'TodoPlanDecision' and not repaired:
                    from .decision_codec import ProposalValidationError
                    raise ProposalValidationError(str(validation_exc), payload) from validation_exc
                if repaired:
                    raise
                repaired = True
                payload = self._repair_json_payload(
                    original_text=text,
                    parsed_payload=payload,
                    schema=schema,
                    validation_error=str(validation_exc),
                    context_prompt=user_prompt,
                )
            emit_llm_event(
                self.context,
                "LLMCallFinished",
                {
                    "run_id": self.context.get("run_id"),
                    "prompt_type": "json",
                    "model": self.active_model(),
                    "status": "success",
                },
            )
            from ..core.operations import reply_validated
            reply_validated(payload, schema['title'])
            return payload
        except Exception as exc:
            emit_llm_event(
                self.context,
                "LLMCallFailed",
                {
                    "run_id": self.context.get("run_id"),
                    "prompt_type": "json",
                    "model": self.active_model(),
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            )
            from .structured_recovery import AdvisoryFormatError
            from .decision_codec import ProposalValidationError, AmbiguousJSONError
            from .structured_recovery import DecisionRegenerationRequired
            if (schema.get('title') == 'TodoPlanDecision' and 'text' in locals()
                    and isinstance(exc, (AmbiguousJSONError, DecisionRegenerationRequired, json.JSONDecodeError))):
                # The received main proposal has no effects. Request an explicit corrected
                # main decision, not a guessed format repair or a failed expert assignment.
                raise ProposalValidationError(str(exc), {'unparsed_response': text}) from exc
            if isinstance(exc, ProposalValidationError):
                raise
            if isinstance(exc, (LLMRecordingError, OSError)):
                raise AgentRuntimeError(build_error('ProjectEvidenceIntegrityError', str(exc),
                    recoverable=False, source='llm.complete_json')) from exc
            if schema.get('title') == 'GoalFeedback' and 'text' in locals():
                # A malformed advisory has one shared format repair, then becomes unavailable.
                # Transport/permission/budget errors remain their original categories.
                if isinstance(exc, ValueError):
                    raise AdvisoryFormatError(str(exc), locals().get('payload', text)) from exc
            if isinstance(exc, (AgentRuntimeError, AdvisoryFormatError)):
                raise
            artifact_path = self._write_llm_debug_artifact(
                schema=schema,
                error=str(exc),
                raw_text=locals().get("text", ""),
                parsed_payload=locals().get("payload", None),
            )
            from .structured_recovery import DecisionRegenerationRequired
            raise AgentRuntimeError(
                build_error(
                    "LLMGenerationError",
                    str(exc),
                    recoverable=True,
                    source="llm.complete_json",
                    details={**({"llm_debug_artifact": artifact_path} if artifact_path else {}),
                             **({'failure_kind':'decision_regeneration_required'} if isinstance(exc, DecisionRegenerationRequired) else {})},
                )
            ) from exc
        finally:
            if previous_policy is None:
                self.context.pop("_llm_request_policy", None)
            else:
                self.context["_llm_request_policy"] = previous_policy
            if previous_stage is None:
                self.context.pop("llm_stage", None)
            else:
                self.context["llm_stage"] = previous_stage

    def complete_action(self, *, system_prompt, user_prompt, catalog, groups, mode, max_context_tokens, seen_call_ids=()):
        """Use the provider tool protocol without a text-to-action fallback."""
        from .native_actions import catalog_tools, bounded_messages, decode_packet, rejection_error, native_snapshot, WORK_NOTE, RETURN, estimate_messages, native_messages, ActionProtocolError, completed_history_checkpoint
        from ..core.json_schema import SchemaValidationError
        tools, mapping = catalog_tools(catalog, assignment_return=bool(self.context.get("project_coordination")))
        # Input schemas travel in native tools; retain semantic output views in
        # the current snapshot without duplicating those input schemas.
        snapshot = json.loads(user_prompt)
        return_requested = bool(snapshot.get('return_requested'))
        control = snapshot.get('context_control') or {}
        # Maintenance uses prior author memory and new receipts from its first
        # attempt. Opaque groups remain immutable in the execution journal.
        wire_groups = [] if control else groups
        from ..core.context_lifecycle import stable_json
        prompt = stable_json(native_snapshot(snapshot, wire_groups))
        policy = self._json_request_policy({'title': 'ToolProgramDecision', 'x-inference-role': 'code_edit'})
        if (snapshot.get('context_control') or {}).get('attempt', 0):
            policy = {**policy, 'thinking': 'disabled', 'reasoning_effort': None}
        old_policy, old_stage = self.context.get('_llm_request_policy'), self.context.get('llm_stage')
        self.context.update(_llm_request_policy=policy, llm_stage='ToolProgramDecision')
        self.context.pop('_native_response_ref', None)
        emit_llm_event(self.context, 'LLMCallStarted', {'run_id':self.context.get('run_id'),
            'prompt_type':'native_tools', 'model':self.active_model(), 'schema_name':'ToolProgramDecision'})
        try:
            # Phase is a persisted Runtime decision, never a transport side effect.
            compact = control.get('phase') == 'checkpoint'
            return_requested = control.get('phase') == 'return' or return_requested
            if compact or return_requested:
                allowed = WORK_NOTE if compact else RETURN
                tools = [t for t in tools if t['function']['name'] == allowed]
            messages, retained, stats = bounded_messages(system_prompt, prompt, tools, wire_groups, max_context_tokens,
                                                         allow_eviction=False)
            # Omitted repair history remains in the same journal, unchanged.
            retained = groups
            stats.update(compaction_requested=compact, return_requested=return_requested,
                         maintenance=control, pressure_policy=control.get('pressure'))
            if compact:
                compact_view = {**snapshot, 'recent_observations': []}
                compact_view.pop('context_checkpoint', None)
                from .native_actions import estimate_native
                stats['checkpoint_fixed_estimate'] = estimate_native(system_prompt, compact_view, tools)
            message = self.complete_text(system_prompt, prompt, temperature=0,
                                         _native_tools=tools, _native_messages=messages)
            from ..core.operations import response_saved
            response_saved(json.dumps({'message': message, 'retained': retained, 'stats': stats,
                                       'response_ref': self.context.get('_native_response_ref')}, ensure_ascii=False),
                           'ToolProgramDecision')
            decision = decode_packet({'message': message, 'retained': retained, 'stats': stats,
                                      'response_ref': self.context.get('_native_response_ref')},
                                     mapping, mode, seen_call_ids)
            for original, canonical in zip(message['tool_calls'], decision['_native']['assistant']['tool_calls']):
                if original['function']['name'] != canonical['function']['name']:
                    emit_llm_event(self.context, 'NativeToolNameNormalized', {'run_id': self.context.get('run_id'),
                        'provider_call_id': original['id'], 'registry_name': original['function']['name'],
                        'wire_name': canonical['function']['name'], 'response_ref': self.context.get('_native_response_ref')})
            emit_llm_event(self.context, 'LLMCallFinished', {'run_id':self.context.get('run_id'),
                'prompt_type':'native_tools','model':self.active_model(),'status':'success'})
            return decision
        except (ActionProtocolError, SchemaValidationError) as exc:
            error = rejection_error(exc, locals().get('message'), self.context.get('_native_response_ref'), seen_call_ids)
            emit_llm_event(self.context, 'LLMCallFailed', {'run_id':self.context.get('run_id'),
                'prompt_type':'native_tools','error_type':error.error_type,'message':str(exc)})
            raise AgentRuntimeError(error) from exc
        finally:
            for key, old in (('_llm_request_policy',old_policy), ('llm_stage',old_stage)):
                if old is None: self.context.pop(key,None)
                else: self.context[key] = old

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        force_json: bool = False,
        _finalization_attempted: bool = False,
        _native_tools=None,
        _native_messages=None,
    ) -> str:
        """Execute complete_text at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            system_prompt: Value supplied by the caller and validated by the surrounding schema.
            user_prompt: Value supplied by the caller and validated by the surrounding schema.
            temperature: Value supplied by the caller and validated by the surrounding schema.
            force_json: Value supplied by the caller and validated by the surrounding schema.
            _finalization_attempted: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if not self.is_enabled():
            raise AgentRuntimeError(
                build_error(
                    "LLMGenerationError",
                    "LLM is not enabled or API key is missing.",
                    recoverable=True,
                    source="llm.complete_text",
                )
            )
        permission_gate = self.context.get("permission_gate")
        if permission_gate is not None:
            network_decision = permission_gate.check_url(self.active_base_url())
            if network_decision["decision"] != "allow":
                raise AgentRuntimeError(
                    build_error(
                        "PermissionDeniedError",
                        network_decision["reason"],
                        recoverable=True,
                        source="llm.complete_text",
                        suggested_action="Allow-list the configured LLM provider domain in permissions.yaml.",
                    )
                )
        if self.active_provider().lower() not in {"openai", "openai-compatible"}:
            raise AgentRuntimeError(
                build_error(
                    "LLMGenerationError",
                    f"Unsupported provider: {self.active_provider()}",
                    recoverable=True,
                    source="llm.complete_text",
                )
            )

        self._call_sequence += 1
        call_id = "llm_" + uuid.uuid4().hex
        stage = str(
            self.context.get("llm_stage")
            or self.context.get("current_todo_id")
            or self.context.get("specialist_name")
            or "unclassified"
        )
        request_policy = self.context.get("_llm_request_policy") or {}
        effective_max_tokens = None if self.config.output_limit_field == 'provider_default' else min(
            self.config.max_output_tokens,
            int(request_policy.get("max_output_tokens") or self.config.max_output_tokens),
        )
        body: dict[str, Any] = {
            "model": self.active_model(),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if effective_max_tokens is not None:
            body[self.config.output_limit_field] = effective_max_tokens
        thinking_mode = request_policy.get("thinking")
        if thinking_mode in {"enabled", "disabled"} and self.active_model().lower().startswith("deepseek"):
            body["thinking"] = {"type": thinking_mode}
            if thinking_mode == "enabled":
                body["reasoning_effort"] = str(request_policy.get("reasoning_effort") or "low")
        if force_json:
            body["response_format"] = {"type": "json_object"}
        if _native_tools is not None:
            if force_json:
                raise ValueError('Native tools and JSON output are separate protocols')
            body.update(tools=_native_tools, messages=_native_messages, tool_choice='auto')
        if self.config.stream:
            body.update(stream=True, stream_options={'include_usage': True})
        request_raw = json.dumps(body).encode("utf-8")
        request_bytes = len(request_raw)
        # Use the same meter for native assembly and request admission.
        # Opaque reasoning, schemas and message framing are included once.
        from .native_actions import estimate_messages
        from ..core.context_budget import context_budget
        from types import SimpleNamespace
        estimated_input_tokens = estimate_messages(body['messages'], body.get('tools', []))
        route = SimpleNamespace(base_url=self.active_base_url(), model=self.active_model(),
            max_output_tokens=effective_max_tokens,
            **{key:getattr(self.config,key) for key in
               ('context_window_tokens','context_max_input_tokens','context_output_reserve_tokens')})
        allocation = context_budget(route)
        from ..core.context_lifecycle import record_prefix_measurement
        prefix_stats = record_prefix_measurement(self.context, stage, body['messages'], body.get('tools', []))
        emit_llm_event(self.context, 'LLMContextAllocated', {'stage':stage,
            'estimated_input_tokens':estimated_input_tokens, 'prefix_reuse': prefix_stats, **allocation})
        if estimated_input_tokens > allocation['max_input_tokens']:
            raise AgentRuntimeError(build_error('ContextCapacityError',
                'Assembled request exceeds its model-aware context allocation', recoverable=False,
                source='llm.complete_text', details={'estimated_input_tokens':estimated_input_tokens, **allocation}))
        run_budget = self.context.get("run_budget")
        request = urllib.request.Request(
            self._chat_completions_url(),
            data=request_raw,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        payload: dict[str, Any] | None = None
        max_retries = 0 if stage == 'ProgressAssessment' else 3
        request_started = time.perf_counter()
        for attempt in range(max_retries + 1):
            if self.context.get('advisory_stop') and self.context['advisory_stop'].is_set():
                from .structured_recovery import AdvisoryFormatError
                raise AdvisoryFormatError('Project ended; no further advisory HTTP request', None)
            request_id = f"{call_id}_{attempt + 1}"
            if run_budget is not None:
                try:
                    run_budget.reserve_llm_call(estimated_input_tokens, max_output_tokens=effective_max_tokens,
                                               request_id=request_id, count_call=attempt == 0, stage=stage,
                                               retry_of=f'{call_id}_{attempt}' if attempt else None)
                except BudgetExceededError as exc:
                    error_type = 'BudgetScopeExceededError' if isinstance(exc, BudgetScopeExceededError) else 'BudgetExceededError'
                    emit_llm_event(self.context, 'BudgetExceeded', {'run_id': self.context.get('run_id'),
                        'budget_type': 'local_scope' if isinstance(exc, BudgetScopeExceededError) else 'llm',
                        'stage': stage, 'request_id': request_id, 'message': str(exc)})
                    raise AgentRuntimeError(build_error(error_type, str(exc), recoverable=True, source='llm.complete_text',
                        details={'admission_only': attempt == 0, 'prior_http_attempts': attempt})) from exc
                emit_llm_event(self.context, 'LLMBudgetReserved', {'request_id': request_id, 'call_id': call_id,
                    'reservation': run_budget.to_dict()['llm_reservations'][request_id], 'stage': stage})
            throttle_start = time.perf_counter()
            self._pre_request_throttle(request_bytes)
            throttle_wait = time.perf_counter() - throttle_start
            if self.context.get('advisory_stop') and self.context['advisory_stop'].is_set():
                if run_budget is not None:
                    run_budget.release_unissued_request(request_id)
                    emit_llm_event(self.context, 'LLMBudgetReleased', {'request_id': request_id, 'reason': 'terminal_before_send'})
                from .structured_recovery import AdvisoryFormatError
                raise AdvisoryFormatError('Project ended during advisory admission; request not sent', None)
            if throttle_wait > .01:
                emit_llm_event(self.context, "LLMThrottleWait", {"call_id":call_id, "seconds":throttle_wait})
            try:
                request_ref = self._archive_exchange("request", request_id, request_raw, {"stage":stage, "attempt":attempt + 1})
            except LLMRecordingError:
                if run_budget is not None:
                    run_budget.release_unissued_request(request_id)
                    emit_llm_event(self.context, 'LLMBudgetReleased', {'request_id': request_id, 'reason': 'request_not_sent'})
                raise
            emit_llm_event(self.context, "LLMRequestStarted", {
                "run_id": self.context.get("run_id"), "call_id": call_id,
                "request_id": request_id, "attempt": attempt + 1,
                "stage": stage, "model": self.active_model(),
                "purpose": self.context.get("llm_request_purpose", "task"),
                "prefix_reuse": prefix_stats,
                "request_payload": request_ref,
                "memory_delivery_sha256": self.context.get("active_memory_delivery_sha256")
                    if {"CandidateGenerationSchema": "candidate_generation", "OptimizationSuggestionSchema": "optimization"}.get(stage)
                    == self.context.get("active_memory_delivery_stage") else None,
            })
            attempt_started = time.perf_counter()
            deadline = time.monotonic() + self.config.total_timeout_seconds
            transport = {**route_observation(self._chat_completions_url()), 'phase': 'opening_response',
                         'read_timeout_seconds': self.config.read_timeout_seconds,
                         'total_timeout_seconds': self.config.total_timeout_seconds}
            capture = None
            try:
                with urllib.request.urlopen(request, timeout=min(self.config.read_timeout_seconds, self.config.total_timeout_seconds)) as response:
                    transport.update(response_observation(response))
                    transport['headers_after_ms'] = round((time.perf_counter()-attempt_started)*1000, 3)
                    emit_llm_event(self.context, 'LLMResponseHeadersReceived', {'request_id':request_id, 'transport':dict(transport)})
                    content_type = getattr(response, 'headers', {}).get('Content-Type', '')
                    stream_ref = None
                    if 'text/event-stream' in content_type.lower():
                        transport['phase'] = 'stream'
                        capture = StreamCapture(allow_tool_calls=_native_tools is not None)
                        def identify(event):
                            ref = self._archive_exchange('identity', request_id, json.dumps(event).encode(), {})
                            emit_llm_event(self.context, 'LLMStreamIdentity', {'request_id': request_id,
                                'provider_generation_id': event['id'], 'identity_payload': ref})
                        try:
                            assembled = capture.consume(response, identity=identify, timeout=self.config.total_timeout_seconds,
                                deadline=deadline, idle_timeout=self.config.read_timeout_seconds)
                        finally:
                            transport['stream'] = capture.diagnostics()
                            stream_ref = self._archive_exchange('stream', request_id, bytes(capture.raw),
                                {'provider_generation_id': capture.provider_id, 'complete': bool(capture.done and capture.finish_reason),
                                 'transport':dict(transport)})
                            emit_llm_event(self.context, 'LLMStreamRecorded', {'request_id': request_id,
                                'provider_generation_id': capture.provider_id, 'stream_payload': stream_ref,
                                'complete': bool(capture.done and capture.finish_reason)})
                        raw = json.dumps(assembled).encode('utf-8')
                    else:
                        transport['phase'] = 'response_body'
                        raw = response.read()
                        if time.monotonic() >= deadline:
                            raise StreamDeadlineError('Model response exceeded total deadline')
                    self._record_usage(request_bytes, len(raw))
                    latency = round((time.perf_counter() - attempt_started) * 1000, 3)
                    response_ref = self._archive_exchange("response", request_id, raw,
                        {"http_status":getattr(response, "status", 200), "network_ms":latency,
                         'assembled_from_stream': stream_ref, 'transport':dict(transport)})
                    emit_llm_event(self.context, "LLMResponseReceived", {"call_id":call_id, "request_id":request_id,
                                   "response_payload":response_ref, "network_ms":latency})
                    payload = json.loads(raw.decode("utf-8"))
                    break
            except urllib.error.HTTPError as exc:  # pragma: no cover - network path
                raw_error = exc.read()
                transport.update(failure_kind=failure_kind(exc, transport['phase']), http_status=exc.code)
                error_ref = self._archive_exchange("error", request_id, raw_error, {"http_status":exc.code, 'transport':dict(transport)})
                emit_llm_event(self.context, "LLMRequestFailed", {
                    "call_id": call_id, "request_id": request_id,
                    "error_type": "HTTPError", "http_status": exc.code, "usage_known": False,
                    "error_payload":error_ref, 'transport':dict(transport), "network_ms":round((time.perf_counter() - attempt_started) * 1000, 3),
                })
                text = raw_error.decode("utf-8", errors="replace")
                if self.config.api_key:
                    text = text.replace(self.config.api_key, "<redacted>")
                self._record_usage(request_bytes, len(text.encode("utf-8", errors="ignore")))
                should_retry = exc.code in {429, 500, 502, 503, 504} and attempt < max_retries
                if should_retry:
                    backoff = 2**attempt
                    if exc.code == 429:
                        retry_after_header = exc.headers.get("Retry-After") if exc.headers else None
                        retry_after = 0
                        if retry_after_header:
                            try:
                                retry_after = int(float(retry_after_header))
                            except Exception:
                                retry_after = 0
                        backoff = max(backoff, retry_after, self.config.min_retry_429_seconds)
                        owner = getattr(self, '_rate_owner', self)
                        with owner._rate_lock:
                            owner._adaptive_min_interval_sec = max(owner._adaptive_min_interval_sec, float(backoff))
                            owner._cooldown_until_ts = max(owner._cooldown_until_ts, time.time() + backoff)
                    emit_llm_event(self.context, "LLMRetryScheduled", {"request_id":request_id, "delay_seconds":backoff, "reason":"HTTPError"})
                    time.sleep(backoff)
                    continue
                raise AgentRuntimeError(
                    build_error(
                        "LLMGenerationError",
                        f"OpenAI API HTTP error: {exc.code} {text[:500]}",
                        recoverable=True,
                        source="llm.complete_text",
                    )
                ) from exc
            except LLMRecordingError:
                raise
            except Exception as exc:  # pragma: no cover - network path
                transport['failure_kind'] = failure_kind(exc, transport['phase'])
                error_ref = self._archive_exchange("error", request_id, str(exc).encode("utf-8"),
                    {"error_type":type(exc).__name__, 'transport':dict(transport)})
                emit_llm_event(self.context, "LLMRequestFailed", {
                    "call_id": call_id, "request_id": request_id,
                    "error_type": type(exc).__name__, "usage_known": False,
                    "error_payload":error_ref, 'transport':dict(transport), "network_ms":round((time.perf_counter() - attempt_started) * 1000, 3),
                })
                if attempt < max_retries and not isinstance(exc, StreamProtocolError):
                    emit_llm_event(self.context, "LLMRetryScheduled", {"request_id":request_id, "delay_seconds":2**attempt, "reason":type(exc).__name__})
                    time.sleep(2**attempt)
                    continue
                raise AgentRuntimeError(
                    build_error(
                        "LLMGenerationError",
                        f"OpenAI API call failed: {exc}",
                        recoverable=not isinstance(exc, StreamProtocolError),
                        source="llm.complete_text",
                        details={'failure_kind': transport['failure_kind'], 'transport':dict(transport)},
                    )
                ) from exc
        if payload is None:
            raise AgentRuntimeError(
                build_error(
                    "LLMGenerationError",
                    "OpenAI API call failed after retries.",
                    recoverable=True,
                    source="llm.complete_text",
                )
            )

        try:
            choice = payload["choices"][0]
            message = choice["message"]
            content = message.get("content")
            usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
            provider_input = usage.get('prompt_tokens', usage.get('input_tokens'))
            provider_output = usage.get('completion_tokens', usage.get('output_tokens'))
            usage_known = all(type(v) is int and v >= 0 for v in (provider_input, provider_output))
            input_tokens = provider_input if type(provider_input) is int and provider_input >= 0 else estimated_input_tokens
            output_tokens = provider_output if type(provider_output) is int and provider_output >= 0 else max(
                1, len(str(content or message.get('reasoning_content') or '')) // 4)
            budget_error = None
            if run_budget is not None and usage_known:
                try:
                    run_budget.record_llm_usage(input_tokens, output_tokens, request_id=request_id if usage_known else None)
                except BudgetExceededError as exc:
                    # The provider has already billed this response. Persist its
                    # usage even when the response crosses the local budget.
                    budget_error = exc
            token_source = "provider" if usage_known else "estimated"
            cache_hit_tokens = int(
                usage.get("prompt_cache_hit_tokens")
                or usage.get("cache_read_input_tokens")
                or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or 0
            )
            cache_miss_tokens = int(
                usage.get("prompt_cache_miss_tokens")
                or usage.get("cache_creation_input_tokens")
                or max(0, input_tokens - cache_hit_tokens)
            )
            token_anomalies: list[str] = []
            if effective_max_tokens is not None and output_tokens >= int(effective_max_tokens * 0.95):
                token_anomalies.append("output_near_limit")
            if input_tokens > 12_000:
                token_anomalies.append("large_input_context")
            if self._previous_input_tokens and input_tokens > max(4_000, self._previous_input_tokens * 2.5):
                token_anomalies.append("input_context_growth_spike")
            estimate_ratio = input_tokens / max(1, estimated_input_tokens)
            if token_source == "provider" and (estimate_ratio > 2.5 or estimate_ratio < 0.4):
                token_anomalies.append("provider_estimate_divergence")
            self._previous_input_tokens = input_tokens
            cumulative = run_budget.to_dict() if run_budget is not None else {}
            emit_llm_event(
                self.context,
                "LLMUsageRecorded",
                {
                    "run_id": self.context.get("run_id"),
                    "call_id": call_id,
                    "request_id": request_id,
                    "stage": stage,
                    "model": self.active_model(),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": int(usage.get("total_tokens") or input_tokens + output_tokens),
                    "cache_hit_tokens": cache_hit_tokens,
                    "cache_miss_tokens": cache_miss_tokens,
                    "provider_usage": usage,
                    "latency_ms": round((time.perf_counter() - request_started) * 1000, 3),
                    "token_source": token_source,
                    "estimated_input_tokens": estimated_input_tokens,
                    "admission_output_tokens": effective_max_tokens,
                    "reservation_settled": usage_known,
                    "request_bytes": request_bytes,
                    "response_bytes": len(json.dumps(payload, ensure_ascii=False).encode("utf-8")),
                    "max_output_tokens": effective_max_tokens,
                    "output_limit_field": self.config.output_limit_field,
                    "limit_policy": self.config.limit_policy,
                    "thinking": thinking_mode or "provider_default",
                    "reasoning_effort": request_policy.get("reasoning_effort"),
                    "cumulative_total_tokens": cumulative.get("total_tokens"),
                    "token_anomalies": token_anomalies,
                },
            )
            if budget_error is not None:
                emit_llm_event(self.context, "BudgetExceeded", {
                    "run_id": self.context.get("run_id"), "budget_type": "tokens", "message": str(budget_error),
                })
                raise AgentRuntimeError(build_error("BudgetExceededError", str(budget_error),
                    recoverable=True, source="llm.complete_text")) from budget_error
            if self.config.output_limit_field == 'max_completion_tokens' and output_tokens > effective_max_tokens:
                # Keep all actual usage/raw evidence; never execute a response
                # that disproves the explicitly selected total-output contract.
                emit_llm_event(self.context, 'LLMOutputLimitViolation', {'request_id':request_id,
                    'output_limit_field':self.config.output_limit_field, 'requested':effective_max_tokens,
                    'reported_output_tokens':output_tokens})
                raise AgentRuntimeError(build_error('LLMGenerationError', 'Provider exceeded the declared total output limit.',
                    recoverable=False, source='llm.complete_text', details={'failure_kind':'output_limit_contract'}))
            if choice.get('finish_reason') in {'length', 'content_filter'}:
                raise AgentRuntimeError(build_error('LLMGenerationError', 'Model output is incomplete; partial actions cannot execute.',
                    recoverable=True, source='llm.complete_text', details={'failure_kind':'incomplete_output', 'finish_reason':choice.get('finish_reason')}))
            if _native_tools is not None:
                # Usage is already recorded, even if the action protocol is invalid.
                self.context['_native_response_ref'] = response_ref
                if choice.get('finish_reason') not in {'tool_calls', 'stop'}:
                    raise AgentRuntimeError(build_error('LLMGenerationError', 'Native response did not finish normally',
                        recoverable=True, source='llm.complete_action', details={'failure_kind':'native_action_protocol'}))
                return message
            if content and str(content).strip():
                return content
            reasoning_content = message.get("reasoning_content") or message.get('reasoning') or (message.get("provider_specific_fields") or {}).get("reasoning_content")
            if not content or not str(content).strip():
                if not _finalization_attempted:
                    emit_llm_event(
                        self.context,
                        "LLMFinalizationRetryStarted",
                        {
                            "run_id": self.context.get("run_id"),
                            "model": self.active_model(),
                            "finish_reason": choice.get("finish_reason"),
                        },
                    )
                    previous_policy = self.context.get("_llm_request_policy")
                    final_policy = dict(previous_policy or {})
                    final_policy.update({"thinking": "disabled", "reasoning_effort": None})
                    self.context["_llm_request_policy"] = final_policy
                    try:
                        return self.complete_text(
                            system_prompt,
                            user_prompt
                            + "\n\nThe prior response contained no usable final answer. Produce the requested JSON instance with its required action fields; do not return a schema or reasoning. This is the only final-output retry.",
                            temperature=0.0,
                            force_json=force_json,
                            _finalization_attempted=True,
                        )
                    finally:
                        if previous_policy is None:
                            self.context.pop("_llm_request_policy", None)
                        else:
                            self.context["_llm_request_policy"] = previous_policy
                raise AgentRuntimeError(
                    build_error(
                        "LLMGenerationError",
                        "Model response contained no usable final message.content after one final-output retry.",
                        recoverable=True,
                        source="llm.complete_text",
                        suggested_action="Increase DL_OP_TO_HLS_LLM_MAX_TOKENS or simplify the prompt so the model can finish final JSON output.",
                        details={
                            "finish_reason": choice.get("finish_reason"),
                            "reasoning_chars": len(str(reasoning_content or '')),
                            "failure_kind": 'empty_output',
                            "max_tokens": effective_max_tokens,
                        },
                    )
                )
            return content or ""
        except AgentRuntimeError:
            raise
        except Exception as exc:
            raise AgentRuntimeError(
                build_error(
                    "LLMGenerationError",
                    "OpenAI response is missing choices[0].message.content",
                    recoverable=True,
                    source="llm.complete_text",
                    details={"payload": payload},
                )
            ) from exc

    def _chat_completions_url(self) -> str:
        """Implement the internal _chat_completions_url helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Returns:
            The structured value promised by the function signature.
        """
        base_url = self.active_base_url().rstrip("/")
        parsed = urllib.parse.urlparse(base_url)
        if parsed.path in {"", "/"}:
            base_url = f"{base_url}/v1"
        return f"{base_url}/chat/completions"

    @staticmethod
    def _json_request_policy(schema: dict[str, Any]) -> dict[str, Any]:
        """Keep control-plane JSON concise while preserving reasoning for HLS code generation."""
        title = str(schema.get("title") or "unnamed_schema")
        role = schema.get('x-inference-role') or {
            'ToolProgramDecision': 'code_edit', 'CandidateGenerationSchema': 'code_edit',
            'ReflectionDecision': 'diagnosis', 'ProgressAssessment': 'diagnosis',
            'TodoPlan': 'planning'}.get(title, 'control')
        if role in {'code_edit', 'diagnosis', 'planning'}:
            return {'stage': title, 'role': role, 'max_output_tokens': 8192 if role == 'code_edit' else 4096,
                    'thinking': 'enabled', 'reasoning_effort': 'low'}
        policies = {
            "MainAgentReActDecision": {"max_output_tokens": 900, "thinking": "disabled"},
            "SpecialistLocalReActDecision": {"max_output_tokens": 900, "thinking": "disabled"},
            "OptimizationSuggestionSchema": {"max_output_tokens": 1800, "thinking": "disabled"},
        }
        return {"stage": title, **policies.get(title, {"max_output_tokens": 1600, "thinking": "disabled"})}

    def _parse_json_payload(self, text):
        from .decision_codec import parse_object
        return parse_object(text)

    def _repair_json_payload(
        self,
        *,
        original_text: str,
        parsed_payload: dict[str, Any],
        schema: dict[str, Any],
        validation_error: str,
        context_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Implement the internal _repair_json_payload helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            original_text: Value supplied by the caller and validated by the surrounding schema.
            parsed_payload: Value supplied by the caller and validated by the surrounding schema.
            schema: Value supplied by the caller and validated by the surrounding schema.
            validation_error: Value supplied by the caller and validated by the surrounding schema.
            context_prompt: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        from .structured_recovery import repair_input, validate_repair
        if self.context.get('advisory_stop') and self.context['advisory_stop'].is_set():
            from .structured_recovery import AdvisoryFormatError
            raise AdvisoryFormatError('Project ended; original advisory response retained without repair', original_text)
        repair_payload = repair_input(self._redact_text(original_text), parsed_payload, schema,
                                      validation_error, self._redact_text(context_prompt or ""))
        emit_llm_event(
            self.context,
            "LLMJsonRepairStarted",
            {
                "run_id": self.context.get("run_id"),
                "schema_name": schema.get("title", "unnamed_schema"),
                "validation_error": validation_error,
            },
        )
        previous_purpose = self.context.get('llm_request_purpose')
        previous_policy = self.context.get('_llm_request_policy')
        self.context['llm_request_purpose'] = 'json_repair'
        self.context['_llm_request_policy'] = {**(previous_policy or {}), 'thinking': 'disabled'}
        try:
            repaired_text = self.complete_text(
                prompts.resolve_prompt(self.context, "json_repair"),
                json.dumps(repair_payload, ensure_ascii=False, default=str),
                temperature=0.0,
                force_json=True,
            )
        finally:
            if previous_policy is None:
                self.context.pop('_llm_request_policy', None)
            else:
                self.context['_llm_request_policy'] = previous_policy
            if previous_purpose is None:
                self.context.pop('llm_request_purpose', None)
            else:
                self.context['llm_request_purpose'] = previous_purpose
        from ..core.operations import repair_response_saved
        repair_response_saved(repaired_text, schema['title'], repair_payload)
        repaired = self._normalize_payload(self._parse_json_payload(repaired_text), schema)
        validate_repair(repair_payload['protected_control_fields'], repaired,
                        repair_payload['protected_decision_fields'])
        repaired = self._normalize_payload(repaired, schema)
        try:
            validate_required(repaired, schema)
        except ValueError as error:
            if schema.get('title') == 'TodoPlanDecision':
                from .decision_codec import ProposalValidationError
                raise ProposalValidationError(str(error), repaired) from error
            raise
        emit_llm_event(
            self.context,
            "LLMJsonRepairFinished",
            {
                "run_id": self.context.get("run_id"),
                "schema_name": schema.get("title", "unnamed_schema"),
                "status": "success",
            },
        )
        return repaired

    def _archive_exchange(self, kind, request_id, raw, metadata):
        if not self.context.get("record_llm_payloads"):
            return None
        try:
            manager = self.context["artifact_manager"]
            original = raw.decode("utf-8", errors="replace")
            text = original.replace(self.config.api_key, "<redacted>") if self.config.api_key else original
            text = self._redact_text(text)
            payload = {"request_id":request_id, "kind":kind, "recorded_at":datetime.now(timezone.utc).isoformat(),
                       "original_sha256":hashlib.sha256(raw).hexdigest(), "original_bytes":len(raw),
                       "redaction_applied":text != original, "body_text":text, **metadata}
            path = manager.write_json(f"llm_exchanges/{request_id}.{kind}.json", payload, "llm_exchange")
            return {"path":str(path), "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        except Exception as exc:
            raise LLMRecordingError(f"Cannot persist {kind} for {request_id}; no automatic transport retry") from exc

    def _redact_text(self, text: str) -> str:
        """Implement the internal _redact_text helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            text: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if not text:
            return ""
        redacted = re.sub(r"(?i)(api[_-]?key|authorization|bearer)\s*[:=]\s*['\"]?[^'\"\s,}]+", r"\1=<redacted>", text)
        redacted = re.sub(r"tp-[A-Za-z0-9_-]+", "tp-<redacted>", redacted)
        return redacted

    def _redact_payload(self, value: Any) -> Any:
        """Implement the internal _redact_payload helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            value: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        if isinstance(value, str):
            return self._redact_text(value)
        if isinstance(value, list):
            return [self._redact_payload(item) for item in value]
        if isinstance(value, dict):
            redacted: dict[str, Any] = {}
            for key, item in value.items():
                if re.search(r"(?i)(api[_-]?key|authorization|secret|token)", str(key)):
                    redacted[key] = "<redacted>"
                else:
                    redacted[key] = self._redact_payload(item)
            return redacted
        return value

    def _write_llm_debug_artifact(
        self,
        *,
        schema: dict[str, Any],
        error: str,
        raw_text: str,
        parsed_payload: Any,
    ) -> str | None:
        """Implement the internal _write_llm_debug_artifact helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            schema: Value supplied by the caller and validated by the surrounding schema.
            error: Value supplied by the caller and validated by the surrounding schema.
            raw_text: Value supplied by the caller and validated by the surrounding schema.
            parsed_payload: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        artifact_manager = self.context.get("artifact_manager")
        if artifact_manager is None:
            return None
        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "schema_name": schema.get("title", "unnamed_schema"),
            "error": error,
            "raw_response_preview": self._redact_text(raw_text)[:4000],
            "parsed_payload": self._redact_payload(parsed_payload),
        }
        try:
            path = artifact_manager.write_json(
                f"llm_debug/{payload['schema_name']}_{int(time.time() * 1000)}.json",
                payload,
                "llm_debug",
            )
            return str(path)
        except Exception:
            return None

    def _normalize_payload(self, payload, schema):
        from .decision_codec import normalize_payload
        return normalize_payload(payload, schema)


class FakeLLMClient(LLMClient):
    """Coordinate FakeLLMClient within the client boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    def __init__(self, json_responses: list[dict[str, Any]] | None = None, text_responses: list[str] | None = None):
        """Implement the internal __init__ helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            json_responses: Value supplied by the caller and validated by the surrounding schema.
            text_responses: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        super().__init__(
            config=LLMConfig(
                enabled=True,
                provider="fake",
                base_url="fake",
                model="fake",
                api_key="fake",
                max_tool_calls=30,
                max_repair_attempts=2,
                max_output_tokens=4096,
                rate_bytes_per_minute=10000,
                min_request_interval_sec=0.0,
                min_retry_429_seconds=0,
            )
        )
        self._json_responses = list(json_responses or [])
        self._text_responses = list(text_responses or [])

    def is_enabled(self) -> bool:
        """Execute is_enabled at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        return True

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        temperature: float = 0.0,
    ) -> dict:
        """Execute complete_json at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            system_prompt: Value supplied by the caller and validated by the surrounding schema.
            user_prompt: Value supplied by the caller and validated by the surrounding schema.
            schema: Value supplied by the caller and validated by the surrounding schema.
            temperature: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        emit_llm_event(
            self.context,
            "LLMCallStarted",
            {"run_id": self.context.get("run_id"), "prompt_type": "json", "model": "fake"},
        )
        if not self._json_responses:
            raise AgentRuntimeError(
                build_error(
                    "LLMGenerationError",
                    "FakeLLMClient has no queued JSON response.",
                    recoverable=False,
                    source="fake_llm.complete_json",
                )
            )
        payload = self._json_responses.pop(0)
        if schema.get("title") != "GoalFeedback":
            payload = self._normalize_payload(payload, schema)
            validate_required(payload, schema)
        emit_llm_event(
            self.context,
            "LLMCallFinished",
            {"run_id": self.context.get("run_id"), "prompt_type": "json", "model": "fake", "status": "success"},
        )
        return payload

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        force_json: bool = False,
    ) -> str:
        """Execute complete_text at the client boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            system_prompt: Value supplied by the caller and validated by the surrounding schema.
            user_prompt: Value supplied by the caller and validated by the surrounding schema.
            temperature: Value supplied by the caller and validated by the surrounding schema.
            force_json: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        emit_llm_event(
            self.context,
            "LLMCallStarted",
            {"run_id": self.context.get("run_id"), "prompt_type": "text", "model": "fake"},
        )
        if self._text_responses:
            text = self._text_responses.pop(0)
        elif self._json_responses and force_json:
            text = json.dumps(self._json_responses.pop(0), ensure_ascii=False)
        else:
            text = "ok"
        emit_llm_event(
            self.context,
            "LLMCallFinished",
            {"run_id": self.context.get("run_id"), "prompt_type": "text", "model": "fake", "status": "success"},
        )
        return text
