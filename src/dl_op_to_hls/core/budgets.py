"""core layer implementation for budgets.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from copy import deepcopy
from typing import Any


def exceeds(value, limit):
    return limit is not None and value > limit


def lower_limit(left, right):
    return right if left is None else left if right is None else min(left, right)


class BudgetExceededError(RuntimeError):
    """Coordinate BudgetExceededError within the budgets boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    pass


class BudgetScopeExceededError(BudgetExceededError):
    """Local work must yield while the global budget still funds recovery."""


@dataclass
class RunBudgetSnapshot:
    """Coordinate RunBudgetSnapshot within the budgets boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    max_llm_calls: int | None
    max_tool_calls: int | None
    max_total_tokens: int | None
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hits: int = 0

    @property
    def total_tokens(self) -> int:
        """Execute total_tokens at the budgets boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        return self.input_tokens + self.output_tokens


class RunBudget:
    """Thread-safe run budget shared by the main agent, sub agents and tools."""

    def __init__(self, max_llm_calls: int | None = 30, max_tool_calls: int | None = 80, max_total_tokens: int | None = 120_000, *, enforce_skill_limits=True):
        """Implement the internal __init__ helper.

        Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

        Args:
            max_llm_calls: Value supplied by the caller and validated by the surrounding schema.
            max_tool_calls: Value supplied by the caller and validated by the surrounding schema.
            max_total_tokens: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        self.snapshot = RunBudgetSnapshot(
            max_llm_calls=None if max_llm_calls is None else max(1, max_llm_calls),
            max_tool_calls=None if max_tool_calls is None else max(1, max_tool_calls),
            max_total_tokens=None if max_total_tokens is None else max(1, max_total_tokens),
        )
        self.enforce_skill_limits = enforce_skill_limits
        self._lock = threading.Lock()
        self._reservations: dict[str, dict] = {}
        self._work_reservations: dict[str, dict] = {}
        self._stage_quotes: dict[str, dict] = {}
        self._global_admission_denied = False
        self._scope = ContextVar(f"budget_scope_{id(self)}", default=None)

    def local_allocation(self, *, token_share=.6, recovery_calls=3, work_reservation_id=None):
        """Freeze absolute ceilings; resuming a task must reuse this allocation."""
        with self._lock:
            pending = sum(r['tokens'] for r in self._reservations.values())
            own = self._work_reservations.get(work_reservation_id, {})
            others = [r for key, r in self._work_reservations.items() if key != work_reservation_id]
            remaining = None if self.snapshot.max_total_tokens is None else max(0, self.snapshot.max_total_tokens - self.snapshot.total_tokens - pending - sum(r['tokens'] for r in others))
            return {'version': 2, 'token_share': token_share, 'recovery_calls': recovery_calls,
                    'token_ceiling': None if remaining is None else self.snapshot.total_tokens + pending + min(remaining, max(int(remaining * token_share), own.get('tokens', 0))),
                    'call_ceiling': None if self.snapshot.max_llm_calls is None else lower_limit(self.snapshot.max_llm_calls - sum(r['llm_calls'] for r in others),
                        max(self.snapshot.llm_calls + own.get('llm_calls', 0), self.snapshot.max_llm_calls - recovery_calls)),
                    'work_reservation_id': work_reservation_id,
                    'allocated_at_tokens': self.snapshot.total_tokens, 'allocated_at_calls': self.snapshot.llm_calls,
                    'run_token_limit': self.snapshot.max_total_tokens, 'run_call_limit': self.snapshot.max_llm_calls}

    def reserve_recovery_work(self, reservation_id, *, stage='ToolProgramDecision', minimum_requests=1):
        """Earmark one future request using this run's high-water admission quote.

        A quote is an estimate, not a guarantee about a future prompt or success.
        No provider spend occurs here. Unknown HTTP charges remain separate.
        """
        with self._lock:
            if reservation_id in self._work_reservations:
                return deepcopy(self._work_reservations[reservation_id])
            quote = self._stage_quotes.get(stage)
            if not quote:
                return None
            minimum_requests = max(1, int(minimum_requests))
            tokens = (quote['input_estimate'] + quote['output_limit']) * minimum_requests
            pending = sum(r['tokens'] for r in self._reservations.values()) + sum(r['tokens'] for r in self._work_reservations.values())
            calls = sum(r['llm_calls'] for r in self._work_reservations.values())
            if (exceeds(self.snapshot.total_tokens + pending + tokens, self.snapshot.max_total_tokens) or
                exceeds(self.snapshot.llm_calls + calls + minimum_requests, self.snapshot.max_llm_calls) or
                exceeds(self.snapshot.tool_calls + minimum_requests, self.snapshot.max_tool_calls)):
                raise BudgetExceededError('Cannot fund a future execution request within the existing run budget')
            held = {'version': 2, 'id': reservation_id, 'stage': stage, 'tokens': tokens, 'llm_calls': minimum_requests,
                    'quote': deepcopy(quote), 'eligible_todo_ids': []}
            self._work_reservations[reservation_id] = held
            return deepcopy(held)

    def bind_recovery_work(self, reservation_id, todo_ids, *, retain_controls=False):
        with self._lock:
            grant = self._work_reservations[reservation_id]
            grant['eligible_todo_ids'] = list(todo_ids)
            if 'slots' in grant and not retain_controls:
                grant['slots'] = [s for s in grant['slots'] if s['stage'] == grant['stage']]
                grant['tokens'] = sum(s['tokens'] for s in grant['slots'])
                grant['llm_calls'] = len(grant['slots'])
            return deepcopy(grant)

    def _cycle_slots(self, stage, controls, execution_requests=2, current_quote=None):
        execution = dict(self._stage_quotes.get(stage) or current_quote or {})
        if not execution:
            return []
        if current_quote:
            execution = {k: max(execution.get(k, 0), current_quote.get(k, 0)) for k in ('input_estimate', 'output_limit')}
        slots = []
        for control in controls:
            quote = self._stage_quotes.get(control) or {'input_estimate': execution['input_estimate'], 'output_limit': 4096}
            slots.append({'stage': control, 'tokens': sum(quote.values())})
        slots.extend({'stage': stage, 'tokens': sum(execution.values())} for _ in range(execution_requests))
        return slots

    def reserve_recovery_cycle(self, reservation_id, *, stage='ToolProgramDecision', controls=('ReflectionDecision','TodoPlan')):
        """Atomically fund control decisions AND two subsequent execution calls."""
        with self._lock:
            if reservation_id in self._work_reservations:
                return deepcopy(self._work_reservations[reservation_id])
            slots = self._cycle_slots(stage, controls)
            if not slots:
                return None
            tokens = sum(s['tokens'] for s in slots)
            pending = sum(r['tokens'] for r in self._reservations.values()) + sum(r['tokens'] for r in self._work_reservations.values())
            calls = sum(r['llm_calls'] for r in self._work_reservations.values())
            if (exceeds(self.snapshot.total_tokens + pending + tokens, self.snapshot.max_total_tokens) or
                    exceeds(self.snapshot.llm_calls + calls + len(slots), self.snapshot.max_llm_calls) or
                    exceeds(self.snapshot.tool_calls + 2, self.snapshot.max_tool_calls)):
                raise BudgetExceededError('Cannot fund the complete diagnosis/planning/edit/verify recovery cycle')
            grant = {'version': 3, 'id': reservation_id, 'stage': stage, 'slots': slots,
                     'control_stages': list(controls), 'tokens': tokens, 'llm_calls': len(slots), 'eligible_todo_ids': []}
            self._work_reservations[reservation_id] = grant
            return deepcopy(grant)

    @contextmanager
    def recovery_control_scope(self, reservation_id):
        if not reservation_id or not self.to_dict()['work_reservations'].get(reservation_id, {}).get('control_stages'):
            yield
            return
        allocation = self.local_allocation(token_share=1, recovery_calls=0, work_reservation_id=reservation_id)
        allocation.update(todo_id='__recovery_control__', recovery_control=True)
        with self.call_scope(allocation):
            yield

    def recovery_work_for(self, todo_id):
        with self._lock:
            return next((deepcopy(r) for r in self._work_reservations.values()
                         if todo_id in r['eligible_todo_ids']), None)

    def release_recovery_work(self, reservation_id):
        with self._lock:
            return self._work_reservations.pop(reservation_id, None)

    @contextmanager
    def call_scope(self, allocation):
        """Context-local policy also covers schema-repair and transport retry calls."""
        parent = self._scope.get()
        scoped = dict(allocation)
        if parent:
            scoped['token_ceiling'] = lower_limit(scoped['token_ceiling'], parent['token_ceiling'])
            scoped['call_ceiling'] = lower_limit(scoped['call_ceiling'], parent['call_ceiling'])
        token = self._scope.set(scoped)
        try:
            yield
        finally:
            self._scope.reset(token)

    def reserve_llm_call(self, estimated_input_tokens: int = 0, *, max_output_tokens: int | None = 0,
                         request_id: str | None = None, count_call: bool = True, stage: str | None = None,
                         retry_of: str | None = None) -> None:
        """Execute reserve_llm_call at the budgets boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            estimated_input_tokens: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        with self._lock:
            count = int(count_call)
            tokens = max(0, estimated_input_tokens) + max(0, max_output_tokens or 0)
            scope = self._scope.get() or {}
            stage = stage or scope.get('model_stage')
            work_id = scope.get('work_reservation_id')
            own = self._work_reservations.get(work_id)
            if retry_of is not None:
                previous = self._reservations.get(retry_of)
                if (count_call or not request_id or request_id == retry_of or not previous
                        or previous.get('stage') != stage
                        or previous.get('work_reservation_id') != work_id):
                    raise ValueError('Retry must reference an unsettled request in the same task/stage')
            control_owner = own and scope.get('recovery_control') and stage in own.get('control_stages', [])
            if own and not control_owner and (stage != own['stage'] or scope.get('todo_id') not in own['eligible_todo_ids']):
                raise ValueError('Execution reservation is not owned by this task/stage')
            slot_index = next((i for i, s in enumerate(own.get('slots', [])) if s['stage'] == stage), None) if own else None
            unbounded = all(v is None for v in (self.snapshot.max_total_tokens,
                self.snapshot.max_llm_calls, scope.get('token_ceiling'), scope.get('call_ceiling')))
            if own and 'slots' in own and slot_index is None and retry_of is None and not unbounded:
                raise BudgetScopeExceededError('No funded request remains for this recovery stage')
            others = [r for key, r in self._work_reservations.items() if key != work_id]
            request_pending = sum(r['tokens'] for r in self._reservations.values())
            # A work slot earmarks one logical step, not every HTTP attempt.
            # Retries need fresh admission while previous unknown charges stay
            # encumbered; they cannot consume a later edit/check slot.
            consumes_work = bool(own and retry_of is None and ('slots' not in own or slot_index is not None))
            portion = (own['slots'][slot_index]['tokens'] if 'slots' in own else own['tokens']//own['llm_calls']) if consumes_work else 0
            future_own_tokens = own['tokens'] - portion if own else 0
            future_own_calls = max(0, own['llm_calls'] - int(consumes_work)) if own else 0
            pending = request_pending + sum(r['tokens'] for r in others) + future_own_tokens
            if exceeds(self.snapshot.llm_calls + sum(r['llm_calls'] for r in others) + future_own_calls + count, self.snapshot.max_llm_calls):
                self._global_admission_denied = True
                raise BudgetExceededError("LLM call budget exceeded")
            if exceeds(self.snapshot.total_tokens + pending + tokens, self.snapshot.max_total_tokens):
                self._global_admission_denied = True
                raise BudgetExceededError("Token budget exceeded before LLM call")
            if scope and (exceeds(self.snapshot.llm_calls + count, scope['call_ceiling']) or
                          exceeds(self.snapshot.total_tokens + request_pending + tokens, scope['token_ceiling'])):
                raise BudgetScopeExceededError("Local task yields to preserve the recovery budget")
            if scope.get('protect_recovery_cycle') and not own:
                slots = self._cycle_slots('ToolProgramDecision', scope.get('recovery_control_stages', ('ProgressAssessment',)),
                    current_quote={'input_estimate':max(0,estimated_input_tokens),'output_limit':max(0,max_output_tokens or 0)} if stage=='ToolProgramDecision' else None)
                if slots and (exceeds(self.snapshot.total_tokens + pending + tokens + sum(s['tokens'] for s in slots), self.snapshot.max_total_tokens)
                              or exceeds(self.snapshot.llm_calls + count + len(slots), self.snapshot.max_llm_calls)):
                    raise BudgetScopeExceededError('Yield before spending the complete local recovery cycle')
            if request_id:
                if request_id in self._reservations:
                    raise ValueError("Model request is already reserved")
                self._reservations[request_id] = {'tokens': tokens, 'input_estimate': max(0, estimated_input_tokens),
                                                  'output_limit': max_output_tokens, 'output_estimate_known': max_output_tokens is not None, 'stage': stage,
                                                  'work_reservation_id': work_id, 'retry_of': retry_of}
                if consumes_work:
                    consumed = deepcopy(own)
                    consumed['tokens'] = portion
                    consumed['llm_calls'] = 1
                    if 'slots' in own:
                        consumed['slots'] = [own['slots'].pop(slot_index)]
                    self._reservations[request_id]['consumed_work'] = consumed
                    own['tokens'] -= consumed['tokens']
                    own['llm_calls'] -= 1
                    if not own['llm_calls']:
                        self._work_reservations.pop(work_id)
                    self._reservations[request_id]['remaining_work'] = deepcopy(self._work_reservations.get(work_id))
            elif consumes_work:
                # Custom clients consume one slot too; production additionally
                # persists the transfer under its request identity.
                if 'slots' in own:
                    own['slots'].pop(slot_index)
                own['tokens'] -= portion
                own['llm_calls'] -= 1
                if not own['llm_calls']:
                    self._work_reservations.pop(work_id)
            if stage:
                previous = self._stage_quotes.get(stage, {})
                self._stage_quotes[stage] = {'input_estimate': max(previous.get('input_estimate', 0), max(0, estimated_input_tokens)),
                                            'output_limit': max(previous.get('output_limit', 0), max(0, max_output_tokens or 0))}
            self.snapshot.llm_calls += count

    def release_unissued_request(self, request_id):
        """Only use when no transport request was sent; ambiguous failures stay held."""
        with self._lock:
            reservation = self._reservations.pop(request_id, None)
            if reservation and reservation.get('consumed_work'):
                grant = reservation['consumed_work']
                if grant['id'] in self._work_reservations:
                    self._work_reservations[grant['id']]['tokens'] += grant['tokens']
                    self._work_reservations[grant['id']]['llm_calls'] += grant['llm_calls']
                    if grant.get('slots'):
                        self._work_reservations[grant['id']]['slots'].extend(deepcopy(grant['slots']))
                else:
                    self._work_reservations[grant['id']] = deepcopy(grant)

    def record_llm_usage(self, input_tokens: int, output_tokens: int, *, request_id: str | None = None) -> None:
        """Execute record_llm_usage at the budgets boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            input_tokens: Value supplied by the caller and validated by the surrounding schema.
            output_tokens: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        with self._lock:
            if request_id:
                reservation = self._reservations.pop(request_id, None)
                if reservation and reservation.get('stage'):
                    quote = self._stage_quotes.setdefault(reservation['stage'], {'input_estimate': 0, 'output_limit': 0})
                    quote['input_estimate'] = max(quote['input_estimate'], max(0, int(input_tokens)))
                    quote['output_limit'] = max(quote['output_limit'], max(0, int(output_tokens)))
            self.snapshot.input_tokens += max(0, int(input_tokens))
            self.snapshot.output_tokens += max(0, int(output_tokens))
            if exceeds(self.snapshot.total_tokens, self.snapshot.max_total_tokens):
                self._global_admission_denied = True
                raise BudgetExceededError("Token budget exceeded after LLM call")

    def reserve_tool_call(self) -> None:
        """Execute reserve_tool_call at the budgets boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        with self._lock:
            if exceeds(self.snapshot.tool_calls + 1, self.snapshot.max_tool_calls):
                raise BudgetExceededError("Tool call budget exceeded")
            self.snapshot.tool_calls += 1

    def record_cache_hit(self) -> None:
        """Execute record_cache_hit at the budgets boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        with self._lock:
            self.snapshot.cache_hits += 1

    def tighten(
        self,
        *,
        max_llm_calls: int | None = None,
        max_tool_calls: int | None = None,
        max_total_tokens: int | None = None,
    ) -> None:
        """Apply a skill-specific ceiling without invalidating consumed budget."""
        with self._lock:
            if not self.enforce_skill_limits:
                return
            if max_llm_calls is not None:
                self.snapshot.max_llm_calls = max(
                    self.snapshot.llm_calls,
                    lower_limit(self.snapshot.max_llm_calls, max(1, int(max_llm_calls))),
                )
            if max_tool_calls is not None:
                self.snapshot.max_tool_calls = max(
                    self.snapshot.tool_calls,
                    lower_limit(self.snapshot.max_tool_calls, max(1, int(max_tool_calls))),
                )
            if max_total_tokens is not None:
                self.snapshot.max_total_tokens = max(
                    self.snapshot.total_tokens,
                    lower_limit(self.snapshot.max_total_tokens, max(1, int(max_total_tokens))),
                )

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RunBudget":
        """Execute from_dict at the budgets boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Args:
            payload: Value supplied by the caller and validated by the surrounding schema.

        Returns:
            The structured value promised by the function signature.
        """
        budget = cls(
            max_llm_calls=payload.get("max_llm_calls", 30),
            max_tool_calls=payload.get("max_tool_calls", 80),
            max_total_tokens=payload.get("max_total_tokens", 120_000),
            enforce_skill_limits=payload.get("enforce_skill_limits", True),
        )
        with budget._lock:
            budget.snapshot.llm_calls = max(0, int(payload.get("llm_calls") or 0))
            budget.snapshot.tool_calls = max(0, int(payload.get("tool_calls") or 0))
            budget.snapshot.input_tokens = max(0, int(payload.get("input_tokens") or 0))
            budget.snapshot.output_tokens = max(0, int(payload.get("output_tokens") or 0))
            budget.snapshot.cache_hits = max(0, int(payload.get("cache_hits") or 0))
            budget._reservations = deepcopy(payload.get('llm_reservations') or {})
            budget._work_reservations = deepcopy(payload.get('work_reservations') or {})
            budget._stage_quotes = deepcopy(payload.get('stage_quotes') or {})
            budget._global_admission_denied = bool(payload.get('global_admission_denied'))
        return budget

    def to_dict(self) -> dict[str, Any]:
        """Execute to_dict at the budgets boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        with self._lock:
            payload = asdict(self.snapshot)
            payload["enforce_skill_limits"] = self.enforce_skill_limits
            payload["total_tokens"] = self.snapshot.total_tokens
            payload['llm_reservations'] = deepcopy(self._reservations)
            payload['reserved_tokens'] = sum(r['tokens'] for r in self._reservations.values())
            payload['work_reservations'] = deepcopy(self._work_reservations)
            payload['work_reserved_tokens'] = sum(r['tokens'] for r in self._work_reservations.values())
            payload['work_reserved_calls'] = sum(r['llm_calls'] for r in self._work_reservations.values())
            payload['stage_quotes'] = deepcopy(self._stage_quotes)
            payload['global_admission_denied'] = self._global_admission_denied
            return payload
