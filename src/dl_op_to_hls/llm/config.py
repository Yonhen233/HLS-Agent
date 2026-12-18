"""llm layer implementation for config.

This module is part of the DL-to-HLS Agent Harness. It owns the boundary named by its path and should keep raw artifacts, structured state, permissions, and tool calls separated according to the project contracts.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..core.config import _simple_yaml_load


def _truthy(value: str | None) -> bool:
    """Implement the internal _truthy helper.

    Keep this helper focused on local normalization or calculation; callers should enforce public permission and evidence boundaries.

    Args:
        value: Value supplied by the caller and validated by the surrounding schema.

    Returns:
        The structured value promised by the function signature.
    """
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def optional_limit(value):
    """Explicit null disables an owner limit; absent fields keep defaults."""
    if value is None or str(value).lower() in {"none", "null"}:
        return None
    result = int(value)
    if result <= 0:
        raise ValueError("Limits must be positive integers or explicit null")
    return result


@dataclass
class LLMConfig:
    """Coordinate LLMConfig within the config boundary.

    The class owns the state or policy described by its public methods. Use the class through those methods so schema validation, permissions, trace events, and evidence rules remain centralized.
    """
    enabled: bool
    provider: str
    base_url: str
    model: str
    api_key: str | None
    max_tool_calls: int | None
    max_repair_attempts: int
    max_output_tokens: int | None
    rate_bytes_per_minute: int
    min_request_interval_sec: float
    min_retry_429_seconds: int
    max_total_tokens: int | None = 120_000
    max_llm_calls: int | None = 30
    stream: bool = False
    read_timeout_seconds: float = 180
    total_timeout_seconds: float = 600
    action_protocol: str = 'json_decision_v1'
    output_limit_field: str = 'max_tokens'
    limit_policy: str = 'bounded_v1'
    context_window_tokens: int | None = None
    context_max_input_tokens: int = 131072
    context_output_reserve_tokens: int | None = None

    def __post_init__(self):
        from ..core.context_budget import context_budget
        context_budget(self)
        if self.output_limit_field not in {'max_tokens', 'max_completion_tokens', 'provider_default'}:
            raise ValueError('Unsupported output limit field')
        if self.limit_policy not in {'bounded_v1', 'claude_aligned_v1'}:
            raise ValueError('Unsupported limit policy')
        if (self.output_limit_field == 'provider_default') != (self.max_output_tokens is None):
            raise ValueError('Provider default output requires an explicit null output override')

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Execute from_env at the config boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        runtime_llm = {}
        runtime_path = Path.cwd() / "runtime.yaml"
        if runtime_path.exists():
            runtime = _simple_yaml_load(runtime_path.read_text(encoding="utf-8"))
            runtime_llm = ((runtime.get("runtime") or {}).get("llm") or {})
        policy = os.environ.get("DL_OP_TO_HLS_LIMIT_POLICY", "bounded_v1")
        aligned = policy == "claude_aligned_v1"
        return cls(
            enabled=_truthy(os.environ.get("DL_OP_TO_HLS_LLM_ENABLED")),
            provider=os.environ.get("DL_OP_TO_HLS_LLM_PROVIDER", runtime_llm.get("provider", "openai")),
            base_url=os.environ.get("DL_OP_TO_HLS_LLM_BASE_URL", runtime_llm.get("base_url", "https://api.openai.com/v1")),
            model=os.environ.get("DL_OP_TO_HLS_LLM_MODEL", runtime_llm.get("model", "gpt-4.1-mini")),
            api_key=os.environ.get("DL_OP_TO_HLS_LLM_API_KEY"),
            max_tool_calls=optional_limit(os.environ.get("DL_OP_TO_HLS_LLM_MAX_TOOL_CALLS", "none" if aligned else "30")),
            max_repair_attempts=int(os.environ.get("DL_OP_TO_HLS_LLM_MAX_REPAIR_ATTEMPTS", "2")),
            max_output_tokens=optional_limit(os.environ.get("DL_OP_TO_HLS_LLM_MAX_TOKENS", "none" if aligned else "8192")),
            rate_bytes_per_minute=int(os.environ.get("DL_OP_TO_HLS_LLM_RATE_BYTES_PER_MIN", "10000")),
            min_request_interval_sec=float(os.environ.get("DL_OP_TO_HLS_LLM_MIN_REQUEST_INTERVAL_SEC", "0")),
            min_retry_429_seconds=int(os.environ.get("DL_OP_TO_HLS_LLM_MIN_RETRY_429_SECONDS", "65")),
            max_total_tokens=optional_limit(os.environ.get("DL_OP_TO_HLS_LLM_MAX_TOTAL_TOKENS", "none" if aligned else "120000")),
            max_llm_calls=optional_limit(os.environ.get("DL_OP_TO_HLS_MAX_LLM_CALLS", "none" if aligned else "30")),
            stream=_truthy(os.environ.get('DL_OP_TO_HLS_LLM_STREAM')),
            read_timeout_seconds=float(os.environ.get('DL_OP_TO_HLS_LLM_READ_TIMEOUT', '180')),
            total_timeout_seconds=float(os.environ.get('DL_OP_TO_HLS_LLM_TOTAL_TIMEOUT', '600')),
            action_protocol=os.environ.get('DL_OP_TO_HLS_ACTION_PROTOCOL', 'json_decision_v1'),
            output_limit_field=os.environ.get('DL_OP_TO_HLS_LLM_OUTPUT_LIMIT_FIELD', 'provider_default' if aligned else 'max_tokens'),
            limit_policy=policy,
            context_window_tokens=optional_limit(os.environ.get('DL_OP_TO_HLS_CONTEXT_WINDOW')),
            context_max_input_tokens=int(os.environ.get('DL_OP_TO_HLS_CONTEXT_MAX_INPUT', '131072')),
            context_output_reserve_tokens=optional_limit(os.environ.get('DL_OP_TO_HLS_CONTEXT_OUTPUT_RESERVE')),
        )

    @property
    def configured(self) -> bool:
        """Execute configured at the config boundary.

        This callable keeps structured inputs and outputs at a stable boundary so the surrounding Agent Harness can trace, validate, and recover the operation.

        Returns:
            The structured value promised by the function signature.
        """
        return self.enabled and bool(self.api_key)
