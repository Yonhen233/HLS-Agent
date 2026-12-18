"""One context envelope for all roles; independent of spending/output limits.

The 128 Ki-token deployment ceiling is a working-context policy, not a claim
about provider capacity. Exact route metadata or explicit configuration bounds
it further. No function here changes max_tokens or the run's monetary quota.
"""
from urllib.parse import urlsplit

CONTEXT_BUDGET_POLICY = {
    'version': 7, 'structured_role_envelope': 1, 'unified_archive': 1, 'stable_phase_catalog': 1,
    'max_input_tokens': 131072, 'fallback_window': 32768,
    'fallback_output_reserve': 8192, 'headroom_ratio': .05,
    'headroom_max': 65536, 'compact_ratio': 1., 'retain_ratio': 1.,
    'recent_groups': 2, 'snapshot_fraction': .5, 'compact_target_ratio': 1.,
    'next_exchange_reserve_ratio': 0., 'growth_samples': 6,
    'read_fraction': .08, 'max_read_bytes': 32768,
}


def pressure_policy(total, limit, recent_exchange=0):
    """Forecast measured growth; every outgoing request still has a hard meter."""
    samples = recent_exchange if isinstance(recent_exchange, (list, tuple)) else [recent_exchange]
    samples = sorted(max(0, int(n)) for n in samples[-CONTEXT_BUDGET_POLICY['growth_samples']:])
    reserve = samples[(len(samples) * 3 - 1) // 4] if samples else 0
    return {'pressure_tokens': total, 'next_exchange_reserve': reserve,
            'high_watermark': limit, 'target_tokens': max(0, limit - reserve),
            'growth_basis': 'recent_complete_exchanges_upper_quartile',
            'hard_overflow': total > limit, 'requested': total + reserve > limit}


def delivery_bytes(context=None):
    """Allocate one read within the same input envelope; never modify model output/spend limits."""
    context = context or {}
    if not context.get('llm_client') and not context.get('program_context_tokens'):
        return 3072  # Explicit conservative adapter for legacy callers without an envelope.
    available = input_budget(context, explicit_limit=context.get('program_context_tokens'))
    return max(1024, min(CONTEXT_BUDGET_POLICY['max_read_bytes'], int(available * 3 * CONTEXT_BUDGET_POLICY['read_fraction'])))


def snapshot_budget(total, history_tokens=0):
    """Fit mandatory state first; the joint meter then maintains whole history.

    A fixed half-window split can reject useful state before the Runtime gets
    the opportunity to archive old groups. It is not a second capacity limit.
    """
    return total


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return value


def context_budget(config=None, *, explicit_limit=None):
    """Resolve an exact route without network discovery or credential access."""
    get = lambda key, default=None: getattr(config, key, default)
    official = (urlsplit(get('base_url', '') or '').hostname == 'api.deepseek.com'
                and get('model') == 'deepseek-flash')
    configured_window = get('context_window_tokens')
    window = _positive(configured_window if configured_window is not None else
        (1000000 if official else CONTEXT_BUDGET_POLICY['fallback_window']), 'context window')
    output = get('context_output_reserve_tokens')
    if output is None:
        output = get('max_output_tokens')
        if output is None:
            output = 384000 if official else CONTEXT_BUDGET_POLICY['fallback_output_reserve']
    output = _positive(output, 'context output reservation')
    actual_output_cap = get('max_output_tokens')
    if actual_output_cap is not None:
        # A planning reservation cannot understate a known request output cap.
        output = max(output, _positive(actual_output_cap, 'request output cap'))
    headroom = min(CONTEXT_BUDGET_POLICY['headroom_max'], max(1024, int(window * CONTEXT_BUDGET_POLICY['headroom_ratio'])))
    available = window - output - headroom
    if available < 1024:
        raise ValueError('Context window cannot fit output reservation and safety headroom')
    target = _positive(get('context_max_input_tokens', CONTEXT_BUDGET_POLICY['max_input_tokens']), 'context input ceiling')
    limit = min(target, available)
    if explicit_limit is not None:
        limit = min(limit, _positive(explicit_limit, 'explicit context limit'))
    return {'policy_version': CONTEXT_BUDGET_POLICY['version'], 'window_tokens': window, 'output_reserve_tokens': output,
        'headroom_tokens': headroom, 'max_input_tokens': limit,
        'compact_at_tokens': int(limit * CONTEXT_BUDGET_POLICY['compact_ratio']),
        'retain_recent_tokens': int(limit * CONTEXT_BUDGET_POLICY['retain_ratio']),
        'capacity_source': 'explicit' if configured_window is not None else
            'official_route_documentation_2026_11_13' if official else 'conservative_fallback',
        'measurement': 'estimated; separate from provider usage and billing'}


def input_budget(context=None, client=None, *, explicit_limit=None):
    client = client or (context or {}).get('llm_client')
    return context_budget(getattr(client, 'config', None), explicit_limit=explicit_limit)['max_input_tokens']
