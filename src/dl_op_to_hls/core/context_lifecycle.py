"""Shared archive boundary and deterministic context views; receipts never change."""
from copy import deepcopy
import hashlib
import json


def stable_json(value):
    """Serialize context deterministically, without rewriting provider messages."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def active_observations(state):
    return [v for v in state.get('history', []) if v.get('turn', 0) >= state.get('context_start_turn', 0)]


def archive_view(state, store):
    entries = [{k: row[k] for k in ('source_turn', 'prefix_reference', 'semantic_reference',
                'semantic_entries', 'retained_from_turn', 'revision', 'groups') if k in row}
               for row in state.get('context_compactions', [])]
    result = {'epoch': state.get('context_epoch', 0), 'active_from_turn': state.get('context_start_turn', 0),
              'archives': entries[-2:], 'archive_count': len(entries),
              'instruction': 'Author summary is working memory, not proof. Archived public observations remain readable with context.read_observation; do not repeat completed effects.'}
    if entries:
        from .experiment_memory import _archive
        result['archive_index'] = _archive(entries, store)
    return result


def archive_checkpoint(state, store, context, *, turn, revision, keep):
    """Stage immutable sources before the caller atomically commits its journal.

    Unused sealed objects after interruption do not advance the cursor. Note,
    cursor and complete native acknowledgement commit together in save().
    """
    from .observation_store import encode, OBSERVATION_POLICY, ContextCapacityError
    from .prompt_projection import source_reference
    groups = state['protocol_groups']
    prefix = groups[:-keep] if keep else groups
    if not prefix:
        return False
    raw = encode(prefix)
    if len(raw) > OBSERVATION_POLICY['max_source_bytes']:
        raise ContextCapacityError('Completed native prefix exceeds immutable source storage capacity', details={
            'source_bytes': len(raw), 'source_sha256': hashlib.sha256(raw).hexdigest()})
    seal = store.seal if store else lambda value: source_reference(value, context, 'context_archive')
    reference = seal(prefix)
    semantic = active_observations(state)
    if len(encode(semantic)) > OBSERVATION_POLICY['max_source_bytes']:
        raise ContextCapacityError('Semantic prefix exceeds immutable source storage capacity', details={
            'source_bytes': len(encode(semantic)), 'source_sha256': hashlib.sha256(encode(semantic)).hexdigest()})
    semantic_ref = seal(semantic)
    entry = {'source_turn': turn, 'prefix_reference': reference, 'groups': len(prefix),
             'revision': revision, 'work_summary': deepcopy(state['continuity'].get('work_summary')),
             'semantic_reference': semantic_ref, 'semantic_entries': len(semantic),
             'retained_from_turn': turn + 1}
    state.setdefault('context_compactions', []).append(entry)
    state['protocol_groups'] = groups[-keep:] if keep else []
    state['context_start_turn'] = turn + 1
    state['context_epoch'] += 1
    return True


def semantic_projection(payload, store):
    """Keep active experiments exact; closed details stay readable in the same scope."""
    result = deepcopy(payload)
    work = result.get('local_work') or {}
    if work.get('completed'):
        work['completed'] = [{
            **{k: deepcopy(row[k]) for k in ('status', 'experiment_id', 'restored_revision', 'promoted_revision', 'disposition', 'automatic_close') if k in row},
            'outcome': (row.get('finding') or {}).get('outcome'), 'interpretation_certified': False,
            'details': {'reference': store.seal(row), 'pointer': '', 'reader': 'context.read_observation'}
        } for row in work['completed']]
    return result


def prefix_measurement(messages, tools, previous=None):
    """Local complete-message prefix only, never a provider KV cache claim."""
    tool_hash = hashlib.sha256(stable_json(tools).encode()).hexdigest()
    parts = [stable_json(m).encode() for m in messages]
    hashes = [hashlib.sha256(p).hexdigest() for p in parts]
    matched = 0
    if previous and previous.get('tools_sha256') == tool_hash:
        for a, b in zip(hashes, previous.get('message_sha256', [])):
            if a != b:
                break
            matched += 1
    current = {'tools_sha256': tool_hash, 'message_sha256': hashes}
    stats = {'measurement': 'local exact complete-message prefix; not provider cache usage',
             'matching_prefix_messages': matched, 'matching_prefix_bytes': sum(len(p) for p in parts[:matched]),
             'tools_unchanged': bool(previous and previous.get('tools_sha256') == tool_hash)}
    return current, stats


def record_prefix_measurement(context, stage, messages, tools):
    from pathlib import Path
    key = stable_json([stage, context.get('todo_id'), context.get('specialist_name')])
    root = context.get('run_dir')
    if not root:
        return prefix_measurement(messages, tools)[1]
    path = Path(root) / 'context_prefixes' / (hashlib.sha256(key.encode()).hexdigest()[:24] + '.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    current, stats = prefix_measurement(messages, tools, previous)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(stable_json(current), encoding='utf-8')
    temporary.replace(path)
    return stats
