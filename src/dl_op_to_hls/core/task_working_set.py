"""Revision-aware source working set and durable handoff for local project work."""
from copy import deepcopy
import json
from pathlib import Path

WORKING_SET_POLICY = {'version': 5, 'max_chunks': 8, 'inline_chars_per_chunk': 24000}


def merge_sources(previous, records, source_hashes):
    chunks = deepcopy(previous)
    first_order = max((c.get('observed_order', 0) for c in chunks), default=0) + 1
    for ordinal, record in enumerate(records):
        order = first_order + ordinal
        value = record.get('result', {})
        if record['tool'] == 'project.patch':
            transition = value.get('source_transition') or {}
            migrated = []
            for chunk in chunks:
                if (chunk['path'] != value.get('path') or
                        chunk['sha256'] != transition.get('from_sha256')):
                    migrated.append(chunk)
                    continue
                lines = chunk['content'].splitlines(keepends=True)
                for span in transition['equal_ranges']:
                    lo = max(chunk['start'], span['old_start'])
                    hi = min(chunk['start']+len(lines), span['old_start']+span['count'])
                    if lo < hi:
                        start = span['new_start'] + lo - span['old_start']
                        migrated.append({**chunk, 'sha256':transition['to_sha256'],
                            'start':start, 'end':start+hi-lo-1,
                            'content':''.join(lines[lo-chunk['start']:hi-chunk['start']]),
                            'migration_receipt':record.get('call_id'), 'truncated':False})
            chunks = migrated
            value = value.get('updated_source', {})
        elif record['tool'] != 'project.read':
            continue
        if value.get('status') != 'success' or not isinstance(value.get('content'), str):
            continue
        path, sha = value.get('path'), value.get('sha256')
        if not path or (source_hashes.get(path) != sha and not any(
                c['path'] == path and c['sha256'] == sha for c in chunks)):
            continue
        # Merge only actual returned lines, not the requested end beyond EOF.
        # Same-hash reads may overlap without erasing already observed prefixes.
        same = [c for c in chunks if c['path'] == path and c['sha256'] == sha]
        lines = {}
        for c in same + [value]:
            for offset, line in enumerate(c['content'].splitlines(keepends=True)):
                number = c.get('start', 1) + offset
                if number in lines and lines[number].rstrip('\r\n') != line.rstrip('\r\n'):
                    raise ValueError('Conflicting source lines with the same file hash')
                lines[number] = line
        focus = {'start': value.get('start', 1),
                 'end': value.get('start', 1) + len(value['content'].splitlines()) - 1}
        chunks = [c for c in chunks if c['path'] != path]
        block = []
        for number in sorted(lines):
            if block and number != block[-1] + 1:
                chunks.append({'path': path, 'sha256': sha, 'start': block[0], 'end': block[-1],
                               'focus': focus, 'observed_order': order, 'content': ''.join(lines[n] if lines[n].endswith('\n') else lines[n]+'\n' for n in block), 'truncated': False})
                block = []
            block.append(number)
        if block:
            chunks.append({'path': path, 'sha256': sha, 'start': block[0], 'end': block[-1],
                           'focus': focus, 'observed_order': order, 'content': ''.join(lines[n] if n == block[-1] or lines[n].endswith('\n') else lines[n]+'\n' for n in block),
                           'truncated': bool(value.get('truncated'))})
    # Capacity management may page optional history, but cannot silently erase
    # observed current dependencies merely because a ninth range was read.
    return [c for c in chunks if source_hashes.get(c['path']) == c['sha256']]


def source_window(chunk, store, cap):
    """Select exact whole lines near the last read, never a mechanical prefix."""
    item = deepcopy(chunk)
    if len(item['content']) <= cap:
        return item
    original = item['content']
    lines = original.splitlines(keepends=True)
    first = item.get('start', 1)
    focus = item.get('focus') or {'start':first, 'end':first}
    # For a large read keep its end, where the last newly requested lines are.
    index = max(0, min(len(lines)-1, focus.get('end', first)-first))
    low, high, size = index, index, 0
    if lines and len(lines[index]) <= cap:
        high = index + 1
        size = len(lines[index])
        # Expand around the focused line, preserving exact source order.
        while low > 0 or high < len(lines):
            moved = False
            if low > 0 and size + len(lines[low-1]) <= cap:
                low -= 1; size += len(lines[low]); moved = True
            if high < len(lines) and size + len(lines[high]) <= cap:
                size += len(lines[high]); high += 1; moved = True
            if not moved: break
    item.update(content=''.join(lines[low:high]), start=first+low, end=first+high-1,
        truncated=True, full_range=item.get('full_range') or {'start':first,'end':first+len(lines)-1},
        artifact=item.get('artifact') or {'reference':store.seal(original), 'pointer':'', 'reader':'context.read_observation'},
        instruction='Exact focused whole lines. Omitted lines remain in artifact or project.read; do not infer their contents.')
    return item


def working_view(chunks, store):
    result = [source_window(c, store, WORKING_SET_POLICY['inline_chars_per_chunk']) for c in chunks]
    return {'sources':result, 'instruction':'Current hash-validated source ranges. Focus follows the last read. Reuse present lines; read only missing ranges. Plans are not evidence.'}


def load_handoff(run_dir, identity):
    path = Path(run_dir) / 'project_working_set.json'
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding='utf-8'))
    if value.get('identity') != identity:
        raise ValueError('Project handoff identity changed')
    # The journal is authoritative if a crash occurred between its atomic
    # commit and the derived handoff update. Never lose a completed experiment.
    if value.get('source_todo'):
        import hashlib
        journal = Path(run_dir) / 'programs' / (hashlib.sha256(str(value['source_todo']).encode()).hexdigest()[:24] + '.json')
        if journal.exists():
            owner = json.loads(journal.read_text(encoding='utf-8'))
            if owner.get('project_identity') is not None:
                if owner['project_identity'] != identity:
                    raise ValueError('Project journal/handoff identity conflict')
                value.update(sources=owner['source_working_set'], continuity=owner['continuity'],
                             experiments=owner['experiments'])
                if 'read_progress' in owner:
                    value['read_progress'] = owner['read_progress']
    return value


def save_handoff(run_dir, identity, chunks, continuity, todo_id, experiments=None, read_progress=None):
    path = Path(run_dir) / 'project_working_set.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps({'identity': identity, 'sources': chunks,
        'continuity': continuity, 'source_todo': todo_id, 'experiments': experiments,
        **({'read_progress': read_progress} if read_progress is not None else {}),
        'scope': 'Historical intent, source context and receipt-derived experiments; current proof is independently reloaded.'}), encoding='utf-8')
    temp.replace(path)


def import_continuation(context, reference, identity, observations):
    """Transfer exact, completed expert context only from the planner-pinned same-project journal."""
    import hashlib
    from .observation_store import ObservationStore
    if observations is None:
        raise ValueError('Expert continuation requires the authorized observation reader')
    root = Path(context['run_dir']).resolve()
    path = root / 'programs' / (hashlib.sha256(reference['todo_id'].encode()).hexdigest()[:24] + '.json')
    raw = path.read_bytes()
    if path.resolve() != path or hashlib.sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('Expert continuation journal identity changed')
    prior = json.loads(raw)
    if prior.get('project_identity') != identity or prior.get('pending'):
        raise ValueError('Expert continuation requires the same project and no pending effects')
    # An explicit planner transfer grants precisely the predecessor's immutable public
    # observations. No filesystem/log/oracle capability is added.
    source = ObservationStore({**context, 'observation_scope': reference['todo_id']})
    for item in source.root.glob('*.json'):
        value = source.load(item.stem)
        if observations.seal(value) != item.stem:
            raise ValueError('Transferred observation identity changed')
    return prior
