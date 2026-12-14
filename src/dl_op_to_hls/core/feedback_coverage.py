"""Novel feedback is delivered coverage of an immutable source, not its wrapper."""
import json

from .observation_delivery import model_read_view
from .observation_store import encode


def _pointer(parent, key):
    return parent + '/' + str(key).replace('~', '~0').replace('/', '~1')


def feedback_handles(candidate, store):
    from .experiment_memory import digest
    handles = {}
    for check in candidate.get('checks', {}).values():
        ref = (check.get('diagnostic') or {}).get('full_feedback', {}).get('reference')
        if not ref:
            continue
        index = store.load(ref)
        # The index and cursors carry navigation, not new validation evidence.
        handles[ref] = None
        origin = {k: index.get(k) for k in ('revision', 'stage', 'log_sha256', 'log_ref')}
        for page in index['pages']:
            handles[page['reference']] = digest({'origin': origin, 'source_sha256': page['reference']})
    return handles


def _layout(value):
    """Map RFC6901 nodes to the same canonical JSON offsets used by the store."""
    nodes, leaves, pieces = {}, {}, []
    offset = 0
    def append(text):
        nonlocal offset
        pieces.append(text)
        offset += len(text)
    def walk(node, pointer):
        start = offset
        if isinstance(node, dict):
            append('{')
            for i, key in enumerate(sorted(node)):
                if i: append(', ')
                append(json.dumps(key, ensure_ascii=False) + ': ')
                walk(node[key], _pointer(pointer, key))
            append('}')
        elif isinstance(node, list):
            append('[')
            for i, child in enumerate(node):
                if i: append(', ')
                walk(child, _pointer(pointer, i))
            append(']')
        else:
            append(encode(node).decode('utf-8'))
            # Quotes/keys/container punctuation are navigation, not new facts.
            leaves[pointer] = (start + 1, offset - 1) if isinstance(node, str) else (start, offset)
        nodes[pointer] = (start, offset, node)
    walk(value, '')
    return ''.join(pieces), nodes, leaves


def _union(ranges):
    merged = []
    for start, end in sorted(ranges, key=lambda pair: (pair[0], pair[1])):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def record_feedback_read(memory, record, handles, store=None):
    result = record['result']
    if record['tool'] != 'context.read_observation' or result.get('status') != 'success':
        return
    origin = handles.get(result.get('reference')) if isinstance(handles, dict) else None
    if not origin or store is None:
        return
    extend_read_coverage(memory.setdefault('feedback_coverage', {}), origin, result, store)


def extend_read_coverage(coverage, origin, result, store):
    """Measure newly delivered scalar ranges, independent of page size or read format."""
    # Track what reaches the model, not the larger format=value program payload.
    view = model_read_view(result)
    raw, nodes, leaves = _layout(store.load(result['reference']))
    ranges = []
    def exact(node, pointer, array_offset=0):
        if isinstance(node, dict):
            for key, child in node.items(): exact(child, _pointer(pointer, key))
        elif isinstance(node, list):
            for i, child in enumerate(node, array_offset): exact(child, _pointer(pointer, i))
        elif pointer in leaves:
            if encode(nodes[pointer][2]) != encode(node):
                raise ValueError('Feedback value/source integrity conflict')
            ranges.append(leaves[pointer])
    def text(text, pointer, offset, fragment=False):
        if pointer not in nodes:
            raise ValueError('Feedback pointer/source integrity conflict')
        start, end, source = nodes[pointer]
        if fragment:
            if raw[start + offset:start + offset + len(text)] != text or start + offset + len(text) > end:
                raise ValueError('Feedback fragment/source integrity conflict')
            lower, upper = start + offset, start + offset + len(text)
            ranges.extend((max(lower, a), min(upper, b)) for p, (a, b) in leaves.items()
                          if p == pointer or p.startswith(pointer + '/'))
        else:
            if not isinstance(source, str) or source[offset:offset + len(text)] != text:
                raise ValueError('Feedback text/source integrity conflict')
            lower = start + 1 + len(encode(source[:offset]).decode('utf-8')) - 2
            ranges.append((lower, lower + len(encode(text).decode('utf-8')) - 2))
    pointer = view.get('pointer', '')
    if 'value' in view:
        exact(view['value'], pointer, view.get('offset', 0))
    if 'text' in view:
        text(view['text'], pointer, view.get('offset', 0), view.get('format') == 'json_fragment')
    for entry in view.get('entries', []):
        target = entry['read']['pointer']
        if 'value' in entry: exact(entry['value'], target)
        elif 'preview' in entry: text(entry['preview'], target, 0)
    previous = coverage.get(origin, [])
    merged = _union(previous + ranges)
    if merged != previous:
        coverage[origin] = merged
        return True
    return False
