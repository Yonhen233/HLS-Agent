"""OpenAI-compatible SSE capture. Partial usage never becomes complete usage."""
import json
import time


class StreamProtocolError(ValueError):
    """A complete transport fragment violates the response contract; do not retry it as a disconnect."""
    failure_kind = 'stream_protocol_error'


class StreamIntegrityError(StreamProtocolError):
    failure_kind = 'stream_identity_or_usage_conflict'


class StreamDeadlineError(TimeoutError):
    failure_kind = 'request_total_deadline'


class StreamCapture:
    def __init__(self, *, allow_tool_calls=False):
        self.raw = bytearray()
        self.provider_id = None
        self.model = None
        self.content = []
        self.reasoning = []
        self.finish_reason = None
        self.usage = None
        self.done = False
        self.allow_tool_calls = allow_tool_calls
        self.tool_calls = {}
        self.frames = 0
        self.reads = 0
        self.first_byte_at = None
        self.last_byte_at = None
        self.started_at = None
        self.max_read_seconds = 0

    def frame(self, raw, identity=None):
        text = raw.decode('utf-8')
        data = '\n'.join(s[5:].lstrip() for s in text.splitlines() if s.startswith('data:'))
        if not data:
            return
        if data == '[DONE]':
            self.done = True
            return
        event = json.loads(data)
        self.frames += 1
        if event.get('error'):
            raise ValueError('Provider returned a stream error')
        if event.get('id'):
            if self.provider_id and event['id'] != self.provider_id:
                raise StreamIntegrityError('Stream generation identity changed')
            first = self.provider_id is None
            self.provider_id = event['id']
            self.model = event.get('model') or self.model
            if first and identity:
                identity(event)
        if event.get('usage'):
            if self.usage is not None and self.usage != event['usage']:
                raise StreamIntegrityError('Contradictory stream final usage')
            self.usage = event['usage']
        for choice in event.get('choices') or []:
            if choice.get('index', 0) != 0:
                raise ValueError('Only one model choice is supported')
            delta = choice.get('delta') or {}
            if delta.get('tool_calls'):
                if not self.allow_tool_calls:
                    raise ValueError('Unexpected tool-call protocol in JSON response')
                for fragment in delta['tool_calls']:
                    index = fragment.get('index')
                    if type(index) is not int or not 0 <= index < 32:
                        raise ValueError('Invalid native tool-call index')
                    call = self.tool_calls.setdefault(index, {'id': '', 'type': 'function',
                                                              'function': {'name': '', 'arguments': ''}})
                    if fragment.get('type', 'function') != 'function':
                        raise ValueError('Unsupported native tool-call type')
                    cid = fragment.get('id')
                    if cid:
                        if call['id'] and call['id'] != cid:
                            raise ValueError('Native tool-call identity changed')
                        if any(c['id'] == cid for i, c in self.tool_calls.items() if i != index):
                            raise ValueError('Duplicate native tool-call identity')
                        call['id'] = cid
                    fn = fragment.get('function') or {}
                    for key in ('name', 'arguments'):
                        if key in fn:
                            if not isinstance(fn[key], str):
                                raise ValueError('Invalid native tool-call fragment')
                            call['function'][key] += fn[key]
            self.content.append(delta.get('content') or '')
            self.reasoning.append(delta.get('reasoning_content') or delta.get('reasoning') or '')
            if choice.get('finish_reason'):
                self.finish_reason = choice['finish_reason']

    def diagnostics(self):
        now = time.monotonic()
        return {'bytes_received': len(self.raw), 'reads': self.reads, 'frames': self.frames,
                'first_byte_seconds': None if self.first_byte_at is None else self.first_byte_at-self.started_at,
                'last_byte_seconds': None if self.last_byte_at is None else self.last_byte_at-self.started_at,
                'seconds_since_last_byte': None if self.last_byte_at is None else now-self.last_byte_at,
                'max_read_seconds': self.max_read_seconds, 'done_seen': self.done,
                'finish_reason_seen': bool(self.finish_reason), 'usage_seen': self.usage is not None}

    def consume(self, response, *, identity=None, timeout=600, deadline=None, idle_timeout=None):
        self.started_at = time.monotonic()
        deadline = self.started_at + timeout if deadline is None else deadline
        frame = bytearray()
        pending = bytearray()
        sock = getattr(getattr(getattr(response, 'fp', None), 'raw', None), '_sock', None)
        idle = idle_timeout or (sock.gettimeout() if sock is not None else None) or timeout
        # read1 exposes received partial lines before a subsequent timeout. In
        # contrast readline can hide bytes until the delimiter arrives.
        reader = getattr(response, 'read1', None)
        while True:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise StreamDeadlineError('Model stream exceeded total deadline')
            if sock is not None:
                sock.settimeout(min(idle, remaining))
            read_start = time.monotonic()
            try:
                chunk = reader(65536) if callable(reader) else response.readline()
            except TimeoutError as exc:
                if time.monotonic() >= deadline:
                    raise StreamDeadlineError('Model stream exceeded total deadline') from exc
                raise
            finally:
                self.max_read_seconds = max(self.max_read_seconds, time.monotonic()-read_start)
            self.reads += 1
            if chunk:
                self.raw.extend(chunk)
                self.last_byte_at = time.monotonic()
                if self.first_byte_at is None:
                    self.first_byte_at = self.last_byte_at
            if time.monotonic() >= deadline:
                raise StreamDeadlineError('Model stream exceeded total deadline')
            if not chunk:
                break
            if len(self.raw) > 16 * 1024 * 1024:
                raise StreamProtocolError('Model stream exceeds capture limit')
            pending.extend(chunk)
            while b'\n' in pending:
                line, _, rest = pending.partition(b'\n')
                pending = bytearray(rest)
                frame.extend(line+b'\n')
                if line in (b'', b'\r'):
                    try:
                        self.frame(bytes(frame), identity)
                    except (ValueError, UnicodeError, TypeError, AttributeError) as exc:
                        if isinstance(exc, StreamProtocolError):
                            raise
                        raise StreamProtocolError(str(exc)) from exc
                    frame.clear()
                    if self.done:
                        break
            if self.done:
                break
        if not self.done:
            raise EOFError('Model stream ended without a complete final response')
        if not self.finish_reason:
            raise StreamProtocolError('Model stream sent DONE without a finish reason')
        message = {'role': 'assistant', 'content': ''.join(self.content),
                   'reasoning': ''.join(self.reasoning)}
        if self.tool_calls:
            if sorted(self.tool_calls) != list(range(len(self.tool_calls))):
                raise StreamProtocolError('Incomplete native tool-call index sequence')
            message['tool_calls'] = [self.tool_calls[i] for i in sorted(self.tool_calls)]
        return {'id': self.provider_id, 'model': self.model,
                'choices': [{'index': 0, 'finish_reason': self.finish_reason,
                             'message': message}],
                'usage': self.usage or {}}
