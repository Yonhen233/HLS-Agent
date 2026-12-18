"""Durable node mailboxes. Runtime binds the sender to its accepted DAG work."""
from .project_workspace import digest
from .tool_registry import ToolSpec

PREFIX = 'dag:'


class ProjectInbox:
    def __init__(self, bus, nodes, epochs, node, assignment, revision):
        self.bus = bus
        self.nodes = nodes
        self.epochs = epochs
        self.node = node
        self.assignment = assignment
        self.revision = revision
        if node not in nodes or set(nodes) != set(epochs):
            raise ValueError('Inbox owner is absent from the committed DAG')

    @property
    def peers(self):
        return sorted(set(self.nodes[self.node]['depends_on']) |
                      {key for key, item in self.nodes.items() if self.node in item['depends_on']})

    def address(self, node):
        return PREFIX + node + ':' + self.epochs[node]

    def read(self, after=0, limit=12):
        return {'status': 'success', 'node': self.node, 'peers': self.peers,
                **self.bus.inbox(self.address(self.node), senders=[self.address(peer) for peer in self.peers],
                                 after=after, limit=limit)}

    def send(self, recipient, text, call_id):
        if recipient not in self.peers:
            return {'status': 'error', 'reason': 'Recipient must share a direct DAG edge with the sender'}
        if not call_id:
            raise ValueError('A peer message requires a durable call identity')
        return self._publish(recipient, 'dag_note', {'text': text, 'interpretation_certified': False}, call_id)

    def forward(self, recipient, packet, summary):
        if self.node not in self.nodes[recipient]['depends_on']:
            raise ValueError('A result can only be forwarded to a direct successor')
        facts = {key: packet.get(key) for key in ('lifecycle', 'goal_evidence_met', 'goal_evidence_scope',
                                                   'return_kind', 'revision', 'assignment_sha256')}
        return self._publish(recipient, 'dag_result', {
            'receipt_sha256': digest(packet), 'facts': facts,
            'authored_summary': summary[:1200], 'interpretation_certified': False,
        }, 'return')

    def _publish(self, recipient, kind, payload, operation):
        message = self.bus.publish(message_type=kind, sender=self.address(self.node), recipient=self.address(recipient),
            message_id='dag_' + digest([self.bus.run_id, self.assignment, self.address(recipient), kind, operation]),
            correlation_id=self.assignment,
            payload={**payload, 'node': self.node, 'assignment_id': self.assignment,
                     'source_revision': self.revision})
        return {'status': 'success', 'message_id': message.message_id, 'recipient': recipient}


def register_inbox_tools(registry):
    def read(arguments, context):
        box = context.get('project_inbox')
        if box is None or box.assignment != context.get('todo_id'):
            return {'status': 'error', 'reason': 'This execution has no bound DAG Inbox'}
        return box.read(**arguments)

    def send(arguments, context):
        box = context.get('project_inbox')
        if box is None or box.assignment != context.get('todo_id'):
            return {'status': 'error', 'reason': 'This execution has no bound DAG Inbox'}
        return box.send(arguments['recipient'], arguments['text'], context.get('parent_call_id'))

    for name, handler, properties, required, description in (
        ('agent.inbox', read,
         {'after': {'type': 'integer', 'minimum': 0}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 12}},
         [], 'Read your own DAG Inbox. Use next_cursor to page. Peers lists directly connected node IDs.'),
        ('agent.send', send, {'recipient': {'type': 'string', 'maxLength': 48},
                              'text': {'type': 'string', 'minLength': 1, 'maxLength': 1600}},
         ['recipient', 'text'], 'Send one unverified note to an immediate DAG predecessor or successor.')
    ):
        registry.register(ToolSpec(name=name, handler=handler, description=description,
            input_schema={'type': 'object', 'properties': properties, 'required': required, 'additionalProperties': False},
            output_schema={'type': 'object', 'required': ['status']},
            permission_level='read' if name == 'agent.inbox' else 'write',
            required_capabilities=['hls.inspect'], idempotent=True, dag_entrypoint=False))
