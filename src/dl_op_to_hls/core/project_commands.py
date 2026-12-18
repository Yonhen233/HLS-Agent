"""Single-writer command commit log and bounded decision/receipt projection.

The log commits authority before effects. Specialist journals and job receipts
remain the authoritative effect records; this index does not copy their bodies.
"""
from copy import deepcopy
import json
from pathlib import Path

from .project_workspace import digest, save_json
from .prompt_projection import source_reference, project_payload


class CommandLog:
    def __init__(self, context):
        self.root = Path(context['run_dir']) / 'project_commands'
        self.root.mkdir(exist_ok=True)

    def read(self, path):
        value = json.loads(path.read_text(encoding='utf-8'))
        if digest(value['payload']) != value['sha256']:
            raise ValueError('Accepted project command integrity changed')
        if path.name != f"{value['payload']['version']:08d}.json":
            raise ValueError('Project command sequence identity changed')
        return value

    def pending(self, cursor):
        values = [self.read(path) for path in sorted(self.root.glob('[0-9]*.json'))]
        if [r['payload']['version'] for r in values] != list(range(1, len(values) + 1)) or cursor > len(values):
            raise ValueError('Project command log has a missing commit')
        return [r for r in values if r['payload']['version'] > cursor]

    def accept(self, payload):
        path = self.root / f"{payload['version']:08d}.json"
        value = {'payload': deepcopy(payload), 'sha256': digest(payload), 'status': 'accepted'}
        if path.exists():
            prior = self.read(path)
            if prior['sha256'] != value['sha256']:
                raise ValueError('Another command already owns this state version')
            return prior
        # A partial write is retained and fails closed; it cannot authorize an effect.
        with path.open('x', encoding='utf-8') as out:
            json.dump(value, out, ensure_ascii=False, indent=2)
            out.flush()
            import os
            os.fsync(out.fileno())
        return self.read(path)

    def effect(self, record, status, **facts):
        record.update(status=status, **facts)
        save_json(self.root / f"{record['payload']['version']:08d}.json", record)


def decision_view(board, context):
    """Complete recent command/return groups, immutable older source and summary cursor."""
    results = {r.get('todo'): r for r in board.get('results', [])}
    groups = []
    for command in board.get('commands', []):
        assignment = command.get('assignment_id')
        row = board.get('assignments', {}).get(assignment, {})
        result = results.get(assignment)
        groups.append({'decision': command, 'assignment_id': assignment,
            'lifecycle': row.get('lifecycle'),
            'receipt': row.get('result') or (result or {}).get('assignment_result'),
            'read_receipt': command.get('read_receipt')})
    history = {'groups': groups, 'rejections': board.get('rejected_commands', [])}
    reference = source_reference(history, context, 'decision_receipts')
    recent = project_payload({'groups': list(reversed(groups[-4:])), 'rejections': history['rejections'][-2:]},
                             context, 'recent_decision_receipts', 10000)
    return {'state_version': board.get('state_version', 0), 'plan_version': board.get('plan_version', 0),
        'fact_basis': digest({'command_version': board.get('state_version', 0),
            'assignments': {k: {'lifecycle': r.get('lifecycle'), 'result': digest(r.get('result'))}
                            for k, r in board.get('assignments', {}).items()},
            'waiting': board.get('waiting')}),
        'recent': recent, 'complete_source': reference,
        'read': {'action': 'read', 'query': {'reference': reference['sha256'], 'pointer': '/groups'}},
        'summary_basis': board.get('planner_summary_basis'),
        'meaning': 'Decisions and receipts are facts; work summaries and explanations are authored interpretations.'}
