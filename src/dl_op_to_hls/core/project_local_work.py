"""Scoped expert source transactions, backed by the existing journal and Git history.

These records describe tool effects; they do not schedule work or certify an
explanation. Expectations are pinned before a measurement, interpretations after.
"""
from copy import deepcopy
import hashlib
import json

from .experiment_memory import digest
from .project_work import observation_catalog
from .project_workspace import save_json, digest as contract_digest


def _key(value):
    return hashlib.sha256(value.encode()).hexdigest()[:24]


class LocalWork:
    def __init__(self, workspace, context):
        self.ws, self.context = workspace, context
        self.todo = context.get('todo_id')
        self.board = context.get('project_work_state') or {}
        row = self.board.get('assignments', {}).get(self.todo, {})
        self.contract = row.get('contract') or {}
        if not context.get('project_coordination') or self.contract.get('intent') != 'implementation':
            raise ValueError('Local source transactions require an explicit Codegen work assignment')
        if contract_digest({k: v for k, v in self.contract.items() if k != 'sha256'}) != self.contract['sha256']:
            raise ValueError('Local source authority binding changed')
        self.directory = workspace.root / 'local_work' / _key(self.todo)
        if self.directory.resolve() != self.directory:
            raise ValueError('Local work directory changed scope')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'state.json'
        if self.path.resolve() != self.path:
            raise ValueError('Local work record changed scope')
        self.state = json.loads(self.path.read_bytes()) if self.path.exists() else {
            'assignment_id': self.todo, 'binding': self.contract['sha256'], 'active': None, 'operations': {}}
        if self.state['assignment_id'] != self.todo or self.state['binding'] != self.contract['sha256']:
            raise ValueError('Local work assignment identity changed')

    def save(self):
        save_json(self.path, self.state)

    def journal(self):
        from pathlib import Path
        path = Path(self.context['run_dir']) / 'programs' / (_key(self.todo) + '.json')
        if path.resolve() != path.absolute():
            raise ValueError('Local work journal changed scope')
        value = json.loads(path.read_bytes()) if path.exists() else {'records': [], 'experiments': {'events': []}}
        records = {r['call_id']: r for r in value['records']}
        events = value['experiments']['events']
        for event in events:
            if event['todo_id'] == self.todo and (
                event['id'] not in records or digest(records[event['id']]) != event['receipt_sha256']):
                raise ValueError('Local work event lacks its original matching receipt')
        return events

    def view(self):
        active = self.state['operations'].get(self.state['active'])
        closed = [r['result'] for r in self.state['operations'].values() if r.get('result') and r['kind'] == 'experiment']
        result = {'status': 'success', 'active': deepcopy(active), 'completed': deepcopy(closed[-3:]),
                'completed_count': len(closed), 'record_path': str(self.path),
                'record_sha256': hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path.is_file() else None,
                'interpretation_certified': False}
        if len(closed) > 3:
            from .experiment_memory import _archive
            from .observation_store import ObservationStore
            result['history'] = _archive(closed, ObservationStore(self.context))
        return result

    def operation(self, kind, arguments):
        call_id = self.context.get('parent_call_id')
        if not call_id:
            raise ValueError('Source transactions require a durable tool call identity')
        identity = _key(call_id)
        row = self.state['operations'].get(identity)
        if row and (row['kind'] != kind or row['arguments'] != arguments or row['call_id'] != call_id):
            raise ValueError('Source transaction call identity conflict')
        return identity, row

    def begin(self, arguments):
        identity, row = self.operation('experiment', arguments)
        if row and row.get('begun'):
            return row['begun']
        if self.state['active'] not in (None, identity):
            return {'status': 'blocked', 'reason': 'Close the current temporary experiment first'}
        catalog = observation_catalog(self.ws.contract['limits'])
        names = list(dict.fromkeys([arguments['observable'], *arguments.get('additional_observables', []),
                                   'functional_result']))
        if any(name not in catalog for name in names):
            return {'status': 'error', 'reason': 'Unavailable observation', 'available': catalog, 'effects': 'none'}
        if not row:
            if not self.ws.git:
                return {'status': 'blocked', 'reason': 'Local experiments require managed source history', 'effects': 'none'}
            baseline = self.ws.diagnostic_baseline()
            row = {'kind': 'experiment', 'call_id': self.context['parent_call_id'], 'arguments': deepcopy(arguments),
                   'baseline': baseline, 'commit': self.ws.git.head(), 'event_start': len(self.journal()),
                   'definition_sha256': digest(arguments), 'measurement': catalog[arguments['observable']],
                   'measurements': {name: catalog[name] for name in names},
                   'branch_operation': self.todo + ':' + identity}
            self.state['operations'][identity] = row
            self.state['active'] = identity
            self.save()  # pin the origin before a potentially interrupted worktree switch
        if row['definition_sha256'] != digest(row['arguments']):
            raise ValueError('Experimental definition changed')
        branch = self.ws.git.fork(row['branch_operation'], row['commit'], purpose=arguments['question'], diagnostic=True)
        row['begun'] = {'status': 'success', 'experiment_id': identity, 'baseline': row['baseline'],
                        'branch': branch, 'measurement': row['measurement'], 'expectations': arguments['expectations'],
                        'instruction': 'Read/edit/check here, then end: restore the baseline by default, or explicitly promote a clean current functional-pass candidate. Findings do not certify causes; independent acceptance is still required.'}
        self.save()
        return row['begun']

    def end(self, interpretation, *, automatic=False, promote=False, clean_candidate=False):
        identity = self.state['active']
        if not identity:
            return {'status': 'success', 'active': None, 'reason': 'No temporary experiment to close'}
        row = self.state['operations'][identity]
        if promote and not clean_candidate:
            return {'status':'blocked', 'effects':'none', 'reason':'Promotion requires an explicit clean_candidate declaration; remove probes and recheck after any cleanup.'}
        revision = self.ws.revision()
        if promote and 'closing' not in row:
            proof = self.ws._proof(self.ws.root / 'revisions' / revision, 'csim')
            if proof.get('passed') is not True or proof.get('revision') != revision:
                return {'status':'blocked', 'effects':'none', 'reason':'Promote only the current, independently measured functional-pass source; cleanup changes require a fresh check.'}
        if row['definition_sha256'] != digest(row['arguments']):
            raise ValueError('Experimental definition changed')
        events = self.journal()[row['event_start']:]
        if 'closing' not in row:
            observation = row['measurement']
            event = next((e for e in reversed(events) if e['todo_id'] == self.todo and e['tool'] == 'project.check'
                          and e.get('stage') == observation['stage']), None)
            finding = {'question': row['arguments']['question'], 'change': row['arguments']['change'],
                       'expectations': row['arguments']['expectations'], 'unclear_if': row['arguments']['unclear_if'],
                       'measurement': observation, 'outcome': 'unavailable', 'observed': None,
                       'interpretation': interpretation, 'interpretation_certified': False}
            if event:
                finding['functional_verdict'] = event.get('passed') if event.get('stage') == 'csim' else None
                finding['evidence'] = {k: event[k] for k in ('id', 'revision', 'receipt_sha256', 'journal_path')}
                value = event
                for part in observation['pointer'][1:].split('/'):
                    value = value.get(part.replace('~1', '/').replace('~0', '~')) if isinstance(value, dict) else None
                changed = event.get('revision') != row['baseline'] and any(
                    e['todo_id'] == self.todo and e['tool'] == 'project.patch' and e['status'] == 'success'
                    for e in events[:events.index(event)])
                valid_type = (type(value) is bool if observation['unit'] == 'verdict' else
                              isinstance(value, str) and bool(value) if observation['unit'] == 'text' else
                              type(value) in (int, float))
                if event.get('failure_class') not in (None, 'design_failed'):
                    finding['outcome'] = 'execution_failed'
                elif changed and not event.get('repeat_revision') and valid_type:
                    finding.update(outcome='observed', observed=value)
                elif changed and event.get('stage') == 'csim' and event.get('passed') is True:
                    finding.update(outcome='observed_verdict', observed=None,
                                   primary_observation_unavailable=True)
            # Multiple public observations can inform an explanation without
            # treating the primary count as proof of unobserved input behavior.
            finding['observations'] = []
            for name, descriptor in row.get('measurements', {}).items():
                observed = next((e for e in reversed(events) if e['todo_id'] == self.todo
                    and e['tool'] == 'project.check' and e.get('stage') == descriptor['stage']), None)
                value = observed
                for part in descriptor['pointer'][1:].split('/'):
                    value = value.get(part.replace('~1', '/').replace('~0', '~')) if isinstance(value, dict) else None
                finding['observations'].append({'name': name, 'measurement': descriptor, 'value': value,
                    'evidence': ({k: observed[k] for k in ('id', 'revision', 'receipt_sha256', 'journal_path')}
                                 if observed else None), 'available': value is not None})
            row['closing'] = finding
            row['event_end'] = row['event_start'] + len(events)
            row['automatic_close'] = automatic
            row['disposition'] = 'promote' if promote else 'restore'
            row['closing_revision'] = revision
            self.save()
        if row.get('disposition') == 'promote':
            if self.ws.revision() != row['closing_revision']:
                raise ValueError('Candidate changed during experimental promotion')
            self.ws.git.promote_diagnostic(row['branch_operation'])
            from .project_candidates import retain_check
            retain_check(self.ws, self.ws._proof(self.ws.root / 'revisions' / revision, 'csim'))
        else:
            self.ws.restore_diagnostic(row['baseline'], self.todo, events, branch_id=row['branch_operation'])
        row['result'] = {'status': 'success', 'experiment_id': identity,
                         ('promoted_revision' if row.get('disposition') == 'promote' else 'restored_revision'): self.ws.revision(),
                         'finding': row['closing'], 'automatic_close': row['automatic_close'],
                         'disposition':row.get('disposition', 'restore')}
        self.state['active'] = None
        self.save()
        return row['result']

    def restore(self, arguments):
        identity, row = self.operation('restore', arguments)
        if row and row.get('result'):
            return row['result']
        if self.state['active']:
            return {'status': 'blocked', 'reason': 'End the temporary experiment before ordinary source restoration'}
        destination = arguments['revision']
        if not row:
            events = self.journal()
            temporary = {i for r in self.state['operations'].values() if r['kind'] == 'experiment'
                         for i in range(r['event_start'], r.get('event_end', len(events)))}
            sources = {self.contract['inputs']['source_revision']} | {
                e.get('revision') for i,e in enumerate(events) if i not in temporary and
                e['todo_id'] == self.todo and e['tool'] in {'project.patch', 'project.check'}}
            if destination not in sources or self.ws.revision() != arguments['expected_revision']:
                return {'status': 'error', 'reason': 'Choose an observed revision in this assignment and the current expected_revision', 'effects': 'none'}
            self.ws._snapshot()
            row = {'kind': 'restore', 'call_id': self.context['parent_call_id'], 'arguments': deepcopy(arguments),
                   'branch': self.ws.git.active if self.ws.git else None}
            self.state['operations'][identity] = row
            self.save()
        if self.ws.git and self.ws.git.active != row['branch']:
            raise ValueError('Working branch changed during local restore')
        before, after = self.ws.snapshot_hashes(arguments['expected_revision']), self.ws.snapshot_hashes(destination)
        from .project_workspace import file_hash
        current = {n: file_hash(self.ws._path(n)) for n in before}
        if any(current[n] not in {before[n], after[n]} or
               (n not in self.ws.contract['editable_files'] and before[n] != after[n]) for n in before):
            raise ValueError('Unexpected source change during local restore')
        for name in before:
            if current[name] != after[name]:
                path = self.ws._path(name)
                temp = path.with_suffix(path.suffix + '.tmp')
                temp.write_bytes((self.ws.root / 'revisions' / destination / 'src' / name).read_bytes())
                temp.replace(path)
        if self.ws.git:
            self.ws.git.sync('Restore observed version within the current assignment')
        if self.ws.revision() != destination:
            raise ValueError('Local restore failed to reach its bound source')
        row['result'] = {'status': 'success', 'revision': destination, 'previous_revision': arguments['expected_revision']}
        self.save()
        return row['result']


def invoke(workspace, context, method, arguments):
    with workspace.lock:
        work = LocalWork(workspace, context)
        if method == 'restore':
            return work.restore(arguments)
        operation = arguments['operation']
        if operation == 'begin':
            return work.begin({k: v for k, v in arguments.items() if k != 'operation'})
        if operation == 'end':
            # End is replayable even after a later experiment has started: pin the
            # result to the original call, rather than closing the new experiment.
            identity, row = work.operation('end', arguments)
            if row and row.get('result'):
                return row['result']
            if row is None:
                row = {'kind': 'end', 'call_id': context['parent_call_id'], 'arguments': deepcopy(arguments),
                       'target': work.state['active']}
                work.state['operations'][identity] = row
                work.save()
            if work.state['active'] not in (None, row['target']):
                raise ValueError('Pending experiment close identity changed')
            target = work.state['operations'].get(row['target'], {})
            row['result'] = target.get('result') or work.end(arguments['interpretation'],
                promote=arguments.get('promote', False), clean_candidate=arguments.get('clean_candidate', False))
            work.save()
            return row['result']
        return work.view()
