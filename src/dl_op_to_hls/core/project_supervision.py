"""Single-writer work supervision and read-only, durable project review.

The worker owns only its review operation. Board changes and expert instructions
are committed on the coordinator thread at completed tool boundaries.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import threading

from .project_workspace import digest, save_json
from .prompt_projection import project_payload, source_reference
from .project_contracts import FEEDBACK_SCHEDULE
from .project_facts import checkpoint_view
from ..specialists.goal_feedback import review, requires_decision

SUPERVISION_POLICY = {'version': 2, 'delivery': 'change_only_safe_boundary',
    'project_interval': 4, 'expert_interval': 12, 'review_inflight': 1}


class ProjectSupervisionMixin:
    def init_supervision(self):
        self._review_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='project-review')
        self._review_future = None
        self._review_stop = threading.Event()
        self.board.setdefault('review_records', {})
        self.board.setdefault('review_issues', {})
        self.board.setdefault('substantive_decisions', 0)
        self.context['expert_checkpoint'] = self.expert_checkpoint
        self.context['expert_checkpoint_needed'] = self.expert_checkpoint_needed

    def review_snapshot(self, trigger):
        """Only committed project facts; no mutable worktree or full expert dialogue."""
        facts = []
        def fact(label, value, kind='committed_control'):
            facts.append({'id': label, 'kind': kind, 'value': project_payload(
                deepcopy(value) if isinstance(value, dict) else {'content': deepcopy(value)},
                self.context, 'review_' + label, 550)})
        fact('plan', self.board.get('plan', {}))
        for milestone in self.board.get('plan', {}).get('milestones', []):
            fact('milestone_' + digest(milestone)[:24], milestone)
        active = self.board.get('active_todo')
        measurements = {}
        if active:
            row = self.board['assignments'][active]
            checkpoint = row.get('work_checkpoint') or {}
            current = {k: checkpoint.get(k) for k in
                       ('revision', 'completed_groups', 'expert_interpretation', 'checkpoint_source', 'context_source', 'context_projection')}
            measurements = {'id': 'active_measurements', 'value': deepcopy(checkpoint.get('measured_evidence'))}
            fact('active_work', {'id': active, 'goal': row['contract']['goal'],
                'lifecycle': row['lifecycle'], 'checkpoint': project_payload(current, self.context,
                    'project_review_active_work', 1500, protected=('revision', 'completed_groups'))})
        fact('planner_understanding', self.board.get('planner_work_state', {}), 'author_interpretation')
        for command in reversed(self.board.get('commands', [])[-8:]):
            choice = command['choice']
            fact('decision_' + str(command['version']), {
                'action': choice['action'], 'reason': choice['reason'],
                'goal': choice.get('assignment', {}).get('goal'),
                'assignment_id': command.get('assignment_id'),
                'revision': command['revision']})
        for row in reversed(self.board.get('results', [])[-6:]):
            fact('return_' + row['todo'], {k: row.get(k) for k in
                 ('goal', 'summary', 'revision', 'functional', 'synthesis', 'metrics', 'return_reason', 'check_facts')},
                 'author_report_with_receipt_fields')
        latest = next((r['measured_evidence'] for r in reversed(self.board.get('results', []))
                       if r.get('measured_evidence')), None)
        if latest:
            if not measurements:
                measurements = {'id': 'active_measurements', 'value': None}
            measurements['latest_return'] = deepcopy(latest)
        budget = self.context.get('run_budget')
        usage = budget.to_dict() if budget else {}
        return {'objective': self.state.task.get('description') or self.state.objective,
            'limits': deepcopy(self.service.contract['limits']), 'trigger': trigger,
            'plan_version': self.board.get('plan_version', 0), 'measured_evidence': measurements,
            'state_version': self.board['state_version'], 'facts': facts,
            'decision_cursor': len(self.board.get('commands', [])),
            'investment': {k: usage.get(k) for k in ('llm_calls', 'tool_calls', 'input_tokens', 'output_tokens')},
            'prior_issues': [{k: row.get(k) for k in ('report', 'disposition')}
                             for row in list(self.board['review_issues'].values())[-3:]]}

    def feedback_view(self):
        issues = [r for r in self.board['review_issues'].values() if not r.get('disposition')]
        if not issues:
            return {}
        # A single supplied basis acknowledges this exact bundle, not future reports.
        packet = {'issues': [{'id': r['id'], 'report': r['report'], 'snapshot': r['snapshot'],
                             'source': r['source']} for r in issues],
                  'current_state_version': self.board['state_version'],
                  'new_progress': [{'version': c['version'], 'action': c['action'],
                                    'reason': c['choice']['reason'], 'revision': c['revision']}
                      for c in self.board.get('commands', [])
                      if c['version'] > min(r['snapshot']['state_version'] for r in issues)][-8:]}
        packet['basis'] = digest(packet['issues'])
        return packet

    def service_reviews(self, *, terminal=False):
        """Poll results on the writer thread; never turn silence into a decision."""
        if self._review_future is not None and (terminal or self._review_future.done()):
            future = self._review_future
            self._review_future = None
            identifier, report = future.result()
            row = self.board['review_records'][identifier]
            self._accept_review(row, report, terminal=self.board.get('stage') == 'closed')
        if terminal or self.board.get('stage') == 'closed' or self._review_future is not None:
            return
        pending = next((r for r in self.board['review_records'].values() if r['status'] == 'pending'), None)
        trigger = self.board.get('review_due')
        if pending is None and trigger and self.board.get('plan'):
            snapshot = self.review_snapshot(trigger)
            identifier = digest({k: v for k, v in snapshot.items() if k != 'trigger'})
            self.board.pop('review_due', None)
            if identifier in self.board['review_records']:
                return
            reference = source_reference(snapshot, self.context, 'project_review_snapshot')
            pending = {'id': identifier, 'status': 'pending', 'snapshot': snapshot, 'source': reference}
            self.board['review_records'][identifier] = pending
            self.checkpoint('project_review_scheduled')
        if pending is None:
            return
        identifier = pending['id']
        path = Path(self.context['run_dir']) / 'project_reviews' / (identifier + '.json')
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved['id'] != identifier or digest(saved['report']) != saved['report_sha256']:
                raise ValueError('Project review result identity changed')
            self._accept_review(pending, saved['report'])
            return
        # A shallow role fork shares only services, not mutable request fields.
        client = self.runtime.llm_client.fork_context(self.context, role='GoalFeedback')
        context = client.context
        context['advisory_stop'] = self._review_stop
        snapshot = deepcopy(pending['snapshot'])
        def operation():
            report = review(client, snapshot, context)
            save_json(path, {'id': identifier, 'report': report, 'report_sha256': digest(report)})
            return identifier, report
        self._review_future = self._review_pool.submit(operation)

    def _accept_review(self, row, report, terminal=False):
        row.update(status='completed', report=deepcopy(report))
        relevant = (not terminal and self.board.get('stage') != 'closed')
        delivered = False
        if requires_decision(report) and relevant:
            visible = {f['id']: f['value'] for f in row['snapshot'].get('facts', [])}
            measured = row['snapshot'].get('measured_evidence') or {}
            if measured:
                visible[measured['id']] = {k: v for k, v in measured.items() if k != 'id'}
            current_milestones = {'milestone_' + digest(m)[:24]
                                  for m in self.board.get('plan', {}).get('milestones', [])}
            concerns = []
            for concern in report['concerns']:
                targets = {i for i in concern['evidence_ids'] if i.startswith('milestone_')}
                # Only an explicit removal is decisive. A growing version or a
                # different candidate leaves applicability for TodoPlan to judge.
                if targets and targets.isdisjoint(current_milestones):
                    continue
                concerns.append(concern)
            row['withdrawn_concerns'] = len(report['concerns']) - len(concerns)
            referenced = {i: visible.get(i) for c in concerns for i in c['evidence_ids']}
            signature = digest({'concerns': concerns, 'evidence': referenced})
            # Same facts/concern do not manufacture another pending obligation.
            if concerns and signature not in self.board['review_issues']:
                self.board['review_issues'][signature] = {'id': signature, 'report': {**deepcopy(report), 'concerns': deepcopy(concerns)},
                    'snapshot': {k: row['snapshot'][k] for k in ('plan_version', 'state_version')},
                    'source': row['source'], 'disposition': None}
                delivered = True
        self.emit('GoalFeedbackUnavailable' if report.get('status') == 'unavailable' else 'GoalFeedbackRecorded',
                  {'review_id': row['id'], 'trigger': row['snapshot']['trigger'],
                   'delivered': delivered, **report})
        self.checkpoint('project_review_recorded')

    def close_reviews(self):
        self._review_stop.set()
        try:
            self.service_reviews(terminal=True)
            for row in self.board['review_records'].values():
                if row['status'] == 'pending' and self.board.get('stage') == 'closed':
                    row['status'] = 'cancelled_before_send'
        finally:
            self._review_pool.shutdown(wait=True, cancel_futures=True)

    def expert_checkpoint_needed(self, identifier, completed_groups):
        if self.board.get('parallel_dag'):
            self.service_readers_during_writer()
        self.service_reviews()
        row = self.board['assignments'].get(identifier, {})
        return (row.get('lifecycle') == 'checkpoint' or bool(self.feedback_view()) or
                (row.get('work_instruction') or {}).get('checkpoint_group') == completed_groups or
                completed_groups - row.get('last_supervised_group', 0) >= FEEDBACK_SCHEDULE['expert_group_interval'])

    def expert_checkpoint(self, packet):
        """Run TodoPlan at a durable work boundary without completing the assignment."""
        self.service_reviews()
        active = self.board.get('active_todo')
        if packet['todo_id'] != active:
            raise ValueError('Expert checkpoint belongs to another assignment')
        row = self.board['assignments'][active]
        path = Path(packet['journal_path'])
        expected = Path(self.context['run_dir']) / 'programs' / (hashlib.sha256(active.encode()).hexdigest()[:24] + '.json')
        if path.resolve() != expected.resolve():
            raise ValueError('Expert checkpoint escaped its journal')
        saved = json.loads(path.read_bytes())
        if hashlib.sha256(path.read_bytes()).hexdigest() != packet['journal_sha256']:
            raise ValueError('Expert checkpoint journal changed before supervision')
        if saved.get('pending') or saved.get('finished'):
            raise ValueError('Expert checkpoint is not a completed active tool boundary')
        instruction = row.get('work_instruction')
        boundary = packet['completed_groups']
        if instruction and instruction['checkpoint_group'] == boundary:
            return deepcopy(instruction)  # committed decision, interrupted before expert applied it
        last = row.get('last_supervised_group', 0)
        due = boundary - last >= FEEDBACK_SCHEDULE['expert_group_interval']
        if not due and not self.feedback_view() and row.get('lifecycle') != 'checkpoint':
            return None
        if row.get('lifecycle') != 'checkpoint':
            row['work_checkpoint'] = checkpoint_view(packet, self.context)
            row['lifecycle'] = 'checkpoint'
            self.emit('ProjectWorkCheckpoint', {'assignment_id': active, **row['work_checkpoint']})
            self.checkpoint('project_work_checkpoint')
        while row['lifecycle'] == 'checkpoint' and self.board['stage'] != 'closed':
            self.decide()
        if self.board['stage'] == 'closed':
            return {'action': 'handoff', 'reason': self.board.get('reason', 'Owner review')}
        self.service_reviews()
        return deepcopy(row['work_instruction'])
