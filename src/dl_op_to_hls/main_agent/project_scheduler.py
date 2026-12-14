"""Dispatch authorized DAG work while the coordinator owns all project state."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
import json

from ..core import project_milestones
from ..core.errors import AgentRuntimeError, build_error
from ..core.process_control import LocalCancellation, check_cancelled
from ..core.project_control import CommandRejected, validate_binding
from ..core.project_inbox import ProjectInbox
from ..core.project_snapshot import ProjectSnapshot
from ..core.project_workspace import digest, save_json
from ..specialists.project_assignment import InvalidMilestone
from ..specialists.result import SpecialistResult
from .todo import TodoItem


class ProjectSchedulerMixin:
    def init_scheduler(self):
        self._reader_jobs = {}
        self._delivered_dag_results = set()
        self._reader_pool = None
        self._reader_cancel = LocalCancellation(self.context.get('cancellation_token'))
        if not self.board.get('parallel_dag'):
            return
        # Save the limit with the plan so recovery admits the same number of workers.
        self.board.setdefault('scheduled_work', {})
        self.board.setdefault('dag_node_epochs', {})
        workers = self.context['scheduler'].policy.max_workers
        self.board.setdefault('dag_parallelism', max(1, workers))

    def close_scheduler(self):
        self._reader_cancel.cancel('Project scheduler stopped')
        if self._reader_pool is not None:
            self._reader_pool.shutdown(wait=True, cancel_futures=True)
            self._reader_pool = None

    def record_scheduler_stop(self):
        if not self.board.get('parallel_dag'):
            return
        entries = self.board['scheduled_work']
        outstanding = {node: row for node, row in entries.items() if row['status'] in {'queued', 'running'}}
        if not outstanding:
            return
        if self.board['stage'] == 'closed':
            from ..core.project_control import blocked_result
            for node, entry in outstanding.items():
                todo_id = entry.get('assignment_id')
                if todo_id:
                    row = self.board['assignments'][todo_id]
                    contract = row['contract']
                    returned = Path(self.context['run_dir']) / 'project_worker_returns' / (todo_id + '.json')
                    if row['lifecycle'] not in {'returned', 'blocked_owner'}:
                        row.update(lifecycle='blocked_owner', result=blocked_result(contract, self.context['run_dir'],
                            contract['inputs']['source_revision'], 'project_closed_with_outstanding_dag_work',
                            {'unmerged_worker_return': str(returned) if returned.is_file() else None}))
                entry.update(status='blocked', reason='Project closed with outstanding work')
                self.emit('ProjectScheduledWorkBlocked', {'node': node, 'reason': entry['reason']})
            handoff = Path(self.context['run_dir']) / 'project_handoff.json'
            if handoff.is_file():
                payload = json.loads(handoff.read_bytes())
                payload['outstanding_dag_work'] = {
                    node: {**entry, 'return': self.board['assignments'].get(entry.get('assignment_id'), {}).get('result')}
                    for node, entry in outstanding.items()
                }
                save_json(handoff, payload)
                self.state.telemetry['project_handoff'] = payload
        self.checkpoint('project_scheduler_stopped')

    def dag_nodes(self):
        return {node['id']: node for node in self.board.get('plan', {}).get('milestones', [])}

    def prepare_schedule(self, choice, command_id, nodes, completed, prepared):
        current = self.board.get('scheduled_work', {})
        running = {key for key, row in current.items() if row['status'] == 'running'}
        previous = self.dag_nodes()
        changed = {key for key, node in previous.items() if nodes.get(key) != node}
        if running and previous != nodes:
            raise CommandRejected('Settle the active DAG executions before changing their communication graph')
        epochs = self.board['dag_node_epochs']
        authorized = {item['milestone_id'] for item in choice.get('assignments', [])}
        if choice['action'] == 'delegate':
            authorized.add(choice['milestone_id'])
        used = {row['contract']['inputs'].get('dag_node_epoch') for row in self.board['assignments'].values()}
        node_epochs = {}
        for key, node in nodes.items():
            same_node = previous.get(key) == node
            reused_inbox = key in authorized and epochs.get(key) in used
            node_epochs[key] = epochs[key] if same_node and not reused_inbox else digest([command_id, key])
        prepared['dag_node_epochs'] = node_epochs
        prepared['cancelled_work'] = sorted(changed & current.keys())
        remaining = {key for key, row in current.items() if row['status'] == 'queued'
                     and key not in changed}
        if choice['action'] == 'delegate' and choice['milestone_id'] in remaining:
            raise CommandRejected('This milestone already has a queued assignment')
        if choice['action'] != 'schedule':
            return
        entries = {}
        for item in choice['assignments']:
            key = item['milestone_id']
            proposal = item['assignment']
            if key not in nodes or key in completed or key in remaining or key in entries:
                raise CommandRejected('Schedule must name distinct unfinished milestones without queued work')
            if nodes[key]['goal'] != proposal['goal']:
                raise CommandRejected('The scheduled assignment must match its milestone goal')
            # Read-only workers operate on immutable snapshots. They can run alongside
            # a writer without switching the active branch or taking its workspace lock.
            if proposal['profile'] == 'readonly' and (
                    proposal['source'] != {'kind': 'working'} or proposal['context']['mode'] != 'new'):
                raise CommandRejected('Schedule a readonly investigation with new context on the working snapshot')
            node_id = digest([command_id, key])
            entries[key] = {'id': node_id, 'command_id': command_id, 'node_sha256': digest(nodes[key]),
                            'proposal': deepcopy(proposal), 'status': 'queued'}
        available = set(completed)
        outstanding = {key: nodes[key]['depends_on'] for key in remaining | entries.keys()}
        while outstanding:
            ready = {key for key, deps in outstanding.items() if set(deps) <= available}
            if not ready:
                raise CommandRejected('Schedule the missing predecessor work or revise the DAG')
            available.update(ready)
            for key in ready:
                del outstanding[key]
        prepared['scheduled_work'] = entries

    def inbox_for(self, todo):
        node = todo.inputs.get('plan_milestone_id')
        if not self.board.get('parallel_dag') or not node:
            return None
        epochs = self.board['dag_node_epochs']
        if epochs.get(node) != todo.inputs.get('dag_node_epoch'):
            raise ValueError('Assignment DAG node identity changed')
        return ProjectInbox(self.context['message_bus'], self.dag_nodes(), epochs, node, todo.id,
                            todo.inputs['source_revision'])

    def deliver_dag_results(self):
        """Replay only committed results. Stable message IDs make delivery idempotent."""
        nodes = self.dag_nodes()
        if not self.board.get('parallel_dag') or not nodes:
            return
        epochs = self.board['dag_node_epochs']
        for last in self.board['results']:
            packet = last['assignment_result']
            source = last.get('milestone_id')
            if source not in nodes or last.get('dag_node_epoch') != epochs[source]:
                continue
            inputs = self.board['assignments'][last['todo']]['contract']['inputs']
            mailbox = ProjectInbox(self.context['message_bus'], nodes, epochs, source, last['todo'],
                                   inputs['source_revision'])
            for recipient, node in nodes.items():
                if source in node['depends_on']:
                    key = (last['todo'], mailbox.address(recipient))
                    if key not in self._delivered_dag_results:
                        mailbox.forward(recipient, packet, last['summary'])
                        self._delivered_dag_results.add(key)

    def _scheduled_todo(self, node_id, entry, completed):
        nodes = self.dag_nodes()
        node = nodes[node_id]
        if entry['node_sha256'] != digest(node) or set(node['depends_on']) - completed.keys():
            raise ValueError('Scheduled node or dependency evidence changed before dispatch')
        if entry['status'] == 'running':
            todo = next((t for t in self.state.todos if t.id == entry['assignment_id']), None)
            if (todo is None or todo.inputs.get('dag_node_epoch') != self.board['dag_node_epochs'][node_id]
                    or todo.dependencies != [completed[key]['assignment_id'] for key in node['depends_on']]):
                raise ValueError('Scheduled execution lost its bound assignment or dependency receipts')
            return todo
        try:
            prepared = self.prepare_delegate(entry['proposal'], entry['id'], milestone_id=node_id,
                dependencies=[completed[key]['assignment_id'] for key in node['depends_on']],
                node_epoch=self.board['dag_node_epochs'][node_id], scheduled=True)
        except (CommandRejected, InvalidMilestone) as error:
            entry.update(status='blocked', reason=str(error))
            self.emit('ProjectScheduledWorkBlocked', {'node': node_id, 'reason': str(error)})
            self.checkpoint('project_scheduled_work_blocked')
            return None
        todo = TodoItem(**prepared['todo'])
        self.runtime.todo_manager.todo_list.items.append(todo)
        self.state.todos = self.runtime.todo_manager.todo_list.items
        self.board['assignments'][todo.id] = {'contract': prepared['contract'], 'lifecycle': 'assigned',
                                             'command_id': entry['command_id']}
        entry.update(status='running', assignment_id=todo.id)
        if entry['proposal']['profile'] != 'readonly':
            from ..core.incidents import record_replacements
            previous = [t for t in self.state.todos if t.id != todo.id and
                        t.inputs.get('plan_milestone_id') == node_id and t.status == 'failed']
            record_replacements(self.state, previous, [todo])
            self.board.update(active_todo=todo.id, accepted_direction=self.direction({'assignment': entry['proposal']}))
        self.emit('ProjectAssignmentAccepted', {'assignment_id': todo.id, 'node': node_id,
                  'assignment_sha256': prepared['contract']['sha256'], 'contract': prepared['contract']})
        self.checkpoint('project_scheduled_assignment_accepted')
        return todo

    def start_reader(self, todo):
        row = self.board['assignments'][todo.id]
        validate_binding(row['contract'], todo.inputs, identifier=todo.id,
                         role=todo.assigned_specialist, goal=todo.description)
        envelope = self.runtime.context_builder.build_for_specialist(self.state, todo, todo.assigned_specialist)
        registry, gate = self.runtime.agent.registry, self.context['permission_gate']
        if (todo.inputs['intent'] != 'investigation'
                or not set(envelope.allowed_tools) <= set(row['contract']['capability']['allowed_tools'])):
            raise ValueError('Readonly DAG worker exceeds its accepted capability')
        evidence_sha = todo.inputs['reader_evidence_sha256']
        path = Path(self.context['run_dir']) / 'project_reader_evidence' / (evidence_sha + '.json')
        proof = json.loads(path.read_bytes())
        if digest(proof) != evidence_sha:
            raise ValueError('Readonly DAG worker evidence changed')
        snapshot = ProjectSnapshot(self.service, todo.inputs['source_revision'], proof)
        context = {**self.context, 'project_workspace': snapshot, 'project_inbox': self.inbox_for(todo),
                   'project_work_state': {'assignments': {todo.id: deepcopy(row)}},
                   'cancellation_token': self._reader_cancel, 'dag_readonly_worker': True,
                   'tool_result_cache': {},
                   'memory_context': deepcopy(self.state.retrieved_memories)}
        context.pop('expert_checkpoint', None)
        context.pop('expert_checkpoint_needed', None)
        context['llm_client'] = self.runtime.llm_client.fork_context(context, role='ToolProgramDecision')
        from ..specialists.codegen_specialist import CodegenSpecialist
        specialist = CodegenSpecialist(context)
        directory = Path(context['run_dir']) / 'project_worker_returns'
        directory.mkdir(exist_ok=True)
        path = directory / (todo.id + '.json')
        fence = row['contract']['sha256']

        def execute():
            if path.exists():
                saved = json.loads(path.read_bytes())
                if saved['assignment_sha256'] != fence or digest(saved['result']) != saved['sha256']:
                    raise ValueError('DAG worker return changed during recovery')
                return SpecialistResult(**saved['result'])
            check_cancelled(self._reader_cancel)
            try:
                result = specialist.handle(envelope, registry, gate)
            except (InterruptedError, KeyboardInterrupt):
                raise
            except (AgentRuntimeError, OSError, ValueError) as error:
                detail = error.error.to_dict() if isinstance(error, AgentRuntimeError) else build_error(
                    'ProjectEvidenceIntegrityError', str(error), recoverable=False, source='DAG readonly worker').to_dict()
                result = SpecialistResult(specialist.name, todo.id, 'failed', 'Readonly work stopped', errors=[detail])
            payload = result.to_dict()
            save_json(path, {'assignment_sha256': fence, 'sha256': digest(payload), 'result': payload})
            return result

        self.runtime.todo_manager.mark_started(todo.id)
        row['lifecycle'] = 'running'
        self.emit('ProjectAssignmentStarted', {'assignment_id': todo.id,
                  'assignment_sha256': fence, 'node': todo.inputs['plan_milestone_id']})
        self.checkpoint('project_scheduled_reader_started')
        if self._reader_pool is None:
            self._reader_pool = ThreadPoolExecutor(max_workers=self.board['dag_parallelism'], thread_name_prefix='dag-reader')
        self._reader_jobs[self._reader_pool.submit(execute)] = (todo, snapshot)

    def collect_readers(self, *, while_writer=False):
        """Commit worker returns only on the coordinator thread, in settled order."""
        for future, (todo, snapshot) in list(self._reader_jobs.items()):
            if not future.done():
                continue
            if while_writer and (future.exception() or future.result().status != 'success'):
                # Let the active writer settle its tool before processing a failed worker.
                continue
            del self._reader_jobs[future]
            result = future.result()
            if (result.todo_id, result.specialist_name) != (todo.id, todo.assigned_specialist):
                raise ValueError('DAG worker returned a different assignment')
            # Readonly notes must never replace the working candidate, report or attestation.
            result.artifacts = [artifact for artifact in result.artifacts if artifact['type'] != 'candidate_dir']
            if result.verification or result.metrics:
                raise ValueError('A readonly DAG worker cannot publish verification or hardware metrics')
            self.runtime.executor.merge_specialist_result(self.state, todo, result)
            if result.status == 'success':
                self.runtime.todo_manager.mark_completed(todo.id, todo.outputs)
            else:
                self.runtime.todo_manager.mark_failed(todo.id, result.errors[0] if result.errors else {'message': result.summary})
            self.commit_assignment_return(todo, {'status': todo.status}, snapshot.accept(), readonly=True)
            if self.board['stage'] == 'closed':
                return

    def ready_scheduled(self, completed):
        inflight = {todo.id for todo, _ in self._reader_jobs.values()}
        nodes = self.dag_nodes()
        ready = [(key, entry) for key, entry in self.board['scheduled_work'].items()
                 if entry['status'] in {'queued', 'running'} and entry.get('assignment_id') not in inflight
                 and set(nodes[key]['depends_on']) <= completed.keys()]
        return sorted(ready, key=lambda pair: pair[1]['status'] != 'running')

    def start_ready_readers(self, ready, completed, capacity):
        started = False
        for key, entry in ready:
            if capacity <= 0:
                break
            if entry['proposal']['profile'] == 'readonly':
                todo = self._scheduled_todo(key, entry, completed)
                if todo is not None:
                    self.start_reader(todo)
                    capacity -= 1
                    started = True
        return started

    def service_readers_during_writer(self):
        """Commit ready read results at a writer boundary or during a durable wait."""
        if (not self.board.get('parallel_dag') or self.board['stage'] != 'schedule'
                or self._reader_cancel.cancelled):
            return False
        self.collect_readers(while_writer=True)
        if self.board['stage'] == 'closed' or any(future.done() for future in self._reader_jobs):
            return False
        completed, _ = project_milestones.outcomes(self.board)
        capacity = self.board['dag_parallelism'] - len(self._reader_jobs) - 1
        return self.start_ready_readers(self.ready_scheduled(completed), completed, capacity)

    def run_scheduled(self):
        """Run dependency-ready work with bounded read concurrency and one source owner."""
        self.deliver_dag_results()
        while self.board['stage'] == 'schedule':
            if self.runtime._interrupt_if_requested(self.state):
                return
            self.collect_readers()
            if self.board['stage'] == 'closed':
                return
            self.service_reviews()
            completed, _ = project_milestones.outcomes(self.board)
            entries = self.board['scheduled_work']
            ready = self.ready_scheduled(completed)
            capacity = self.board['dag_parallelism'] - len(self._reader_jobs)
            active = self.board.get('active_todo')
            selected_writer = next(((key, entry) for key, entry in ready
                if entry['proposal']['profile'] != 'readonly' and (not active or entry.get('assignment_id') == active)), None)
            if not capacity:
                selected_writer = None
            self.start_ready_readers(ready, completed, capacity - bool(selected_writer))
            if selected_writer:
                key, entry = selected_writer
                todo = self._scheduled_todo(key, entry, completed)
                if todo is not None:
                    self.dispatch()
                continue
            if self._reader_jobs:
                wait(self._reader_jobs, timeout=0.5, return_when=FIRST_COMPLETED)
                continue
            if any(row['status'] == 'running' for row in entries.values()):
                raise ValueError('A pending DAG execution has no recoverable ready assignment')
            for key, entry in entries.items():
                if entry['status'] == 'queued':
                    entry.update(status='blocked', reason='Predecessor did not return qualifying evidence')
                    self.emit('ProjectScheduledWorkBlocked', {'node': key, 'reason': entry['reason']})
            self.board['stage'] = 'decide'
            self.checkpoint('project_scheduler_settled')
