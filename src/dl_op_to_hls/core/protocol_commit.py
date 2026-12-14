"""Deterministic materialization of accepted commands and auxiliary delivery."""
from copy import deepcopy
import json
from pathlib import Path

from .project_workspace import digest, save_json
from .incidents import record_replacements
from .project_contracts import FEEDBACK_SCHEDULE
from ..memory import project_agent as memory


class ProjectCommitMixin:
    def install_command(self, record):
        from ..main_agent.todo import TodoItem
        payload = record['payload']
        if payload['version'] <= self.board['state_version']:
            return
        if payload['expected_version'] != self.board['state_version']:
            raise ValueError('Accepted command has a stale expected state version')
        if payload['revision'] != self.service.revision():
            raise ValueError('Uninstalled command source revision changed')
        choice, prepared = payload['choice'], payload['prepared']
        action, command_id = choice['action'], payload['id']
        if 'dag_node_epochs' in prepared:
            self.board['dag_node_epochs'] = deepcopy(prepared['dag_node_epochs'])
        if 'plan_update' in choice:
            if self.board.get('plan') != choice['plan_update']:
                self.board['plan_version'] = self.board.get('plan_version', 0) + 1
                self.emit('ProjectPlanRevised', {'command_id': command_id, 'revision': payload['revision'],
                                                'plan_version': self.board['plan_version']})
            self.board['plan'] = deepcopy(choice['plan_update'])
            for node_id in prepared.get('cancelled_work', []):
                entry = self.board['scheduled_work'].pop(node_id)
                self.emit('ProjectScheduledWorkCancelled', {'node': node_id, 'schedule_id': entry['id']})
            milestones = choice['plan_update']['milestones']
            self.state.plan = [node['goal'] for node in milestones] if self.board.get('milestone_dag') else list(milestones)
        assignment = None
        if action == 'delegate':
            todo = TodoItem(**prepared['todo'])
            assignment = todo.id
            existing = next((t for t in self.runtime.todo_manager.todo_list.items if t.id == todo.id), None)
            if existing and existing.to_dict() != todo.to_dict():
                raise ValueError('Uncheckpointed Todo differs from accepted command')
            if not existing:
                self.runtime.todo_manager.todo_list.items.append(todo)
            self.state.todos = self.runtime.todo_manager.todo_list.items
            record_replacements(self.state, [t for t in self.state.todos if t.id != todo.id], [todo])
            self.board['assignments'][todo.id] = {'contract': deepcopy(prepared['contract']),
                'lifecycle': 'assigned', 'command_id': command_id}
            self.board.setdefault('read_queue', []).extend(deepcopy(choice.get('background_reads', [])))
            self.board.update(active_todo=todo.id, stage='dispatch', accepted_direction=self.direction(choice))
            self.emit('ProjectAssignmentAccepted', {'assignment_id': todo.id,
                'assignment_sha256': prepared['contract']['sha256'], 'contract': prepared['contract']})
        elif action == 'schedule':
            self.board.setdefault('scheduled_work', {}).update(deepcopy(prepared['scheduled_work']))
            self.board['stage'] = 'schedule'
            self.emit('ProjectDAGWorkScheduled', {'command_id': command_id,
                      'nodes': list(prepared['scheduled_work']), 'max_workers': self.board['dag_parallelism']})
        elif action == 'read':
            self.board['query_result'] = prepared['query_result']
        elif action in {'continue_work', 'return_work'}:
            assignment = self.board['active_todo']
            row = self.board['assignments'][assignment]
            row['work_instruction'] = {'command_id': command_id, 'action': action,
                'reason': choice['reason'], 'focus': choice.get('focus'),
                'assignment_id': assignment, 'assignment_sha256': row['contract']['sha256'],
                'checkpoint_group': row['work_checkpoint']['completed_groups'],
                'revision': payload['revision'], 'version': payload['version']}
            row['last_supervised_group'] = row['work_checkpoint']['completed_groups']
            row['lifecycle'] = 'running' if action == 'continue_work' else 'return_requested'
        self.board.setdefault('read_results', []).extend(prepared.get('reads', []))
        if 'work_state' in choice:
            self.board['planner_work_state'] = {**self.board.get('planner_work_state', {}),
                                               **deepcopy(choice['work_state'])}
            field_basis = self.board.setdefault('planner_summary_fields', {})
            for key in choice['work_state']:
                field_basis[key] = {'covered_version': payload['expected_version'], 'revision': payload['revision']}
            self.board['planner_summary_basis'] = {'covered_version': payload['expected_version'],
                'revision': payload['revision'], 'fields': deepcopy(field_basis), 'interpretation_certified': False}
        self.board['commands'].append({'id': command_id, 'choice_sha256': digest(choice),
            'action': action, 'choice': deepcopy(choice), 'status': 'accepted',
            'version': payload['version'], 'revision': payload['revision'],
            'assignment_id': assignment, 'read_receipt': prepared.get('query_result'),
            **({'milestone_id': choice['milestone_id']} if 'milestone_id' in choice else {})})
        for index, item in enumerate(choice.get('memory_feedback', [])):
            self.board.setdefault('memory_outbox', {})[command_id + '_' + str(index)] = deepcopy(item)
        self.board.pop('pending_decision', None)
        self.board.pop('command_feedback', None)
        self.board.update(state_version=payload['version'], reason=choice['reason'], last_decision=choice)
        if action in {'delegate', 'schedule', 'continue_work', 'return_work'}:
            count = self.board.get('substantive_decisions', 0) + 1
            self.board['substantive_decisions'] = count
            if count == 1:
                self.board['review_due'] = 'initial_plan'
            elif choice.get('strategy_change'):
                self.board['review_due'] = 'direction_change'
            elif count % FEEDBACK_SCHEDULE['decision_interval'] == 0:
                self.board['review_due'] = 'decision_interval'
        if choice.get('request_project_review') and action not in {'finish', 'handoff'}:
            self.board['review_due'] = 'planner_requested'
        if choice.get('feedback_response'):
            for identifier in prepared.get('feedback_issue_ids', []):
                self.board['review_issues'][identifier]['disposition'] = {
                    'command_id': command_id, 'reason': choice['feedback_response']['reason'],
                    'version': payload['version']}
        self.state.llm_decisions.append({'phase': 'todo_plan_decision', **choice})
        self.emit('TodoPlanDecided', {'round': self.board['round'], 'command_id': command_id, **choice})
        # All authority and the outbox are now checkpointed together; no specialist
        # runs until this returns. Unknown job effects remain in their own journals.
        self.checkpoint('project_command_accepted')
        self.command_log.effect(record, 'installed')
        if 'dag_node_epochs' in prepared:
            self.deliver_dag_results()
        self.complete_terminal_command(record)

    def complete_terminal_command(self, record):
        choice = record['payload']['choice']
        if record['status'] == 'completed' or choice['action'] not in {'finish', 'handoff'}:
            return
        if choice['action'] == 'finish':
            if not self.verified(self.service.accept()) or choice['revision'] != self.service.revision():
                raise ValueError('Accepted finish evidence changed before publication')
            self.publish_candidate(accepted=True)
            self.board['stage'] = 'closed'
            self.checkpoint('project_finished')
        else:
            self.handoff(choice['reason'])
        self.command_log.effect(record, 'completed')

    def drain_memory_outbox(self):
        folder = Path(self.context['run_dir']) / 'memory_outbox'
        folder.mkdir(exist_ok=True)
        for identifier, item in self.board.get('memory_outbox', {}).items():
            if item['outcome'] in {'not_applicable', 'counterevidence'}:
                self.state.retrieved_memories = [r for r in self.state.retrieved_memories if r['id'] != item['memory_id']]
                self.context['memory_context'] = list(self.state.retrieved_memories)
            path = folder / (identifier + '.json')
            if path.exists():
                saved = json.loads(path.read_text(encoding='utf-8'))
                if saved.get('arguments_sha256') != digest(item):
                    raise ValueError('Memory outbox identity changed')
                # Submitted without receipt is unknown, never a fresh duplicate.
                continue
            saved = {'arguments': item, 'arguments_sha256': digest(item), 'status': 'submitted'}
            save_json(path, saved)
            try:
                result = memory.invoke(self.context, self.runtime.agent.registry, 'memory.feedback_explained', item)
            except Exception as error:
                saved.update(status='unknown', error_type=type(error).__name__)
                self.emit('MemoryDeliveryDeferred', {'id': identifier, 'status': 'unknown', 'error_type': type(error).__name__})
            else:
                saved.update(status='completed', result=result, result_sha256=digest(result))
                self.board.pop('recall', None)
            save_json(path, saved)
            if item['outcome'] in {'not_applicable', 'counterevidence'}:
                self.state.retrieved_memories = [r for r in self.state.retrieved_memories if r['id'] != item['memory_id']]
                self.context['memory_context'] = list(self.state.retrieved_memories)

    def aux_memory(self, phase, operation):
        try:
            return operation()
        except Exception as error:
            self.board.setdefault('memory_service_events', []).append({'phase': phase, 'error_type': type(error).__name__})
            self.emit('MemoryServiceUnavailable', {'phase': phase, 'error_type': type(error).__name__})
            return None
