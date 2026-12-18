"""Dependency rules for the milestones owned by TodoPlan."""
from graphlib import CycleError, TopologicalSorter
import re


def completion_basis(result):
    if result.get('lifecycle') != 'returned':
        return None
    if result.get('goal_evidence_met'):
        return result.get('goal_evidence_scope') or 'assignment_evidence'
    if result.get('goal_evidence_scope') == 'authored_answer' and result.get('answer_reported'):
        return 'authored_answer'
    return None


def outcomes(board):
    """Derive milestone progress from committed assignment returns."""
    completed = {}
    active = None
    for assignment_id, row in board['assignments'].items():
        milestone_id = row['contract']['inputs'].get('plan_milestone_id')
        if milestone_id is None:
            continue
        if board.get('active_todo') == assignment_id:
            active = milestone_id
        result = row.get('result') or {}
        basis = completion_basis(result)
        if basis is not None:
            completed[milestone_id] = {'assignment_id': assignment_id, 'revision': result.get('revision'),
                                       'basis': basis}
    return completed, active


def validate_update(plan, previous, completed, active):
    """Validate a replacement before a command can be committed."""
    nodes = {}
    for node in plan['milestones']:
        identifier = node['id']
        if not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_-]{0,47}', identifier) or identifier in nodes:
            raise ValueError('Milestones need unique stable IDs with letters, digits, underscores or hyphens')
        if not node['goal'].strip() or len(set(node['depends_on'])) != len(node['depends_on']):
            raise ValueError(f'Milestone {identifier} needs a goal and distinct dependencies')
        nodes[identifier] = node
    graph = {identifier: node['depends_on'] for identifier, node in nodes.items()}
    for identifier, dependencies in graph.items():
        if set(dependencies) - nodes.keys():
            raise ValueError(f'Milestone {identifier} refers to a dependency outside the plan')
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as error:
        raise ValueError('Milestone dependencies contain a cycle') from error
    previous_nodes = {node['id']: node for node in previous.get('milestones', [])}
    protected = set(completed)
    if active is not None:
        protected.add(active)
    for identifier in protected:
        if identifier not in nodes or nodes[identifier] != previous_nodes[identifier]:
            raise ValueError(f'Replan must preserve active and completed milestones: {identifier}')
    return nodes


def view(plan, completed, active, queued=None):
    milestones = []
    for node in plan.get('milestones', []):
        identifier = node['id']
        missing = [dep for dep in node['depends_on'] if dep not in completed]
        entry = (queued or {}).get(identifier, {})
        status = ('completed' if identifier in completed else 'active' if identifier == active
                  or entry.get('status') == 'running' else 'blocked' if entry.get('status') == 'blocked'
                  else 'waiting' if missing else 'queued' if entry.get('status') == 'queued' else 'ready')
        item = {**node, 'status': status, 'waiting_for': missing}
        if status == 'completed':
            item['result'] = completed[identifier]
        if status == 'blocked' and entry.get('reason'):
            item['blocked_reason'] = entry['reason']
        milestones.append(item)
    return {**plan, 'milestones': milestones}
