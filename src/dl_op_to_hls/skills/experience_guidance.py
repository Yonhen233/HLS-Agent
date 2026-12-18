"""Draft a reviewable, guidance-only Skill from a measured optimization."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..core.project_workspace import digest
from .task_scope import skill_digest


TAG = 'experience_guidance'
VERSION = '1.0.0'
LOWER_IS_BETTER = {'lut', 'ff', 'dsp', 'bram_18k', 'latency_cycles', 'interval_cycles', 'estimated_clock_ns'}


def _document(item, value):
    if value.get('kind') != 'controlled_directive_change' or value.get('stage') != 'csynth':
        return None
    measurements = value.get('observed', {})
    if not any(metric in LOWER_IS_BETTER and after < before for metric, (before, after) in measurements.items()):
        return None
    identity = {key: item.get(key) for key in ('user_id', 'project_id')}
    name = 'hls-experience-' + digest({'owner': identity, 'experience': value})[:24]
    return {
        'name': name, 'version': VERSION, 'status': 'candidate', 'intent': TAG,
        'description': 'A measured HLS directive trade-off for this project and toolchain.',
        'trigger': {'task_type': ['hls_project']}, 'recommended_todos': [],
        'allowed_tools': [], 'allowed_specialists': [], 'failure_policy': {},
        'verification_policy': {}, 'memory_policy': {}, 'tags': [TAG],
        'procedure': [value['explanation'], value['lesson']],
        'verification_guidance': ['Measure the new candidate with the current testbench and synthesis constraints.'],
        'integrity': {'evidence_revision': value['revision'], 'evidence_sha256': value['proof_sha256']},
    }


def draft_experience_skill(manager, registry, memory_id, *, user_id, project_id):
    from ..memory.project_agent import TYPE, verified_experience
    from ..memory.project_experience import read_feedback

    owner = {'namespace': 'project', 'user_id': user_id, 'project_id': project_id}
    items = manager.repository.list_memory_items([TYPE], **owner, include_shared=False)
    item = next((row for row in items if row['id'] == memory_id and row.get('user_id') == user_id
                 and row.get('project_id') == project_id), None)
    if not item:
        raise ValueError('No active optimization experience with this ID in the selected project')
    if any(row['memory_id'] == memory_id and row['outcome'] in {'not_applicable', 'counterevidence'}
           for row in read_feedback(manager, owner)):
        raise ValueError('Project feedback has suppressed this experience')
    # The caller may review a temporary regression or a constraint diagnosis as
    # memory, but only a measured optimization can enter this Skill workflow.
    value = manager._memory_item_value(item)
    document = _document(item, value)
    if not document or not verified_experience(manager, value):
        raise ValueError('A Skill draft requires a verified directive change with a measured improvement')
    path = registry.skills_dir / (document['name'] + '.yaml')
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        stream = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
        temp = Path(stream.name)
        try:
            with stream:
                json.dump(document, stream, indent=2, ensure_ascii=False)
            os.link(temp, path)  # Publish atomically without replacing an existing review.
        except FileExistsError:
            pass
        finally:
            temp.unlink(missing_ok=True)
    existing = json.loads(path.read_text(encoding='utf-8'))
    if {**existing, 'status': 'candidate'} != document:
        raise ValueError('Existing Skill content differs from the verified experience')
    return {'path': str(path), 'name': document['name'], 'version': VERSION, 'status': existing['status']}


def approved_guidance(item, value, registry, releases):
    document = _document(item, value)
    if not document:
        return None
    release = releases.get('skill:' + document['name']) or {}
    if release.get('selected_version') != VERSION:
        return None
    try:
        skill = registry.get(document['name'], VERSION)
    except KeyError:
        return None
    expected = type(skill).from_dict({**document, 'status': 'approved'}, source=skill.source)
    sha256 = skill_digest(skill)
    if skill != expected or release.get('selected_config', {}).get('guidance_sha256') != sha256:
        return None
    return {'name': skill.name, 'version': skill.version, 'sha256': sha256, 'procedure': skill.procedure,
            'verification_guidance': skill.verification_guidance}
