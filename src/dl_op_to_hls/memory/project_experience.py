"""Evidence-derived experience applicability and append-only use feedback."""
import json
import re
from pathlib import Path
from ..core.project_workspace import digest, save_json


def applicability(task):
    contract = task['project_contract']
    return {'files': sorted(contract.get('files', [])),
            'top': contract.get('top') or contract.get('request', {}).get('top'),
            'interface': task.get('interface', {}), 'limits': contract.get('limits', {})}


def problem_terms(value):
    return set(re.findall(r'[a-zA-Z_][a-zA-Z_0-9]{2,}', str(value).casefold()))


def feedback_path(manager, owner):
    identity = {key: owner.get(key) for key in ('namespace', 'user_id', 'project_id')}
    return manager.workspace_root / 'memory' / 'experience_feedback' / (digest(identity) + '.json')


def read_feedback(manager, owner):
    path = feedback_path(manager, owner)
    rows = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    legacy = path.with_name(digest(owner) + '.json')
    if legacy != path and legacy.is_file():
        rows.extend(row for row in json.loads(legacy.read_text(encoding='utf-8')) if row not in rows)
    for report in sorted(path.with_suffix('.reports').glob('*.json')):
        row = json.loads(report.read_text(encoding='utf-8'))
        if row not in rows:
            rows.append(row)
    return rows


def use_feedback(arguments, context):
    """A use report can suppress a lesson, never fabricate corroboration or delete its origin."""
    manager, owner = context['memory_manager'], context['memory_identity']
    owned = manager.repository.list_memory_items(['explained_hls_experience'], namespace='project',
        user_id=owner.get('user_id'), project_id=owner.get('project_id'), include_shared=False)
    if arguments['memory_id'] not in {r['id'] for r in owned
            if r.get('user_id') == owner.get('user_id') and r.get('project_id') == owner.get('project_id')}:
        raise ValueError('Experience use feedback must refer to an owned retrieved memory')
    row = {**arguments, 'source_run_id': context['run_id'], 'evidence_certified': False}
    # Explicit contrary/inapplicable reports conservatively reduce retrieval. They
    # remain attributed reports, not trusted measurements or automatic new lessons.
    directory = feedback_path(manager, owner).with_suffix('.reports')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (digest(row) + '.json')
    if not path.exists():
        save_json(path, row)
    return {'status': 'success', 'retained_origin': True, 'use_report': row}


def eligible_for_problem(value, task, problem, feedback, memory_id):
    conditions = value.get('applicability')
    if conditions and conditions != applicability(task):
        return False, 0
    reports = [r for r in feedback if r['memory_id'] == memory_id]
    # Counterevidence revokes automatic reuse until an explicit new evidence-based
    # lesson is admitted. A later optimistic model report cannot clear it.
    if any(r['outcome'] in {'counterevidence', 'not_applicable'} for r in reports):
        return False, 0
    terms = problem_terms(problem)
    overlap = len(terms & problem_terms(value['explanation'] + ' ' + value['lesson']))
    return not terms or overlap > 0, overlap


def functional_explanations(proof):
    """Only explicit public compiler/interface diagnostics, never a raw mismatch or model guess."""
    for line in str(proof.get('diagnostic_tail', ''))[-3000:].splitlines():
        if re.search(r'\b(?:error|fatal error)\s*:', line, re.I) and re.search(
                r'\b(?:invalid conversion|cannot convert|no matching function|conflicting types|not declared|incompatible|too (?:few|many) arguments)\b', line, re.I):
            yield {'kind': 'functional_tool_diagnosis', 'explanation': line.strip()[:600],
                   'lesson': 'The compiler identified this interface/type incompatibility. Recheck the named declaration and call under the same source interface.',
                   'limitations': 'Explains the compiler failure only; does not establish numerical correctness or a universal repair.',
                   'mechanism_source': 'public_compiler_diagnostic'}


def controlled_sequence(root, revisions, trusted):
    """Explain a multi-step repair of a tool-reported cause, without attributing it to one edit."""
    revisions = list(dict.fromkeys(revisions))[-8:]
    if len(revisions) < 2:
        return None
    pairs = [trusted(root, r, 'csim') for r in revisions]
    if any(not item for item in pairs):
        return None
    left, right = pairs[0][0], pairs[-1][0]
    diagnoses = list(functional_explanations(left))
    if not diagnoses or left.get('passed') is not False or right.get('passed') is not True:
        return None
    from ..core.durable_process import file_hash
    return {'kind': 'explained_repair_sequence',
            'explanation': 'The initial public compiler reported: ' + diagnoses[0]['explanation'] +
                           '. After the recorded revision sequence the same pinned simulation passed.',
            'lesson': 'This sequence resolved the reported compiler/interface failure in this exact project context. Inspect the grouped source changes before reuse.',
            'limitations': 'A group-level repair of an explicit tool diagnosis; individual edits and general numerical causes are not isolated.',
            'sequence': revisions, 'sequence_proofs': [file_hash(item[1]) for item in pairs],
            'interpretation_certified': False}
