"""Recoverable action intent and explicit program inputs, never verification proof."""
import ast
import json
from copy import deepcopy
import re

CONTINUITY_POLICY = {'version': 5, 'recent_decisions': 3, 'prompt_decisions': 1, 'note_chars': 240, 'max_bindings': 4,
                     'work_summary': 'explicit_expert_note_not_evidence', 'summary_chars': 6000}
WORK_NOTE_SCHEMA = {'type':'object', 'additionalProperties':False,
    'required':['question','observations','uncertainties','next_step'], 'properties':{
        'question':{'type':'string','minLength':1,'maxLength':6000},
        'observations':{'type':'array','maxItems':32,'items':{'type':'string','maxLength':6000}},
        'uncertainties':{'type':'array','maxItems':32,'items':{'type':'string','maxLength':6000}},
        'next_step':{'type':'string','minLength':1,'maxLength':6000}}}


def validate_work_note(note):
    from .json_schema import validate_json_schema
    import json
    validate_json_schema(note, WORK_NOTE_SCHEMA)
    props = WORK_NOTE_SCHEMA['properties']
    for key in ('question','next_step'):
        if not note[key].strip() or len(note[key]) > props[key]['maxLength']:
            raise ValueError('Work summary needs bounded nonempty question and next step')
    for key in ('observations','uncertainties'):
        if len(note[key]) > props[key]['maxItems'] or any(
                len(text) > props[key]['items']['maxLength'] for text in note[key]):
            raise ValueError('Work summary list exceeds its bounds')
    if len(json.dumps(note, ensure_ascii=False)) > CONTINUITY_POLICY['summary_chars']:
        raise ValueError('Work summary exceeds its bounded storage contract')


def save_work_note(previous, note, revision, *, source_turn):
    """Persist explicit conclusions/uncertainty, never derive them from reasoning."""
    validate_work_note(note)
    return {**deepcopy(previous), 'work_summary_missing': False, 'work_summary':{'note':deepcopy(note),
        'revision':revision, 'source_turn':source_turn,
        'scope':'Expert-authored working memory; observations are claims to check against receipts, not acceptance or reusable experience.'}}
ROUTING_POLICY = {'version': 1, 'default': 'native',
                  'program_patterns': ['dependent', 'collection', 'filter'],
                  'after_program_failure': 'one_native_diagnostic_decision'}


def program_pattern(source, allowed_tools=()):
    from .code_mode import _JsonToolSyntax
    tree = ast.parse(source)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    host = [n for n in calls if (isinstance(n.func, ast.Name) and n.func.id in {'call', 'parallel'})
            or _JsonToolSyntax.dotted_name(n.func) in allowed_tools]
    if any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree)):
        return 'collection'
    if len(host) > 1 or any(isinstance(n, ast.If) for n in ast.walk(tree)):
        return 'dependent'
    if not host or any(isinstance(n, ast.Subscript) for n in ast.walk(tree)):
        return 'filter'
    return 'single'


def update_continuity(previous, decision, records, revision, failed):
    note = decision.get('work_note') or {}
    if not isinstance(note, dict):
        note = {}
    plan = {key: str(note[key])[:CONTINUITY_POLICY['note_chars']]
            for key in ('hypothesis', 'next_step') if key in note}
    attempt = {'intent': str(decision.get('summary', ''))[:160],
               'action': decision['action'], 'revision_at_decision': revision,
               'outcome': 'tool_or_program_error' if failed else 'executed',
               'performed': [{'tool': r['tool'], 'status': r['result'].get('status'),
                    **{k:r['result'][k] for k in ('path','stage','revision') if k in r['result']}}
                    for r in records[-4:]]}
    return {**deepcopy(previous), 'scope': 'Model-authored intent and historical actions; not current verification evidence.',
            'plan': plan or deepcopy(previous.get('plan', {})),
            'plan_revision': revision if plan else previous.get('plan_revision'),
            'attempts': [*previous.get('attempts', []), attempt][-CONTINUITY_POLICY['recent_decisions']:]}


def materialize_bindings(bindings, gateway):
    """Values resolve via the same scoped/accounted/replayed tool boundary."""
    from .observation_store import READER_TOOL
    if not isinstance(bindings, dict) or len(bindings) > CONTINUITY_POLICY['max_bindings']:
        raise ValueError('Program bindings must be an object with at most four entries')
    result = {}
    for name, spec in bindings.items():
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,31}', name) or not isinstance(spec, dict) or set(spec) - {'reference','pointer'} or 'reference' not in spec:
            raise ValueError('Each binding must name an immutable reference and optional JSON pointer')
        value = gateway.call(READER_TOOL, {**spec, 'format':'value', 'item_limit':128})
        if value.get('status') != 'success' or not value.get('complete'):
            raise ValueError('Binding must select one complete bounded value; use explicit chunk reads for arrays')
        result[name] = value['value']
    return result


def continuity_view(value, store=None):
    # Current candidate.recent_attempts already carries the canonical tool facts.
    # Retain the pending plan and latest intent here, full history in the journal.
    view = {**{k:deepcopy(value[k]) for k in ('plan','plan_revision','work_summary',
                'summary_freshness', 'work_summary_missing', 'maintenance_fallback') if k in value},
            'attempts':[{k:deepcopy(a[k]) for k in ('intent','action','outcome','revision_at_decision') if k in a}
                        for a in value.get('attempts', [])[-CONTINUITY_POLICY['prompt_decisions']:]]}
    # This bounded author note is an active dependency, not optional metadata.
    # Never turn a conditional next step or uncertainty into a misleading prefix.
    return view
