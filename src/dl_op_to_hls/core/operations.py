"""Durable control operations: preserve received replies before model-independent validation."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import json

from .project_workspace import save_json, digest

_sink = ContextVar('operation_response_sink', default=None)
_validated = ContextVar('operation_validation_sink', default=None)
_repair = ContextVar('operation_repair_sink', default=None)
STATES = ('prepared', 'submitted', 'response_saved', 'validated', 'committed',
          'executing', 'completed', 'unknown', 'failed', 'proposal_rejected')


def transition(path, record, state, **facts):
    if state not in STATES:
        raise ValueError('Unknown operation state')
    value = {**deepcopy(record), **facts, 'status': state,
             'transitions': [*record.get('transitions', []), state]}
    save_json(path, value)
    record.clear()
    record.update(value)


@contextmanager
def capture_response(path, record, schema):
    def save(text, title):
        if title != schema['title']:
            return  # Format repair is a separate paid HTTP operation, not the original intent.
        transition(path, record, 'response_saved', raw_reply=text, raw_reply_hash=digest(text))
    def repaired(text, title, protection):
        if title == schema['title']:
            transition(path, record, 'response_saved', repair_reply=text, repair_reply_hash=digest(text),
                       repair_protection={k: protection[k] for k in ('protected_control_fields', 'protected_decision_fields', 'parse_state')})
    repair_token = _repair.set(repaired)
    token = _sink.set(save)
    validation_token = _validated.set(lambda reply, title: transition(path, record, 'validated',
        reply=reply, reply_hash=digest(reply), canonicalization={'codec': 1, 'raw_sha256': record.get('raw_reply_hash'), 'canonical_sha256': digest(reply)}) if title == schema['title'] else None)
    try:
        yield
    finally:
        _repair.reset(repair_token)
        _sink.reset(token)
        _validated.reset(validation_token)


def response_saved(text, title):
    sink = _sink.get()
    if sink:
        sink(text, title)


def repair_response_saved(text, title, protection):
    sink = _repair.get()
    if sink:
        sink(text, title, protection)


def reply_validated(reply, title):
    sink = _validated.get()
    if sink:
        sink(reply, title)


def recover_reply(saved, schema):
    """Only a complete original response may be recovered without new inference."""
    from .json_schema import validate_json_schema
    from ..llm.decision_codec import parse_object, normalize_payload
    if digest(saved.get('raw_reply')) != saved.get('raw_reply_hash'):
        raise ValueError('Saved control response identity differs')
    if 'repair_reply' in saved:
        if digest(saved['repair_reply']) != saved.get('repair_reply_hash'):
            raise ValueError('Saved repaired response identity differs')
        from ..llm.structured_recovery import validate_repair, repair_input
        # Recompute protection from the retained original, not the saved projection.
        try:
            parsed = normalize_payload(parse_object(saved['raw_reply']), schema)
        except ValueError:
            parsed = None
        protection = repair_input(saved['raw_reply'], parsed, schema, 'local recovery', '')
        try:
            reply = normalize_payload(parse_object(saved['repair_reply']), schema)
            validate_repair(protection['protected_control_fields'], reply, protection['protected_decision_fields'])
        except ValueError as error:
            if schema.get('title') == 'TodoPlanDecision':
                from ..llm.decision_codec import ProposalValidationError
                raise ProposalValidationError(str(error), {'unparsed_response': saved['repair_reply']}) from error
            raise
    else:
        try:
            reply = normalize_payload(parse_object(saved['raw_reply']), schema)
        except ValueError as error:
            if schema.get('title') == 'TodoPlanDecision':
                from ..llm.decision_codec import ProposalValidationError
                raise ProposalValidationError(str(error), {'unparsed_response': saved['raw_reply']}) from error
            raise
    try:
        validate_json_schema(reply, schema)
    except ValueError as error:
        if schema.get('title') == 'TodoPlanDecision':
            from ..llm.decision_codec import ProposalValidationError
            raise ProposalValidationError(str(error), reply) from error
        raise
    return reply


def native_operation_exists(context, operation_id):
    from pathlib import Path
    return (Path(context['run_dir']) / 'native_operations' / (digest(operation_id) + '.json')).exists()


def decide_action(client, context, *, operation_id, authority=None, **request):
    """Recover the same complete native response after a crash before journal commit."""
    from pathlib import Path
    from ..llm.native_actions import catalog_tools, decode_packet, rejection_error, ActionProtocolError
    from .json_schema import SchemaValidationError
    from .errors import AgentRuntimeError, AgentError
    from .project_decision import UnsettledDecision
    path = Path(context['run_dir']) / 'native_operations' / (digest(operation_id) + '.json')
    path.parent.mkdir(exist_ok=True)
    identity = digest(request)
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        if authority is not None and saved.get('authority') != authority:
            raise UnsettledDecision('Native operation authority changed during recovery')
        if authority is not None and saved.get('request_snapshot'):
            source = path.parent.parent / 'native_request_inputs' / path.name
            # Resume the original envelope, including original budget metadata,
            # after a concurrent read-only review finishes. No new model intent.
            original = json.loads(source.read_text(encoding='utf-8'))
            if digest(original) != saved['request'] or saved['request_snapshot'] != source.name:
                raise ValueError('Native request snapshot integrity changed')
            for key in ('system_prompt', 'catalog', 'groups', 'mode', 'max_context_tokens', 'seen_call_ids'):
                if original.get(key) != request.get(key):
                    raise UnsettledDecision('Native operation control envelope changed during recovery')
            request = original
        elif saved.get('request') != identity:
            raise UnsettledDecision('Native operation request changed during recovery')
        if saved.get('status') in {'validated', 'committed', 'executing', 'completed'} and digest(saved.get('reply')) == saved.get('reply_hash'):
            return saved['reply']
        if saved.get('status') == 'failed' and digest(saved.get('error')) == saved.get('error_hash'):
            raise AgentRuntimeError(AgentError(**saved['error']))
        if saved.get('status') == 'response_saved' and digest(saved.get('raw_reply')) == saved.get('raw_reply_hash'):
            packet = json.loads(saved['raw_reply'])
            message = packet['message']
            _, mapping = catalog_tools(request['catalog'], assignment_return=bool(context.get('project_coordination')))
            try:
                reply = decode_packet(packet, mapping, request['mode'], request.get('seen_call_ids', ()))
            except (ActionProtocolError, SchemaValidationError) as error:
                refusal = rejection_error(error, message, packet.get('response_ref'), request.get('seen_call_ids', ()))
                transition(path, saved, 'failed', error=refusal.to_dict(), error_hash=digest(refusal.to_dict()))
                raise AgentRuntimeError(refusal) from error
            reply['_native']['operation_id'] = operation_id
            transition(path, saved, 'validated', reply=reply, reply_hash=digest(reply))
            transition(path, saved, 'committed')
            return reply
        raise UnsettledDecision('Native request effect is unknown; do not send it again')
    saved = {'request': identity, 'operation_id': operation_id, 'transitions': ['prepared']}
    if authority is not None:
        source = path.parent.parent / 'native_request_inputs' / path.name
        saved.update(authority=deepcopy(authority), request_snapshot=source.name)
    try:
        with path.open('x', encoding='utf-8') as output:
            json.dump({**saved, 'status': 'prepared'}, output)
    except FileExistsError as error:
        raise UnsettledDecision('Another controller claimed this native operation; do not resubmit') from error
    if authority is not None:
        source.parent.mkdir(exist_ok=True)
        if source.exists():
            raise ValueError('Native input already exists without its original operation')
        save_json(source, request)
    transition(path, saved, 'submitted')
    try:
        with capture_response(path, saved, {'title': 'ToolProgramDecision'}):
            reply = client.complete_action(**request)
    except AgentRuntimeError as error:
        if (saved.get('status') == 'response_saved' or
                (error.error.error_type in {'BudgetScopeExceededError', 'BudgetExceededError'}
                 and (error.error.details or {}).get('admission_only') is True)):
            transition(path, saved, 'failed', error=error.error.to_dict(), error_hash=digest(error.error.to_dict()))
        raise
    reply['_native']['operation_id'] = operation_id
    transition(path, saved, 'validated', reply=reply, reply_hash=digest(reply))
    transition(path, saved, 'committed')
    return reply


def record_effect_state(context, operation_id, state, *, journal_path, records=()):
    """Link durable model intent to the authoritative per-call tool receipts."""
    if not operation_id:
        return
    from pathlib import Path
    path = Path(context['run_dir']) / 'native_operations' / (digest(operation_id) + '.json')
    record = json.loads(path.read_text(encoding='utf-8'))
    if record.get('status') == 'completed' and state == 'executing':
        return  # Pending journal recovery uses existing receipts, never a new intent.
    transition(path, record, state, effect_journal=str(journal_path),
               effect_receipts=[{'call_id': r['call_id'], 'sha256': digest(r)} for r in records])
