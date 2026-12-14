"""Explicit, evidence-preserving import of legacy project experiment history.

This is deliberately restricted to already-stagnant interrupted projects with
at most an unexecuted observation batch. It cannot grant a fresh retry or quota.
The caller freezes code/config, snapshots the attempt, and commits the migration.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from .experiment_memory import new_memory, record_experiment, record_hypothesis, digest
from .trace import stable_hash
from .observation_store import ObservationStore, READER_TOOL
from ..specialists.program_loop import program_contract


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def contract_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def legacy_contract(current):
    """Only these versioned context/feedback policies may change in this migration."""
    value=deepcopy(current)
    if (value['working_set_policy']['version'], value['progress_policy']['version'],
        value['model_context_policy']['version'], value['experiment_policy']['version'],
        value['feedback_policy']['version']) != (3,4,7,1,3):
        raise ValueError('Unsupported experiment migration policy')
    value.pop('experiment_policy');value.pop('feedback_policy')
    value['working_set_policy']['version']=2
    value['progress_policy']['version']=3
    value['model_context_policy']['version']=6
    return value


def validate_pending(journal, store):
    pending=journal.get('pending')
    if pending is None:return []
    decision=pending['decision']
    if (decision.get('action')!='batch_tool_calls' or pending.get('records')
            or decision.get('bindings') or pending.get('active_mode')!='batch'):
        raise ValueError('Unsealed side effects or unsupported pending intent')
    requests=decision.get('requests',[])
    if not requests or any(r.get('tool')!=READER_TOOL for r in requests):
        raise ValueError('Only pending observation reads can be migrated')
    # Full native validation uses the original response during preparation below;
    # each requested handle/pointer is also checked in its original owner scope.
    for row in requests:store.read(**row['arguments'])
    message=pending.get('native_message') or {}
    calls=message.get('tool_calls',[])
    if len(calls)!=len(requests) or len({c['id'] for c in calls})!=len(calls):
        raise ValueError('Pending native batch identity mismatch')
    for call,row in zip(calls,requests):
        if json.loads(call['function']['arguments'])!=row['arguments']:
            raise ValueError('Pending native arguments changed')
    return [c['id'] for c in calls]


def plan_import(run_dir, checkpoint, config, context_tokens=12000):
    run=Path(run_dir)
    state=checkpoint['state']
    if checkpoint.get('state_hash') != stable_hash(state):
        raise ValueError('Checkpoint state hash mismatch')
    if state['status']!='interrupted' or state['task'].get('task_type')!='hls_project':
        raise ValueError('An interrupted project checkpoint is required')
    todo=next(t for t in state['todos'] if t['id']==state['current_todo_id'])
    if todo['assigned_tool']!='project.optimize' or todo['status'] not in {'pending','in_progress'}:
        raise ValueError('Checkpoint is not an interrupted project optimizer')
    journals={p.name:read(p) for p in (run/'programs').glob('*.json')}
    owner=hashlib.sha256(todo['id'].encode()).hexdigest()[:24]+'.json'
    journal=journals[owner]
    if journal.get('finished') or journal.get('yielded') or 'experiments' in journal:
        raise ValueError('Terminal or already-migrated journal')
    events=[json.loads(line) for line in (run/'trace.jsonl').read_text(encoding='utf8').splitlines()]
    prepared=next(e for e in reversed(events) if e['event']=='ToolProgramContextPrepared' and e.get('todo_id')==todo['id'])
    store=ObservationStore({'run_dir':run,'todo_id':todo['id']})
    payload=store.load(prepared['raw_prompt_reference'])
    task=read(run/'normalized_task.json')
    if task!=state['task']:
        raise ValueError('Checkpoint and normalized task differ')
    quota=task['local_execution_budget']
    current=program_contract(payload['goal'],payload['tools'],payload['skill'],task['tool_execution_mode'],
        payload['execution_limits'],quota['max_decisions'],context_tokens,config['action_protocol'],
        config['limit_policy'],config['output_limit_field'])
    old=legacy_contract(current)
    if contract_hash(old)!=journal['fingerprint']:
        raise ValueError('Legacy execution contract cannot be reconstructed exactly')
    if payload['inputs']!=journal['inputs']:
        raise ValueError('Task inputs changed since the last decision')
    pending_ids=validate_pending(journal,store)
    if journal.get('pending'):
        pending=journal['pending'];ref=pending['native_response_ref']
        if sha(ref['path'])!=ref['sha256']:raise ValueError('Native response hash mismatch')
        # Reconstruct only the adapter's declared continuation normalization.
        # Provider bytes, opaque reasoning, IDs and argument strings stay intact.
        response=read(ref['path'])
        body=json.loads(response['body_text'])
        raw=body['choices'][0]['message']
        from ..llm.native_actions import catalog_tools, decode_action, wire_name
        _,wire=catalog_tools(payload['tools'])
        if decode_action(raw,wire,'batch')!=pending['decision']:
            raise ValueError('Pending decision differs from the complete native response')
        message=deepcopy({k:v for k,v in raw.items() if k in ('role','content','tool_calls','reasoning_content')})
        message['role']='assistant'
        if 'reasoning_content' not in message and raw.get('reasoning') is not None:
            message['reasoning_content']=raw['reasoning']
        for call in message['tool_calls']:
            spec=wire[call['function']['name']]
            if spec['name']!=READER_TOOL:
                raise ValueError('Pending wire name is not the authorized observation reader')
            call['function']['name']=wire_name(spec['name'])
        if message!=pending['native_message']:raise ValueError('Pending assistant envelope changed')
    records={};owners={}
    for name,j in journals.items():
        for record in j['records']:
            identity=record['call_id']
            if identity in records:raise ValueError('Duplicate receipt identity across owners')
            records[identity]=record;owners[identity]=name
    memory=new_memory();seen=set();prior_revision=None;latest_turn={};latest_revision={}
    for event in events:
        kind=event['event'];tid=event.get('todo_id')
        if kind=='ToolProgramContextPrepared':
            latest_turn[tid]=event.get('turn')
        elif kind=='LocalProgressAssessed':
            record_hypothesis(memory,event['assessment'],revision=latest_revision.get(tid),todo_id=tid,turn=event.get('turn'))
        elif kind=='ProgramToolFinished':
            identity=event.get('call_id')
            if identity not in records:raise ValueError('Finished tool missing its committed receipt')
            if identity in seen:raise ValueError('Duplicate committed tool event')
            seen.add(identity);record=records[identity]
            if record['tool']!=event['tool']:raise ValueError('Trace/receipt tool identity mismatch')
            value=record['result']
            for path,expected in value.get('artifacts',{}).items():
                if sha(path)!=expected:raise ValueError('Historical validation artifact changed')
            record_experiment(memory,record,todo_id=tid,turn=latest_turn.get(tid),
                revision_before=prior_revision,journal_path=run/'programs'/owners[identity])
            if record['tool'] in {'project.patch','project.check'} and value.get('revision'):
                prior_revision=value['revision'];latest_revision[tid]=prior_revision
    if seen!=set(records):raise ValueError('Journal/Trace receipt coverage mismatch')
    unfinished_reads=[]
    for event in events:
        if event['event']=='ProgramToolStarted' and event['call_id'] not in seen:
            if event['tool'] not in {'project.read',READER_TOOL}:
                raise ValueError('Historical state-changing action has no committed receipt')
            # Old rejected reads remain historical failures, including their
            # charged tool admission. They are never manufactured or replayed.
            unfinished_reads.append({'call_id':event['call_id'],'tool':event['tool']})
    if not memory['handoff']:
        raise ValueError('This migration requires a measured historical stagnation handoff; no fresh retry is granted')
    migrated=deepcopy(journal)
    migrated.update(fingerprint=contract_hash(current),experiments=memory,
        project_identity=contract_hash(journal['inputs']['project']))
    protected={k:v for k,v in migrated.items() if k not in {'fingerprint','experiments','project_identity'}}
    if protected!={k:v for k,v in journal.items() if k!='fingerprint'}:
        raise ValueError('Migration modified protected execution state')
    return {'version':1,'session_id':state['session_id'],'run_id':state['run_id'],
        'source_checkpoint':checkpoint['checkpoint_id'],'owner_todo':todo['id'],
        'journal_name':owner,'old_journal_sha256':sha(run/'programs'/owner),
        'old_fingerprint':journal['fingerprint'],'new_fingerprint':migrated['fingerprint'],
        'old_contract':old,'new_contract':current,'pending_native_ids':pending_ids,
        'receipt_count':len(records),'memory':memory,'migrated_journal':migrated,
        'historical_unfinished_read_calls':unfinished_reads,
        'budget_before':checkpoint['runtime']['run_budget'],
        'limitations':['Historical patch arguments absent from old receipts remain unknown; original native responses and snapshots are preserved.'],
        'automatic_paid_resume_allowed':False}


def apply_import(run_dir, manager, checkpoint, plan, provenance):
    """Compare-and-swap the journal and append a checkpoint; never overwrite history.

    The controller must hold its attempt lock and have a verified full snapshot.
    If interrupted between commits, the same plan can finish the append exactly
    once; a newer checkpoint or a changed journal refuses automatic repair.
    """
    from .project_workspace import save_json
    run=Path(run_dir)
    journal=run/'programs'/plan['journal_name']
    migration_id=digest({'source_checkpoint':checkpoint, 'plan':plan, 'provenance':provenance})
    receipt=run/'experiment_migration.json'
    current=manager.load_active_checkpoint(plan['session_id'])
    annotation={'id':migration_id, 'source_checkpoint':checkpoint['checkpoint_id'], **provenance}
    already=current['state'].get('telemetry',{}).get('experiment_migration')
    expected=deepcopy(checkpoint['state'])
    expected.setdefault('telemetry',{})['experiment_migration']=annotation
    if already:
        if (already!=annotation or current['state']!=expected or current['runtime']!=checkpoint['runtime']
                or current['parent_checkpoint_id']!=checkpoint['checkpoint_id']):
            raise ValueError('Migration checkpoint changed or execution already advanced')
        if read(journal)!=plan['migrated_journal']:
            raise ValueError('Migrated journal changed; do not reset execution')
    else:
        session=manager.get(plan['session_id'])
        if session['status']!='interrupted' or current!=checkpoint:
            raise ValueError('Session/checkpoint changed since migration preparation')
        if receipt.exists():
            if read(receipt)['id']!=migration_id:raise ValueError('Migration identity conflict')
        else:
            save_json(receipt, {'id':migration_id,'phase':'prepared',**annotation})
        if read(journal)!=plan['migrated_journal']:
            if sha(journal)!=plan['old_journal_sha256']:
                raise ValueError('Journal changed since migration preparation')
            save_json(journal,plan['migrated_journal'])
        current=manager.create_checkpoint(plan['session_id'],expected,'experiment_history_migrated',
                                          runtime=checkpoint['runtime'])
    save_json(receipt, {'id':migration_id,'phase':'checkpoint_committed',
        'checkpoint_id':current['checkpoint_id'], 'old_journal_sha256':plan['old_journal_sha256'],
        'migrated_journal_sha256':sha(journal), **annotation})
    return current
