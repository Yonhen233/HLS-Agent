"""Small synthetic artifact tasks for production tool-loop mechanism evaluation.

These are file/JSON workloads with real model decisions, not FPGA/HLS success scores.
Fixtures and evaluators are fixed before either arm executes.
"""
from copy import deepcopy
import hashlib
import json
import random
from pathlib import Path

from ..core.tool_registry import ToolRegistry, ToolSpec
from ..core.observation_store import register_observation_tools
from ..core.project_workspace import save_json

KINDS = ('lookup_control', 'dependent_lineage', 'report_filter', 'conditional_checks')
SEEDS = (17, 41)
BUDGET = {'max_total_tokens':48000, 'max_llm_calls':12, 'max_tool_calls':40,
          'local_decisions':12, 'local_tools':24, 'input_estimate_cap':6000}
GATE = {'min_median_request_reduction':.20, 'min_median_token_reduction':.20,
        'all_favorable_arms_pass':True, 'control_both_pass':True,
        'control_no_programs_or_extra_requests':True}

DATA_SCHEMAS = {
    'lookup_control': {'type':'object','properties':{'part':{'type':'string'},'clock_ns':{'type':'number'},'version':{'type':'string'}}},
    'dependent_lineage': {'type':'object','properties':{'next':{'type':['string','null']},'value':{'type':'integer'}}},
    'report_filter': {'type':'array','items':{'type':'object','properties':{'id':{'type':'string'},'passed':{'type':'boolean'},
        'latency':{'type':'integer'},'dsp':{'type':'integer'},'log':{'type':'string'}}}},
    'conditional_checks': {'type':['array','object'],
        'items':{'type':'object','properties':{'id':{'type':'string'},'functional':{'type':'string'}}},
        'properties':{'passed':{'type':'boolean'},'synthesis':{'type':['string','null']},'interval':{'type':'integer'},'dsp':{'type':'integer'}}},
}


def fixture(kind, seed):
    rng=random.Random(seed); documents={}; inputs={}
    if kind == 'lookup_control':
        documents['device']={'part':'xc7a200tffv1156-1','clock_ns':10,'version':'2022.2'}
        inputs={'artifact':'device'}
        goal='Fetch metadata from inputs.artifact with exactly part and clock_ns using field projection. The verified read result is the final output; no separate submission is needed. This is a single lookup.'
        answer={'part':documents['device']['part'],'clock_ns':10}
    elif kind == 'dependent_lineage':
        ids=[f'node_{rng.randrange(10000,99999)}' for _ in range(5)]
        values=[rng.randrange(1,100) for _ in ids]
        for i,key in enumerate(ids):
            documents[key]={'next':ids[i+1] if i+1<len(ids) else None,'value':values[i]}
        inputs={'start':ids[0],'max_hops':5}
        goal='Follow next from inputs.start until null (at most inputs.max_hops reads). Submit answer {terminal: last artifact ID, total: sum of value along the entire chain}. IDs are only discovered from the preceding artifact.'
        answer={'terminal':ids[-1],'total':sum(values)}
    elif kind == 'report_filter':
        ids=[]; total=0; selected=[]
        for shard in range(4):
            key=f'report_{shard}';ids.append(key);rows=[]
            for i in range(20):
                row={'id':f'c{shard}_{i:02}', 'passed':rng.choice([True,True,False]),
                     'latency':rng.randrange(10,81),'dsp':rng.randrange(1,33),'log':'diagnostic padding '*8}
                rows.append(row)
                if row['passed'] and row['latency']<=50 and row['dsp']<=20:
                    selected.append(row['id']);total+=row['latency']
            documents[key]=rows
        inputs={'reports':ids,'max_latency':50,'max_dsp':20}
        goal='Read inputs.reports in their given order. Select rows where passed is true, latency <= max_latency and dsp <= max_dsp. Submit {ids: selected IDs in original report/row order, latency_sum: sum of selected latency}. Logs are irrelevant. artifact.read fields can omit them.'
        answer={'ids':selected,'latency_sum':total}
    elif kind == 'conditional_checks':
        candidates=[];qualified=[];total=0
        for i in range(7):
            cid=f'candidate_{i}';sim=f'sim_{rng.randrange(10000,99999)}';syn=f'syn_{rng.randrange(10000,99999)}'
            passed=i%3!=1;ii=rng.choice([1,1,2]);dsp=rng.randrange(5,30)
            candidates.append({'id':cid,'functional':sim})
            documents[sim]={'passed':passed,'synthesis':syn if passed else None}
            if passed:documents[syn]={'interval':ii,'dsp':dsp}
            if passed and ii<=1 and dsp<=20:qualified.append(cid);total+=dsp
        documents['candidates']=candidates
        inputs={'artifact':'candidates'}
        goal='Read inputs.artifact. For each candidate read its functional artifact; only if passed, follow its synthesis reference. Select candidates with interval <= 1 and dsp <= 20. Submit {ids: qualified candidate IDs in original order, dsp_sum: sum of their dsp}. These are synthetic recorded reports, not live HLS jobs.'
        answer={'ids':qualified,'dsp_sum':total}
    else:
        raise ValueError('Unknown scenario')
    if kind!='lookup_control':
        goal+=' Submit using answer.submit; emit/finish/summary do not submit the answer.'
    return {'kind':kind,'seed':seed,'goal':goal,'inputs':inputs,'documents':documents,'answer':answer}


def registry_for(data, directory, run_dir):
    registry=ToolRegistry(); directory=Path(directory);run_dir=Path(run_dir)
    (run_dir/'read_receipts').mkdir(parents=True,exist_ok=True)
    def read(arguments,context):
        key=arguments['id']
        if key not in data['documents']:raise ValueError('Artifact ID is outside this fixture')
        path=directory/(key+'.json');raw=path.read_bytes();value=json.loads(raw)
        fields=arguments.get('fields')
        if fields:
            if len(fields)>16:raise ValueError('Too many projection fields')
            def project(row):return {k:deepcopy(row[k]) for k in fields if k in row}
            value=[project(r) for r in value] if isinstance(value,list) else project(value)
        result={'status':'success','id':key,'data':value,'sha256':hashlib.sha256(raw).hexdigest()}
        save_json(run_dir/'read_receipts'/(key+'.json'),result)
        return result
    def submit(arguments,context):
        save_json(run_dir/'submission.json',arguments['answer'])
        return {'status':'success','submitted':True}
    registry.register(ToolSpec('artifact.read','Read an authorized artifact ID. Optional fields selects exact object keys (or keys of every array row); projection is equally available to all execution modes.',
        {'type':'object','required':['id'],'additionalProperties':False,
         'properties':{'id':{'type':'string'},'fields':{'type':'array','items':{'type':'string'}}}},
        {'type':'object','properties':{'status':{'type':'string','enum':['success']},'data':DATA_SCHEMAS[data['kind']],'sha256':{'type':'string'}}},
        'read',read,parallel_safe=True,idempotent=True))
    registry.register(ToolSpec('answer.submit','Submit the requested final answer object. Submission alone is not proof of correctness.',
        {'type':'object','required':['answer'],'properties':{'answer':{'type':'object'}},'additionalProperties':False},
        {'type':'object','properties':{'status':{'type':'string'},'submitted':{'type':'boolean'}}},'write',submit,idempotent=True))
    register_observation_tools(registry)
    return registry


def proof(data, run_dir):
    path=Path(run_dir)/('read_receipts/device.json' if data['kind']=='lookup_control' else 'submission.json')
    actual=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    if data['kind']=='lookup_control' and actual:actual=actual['data']
    reason = ('Verified output matches the exact evaluator.' if actual==data['answer'] else
              'No output submitted. Call answer.submit with the computed answer; finish and emit do not submit it.' if not path.exists() and data['kind']!='lookup_control' else
              'Required metadata absent or mismatched: read inputs.artifact projecting part and clock_ns.' if data['kind']=='lookup_control' else
              'Submitted output does not match. Recompute from the task artifacts; no partial credit.')
    return {'passed':actual==data['answer'],'reason':reason,
            'revision':hashlib.sha256(json.dumps(data['documents'],sort_keys=True).encode()).hexdigest()}
