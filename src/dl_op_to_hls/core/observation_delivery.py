"""Bounded model delivery of explicit reads, separate from full program values.

Navigation always points into the original immutable source. A projected read
never claims that its omitted payload was delivered completely.
"""
from copy import deepcopy
import json
from .observation_bounds import ObservationBoundsError


DELIVERY_POLICY = {'version': 3, 'max_bytes': 3072, 'inline_leaf_bytes': 192,
                   'text_chars': 512, 'max_entries': 128}


def _encode(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode('utf-8')


def _pointer(parent,key):
    return parent+'/'+str(key).replace('~','~0').replace('/','~1')


def _bounded(value, max_bytes=3072):
    if len(_encode(value)) > max_bytes:
        raise ValueError('Observation inspection identity exceeds model delivery capacity')
    return value


def inspect_value(value,base,*,offset=0,item_limit=64,fields=None,source_offset=0,source_next=None,source_total=None,max_bytes=None):
    """Deliver an exact small value or an honest, navigable bounded directory."""
    max_bytes = max_bytes or min(32768, max(1024, base.get('delivery_budget_bytes', 3072)))
    if type(offset) is not int or offset<0 or type(item_limit) is not int or not 1<=item_limit<=128:
        raise ValueError('Invalid inspection bounds')
    if fields is not None and (not isinstance(fields,list) or len(fields)>32 or any(not isinstance(f,str) for f in fields)):
        raise ValueError('Invalid inspection fields')
    locator={k:deepcopy(base[k]) for k in ('reference','pointer')}
    out={'status':'success',**locator,'kind':'inspection','complete':False,'untrusted_observation':True,
         'delivery_budget_bytes': max_bytes}
    if isinstance(value,str):
        if offset>len(value):
            raise ObservationBoundsError('Inspection text offset exceeds source', **locator,
                requested=offset, total=len(value), unit='text_character')
        end=min(len(value),offset+DELIVERY_POLICY['text_chars'])
        out.update(kind='text_page',format='text',text=value[offset:end],offset=offset,total_chars=len(value),
                   complete=offset==0 and end==len(value),next_offset=end if end<len(value) else None)
        if end<len(value):out['next_read']={**locator,'format':'preview','offset':end,'limit':DELIVERY_POLICY['text_chars']}
        return _bounded(out, max_bytes)
    is_array=isinstance(value,list)
    if isinstance(value,dict):
        items=[(k,v) for k,v in value.items() if fields is None or k in fields]
        kind='object'
    elif is_array:
        items=list(enumerate(value,source_offset));kind='array'
        if fields is not None:
            if any(not isinstance(v,dict) for _,v in items):raise ValueError('Field projection requires objects')
            items=[(k,{f:v[f] for f in fields if f in v}) for k,v in items]
    else:
        if offset:
            raise ObservationBoundsError('Scalar inspection has no offset', **locator,
                requested=offset, total=0, unit='scalar_value')
        return _bounded({**out,'kind':'value','value':deepcopy(value),'complete':True}, max_bytes)
    if offset>len(items):
        raise ObservationBoundsError('Inspection offset exceeds selected entries', **locator,
            requested=offset, total=len(items), unit='array_item' if is_array else 'object_entry')
    selected=items[offset:offset+item_limit]
    whole=(dict(selected) if kind=='object' else [v for _,v in selected])
    position=offset+source_offset if is_array else offset
    total_entries=source_total if is_array and source_total is not None else len(items)
    exact={**out,'kind':'value','value':deepcopy(whole),'offset':position,'total_entries':total_entries,
           'complete':position==0 and len(selected)==total_entries and source_next is None}
    end=offset+len(selected)
    def continuation(index):
        request={**locator,'format':'inspect','item_offset':source_offset+index if is_array else index,'item_limit':item_limit}
        if fields is not None:request['fields']=fields
        return request
    if end<len(items) or source_next is not None:
        exact['next_read']=continuation(end if end<len(items) else source_next-source_offset)
    if len(_encode(exact))<=max_bytes:
        return exact
    out.update(value_type=kind,entries=[],offset=position,total_entries=total_entries)
    # Leave enough space for the cursor and one path. No new observation handle
    # is created, so the next read cannot point back to an opaque projection.
    for key,child in selected:
        pointer=_pointer(locator['pointer'],key)
        entry={'key':key,'type':type(child).__name__,'bytes':len(_encode(child)),
               'read':{'reference':locator['reference'],'pointer':pointer,'format':'inspect'}}
        if len(_encode(child))<=DELIVERY_POLICY['inline_leaf_bytes']:
            entry['value']=deepcopy(child)
        elif isinstance(child,str):
            entry['preview']=child[:64]
            entry['read'].update(format='preview',offset=0,limit=512)
        trial=deepcopy(out);trial['entries'].append(entry)
        next_index=offset+len(trial['entries'])
        if next_index<len(items) or source_next is not None:
            trial['next_read']=continuation(next_index if next_index<len(items) else source_next-source_offset)
        else:
            trial.pop('next_read',None)
        if len(_encode(trial))>max_bytes:break
        out=trial
    if not out['entries']:
        raise ValueError('Observation entry path exceeds model delivery capacity; use text preview')
    out['instruction']='Values are previews. Use an entry read for its exact field, or next_read for more entries.'
    # Instruction is optional; the cursor and source identity are mandatory.
    if len(_encode(out))>max_bytes:out.pop('instruction')
    return _bounded(out, max_bytes)


def model_read_view(result):
    """Only the model view is projected; the canonical receipt is unchanged."""
    clean={k:deepcopy(v) for k,v in result.items() if k!='evidence_receipt'}
    max_bytes = min(32768, max(1024, result.get('delivery_budget_bytes', 3072)))
    if len(_encode(clean))<=max_bytes:
        return clean
    if clean.get('status')!='success' or 'value' not in clean:
        raise ValueError('Unbounded observation cannot be represented as a successful read')
    return inspect_value(clean['value'],clean,fields=clean.get('selected_fields'),
        source_offset=clean.get('offset',0),source_next=clean.get('next_offset'),source_total=clean.get('total_items'),item_limit=128,max_bytes=max_bytes)
