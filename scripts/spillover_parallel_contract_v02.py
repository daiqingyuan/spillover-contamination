"""Pure-stdlib two-party startup receipts. No model or study-array access.

Each run publishes only its own immutable ready/ack files. The handshake is
fail-closed under missing/stale/conflicting records; it is not a transactional
distributed lock on the Drive filesystem. It never waits for peer training.
"""
import hashlib,json,re,time
from pathlib import Path

GPUS=('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB')
def require(value,message):
    if not value:raise RuntimeError(message)
def canonical(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def valid_run(run,part):return isinstance(run,str) and re.fullmatch(r'spillover_stress_v02_part'+str(part)+r'_[A-Za-z0-9_]+',run) is not None

def validate_ready(ready,expected_source):
    require(ready.get('schema')=='spillover_parallel_ready_v02' and type(ready.get('part_id')) is int and ready['part_id'] in (1,2),'Invalid parallel part identity')
    require(valid_run(ready.get('run_id'),ready['part_id']),'Invalid parallel run ID')
    require(ready.get('gpu') in GPUS,'Unreviewed parallel GPU')
    require(ready.get('source_binding')==expected_source,'Parallel sources/configurations differ')
    require(ready.get('science_started') is False,'Ready receipt is not before science')

def select_pair(ready_records,expected_source):
    groups={1:[],2:[]}
    for value in ready_records:
        validate_ready(value,expected_source);groups[value['part_id']].append(value)
    require(all(len(v)<=1 for v in groups.values()),'Multiple registrations for the same part; preserve records for audit, do not replay')
    if any(not v for v in groups.values()):return None
    pair={str(k):v[0] for k,v in groups.items()}
    require(pair['1']['gpu']==pair['2']['gpu'],'Parallel GPU models differ; no scientific training may start')
    return pair

def make_ack(own,pair):
    return dict(schema='spillover_parallel_ack_v02',part_id=own['part_id'],run_id=own['run_id'],
        ready_digests={k:digest(v) for k,v in pair.items()})

def assemble_binding(part,pair,acks,expected_source):
    require(set(pair)==set(acks)=={'1','2'},'Both readiness records and acknowledgements required')
    require(select_pair(list(pair.values()),expected_source)==pair,'Parallel pair changed')
    for k in pair:require(acks[k]==make_ack(pair[k],pair),'Missing, stale or wrong acknowledgement')
    shared=dict(ready=pair,acks=acks,source_binding=expected_source)
    return dict(schema='spillover_parallel_binding_v02',part_id=part,run_id=pair[str(part)]['run_id'],
        shared=shared,shared_sha256=digest(shared),peer_training_completion_required=False)

def validate_binding(binding,part,run_id,expected_source):
    require(binding.get('schema')=='spillover_parallel_binding_v02' and binding.get('part_id')==part and binding.get('run_id')==run_id,'Binding belongs to another run/part')
    shared=binding['shared']
    require(binding==assemble_binding(part,shared['ready'],shared['acks'],expected_source),'Parallel binding changed')
    return shared['ready'][str(part)]['gpu']

def publish(path,value):
    """Unique owner path, never overwrite a conflicting run record."""
    payload=canonical(value)
    if path.exists():
        require(path.read_bytes()==payload,'Conflicting startup record already exists');return
    with path.open('xb') as f:f.write(payload);f.flush()
    require(path.read_bytes()==payload,'Startup record readback failed')

def handshake(directory,own,expected_source,timeout_seconds=1200,poll_seconds=5,heartbeat=print):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    validate_ready(own,expected_source)
    publish(directory/('ready_'+own['run_id']+'.json'),own)
    start=time.monotonic();last_message=-30
    while True:
        elapsed=time.monotonic()-start
        require(elapsed<timeout_seconds,'Timed out waiting for the other startup check. No science started; preserve receipts for review.')
        # A peer may be in the middle of creating a small file through Drive.
        try:values=[json.loads(p.read_text()) for p in sorted(directory.glob('ready_*.json'))]
        except (FileNotFoundError,json.JSONDecodeError):values=None
        if values is not None:
            pair=select_pair(values,expected_source)
            if pair is not None:
                require(pair[str(own['part_id'])]==own,'This run is not the selected pair')
                publish(directory/('ack_'+own['run_id']+'.json'),make_ack(own,pair))
                acks={}
                for k,v in pair.items():
                    try:acks[k]=json.loads((directory/('ack_'+v['run_id']+'.json')).read_text())
                    except (FileNotFoundError,json.JSONDecodeError):pass
                if len(acks)==2:
                    binding=assemble_binding(own['part_id'],pair,acks,expected_source)
                    try:latest=[json.loads(p.read_text()) for p in sorted(directory.glob('ready_*.json'))]
                    except (FileNotFoundError,json.JSONDecodeError):latest=[]
                    if select_pair(latest,expected_source)==pair:return binding
        if elapsed-last_message>=30:
            heartbeat('等待另一个会话完成 GPU 预检；无需等待训练完成。');last_message=elapsed
        time.sleep(poll_seconds)
