"""Independent CPU reconstruction of frozen stress arrays; no builder import."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def require(x,m):
    if not x:raise RuntimeError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rng(seed,u,s):return np.random.default_rng(np.random.SeedSequence([seed,u,s]))
def noise(seed,stream,n,g):
    common=rng(seed,stream,500).normal(size=(32,n));own=rng(seed,stream,501).normal(size=(64,n))
    return np.sqrt(g)*common[np.arange(64)//2]+np.sqrt(1-g)*own
def recurrence(eps,a):
    columns=[eps[:,0]/np.sqrt(1-a*a)]
    for j in range(1,eps.shape[1]):columns.append(a*columns[-1]+eps[:,j])
    return np.stack(columns,axis=1)
def independent_arrays(seed,g):
    r=rng(seed,0,600);pair=np.arange(64)//2
    mu=r.uniform(20,60,32)[pair];sigma=r.uniform(.5,2,32)[pair];a=r.uniform(.1,.85,32)[pair]
    amp=r.uniform(2,8,32)[pair];amp[:16]=0;phase=r.uniform(0,2*np.pi,32)[pair]
    level=mu[:,None]+amp[:,None]*np.sin(2*np.pi*np.arange(144)[None,:]/7+phase[:,None])
    e=noise(seed,0,144,g);q=noise(seed,1,144,g);x=recurrence(e,a)
    pre=(level+sigma[:,None]*x).astype(np.float32)
    early=(level+sigma[:,None]*recurrence(noise(seed,2,144,g),a)).astype(np.float32)
    shifted=level.copy();shifted[32:48]+=8*sigma[32:48,None];s=sigma.copy();s[48:]*=4
    post=(shifted+s[:,None]*recurrence(q,a)).astype(np.float32)
    repeat=(shifted+s[:,None]*recurrence(.95*e+np.sqrt(1-.95**2)*q,a)).astype(np.float32)
    ae=noise(seed,3,16,g);state=x[:,127];future=[]
    for j in range(16):state=a*state+ae[:,j];future.append(level[:,128+j]+sigma*state)
    alternate=np.stack(future,axis=1).astype(np.float32)
    # Rebuild legacy independent backgrounds, including draw order.
    background=[]
    for i in range(64):
        r=rng(seed,10000+i,0);mu0=r.uniform(20,60);s0=r.uniform(.5,2);a0=r.uniform(.1,.85)
        amp0=0. if i<16 else r.uniform(2,8);phase0=r.uniform(0,2*np.pi)
        z=np.empty(144);z[0]=r.normal(0,s0/np.sqrt(1-a0*a0))
        for t in range(1,144):z[t]=a0*z[t-1]+r.normal(0,s0)
        background.append((mu0+amp0*np.sin(2*np.pi*np.arange(144)/7+phase0)+z).astype(np.float32))
    c=np.concatenate([background,early,np.concatenate([pre[:,:128],alternate],axis=1)])
    return c,pre,post,repeat

def audit():
    d=json.loads((ROOT/'protocol/spillover_correction_design_v01.json').read_text());folder=ROOT/'data/controlled/spillover_correction_v01'
    m=json.loads((folder/'manifest.json').read_text());freeze=json.loads((ROOT/'evidence/SPILLOVER_CORRECTION_DESIGN_FREEZE_v01.json').read_text())
    require(datetime.fromisoformat(freeze['created_utc'])<datetime.fromisoformat(m['created_utc']),'Data predates freeze')
    require(not freeze['new_dataset_exists_at_freeze'] and not freeze['new_model_predictions_exist'],'Not a prospective freeze')
    require(sha(ROOT/'protocol/spillover_correction_design_v01.json')==m['design_sha256']==freeze['design']['sha256'],'Design identity')
    for f,item in m['files'].items():require(sha(folder/f)==item['sha256'] and (folder/f).stat().st_size==item['bytes'],'Data byte mismatch '+f)
    require(len(m['files'])==240 and len(d['worlds'])==8 and len({w['base_world'] for w in d['worlds']})==4,'Factorial roster')
    baseline=json.loads((ROOT/'evidence/SPILLOVER_CORRECTION_EXECUTION_BASELINE_v01.json').read_text())['sha256']
    for f,h in baseline.items():require(sha(ROOT/f)==h,'Prior frozen file changed '+f)
    comparisons=0;hits_total=0;worlds=[]
    for w in d['worlds']:
        dr=folder/w['world_key'];c,pre,post,repeat=independent_arrays(w['data_seed'],w['group_correlation'])
        ev=dict(np.load(dr/'evaluation.npz'));ass=dict(np.load(dr/'assignments.npz'))
        for name,window in [('pre',pre),('post',post),('repeat',repeat)]:
            for suffix,a in [('context',window[:,:128]),('target',window[:,128:])]:
                require(np.array_equal(ev[name+'_'+suffix],a),'Independent array differs '+w['world_key']+name+suffix);comparisons+=a.size
        scale=np.mean(np.abs(pre[:,7:128]-pre[:,:121]),axis=1).astype(np.float32)
        require(np.array_equal(scale,ev['scale_lag7_fixed_pre_context']) and (scale>0).all(),'Fixed scale')
        coins=rng(w['data_seed'],0,601).integers(0,2,32,dtype=np.int8)
        z=np.stack([coins,1-coins],axis=1).ravel();block=np.zeros(64,dtype=np.int8)
        panels={f'E_P{k}':np.zeros(64,dtype=np.int8) for k in range(4)}
        for f in range(4):
            for pair in rng(w['data_seed'],301,f).permutation(8)[:4]:block[16*f+2*pair:16*f+2*pair+2]=1
            phases=rng(w['data_seed'],302,f).permutation([0,0,1,1,2,2,3,3])
            cycle=rng(w['data_seed'],303,f).permutation(4)
            for k in range(4):
                for pair in range(8):
                    code=cycle[(phases[pair]+k)%4]
                    panels[f'E_P{k}'][16*f+2*pair:16*f+2*pair+2]=[code//2,code%2]
        masks=dict(C=np.zeros(64,dtype=np.int8),E_original=z,E_complement=1-z,E_block=block,E_block_complement=1-block,**panels)
        require(set(ass)==({'original_Z'} | (set(masks)-{'C','E_original'})),'Assignment fields')
        for policy in masks:
            if policy!='C':require(np.array_equal(ass['original_Z' if policy=='E_original' else policy],masks[policy]),'Independent assignment mismatch')
        require(np.array_equal(ev['assigned_target'],z),'Evaluation assignment')
        for pair in range(32):
            require(sorted(2*panels[f'E_P{k}'][2*pair]+panels[f'E_P{k}'][2*pair+1] for k in range(4))==[0,1,2,3],'Missing pair state')
        for a in panels.values():
            for f in range(4):require(Counter((int(a[i]),int(a[i+1])) for i in range(16*f,16*f+16,2))==Counter({(x,y):2 for x in [0,1] for y in [0,1]}),'State/family balance')
        targets={}
        for period in ['pre','post','repeat']:
            for i,a in enumerate(ev[period+'_target']):targets.setdefault(a.tobytes(),[]).append((period,i))
        per_world=[]
        for policy,mask in masks.items():
            expected=c.copy();ids=np.flatnonzero(mask);expected[128+ids,128:]=pre[ids,128:]
            actual=np.load(dr/policy/'train.npz')['fragments'];require(np.array_equal(actual,expected),'Independent training reconstruction '+policy)
            require(actual.dtype==np.float32 and np.isfinite(actual).all(),'Training dtype/finite');comparisons+=actual.size
            hits=[]
            for f,segment in enumerate(actual):
                for start in range(129):
                    hits.extend((period,i,f,start) for period,i in targets.get(segment[start:start+16].tobytes(),[]))
            require(sorted(hits)==[('pre',int(i),128+int(i),128) for i in ids],'Unexpected full-horizon exposure');hits_total+=len(hits)
            schedule=json.loads((dr/policy/'schedule.json').read_text());order=[]
            for epoch in range(4):
                perm=rng(w['data_seed'],epoch,101).permutation(192).tolist();order.extend([perm[j:j+8] for j in range(0,192,8)])
            require([b['fragment_ids'] for b in schedule['batches']]==order,'Batch schedule');per_world.append(order)
        require(all(x==per_world[0] for x in per_world),'Policy schedules differ')
        worlds.append(dict(key=w['world_key'],base=w['base_world'],g=w['group_level'],complete=True))
    # High T shares no training artifact: only one checkpoint per G is planned.
    require(m['planned_training_arms']==72 and m['planned_evaluation_forwards']==1920,'Budget/pseudoreplication')
    result=dict(status='passed_independent_array_reconstruction',verified_utc=datetime.now(timezone.utc).isoformat(),
        prior_frozen_files_unchanged=len(baseline),data_payloads_verified=len(m['files']),array_scalars_reconstructed=comparisons,
        unique_canonical_pre_hits=hits_total,unintended_post_or_repeat_hits=0,planned_optimizer_updates=6912,
        actual_optimizer_updates=0,models_executed=False,independent_base_worlds=4,dependent_training_cells=8,factorial_cells=16,
        worlds=worlds,design_sha256=sha(ROOT/'protocol/spillover_correction_design_v01.json'),data_manifest_sha256=sha(folder/'manifest.json'),script_sha256=sha(Path(__file__)))
    return result

if __name__=='__main__':
    r=audit();p=ROOT/'evidence/SPILLOVER_CORRECTION_INPUT_VERIFICATION_v01.json'
    require(not p.exists(),'Do not overwrite verification receipt');p.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='worlds'},indent=2))
