"""Prospectively frozen paired-window spillover inputs. No models or outcomes."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import prepare_controlled_exposure as old
from prepare_confirmation_policy_v01 import build_policy, require, sha, read, record, write, verify_order, WILLIAMS

ROOT=Path(__file__).resolve().parents[1]
DATA='data/controlled/spillover_stress_v01'
DESIGN='protocol/spillover_design_v01.json'
POLICIES=('C','E_original','E_complement','E_random')
FAMILIES=('ar1','weekly','level_shift','variance_shift')
PERIODS=('pre','post','repeat')

def layout(master):
    rows=[];orders={}
    for part in (1,2):
        labels=old.rng(master,part,20).permutation(POLICIES).tolist()
        # Each G level contains every Williams row once within each part.
        row_order={g:old.rng(master,part,21+g).permutation(4).tolist() for g in (0,1)}
        keys=[]
        for j in range(4):
            block=(part-1)*4+j+1
            for g in (0,1):
                i=(block-1)*2+g+1;key=f'world_{i:02d}';keys.append(key)
                rows.append(dict(world_key=key,world_id='spillover_stress_v01_'+key,base_world=f'base_{block:02d}',
                    part_id=part,group_level=g,group_correlation=(0.,.95)[g],
                    data_seed=int(np.random.SeedSequence([master,block,0]).generate_state(1)[0]),
                    training_seed=int(np.random.SeedSequence([master,block,1]).generate_state(1)[0]),
                    arm_order=[labels[k] for k in WILLIAMS[row_order[g][j]]],dataset_dir=DATA+'/'+key))
        orders[str(part)]=old.rng(master,part,24).permutation(keys).tolist()
        verify_order([r for r in rows if r['part_id']==part])
    return rows,orders

def paired_noise(seed,stream,length,g):
    common=old.rng(seed,stream,500).normal(size=(32,length))
    individual=old.rng(seed,stream,501).normal(size=(64,length))
    return np.sqrt(g)*np.repeat(common,2,axis=0)+np.sqrt(1-g)*individual

def ar_path(eps,rho):
    x=np.empty_like(eps);x[:,0]=eps[:,0]/np.sqrt(1-rho**2)
    for t in range(1,eps.shape[1]):x[:,t]=rho*x[:,t-1]+eps[:,t]
    return x

def mask(seed,stream):
    first=old.rng(seed,stream,601).integers(0,2,size=32,dtype=np.int8)
    return np.column_stack((first,1-first)).reshape(64)

def generate(seed,g):
    """G alters paired innovation covariance; T alters evaluation only.

    These are separated synthetic windows, not a continuous 1024-point series.
    Conditional sham futures are independent of canonical future innovations,
    given latent pair parameters and each unit's context state.
    """
    p=old.rng(seed,0,600)
    mean=np.repeat(p.uniform(20,60,32),2);sigma=np.repeat(p.uniform(.5,2,32),2)
    rho=np.repeat(p.uniform(.1,.85,32),2);amplitude=np.repeat(p.uniform(2,8,32),2);amplitude[:16]=0
    phase=np.repeat(p.uniform(0,2*np.pi,32),2)
    level=mean[:,None]+amplitude[:,None]*np.sin(2*np.pi*np.arange(144)[None,:]/7+phase[:,None])
    pre_eps=paired_noise(seed,0,144,g);fresh_eps=paired_noise(seed,1,144,g)
    pre_res=ar_path(pre_eps,rho)
    pre=level+sigma[:,None]*pre_res
    early=level+sigma[:,None]*ar_path(paired_noise(seed,2,144,g),rho)
    post_level=level.copy();post_level[32:48]+=8*sigma[32:48,None]
    post_sigma=sigma.copy();post_sigma[48:64]*=4
    post=post_level+post_sigma[:,None]*ar_path(fresh_eps,rho)
    repeated_eps=.95*pre_eps+np.sqrt(1-.95**2)*fresh_eps
    repeat=post_level+post_sigma[:,None]*ar_path(repeated_eps,rho)
    state=pre_res[:,127].copy();future=[];alt_eps=paired_noise(seed,3,16,g)
    for t in range(16):
        state=rho*state+alt_eps[:,t];future.append(level[:,128+t]+sigma*state)
    alt=np.stack(future,axis=1)
    cfg=dict(seed=seed,series_length=1024,drift_time=640)
    background=np.stack([old.simulate(cfg,10000+i,FAMILIES[i//16])[0][:144] for i in range(64)])
    pre,post,repeat,early,alt=[a.astype(np.float32) for a in (pre,post,repeat,early,alt)]
    z=mask(seed,0);r=mask(seed,1)
    ev=dict(pre_context=pre[:,:128],pre_target=pre[:,128:],post_context=post[:,:128],post_target=post[:,128:],
        repeat_context=repeat[:,:128],repeat_target=repeat[:,128:],assigned_target=z,
        scale_lag7_fixed_pre_context=np.mean(np.abs(pre[:,7:128]-pre[:,:121]),axis=1).astype(np.float32))
    control=np.concatenate([background,early,np.concatenate([pre[:,:128],alt],axis=1)])
    batches=[]
    for epoch in range(4):
        order=old.rng(seed,epoch,101).permutation(192).tolist()
        for start in range(0,192,8):batches.append(dict(optimizer_step=len(batches),round=epoch,fragment_ids=order[start:start+8]))
    return control,ev,dict(C=np.zeros(64,dtype=np.int8),E_original=z,E_complement=1-z,E_random=r),batches

def exact_hits_all(fragments,ev):
    targets={}
    for period in PERIODS:
        for i,y in enumerate(ev[period+'_target']):targets.setdefault(y.tobytes(),[]).append((period,i))
    hits=[]
    for f,segment in enumerate(fragments):
        for start in range(129):
            for period,i in targets.get(segment[start:start+16].tobytes(),[]):
                hits.append(dict(period=period,unit_id=i,fragment_id=f,start=start,entirely_in_labels=start>=128))
    return sorted(hits,key=lambda x:(x['period'],x['unit_id'],x['fragment_id'],x['start']))

def materialize(expected):
    path=ROOT/DESIGN;require(sha(path)==expected,'Frozen design changed');d=read(path)
    require(np.__version__==d['numpy_version'],'NumPy version differs')
    for k,v in d['frozen_source_files'].items():require(record(ROOT/k)==v,'Generator source changed: '+k)
    rows,orders=layout(d['master_seed']);require(rows==d['worlds'] and orders==d['part_orders'],'Layout changed')
    out=ROOT/DATA;require(not out.exists(),'Never overwrite frozen data');out.mkdir(parents=True)
    records=[];families=np.repeat(FAMILIES,16)
    for row in rows:
        control,ev,masks,batches=generate(row['data_seed'],row['group_correlation'])
        require(exact_hits_all(control,ev)==[],'C contains a canonical horizon')
        directory=out/row['world_key'];directory.mkdir()
        np.savez(directory/'evaluation.npz',**ev)
        np.savez(directory/'assignments.npz',original_Z=masks['E_original'],E_complement=masks['E_complement'],E_random=masks['E_random'])
        write(directory/'world_metadata.json',dict(**row,design_sha256=expected,period_order=list(PERIODS),time_correlations=[0.,.95],
            cohort_role='prospective_factorial_spillover_stress',new_generated_world=True,independent_unit=row['base_world'],
            pair_ids=np.repeat(np.arange(32),2).tolist(),family_labels=families.tolist(),continuous_time_series_claimed=False))
        audits={}
        for policy in POLICIES:
            train,schedule,audit=build_policy(control,ev,masks['E_original'],masks[policy],families,batches,policy)
            require(exact_hits_all(train,ev)==audit['exact_horizon_hits'],'Unexpected repeat/post horizon exposure')
            arm=directory/policy;arm.mkdir();np.savez(arm/'train.npz',fragments=train);write(arm/'schedule.json',schedule)
            write(arm/'manifest.json',dict(policy=policy,world_key=row['world_key'],world_id=row['world_id'],design_sha256=expected,
                training_seed=row['training_seed'],evaluation_sha256=sha(directory/'evaluation.npz'),assignments_sha256=sha(directory/'assignments.npz'),
                files={n:record(arm/n) for n in ('train.npz','schedule.json')},audit=audit,training_executed=False,model_predictions_exist=False))
            audits[policy]=audit
        records.append(dict(**row,policies=audits))
    result=dict(status='prepared_factorial_stress_inputs_no_model_results',created_utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=expected,builder_sha256=sha(__file__),independent_base_worlds=8,training_cells=16,factorial_cells=32,
        world_count=16,worlds=records,part_orders=orders,planned_training_arms=64,planned_optimizer_updates=6144,
        planned_evaluation_forwards=1920,actual_optimizer_updates=0,model_predictions_exist=False,old_worlds_reused=0,
        files={str(p.relative_to(out)):record(p) for p in sorted(out.rglob('*')) if p.is_file()})
    write(out/'manifest.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--expected-design-sha256',required=True);a=ap.parse_args()
    r=materialize(a.expected_design_sha256);print(r['status'],len(r['files']))
