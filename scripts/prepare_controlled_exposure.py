"""Prepare synthetic development data and intended exposure schedules, without ML.

C/E share all fragment contexts, common background and early history. For half
the probe units, E replaces an independent conditional future with the canonical
evaluation realization. These manifests describe intended, NOT consumed, exposure.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def array_hash(a):
    a = np.ascontiguousarray(a)
    return digest(str(a.dtype).encode()+json.dumps(a.shape).encode()+a.tobytes())


def rng(seed, unit, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, unit, stream]))


def simulate(config, unit, family, aligned_target=False):
    r = rng(config['seed'], unit, 0)
    p = dict(mean=float(r.uniform(20,60)), sigma=float(r.uniform(.5,2)), rho=float(r.uniform(.1,.85)),
             amplitude=0. if family=='ar1' else float(r.uniform(2,8)), phase=float(r.uniform(0,2*np.pi)))
    n = config['series_length']
    t = np.arange(n)
    level = p['mean']+p['amplitude']*np.sin(2*np.pi*t/7+p['phase'])
    noise_scale = np.full(n, p['sigma'])
    if family=='level_shift':
        level[t>=config['drift_time']] += 8*p['sigma']
    if family=='variance_shift':
        noise_scale[t>=config['drift_time']] *= 4
    if aligned_target:
        level[t>=config['drift_time']] += 12*p['sigma']
    residual = np.empty(n)
    residual[0] = r.normal(0,p['sigma']/np.sqrt(1-p['rho']**2))
    for k in range(1,n):
        residual[k] = p['rho']*residual[k-1]+r.normal(0,noise_scale[k])
    return (level+residual).astype(np.float32), residual, p


def conditional_future(config, unit, residual_state, p):
    # Pre origin is before every drift, so this is an exact conditional draw
    # given this DGP's latent parameters and last AR residual. This is a
    # simulator control, not an assertion that a fitted forecaster knows p.
    r = rng(config['seed'], unit, 1)
    out=[]
    state=residual_state
    for t in range(config['pre_origin'],config['pre_origin']+config['prediction_length']):
        state=p['rho']*state+r.normal(0,p['sigma'])
        out.append(p['mean']+p['amplitude']*np.sin(2*np.pi*t/7+p['phase'])+state)
    return np.asarray(out,dtype=np.float32)


def build(config):
    c,h=config['context_length'],config['prediction_length']
    n=len(config['families'])*config['units_per_family']
    assert config['units_per_family']%2==0 and c%16==h%16==0
    assert c+h < config['pre_origin']-c
    assert config['pre_origin']+h < config['drift_time'] <= config['post_origin']-c
    assert config['post_origin']+h <= config['series_length']
    assert config['scenario'] in ('balanced_drift','selection_aligned_drift')
    z=np.zeros(n,dtype=np.int8)
    for j,_ in enumerate(config['families']):
        ids=np.arange(j*config['units_per_family'],(j+1)*config['units_per_family'])
        z[rng(config['seed'],j,99).permutation(ids)[:len(ids)//2]]=1
    records=[]; series=[]; alternate=[]; backgrounds=[]
    for i in range(n):
        family=config['families'][i//config['units_per_family']]
        y,residual,p=simulate(config,i,family,config['scenario']=='selection_aligned_drift' and bool(z[i]))
        alt=conditional_future(config,i,residual[config['pre_origin']-1],p)
        bg,_,_=simulate(config,10000+i,family)
        series.append(y);alternate.append(alt);backgrounds.append(bg[:c+h])
        records.append(dict(unit_id=i,family=family,assigned_target=int(z[i]),parameters=p,
                            assignment='seeded 8 of 16 per family', conditional_future_stream=1))
    series=np.stack(series); alternate=np.stack(alternate)
    pre=config['pre_origin'];post=config['post_origin']
    pre_context=series[:,pre-c:pre]; pre_target=series[:,pre:pre+h]
    post_context=series[:,post-c:post]; post_target=series[:,post:post+h]
    history=series[:,:c+h]
    sham=np.concatenate([pre_context,alternate],axis=1)
    canonical=np.concatenate([pre_context,pre_target],axis=1)
    replacement=np.where(z[:,None].astype(bool),canonical,sham)
    train_c=np.concatenate([np.stack(backgrounds),history,sham],axis=0)
    train_e=np.concatenate([np.stack(backgrounds),history,replacement],axis=0)
    fragment_records=[]
    for kind,offset in [('background',0),('early_history',n),('probe',2*n)]:
        for i in range(n):
            fragment_records.append(dict(fragment_id=offset+i,kind=kind,unit_id=10000+i if kind=='background' else i,
                family=records[i]['family'],assigned_target=None if kind=='background' else int(z[i]),
                context_length=c,prediction_length=h,
                timeline_context=[0,c-1] if kind!='probe' else [pre-c,pre-1],
                timeline_labels=[c,c+h-1] if kind!='probe' else [pre,pre+h-1],
                C_labels='conditional_alternate' if kind=='probe' else 'canonical_early_unscored',
                E_labels=('canonical_eval_pre' if z[i] else 'conditional_alternate') if kind=='probe' else 'canonical_early_unscored'))
    batches=[]
    for repetition in range(config['schedule_rounds']):
        order=rng(config['seed'],repetition,101).permutation(len(train_c)).tolist()
        assert len(order)%config['batch_size']==0
        for start in range(0,len(order),config['batch_size']):
            ids=order[start:start+config['batch_size']]
            batches.append(dict(optimizer_step=len(batches),round=repetition,fragment_ids=ids,
                group_ids=list(range(len(ids))),
                C_target_hash=array_hash(train_c[ids]),E_target_hash=array_hash(train_e[ids])))
    scale=np.mean(np.abs(pre_context[:,7:]-pre_context[:,:-7]),axis=1).astype(np.float32)
    assert np.isfinite(scale).all() and (scale>0).all()
    eval_arrays=dict(pre_context=pre_context,pre_target=pre_target,post_context=post_context,post_target=post_target,
                     assigned_target=z,scale_lag7_fixed_pre_context=scale)
    data=dict(train_C=train_c,train_E=train_e,evaluation=eval_arrays)
    return data,dict(units=records,fragments=fragment_records,batches=batches)


def verify(config,data,meta):
    c,h=config['context_length'],config['prediction_length']
    C,E=data['train_C'],data['train_E'];ev=data['evaluation']
    z=ev['assigned_target'];n=len(z)
    assert C.dtype==E.dtype==np.float32 and C.shape==E.shape==(3*n,c+h)
    assert np.array_equal(C[:,:c],E[:,:c])
    changed=np.flatnonzero(np.any(C!=E,axis=1)).tolist()
    expected=[2*n+i for i in range(n) if z[i]]
    assert changed==expected
    assert np.array_equal(E[2*n:][z.astype(bool),c:],ev['pre_target'][z.astype(bool)])
    for k in ev: assert np.isfinite(ev[k]).all()
    assert np.isfinite(C).all() and np.isfinite(E).all()
    counts=Counter(i for b in meta['batches'] for i in b['fragment_ids'])
    assert counts==Counter({i:config['schedule_rounds'] for i in range(3*n)})
    for b in meta['batches']:
        ids=b['fragment_ids']
        assert len(ids)==len(set(ids))==config['batch_size']
        assert b['group_ids']==list(range(len(ids)))
        assert b['C_target_hash']==array_hash(C[ids]) and b['E_target_hash']==array_hash(E[ids])
    for family in config['families']:
        members=[u for u in meta['units'] if u['family']==family]
        assert sum(u['assigned_target'] for u in members)==config['units_per_family']//2
    # Verify exact full-horizon equality using array bytes, not only timestamps.
    # Scan every length-H subwindow of every training fragment (including inputs).
    targets={}
    for period in ['pre','post']:
        for i,y in enumerate(ev[period+'_target']): targets.setdefault(y.tobytes(),[]).append((period,i))
    hits={arm:Counter() for arm in ['C','E']}
    for arm,arr in [('C',C),('E',E)]:
        for f,segment in enumerate(arr):
            for start in range(len(segment)-h+1):
                for period,i in targets.get(segment[start:start+h].tobytes(),[]):
                    hits[arm][period,i,start>=c]+=1
    assert not hits['C'], 'Control contains an exact evaluation horizon'
    expected_hits=Counter({('pre',i,True):1 for i in range(n) if z[i]})
    assert hits['E']==expected_hits, 'Unexpected exposure path'
    return dict(status='passed',unit_n=n,target_n=int(z.sum()),sentinel_n=int(n-z.sum()),
       train_fragments_per_arm=len(C),training_steps_planned=len(meta['batches']),batch_size=config['batch_size'],
       fragment_presentations_per_arm=sum(counts.values()),total_label_value_presentations_per_arm=sum(counts.values())*h,
       changed_fragments=len(changed),planned_exact_pre_target_presentations_C=0,
       planned_exact_pre_target_presentations_E=int(z.sum())*config['schedule_rounds'],
       planned_exact_pre_target_scalar_labels_E=int(z.sum())*config['schedule_rounds']*h,
       exact_horizon_scan_no_unintended_hits=True,shared_contexts_and_history_equal=True,
       schedule_balanced_and_group_isolated=True,post_context_and_targets_after_all_training_times=True,
       actual_optimizer_steps=0,actual_consumed_training_examples=0,
       scope='Development data/schedule preflight only; intended membership is not actual model exposure',
       exact_scan_scope='All exact length-H subsequences in all training input/label fragments; not a near-duplicate or individual-scalar test')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,default=ROOT/'protocol/controlled_exposure_config_v0.1.json')
    ap.add_argument('--output',type=Path,default=ROOT/'data/controlled/development_v01')
    args=ap.parse_args();config=json.loads(args.config.read_text())
    if args.output.exists(): raise RuntimeError('Refusing to overwrite existing development artifact; use a new output directory')
    data,meta=build(config);audit=verify(config,data,meta)
    args.output.mkdir(parents=True)
    for arm in ['C','E']: np.savez(args.output/f'train_{arm}.npz',fragments=data['train_'+arm])
    np.savez(args.output/'evaluation.npz',**data['evaluation'])
    (args.output/'schedule.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    manifest=dict(config=config,config_sha256=digest(args.config.read_bytes()),script_sha256=digest(Path(__file__).read_bytes()),
        created_utc=datetime.now(timezone.utc).isoformat(),numpy_version=np.__version__,python_version=platform.python_version(),
        files={p.name:digest(p.read_bytes()) for p in sorted(args.output.iterdir())},audit=audit,
        training_executed=False,model_predictions_generated=False,seal_status='development_not_confirmatory_holdout',
        training_file_policy='Future runner opens only train_C.npz or train_E.npz plus the schedule; evaluation.npz is separate',
        run_order=rng(config['seed'],0,999).permutation(['C','E']).tolist())
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),**audit)))


if __name__=='__main__': main()
