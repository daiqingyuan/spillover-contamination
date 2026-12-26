"""Candidate-only stage: six E predictions, no C/F/block prediction access.

This module deliberately does not import the reference scorer or runtime.
All four local candidates must be durably sealed before reference scoring.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ALLOWED=('E_original','E_complement','E_P0','E_P1','E_P2','E_P3')
PERIODS=('pre','post','repeat')
FAMILIES=('ar1','weekly','level_shift','variance_shift')
METRICS=('scaled_mae','mae')

def require(ok,message):
    if not ok:raise RuntimeError(message)

def record(path):
    b=Path(path).read_bytes()
    return dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def write_new(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')

def load_npz(path,fields,expected,inputs,base):
    path=Path(path).absolute()
    require(path.resolve()==path,'Redirected input')
    actual=record(path);require(actual==expected,'Input fingerprint changed: '+path.name)
    inputs[str(path.relative_to(base))]=actual
    with np.load(path,allow_pickle=False) as a:
        require(set(a.files)==set(fields),'Archive fields changed')
        return {k:a[k].copy() for k in a.files}

def prediction_losses(prediction,ev):
    a=np.asarray(prediction)
    require(a.shape==(3,64,16) and a.dtype==np.float32 and np.isfinite(a).all(),'Malformed native predictions')
    y=np.stack([ev[p+'_target'] for p in PERIODS]).astype(np.float64)
    require(y.shape==a.shape and np.isfinite(y).all(),'Malformed targets')
    scale=np.asarray(ev['scale_lag7_fixed_pre_context'],dtype=np.float64)
    require(scale.shape==(64,) and np.isfinite(scale).all() and (scale>0).all(),'Invalid fixed scale')
    loss=np.abs(a.astype(np.float64)-y).mean(axis=2)
    return dict(mae=loss,scaled_mae=loss/scale[None,:])

def state_indices(masks):
    twin=np.arange(64)^1
    states=[]
    for k in range(4):
        a=np.asarray(masks[f'E_P{k}'])
        require(a.shape==(64,) and np.isin(a,[0,1]).all(),'Invalid panel mask')
        states.append(2*a+a[twin])
    codes=np.stack(states)
    require(np.array_equal(np.sort(codes,axis=0),np.tile(np.arange(4)[:,None],(1,64))),'Each unit must cover four local states')
    return np.stack([np.argmax(codes==s,axis=0) for s in range(4)])

def calculate_candidate(loss,masks):
    require(set(loss)==set(ALLOWED),'Candidate must use exactly six E policies')
    for a in loss.values():require(a.shape==(3,64) and np.isfinite(a).all(),'Malformed loss matrix')
    z=np.asarray(masks['E_original']);zc=np.asarray(masks['E_complement'])
    require(z.shape==(64,) and np.isin(z,[0,1]).all() and np.array_equal(zc,1-z),'Original complement identity')
    require(np.all(z.reshape(32,2).sum(1)==1),'Original assignment is not one per twin')
    idx=state_indices(masks)
    panel=np.stack([loss[f'E_P{k}'] for k in range(4)])
    m00=panel[idx[0],:,np.arange(64)].T
    own=np.where(z[None,:]==1,loss['E_original'],loss['E_complement'])
    cross=np.where(z[None,:]==0,loss['E_original'],loss['E_complement'])
    q=own-cross
    return {k:v.tolist() for k,v in dict(own=own,cross=cross,m00=m00,q=q).items()}

def seal_candidates(results_dir,config_path):
    folder=Path(results_dir).absolute();config_path=Path(config_path).absolute()
    require(config_path.resolve()==config_path and config_path.is_relative_to(ROOT),'Config location differs')
    config=json.loads(config_path.read_text());keys=config['world_order']
    require(config['experiment_id']=='spillover_correction_v01' and len(set(keys))==4,'Wrong candidate cohort')
    require(folder.name.startswith(config['run_prefix']) and folder.resolve()==folder,'Wrong candidate run')
    require(not (folder/'candidate_seal.json').exists() and not (folder/'batch_result.json').exists(),'No candidate replay or after-reference fitting')
    require({p.name for p in folder.iterdir() if p.is_dir()}==set(keys),'Incomplete part')
    # Require all unscored completion receipts before reading any predictions.
    completions={k:json.loads((folder/k/'completion.json').read_text()) for k in keys}
    for k,c in completions.items():
        require(c['status']=='passed' and c['world_key']==k and c['batch_run_id']==folder.name
            and c['effect_metrics_computed'] is False and c['new_policy_count']==9
            and c['execution_config_sha256']==record(config_path)['sha256'],'Missing unscored completion')
        require(not (folder/k/'candidate.json').exists() and not (folder/k/'result.json').exists(),'Candidate/result already exists')
    inputs={};outputs={}
    for k in keys:
        c=completions[k];w=next(w for w in config['worlds'] if w['world_key']==k)
        data=ROOT/w['dataset_dir'];evpath=data/'evaluation.npz';apath=data/'assignments.npz'
        evfields=['pre_context','pre_target','post_context','post_target','repeat_context','repeat_target','assigned_target','scale_lag7_fixed_pre_context']
        ev=load_npz(evpath,evfields,config['frozen_files'][str(evpath.relative_to(ROOT))],inputs,ROOT)
        afields=['original_Z','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3']
        a=load_npz(apath,afields,config['frozen_files'][str(apath.relative_to(ROOT))],inputs,ROOT)
        masks={('E_original' if n=='original_Z' else n):v for n,v in a.items()}
        require(np.array_equal(ev['assigned_target'],masks['E_original']),'Mask identity differs')
        losses={}
        for model in ALLOWED:
            item=c['prediction_provenance'][model];path=folder/k/'evaluation'/model/'predictions.npz'
            require(item['path']==f'evaluation/{model}/predictions.npz','Non-allowlisted prediction path')
            pred=load_npz(path,['median'],{n:item[n] for n in ('bytes','sha256')},inputs,folder)['median']
            losses[model]=prediction_losses(pred,ev)
        candidate=dict(status='sealed_candidate',world_key=k,batch_run_id=folder.name,
            config_sha256=record(config_path)['sha256'],completion=record(folder/k/'completion.json'),
            candidate_code=record(Path(__file__)),graph='known true twins; oracle feasibility',
            prediction_models=list(ALLOWED),C_or_F_prediction_access=False,
            values={metric:calculate_candidate({m:losses[m][metric] for m in ALLOWED},masks) for metric in METRICS})
        write_new(folder/k/'candidate.json',candidate);outputs[k]=record(folder/k/'candidate.json')
    seal=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),batch_run_id=folder.name,
        part_id=config['part_id'],config_sha256=record(config_path)['sha256'],candidate_code=record(Path(__file__)),
        prediction_allowlist=list(ALLOWED),C_or_F_prediction_access=False,
        prediction_array_count=24,inputs=inputs,candidates=outputs,reference_scoring_started=False)
    write_new(folder/'candidate_seal.json',seal)
    return seal

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--results-dir',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    a=p.parse_args();s=seal_candidates(a.results_dir,a.config)
    print(json.dumps(dict(status=s['status'],candidate_cells=len(s['candidates']),C_or_F_prediction_access=False)))
