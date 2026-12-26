"""Independent A2 reconstruction from immutable native arrays; no model/scorer imports.

Actual-run reads require a completed independent integrity audit. All arithmetic
reductions use Python float and math.fsum rather than production NumPy scoring.
Only new independent evidence files are written.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ARMS=('C','E_original','E_complement','E_P0','E_block','E_block_complement')
MODELS=('F',)+ARMS
LABELS=('original','seed2')
PERIODS=('pre','post','repeat')
METRICS=('scaled_mae','mae')
FAMILIES=('ar1','weekly','level_shift','variance_shift')
SCOPES=('all',)+FAMILIES
STATES=('00','01','10','11')
TABLE_COUNTS=dict(seed_comparisons=420,policy_contrasts=600,policy_seed_changes=300,p0_state_slices=480,p0_state_seed_changes=240)
CONFIG_SHA='02d1b86aaca1ada894dbe4496837dfa4cc0122763680f4b5c588fd20fb75c1a9'
OUT=ROOT/'evidence/CORRECTION_A2_RESULT_EFFECT_AUDIT_v01.json'

def require(x,message):
    if not x:raise AssertionError(message)

def read(path):return json.loads(Path(path).read_text())
def record(path):
    p=Path(path);b=p.read_bytes();return dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def safe(root,name):
    require(isinstance(name,str) and not Path(name).is_absolute(),'Absolute/untyped payload path')
    p=root/name;require(p.resolve()==p and p.is_relative_to(root),'Redirected/escaped path '+name);return p

def check(path,expected):
    result=record(path);require(result=={k:expected[k] for k in result},'Fingerprint mismatch '+str(path));return result

def array_record(a):return dict(shape=list(a.shape),dtype=str(a.dtype),native_bytes_sha256=hashlib.sha256(a.tobytes(order='C')).hexdigest())
def bitwise(a,b):return a.dtype==b.dtype and a.shape==b.shape and a.tobytes(order='C')==b.tobytes(order='C')
def load_prediction(path,expected):
    check(path,expected)
    with np.load(path,allow_pickle=False) as a:
        require(set(a.files)=={'median'},'Unexpected native prediction fields');x=a['median'].copy()
    require(x.shape==(3,64,16) and x.dtype==np.float32 and np.isfinite(x).all(),'Malformed native prediction');return x

def mean(values):
    values=tuple(float(x) for x in values);require(values and all(math.isfinite(x) for x in values),'Empty/nonfinite reduction')
    return math.fsum(values)/len(values)
def rms(values):return math.sqrt(mean(float(x)*float(x) for x in values))
def units(scope):
    return list(range(64)) if scope=='all' else list(range(16*FAMILIES.index(scope),16*(FAMILIES.index(scope)+1)))

def statistics(left,right,native,den,ids):
    require(ids,'Empty support must not be represented as zero')
    differences=[(right[u]-left[u])/den[u] for u in ids]
    raw=[native[u][h] for u in ids for h in range(16)]
    normalized=[native[u][h]/den[u] for u in ids for h in range(16)]
    return dict(unit_count=len(ids),left_loss_mean=mean(left[u]/den[u] for u in ids),right_loss_mean=mean(right[u]/den[u] for u in ids),
        loss_difference_mean=mean(differences),loss_difference_rms=rms(differences),loss_difference_max_abs=max(abs(x) for x in differences),
        prediction_rms=rms(normalized),prediction_max_abs=max(abs(x) for x in normalized),
        native_prediction_rms=rms(raw),native_prediction_max_abs=max(abs(x) for x in raw))

def reconstruct(pred,target,scale,hashes,masks,g):
    """Independent scalar reconstruction of the five fixed diagnostic populations."""
    require(g in (0,1) and set(pred)==set(hashes)==set(LABELS),'Unknown seed/G panel')
    require(target.shape==(3,64,16) and target.dtype==np.float32 and np.isfinite(target).all(),'Invalid target')
    require(scale.shape==(64,) and scale.dtype==np.float32 and np.isfinite(scale).all() and (scale>0).all(),'Invalid scale')
    require(set(masks)==set(ARMS),'Incomplete fixed assignment population')
    for mask in masks.values():require(mask.shape==(64,) and mask.dtype==np.int8 and np.isin(mask,[0,1]).all(),'Invalid native assignment')
    require(not masks['C'].any() and np.array_equal(masks['E_complement'],1-masks['E_original']) and np.array_equal(masks['E_block_complement'],1-masks['E_block']),'Assignment complement differs')
    require(all(int(masks['E_original'][u])+int(masks['E_original'][u+1])==1 for u in range(0,64,2)),'Z pair structure differs')
    require(all(int(masks['E_block'][u])==int(masks['E_block'][u+1]) for u in range(0,64,2)),'B pair structure differs')
    for label in LABELS:
        require(set(pred[label])==set(hashes[label])==set(MODELS),'Incomplete model population')
        for model in MODELS:
            p=pred[label][model];h=hashes[label][model]
            require(p.shape==(3,64,16) and p.dtype==np.float32 and np.isfinite(p).all(),'Invalid native forecast')
            require(isinstance(h,str) and len(h)==64 and set(h)<=set('0123456789abcdef'),'Invalid recorded state hash')
    loss={label:{m:[[mean(abs(float(pred[label][m][t,u,h])-float(target[t,u,h])) for h in range(16)) for u in range(64)] for t in range(3)] for m in MODELS} for label in LABELS}
    state={m:[str(int(mask[u]))+str(int(mask[u^1])) for u in range(64)] for m,mask in masks.items()}
    chosen=[]
    for u,q in enumerate(state['E_P0']):
        candidates=('E_original','E_complement') if q in ('01','10') else ('E_block','E_block_complement')
        match=[m for m in candidates if state[m][u]==q];require(len(match)==1,'No unique exact observed-state comparator');chosen.append(match[0])
    for scope in SCOPES:
        for q in STATES:require(sum(state['E_P0'][u]==q for u in units(scope))==(16 if scope=='all' else 4),'P0 state support differs')
    tables={name:[] for name in TABLE_COUNTS}
    for t,period in enumerate(PERIODS):
        for metric in METRICS:
            den=[float(s) for s in scale] if metric=='scaled_mae' else [1.]*64
            for scope in SCOPES:
                ids=units(scope);base=dict(G=g,period=period,metric=metric,scope=scope)
                for m in MODELS:
                    native=[[float(pred['seed2'][m][t,u,h])-float(pred['original'][m][t,u,h]) for h in range(16)] for u in range(64)]
                    tables['seed_comparisons'].append(dict(base,model=m,left='original',right='seed2',loss_difference_direction='seed2_minus_original',
                        **statistics(loss['original'][m][t],loss['seed2'][m][t],native,den,ids),
                        bitwise_prediction_equal=bitwise(pred['original'][m][t,ids],pred['seed2'][m][t,ids]),
                        model_state_sha256_equal=hashes['original'][m]==hashes['seed2'][m],
                        primary_sensitivity_focus=period=='pre' and metric=='scaled_mae' and m in ARMS,seed_sensitivity_gate_applied=False))
                for m in ARMS[1:]:
                    for label in LABELS:
                        native=[[float(pred[label][m][t,u,h])-float(pred[label]['C'][t,u,h]) for h in range(16)] for u in range(64)]
                        tables['policy_contrasts'].append(dict(base,seed_label=label,policy=m,comparator='C',
                            loss_difference_direction='policy_minus_C_all_units',contrast_scope='whole_policy_all_units_not_exposure_selected_reference',
                            **statistics(loss[label]['C'][t],loss[label][m][t],native,den,ids)))
                    old=[loss['original'][m][t][u]-loss['original']['C'][t][u] for u in range(64)]
                    new=[loss['seed2'][m][t][u]-loss['seed2']['C'][t][u] for u in range(64)]
                    native=[[(float(pred['seed2'][m][t,u,h])-float(pred['seed2']['C'][t,u,h]))-(float(pred['original'][m][t,u,h])-float(pred['original']['C'][t,u,h])) for h in range(16)] for u in range(64)]
                    tables['policy_seed_changes'].append(dict(base,policy=m,comparator='C',loss_difference_direction='seed2_minus_original_of_policy_minus_C',
                        contrast_scope='whole_policy_all_units_not_exposure_selected_reference',**statistics(old,new,native,den,ids)))
                for q in STATES:
                    selected=[u for u in ids if state['E_P0'][u]==q]
                    for label in LABELS:
                        right=[loss[label][chosen[u]][t][u] for u in range(64)]
                        native=[[float(pred[label][chosen[u]][t,u,h])-float(pred[label]['E_P0'][t,u,h]) for h in range(16)] for u in range(64)]
                        tables['p0_state_slices'].append(dict(base,seed_label=label,local_state=q,loss_difference_direction='matched_comparator_minus_E_P0',
                            comparator_rule='exact_unit_state_Z_or_complement_for01_10_B_or_complement_for00_11',P0_observed_slice_only=True,overall_composition_fixed=False,
                            **statistics(loss[label]['E_P0'][t],right,native,den,selected)))
                    old=[loss['original'][chosen[u]][t][u]-loss['original']['E_P0'][t][u] for u in range(64)]
                    new=[loss['seed2'][chosen[u]][t][u]-loss['seed2']['E_P0'][t][u] for u in range(64)]
                    native=[[(float(pred['seed2'][chosen[u]][t,u,h])-float(pred['seed2']['E_P0'][t,u,h]))-(float(pred['original'][chosen[u]][t,u,h])-float(pred['original']['E_P0'][t,u,h])) for h in range(16)] for u in range(64)]
                    tables['p0_state_seed_changes'].append(dict(base,local_state=q,loss_difference_direction='seed2_minus_original_of_matched_comparator_minus_E_P0',
                        P0_observed_slice_only=True,overall_composition_fixed=False,**statistics(old,new,native,den,selected)))
    require({k:len(v) for k,v in tables.items()}=={k:n//2 for k,n in TABLE_COUNTS.items()},'One-G row population differs')
    return tables

def identity(name,row):
    keys=('G','period','metric','scope')
    if name=='seed_comparisons':keys+=('model','left','right')
    elif name=='policy_contrasts':keys+=('policy','seed_label')
    elif name=='policy_seed_changes':keys+=('policy',)
    elif name=='p0_state_slices':keys+=('local_state','seed_label')
    elif name=='p0_state_seed_changes':keys+=('local_state',)
    else:raise AssertionError('Unknown diagnostic table')
    return tuple(row[k] for k in keys)

def compare_rows(name,actual,expected,csv_mode=False):
    require(len(actual)==len(expected)==TABLE_COUNTS[name],'Wrong row count '+name)
    if csv_mode:
        parsed=[]
        for got,wanted in zip(actual,expected):
            require(set(got)==set(wanted),'CSV columns differ '+name)
            parsed.append({k:(got[k]=='True' if isinstance(v,bool) and got[k] in ('True','False') else int(got[k]) if type(v) is int else float(got[k]) if type(v) is float else got[k]) for k,v in wanted.items()})
        actual=parsed
    indexed={identity(name,r):r for r in actual}
    require(len(indexed)==len(actual) and set(indexed)=={identity(name,r) for r in expected},'Duplicate/missing/unknown row '+name)
    maximum=0.;counts={};nonnumeric=0
    for wanted in expected:
        got=indexed[identity(name,wanted)];require(set(got)==set(wanted),'Field population differs '+name)
        for k,v in wanted.items():
            if type(v) is float:
                require(type(got[k]) in (int,float) and math.isfinite(got[k]),'Nonfinite/nonnumeric '+name+'/'+k)
                difference=abs(got[k]-v);maximum=max(maximum,difference)
                require(math.isclose(got[k],v,rel_tol=1e-12,abs_tol=1e-12),f'Math mismatch {name} {identity(name,wanted)} {k}: {got[k]} != {v}')
                counts[k]=counts.get(k,0)+1
            else:
                require(type(got[k]) is type(v) and got[k]==v,f'Categorical mismatch {name} {identity(name,wanted)} {k}')
                nonnumeric+=1
    return dict(rows=len(expected),maximum_absolute_float_difference=maximum,float_fields_checked=counts,identity_and_nonnumeric_values_checked=nonnumeric)

def summary(tables):
    require({k:len(v) for k,v in tables.items()}==TABLE_COUNTS,'Full diagnostic population differs')
    focus=[r for r in tables['seed_comparisons'] if r['period']=='pre' and r['metric']=='scaled_mae' and r['model'] in ARMS]
    require(len(focus)==60,'Pre/scaled/trained focus denominator differs')
    return dict(descriptive_rows=420,primary_sensitivity_rows=60,diagnostic_row_counts=TABLE_COUNTS,
        maximum_pre_scaled_trained_seed_loss_rms=max(r['loss_difference_rms'] for r in focus),
        seed_sensitivity_gate_applied=False,finite_policy_contrasts_computed=True,variance_subtraction=False,
        scientific_effect_estimated=False,statistical_confirmation_claimed=False,confidence_intervals=None,p_values=None,power=None,
        seed_values_total=2,independent_base_worlds=1,new_independent_base_worlds=0,
        inference_scope='Targeted base02 two-training-seed sensitivity; dependent units/G/policies; restricted observed P0 state slice; no fixed-composition identity experiment or seed-distribution inference.')

def compare_tree(actual,wanted,path='summary'):
    if type(wanted) is float:
        require(type(actual) in (int,float) and math.isfinite(actual) and math.isclose(actual,wanted,rel_tol=1e-12,abs_tol=1e-12),'Summary numeric mismatch '+path);return abs(actual-wanted)
    require(type(actual) is type(wanted),'Summary type mismatch '+path)
    if isinstance(wanted,dict):
        require(set(actual)==set(wanted),'Summary keys mismatch '+path);return max((compare_tree(actual[k],v,path+'.'+k) for k,v in wanted.items()),default=0.)
    require(actual==wanted,'Summary value mismatch '+path);return 0.

def validate_source_role(source,new_path,old_path):
    require(source in ('fresh_frozen_base_evaluation','fresh_audited_policy_training_and_evaluation'),'Not a fresh execution source')
    require(new_path!=old_path and '/evaluation/' in new_path and '/a1_reference_v01/' in old_path,'Historical prediction relabelled as new')

def artificial():
    y=np.zeros((3,64,16),dtype=np.float32);scale=np.ones(64,dtype=np.float32)
    p={label:{m:np.ones_like(y) for m in MODELS} for label in LABELS};h={label:{m:'a'*64 for m in MODELS} for label in LABELS}
    masks=dict(C=np.zeros(64,dtype=np.int8),E_original=np.tile([0,1],32).astype(np.int8),E_P0=np.tile([0,0,0,1,1,0,1,1],8).astype(np.int8),E_block=np.tile([0,0,1,1],16).astype(np.int8))
    masks['E_complement']=1-masks['E_original'];masks['E_block_complement']=1-masks['E_block'];return p,y,scale,h,masks

def fixtures():
    p,y,scale,h,m=artificial();tables=reconstruct(p,y,scale,h,m,0)
    require(all(r['loss_difference_rms']==0 for rows in tables.values() for r in rows),'Exact fixture failed')
    for model in ARMS:p['seed2'][model]+=2
    common=reconstruct(p,y,scale,h,m,0)
    require(all(r['loss_difference_rms']==0 for n in ('policy_seed_changes','p0_state_seed_changes') for r in common[n]),'Common C shift not removed before pairing')
    p,y,scale,h,m=artificial();p['original']['E_original'].fill(2);p['seed2']['C'].fill(3);p['seed2']['E_original'].fill(2)
    paired=next(r for r in reconstruct(p,y,scale,h,m,0)['policy_seed_changes'] if r['policy']=='E_original')
    require(paired['left_loss_mean']==1 and paired['right_loss_mean']==-1 and paired['loss_difference_mean']==-2 and paired['loss_difference_rms']==2,'Vector-first difference fixture failed')
    p,y,scale,h,m=artificial();p['seed2']['C']*=-1
    kink=next(r for r in reconstruct(p,y,scale,h,m,0)['seed_comparisons'] if r['model']=='C')
    require(kink['loss_difference_rms']==0 and kink['native_prediction_rms']==2 and not kink['bitwise_prediction_equal'],'L1 kink hid forecast change')
    p,y,scale,h,m=artificial()
    for label in LABELS:
        for model in MODELS:p[label][model].fill(0)
    p['seed2']['C'].fill(-0.)
    signed=next(r for r in reconstruct(p,y,scale,h,m,0)['seed_comparisons'] if r['model']=='C')
    require(signed['native_prediction_rms']==0 and not signed['bitwise_prediction_equal'],'Signed-zero bitwise fixture failed')
    p,y,scale,h,m=artificial()
    for model in ('E_original','E_complement','E_block','E_block_complement'):p['seed2'][model]+=2
    slices=reconstruct(p,y,scale,h,m,0)
    require(all(r['unit_count']==(16 if r['scope']=='all' else 4) and r['loss_difference_mean']==2 for r in slices['p0_state_seed_changes']),'Observed P0 state matching/direction fixture failed')
    p,y,scale,h,m=artificial();p['seed2']['C']+=4;scale[:16]=2
    rows=reconstruct(p,y,scale,h,m,0)['seed_comparisons'];raw=next(r for r in rows if r['model']=='C' and r['scope']=='ar1' and r['period']=='pre' and r['metric']=='mae');scaled=next(r for r in rows if r['model']=='C' and r['scope']=='ar1' and r['period']=='pre' and r['metric']=='scaled_mae')
    require(raw['loss_difference_rms']==4 and scaled['loss_difference_rms']==2 and raw['native_prediction_rms']==scaled['native_prediction_rms'],'Fixed unit-scale fixture failed')
    bad=m.copy();bad['E_P0']=np.zeros(64,dtype=np.int8)
    try:reconstruct(p,y,scale,h,bad,0)
    except AssertionError:pass
    else:raise AssertionError('Missing P0 support fixture accepted')
    p,y,scale,h,m=artificial();p['seed2']['F']+=100
    t0=reconstruct(p,y,scale,h,m,0);t1=reconstruct(p,y,scale,h,m,1);combined={k:t0[k]+t1[k] for k in t0};out=summary(combined)
    require(out['maximum_pre_scaled_trained_seed_loss_rms']==0 and 'engineering_gate_passed' not in out,'F-only change became a seed pass gate')
    validate_source_role('fresh_audited_policy_training_and_evaluation','/new/evaluation/C/predictions.npz','/data/a1_reference_v01/C/predictions.npz')
    try:validate_source_role('historical_reference','/data/a1_reference_v01/C/predictions.npz','/data/a1_reference_v01/C/predictions.npz')
    except AssertionError:pass
    else:raise AssertionError('Old-as-new fixture accepted')
    return dict(exact_identity=True,common_C_shift_removed_before_pairing=True,paired_vector_not_difference_of_RMS=True,L1_kink_prediction_check=True,signed_zero_bitwise_check=True,P0_unique_observed_state_support_and_direction=True,fixed_unit_scale_before_RMS=True,missing_P0_support_rejected=True,F_descriptive_and_no_seed_passgate=True,historical_as_new_rejected=True)

def audit(run,integrity_path):
    require('torch' not in sys.modules,'Model runtime unexpectedly imported')
    fixture_report=fixtures()
    integrity=read(integrity_path)
    require(integrity.get('audit_passed') is True or integrity.get('passed') is True or str(integrity.get('status','')).startswith('passed'),'Independent integrity audit prerequisite not passed')
    run_id=integrity['run_id'];require(run_id=='correction_a2_v01_20261106T042846_230358Z','Unexpected A2 run identity')
    config_path=ROOT/'protocol/correction_a2_execution_v01.json';require(record(config_path)['sha256']==CONFIG_SHA,'Frozen execution configuration changed')
    config=read(config_path)
    for name,item in config['frozen_files'].items():check(safe(ROOT,name),item)
    ref_path=safe(ROOT,config['reference']['path']);check(ref_path,config['reference']);ref=read(ref_path)
    require(ref['status']=='frozen_read_only_original_reference' and ref['historical_predictions_only'] is True and ref['new_predictions_generated'] is False and ref['source_native_prediction_arrays']==14,'Wrong historical-reference role')
    for name,item in ref['files'].items():check(safe(ROOT,name),item)
    data_path=safe(ROOT,config['source_data_manifest']['path']);check(data_path,config['source_data_manifest']);source_data=read(data_path)
    require(ref['source_data_manifest']==config['source_data_manifest'],'Old/new source manifest mismatch')
    batch=read(run/'scientific/batch_result.json')
    require(batch['batch_run_id']==run_id and batch['all_a2_cells_validated_before_scoring'] is True and batch['seed_sensitivity_gate_applied'] is False and 'engineering_gate_passed' not in batch,'Wrong batch/hidden seed passgate')
    all_tables={name:[] for name in TABLE_COUNTS};bindings=[];inventory=[];pairs=[]
    for g,sourcekey in ((0,'world_03'),(1,'world_04')):
        old=ref['worlds'][sourcekey];source=next(w for w in source_data['worlds'] if w['world_key']==sourcekey)
        selected=[w for w in config['worlds'] if w['group_level']==g]
        require(len(selected)==1 and selected[0]['repeat_id']=='seed2','Wrong new-seed cell population');world=selected[0]
        evpath=safe(ROOT,old['dataset_dir']+'/evaluation.npz');evrecord=check(evpath,config['frozen_files'][str(evpath.relative_to(ROOT))])
        with np.load(evpath,allow_pickle=False) as a:
            require(set(a.files)=={'pre_context','pre_target','post_context','post_target','repeat_context','repeat_target','assigned_target','scale_lag7_fixed_pre_context'},'Evaluation fields differ');arrays={k:a[k].copy() for k in a.files}
        target=np.stack([arrays[p+'_target'] for p in PERIODS]);scale=arrays['scale_lag7_fixed_pre_context']
        require(target.dtype==np.float32 and target.shape==(3,64,16) and np.isfinite(target).all() and scale.dtype==np.float32 and scale.shape==(64,) and np.isfinite(scale).all() and (scale>0).all(),'Target/scale shape/dtype differs')
        computed_scale=np.mean(np.abs(arrays['pre_context'][:,7:]-arrays['pre_context'][:,:-7]),axis=1).astype(np.float32)
        require(bitwise(computed_scale,scale),'Fixed pre-context lag7 scale changed')
        assignment_path=safe(ROOT,old['dataset_dir']+'/assignments.npz');assignment_record=check(assignment_path,config['frozen_files'][str(assignment_path.relative_to(ROOT))])
        with np.load(assignment_path,allow_pickle=False) as a:
            masks={m:a['original_Z' if m=='E_original' else m].copy() for m in ARMS if m!='C'}
        masks['C']=np.zeros(64,dtype=np.int8)
        pred={'original':{},'seed2':{}};states={'original':{},'seed2':{}};train_states={'original':{},'seed2':{}};old_training={}
        for m in MODELS:
            item=old['models'][m];p=safe(ROOT,item['prediction']['path']);pred['original'][m]=load_prediction(p,item['prediction'])
            ev=read(safe(ROOT,item['evaluation_result']['path']))
            require(ev['status']=='passed' and ev['policy_id']==m and ev['world_id']==old['world_id'] and ev['training_seed']==old['training_seed']==2275522031 and ev['data_seed']==old['data_seed']==3842651779 and ev['data_manifest_sha256']==config['source_data_manifest']['sha256'] and ev['evaluation_model_state_sha256']==item['evaluation_state_sha256'] and ev['model_origin']==('frozen_base' if m=='F' else 'fresh_trained_policy'),'Original prediction source/seed/state differs')
            states['original'][m]=ev['evaluation_model_state_sha256']
            if m in ARMS:
                tr=read(safe(ROOT,item['training_result']['path']));require(tr['clone_final_state_sha256']==states['original'][m]==item['training_state_sha256'],'Old training/reload fingerprint differs');old_training[m]=tr;train_states['original'][m]=tr['clone_final_state_sha256']
            else:require(item['training_result'] is None and item['training_state_sha256'] is None,'Frozen F has training record')
            inventory.append(dict(G=g,seed_label='original',model=m,path=str(p.relative_to(ROOT)),file=record(p),array=array_record(pred['original'][m])))
        cell=safe(run,'scientific/'+world['world_key']);completion=read(cell/'completion.json');scored=read(cell/'result.json')
        for key in ('base_world','group_level','data_seed'):
            require(world[key]==old[key]==source[key]==completion[key]==scored[key],'Source equality failed '+key)
        require(world['source_training_seed']==old['training_seed']==source['training_seed']==2275522031 and world['training_seed']==completion['training_seed']==scored['training_seed']==3102646579,'Declared training/sampler seeds differ')
        require(world['source_world_key']==old['world_key']==source['world_key']==completion['source_world_key']==sourcekey and world['source_world_id']==old['world_id']==source['world_id']==completion['source_world_id'] and world['source_dataset_dir']==old['dataset_dir']==source['dataset_dir'] and completion['new_generated_world'] is False and completion['reused_source_inputs'] is True,'Historical/new input identity conflated')
        for m in MODELS:
            ev=read(cell/'evaluation'/m/'result.json')
            require(ev['status']=='passed' and ev['world_key']==world['world_key'] and ev['world_id']==world['world_id'] and ev['repeat_id']=='seed2' and ev['source_world_key']==sourcekey and ev['source_world_id']==old['world_id'] and ev['policy_id']==m and ev['training_seed']==ev['training_rng_seed']==3102646579 and ev['source_training_seed']==ev['training_data_seed']==ev['data_sampler_seed']==2275522031 and ev['data_seed']==3842651779 and ev['data_manifest_sha256']==config['source_data_manifest']['sha256'] and ev['execution_config_sha256']==CONFIG_SHA and ev['model_origin']==('frozen_base' if m=='F' else 'fresh_trained_policy'),'New source/seed/reload identity differs')
            item=completion['prediction_provenance'][m]
            require(item==scored['prediction_provenance'][m] and item['path']==f'evaluation/{m}/predictions.npz' and item['source']==('fresh_frozen_base_evaluation' if m=='F' else 'fresh_audited_policy_training_and_evaluation'),'Fresh result provenance differs')
            p=cell/item['path'];validate_source_role(item['source'],str(p),str(safe(ROOT,old['models'][m]['prediction']['path'])))
            check(p,ev['artifacts']['predictions.npz']);pred['seed2'][m]=load_prediction(p,item)
            states['seed2'][m]=ev['evaluation_model_state_sha256'];require(states['seed2'][m]==completion['evaluation_model_state_sha256_per_model'][m]==scored['evaluation_model_state_sha256_per_model'][m],'New evaluation state fingerprint differs')
            if m in ARMS:
                tr=read(cell/'arms'/m/'result.json');expected=dict(old_training[m]['configuration'],seed=3102646579)
                require(tr['configuration']==expected and expected['data_seed']==2275522031 and tr['training_seed']==3102646579 and tr['clone_final_state_sha256']==states['seed2'][m],'Training configuration changed beyond the RNG seed')
                train_states['seed2'][m]=tr['clone_final_state_sha256']
            inventory.append(dict(G=g,seed_label='seed2',model=m,path=str(p.relative_to(ROOT)),file=record(p),array=array_record(pred['seed2'][m])))
            pairs.append(dict(G=g,model=m,full_native_prediction_bitwise_equal=bitwise(pred['original'][m],pred['seed2'][m]),evaluation_state_sha256_equal=states['original'][m]==states['seed2'][m],trained_state_sha256_equal=(train_states['original'][m]==train_states['seed2'][m]) if m in ARMS else None,original_state_sha256=states['original'][m],seed2_state_sha256=states['seed2'][m]))
        bindings.append(dict(G=g,source_world_key=sourcekey,source_training_seed=2275522031,training_rng_seed=3102646579,data_sampler_seed=2275522031,data_generation_seed=3842651779,training_configuration_changed_only_in_seed=True,old_new_source_dataset_exactly_equal=True,evaluation_archive=evrecord,assignment_archive=assignment_record,target=array_record(target),scale=array_record(scale),P0_state_support_overall=16,P0_state_support_per_family=4))
        tables=reconstruct(pred,target,scale,states,masks,g)
        for name,rows in tables.items():all_tables[name].extend(rows)
        check(evpath,evrecord);check(assignment_path,assignment_record)
    wanted_summary=summary(all_tables);summary_error=compare_tree({k:batch[k] for k in wanted_summary},wanted_summary)
    checks={};outputs={};json_total=csv_total=0
    for name,rows in all_tables.items():
        actual=batch['comparison_rows'] if name=='seed_comparisons' else batch['diagnostic_rows'][name]
        jc=compare_rows(name,actual,rows)
        tablepath=run/'scientific'/(name+'.csv')
        check(tablepath,batch['comparison_table'] if name=='seed_comparisons' else batch['diagnostic_tables'][name+'.csv'])
        with tablepath.open(newline='') as f:cc=compare_rows(name,list(csv.DictReader(f)),rows,csv_mode=True)
        checks[name]=dict(json=jc,csv=cc,production_table=record(tablepath));json_total+=sum(jc['float_fields_checked'].values());csv_total+=sum(cc['float_fields_checked'].values())
        outputs[name]=ROOT/('evidence/CORRECTION_A2_INDEPENDENT_'+name.upper()+'_v01.csv')
    require(len(inventory)==28 and len(pairs)==14 and len(bindings)==2,'Wrong native array/source denominator')
    require('torch' not in sys.modules and not any(x in sys.modules for x in ('correction_a2_scoring_v01','aggregate_correction_a2_v01','run_correction_a2_v01')),'Production/model module imported')
    focus=[r for r in all_tables['seed_comparisons'] if r['primary_sensitivity_focus']]
    focus_maxima=[]
    for g in (0,1):
        for scope in SCOPES:
            focus_maxima.append(dict(G=g,scope=scope,maximum_policy_seed_loss_rms=max(r['loss_difference_rms'] for r in focus if r['G']==g and r['scope']==scope),maximum_C_adjusted_policy_seed_change_rms=max(r['loss_difference_rms'] for r in all_tables['policy_seed_changes'] if r['G']==g and r['scope']==scope and r['period']=='pre' and r['metric']=='scaled_mae'),maximum_P0_observed_state_seed_change_rms=max(r['loss_difference_rms'] for r in all_tables['p0_state_seed_changes'] if r['G']==g and r['scope']==scope and r['period']=='pre' and r['metric']=='scaled_mae')))
    result=dict(status='passed_independent_A2_five_table_native_prediction_reconstruction',audit_passed=True,created_utc=datetime.now(timezone.utc).isoformat(),run_id=run_id,audit_script=record(Path(__file__)),prerequisite_integrity_audit=dict(path=str(integrity_path.relative_to(ROOT)),**record(integrity_path)),execution_config=record(config_path),original_reference_manifest=record(ref_path),production_batch=record(run/'scientific/batch_result.json'),scorer_implementation='Independent Python float and math.fsum scalar arithmetic; no production scorer/runtime imports',numerical_validation_tolerance=dict(relative=1e-12,absolute=1e-12),fixture_results=fixture_report,table_checks=checks,json_float_fields_checked=json_total,csv_float_fields_checked=csv_total,identity_and_nonnumeric_fields_checked=sum(x[mode]['identity_and_nonnumeric_values_checked'] for x in checks.values() for mode in ('json','csv')),maximum_absolute_float_difference=max(x[mode]['maximum_absolute_float_difference'] for x in checks.values() for mode in ('json','csv')),summary_maximum_absolute_float_difference=summary_error,original_native_arrays=14,new_native_arrays=14,total_native_prediction_scalars=28*3*64*16,native_prediction_full_array_pair_count=14,trained_state_pair_count=12,unchanged_native_prediction_arrays=sum(x['full_native_prediction_bitwise_equal'] for x in pairs),unchanged_trained_state_hashes=sum(x['trained_state_sha256_equal'] is True for x in pairs if x['model'] in ARMS),unchanged_F_prediction_arrays=sum(x['full_native_prediction_bitwise_equal'] for x in pairs if x['model']=='F'),source_seed_target_scale_bindings=bindings,prediction_array_inventory=inventory,model_state_and_prediction_pairs=pairs,pre_scaled_focus_maxima=focus_maxima,independent_table_files={k:str(p.relative_to(ROOT)) for k,p in outputs.items()},models_loaded=False,inference_executed=False,production_scorer_imported=False,new_experiment_prepared_or_started=False,original_efficacy_gate_unchanged=True,**wanted_summary)
    require(not OUT.exists() and all(not p.exists() for p in outputs.values()),'Independent evidence already exists; do not overwrite')
    for name,rows in all_tables.items():
        with outputs[name].open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result['independent_table_fingerprints']={k:record(p) for k,p in outputs.items()}
    with OUT.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','run_id','json_float_fields_checked','csv_float_fields_checked','maximum_absolute_float_difference','maximum_pre_scaled_trained_seed_loss_rms','unchanged_native_prediction_arrays','unchanged_F_prediction_arrays','unchanged_trained_state_hashes','pre_scaled_focus_maxima')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixtures-only',action='store_true');p.add_argument('--run',type=Path,default=ROOT/'evidence/colab_correction_a2_completed_v01');p.add_argument('--integrity',type=Path,default=ROOT/'evidence/CORRECTION_A2_RESULT_INTEGRITY_v01.json');a=p.parse_args()
    if a.fixtures_only:print(json.dumps(fixtures(),indent=2))
    else:audit(a.run.resolve(),a.integrity.resolve())
