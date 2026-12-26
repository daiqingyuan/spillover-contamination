"""Independent Part 2 arithmetic audit of native predictions; no released scorer.

Reconstruct the sealed six-E candidate before reading C/F/block predictions.
No final four-base gate is calculated; Part 1 is not reread or selected here.
"""
import csv
from datetime import datetime,timezone
import hashlib,json,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'evidence/colab_spillover_correction_part2_completed_v01'
OUT=ROOT/'evidence/SPILLOVER_CORRECTION_PART2_EFFECT_AUDIT_v01.json'
ALLOWED=('E_original','E_complement','E_P0','E_P1','E_P2','E_P3')
MODELS=('F','C','E_original','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3')
PERIODS=('pre','post','repeat');METRICS=('scaled_mae','mae');FAMILIES=('ar1','weekly','level_shift','variance_shift')
INPUTS={};CHECKS=dict(numeric=0,identity=0,maximum_absolute_difference=0.)

def read(path):
    b=path.read_bytes();INPUTS[str(path.relative_to(ROOT))]=hashlib.sha256(b).hexdigest();return json.loads(b)

def arrays(path):
    INPUTS[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}

def require(x,message):
    if not x:raise RuntimeError(message)

def compare(a,b,path=''):
    if isinstance(a,dict):
        require(isinstance(b,dict) and set(a)==set(b),'Keys differ '+path)
        for k in a:compare(a[k],b[k],path+'/'+k)
    elif isinstance(a,(list,tuple)):
        require(isinstance(b,list) and len(a)==len(b),'Length differs '+path)
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
    elif isinstance(a,(int,float,np.integer,np.floating)) and not isinstance(a,bool):
        require(isinstance(b,(int,float)) and not isinstance(b,bool) and np.isfinite(a) and np.isfinite(b),'Nonfinite/type '+path)
        d=abs(float(a)-float(b));CHECKS['numeric']+=1;CHECKS['maximum_absolute_difference']=max(CHECKS['maximum_absolute_difference'],d)
        require(d<=1e-11+1e-11*abs(float(a)),'Numeric mismatch '+path)
    else:
        require(a==b,'Identity mismatch '+path);CHECKS['identity']+=1

def candidate(loss,masks):
    require(set(loss)==set(ALLOWED),'Candidate prediction boundary')
    z=masks['E_original'];require(np.array_equal(masks['E_complement'],1-z),'Complement differs')
    own=np.empty((3,64));cross=own.copy();m00=own.copy()
    for i in range(64):
        selected='E_original' if z[i] else 'E_complement'
        other='E_complement' if z[i] else 'E_original'
        options=[f'E_P{k}' for k in range(4) if masks[f'E_P{k}'][i]==masks[f'E_P{k}'][i^1]==0]
        require(len(options)==1,'Missing/duplicate local 00')
        own[:,i]=loss[selected][:,i];cross[:,i]=loss[other][:,i];m00[:,i]=loss[options[0]][:,i]
    q=(2*z.astype(np.float64)-1)[None,:]*(loss['E_original']-loss['E_complement'])
    return dict(own=own.tolist(),cross=cross.tolist(),m00=m00.tolist(),q=q.tolist())

def reference(c,loss,masks):
    own=np.array(c['own']);cross=np.array(c['cross']);zero=np.array(c['m00']);q=np.array(c['q'])
    scopes={'all':list(range(64)),**{f:list(range(j*16,(j+1)*16)) for j,f in enumerate(FAMILIES)}}
    scores={};mapping={};absolute={}
    for scope,indices in scopes.items():
        avg=lambda xs:float(sum(float(x) for x in xs)/len(indices))
        delta=avg(own[0,indices])-avg(loss['C'][0,indices])
        pre=avg(q[0,indices]);local=pre+avg(cross[0,indices]-zero[0,indices])
        cross_pre=avg(cross[0,indices])-avg(loss['C'][0,indices])
        did={}
        for name,index in [('low_T',1),('high_T',2)]:
            post=avg(q[index,indices]);estimate=pre-post
            did[name]=dict(estimate=estimate,bias=-cross_pre-post,Qpost=post)
        scores[scope]=dict(reference=delta,pre_only=pre,pre_only_bias=-cross_pre,local00=local,
            local00_bias=local-delta,cross_pre=cross_pre,C_minus_M00=avg(loss['C'][0,indices])-avg(zero[0,indices]),original_did=did)
        mapping[scope]={}
        for period_index,period in enumerate(PERIODS):
            differences=[]
            for i in indices:
                for state in range(4):
                    matches=[f'E_P{k}' for k in range(4) if 2*masks[f'E_P{k}'][i]+masks[f'E_P{k}'][i^1]==state]
                    second=[p for p in ('E_original','E_complement','E_block','E_block_complement') if 2*masks[p][i]+masks[p][i^1]==state]
                    require(len(matches)==len(second)==1,'Same-state mapping support differs')
                    differences.append(float(loss[second[0]][period_index,i]-loss[matches[0]][period_index,i]))
            mapping[scope][period]=dict(rms=float(np.sqrt(sum(x*x for x in differences)/len(differences))),mean=sum(differences)/len(differences),max_abs=max(abs(x) for x in differences))
        absolute[scope]={m:{p:avg(loss[m][j,indices]) for j,p in enumerate(PERIODS)} for m in MODELS}
    return scores,mapping,absolute

def self_tests():
    z=np.tile([1,0],32).astype(np.int8);block=np.repeat(np.tile([0,1],16),2).astype(np.int8)
    masks=dict(E_original=z,E_complement=1-z,E_block=block,E_block_complement=1-block)
    for k in range(4):
        codes=(np.arange(32)+k)%4;masks[f'E_P{k}']=np.column_stack((codes//2,codes%2)).ravel().astype(np.int8)
    passed=[]
    for name,direct,neighbor,global_shift in [('null',0,0,0),('direct_only',-.3,0,0),('local_spillover',-.3,-.2,0),('global_shift_failure',-.3,-.2,.4),('opposite_direct',.3,-.2,0)]:
        loss={m:np.repeat((2+direct*a+neighbor*a[np.arange(64)^1]+global_shift*a.mean())[None,:],3,axis=0) for m,a in masks.items()}
        loss.update(C=np.full((3,64),2.),F=np.full((3,64),2.))
        c=candidate({m:loss[m] for m in ALLOWED},masks);s,mp,_=reference(c,loss,masks);x=s['all']
        require(abs(x['local00']-direct)<1e-12 and abs(x['reference']-(direct+global_shift/2))<1e-12,'Analytic local/global fixture')
        require(mp['all']['pre']['rms']==0,'Uniform global effect must escape same-state diagnostic')
        passed.append(name)
    bad=dict(masks);bad['E_P3']=bad['E_P2']
    try:candidate({m:loss[m] for m in ALLOWED},bad)
    except RuntimeError:passed.append('missing_local_state_rejected')
    else:raise RuntimeError('Missing-state fixture failed')
    return passed

def main():
    require(not OUT.exists(),'Preserve existing audit');fixtures=self_tests()
    integrity=read(ROOT/'evidence/SPILLOVER_CORRECTION_PART2_RESULT_INTEGRITY_v01.json')
    require(integrity['status']=='passed_independent_local_nonweight_and_runtime_evidence_integrity','Integrity audit not passed')
    config=read(ROOT/'protocol/spillover_correction_execution_v01_part2.json');batch=read(RUN/'scientific/batch_result.json')
    require(batch['part_id']==2 and batch['final_correction_analysis'] is False and batch['primary_comparison'] is None,'Partial-study scoring boundary')
    prediction_scalars=0;rows=[];candidate_checked_before_reference=[]
    for world in config['worlds']:
        key=world['world_key'];folder=RUN/'scientific'/key;data=ROOT/world['dataset_dir']
        saved=read(folder/'result.json');sealed=read(folder/'candidate.json')
        require(next(w for w in batch['worlds'] if w['world_key']==key)==saved,'Embedded cell scores differ')
        ev=arrays(data/'evaluation.npz');assignment=arrays(data/'assignments.npz')
        masks={('E_original' if k=='original_Z' else k):v for k,v in assignment.items()}
        target=np.stack([ev[p+'_target'] for p in PERIODS]).astype(np.float64);scale=ev['scale_lag7_fixed_pre_context'].astype(np.float64)
        losses={}
        def add_model(model):
            nonlocal prediction_scalars
            raw=arrays(folder/'evaluation'/model/'predictions.npz');require(set(raw)=={'median'},'Prediction archive differs')
            pred=raw['median'];require(pred.shape==(3,64,16) and pred.dtype==np.float32 and np.isfinite(pred).all(),'Native array differs')
            prediction_scalars+=pred.size
            mae=np.sum(np.abs(target-pred.astype(np.float64)),axis=2)/16
            losses[model]=dict(mae=mae,scaled_mae=mae/scale[None,:])
        for model in ALLOWED:add_model(model)
        cand={metric:candidate({m:losses[m][metric] for m in ALLOWED},masks) for metric in METRICS}
        compare(cand,sealed['values'],key+'/candidate_without_C')
        candidate_checked_before_reference.append(key)
        for model in MODELS:
            if model not in losses:add_model(model)
        result=dict(scores={},same_state_mapping={},absolute_losses={})
        for metric in METRICS:
            s,mp,ab=reference(cand[metric],{m:losses[m][metric] for m in MODELS},masks)
            result['scores'][metric]=s;result['same_state_mapping'][metric]=mp;result['absolute_losses'][metric]=ab
            for scope,values in s.items():
                for method,estimate,bias in [('pre_only',values['pre_only'],values['pre_only_bias']),('local00',values['local00'],values['local00_bias'])]:
                    rows.append(dict(world_key=key,base_world=world['base_world'],G=world['group_level'],T='shared_pre',metric=metric,scope=scope,method=method,estimate=estimate,reference=values['reference'],bias=bias))
                for t,did in values['original_did'].items():rows.append(dict(world_key=key,base_world=world['base_world'],G=world['group_level'],T=t,metric=metric,scope=scope,method='original_did',estimate=did['estimate'],reference=values['reference'],bias=did['bias']))
        for name in result:compare(result[name],saved[name],key+'/'+name)
    require(prediction_scalars==122880 and len(rows)==160 and len(candidate_checked_before_reference)==4,'Score denominator differs')
    require('torch' not in sys.modules,'Model runtime imported')
    table=ROOT/'evidence/SPILLOVER_CORRECTION_PART2_EFFECT_ROWS_v01.csv'
    with table.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report=dict(status='passed_independent_part2_candidate_and_reference_reconstruction',verified_utc=datetime.now(timezone.utc).isoformat(),
        run_id=batch['batch_run_id'],independent_base_worlds=2,dependent_training_cells=4,native_prediction_arrays=40,native_prediction_scalars=prediction_scalars,
        checks=CHECKS,analytic_fixtures_passed=fixtures,candidate_recomputed_without_C_before_reference=candidate_checked_before_reference,
        effect_table_rows=len(rows),full_four_base_gate_computed=False,part2_predictions_accessed=True,part1_predictions_accessed=False,new_model_execution=False,
        outcome_direction_used_for_proceed_decision=False,independent_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256=INPUTS)
    with OUT.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='input_sha256'},indent=2))

if __name__=='__main__':main()
