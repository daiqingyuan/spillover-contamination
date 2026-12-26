"""Validate fresh four-arm worlds, then score exactly one complete unseen batch.

World completion contains no effect score. All eight frozen worlds must pass
deep evidence validation before any scientific score is computed or published.
No model loading, inference, fitting, resampling, or outcome-based selection.
"""
import argparse
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path

import numpy as np
from aggregate_complement_policy_v01 import finite_tree
from spillover_correction_observable_v01 import prediction_losses, state_indices, ALLOWED, PERIODS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'protocol/spillover_correction_execution_v01_part1.json'
ARMS = ('C','E_original','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3')
MODELS = ('F',)+ARMS
POLICIES = ARMS[1:]
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
METRICS = ('scaled_mae', 'mae')
EXPECTED_WORLD_KEYS = ['world_'+str(i).zfill(2) for i in range(1,9)]


def require(condition, message):
    if not condition: raise RuntimeError(message)


def runtime():
    return importlib.import_module('run_spillover_correction_v01')


def stamp(value):
    parsed=datetime.fromisoformat(value)
    require(parsed.tzinfo is not None, 'Stage timestamp must have a timezone')
    return parsed


def verify_world(results_dir, config_path, key, require_saved=False):
    rt=runtime();c=rt.load_world_config(config_path,key)
    directory=Path(results_dir).absolute()/key
    require(directory.is_dir() and directory.resolve()==directory, 'World directory absent or redirected')
    for stage,expected in [('arms',ARMS),('evaluation',MODELS)]:
        require((directory/stage).is_dir() and {p.name for p in (directory/stage).iterdir() if p.is_dir()}==set(expected),
                'Required fresh nine arms/ten evaluations differ: '+stage)
    identity=rt.stage_identity(config_path,c)
    require(identity['world_key']==key and identity['world_id']==identity['source_world_id']=='spillover_correction_v01_'+key
            and identity['new_generated_world'] is True, 'Fresh world identity differs')
    preflight=rt.verify_preflight(directory,identity)
    completed={model:rt.validate_completed_policy(directory,model,c,identity) for model in MODELS}
    require(completed['F']['training'] is None and completed['F']['evaluation']['model_origin']=='frozen_base',
            'F must be a freshly evaluated frozen base, never a trained or historical prediction')
    batch_gpu_name=preflight['batch_gpu_name']
    require(batch_gpu_name in rt.ALLOWED_GPUS,'Unreviewed batch GPU')
    for model,evidence in completed.items():
        for stage in ('training','evaluation'):
            if evidence[stage] is not None:
                actual=evidence[stage]['historical_environment_contract']
                require(actual['batch_gpu_name']==actual['cuda_device_name']==batch_gpu_name,
                    'World stages used different GPU models')
    previous=stamp(preflight['created_utc'])
    f=completed['F']['evaluation']
    require(previous<=stamp(f['created_utc'])<=stamp(f['finished_utc']), 'F evaluation chronology differs')
    previous=stamp(f['finished_utc'])
    require(len(c['arm_order'])==9 and set(c['arm_order'])==set(ARMS), 'Nine-arm order differs')
    for arm in c['arm_order']:
        evidence=completed[arm]
        require(evidence['training'] is not None and evidence['evaluation']['model_origin']=='fresh_trained_policy',
                'Required contemporaneous trained policy is missing')
        times=[stamp(evidence[stage][field]) for stage,field in [('training','created_utc'),('training','finished_utc'),
                                                                ('evaluation','created_utc'),('evaluation','finished_utc')]]
        require(previous<=times[0] and times==sorted(times), 'Training/evaluation order differs: '+arm)
        previous=times[-1]
    records={}
    for model in MODELS:
        path=Path(completed[model]['prediction_file']).absolute()
        require(path==directory/'evaluation'/model/'predictions.npz' and path.resolve()==path,
                'Prediction belongs to another directory/run/model')
        rt.verify_record(path,completed[model]['prediction_record'])
        records[model]=dict(path=str(path.relative_to(directory)),source='fresh_frozen_base_evaluation' if model=='F' else 'fresh_audited_policy_training_and_evaluation',
                            **rt.record(path))
    result=dict(identity)
    result.update(status='passed',batch_run_id=preflight['batch_run_id'],batch_gpu_name=batch_gpu_name,world_key=key,
        independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False,
        old_development_worlds_included=0,new_generated_world=True,independent_base_worlds=1,cell_not_independent_of_paired_G=True,
        new_policy_count=9,evaluation_model_count=10,arm_order=c['arm_order'],training_seed=c['training']['seed'],
        started_utc=preflight['created_utc'],finished_utc=completed[c['arm_order'][-1]]['evaluation']['finished_utc'],
        actual_optimizer_updates_per_policy={arm:96 for arm in ARMS},
        actual_evaluation_forwards_per_model={model:24 for model in MODELS},
        actual_canonical_windows_per_policy={arm:0 if arm=='C' else 128 for arm in ARMS},
        actual_canonical_labels_per_policy={arm:0 if arm=='C' else 2048 for arm in ARMS},
        final_model_weights_saved=True,model_predictions_saved=True,effect_metrics_computed=False,
        scoring_deferred_until_all_part_cells_validated=True,
        aggregator_sha256=rt.file_hash(__file__),prediction_provenance=records,
        arm_result_files={arm:rt.record(directory/'arms'/arm/'result.json') for arm in ARMS},
        evaluation_result_files={model:rt.record(directory/'evaluation'/model/'result.json') for model in MODELS})
    require(finite_tree(result),'Nonfinite completion metadata')
    if require_saved:require(rt.read_json(directory/'completion.json')==result,'Saved world completion differs from fresh evidence validation')
    return result

def verify_candidate_seal(folder,config,completions):
    rt=runtime();seal=rt.read_json(folder/'candidate_seal.json')
    require(seal['status']=='passed' and seal['batch_run_id']==folder.name and seal['part_id']==config['part_id']
        and seal['config_sha256']==rt.file_hash(ROOT/f"protocol/spillover_correction_execution_v01_part{config['part_id']}.json")
        and seal['C_or_F_prediction_access'] is False and seal['reference_scoring_started'] is False
        and seal['prediction_allowlist']==list(ALLOWED) and seal['prediction_array_count']==24,'Candidate seal invalid')
    require(set(seal['candidates'])==set(config['world_order']),'Incomplete candidate seal')
    rt.verify_record(ROOT/'scripts/spillover_correction_observable_v01.py',seal['candidate_code'])
    expected_inputs={};candidates={}
    for c in completions:
        k=c['world_key'];w=next(w for w in config['worlds'] if w['world_key']==k)
        path=folder/k/'candidate.json';rt.verify_record(path,seal['candidates'][k]);v=rt.read_json(path)
        require(v['status']=='sealed_candidate' and v['world_key']==k and v['batch_run_id']==folder.name
            and v['prediction_models']==list(ALLOWED) and v['C_or_F_prediction_access'] is False
            and v['config_sha256']==seal['config_sha256'] and v['candidate_code']==seal['candidate_code'],'Wrong candidate identity')
        rt.verify_record(folder/k/'completion.json',v['completion'])
        require(stamp(c['finished_utc'])<=stamp(seal['created_utc']),'Candidate seal predates completion')
        for name in ['evaluation.npz','assignments.npz']:
            p=w['dataset_dir']+'/'+name;expected_inputs[p]=config['frozen_files'][p];rt.verify_record(ROOT/p,expected_inputs[p])
        for model in ALLOWED:
            p=k+f'/evaluation/{model}/predictions.npz';item=c['prediction_provenance'][model]
            expected_inputs[p]={n:item[n] for n in ('bytes','sha256')};rt.verify_record(folder/p,expected_inputs[p])
        candidates[k]=v
    require(seal['inputs']==expected_inputs,'Candidate input allowlist/fingerprints differ')
    return candidates

def mapping_discrepancies(loss,masks):
    idx=state_indices(masks);u=np.arange(64);twin=u^1
    panels=np.stack([loss[f'E_P{k}'] for k in range(4)])
    diffs=[]
    for s in range(4):
        reference=panels[idx[s],:,u].T
        policies=('E_block','E_block_complement') if s in (0,3) else ('E_original','E_complement')
        a,b=policies;codes=2*masks[a]+masks[a][twin]
        other=2*masks[b]+masks[b][twin]
        require(np.all((codes==s).astype(int)+(other==s).astype(int)==1),'Missing second same-state policy')
        second=np.where(codes[None,:]==s,loss[a],loss[b])
        diffs.append(second-reference)
    return np.stack(diffs,axis=2)  # period, unit, local state

def score_reference(candidate,losses,masks):
    require(set(losses)==set(MODELS),'All ten models required for validation')
    out={};mapping={};absolute={}
    scopes={'all':np.ones(64,dtype=bool),**{f:np.repeat(np.asarray(FAMILIES)==f,16) for f in FAMILIES}}
    for metric in METRICS:
        a={k:np.asarray(v,dtype=np.float64) for k,v in candidate['values'][metric].items()}
        require(set(a)=={'own','cross','m00','q'} and all(v.shape==(3,64) and np.isfinite(v).all() for v in a.values()),'Malformed sealed candidate')
        loss={m:losses[m][metric] for m in MODELS};C=loss['C']
        require(np.allclose(a['q'],a['own']-a['cross'],atol=1e-12,rtol=1e-12),'Candidate algebra differs')
        diff=mapping_discrepancies(loss,masks);out[metric]={};mapping[metric]={};absolute[metric]={}
        for scope,selected in scopes.items():
            mean=lambda x:float(np.mean(x[selected]))
            delta=mean(a['own'][0]-C[0]);pre=mean(a['q'][0]);local=mean(a['own'][0]-a['m00'][0])
            cross=mean(a['cross'][0]-C[0]);residual=mean(C[0]-a['m00'][0])
            require(np.isclose(pre-delta,-cross,atol=1e-11,rtol=1e-11) and np.isclose(local-delta,residual,atol=1e-11,rtol=1e-11),'Reference bias identity failed')
            did={}
            for name,index in [('low_T',1),('high_T',2)]:
                qpost=mean(a['q'][index]);estimate=pre-qpost
                did[name]=dict(estimate=estimate,bias=estimate-delta,Qpost=qpost)
            out[metric][scope]=dict(reference=delta,pre_only=pre,pre_only_bias=pre-delta,local00=local,
                local00_bias=local-delta,cross_pre=cross,C_minus_M00=residual,original_did=did)
            mapping[metric][scope]={p:dict(rms=float(np.sqrt(np.mean(diff[j,selected,:]**2))),
                mean=float(np.mean(diff[j,selected,:])),max_abs=float(np.max(np.abs(diff[j,selected,:])))) for j,p in enumerate(PERIODS)}
            absolute[metric][scope]={m:{p:float(loss[m][j,selected].mean()) for j,p in enumerate(PERIODS)} for m in MODELS}
    return dict(scores=out,same_state_mapping=mapping,absolute_losses=absolute)

def load_world_losses(folder,c,completion):
    rt=runtime();data=ROOT/c['dataset_dir']
    with np.load(data/'evaluation.npz',allow_pickle=False) as a:ev={k:a[k].copy() for k in a.files}
    masks=rt.validate_evaluation_arrays(ev,c);losses={}
    for model in MODELS:
        item=completion['prediction_provenance'][model];path=folder/c['world_key']/'evaluation'/model/'predictions.npz'
        require(item['path']==f'evaluation/{model}/predictions.npz' and path.resolve()==path,'Wrong prediction location')
        rt.verify_record(path,{k:item[k] for k in ('bytes','sha256')})
        with np.load(path,allow_pickle=False) as a:
            require(set(a.files)=={'median'},'Prediction fields differ')
            losses[model]=prediction_losses(a['median'],ev)
    return losses,masks

def aggregate(results_dir,config_path):
    rt=runtime();config=rt.validate_execution_config(config_path);order=config['world_order']
    folder=Path(results_dir).absolute()
    require(len(set(order))==4 and {p.name for p in folder.iterdir() if p.is_dir()}==set(order),'Exact frozen local cohort required')
    require(not (folder/'batch_result.json').exists() and not any((folder/k/'result.json').exists() for k in order),'No reference score replay')
    completions=[verify_world(folder,config_path,k,require_saved=True) for k in order]
    require(len({c['batch_run_id'] for c in completions})==len({c['batch_gpu_name'] for c in completions})==1,'Mixed batch/GPU')
    for a,b in zip(completions,completions[1:]):require(stamp(a['finished_utc'])<=stamp(b['started_utc']),'Wrong execution order')
    candidates=verify_candidate_seal(folder,config,completions)
    # This timestamp precedes the first C/F loss computation. Unscored integrity
    # validation above may read C/F arrays, never pass them into the candidate.
    reference_started=datetime.now(timezone.utc).isoformat()
    require(stamp(rt.read_json(folder/'candidate_seal.json')['created_utc'])<=stamp(reference_started),'Reference predates seal')
    worlds=[]
    for row in completions:
        k=row['world_key'];c=rt.load_world_config(config_path,k)
        losses,masks=load_world_losses(folder,c,row)
        value=score_reference(candidates[k],losses,masks)
        worlds.append(dict(row,effect_metrics_computed=True,all_part_cells_validated_before_scoring=True,
            candidates_sealed_before_reference_scoring=True,candidate_file=rt.record(folder/k/'candidate.json'),
            completion_file=rt.record(folder/k/'completion.json'),**value))
    result=dict(status='passed',execution_id=config['execution_id'],part_id=config['part_id'],batch_run_id=folder.name,
        batch_gpu_name=worlds[0]['batch_gpu_name'],created_utc=datetime.now(timezone.utc).isoformat(),
        reference_scoring_started_utc=reference_started,candidate_seal=rt.record(folder/'candidate_seal.json'),
        candidates_sealed_before_reference_scoring=True,candidate_code=rt.record(ROOT/'scripts/spillover_correction_observable_v01.py'),
        world_count=4,completed_worlds=4,training_cells=4,independent_base_worlds=2,total_planned_base_worlds=4,
        new_policy_count=36,evaluation_model_count=40,independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False,
        world_order=order,worlds=worlds,actual_total_optimizer_updates=3456,actual_total_evaluation_forwards=960,
        actual_total_canonical_windows=4096,actual_total_canonical_labels=65536,effect_metrics_computed=True,
        all_part_cells_validated_before_scoring=True,per_cell_scores_only=True,final_correction_analysis=False,
        primary_comparison=None,old_development_worlds_included=0,
        execution_config_sha256=rt.file_hash(config_path),runner_sha256=rt.file_hash(ROOT/'scripts/run_spillover_correction_v01.py'),
        aggregator_sha256=rt.file_hash(__file__),confidence_intervals=None,p_values=None,power=None,new_model_execution_by_aggregator=False)
    require(finite_tree(result),'Nonfinite reference scores');return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--world',choices=EXPECTED_WORLD_KEYS);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    folder=a.results_dir.absolute();target=folder/a.world/'completion.json' if a.world else folder/'batch_result.json'
    require(a.output.absolute()==target and target.resolve()==target and not target.exists(),'Invalid/replayed output')
    if a.world:result=verify_world(folder,a.config,a.world)
    else:
        result=aggregate(folder,a.config)
        for row in result['worlds']:runtime().write_json(folder/row['world_key']/'result.json',row)
    runtime().write_json(target,result);print(json.dumps(dict(status='passed',final_correction_analysis=False)))

if __name__=='__main__':main()

