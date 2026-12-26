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
from aggregate_complement_policy_v01 import score_predictions, summarize_metrics, finite_tree

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'protocol/spillover_execution_v02_part1.json'
ARMS = ('C', 'E_original', 'E_complement', 'E_random')
MODELS = ('F',)+ARMS
POLICIES = ('E_original', 'E_complement', 'E_random')
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
METRICS = ('scaled_mae', 'mae')
EXPECTED_WORLD_KEYS = ['world_'+str(i).zfill(2) for i in range(1,17)]


def require(condition, message):
    if not condition: raise RuntimeError(message)


def runtime():
    return importlib.import_module('run_spillover_stress_v02')


def stamp(value):
    parsed=datetime.fromisoformat(value)
    require(parsed.tzinfo is not None, 'Stage timestamp must have a timezone')
    return parsed


def describe(records):
    value=summarize_metrics(records)
    value['inference_scope']='Eight base worlds; G, T, families and policies are dependent within each base world. No statistical confirmation.'
    return value


def direction(mean_difference):
    require(math.isfinite(mean_difference),'Nonfinite primary comparison')
    if mean_difference < 0: return 'direction_reproduced_in_frozen_batch'
    if mean_difference > 0: return 'direction_not_reproduced_in_frozen_batch'
    return 'no_direction_in_frozen_batch'


def verify_world(results_dir, config_path, key, require_saved=False):
    rt=runtime();c=rt.load_world_config(config_path,key)
    directory=Path(results_dir).absolute()/key
    require(directory.is_dir() and directory.resolve()==directory, 'World directory absent or redirected')
    for stage,expected in [('arms',ARMS),('evaluation',MODELS)]:
        require((directory/stage).is_dir() and {p.name for p in (directory/stage).iterdir() if p.is_dir()}==set(expected),
                'Required fresh four arms/five evaluations differ: '+stage)
    identity=rt.stage_identity(config_path,c)
    require(identity['world_key']==key and identity['world_id']==identity['source_world_id']=='spillover_stress_v01_'+key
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
    require(len(c['arm_order'])==4 and set(c['arm_order'])==set(ARMS), 'Four-arm order differs')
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
        independent_validation_design=True,development_only=False,statistical_confirmation_claimed=False,
        old_development_worlds_included=0,new_generated_world=True,independent_base_worlds=1,cell_not_independent_of_paired_G=True,
        new_policy_count=4,evaluation_model_count=5,arm_order=c['arm_order'],training_seed=c['training']['seed'],
        started_utc=preflight['created_utc'],finished_utc=completed[c['arm_order'][-1]]['evaluation']['finished_utc'],
        actual_optimizer_updates_per_policy={arm:96 for arm in ARMS},
        actual_evaluation_forwards_per_model={model:24 for model in MODELS},
        actual_canonical_windows_per_policy={arm:0 if arm=='C' else 128 for arm in ARMS},
        actual_canonical_labels_per_policy={arm:0 if arm=='C' else 2048 for arm in ARMS},
        final_model_weights_saved=True,model_predictions_saved=True,effect_metrics_computed=False,
        scoring_deferred_until_all_eight_worlds_validated=True,
        aggregator_sha256=rt.file_hash(__file__),prediction_provenance=records,
        parallel_binding_file=rt.record(directory/'parallel_binding.json'),
        parallel_pair_shared_sha256=rt.read_json(directory/'parallel_binding.json')['shared_sha256'],
        arm_result_files={arm:rt.record(directory/'arms'/arm/'result.json') for arm in ARMS},
        evaluation_result_files={model:rt.record(directory/'evaluation'/model/'result.json') for model in MODELS})
    require(finite_tree(result),'Nonfinite completion metadata')
    if require_saved:require(rt.read_json(directory/'completion.json')==result,'Saved world completion differs from fresh evidence validation')
    return result


def load_world_predictions(results_dir,c,completion):
    rt=runtime();directory=Path(results_dir).absolute()/c['world_key'];data=ROOT/c['dataset_dir']
    with np.load(data/'evaluation.npz',allow_pickle=False) as archive:ev={k:archive[k].copy() for k in archive.files}
    rt.validate_evaluation_arrays(ev,c)
    with np.load(data/'assignments.npz',allow_pickle=False) as archive:
        require(set(archive.files)=={'original_Z','E_complement','E_random'},'Assignment archive differs')
        masks={'E_original':archive['original_Z'].copy(),'E_complement':archive['E_complement'].copy(),'E_random':archive['E_random'].copy()}
    meta=rt.read_json(data/'C/schedule.json')
    require([unit['unit_id'] for unit in meta['units']]==list(range(64)),'Evaluation unit identity differs')
    families=np.asarray([unit['family'] for unit in meta['units']])
    require(np.array_equal(masks['E_original'],[unit['original_Z'] for unit in meta['units']])
            and np.array_equal(ev['assigned_target'],masks['E_original']),'Original evaluation mask differs')
    predictions={}
    for model in MODELS:
        item=completion['prediction_provenance'][model];path=directory/item['path']
        require(path==directory/'evaluation'/model/'predictions.npz' and path.resolve()==path,'Prediction source escaped this new world')
        rt.verify_record(path,{k:item[k] for k in ('bytes','sha256')})
        with np.load(path,allow_pickle=False) as archive:
            require(set(archive.files)=={'median'},'Unexpected native prediction fields')
            predictions[model]=archive['median'].copy()
    return predictions,ev,masks,families

def score_three_periods(pred,ev,masks,families):
    for a in pred.values():
        require(a.shape==(3,64,16) and a.dtype==np.float32 and np.isfinite(a).all(),'Three-period native prediction malformed')
    scores={}
    for t,index in [('low',1),('high',2)]:
        view={k:v for k,v in ev.items() if not k.startswith('repeat_')}
        if index==2:
            view.update(post_context=ev['repeat_context'],post_target=ev['repeat_target'])
        scores[t]=score_predictions({m:a[[0,index]] for m,a in pred.items()},view,masks,families)
    return scores

def aggregate(results_dir,config_path):
    rt=runtime();config=rt.validate_execution_config(config_path);order=config['world_order']
    folder=Path(results_dir).absolute();keys=set(order)
    require(len(keys)==8 and {p.name for p in folder.iterdir() if p.is_dir()}==keys,'Exact frozen local cohort required')
    require(not (folder/'batch_result.json').exists() and not any((folder/k/'result.json').exists() for k in order),'No score replay')
    completions=[verify_world(folder,config_path,k,require_saved=True) for k in order]
    require(len({w['batch_run_id'] for w in completions})==len({w['batch_gpu_name'] for w in completions})==1,'Mixed batch or GPU')
    for a,b in zip(completions,completions[1:]):require(stamp(a['finished_utc'])<=stamp(b['started_utc']),'Wrong execution order')
    require(len({w['parallel_pair_shared_sha256'] for w in completions})==1,'Cells use different parallel pairs')
    worlds=[]
    for row in completions:
        key=row['world_key'];c=rt.load_world_config(config_path,key)
        predictions,ev,masks,families=load_world_predictions(folder,c,row)
        row=dict(row,effect_metrics_computed=True,all_eight_worlds_validated_before_scoring=True,
            completion_file=rt.record(folder/key/'completion.json'),
            scoring_source_sha256=rt.file_hash(ROOT/'scripts/aggregate_complement_policy_v01.py'),
            pair_scoring_sha256=rt.file_hash(ROOT/'scripts/complement_policy_scoring_v01.py'),
            condition_scores=score_three_periods(predictions,ev,masks,families),confidence_intervals=None,p_values=None,power=None)
        worlds.append(row)
    result=dict(status='passed',execution_id=config['execution_id'],part_id=config['part_id'],batch_run_id=worlds[0]['batch_run_id'],
        parallel_pair_shared_sha256=worlds[0]['parallel_pair_shared_sha256'],
        batch_gpu_name=worlds[0]['batch_gpu_name'],created_utc=datetime.now(timezone.utc).isoformat(),
        world_count=8,completed_worlds=8,training_cells=8,independent_base_worlds=4,total_planned_base_worlds=8,
        new_policy_count=32,evaluation_model_count=40,independent_validation_design=True,development_only=False,statistical_confirmation_claimed=False,
        world_order=order,worlds=worlds,actual_total_optimizer_updates=3072,actual_total_evaluation_forwards=960,
        actual_total_canonical_windows=3072,actual_total_canonical_labels=49152,
        effect_metrics_computed=True,all_eight_worlds_validated_before_scoring=True,per_cell_scores_only=True,
        final_factorial_analysis=False,primary_comparison=None,old_development_worlds_included=0,
        execution_config_sha256=rt.file_hash(config_path),runner_sha256=rt.file_hash(ROOT/'scripts/run_spillover_stress_v02.py'),
        aggregator_sha256=rt.file_hash(__file__),confidence_intervals=None,p_values=None,power=None,new_model_execution_by_aggregator=False)
    require(finite_tree(result),'Nonfinite local scores');return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--world',choices=EXPECTED_WORLD_KEYS);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    folder=a.results_dir.absolute();target=folder/a.world/'completion.json' if a.world else folder/'batch_result.json'
    require(a.output.absolute()==target and target.resolve()==target and not target.exists(),'Invalid/replayed output')
    if a.world:result=verify_world(folder,a.config,a.world)
    else:
        result=aggregate(folder,a.config)
        for row in result['worlds']:runtime().write_json(folder/row['world_key']/'result.json',row)
    runtime().write_json(target,result);print(json.dumps({'status':'passed','final_factorial_analysis':False}))

if __name__=='__main__':main()


