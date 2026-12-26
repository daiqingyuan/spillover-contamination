"""Deep-check one B worker's six cells without computing scientific diagnostics.

The independent local master must verify both workers before loading saved arrays
for repeat or remote-allocation comparisons. This module loads arrays only for
unscored native shape/finite/provenance integrity checks.
"""
import argparse
from datetime import datetime,timezone
import importlib
import json
from pathlib import Path
from aggregate_complement_policy_v01 import finite_tree

ROOT=Path(__file__).resolve().parents[1]
ARMS=tuple(f'P_{panel}{k}' for panel in ('A','B') for k in range(4))
MODELS=('F',)+ARMS

def require(ok,message):
    if not ok:raise RuntimeError(message)

def runtime():return importlib.import_module('run_correction_b_v01')

def stamp(value):
    t=datetime.fromisoformat(value);require(t.tzinfo is not None,'Stage timestamp needs timezone');return t

def environment(result):
    return {k:result[k] for k in ('versions','platform','precision','cuda_device_probe','historical_environment_contract')}

def verify_world(results_dir,config_path,key,require_saved=False):
    rt=runtime();c=rt.load_world_config(config_path,key);directory=Path(results_dir).absolute()/key
    require(directory.is_dir() and directory.resolve()==directory,'B cell absent or redirected')
    for stage,expected in [('arms',ARMS),('evaluation',MODELS)]:
        require((directory/stage).is_dir() and {p.name for p in (directory/stage).iterdir() if p.is_dir()}==set(expected),
                'Missing/extra B policies: '+stage)
    identity=rt.stage_identity(config_path,c)
    require(identity['world_key']==key and identity['world_id']=='correction_b_v01_'+key
        and identity['source_world_key'] in ('world_03','world_04')
        and identity['source_world_id']=='spillover_correction_v01_'+identity['source_world_key']
        and identity['new_generated_world'] is False and identity['reused_source_inputs'] is True,'B new/source identity differs')
    preflight=rt.verify_preflight(directory,identity)
    completed={model:rt.validate_completed_policy(directory,model,c,identity) for model in MODELS}
    require(completed['F']['training'] is None and completed['F']['evaluation']['model_origin']=='frozen_base',
            'F must be freshly evaluated frozen base')
    gpu=preflight['batch_gpu_name'];require(gpu in rt.ALLOWED_GPUS,'Unreviewed GPU')
    for model,value in completed.items():
        for stage in ('training','evaluation'):
            if value[stage] is not None:
                h=value[stage]['historical_environment_contract']
                require(h['cuda_device_name']==h['batch_gpu_name']==gpu,'Worker stages used different GPU models')
    previous=stamp(preflight['created_utc']);f=completed['F']['evaluation']
    require(previous<=stamp(f['created_utc'])<=stamp(f['finished_utc']),'F chronology differs');previous=stamp(f['finished_utc'])
    require(len(c['arm_order'])==8 and set(c['arm_order'])==set(ARMS),'B eight-policy order differs')
    for arm in c['arm_order']:
        value=completed[arm]
        require(value['training'] is not None and value['evaluation']['model_origin']=='fresh_trained_policy',
                'Old prediction substituted for new B policy')
        times=[stamp(value[s][k]) for s,k in [('training','created_utc'),('training','finished_utc'),('evaluation','created_utc'),('evaluation','finished_utc')]]
        require(previous<=times[0] and times==sorted(times),'B train/evaluate chronology differs');previous=times[-1]
    provenance={}
    for model,value in completed.items():
        path=Path(value['prediction_file']).absolute()
        require(path==directory/'evaluation'/model/'predictions.npz' and path.resolve()==path,'B prediction escaped cell')
        rt.verify_record(path,value['prediction_record'])
        provenance[model]=dict(path=str(path.relative_to(directory)),source='fresh_frozen_base_evaluation' if model=='F' else
            'fresh_audited_policy_training_and_evaluation',**rt.record(path))
    result=dict(identity)
    result.update(status='passed',batch_run_id=preflight['batch_run_id'],batch_gpu_name=gpu,
        independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False,
        new_generated_world=False,reused_source_inputs=True,independent_base_worlds=1,new_independent_base_worlds=0,
        cell_not_independent_of_other_seeds_repeats_or_G=True,new_policy_count=8,evaluation_model_count=9,
        arm_order=c['arm_order'],training_seed=c['training']['seed'],
        started_utc=preflight['created_utc'],finished_utc=completed[c['arm_order'][-1]]['evaluation']['finished_utc'],
        actual_optimizer_updates_per_policy={p:96 for p in ARMS},actual_evaluation_forwards_per_model={p:24 for p in MODELS},
        actual_canonical_windows_per_policy={p:128 for p in ARMS},actual_canonical_labels_per_policy={p:2048 for p in ARMS},
        final_model_weights_saved=True,model_predictions_saved=True,effect_metrics_computed=False,
        comparison_metrics_computed=False,diagnostic_metrics_computed=False,
        scoring_deferred_until_both_workers_locally_validated=True,awaiting_peer_and_local_audit=True,
        parallel_pair_binding=preflight['parallel_pair_binding'],parallel_pair_binding_file=preflight['parallel_pair_binding_file'],
        package_receipt_file=preflight['package_receipt_file'],aggregator_sha256=rt.file_hash(__file__),
        prediction_provenance=provenance,evaluation_model_state_sha256_per_model={m:completed[m]['evaluation']['evaluation_model_state_sha256'] for m in MODELS},
        runtime_environment_per_model={m:environment(completed[m]['evaluation']) for m in MODELS},
        arm_result_files={m:rt.record(directory/'arms'/m/'result.json') for m in ARMS},
        evaluation_result_files={m:rt.record(directory/'evaluation'/m/'result.json') for m in MODELS})
    require(finite_tree(result),'Nonfinite B completion')
    if require_saved:require(rt.read_json(directory/'completion.json')==result,'Saved B completion differs from actual evidence')
    return result

def aggregate(results_dir,config_path):
    rt=runtime();config=rt.validate_execution_config(config_path);order=config['world_order'];folder=Path(results_dir).absolute()
    require(len(order)==6 and len(set(order))==6 and {p.name for p in folder.iterdir() if p.is_dir()}==set(order),
            'Exact complete six-cell worker cohort required')
    require(folder.name.startswith(config['run_prefix']) and folder.resolve()==folder,'Wrong B worker run')
    require(not (folder/'batch_result.json').exists() and not any((folder/k/'result.json').exists() for k in order),
            'No B worker completion replay')
    complete=[verify_world(folder,config_path,k,require_saved=True) for k in order]
    require(len({c['batch_run_id'] for c in complete})==len({c['batch_gpu_name'] for c in complete})==1
        and complete[0]['batch_run_id']==folder.name,'Mixed worker batch/GPU')
    for left,right in zip(complete,complete[1:]):
        require(stamp(left['finished_utc'])<=stamp(right['started_utc']),'B worker cell execution order differs')
    binding=rt.validate_parallel_binding(folder,config)
    require(all(c['parallel_pair_binding']==binding for c in complete),'B cells disagree on peer binding')
    result=dict(status='passed',execution_id=config['execution_id'],experiment_id='correction_b_v01',
        worker_id=config['worker_id'],repeat_id=rt.WORKER_REPEATS[config['worker_id']],batch_run_id=folder.name,
        batch_gpu_name=complete[0]['batch_gpu_name'],created_utc=datetime.now(timezone.utc).isoformat(),
        world_count=6,completed_worlds=6,training_cells=6,new_policy_count=48,evaluation_model_count=54,
        actual_total_optimizer_updates=4608,actual_total_evaluation_forwards=1296,
        actual_total_canonical_windows=6144,actual_total_canonical_labels=98304,actual_total_fragment_presentations=36864,
        final_weight_files=48,weight_bytes=22846241664,independent_base_worlds=1,new_independent_base_worlds=0,
        new_generated_world=False,reused_source_inputs=True,independent_validation_design=False,development_only=True,
        statistical_confirmation_claimed=False,world_order=order,worlds=complete,parallel_pair_binding=binding,
        parallel_pair_binding_file=rt.record(folder/'parallel_pair_binding.json'),package_receipt_file=rt.record(folder/'package_receipt.json'),
        effect_metrics_computed=False,comparison_metrics_computed=False,diagnostic_metrics_computed=False,
        all_worker_cells_validated_unscored=True,scoring_deferred_until_both_workers_locally_validated=True,
        awaiting_peer_and_local_audit=True,final_correction_analysis=False,automatic_next_experiment=False,
        execution_config_sha256=rt.file_hash(config_path),runner_sha256=rt.file_hash(ROOT/'scripts/run_correction_b_v01.py'),
        aggregator_sha256=rt.file_hash(__file__),new_model_execution_by_aggregator=False)
    require(finite_tree(result),'Nonfinite B worker completion');return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--results-dir',type=Path,required=True);parser.add_argument('--world')
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    folder=args.results_dir.absolute();target=folder/args.world/'completion.json' if args.world else folder/'batch_result.json'
    require(args.output.absolute()==target and target.resolve()==target and not target.exists(),'Invalid/replayed B output')
    result=verify_world(folder,args.config,args.world) if args.world else aggregate(folder,args.config)
    if not args.world:
        for row in result['worlds']:runtime().write_json(folder/row['world_key']/'result.json',row)
    runtime().write_json(target,result)
    print(json.dumps(dict(status='passed',diagnostic_metrics_computed=False,awaiting_peer_and_local_audit=True,
        worker_id=result['worker_id'],automatic_next_experiment=False)))

if __name__=='__main__':main()
