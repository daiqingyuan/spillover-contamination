"""CPU-only global diagnostics after both B workers pass independent local audits."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,csv,hashlib,io,json
import numpy as np
from correction_b_scoring_v01 import POLICIES,MODELS,SEEDS,PERIODS,repeat_comparisons,identity_comparisons,summarize,require

ROOT=Path(__file__).resolve().parents[1]
CONFIGS={w:f'protocol/correction_b_execution_v01_worker{w}.json' for w in (1,2)}
AUDIT_SCHEMA='correction_b_worker_independent_integrity_v01'
WEIGHT_BYTES=475963368

def record(path):
    payload=Path(path).read_bytes()
    return dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
def read(path):return json.loads(Path(path).read_text())
def safe(root,relative):
    require(isinstance(relative,str) and relative and not Path(relative).is_absolute(),'Invalid relative payload')
    p=root/relative
    require(p.absolute()==p.resolve() and p.is_relative_to(root),'Redirected/escaped payload')
    return p
def verify(path,expected):
    require(record(path)=={k:expected[k] for k in ('bytes','sha256')},'Changed payload '+str(path))

def release_bundle_record():
    manifest=read(ROOT/'dist/correction_b_bundle_manifest_v01.json')
    item=manifest['bundle'];path=ROOT/'dist'/item['file'];verify(path,item)
    for relative in list(CONFIGS.values())+['scripts/run_correction_b_v01.py','scripts/aggregate_correction_b_worker_v01.py',
        'scripts/correction_b_scoring_v01.py','scripts/analyze_correction_b_v01.py']:
        verify(ROOT/relative,manifest['source_files'][relative])
    return {k:item[k] for k in ('bytes','sha256')}

def load_delivery(directory,audit_path,worker):
    """Byte checks may precede comparison; no saved arrays are decoded here."""
    directory=Path(directory).absolute();audit_path=Path(audit_path).absolute()
    require(directory==directory.resolve() and audit_path==audit_path.resolve(),'Redirected audit input')
    audit=read(audit_path);cfg_path=ROOT/CONFIGS[worker];cfg=read(cfg_path)
    require(audit['schema']==AUDIT_SCHEMA and audit['audit_passed'] is True
        and audit['worker_id']==worker and audit['completed_worker'] is True,'Independent worker audit missing/failed')
    require(audit['execution_config_sha256']==record(cfg_path)['sha256'],'Audited worker config differs')
    for p,item in cfg['frozen_files'].items():verify(safe(ROOT,p),item)
    require(audit['all_actual_input_batches_verified'] is True
        and audit['all_serialization_reload_chains_verified'] is True
        and audit['remote_weight_current_inventory_verified'] is True,'Independent deep integrity prerequisites failed')
    require(audit['trained_models']==48 and audit['optimizer_updates']==4608
        and audit['evaluated_models']==54 and audit['evaluation_forwards']==1296
        and audit['remote_weight_files']==48 and audit['remote_weight_bytes']==48*WEIGHT_BYTES,'Independent denominator differs')
    count=audit['actual_local_weight_tensors_read']
    require(type(count) is int and 0<=count<=48*170 and isinstance(audit['weight_verification_boundary'],str)
        and bool(audit['weight_verification_boundary'].strip()),'Missing actual local weight-read scope/count')
    backup_path=directory/'backup_manifest.json';batch_path=directory/'scientific/batch_result.json'
    verify(backup_path,audit['backup_manifest']);verify(batch_path,audit['scientific_batch_result'])
    backup=read(backup_path);batch=read(batch_path);run_id=backup['run_id']
    require(run_id==audit['run_id']==batch['batch_run_id'] and run_id.startswith(cfg['run_prefix']),'Worker run binding differs')
    require(all(backup[k] is True for k in ('execution_complete','scientific_result_passed','copy_readback_passed','final_full_readback_passed')),
        'Final complete readback missing')
    require(set(backup['completed_worlds'])==set(backup['world_full_readback_passed'])==set(cfg['world_order']),
        'Missing/extra completed cells')
    weights={p:item for p,item in backup['files'].items() if p.endswith('/final_model/model.safetensors')}
    require(len(weights)==48 and all(x['bytes']==WEIGHT_BYTES for x in weights.values()),'Remote weights incomplete')
    for p,item in backup['files'].items():
        require(item['source_stable_during_copy'] is True,'Unstable remote snapshot')
        if p not in weights:verify(safe(directory,p),item)
    require(batch['status']=='passed' and batch['worker_id']==worker
        and batch['repeat_id']==f'R{worker}' and batch['world_count']==batch['completed_worlds']==6
        and batch['new_policy_count']==48 and batch['evaluation_model_count']==54
        and batch['actual_total_optimizer_updates']==4608 and batch['actual_total_evaluation_forwards']==1296,
        'Unscored worker batch incomplete')
    require(batch['diagnostic_metrics_computed'] is False and batch['effect_metrics_computed'] is False
        and batch['all_worker_cells_validated_unscored'] is True and batch['awaiting_peer_and_local_audit'] is True
        and batch['execution_config_sha256']==record(cfg_path)['sha256'],'Worker was scored prematurely or changed config')
    require(audit['runner_sha256']==batch['runner_sha256']==record(ROOT/'scripts/run_correction_b_v01.py')['sha256']
        and audit['worker_aggregator_sha256']==batch['aggregator_sha256']==record(ROOT/'scripts/aggregate_correction_b_worker_v01.py')['sha256'],
        'Audited execution source differs from frozen local release')
    rows=batch['worlds'];require([x['world_key'] for x in rows]==cfg['world_order'],'Worker cell order differs')
    require(batch['world_order']==cfg['world_order'] and len({x['world_key'] for x in rows})==6,'Duplicate worker cell')
    binding=read(directory/'scientific/parallel_pair_binding.json')
    require(binding==batch['parallel_pair_binding'] and binding['worker_id']==worker
        and binding['own_run_id']==run_id and binding['peer_worker_id']==3-worker
        and binding['status']=='passed_mutual_parallel_binding','Parallel pair binding differs')
    require(audit['bundle_sha256']==binding['bundle_sha256'],'Audited source bundle differs from pair')
    for row,c in zip(rows,cfg['worlds']):
        verify(directory/f"scientific/{c['world_key']}/completion.json",
            backup['files'][f"scientific/{c['world_key']}/completion.json"])
        require(read(directory/f"scientific/{c['world_key']}/result.json")==row,'World result differs from worker batch')
        for field in ('world_key','world_id','worker_id','seed_id','repeat_id','training_seed','source_world_key','source_world_id','group_level'):
            require(row[field]==c[field],'Audited cell identity differs: '+field)
        require(row['parallel_pair_binding']==binding and row['diagnostic_metrics_computed'] is False
            and row['scoring_deferred_until_both_workers_locally_validated'] is True,'World premature comparison or mixed peer')
        require(set(row['prediction_provenance'])==set(row['evaluation_model_state_sha256_per_model'])==set(MODELS),
            'Missing fresh model prediction/state')
        for model,item in row['prediction_provenance'].items():
            require(item['path']==f'evaluation/{model}/predictions.npz'
                and item['source']==('fresh_frozen_base_evaluation' if model=='F' else 'fresh_audited_policy_training_and_evaluation'),
                'Historical prediction cannot enter new B cell')
            prediction=directory/f"scientific/{c['world_key']}"/item['path'];verify(prediction,item)
            require({k:item[k] for k in ('bytes','sha256')}==
                {k:backup['files'][str(prediction.relative_to(directory))][k] for k in ('bytes','sha256')},
                'Prediction backup differs')
    return dict(root=directory,audit_path=audit_path,audit=audit,backup=backup,batch=batch,config=cfg,binding=binding)

def validate_pair(first,second):
    require(first['root']!=second['root'] and first['audit_path']!=second['audit_path'],'Distinct workers and audits required')
    a=first['binding'];b=second['binding']
    require(a['peer_run_id']==b['own_run_id'] and b['peer_run_id']==a['own_run_id'],'Nonreciprocal worker pair')
    require(a['pair_identity']==b['pair_identity'] and a['pair_id']==b['pair_id'],'Mixed parallel cohorts')
    configs={w:record(ROOT/CONFIGS[w])['sha256'] for w in (1,2)}
    expected=dict(experiment_id='correction_b_v01',design_sha256=first['config']['design']['sha256'],
        bundle_sha256=a['bundle_sha256'],gpu_name='NVIDIA A100-SXM4-80GB',driver_version='580.82.07',
        workers=[dict(worker_id=w,run_id=x['binding']['own_run_id'],config_sha256=configs[w])
            for w,x in ((1,first),(2,second))])
    require(a['pair_identity']==expected,'Unexpected pair design/package/environment/config')
    digest=hashlib.sha256(json.dumps(expected,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    require(a['pair_id']==digest and b['bundle_sha256']==a['bundle_sha256'],'Pair canonical fingerprint differs')
    require(a['bundle_sha256']==release_bundle_record()['sha256'],'Pair source ZIP differs from frozen local release')
    require(first['config']['design']==second['config']['design']
        and first['config']['data_manifest']==second['config']['data_manifest'],'Workers use different frozen scientific inputs')

def native(path,expected):
    payload=Path(path).read_bytes()
    require(dict(bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())==
        {k:expected[k] for k in ('bytes','sha256')},'Prediction changed before numeric snapshot')
    with np.load(io.BytesIO(payload),allow_pickle=False) as z:
        require(set(z.files)=={'median'},'Unexpected prediction archive fields');x=z['median'].copy()
    require(x.shape==(3,64,16) and x.dtype==np.float32 and np.isfinite(x).all(),'Invalid native saved median')
    return x

def analyze(worker1_dir,audit1,worker2_dir,audit2):
    # Both complete proof chains must pass before numerical loading of any array.
    first=load_delivery(worker1_dir,audit1,1);second=load_delivery(worker2_dir,audit2,2)
    validate_pair(first,second)
    numerical_loading_started=datetime.now(timezone.utc).isoformat()
    deliveries={1:first,2:second};panels={};fingerprints=[]
    for worker,delivery in deliveries.items():
        for row in delivery['batch']['worlds']:
            key=(row['seed_id'],row['group_level'],row['repeat_id'])
            require(key not in panels,'Duplicate diagnostic block')
            root=delivery['root']/f"scientific/{row['world_key']}"
            predictions={m:native(root/item['path'],item) for m,item in row['prediction_provenance'].items()}
            panels[key]=(predictions,row['evaluation_model_state_sha256_per_model'])
            fingerprints.append(dict(worker_id=worker,world_key=row['world_key'],
                completion=record(root/'completion.json'),predictions={m:{k:p[k] for k in ('bytes','sha256')}
                    for m,p in row['prediction_provenance'].items()},prediction_snapshot='Raw bytes verified once, then decoded from same memory buffer'))
    repeat_rows=[];identity_rows=[]
    for seed in SEEDS:
        for g in (0,1):
            c=next(c for c in first['config']['worlds'] if c['seed_id']==seed and c['group_level']==g)
            directory=ROOT/c['dataset_dir']
            with np.load(directory/'evaluation.npz',allow_pickle=False) as z:
                target=np.stack([z[p+'_target'] for p in PERIODS]);scale=z['scale_lag7_fixed_pre_context'].copy()
            with np.load(directory/'assignments.npz',allow_pickle=False) as z:masks={p:z[p].copy() for p in POLICIES}
            p1,h1=panels[seed,g,'R1'];p2,h2=panels[seed,g,'R2']
            repeat_rows.extend(repeat_comparisons(p1,p2,h1,h2,target,scale,seed,g))
            for repeat in ('R1','R2'):
                identity_rows.extend(identity_comparisons(panels[seed,g,repeat][0],target,scale,masks,seed,g,repeat))
    summary=summarize(repeat_rows,identity_rows)
    return dict(status='completed_global_fixed_composition_diagnostic',created_utc=datetime.now(timezone.utc).isoformat(),
        experiment_id='correction_b_v01',diagnostic_metrics_computed=True,worker_count=2,training_cells=12,
        trained_models=96,optimizer_updates=9216,evaluated_models=108,evaluation_forwards=2592,
        all_workers_independently_validated_before_numeric_loading=True,numerical_loading_started_utc=numerical_loading_started,
        parallel_pair_id=first['binding']['pair_id'],parallel_pair_identity=first['binding']['pair_identity'],
        source_deliveries={str(w):dict(run_id=x['audit']['run_id'],audit=record(x['audit_path']),
            backup_manifest=record(x['root']/'backup_manifest.json'),unscored_batch=record(x['root']/'scientific/batch_result.json'))
            for w,x in deliveries.items()},
        execution_configs={str(w):record(ROOT/CONFIGS[w]) for w in (1,2)},prediction_fingerprints=fingerprints,
        remote_weight_files=96,remote_weight_bytes=96*WEIGHT_BYTES,analysis_weight_tensors_read=0,
        independent_audit_weight_scope={str(w):dict(actual_local_weight_tensors_read=x['audit']['actual_local_weight_tensors_read'],
            boundary=x['audit']['weight_verification_boundary']) for w,x in deliveries.items()},
        analyzer=record(__file__),scorer=record(ROOT/'scripts/correction_b_scoring_v01.py'),
        repeat_rows=repeat_rows,identity_rows=identity_rows,new_model_execution=False,**summary)

def save_result(result,output):
    output=Path(output).absolute();require(output==output.resolve() and not output.exists(),'Refuse output redirect or scoring replay')
    output.mkdir(parents=True)
    for name,key in (('repeat_comparisons.csv','repeat_rows'),('identity_comparisons.csv','identity_rows')):
        rows=result[key]
        with (output/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(result,comparison_tables={name:record(output/name) for name in ('repeat_comparisons.csv','identity_comparisons.csv')})
    with (output/'combined_result.json').open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker1-results',type=Path,required=True);p.add_argument('--worker1-audit',type=Path,required=True)
    p.add_argument('--worker2-results',type=Path,required=True);p.add_argument('--worker2-audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),'Refuse diagnostic replay')
    result=save_result(analyze(a.worker1_results,a.worker1_audit,a.worker2_results,a.worker2_audit),a.output)
    print(json.dumps({k:result[k] for k in ('status','operational_repeat_gate_passed','fixed_composition_identity_gate_passed',
        'identity_interpretation_admissible','diagnostic_joint_gate_passed','automatic_next_experiment')}))
