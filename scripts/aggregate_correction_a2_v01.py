"""Verify both new-seed cells before descriptive paired-seed diagnostics.

No cross-seed difference controls execution success. Historical prediction arrays
are numerically loaded for comparison after both new cells pass deep verification;
frozen input byte hashing may occur earlier.
"""
import argparse
import csv
from datetime import datetime,timezone
import importlib
import json
from pathlib import Path
import numpy as np
from aggregate_complement_policy_v01 import finite_tree
from correction_a2_scoring_v01 import ARMS,MODELS,PERIODS,SCOPES,compare_panel,summarize,require

ROOT=Path(__file__).resolve().parents[1]
CONFIG='protocol/correction_a2_execution_v01.json'
EXPECTED_WORLD_KEYS=('seed2_G0','seed2_G1')

def runtime():return importlib.import_module('run_correction_a2_v01')

def stamp(value):
    t=datetime.fromisoformat(value);require(t.tzinfo is not None,'Stage timestamp must have timezone');return t

def environment(result):
    return {k:result[k] for k in ('versions','platform','precision','cuda_device_probe','historical_environment_contract')}

def verify_world(results_dir,config_path,key,require_saved=False):
    rt=runtime();c=rt.load_world_config(config_path,key);directory=Path(results_dir).absolute()/key
    require(directory.is_dir() and directory.resolve()==directory,'A2 cell absent or redirected')
    for stage,expected in [('arms',ARMS),('evaluation',MODELS)]:
        require((directory/stage).is_dir() and {p.name for p in (directory/stage).iterdir() if p.is_dir()}==set(expected),'Missing/extra A2 policies: '+stage)
    identity=rt.stage_identity(config_path,c)
    require(identity['world_key']==key and identity['world_id']=='correction_a2_v01_'+key
        and identity['source_world_key'] in ('world_03','world_04')
        and identity['source_world_id']=='spillover_correction_v01_'+identity['source_world_key']
        and identity['new_generated_world'] is False and identity['reused_source_inputs'] is True,'A2 repeat/source identity differs')
    preflight=rt.verify_preflight(directory,identity)
    completed={model:rt.validate_completed_policy(directory,model,c,identity) for model in MODELS}
    require(completed['F']['training'] is None and completed['F']['evaluation']['model_origin']=='frozen_base','F must be freshly evaluated frozen base')
    gpu=preflight['batch_gpu_name'];require(gpu in rt.ALLOWED_GPUS,'Unreviewed GPU')
    for model,value in completed.items():
        for stage in ('training','evaluation'):
            if value[stage] is not None:
                h=value[stage]['historical_environment_contract']
                require(h['cuda_device_name']==h['batch_gpu_name']==gpu,'A2 stages used different GPU models')
    previous=stamp(preflight['created_utc']);f=completed['F']['evaluation']
    require(previous<=stamp(f['created_utc'])<=stamp(f['finished_utc']),'F chronology differs');previous=stamp(f['finished_utc'])
    require(len(c['arm_order'])==6 and set(c['arm_order'])==set(ARMS),'A2 six-arm order differs')
    for arm in c['arm_order']:
        value=completed[arm]
        require(value['training'] is not None and value['evaluation']['model_origin']=='fresh_trained_policy','Old prediction substituted for new repeat')
        times=[stamp(value[s][k]) for s,k in [('training','created_utc'),('training','finished_utc'),('evaluation','created_utc'),('evaluation','finished_utc')]]
        require(previous<=times[0] and times==sorted(times),'A2 training/evaluation chronology differs');previous=times[-1]
    provenance={}
    for model,value in completed.items():
        path=Path(value['prediction_file']).absolute()
        require(path==directory/'evaluation'/model/'predictions.npz' and path.resolve()==path,'Prediction source escaped this new repeat')
        rt.verify_record(path,value['prediction_record'])
        provenance[model]=dict(path=str(path.relative_to(directory)),source='fresh_frozen_base_evaluation' if model=='F' else 'fresh_audited_policy_training_and_evaluation',**rt.record(path))
    result=dict(identity)
    result.update(status='passed',batch_run_id=preflight['batch_run_id'],batch_gpu_name=gpu,world_key=key,
        independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False,
        new_generated_world=False,reused_source_inputs=True,independent_base_worlds=1,new_independent_base_worlds=0,
        cell_not_independent_of_other_seeds_or_G=True,new_policy_count=6,evaluation_model_count=7,arm_order=c['arm_order'],training_seed=c['training']['seed'],
        started_utc=preflight['created_utc'],finished_utc=completed[c['arm_order'][-1]]['evaluation']['finished_utc'],
        actual_optimizer_updates_per_policy={p:96 for p in ARMS},actual_evaluation_forwards_per_model={p:24 for p in MODELS},
        actual_canonical_windows_per_policy={p:0 if p=='C' else 128 for p in ARMS},actual_canonical_labels_per_policy={p:0 if p=='C' else 2048 for p in ARMS},
        final_model_weights_saved=True,model_predictions_saved=True,effect_metrics_computed=False,comparison_metrics_computed=False,
        scoring_deferred_until_all_a2_cells_validated=True,aggregator_sha256=rt.file_hash(__file__),prediction_provenance=provenance,
        evaluation_model_state_sha256_per_model={m:completed[m]['evaluation']['evaluation_model_state_sha256'] for m in MODELS},
        runtime_environment_per_model={m:environment(completed[m]['evaluation']) for m in MODELS},
        arm_result_files={m:rt.record(directory/'arms'/m/'result.json') for m in ARMS},
        evaluation_result_files={m:rt.record(directory/'evaluation'/m/'result.json') for m in MODELS})
    require(finite_tree(result),'Nonfinite A2 completion')
    if require_saved:require(rt.read_json(directory/'completion.json')==result,'Saved A2 completion differs from actual evidence')
    return result

def safe_file(root,relative):
    require(isinstance(relative,str) and not Path(relative).is_absolute(),'Absolute input path forbidden')
    p=(root/relative).absolute();require(p.resolve()==p and p.is_relative_to(root.absolute()),'Redirected/escaped input path');return p

def load_prediction(path,expected):
    rt=runtime();rt.verify_record(path,{k:expected[k] for k in ('bytes','sha256')})
    with np.load(path,allow_pickle=False) as a:
        require(set(a.files)=={'median'},'Unexpected prediction archive fields');pred=a['median'].copy()
    require(pred.shape==(3,64,16) and pred.dtype==np.float32 and np.isfinite(pred).all(),'Malformed saved prediction');return pred

def load_reference(config,world_configs):
    """The reference pack is immutable and its old origins are never new completions."""
    rt=runtime();item=config['reference'];path=safe_file(ROOT,item['path']);rt.verify_record(path,{k:item[k] for k in ('bytes','sha256')})
    ref=rt.read_json(path);require(ref['status']=='frozen_read_only_original_reference','Invalid historical-reference role')
    require(set(ref['worlds'])=={'world_03','world_04'},'Wrong original reference cohort')
    prefix=str(path.parent.relative_to(ROOT))+'/'
    for name,item in ref['files'].items():
        require(name.startswith(prefix),'Historical pack payload escaped its root');rt.verify_record(safe_file(ROOT,name),{k:item[k] for k in ('bytes','sha256')})
    require(ref.get('historical_predictions_only') is True and ref.get('new_predictions_generated') is False
        and ref.get('source_native_prediction_arrays')==14,'Historical/new prediction provenance differs')
    predictions={};states={};origins={};environments={}
    for g in (0,1):
        source='world_03' if g==0 else 'world_04';old=ref['worlds'][source]
        current=[c for c in world_configs if c['source_world_key']==source]
        require(len(current)==1 and {c['repeat_id'] for c in current}=={'seed2'},'Original reference lacks the fresh new-seed cell')
        for c in current:
            require(old['world_key']==source and old['world_id']==c['source_world_id'] and old['base_world']==c['base_world']
                and old['group_level']==g==c['group_level'] and old['training_seed']==c['source_training_seed']==c['training']['data_seed']
                and c['training']['seed']!=old['training_seed']
                and old['data_seed']==c['data_seed'] and old['dataset_dir']==c['source_dataset_dir'],'Reference inputs/seed/source identity differs')
        require(set(old['models'])==set(MODELS),'Missing original reference model')
        predictions[g]={};states[g]={}
        for model,item in old['models'].items():
            p=item['prediction'];require(p['path'] in ref['files'] and {k:p[k] for k in ('bytes','sha256')}=={k:ref['files'][p['path']][k] for k in ('bytes','sha256')},'Reference prediction fingerprint not bound to pack')
            predictions[g][model]=load_prediction(safe_file(ROOT,p['path']),p)
            states[g][model]=item['evaluation_state_sha256']
            require((model=='F')==(item['training_state_sha256'] is None),'Historical F/training role differs')
            if model!='F':require(item['training_state_sha256']==states[g][model],'Historical reload state differs')
            er=item['evaluation_result'];require(er['path'] in ref['files'],'Historical evaluation receipt not included')
            require({k:er[k] for k in ('bytes','sha256')}=={k:ref['files'][er['path']][k] for k in ('bytes','sha256')},'Historical evaluation receipt fingerprint differs')
            evaluation=rt.read_json(safe_file(ROOT,er['path']))
            require(evaluation['status']=='passed' and evaluation['policy_id']==model and evaluation['world_id']==old['world_id']
                and evaluation['evaluation_model_state_sha256']==states[g][model]
                and evaluation['model_origin']==('frozen_base' if model=='F' else 'fresh_trained_policy'),'Historical evaluation source identity differs')
            tr=item['training_result']
            if model=='F':require(tr is None,'Historical F cannot have training receipt')
            else:
                require(tr['path'] in ref['files'] and {k:tr[k] for k in ('bytes','sha256')}=={k:ref['files'][tr['path']][k] for k in ('bytes','sha256')},'Historical training receipt fingerprint differs')
                trained=rt.read_json(safe_file(ROOT,tr['path']))
                require(trained['status']=='passed' and trained['policy_id']==model and trained['world_id']==old['world_id']
                    and trained['clone_final_state_sha256']==states[g][model] and trained['actual_verified_optimizer_updates']==96,'Historical training identity/updates differs')
        origins[g]=dict(source_run_id=old['source_run_id'],source_world_key=source,source_world_id=old['world_id'],historical_predictions_read_only=True)
        environments[g]=old['environment']
    return predictions,states,origins,environments,rt.record(path)

TABLE_FILES={'seed_comparisons':'seed_comparisons.csv','policy_contrasts':'policy_contrasts.csv',
    'policy_seed_changes':'policy_seed_changes.csv','p0_state_slices':'p0_state_slices.csv',
    'p0_state_seed_changes':'p0_state_seed_changes.csv'}

def load_masks(c):
    directory=ROOT/c['source_dataset_dir']
    with np.load(directory/'assignments.npz',allow_pickle=False) as a:
        masks={m:a['original_Z' if m=='E_original' else m].copy() for m in ARMS if m!='C'}
    masks['C']=np.zeros(64,dtype=np.int8)
    return masks

def aggregate(results_dir,config_path):
    rt=runtime();config=rt.validate_execution_config(config_path);order=config['world_order'];folder=Path(results_dir).absolute()
    report=config['reporting']
    require(report['seed_labels']==['original','seed2'] and report['original_training_seed']==2275522031
        and report['new_training_seed']==3102646579 and report['data_sampler_seed']==2275522031
        and report['no_efficacy_pass_gate'] is True and report['no_seed_difference_threshold'] is True
        and report['no_variance_subtraction'] is True and report['p0_slice_only'] is True
        and report['full_four_policy_P_panel_available'] is False,'Frozen seed-sensitivity semantics differ')
    require(set(order)==set(EXPECTED_WORLD_KEYS) and len(order)==2
        and {p.name for p in folder.iterdir() if p.is_dir()}==set(order),'Exact complete new-seed cohort required')
    require(folder.name.startswith(config['run_prefix']) and folder.resolve()==folder,'Wrong A2 output run')
    require(not (folder/'batch_result.json').exists()
        and not any((folder/name).exists() for name in TABLE_FILES.values())
        and not any((folder/k/'result.json').exists() for k in order),'No A2 scoring replay')
    complete=[verify_world(folder,config_path,k,require_saved=True) for k in order]
    require(len({c['batch_run_id'] for c in complete})==len({c['batch_gpu_name'] for c in complete})==1
        and complete[0]['batch_run_id']==folder.name,'Mixed A2 batch/GPU')
    for a,b in zip(complete,complete[1:]):
        require(stamp(a['finished_utc'])<=stamp(b['started_utc']),'A2 cell execution order differs')
    cs=[rt.load_world_config(config_path,k) for k in order]
    reference_read_started=datetime.now(timezone.utc).isoformat()
    original,old_states,origins,old_environments,reference_record=load_reference(config,cs)
    tables={k:[] for k in TABLE_FILES};environments=[]
    for g in (0,1):
        c=next(c for c in cs if c['group_level']==g)
        row=next(r for r in complete if r['world_key']==c['world_key'])
        predictions={'original':original[g],'seed2':{}}
        states={'original':old_states[g],'seed2':row['evaluation_model_state_sha256_per_model']}
        with np.load(ROOT/c['source_dataset_dir']/'evaluation.npz',allow_pickle=False) as a:
            ev={k:a[k].copy() for k in a.files}
        rt.validate_evaluation_arrays(ev,c)
        for model,item in row['prediction_provenance'].items():
            require(item['path']==f'evaluation/{model}/predictions.npz','New-seed prediction escaped cell')
            predictions['seed2'][model]=load_prediction(folder/c['world_key']/item['path'],item)
        targets=np.stack([ev[p+'_target'] for p in PERIODS])
        result=compare_panel(predictions,targets,ev['scale_lag7_fixed_pre_context'],states,load_masks(c),g)
        for name,rows in result.items():tables[name].extend(rows)
        environments.append(dict(G=g,new_cell_key=c['world_key'],original_environment=old_environments[g],
            new_environment_per_model=row['runtime_environment_per_model']))
    summary=summarize(tables)
    worlds=[dict(row,comparison_metrics_computed=True,all_a2_cells_validated_before_scoring=True,
        completion_file=rt.record(folder/row['world_key']/'completion.json'),comparison_rows_referencing_cell=210) for row in complete]
    result=dict(status='passed',execution_id=config['execution_id'],experiment_id='correction_a2_v01',batch_run_id=folder.name,
        batch_gpu_name=complete[0]['batch_gpu_name'],created_utc=datetime.now(timezone.utc).isoformat(),
        world_count=2,completed_worlds=2,training_cells=2,new_policy_count=12,evaluation_model_count=14,
        new_generated_world=False,reused_source_inputs=True,independent_validation_design=False,development_only=True,
        actual_total_optimizer_updates=1152,actual_total_evaluation_forwards=336,
        actual_total_canonical_windows=1280,actual_total_canonical_labels=20480,
        world_order=order,worlds=worlds,comparison_rows=tables['seed_comparisons'],
        diagnostic_rows={k:v for k,v in tables.items() if k!='seed_comparisons'},
        environment_comparisons=environments,reference_manifest=reference_record,
        reference_origins={str(k):v for k,v in origins.items()},reference_arrays=14,new_prediction_arrays=14,
        original_reference_read_only=True,reference_read_started_utc=reference_read_started,
        A1_admission=config['A1_admission'],effect_metrics_computed=False,comparison_metrics_computed=True,
        all_a2_cells_validated_before_scoring=True,final_correction_analysis=False,
        A3_auto_started=False,requires_local_audit=True,
        execution_config_sha256=rt.file_hash(config_path),runner_sha256=rt.file_hash(ROOT/'scripts/run_correction_a2_v01.py'),
        aggregator_sha256=rt.file_hash(__file__),scoring_sha256=rt.file_hash(ROOT/'scripts/correction_a2_scoring_v01.py'),
        new_model_execution_by_aggregator=False,**summary)
    require('engineering_gate_passed' not in result and finite_tree(result),'Invalid sensitivity result')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--world',choices=EXPECTED_WORLD_KEYS);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    folder=a.results_dir.absolute();target=folder/a.world/'completion.json' if a.world else folder/'batch_result.json'
    require(a.output.absolute()==target and target.resolve()==target and not target.exists(),'Invalid/replayed A2 output')
    if a.world:result=verify_world(folder,a.config,a.world)
    else:
        result=aggregate(folder,a.config)
        for row in result['worlds']:runtime().write_json(folder/row['world_key']/'result.json',row)
        all_tables=dict(seed_comparisons=result['comparison_rows'],**result['diagnostic_rows'])
        for name,rows in all_tables.items():
            with (folder/TABLE_FILES[name]).open('x',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        result['comparison_table']=runtime().record(folder/'seed_comparisons.csv')
        result['diagnostic_tables']={TABLE_FILES[k]:runtime().record(folder/TABLE_FILES[k]) for k in all_tables if k!='seed_comparisons'}
    runtime().write_json(target,result)
    print(json.dumps(dict(status='passed',comparison_metrics_computed=not bool(a.world),seed_sensitivity_gate_applied=False,A3_auto_started=False)))

if __name__=='__main__':main()

