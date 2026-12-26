# Public copy (2026-12-23); the original, SHA-256 e7ad78703ebb0b3c5f326bd18717bc8a9a548858afa418eec9fa89f0c300ae57, is not part of this release.
# A remark on publication is removed; only such text is changed.
"""Independent CPU integrity audit of actual 06 policy evidence.

No production runner/scorer imports, model loading, training or inference.
Missing weight bytes are explicitly remote-only; manifests are not tensors.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import sys
import numpy as np

from verify_replication_result_v01_independent import (
    require, load, sha, ah, record, state, expected_batches, time, BASE, REV, PHASES)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'evidence/colab_complement_completed_v01'
RUN_ID = 'complement_policy_v01_20261105T004310_480827Z'
CONFIG = 'protocol/complement_policy_execution_v01.json'
CONFIG_SHA = 'a11af910ef60ecccfeadd571727d1b5d05cff4e28723408672aa498e72621a8f'
POLICIES = ('E_complement', 'E_random')
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
OUT = ROOT/'evidence/COMPLEMENT_RESULT_INTEGRITY_v01.json'


def ledger(path, expected, steps, identity=None, policy=None):
    audit=load(path);events=audit['events'];metadata=audit['metadata']
    require(audit['status']=='passed' and len(events)==1+9*steps, 'Incomplete training ledger')
    for key in ['drawn_batches','training_steps_entered','forward_attempted','backward_completed',
                'raw_optimizer_step_attempted','raw_optimizer_step_returned','update_completed']:
        require(audit[key]==steps, 'Actual counter mismatch: '+key)
    require(audit['actual_consumed_training_examples']==steps*8 and audit['intended_batches']==expected,
            'Consumed examples or intended batches differ')
    require([e['kind'] for e in events]==['training_initialized']+PHASES*steps, 'Update phase order differs')
    require(events[0]['fresh_optimizer_state'] is True and events[0]['optimizer_class']=='AdamW'
            and events[0]['initial_state_sha256']==BASE, 'Initial model/optimizer differs')
    require(all(time(a['utc'])<=time(b['utc']) for a,b in zip(events,events[1:])), 'Event chronology differs')
    extra={}
    if policy:
        extra=dict(arm=policy,policy_id=policy,world_id=identity['world_id'],source_world_key=identity['world_key'],
                   source_world_id=identity['source_world_id'],execution_config_sha256=CONFIG_SHA)
        require(audit['scientific_effect_experiment'] is True and all(metadata.get(k)==v for k,v in extra.items()),
                'Ledger scientific policy identity differs')
        require(all(all(e.get(k)==v for k,v in extra.items()) for e in events), 'Event policy identity differs')
        require(metadata['seed']==identity['training_seed'] and metadata['model_revision']==REV
                and metadata['base_initial_state_sha256']==BASE, 'Ledger seed/base differs')
    chain=BASE;ids=[];norms=[];changes=[]
    for i in range(steps):
        p=events[1+9*i:1+9*(i+1)]
        require(all(e['schedule_index']==i for e in p), 'Update schedule index differs')
        require(p[0]['fragment_ids']==expected[i]['fragment_ids'], 'Actual drawn fragments differ')
        require(p[2]['device']=='cuda' and p[2]['actual_batch_hashes']=={
            k:v for k,v in expected[i].items() if k.endswith('_hash')}, 'Actual model training input differs')
        require(np.isfinite(p[3]['value']), 'Nonfinite native loss')
        grad=p[5];norm=grad['l2_norm_after_native_clipping'];norms.append(norm)
        require(grad['finite'] is True and grad['gradient_tensors']==170 and grad['gradient_device']=='cuda'
                and np.isfinite(norm) and 0<norm<=1.00001, 'Invalid native gradient evidence')
        require(p[7]['cuda_synchronized'] is True, 'Optimizer return not synchronized')
        end=p[8]
        require(end['optimizer_step']==i+1 and end['fragment_ids']==expected[i]['fragment_ids']
                and end['state_before']==chain and end['state_after']!=chain and end['all_state_finite'] is True
                and end['changed_parameter_tensor_count']>0, 'Committed state chain differs')
        excluded={'kind','utc','schedule_index',*extra}
        require(end['gradient_evidence']=={k:v for k,v in grad.items() if k not in excluded}, 'Committed gradient record differs')
        chain=end['state_after'];ids.extend(end['fragment_ids']);changes.append(end['changed_parameter_tensor_count'])
    return dict(final_state_sha256=chain,events=len(events),updates=steps,presentations=len(ids),
                fragment_counts=Counter(ids),minimum_clipped_norm=min(norms),maximum_clipped_norm=max(norms),
                changed_parameter_tensor_counts=sorted(set(changes)))


def runtime(result, environment):
    require(result['versions']==environment['required_packages'], 'Actual dependency versions differ')
    p=result['platform'];h=result['historical_environment_contract'];probe=result['cuda_device_probe']
    require(p['python']=='3.12.11' and p['system']=='Linux' and p['machine']=='x86_64'
            and p['cuda_device_name']==h['cuda_device_name']==environment['gpu_name_exact']
            and p['compiled_cuda']==environment['torch_cuda'] and h['device_count']==1
            and p['capability']==h['capability']==[8,0], 'Actual runtime device/platform differs')
    require(h['accepted'] is True and h['driver_compatibility_gate_passed'] is True
            and h['historical_driver']==environment['historical_driver']
            and h['driver_matches_historical']==(h['driver_version']==environment['historical_driver'])
            and int(h['driver_version'].split('.')[0])>=580 and h['bitwise_common_random_numbers_verified'] is False,
            'Driver compatibility record differs')
    require(probe['arithmetic_probe_passed'] is True and probe['driver_versions']==[h['driver_version']], 'CUDA arithmetic probe differs')
    require(result['precision']==dict(dtype='float32',matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False,
                                     exact_bitwise_reproducibility_claimed=False), 'Precision differs')


def verify_inputs(row):
    directory=ROOT/row['derived_dataset_dir'];source=ROOT/row['dataset_dir']
    with np.load(directory/'assignments.npz',allow_pickle=False) as a:
        require(set(a.files)=={'original_Z',*POLICIES}, 'Assignment fields differ')
        masks={k:a[k].copy() for k in a.files}
    with np.load(source/'evaluation.npz',allow_pickle=False) as a:ev={k:a[k].copy() for k in a.files}
    with np.load(source/'train_C.npz',allow_pickle=False) as a:control=a['fragments'].copy()
    require(np.array_equal(ev['assigned_target'],masks['original_Z'])
            and np.array_equal(masks['E_complement'],1-masks['original_Z']), 'Policy/original assignment differs')
    scale=np.mean(np.abs(ev['pre_context'][:,7:]-ev['pre_context'][:,:-7]),axis=1).astype(np.float32)
    require(np.array_equal(scale,ev['scale_lag7_fixed_pre_context']) and scale.shape==(64,)
            and (scale>0).all() and np.isfinite(scale).all(), 'Frozen scale differs')
    for period in ('pre','post'):
        for label,shape in [('context',(64,128)),('target',(64,16))]:
            x=ev[period+'_'+label]
            require(x.dtype==np.float32 and x.shape==shape and np.isfinite(x).all(), 'Evaluation arrays differ')
    targets={}
    for period in ('pre','post'):
        for i,target in enumerate(ev[period+'_target']):targets.setdefault(target.tobytes(),[]).append((period,i))
    def hits(array):
        output=Counter()
        for fragment_id,fragment in enumerate(array):
            for start in range(129):
                for period,i in targets.get(fragment[start:start+16].tobytes(),[]):
                    output[period,i,fragment_id,start]+=1
        return output
    require(not hits(control), 'Canonical target window occurs in common control')
    arrays={};schedules={};expected={}
    for policy in POLICIES:
        with np.load(directory/policy/'train.npz',allow_pickle=False) as a:
            require(a.files==['fragments'], 'Training fields differ');x=a['fragments'].copy()
        require(x.dtype==np.float32 and x.shape==(192,144) and np.isfinite(x).all(), 'Training shape/dtype differs')
        meta=load(directory/policy/'schedule.json');mask=masks[policy]
        require(meta['policy']==policy and [u['unit_id'] for u in meta['units']]==list(range(64)), 'Training metadata identity differs')
        require(np.array_equal(mask,[u['policy_exposed'] for u in meta['units']])
                and np.array_equal(masks['original_Z'],[u['original_Z'] for u in meta['units']]), 'Policy units differ')
        for field in ('policy_exposed','original_Z'):
            require(Counter((u['family'],u[field]) for u in meta['units'])==Counter({(f,z):8 for f in FAMILIES for z in (0,1)}), 'Family mask balance differs')
        replacement=control.copy();replacement[128+np.flatnonzero(mask),128:]=ev['pre_target'][mask.astype(bool)]
        require(np.array_equal(x,replacement) and np.array_equal(x[128:,:128],ev['pre_context']), 'Policy intervention differs')
        require(hits(x)==Counter({('pre',int(i),128+int(i),128):1 for i in np.flatnonzero(mask)}), 'Full target-window isolation differs')
        for k,fragment in enumerate(meta['fragments']):
            exposed=None if k<64 else int(mask[k%64]);original=None if k<64 else int(masks['original_Z'][k%64])
            wanted=dict(fragment_id=k,kind='background' if k<64 else 'early_history' if k<128 else 'probe',
                        unit_id=10000+k if k<64 else k%64,original_Z=original,policy_exposed=exposed,
                        label_source='canonical_early_unscored' if k<128 else 'canonical_eval_pre' if exposed else 'conditional_alternate')
            require(fragment==wanted, 'Fragment provenance differs')
        slots=[]
        for i,b in enumerate(meta['batches']):
            ids=b['fragment_ids']
            require(b['optimizer_step']==i and b['round']==i//24 and b['policy']==policy and b['group_ids']==list(range(8))
                    and len(ids)==len(set(ids))==8 and all(type(j) is int and 0<=j<192 for j in ids), 'Schedule differs')
            require(ah(x[ids])==b['expected_fragment_batch_array_sha256'], 'Prepared batch hash differs');slots.append(ids)
        require(len(slots)==96 and Counter(i for b in slots for i in b)==Counter({i:4 for i in range(192)}), 'Scheduled dose differs')
        arrays[policy]=x;schedules[policy]=meta;expected[policy]=expected_batches(x,slots)
    return ev,schedules,expected


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline',type=Path)
    args=ap.parse_args()
    require('torch' not in sys.modules, 'Model runtime imported')
    config=load(ROOT/CONFIG);release=load(ROOT/'dist/complement_policy_bundle_manifest_v01.json')
    require(sha(ROOT/CONFIG)==CONFIG_SHA, 'Execution config changed')
    for relative,item in config['frozen_files'].items():require(record(ROOT/relative)==item, 'Frozen execution file changed: '+relative)
    backup=load(RUN/'backup_manifest.json');progress=load(RUN/'complement_progress.json');package=load(RUN/'package_receipt.json')
    keys=sorted(w['world_key'] for w in config['worlds'])
    require(backup['run_id']==progress['run_id']==package['run_id']==RUN_ID, 'Run identity differs')
    require(backup['scientific_result_passed'] is True and backup['final_full_readback_passed'] is True
            and backup['copy_readback_passed'] is True and backup['completed_worlds']==backup['world_full_readback_passed']==keys,
            'Remote final readback incomplete')
    require(progress['status']=='passed' and progress['current_stage']=='final_readback'
            and progress['world_order']==progress['completed_worlds']==config['world_order']
            and progress['execution_config_sha256']==CONFIG_SHA, 'Progress/config/order differs')
    index=load(RUN/'drive_file_index.json');remote={x['path']:x for x in index}
    require(len(remote)==len(index) and set(remote)==set(backup['files'])|{'backup_manifest.json'}, 'Remote inventory differs')
    local=[];remote_only=[]
    for relative,item in backup['files'].items():
        path=RUN/relative
        require(path.resolve().is_relative_to(RUN.resolve()) and int(remote[relative]['size'])==item['bytes']
                and item['source_stable_during_copy'] is True, 'Backup path/size/stability differs')
        if path.is_file():
            require(record(path)=={k:item[k] for k in ('bytes','sha256')}, 'Local backup bytes differ: '+relative);local.append(relative)
        else:
            require(relative.endswith('/final_model/model.safetensors'), 'Missing nonweight evidence: '+relative);remote_only.append(relative)
    require(package['zip']==release['bundle'] and package['source_files']==release['source_files'], 'Released source provenance differs')
    for relative,item in package['source_files'].items():require(record(ROOT/relative)==item, 'Released source changed: '+relative)
    baseline_count=None
    if args.baseline:
        baseline=load(args.baseline)['sha256']
        require(all(sha(ROOT/p)==h for p,h in baseline.items()), 'Pre-result baseline changed');baseline_count=len(baseline)
    processes={}
    for path in sorted(RUN.glob('*_process.json')):
        p=load(path)
        require(p['status']=='process_completed' and p['returncode']==0 and p['independent_deadline_fired'] is False,
                'Supervised process failed: '+path.name)
        require(p['elapsed_seconds']<p.get('effective_timeout_seconds',p['timeout_seconds'])+2, 'Process deadline differs')
        processes[path.name]={k:p[k] for k in ('elapsed_seconds','timeout_seconds','started_utc','finished_utc')}
    expected_scientific=[]
    for i,key in enumerate(config['world_order'],1):
        prefix=f'world_{i:02}_{key}'
        expected_scientific.append(prefix+'_preflight_process.json')
        for policy in POLICIES:expected_scientific.extend([prefix+'_train_'+policy+'_process.json',prefix+'_evaluate_'+policy+'_process.json'])
        expected_scientific.append(prefix+'_aggregate_process.json')
    expected_scientific.append('aggregate_all_eight_worlds_process.json')
    require({k for k in processes if k.startswith(('world_','aggregate_'))}==set(expected_scientific), 'Scientific process roster differs')
    expected_setup=['00a_bootstrap_uv','00b_install_python312','01_create_venv','02_install_torch',
                    '03_install_packages','04_pip_check','05_pip_freeze','06_cuda_environment_check',
                    '07_download_pinned_model','08_engineering_b8_gate']
    require(set(processes)==set(expected_scientific)|{name+'_process.json' for name in expected_setup},
            'Setup/scientific process roster differs')
    gate=RUN/'engineering_gate';g=load(gate/'result.json')
    require(g['status']=='passed' and g['actual_verified_optimizer_updates']==g['actual_forward_calls']==2
            and g['actual_consumed_training_examples']==16 and g['base_all_state_unchanged'] is True
            and g['device']=='cuda' and g['batch_size']==8 and g['planned_steps']==2
            and g['gradient_accumulation_steps']==1 and g['dtype']=='float32' and g['finetune_mode']=='full'
            and g['revision']==REV and g['model']==config['model']['id'],
            'Engineering gate incomplete')
    require(all(g[k] is False for k in ('study_dataset_opened','evaluation_data_opened','scientific_C_E_experiment','effect_metrics_computed')),
            'Engineering gate crossed scientific boundary')
    require(g['script_hashes']=={name:sha(ROOT/'scripts'/name) for name in ('smoke_controlled_training_cuda.py','controlled_training_cuda_runtime.py')},
            'Engineering sources differ')
    with np.load(gate/'engineering_background.npz',allow_pickle=False) as a:bg=a['fragments'].copy()
    gl=ledger(gate/'audit.json',expected_batches(bg,[list(range(8))]*2),2)
    require(gl['final_state_sha256']==g['clone_final_state_sha256'] and state(gate/'base_initial_state.json',BASE)==state(gate/'base_final_state.json',BASE), 'Engineering model evidence differs')
    state(gate/'clone_final_state.json',gl['final_state_sha256'])
    worlds={};weights={};configs=[];last_end=time(g['finished_utc']);states=[]
    for key in config['world_order']:
        row=next(w for w in config['worlds'] if w['world_key']==key);out=RUN/'scientific'/key
        process_prefix=f"world_{config['world_order'].index(key)+1:02}_{key}"
        training=dict(config['training'],seed=row['training_seed'],data_seed=row['training_seed'])
        identity=dict(config_sha256=CONFIG_SHA,execution_config_sha256=CONFIG_SHA,runner_sha256=sha(ROOT/'scripts/run_complement_policy_v01.py'),
            design_sha256=config['design']['sha256'],data_manifest_sha256=config['root_data']['sha256'],world_key=key,
            world_id='complement_policy_v01_'+key,source_world_id=row['world_id'],base_revision=REV,
            experiment_id='complement_policy_v01',execution_id=config['execution_id'],training_seed=row['training_seed'])
        ev,metadata,expected=verify_inputs(row)
        pre=load(out/'preflight.json');whole=load(out/'result.json');gr=load(out/'gate_receipt.json')
        for value in (pre,whole):require(value['status']=='passed' and all(value[k]==v for k,v in identity.items()), 'World identity differs')
        require(pre['batch_run_id']==whole['batch_run_id']==RUN_ID and pre['gate_batch_run_id']==RUN_ID+'_b8_gate'
                and pre['intended_batches']==expected and record(out/'gate_receipt.json')==pre['gate_receipt'], 'Preflight binding differs')
        gate_relative='evidence/controlled_startup/'+RUN_ID+'_b8_gate/result.json'
        require(pre['gate_result_relative_path']==gr['gate_result_relative_path']==gate_relative
                and gr['batch_run_id']==RUN_ID and gr['status']=='passed' and gr['result']==g, 'Wrong engineering gate receipt')
        for name,item in gr['files'].items():require(record(gate/name)==item, 'Gate receipt payload differs')
        require(last_end<=time(pre['created_utc']), 'World order differs');last_end=time(pre['created_utc'])
        arms={}
        for policy in row['new_arm_order']:
            directory=out/'arms'/policy;r=load(directory/'result.json')
            require(r['status']=='passed' and r['arm']==r['policy_id']==policy and all(r[k]==v for k,v in identity.items()), 'Arm identity differs')
            require(r['configuration']==training and r['controlled_additional_policy_experiment'] is True
                    and r['final_weights_serialization_verified'] is True and r['evaluation_arrays_loaded'] is False
                    and r['effect_metrics_computed'] is False and r['resume_supported'] is False
                    and r['optimizer_checkpoint_saved'] is False, 'Arm configuration/boundaries differ')
            runtime(r,config['environment'])
            require(r['actual_verified_optimizer_updates']==r['actual_forward_calls']==96 and r['actual_consumed_training_examples']==768
                    and r['base_all_state_unchanged'] is True and r['base_initial_state_sha256']==r['base_final_state_sha256']==BASE
                    and r['parameter_count']==r['trainable_parameter_count']==118985888, 'Arm training/base/counts differ')
            require(backup['actual_scientific_counts'][key][policy]==dict(forward_attempted=96,verified_optimizer_updates=96), 'Backup dose differs')
            require(last_end<=time(r['created_utc'])<time(r['finished_utc']), 'Policy training chronology differs');last_end=time(r['finished_utc'])
            process=processes[process_prefix+'_train_'+policy+'_process.json']
            require(time(process['started_utc'])<=time(r['created_utc'])<=time(r['finished_utc'])<=time(process['finished_utc']),
                    'Training lies outside its independently supervised process')
            require(record(directory/'result.json')==whole['arm_result_files'][policy], 'Arm completion record differs')
            required={'final_model/config.json','final_model/model.safetensors','audit.json','intended_schedule.json','clone_final_state.json','base_initial_state.json','base_final_state.json'}
            require(required<=set(r['artifacts']), 'Arm artifacts missing')
            for relative,item in r['artifacts'].items():
                path=directory/relative;require(path.resolve().is_relative_to(directory.resolve()), 'Arm artifact path escape')
                require({k:backup['files'][path.relative_to(RUN).as_posix()][k] for k in ('bytes','sha256')}==item, 'Arm artifact backup differs')
                if path.is_file():require(record(path)==item, 'Arm artifact local bytes differ')
            intended=load(directory/'intended_schedule.json')
            require(intended['batches']==expected[policy] and intended['arm']==policy and intended['world_id']==identity['world_id'], 'Arm intended schedule differs')
            audit=ledger(directory/'audit.json',expected[policy],96,identity,policy)
            require(audit['final_state_sha256']==r['clone_final_state_sha256'] and audit['fragment_counts']==Counter({i:4 for i in range(192)}), 'Actual dose/state differs')
            canonical=sum(count for i,count in audit['fragment_counts'].items() if metadata[policy]['fragments'][i]['label_source']=='canonical_eval_pre')
            dose=r['actual_dose']
            require(dose['policy_id']==policy and dose['canonical_target_pre_window_presentations']==canonical==128
                    and dose['canonical_target_pre_label_presentations']==2048 and dose['fragment_presentations']==768
                    and dose['unique_fragments']==192 and dose['label_scalar_presentations']==12288
                    and dose['per_fragment_presentations']=={str(i):4 for i in range(192)}, 'Committed policy exposure differs')
            base=state(directory/'base_initial_state.json',BASE);require(base==state(directory/'base_final_state.json',BASE), 'Base state manifest changed')
            final=state(directory/'clone_final_state.json',audit['final_state_sha256']);states.append(final['sha256'])
            weight=directory/'final_model/model.safetensors';tensor_count=0
            if weight.is_file():
                from safetensors import safe_open
                with safe_open(str(weight),framework='numpy') as saved:
                    require(set(saved.keys())==set(final['tensors']), 'Weight tensor names differ')
                    for name in saved.keys():
                        a=saved.get_tensor(name)
                        require(a.dtype==np.float32 and np.isfinite(a).all() and dict(shape=list(a.shape),dtype=str(a.dtype),sha256=ah(a))==final['tensors'][name], 'Actual weight tensor differs')
                        tensor_count+=1
            name=weight.relative_to(RUN).as_posix()
            weights[name]=dict(**{k:backup['files'][name][k] for k in ('bytes','sha256')},drive_id=remote[name]['id'],
                current_drive_metadata_size_verified=True,remote_final_full_readback_recorded=True,local_payload_verified=weight.is_file(),local_tensors_verified=tensor_count)
            configs.append(load(directory/'final_model/config.json'))
            evaluation=out/'evaluation'/policy;e=load(evaluation/'result.json')
            require(e['status']=='passed' and e['arm']==e['policy_id']==policy and all(e[k]==v for k,v in identity.items()), 'Evaluation identity differs')
            runtime(e,config['environment'])
            require(e['model_predictions_saved'] is True and e['effect_metrics_computed'] is False and e['actual_forward_calls']==16
                    and e['independent_univariate_inputs']==128 and e['prediction_shape']==[2,64,16] and e['native_prediction_dtype']=='float32'
                    and e['model_state_unchanged'] is True, 'Evaluation completion differs')
            require(record(directory/'result.json')==e['training_result'] and record(evaluation/'result.json')==whole['evaluation_result_files'][policy], 'Evaluation train/result provenance differs')
            require(last_end<=time(e['created_utc'])<time(e['finished_utc']), 'Policy evaluation chronology differs');last_end=time(e['finished_utc'])
            process=processes[process_prefix+'_evaluate_'+policy+'_process.json']
            require(time(process['started_utc'])<=time(e['created_utc'])<=time(e['finished_utc'])<=time(process['finished_utc']),
                    'Evaluation lies outside its independently supervised process')
            require(set(e['artifacts'])=={'predictions.npz','prediction_audit.json','evaluation_state.json','evaluation_model_state.json'}, 'Evaluation artifact set differs')
            for name,item in e['artifacts'].items():require(record(evaluation/name)==item, 'Evaluation artifact bytes differ')
            provenance=whole['prediction_provenance'][policy]
            require(provenance['source']=='new_audited_training_and_evaluation'
                    and provenance['path']=='evaluation/'+policy+'/predictions.npz'
                    and {k:provenance[k] for k in ('bytes','sha256')}==record(evaluation/'predictions.npz'),
                    'World new prediction provenance differs')
            st=load(evaluation/'evaluation_state.json');pa=load(evaluation/'prediction_audit.json')
            for value in (st,pa):require(value['status']=='passed' and value['policy_id']==policy and all(value[k]==v for k,v in identity.items()), 'Evaluation evidence identity differs')
            require(st['sha256']==e['evaluation_model_state_sha256']==final['sha256'] and st['state_unchanged'] is True
                    and st['forward_calls']==16 and st['independent_univariate_inputs']==128 and st['prediction_shape']==[2,64,16]
                    and st['native_prediction_dtype']=='float32' and st['cross_learning'] is False
                    and len(st['native_quantiles'])==13 and st['native_quantiles'].count(.5)==1, 'Reload/median state differs')
            require(state(evaluation/'evaluation_model_state.json',final['sha256'])==final, 'Reloaded model state records differ')
            with np.load(evaluation/'predictions.npz',allow_pickle=False) as a:
                require(a.files==['median'], 'Prediction fields differ');pred=a['median']
                require(pred.dtype==np.float32 and pred.shape==(2,64,16) and np.isfinite(pred).all(), 'Native prediction arrays differ')
            require(pa['forward_calls']==len(pa['events'])==16 and pa['independent_inputs']==128 and pa['cross_learning'] is False, 'Prediction counts/isolation differ')
            contexts=np.concatenate([ev['pre_context'],ev['post_context']])
            for i,event in enumerate(pa['events']):
                start=i*8;groups=np.asarray(event['group_ids'],dtype=np.int64)
                require(event['arm']==event['policy_id']==policy and event['world_id']==identity['world_id']
                        and event['source_world_id']==row['world_id'] and event['source_world_key']==key
                        and event['execution_config_sha256']==CONFIG_SHA and event['device']=='cuda'
                        and event['input_start']==start and event['input_end_exclusive']==start+8 and event['input_count']==8
                        and event['num_output_patches']==1 and event['group_ids_dtype']=='int64'
                        and groups.shape==(8,) and len(np.unique(groups))==8 and event['group_ids_hash']==ah(groups)
                        and event['context_hash']==ah(contexts[start:start+8])
                        and event['future_covariates_hash']==ah(np.full((8,16),np.nan,dtype=np.float32)), 'Actual prediction input differs')
            audit.pop('fragment_counts')
            arms[policy]=dict(**audit,canonical_windows=128,canonical_labels=2048,
                train_seconds=r['training_elapsed_seconds_including_audit'],train_stage_seconds=r['elapsed_seconds'],evaluation_seconds=e['elapsed_seconds'],
                peak_allocated_bytes=r['peak_cuda_allocated_bytes'],peak_reserved_bytes=r['peak_cuda_reserved_bytes'],
                driver=r['historical_environment_contract']['driver_version'],driver_matches_historical=r['historical_environment_contract']['driver_matches_historical'])
        require(whole['new_arm_order']==row['new_arm_order'] and time(whole['finished_utc'])==last_end
                and whole['actual_optimizer_updates_per_policy']=={p:96 for p in POLICIES}
                and whole['actual_evaluation_forwards_per_policy']=={p:16 for p in POLICIES}
                and whole['actual_canonical_windows_per_policy']=={p:128 for p in POLICIES}
                and whole['actual_canonical_labels_per_policy']=={p:2048 for p in POLICIES}
                and whole['development_only'] is True and whole['independent_confirmation'] is False
                and whole['known_original_world_results_before_design'] is True and whole['new_independent_worlds']==0
                and all(whole[k] is None for k in ('confidence_intervals','p_values','power'))
                and whole['aggregator_sha256']==sha(ROOT/'scripts/aggregate_complement_policy_v01.py'), 'World completion differs')
        for policy,old in [('C','C'),('F','F'),('E_original','E')]:
            provenance=whole['prediction_provenance'][policy]
            relative='evidence/colab_replication_completed_v01/scientific/'+key+'/evaluation/'+old+'_predictions.npz'
            require(provenance['source']=='frozen_prior_completed_run' and provenance['path']==relative
                    and {k:provenance[k] for k in ('bytes','sha256')}==record(ROOT/relative), 'World old prediction provenance differs')
        worlds[key]=dict(world_id=identity['world_id'],source_world_id=row['world_id'],new_arm_order=row['new_arm_order'],training_seed=row['training_seed'],
                        started_utc=pre['created_utc'],finished_utc=whole['finished_utc'],arms=arms)
    summary=load(RUN/'scientific/batch_result.json')
    require(summary['status']=='passed' and summary['batch_run_id']==RUN_ID and summary['execution_config_sha256']==CONFIG_SHA
            and summary['aggregator_sha256']==sha(ROOT/'scripts/aggregate_complement_policy_v01.py')
            and summary['runner_sha256']==sha(ROOT/'scripts/run_complement_policy_v01.py')
            and summary['world_count']==summary['completed_worlds']==8 and summary['new_policy_count']==16
            and summary['actual_total_optimizer_updates']==1536 and summary['actual_total_evaluation_forwards']==256
            and summary['actual_total_canonical_windows']==2048 and summary['actual_total_canonical_labels']==32768
            and summary['development_only'] is True and summary['independent_confirmation'] is False, 'Batch completion differs')
    require([w['world_key'] for w in summary['worlds']]==summary['world_order']==config['world_order'], 'Batch world roster differs')
    for w in summary['worlds']:require(w==load(RUN/'scientific'/w['world_key']/'result.json'), 'Batch embedded world differs')
    require(time(summary['created_utc'])>=last_end and time(backup['copied_utc'])>=time(summary['created_utc']), 'Finalization order differs')
    require(all(c==configs[0] for c in configs), 'Saved architectures differ')
    require(len(weights)==16 and len(remote_only) in (0,16), 'Unexpected saved weight roster')
    require('torch' not in sys.modules, 'Unexpected model runtime import')
    report=dict(status='passed_independent_local_nonweight_and_runtime_evidence_integrity' if remote_only else 'passed_independent_all_local_payload_tensor_and_runtime_integrity',
        verified_utc=datetime.now(timezone.utc).isoformat(),run_id=RUN_ID,backup_payloads=len(backup['files']),local_payloads_verified=len(local),
        remote_only_weight_files=remote_only,remote_only_weight_bytes=sum(backup['files'][p]['bytes'] for p in remote_only),
        remote_final_full_readback_recorded=True,source_files_verified=len(package['source_files']),frozen_execution_files_verified=len(config['frozen_files']),
        pre_result_baseline_files_preserved=baseline_count,worlds=worlds,processes=processes,weight_files=weights,
        scientific_updates=1536,scientific_fragment_presentations=12288,scientific_label_scalar_presentations=196608,scientific_ledger_events=13840,
        canonical_target_pre_windows=2048,canonical_target_pre_labels=32768,evaluation_forwards=256,evaluation_independent_inputs=2048,
        final_state_manifests_verified=16,final_state_manifest_tensor_records=2720,unique_final_state_hashes=len(set(states)),
        actual_local_weight_tensors_verified=sum(w['local_tensors_verified'] for w in weights.values()),
        engineering_gate=dict(updates=2,presentations=16,events=19),world_order=config['world_order'],all_saved_model_configs_identical=True,
        resource_totals=dict(training_including_audit_seconds=sum(a['train_seconds'] for w in worlds.values() for a in w['arms'].values()),
            training_stage_seconds=sum(a['train_stage_seconds'] for w in worlds.values() for a in w['arms'].values()),
            evaluation_stage_seconds=sum(a['evaluation_seconds'] for w in worlds.values() for a in w['arms'].values()),
            scientific_supervised_process_seconds=sum(p['elapsed_seconds'] for n,p in processes.items() if n.startswith(('world_','aggregate_'))),
            batch_progress_seconds_before_final_readback=progress['elapsed_seconds'],final_full_readback_utc=backup['copied_utc']),
        scope='Actual complementary/random policies on eight previously viewed development worlds; no scientific effect computation or model execution by this audit.',
        weight_verification_boundary='Remote-only weights were not downloaded or tensor-inspected here. Stable full-byte final readback, serialization, reload state, and current Drive size are recorded evidence, not independent local tensor inspection.',
        input_fingerprints={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/CONFIG,ROOT/'scripts/verify_replication_result_v01_independent.py',
            ROOT/'dist/complement_policy_bundle_manifest_v01.json',RUN/'backup_manifest.json',RUN/'drive_file_index.json',RUN/'package_receipt.json']})
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    text=f'''# 06号真实结果独立完整性核验

运行：`{RUN_ID}`。核验状态：通过已下载非权重文件、实际运行记录和远端完整回读证据的独立检查。

本脚本未导入生产运行器或评分器，也未导入Torch、实例化模型或重新训练/推理。通用字节哈希、固定数组批次哈希及state清单校验复用此前已冻结的独立八世界核验模块；新政策事件链、实际剂量、输入隔离、身份及完成条件在本脚本独立实现。

## 核验结果

- 完整远端目录有{len(remote)}个文件：{len(backup['files'])}个最终备份载荷和备份清单本身。实际下载并验证{len(local)}个载荷字节，全部SHA与稳定最终回读清单一致。
- {len(package['source_files'])}个发布来源文件、{len(config['frozen_files'])}个固定执行输入一致；本轮结果核验前的{baseline_count}个文件保持不变。
- 八个世界、两个新政策，16臂各96次成功优化器更新；1,536次更新和13,840条科学训练事件全部核对。12,288次实际片段呈现，policy-specific canonical pre窗口2,048次、标签32,768次。
- 256个评测forward、2,048个独立单变量输入，输入context/group/future哈希、唯一原生中位数、float32预测以及保存/重载state一致。全部科学训练和评测均记录单A100、固定软件版本、full FP32及禁用TF32。
- 59个被监督子进程均成功完成，含49个科学阶段。世界/政策次序、训练到评测、最后汇总与备份时间顺序一致。
- 最终备份记录明确显示全部八世界完整回读通过；备份时间为 `{backup['copied_utc']}`。

## 权重核验范围

本轮16份新权重中，{len(remote_only)}份只保留远端，本地实际权重张量核验数为{report['actual_local_weight_tensors_verified']}。远端这些权重共{report['remote_only_weight_bytes']:,}字节。已核对当前Drive大小、最终稳定完整字节回读SHA、真实运行时序列化核验、各170张量的完整state清单及评测重载一致记录。**这些记录不能写成本地重新读取了16份实际权重张量。**

八个世界均为此前看过的开发世界。本完整性审查只确认证据链与执行契约，不评估方法优势、预训练污染效应或独立确认。效应数值需另行从已保存预测独立复算。

机器结果：[COMPLEMENT_RESULT_INTEGRITY_v01.json](COMPLEMENT_RESULT_INTEGRITY_v01.json)。复现命令：`.venv/bin/python scripts/verify_complement_result_v01_independent.py --baseline evidence/COMPLEMENT_RESULT_BASELINE_v01.json`。
'''
    (ROOT/'evidence/COMPLEMENT_RESULT_INTEGRITY_v01.md').write_text(text)
    print(json.dumps({k:v for k,v in report.items() if k not in ('worlds','processes','weight_files','input_fingerprints','remote_only_weight_files')},indent=2))


if __name__=='__main__':main()
