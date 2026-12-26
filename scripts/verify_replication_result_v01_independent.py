"""Independent CPU integrity audit of the fixed eight-world saved run.

No production runner/scorer import, Torch, model loading or inference. Missing
large weight payloads are explicitly reported, never treated as locally read.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'evidence/colab_replication_completed_v01'
OUT = ROOT/'evidence/REPLICATION_RESULT_INTEGRITY_v01.json'
BASE = '8ef35054319c8002c037b7f4bcdc93f7f3d08b998a6714ab8a61867e22d548a8'
REV = '3607918a9fd027d5c465d8213e46b98e2c041cea'
PHASES = ['drawn','training_step_entered','forward_attempted','finite_native_training_loss',
          'backward_completed','finite_gradients_before_optimizer','raw_optimizer_step_attempted',
          'raw_optimizer_step_returned','update_completed']


def require(value, message):
    if not value: raise RuntimeError(message)


def load(path): return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def ah(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+json.dumps(a.shape).encode()+a.tobytes()).hexdigest()


def record(path): return {'bytes':Path(path).stat().st_size,'sha256':sha(path)}


def time(value): return datetime.fromisoformat(value)


def state(path, expected):
    d=load(path)
    digest=hashlib.sha256(json.dumps(d['tensors'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    require(digest==d['sha256']==expected and len(d['tensors'])==d['tensor_count']==170,'State manifest aggregate mismatch')
    require(all(r['dtype']=='float32' and all(isinstance(n,int) and n>=0 for n in r['shape'])
                and len(r['sha256'])==64 for r in d['tensors'].values()),'State tensor metadata differs')
    return d


def expected_batches(fragments, slots):
    result=[]
    for index,ids in enumerate(slots):
        f=fragments[ids];n=len(ids)
        result.append(dict(schedule_index=index,fragment_ids=ids,
            context_hash=ah(f[:,:128]),target_hash=ah(f[:,128:]),full_window_hash=ah(f),
            context_mask_hash=ah(np.ones((n,128),dtype=bool)),
            target_mask_hash=ah(np.ones((n,16),dtype=bool)),
            future_covariates_hash=ah(np.full((n,16),np.nan,dtype=np.float32)),
            group_ids=list(range(n)),group_ids_hash=ah(np.arange(n,dtype=np.int64)),
            context_length=128,prediction_length=16,num_output_patches=1))
    return result


def ledger(path, expected, steps, arm=None, world_id=None):
    d=load(path);events=d['events']
    require(d['status']=='passed' and len(events)==1+9*steps,'Incomplete ledger')
    for key in ['drawn_batches','training_steps_entered','forward_attempted','backward_completed',
                'raw_optimizer_step_attempted','raw_optimizer_step_returned','update_completed']:
        require(d[key]==steps,'Wrong actual counter '+key)
    require(d['actual_consumed_training_examples']==steps*8 and d['intended_batches']==expected,'Dose/intended batches differ')
    require([e['kind'] for e in events]==['training_initialized']+PHASES*steps,'Update phase order differs')
    require(events[0]['fresh_optimizer_state'] and events[0]['optimizer_class']=='AdamW'
            and events[0]['initial_state_sha256']==BASE,'Initial model/optimizer differs')
    require(all(time(a['utc'])<=time(b['utc']) for a,b in zip(events,events[1:])),'Ledger times are unordered')
    if arm is not None:
        require(d['scientific_effect_experiment'] and d['metadata']['arm']==arm
                and d['metadata']['world_id']==world_id,'Ledger world identity differs')
        require(all(e['arm']==arm and e['world_id']==world_id for e in events),'Event world identity differs')
    chain=BASE;changed=set();norms=[];ids=[]
    for i in range(steps):
        phase=events[1+9*i:1+9*(i+1)]
        require(all(e['schedule_index']==i for e in phase),'Schedule index differs')
        require(phase[0]['fragment_ids']==expected[i]['fragment_ids'],'Actual drawn IDs differ')
        require(phase[2]['device']=='cuda' and phase[2]['actual_batch_hashes']=={
            k:v for k,v in expected[i].items() if k.endswith('_hash')},'Actual forward inputs differ')
        require(np.isfinite(phase[3]['value']),'Nonfinite loss')
        grad=phase[5];norm=grad['l2_norm_after_native_clipping'];norms.append(norm)
        require(grad['finite'] and grad['gradient_tensors']==170 and grad['gradient_device']=='cuda'
                and np.isfinite(norm) and 0<norm<=1.00001,'Invalid gradient/clip evidence')
        require(phase[7]['cuda_synchronized'],'Optimizer return not synchronized')
        last=phase[-1]
        require(last['optimizer_step']==i+1 and last['fragment_ids']==expected[i]['fragment_ids']
                and last['state_before']==chain and last['state_after']!=chain and last['all_state_finite']
                and last['changed_parameter_tensor_count']>0,'Committed update chain differs')
        require(last['gradient_evidence']=={k:v for k,v in grad.items() if k not in ['kind','utc','schedule_index','arm','world_id']},
                'Committed gradient evidence differs')
        chain=last['state_after'];ids.extend(last['fragment_ids']);changed.add(last['changed_parameter_tensor_count'])
    return dict(final_state_sha256=chain,events=len(events),updates=steps,presentations=len(ids),
        fragment_counts=Counter(ids),changed_parameter_tensor_counts=sorted(changed),
        minimum_clipped_norm=min(norms),maximum_clipped_norm=max(norms),metadata=d['metadata'])


def verify_data(config, row):
    data=ROOT/row['dataset_dir'];meta=load(data/'schedule.json');manifest=load(data/'manifest.json')
    require(manifest['config']['seed']==row['data_seed'],'Data seed differs')
    for name,digest in manifest['files'].items(): require(sha(data/name)==digest,'Data manifest hash mismatch')
    arrays={}
    for arm in ['C','E']:
        with np.load(data/('train_'+arm+'.npz'),allow_pickle=False) as x:
            require(x.files==['fragments'],'Unexpected training fields');arrays[arm]=x['fragments'].copy()
        require(arrays[arm].shape==(192,144) and arrays[arm].dtype==np.float32 and np.isfinite(arrays[arm]).all(),'Training array changed')
    with np.load(data/'evaluation.npz',allow_pickle=False) as x: ev={k:x[k].copy() for k in x.files}
    require(np.array_equal(ev['assigned_target'],[u['assigned_target'] for u in meta['units']]),'Assignment differs')
    require(Counter((u['family'],u['assigned_target']) for u in meta['units'])==Counter({(f,z):8 for f in ['ar1','weekly','level_shift','variance_shift'] for z in [0,1]}),'Family balance differs')
    z=ev['assigned_target'].astype(bool)
    require(np.array_equal(arrays['C'][:,:128],arrays['E'][:,:128]),'Contexts differ')
    require(np.flatnonzero(np.any(arrays['C']!=arrays['E'],axis=1)).tolist()==[128+i for i in np.flatnonzero(z)]
            and np.count_nonzero(arrays['C']!=arrays['E'])==512,'Allowed replacement differs')
    scale=np.mean(np.abs(ev['pre_context'][:,7:]-ev['pre_context'][:,:-7]),axis=1).astype(np.float32)
    require(np.array_equal(scale,ev['scale_lag7_fixed_pre_context']) and (scale>0).all() and np.isfinite(scale).all(),'Scale changed')
    slots=[]
    for i,b in enumerate(meta['batches']):
        require(b['optimizer_step']==i and b['group_ids']==list(range(8)) and len(set(b['fragment_ids']))==8,'Schedule differs')
        for arm in arrays:require(ah(arrays[arm][b['fragment_ids']])==b[arm+'_target_hash'],'Scheduled array differs')
        slots.append(b['fragment_ids'])
    require(len(slots)==96 and Counter(i for b in slots for i in b)==Counter({i:4 for i in range(192)}),'Fragment repetition differs')
    targets={}
    for period in ['pre','post']:
        for i,a in enumerate(ev[period+'_target']): targets.setdefault(a.tobytes(),[]).append((period,i))
    hits={arm:Counter() for arm in arrays}
    for arm,a in arrays.items():
        for fragment in a:
            for start in range(129):
                for period,i in targets.get(fragment[start:start+16].tobytes(),[]):hits[arm][period,i,start>=128]+=1
    require(not hits['C'] and hits['E']==Counter({('pre',int(i),True):1 for i in np.flatnonzero(z)}),'Unexpected full-window overlap')
    return arrays,ev,meta,{a:expected_batches(arrays[a],slots) for a in arrays}


def main():
    require('torch' not in sys.modules,'Do not import Torch')
    batch=load(ROOT/'protocol/controlled_replication_v01.json');backup=load(RUN/'backup_manifest.json');progress=load(RUN/'replication_progress.json')
    require(backup['run_id']==progress['run_id']=='controlled_replication_v01_20261104T171612_740426Z','Run identity differs')
    keys=sorted(w['world_key'] for w in batch['worlds'])
    require(backup['final_full_readback_passed'] and backup['scientific_result_passed']
            and backup['completed_worlds']==backup['world_full_readback_passed']==keys,'Remote final readback incomplete')
    require(progress['status']=='passed' and progress['current_stage']=='final_readback'
            and progress['world_order']==progress['completed_worlds']==batch['world_order'],'Progress incomplete/order differs')
    require(progress['batch_config_sha256']==sha(ROOT/'protocol/controlled_replication_v01.json'),'Batch identity changed')
    remote_index=load(RUN/'drive_file_index.json');remote_files={item['path']:item for item in remote_index}
    require(len(remote_files)==len(remote_index)==335 and set(remote_files)==set(backup['files'])|{'backup_manifest.json'},
            'Remote file inventory differs from final backup')
    local=[];remote_only=[]
    for relative,r in backup['files'].items():
        path=RUN/relative
        require(path.resolve().is_relative_to(RUN.resolve()),'Backup path escaped result directory')
        require(remote_files[relative]['size']==r['bytes'],'Current Drive file size differs from backup')
        require(r['source_stable_during_copy'],'Unstable final backup snapshot')
        if path.is_file():require(record(path)=={k:r[k] for k in ['bytes','sha256']},'Local payload hash differs: '+relative);local.append(relative)
        else:
            require(relative.endswith('/final_model/model.safetensors'),'Missing nonweight payload: '+relative)
            remote_only.append(relative)
    require(len(backup['files'])==334,'Unexpected backup payload count')
    package=load(RUN/'package_receipt.json');release=load(ROOT/'dist/controlled_replication_bundle_manifest_v01.json')
    require(package['run_id']==backup['run_id'] and package['zip']==release['bundle'] and package['source_files']==release['source_files'],'Released sources differ')
    for relative,r in package['source_files'].items():require(record(ROOT/relative)==r,'Pinned source changed: '+relative)
    baseline=load(ROOT/'evidence/REPLICATION_PREPARATION_BASELINE_v01.json')['sha256']
    require(all(sha(ROOT/p)==h for p,h in baseline.items()),'Old baseline changed')
    processes={}
    for path in sorted(RUN.glob('*_process.json')):
        d=load(path)
        require(d['status']=='process_completed' and d['returncode']==0 and not d['independent_deadline_fired'],'Process failed: '+path.name)
        require(d['elapsed_seconds']<d.get('effective_timeout_seconds',d['timeout_seconds'])+2,'Process beyond deadline')
        processes[path.name]={k:d[k] for k in ['elapsed_seconds','timeout_seconds','started_utc','finished_utc']}
    require(len(processes)==43,'Missing process records')
    gate=RUN/'engineering_gate';g=load(gate/'result.json')
    require(g['status']=='passed' and g['actual_verified_optimizer_updates']==g['actual_forward_calls']==2
            and g['actual_consumed_training_examples']==16 and g['base_all_state_unchanged'],'Engineering gate incomplete')
    require(all(g[k] is False for k in ['study_dataset_opened','evaluation_data_opened','scientific_C_E_experiment','effect_metrics_computed']),'Engineering gate used research data')
    require(g['script_hashes']=={name:sha(ROOT/'scripts'/name) for name in ['smoke_controlled_training_cuda.py','controlled_training_cuda_runtime.py']},
            'Engineering script identities differ')
    with np.load(gate/'engineering_background.npz',allow_pickle=False) as a:bg=a['fragments'].copy()
    gl=ledger(gate/'audit.json',expected_batches(bg,[list(range(8))]*2),2)
    require(gl['final_state_sha256']==g['clone_final_state_sha256'],'Engineering chain differs')
    require(state(gate/'base_initial_state.json',BASE)==state(gate/'base_final_state.json',BASE),'Engineering base changed')
    state(gate/'clone_final_state.json',gl['final_state_sha256'])
    results={};weights={};configs=[];last_end=time(g['finished_utc']);all_states=set()
    for key in batch['world_order']:
        row=next(w for w in batch['worlds'] if w['world_key']==key);config=load(ROOT/row['configuration']);out=RUN/'scientific'/key
        for relative,r in config['frozen_files'].items():require(record(ROOT/relative)==r,'World frozen file changed')
        require(config['world_id']==row['world_id'] and config['arm_order']==row['arm_order']
                and config['training']['seed']==config['training']['data_seed']==row['training_seed'],'World config identity differs')
        identity=dict(world_id=row['world_id'],config_sha256=sha(ROOT/row['configuration']),runner_sha256=sha(ROOT/'scripts/run_controlled_replication_world_v01.py'),base_revision=REV)
        arrays,ev,meta,expected=verify_data(config,row)
        preflight=load(out/'preflight.json');whole=load(out/'result.json')
        for d in [preflight,whole]:require(d['status']=='passed' and all(d[k]==v for k,v in identity.items()),'World/preflight identity differs')
        require(preflight['intended_batches']==expected,'Preflight expectations differ')
        require(record(out/'gate_receipt.json')==preflight['gate_receipt'],'Gate receipt changed')
        gr=load(out/'gate_receipt.json');require(gr['status']=='passed' and gr['result']==g,'World gate differs')
        for name,r in gr['files'].items():require(record(gate/name)==r,'Gate receipt payload differs')
        require(last_end<=time(preflight['created_utc']),'World actual order differs');last_end=time(preflight['created_utc'])
        arms={}
        for arm in row['arm_order']:
            folder=out/'arms'/arm;r=load(folder/'result.json')
            require(r['status']=='passed' and r['arm']==arm and all(r[k]==v for k,v in identity.items()),'Arm identity/status differs')
            require(r['configuration']==config['training'] and r['final_weights_serialization_verified'] and not r['evaluation_arrays_loaded']
                    and not r['effect_metrics_computed'] and r['scientific_C_E_experiment']
                    and not r['resume_supported'] and not r['optimizer_checkpoint_saved'],'Arm settings/isolation evidence differs')
            require(r['precision']==dict(dtype='float32',matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False,
                    exact_bitwise_reproducibility_claimed=False),'Actual precision settings differ')
            require(r['versions']==g['versions'] and r['platform']['python']=='3.12.11'
                    and r['platform']['compiled_cuda']=='13.2'
                    and r['platform']['cuda_device_name']=='NVIDIA A100-SXM4-40GB'
                    and r['cuda_device_probe']['driver_versions']==['580.82.07'],'Runtime versions/device differ')
            require(r['actual_verified_optimizer_updates']==r['actual_forward_calls']==96 and r['actual_consumed_training_examples']==768
                    and r['base_all_state_unchanged'] and r['base_initial_state_sha256']==r['base_final_state_sha256']==BASE,'Incomplete arm/base changed')
            require(backup['actual_scientific_counts'][key][arm]==dict(forward_attempted=96,verified_optimizer_updates=96),
                    'Backup actual update count differs')
            require(r['parameter_count']==r['trainable_parameter_count']==118985888,'Parameter count differs')
            require(last_end<=time(r['created_utc'])<time(r['finished_utc']),'Arm actual order differs');last_end=time(r['finished_utc'])
            require(record(folder/'result.json')==whole['arm_result_files'][arm],'Arm result record differs')
            for relative,expected_record in r['artifacts'].items():
                name=(folder/relative).relative_to(RUN).as_posix()
                require({k:backup['files'][name][k] for k in ['bytes','sha256']}==expected_record,'Arm artifact differs from final backup')
                if not relative.endswith('.safetensors'):require(record(folder/relative)==expected_record,'Arm nonweight artifact differs')
            a=ledger(folder/'audit.json',expected[arm],96,arm,row['world_id'])
            require(a['metadata']['seed']==row['training_seed'] and a['final_state_sha256']==r['clone_final_state_sha256'],'Training seed/terminal state differs')
            require(load(folder/'intended_schedule.json')['batches']==expected[arm],'Saved arm schedule differs')
            require(a['fragment_counts']==Counter({i:4 for i in range(192)}),'Completed fragment count differs')
            dose=r['actual_dose'];canonical=sum(count for i,count in a['fragment_counts'].items() if meta['fragments'][i]['kind']=='probe' and meta['fragments'][i]['assigned_target']==1 and arm=='E')
            require(dose['canonical_target_pre_window_presentations']==canonical==(128 if arm=='E' else 0)
                    and dose['canonical_target_pre_label_presentations']==canonical*16 and dose['fragment_presentations']==768
                    and dose['unique_fragments']==192 and dose['label_scalar_presentations']==12288
                    and dose['per_fragment_presentations']=={str(i):4 for i in range(192)},'Actual exposure dose differs')
            base=state(folder/'base_initial_state.json',BASE);require(base==state(folder/'base_final_state.json',BASE),'Base manifest changed')
            final=state(folder/'clone_final_state.json',a['final_state_sha256']);all_states.add(final['sha256'])
            changed=sum(final['tensors'][n]!=base['tensors'][n] for n in base['tensors'])
            weight=folder/'final_model/model.safetensors';local_tensors=0
            if weight.is_file():
                from safetensors import safe_open
                with safe_open(str(weight),framework='numpy') as saved:
                    require(set(saved.keys())==set(final['tensors']),'Serialized tensor names differ')
                    for name in saved.keys():
                        tensor=saved.get_tensor(name);entry=final['tensors'][name]
                        require(np.isfinite(tensor).all() and list(tensor.shape)==entry['shape'] and str(tensor.dtype)==entry['dtype'] and ah(tensor)==entry['sha256'],'Serialized tensor bytes differ')
                        local_tensors+=1
            name=weight.relative_to(RUN).as_posix();weights[name]=dict(**{k:backup['files'][name][k] for k in ['bytes','sha256']},
                current_drive_metadata_size_verified=True,drive_id=remote_files[name]['id'],
                remote_final_full_readback_recorded=True,local_payload_verified=weight.is_file(),local_tensors_verified=local_tensors)
            configs.append(load(folder/'final_model/config.json'))
            a.pop('fragment_counts');a.pop('metadata')
            arms[arm]=dict(**a,canonical_windows=canonical,canonical_labels=canonical*16,final_state_changed_tensors=changed,
                train_seconds=r['training_elapsed_seconds_including_audit'],stage_seconds=r['elapsed_seconds'],
                peak_allocated_bytes=r['peak_cuda_allocated_bytes'],peak_reserved_bytes=r['peak_cuda_reserved_bytes'],
                platform=r['platform'],versions=r['versions'])
        e=load(out/'evaluation/result.json');require(e['status']=='passed' and all(e[k]==v for k,v in identity.items()),'Evaluation identity differs')
        require(last_end<=time(e['created_utc'])<time(e['finished_utc'])<=time(whole['finished_utc']),'Evaluation/order differs');last_end=time(whole['finished_utc'])
        require(record(out/'evaluation/result.json')==whole['evaluation_result'],'Evaluation result record differs')
        for relative,r in e['artifacts'].items():require(record(out/'evaluation'/relative)==r,'Evaluation artifact differs')
        audit=load(out/'evaluation/prediction_audit.json');require(audit['status']=='passed' and audit['forward_calls']==48 and len(audit['events'])==48 and not audit['cross_learning'],'Evaluation batch count differs')
        contexts=np.concatenate([ev['pre_context'],ev['post_context']])
        with np.load(out/'evaluation/predictions.npz',allow_pickle=False) as p:pred={m:p[m].copy() for m in ['F','C','E']}
        for mi,model in enumerate(['F','C','E']):
            st=load(out/'evaluation'/(model+'_evaluation_state.json'))
            require(st['sha256']==(BASE if model=='F' else arms[model]['final_state_sha256']) and st['state_unchanged']
                    and st['forward_calls']==16 and len(st['native_quantiles'])==13 and st['native_quantiles'].count(.5)==1,'Evaluation state/head differs')
            require(pred[model].shape==(2,64,16) and pred[model].dtype==np.float32 and np.isfinite(pred[model]).all(),'Saved prediction shape/dtype/finiteness differs')
            with np.load(out/'evaluation'/(model+'_predictions.npz'),allow_pickle=False) as p:require(np.array_equal(p['median'],pred[model]),'Merged predictions differ')
            for bi in range(16):
                event=audit['events'][mi*16+bi];start=bi*8
                require(event['arm']==model and event['world_id']==row['world_id'] and event['device']=='cuda'
                        and event['input_start']==start and event['input_end_exclusive']==start+8
                        and event['input_count']==8 and event['context_hash']==ah(contexts[start:start+8])
                        and event['group_ids_hash']==ah(np.arange(8,dtype=np.int64))
                        and event['future_covariates_hash']==ah(np.full((8,16),np.nan,dtype=np.float32)),'Evaluation actual input hash differs')
        require(whole['actual_optimizer_updates_per_arm']=={'C':96,'E':96} and whole['development_only'] and whole['independent_worlds']==1,'World completion differs')
        results[key]=dict(world_id=row['world_id'],arm_order=row['arm_order'],data_seed=row['data_seed'],training_seed=row['training_seed'],
            started_utc=preflight['created_utc'],finished_utc=whole['finished_utc'],arms=arms,evaluation_seconds=e['elapsed_seconds'],
            evaluation_peak_allocated_bytes=e['peak_cuda_allocated_bytes'],evaluation_peak_reserved_bytes=e['peak_cuda_reserved_bytes'],evaluation_forwards=48)
    require(len(all_states)==16,'Final arm states unexpectedly identical')
    require(all(c==configs[0] for c in configs),'Saved architectures differ')
    summary=load(RUN/'scientific/batch_result.json')
    require(summary['status']=='passed' and summary['world_count']==summary['completed_worlds']==8
            and summary['development_only'] and not summary['independent_confirmation'] and not summary['original_development_world_included']
            and summary['batch_config_sha256']==sha(ROOT/'protocol/controlled_replication_v01.json')
            and summary['aggregator_sha256']==sha(ROOT/'scripts/aggregate_controlled_replication_v01.py'),'Batch completed summary identity differs')
    require([w['world_key'] for w in summary['worlds']]==batch['world_order'],'Batch summary world roster differs')
    for w in summary['worlds']:
        row=next(r for r in batch['worlds'] if r['world_key']==w['world_key'])
        require(all(w[k]==row[k] for k in ['world_id','data_seed','training_seed','arm_order'])
                and w['actual_optimizer_updates_per_arm']=={'C':96,'E':96}
                and w['actual_canonical_windows']=={'C':0,'E':128}
                and w['config_sha256']==sha(ROOT/row['configuration'])
                and w['result_sha256']==sha(RUN/'scientific'/w['world_key']/'result.json'),
                'Batch summary per-world provenance differs')
    require(time(summary['created_utc'])>=last_end and time(backup['copied_utc'])>=time(summary['created_utc']),'Batch finalization order differs')
    require('torch' not in sys.modules,'Torch was imported unexpectedly')
    report=dict(status='passed_independent_local_nonweight_and_runtime_evidence_integrity' if remote_only else 'passed_independent_all_local_payload_tensor_and_runtime_integrity',
        verified_utc=datetime.now(timezone.utc).isoformat(),run_id=backup['run_id'],backup_payloads=334,local_payloads_verified=len(local),
        remote_only_weight_files=remote_only,remote_only_weight_bytes=sum(backup['files'][p]['bytes'] for p in remote_only),
        remote_final_full_readback_recorded=True,source_files_verified=len(package['source_files']),old_baseline_files_preserved=len(baseline),
        worlds=results,processes=processes,engineering_gate=dict(updates=2,presentations=16,events=19),
        scientific_updates=16*96,scientific_fragment_presentations=16*768,scientific_label_scalar_presentations=16*768*16,scientific_ledger_events=16*865,
        canonical_target_windows_E=8*128,canonical_target_labels_E=8*2048,canonical_target_windows_C=0,
        evaluation_forwards=8*48,final_state_manifests_verified=16,final_state_manifest_tensor_records=16*170,
        actual_local_weight_tensors_verified=sum(w['local_tensors_verified'] for w in weights.values()),weight_files=weights,
        all_saved_model_configs_identical=True,world_order=batch['world_order'],
        resource_totals=dict(training_including_audit_seconds=sum(a['train_seconds'] for w in results.values() for a in w['arms'].values()),
            arm_stage_seconds=sum(a['stage_seconds'] for w in results.values() for a in w['arms'].values()),
            evaluation_stage_seconds=sum(w['evaluation_seconds'] for w in results.values()),
            scientific_supervised_process_seconds=sum(d['elapsed_seconds'] for n,d in processes.items() if n.startswith(('world_','aggregate_'))),
            batch_progress_seconds_before_final_readback=progress['elapsed_seconds'],
            run_start_utc=datetime.strptime(backup['run_id'].removeprefix('controlled_replication_v01_'),'%Y%m%dT%H%M%S_%fZ').replace(tzinfo=timezone.utc).isoformat(),
            final_full_readback_utc=backup['copied_utc']),
        precision_and_scope='FP32 full paired training; eight exploratory worlds; this audit does not assess effect magnitude. No model instantiated or inference/training rerun.',
        weight_verification_boundary='Absent local weights were not downloaded or tensor-inspected by this audit. Their byte/size SHA readback is evidenced by the remote stable final backup manifest and serialization/reload records; metadata/state manifests are not independent local tensor bytes.',
        input_fingerprints={p:sha(ROOT/p) for p in ['scripts/verify_replication_result_v01_independent.py','dist/controlled_replication_bundle_manifest_v01.json','protocol/controlled_replication_v01.json','evidence/colab_replication_completed_v01/backup_manifest.json','evidence/colab_replication_completed_v01/package_receipt.json','evidence/colab_replication_completed_v01/drive_file_index.json']})
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['worlds','processes','weight_files','input_fingerprints']},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
