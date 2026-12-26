"""Independent CPU integrity audit of actual 11 A2 fixed-input new-seed evidence.

No production runner/scorer imports, model loading, training or inference.
Missing weight bytes are explicitly remote-only; manifests are not tensors.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json
import sys
import numpy as np

from verify_replication_result_v01_independent import (
    require, load, sha, ah, record, state, expected_batches, time, BASE, REV, PHASES)

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'evidence/colab_correction_a2_completed_v01'
RUN_ID = 'correction_a2_v01_20261106T042846_230358Z'
CONFIG = 'protocol/correction_a2_execution_v01.json'
CONFIG_SHA = '02d1b86aaca1ada894dbe4496837dfa4cc0122763680f4b5c588fd20fb75c1a9'
POLICIES = ('C','E_original','E_complement','E_P0','E_block','E_block_complement')
MODELS = ('F',) + POLICIES
GPU = 'NVIDIA A100-SXM4-80GB'
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
OUT = ROOT/'evidence/CORRECTION_A2_RESULT_INTEGRITY_v01.json'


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
        extra=dict(arm=policy,policy_id=policy,world_id=identity['world_id'],source_world_key=identity['source_world_key'],
                   diagnostic_cell_key=identity['world_key'],repeat_id=identity['repeat_id'],
                   source_world_id=identity['source_world_id'],execution_config_sha256=CONFIG_SHA,
                   source_training_seed=identity['source_training_seed'],training_data_seed=identity['training_data_seed'],
                   training_rng_seed=identity['training_rng_seed'],data_sampler_seed=identity['data_sampler_seed'])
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
            and p['cuda_device_name']==h['cuda_device_name']==h['batch_gpu_name']==GPU
            and GPU in environment['gpu_names_allowed_exact']
            and p['compiled_cuda']==environment['torch_cuda'] and h['device_count']==1
            and p['capability']==h['capability']==[8,0], 'Actual runtime device/platform differs')
    require(h['accepted'] is True and h['driver_compatibility_gate_passed'] is True
            and h['historical_driver']==environment['historical_driver']
            and h['driver_matches_historical']==(h['driver_version']==environment['historical_driver'])
            and h['driver_version']==environment['driver_required_exact']=='580.82.07' and h['bitwise_common_random_numbers_verified'] is False,
            'Driver compatibility record differs')
    require(probe['arithmetic_probe_passed'] is True and probe['driver_versions']==[h['driver_version']], 'CUDA arithmetic probe differs')
    require(result['precision']==dict(dtype='float32',matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False,
                                     exact_bitwise_reproducibility_claimed=False), 'Precision differs')


def verify_inputs(row):
    directory=source=ROOT/row['dataset_dir']
    with np.load(directory/'assignments.npz',allow_pickle=False) as a:
        require(set(a.files)=={'original_Z','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3'}, 'Assignment fields differ')
        masks={k:a[k].copy() for k in a.files}
    masks['E_original']=masks['original_Z'].copy();masks['C']=np.zeros(64,dtype=np.int8)
    require(np.all(masks['E_original'].reshape(32,2).sum(1)==1),'Original twin assignment')
    require(np.array_equal(masks['E_block'][::2],masks['E_block'][1::2]) and np.array_equal(masks['E_block_complement'],1-masks['E_block']),'Block assignment')
    for i in range(0,64,2):
        require(sorted(int(2*masks[f'E_P{k}'][i]+masks[f'E_P{k}'][i+1]) for k in range(4))==[0,1,2,3],'Four-state support')
    for k in range(4):
        for f in range(4):
            require(Counter((int(masks[f'E_P{k}'][i]),int(masks[f'E_P{k}'][i+1])) for i in range(f*16,f*16+16,2))==Counter({(x,y):2 for x in [0,1] for y in [0,1]}),'Panel family/state balance')
    require(all(m.dtype==np.int8 and m.shape==(64,) and np.isin(m,[0,1]).all() for m in masks.values()),'Assignment dtype/shape/values differ')
    with np.load(source/'evaluation.npz',allow_pickle=False) as a:
        require(set(a.files)=={'pre_context','pre_target','post_context','post_target','repeat_context','repeat_target','assigned_target','scale_lag7_fixed_pre_context'},'Evaluation field roster differs')
        ev={k:a[k].copy() for k in a.files}
    with np.load(source/'C/train.npz',allow_pickle=False) as a:control=a['fragments'].copy()
    require(np.array_equal(ev['assigned_target'],masks['original_Z'])
            and np.array_equal(masks['E_complement'],1-masks['original_Z']), 'Policy/original assignment differs')
    scale=np.mean(np.abs(ev['pre_context'][:,7:]-ev['pre_context'][:,:-7]),axis=1).astype(np.float32)
    require(np.array_equal(scale,ev['scale_lag7_fixed_pre_context']) and scale.shape==(64,)
            and (scale>0).all() and np.isfinite(scale).all(), 'Frozen scale differs')
    for period in ('pre','post','repeat'):
        for label,shape in [('context',(64,128)),('target',(64,16))]:
            x=ev[period+'_'+label]
            require(x.dtype==np.float32 and x.shape==shape and np.isfinite(x).all(), 'Evaluation arrays differ')
    targets={}
    for period in ('pre','post','repeat'):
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
        manifest=load(directory/policy/'manifest.json')
        require(manifest['policy']==policy and manifest['world_key']==row['source_world_key']
                and manifest['world_id']==row['source_world_id'] and manifest['training_seed']==row['source_training_seed']
                and manifest['design_sha256']=='420b19251d27b2b3371630be05406268f0c862c4af5acef6d916382675520643'
                and manifest['evaluation_sha256']==sha(source/'evaluation.npz')
                and manifest['assignments_sha256']==sha(source/'assignments.npz'), 'Reused source manifest identity differs')
        for name,item in manifest['files'].items():
            require(record(directory/policy/name)==item, 'Reused source payload differs')
        require(meta['policy']==policy and [u['unit_id'] for u in meta['units']]==list(range(64)), 'Training metadata identity differs')
        require(np.array_equal(mask,[u['policy_exposed'] for u in meta['units']])
                and np.array_equal(masks['original_Z'],[u['original_Z'] for u in meta['units']]), 'Policy units differ')
        for field in ('policy_exposed','original_Z'):
            wanted=Counter({(f,0):16 for f in FAMILIES}) if policy=='C' and field=='policy_exposed' else Counter({(f,z):8 for f in FAMILIES for z in (0,1)})
            require(Counter((u['family'],u[field]) for u in meta['units'])==wanted, 'Family mask balance differs')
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
    require(all([b['fragment_ids'] for b in schedules[p]['batches']]==[b['fragment_ids'] for b in schedules['C']['batches']] for p in POLICIES),'Within-world training order differs between policies')
    return ev,schedules,expected


def verify_reference(config):
    """Bind the old pack to original receipts and the new cells to old inputs."""
    reference_path=ROOT/config['reference']['path'];reference=load(reference_path)
    require(record(reference_path)=={k:config['reference'][k] for k in ('bytes','sha256')}, 'Reference manifest changed')
    require(reference['status']=='frozen_read_only_original_reference'
            and reference['historical_predictions_only'] is True and reference['new_predictions_generated'] is False
            and reference['source_native_prediction_arrays']==14 and len(reference['files'])==42
            and set(reference['worlds'])=={'world_03','world_04'}, 'Reference role or denominator differs')
    for relative,item in reference['files'].items():
        path=(ROOT/relative).absolute()
        require(path.resolve()==path and path.is_relative_to(reference_path.parent)
                and record(path)=={k:item[k] for k in ('bytes','sha256')}, 'Reference payload escaped or changed: '+relative)
    original_backup=load(reference_path.parent/'original_backup_manifest.json')
    require(sha(reference_path.parent/'original_backup_manifest.json')==reference['source_backup_sha256']
            and original_backup['run_id']==reference['source_run_id']=='spillover_correction_v01_part1_20261105T145528_398993Z'
            and original_backup['final_full_readback_passed'] is True and original_backup['scientific_result_passed'] is True,
            'Original backup source binding differs')
    oldconfig=load(ROOT/reference['source_execution_config']['path'])
    source_design=load(ROOT/config['source_design']['path'])
    source_manifest=load(ROOT/config['source_data_manifest']['path'])
    design=load(ROOT/config['design']['path'])
    for item in (reference['source_execution_config'],config['source_design'],config['source_data_manifest'],config['design']):
        require(record(ROOT/item['path'])=={k:item[k] for k in ('bytes','sha256')}, 'Source configuration fingerprint differs')
    require(config['training']==oldconfig['training']==source_design['training']==design['training']
            and config['model']==oldconfig['model']==source_design['model']==design['model']
            and config['worlds']==design['worlds'] and config['world_order']==design['world_order'], 'Original/new configuration changed')
    originals=[]
    for row in config['worlds']:
        source=row['source_world_key'];old=reference['worlds'][source]
        source_row=next(w for w in oldconfig['worlds'] if w['world_key']==source)
        generated=next(w for w in source_manifest['worlds'] if w['world_key']==source)
        require(row['world_id']=='correction_a2_v01_'+row['world_key'] and row['source_world_id']==old['world_id']==source_row['world_id']==generated['world_id']
                and row['dataset_dir']==row['source_dataset_dir']==old['dataset_dir']==source_row['dataset_dir']==generated['dataset_dir']
                and row['base_world']==old['base_world']==source_row['base_world']=='base_02'
                and row['source_training_seed']==old['training_seed']==source_row['training_seed']==generated['training_seed']==2275522031
                and row['training_seed']==3102646579
                and row['data_seed']==old['data_seed']==source_row['data_seed']==generated['data_seed']
                and row['group_level']==old['group_level']==source_row['group_level']
                and row['arm_order']==[p for p in source_row['arm_order'] if p in POLICIES]
                and row['new_generated_world'] is False, 'New cell/source seed/input identity differs')
        require(set(old['models'])==set(MODELS), 'Original model roster differs')
        runtime(old['environment'],config['environment'])
        for model,item in old['models'].items():
            p=ROOT/item['prediction']['path'];e=load(ROOT/item['evaluation_result']['path'])
            for kind,source_relative in [('prediction',f'scientific/{source}/evaluation/{model}/predictions.npz'),
                                         ('evaluation_result',f'scientific/{source}/evaluation/{model}/result.json')]:
                entry=item[kind];wanted={k:entry[k] for k in ('bytes','sha256')}
                require(wanted=={k:original_backup['files'][source_relative][k] for k in ('bytes','sha256')}
                        and wanted==record(ROOT/entry['path']), 'Reference payload not bound to original source: '+kind)
            with np.load(p,allow_pickle=False) as archive:
                require(archive.files==['median'] and archive['median'].dtype==np.float32
                        and archive['median'].shape==(3,64,16) and np.isfinite(archive['median']).all(), 'Original native prediction malformed')
            require(e['status']=='passed' and e['policy_id']==model and e['world_id']==old['world_id']
                    and e['evaluation_model_state_sha256']==item['evaluation_state_sha256']
                    and e['model_origin']==('frozen_base' if model=='F' else 'fresh_trained_policy'), 'Old evaluation source identity differs')
            runtime(e,config['environment'])
            if model=='F':
                require(item['training_result'] is None and item['training_state_sha256'] is None
                        and e['evaluation_model_state_sha256']==BASE, 'Original F role differs')
            else:
                entry=item['training_result'];trained=load(ROOT/entry['path'])
                wanted={k:entry[k] for k in ('bytes','sha256')}
                require(wanted=={k:original_backup['files'][f'scientific/{source}/arms/{model}/result.json'][k] for k in ('bytes','sha256')}, 'Old training receipt not bound to source')
                require(trained['status']=='passed' and trained['policy_id']==model and trained['world_id']==old['world_id']
                        and trained['clone_final_state_sha256']==item['training_state_sha256']==item['evaluation_state_sha256']
                        and trained['actual_verified_optimizer_updates']==96
                        and trained['configuration']==dict(config['training'],seed=row['source_training_seed'],data_seed=row['source_training_seed']),
                        'Old/new optimizer settings or seed differ')
                old_schedule=ROOT/'evidence/colab_spillover_correction_part1_completed_v01/scientific'/source/'arms'/model/'intended_schedule.json'
                require(record(old_schedule)==trained['artifacts']['intended_schedule.json'], 'Old intended schedule fingerprint differs')
                with np.load(ROOT/row['dataset_dir']/model/'train.npz',allow_pickle=False) as archive:fragments=archive['fragments']
                source_schedule=load(ROOT/row['dataset_dir']/model/'schedule.json')
                expected=expected_batches(fragments,[b['fragment_ids'] for b in source_schedule['batches']])
                require(load(old_schedule)['batches']==expected, 'New intended input batches differ from original training')
                runtime(trained,config['environment'])
        originals.append(source)
    require(Counter(originals)==Counter({'world_03':1,'world_04':1}), 'Each source must have one fresh seed2 cell')
    return dict(payloads=42,prediction_arrays=14,source_run_id=reference['source_run_id'],read_only=True,
                same_training_configuration_and_all_96_input_batches_as_original_verified=True,
                original_training_seed=2275522031,new_training_seed=3102646579,unchanged_sampler_seed=2275522031)


def verify_admission(config,package):
    """Check the actual bootstrap binding and immutable independent A1 audit copies."""
    spec=config['A1_admission'];path=ROOT/spec['path'];item=record(path)
    require(spec['path']=='data/a2_admission_v01/manifest.json'
            and item=={k:spec[k] for k in ('bytes','sha256')}==package['source_files'][spec['path']],
            'A1 admission manifest not bound to source/config')
    manifest=load(path);binding=load(RUN/'A1_admission_binding.json')
    source='correction_a1_v01_20261106T012655_079317Z'
    require(manifest['status']=='audited_A1_pass_admits_A2_preparation'
            and manifest['source_run_id']==source and manifest['source_base_world']=='base_02'
            and manifest['A1_engineering_gate_passed'] is True and manifest['A1_primary_rows']==180
            and manifest['A1_maximum_primary_loss_rms']==0
            and set(manifest['files'])=={'integrity','arithmetic','download','verification'},
            'Audited A1 admission prerequisite differs')
    require(binding==dict(path=spec['path'],record=item,copied_audit_files=manifest['files'],source_run_id=source,verified=True,
        scope='Frozen A1 audit records admit A2; they are not new A2 observations'), 'Live A1 admission binding differs')
    audits={}
    for role,pin in manifest['files'].items():
        p=ROOT/pin['path'];original=ROOT/pin['original_local_path'];wanted={k:pin[k] for k in ('bytes','sha256')}
        require(p.resolve()==p and p.parent==path.parent and record(p)==record(original)==wanted
                and wanted==package['source_files'][pin['path']], 'A1 copied audit bytes/origin differ')
        audits[role]=load(p);require(audits[role]['run_id']==source,'Mixed A1 source audit run')
    require(audits['integrity']['status']=='passed_independent_local_nonweight_and_runtime_evidence_integrity'
            and audits['integrity']['scientific_updates']==2304
            and audits['integrity']['denominators']['trained_policies']==dict(planned=24,passed=24,failed=0,missing=0),
            'A1 integrity audit does not admit A2')
    math=audits['arithmetic']
    require(math['audit_passed'] is True and math['engineering_gate_passed'] is True
            and math['primary_engineering_rows']==180 and math['maximum_primary_loss_rms']==0
            and math['all_native_prediction_arrays_bitwise_equal'] is True and math['native_prediction_full_array_pair_count']==42,
            'A1 arithmetic audit does not admit A2')
    require(audits['download']['manifest_stable_during_local_audit'] is True
            and audits['download']['final_full_readback_passed'] is True
            and audits['verification']['status']=='passed_completed_A1_result_audit'
            and audits['verification']['trained_models']==24 and audits['verification']['optimizer_updates']==2304,
            'A1 stable final verification does not admit A2')
    return dict(binding_record=record(RUN/'A1_admission_binding.json'),manifest_record=item,
                copied_audits=4,source_run_id=source,read_only_historical_admission=True)


def verify_evaluation(out,policy,identity,row,ev,whole,expected_state,process,previous_time,environment):
    evaluation=out/'evaluation'/policy;e=load(evaluation/'result.json')
    require(e['status']=='passed' and e['arm']==e['policy_id']==policy and all(e[k]==v for k,v in identity.items()), 'Evaluation identity differs')
    runtime(e,environment)
    require(whole['evaluation_model_state_sha256_per_model'][policy]==e['evaluation_model_state_sha256']
            and whole['runtime_environment_per_model'][policy]=={k:e[k] for k in
                ('versions','platform','precision','cuda_device_probe','historical_environment_contract')},
            'Completion state/environment differs from actual new evaluation receipt')
    require(e['model_predictions_saved'] is True and e['effect_metrics_computed'] is False and e['actual_forward_calls']==24
            and e['independent_univariate_inputs']==192 and e['prediction_shape']==[3,64,16] and e['native_prediction_dtype']=='float32'
            and e['model_state_unchanged'] is True, 'Evaluation completion differs')
    require(e['model_origin']==('frozen_base' if policy=='F' else 'fresh_trained_policy'), 'Model origin differs')
    require(e['training_result']==(None if policy=='F' else record(out/'arms'/policy/'result.json')), 'Evaluation training provenance differs')
    require(record(evaluation/'result.json')==whole['evaluation_result_files'][policy], 'Evaluation completion record differs')
    require(previous_time<=time(e['created_utc'])<time(e['finished_utc']), 'Policy evaluation chronology differs')
    require(time(process['started_utc'])<=time(e['created_utc'])<=time(e['finished_utc'])<=time(process['finished_utc']), 'Evaluation lies outside supervised process')
    require(set(e['artifacts'])=={'predictions.npz','prediction_audit.json','evaluation_state.json','evaluation_model_state.json'}, 'Evaluation artifact set differs')
    for name,item in e['artifacts'].items():require(record(evaluation/name)==item, 'Evaluation artifact bytes differ')
    provenance=whole['prediction_provenance'][policy]
    require(provenance['source']==('fresh_frozen_base_evaluation' if policy=='F' else 'fresh_audited_policy_training_and_evaluation')
            and provenance['path']=='evaluation/'+policy+'/predictions.npz'
            and {k:provenance[k] for k in ('bytes','sha256')}==record(evaluation/'predictions.npz'), 'New prediction provenance differs')
    st=load(evaluation/'evaluation_state.json');pa=load(evaluation/'prediction_audit.json')
    for value in (st,pa):require(value['status']=='passed' and value['policy_id']==policy and all(value[k]==v for k,v in identity.items()), 'Evaluation evidence identity differs')
    require(st['sha256']==e['evaluation_model_state_sha256']==expected_state['sha256'] and st['state_unchanged'] is True
            and st['forward_calls']==24 and st['independent_univariate_inputs']==192 and st['prediction_shape']==[3,64,16]
            and st['native_prediction_dtype']=='float32' and st['cross_learning'] is False
            and len(st['native_quantiles'])==13 and st['native_quantiles'].count(.5)==1, 'Reload/median state differs')
    require(state(evaluation/'evaluation_model_state.json',expected_state['sha256'])==expected_state, 'Reloaded model state records differ')
    with np.load(evaluation/'predictions.npz',allow_pickle=False) as a:
        require(a.files==['median'], 'Prediction fields differ');pred=a['median']
        require(pred.dtype==np.float32 and pred.shape==(3,64,16) and np.isfinite(pred).all(), 'Native prediction arrays differ')
    require(pa['forward_calls']==len(pa['events'])==24 and pa['independent_inputs']==192 and pa['cross_learning'] is False, 'Prediction counts/isolation differ')
    contexts=np.concatenate([ev['pre_context'],ev['post_context'],ev['repeat_context']])
    for i,event in enumerate(pa['events']):
        start=i*8;groups=np.asarray(event['group_ids'],dtype=np.int64)
        require(event['arm']==event['policy_id']==policy and event['world_id']==identity['world_id']
                and event['source_world_id']==row['source_world_id'] and event['source_world_key']==row['source_world_key']
                and event['diagnostic_cell_key']==row['world_key'] and event['repeat_id']==row['repeat_id']
                and event['execution_config_sha256']==CONFIG_SHA and event['device']=='cuda'
                and event['source_training_seed']==event['training_data_seed']==event['data_sampler_seed']==row['source_training_seed']==2275522031
                and event['training_rng_seed']==row['training_seed']==3102646579
                and event['input_start']==start and event['input_end_exclusive']==start+8 and event['input_count']==8
                and event['num_output_patches']==1 and event['group_ids_dtype']=='int64'
                and groups.shape==(8,) and len(np.unique(groups))==8 and event['group_ids_hash']==ah(groups)
                and event['context_hash']==ah(contexts[start:start+8])
                and event['future_covariates_hash']==ah(np.full((8,16),np.nan,dtype=np.float32)), 'Actual prediction input differs')
        require(time(e['created_utc'])<=time(event['utc'])<=time(e['finished_utc']), 'Prediction event outside evaluation interval')
    return e


def main():
    global RUN_ID, RUN
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--run-id',default=RUN_ID);ap.add_argument('--run-dir',type=Path,default=RUN);args=ap.parse_args()
    RUN_ID=args.run_id;RUN=args.run_dir.absolute()
    require(RUN_ID.startswith('correction_a2_v01_') and RUN.resolve()==RUN and RUN.is_relative_to(ROOT), 'Unreviewed A2 run identity/path')
    require('torch' not in sys.modules, 'Model runtime imported')
    require(not OUT.exists(), 'Existing integrity audit must be preserved')
    config=load(ROOT/CONFIG);release=load(ROOT/'dist/correction_a2_bundle_manifest_v01.json')
    require(sha(ROOT/CONFIG)==CONFIG_SHA, 'Execution config changed')
    require(len(config['frozen_files'])==323,'Unexpected frozen file denominator')
    for relative,item in config['frozen_files'].items():require(record(ROOT/relative)==item, 'Frozen execution file changed: '+relative)
    backup=load(RUN/'backup_manifest.json');progress=load(RUN/'a2_progress.json');package=load(RUN/'package_receipt.json')
    keys=sorted(w['world_key'] for w in config['worlds'])
    require(keys==['seed2_G0','seed2_G1'] and len(config['worlds'])==2, 'Frozen world denominator differs')
    require(backup['run_id']==progress['run_id']==package['run_id']==RUN_ID, 'Run identity differs')
    require(backup['scientific_result_passed'] is True and backup['final_full_readback_passed'] is True
            and backup['copy_readback_passed'] is True and backup['completed_worlds']==backup['world_full_readback_passed']==keys
            and backup['planned_world_count']==2 and backup['planned_trained_models']==12
            and backup['scientific_stage_attempted'] is True and backup['scientific_training_started'] is True
            and backup['resume_supported'] is False, 'Remote final readback incomplete')
    require(progress['status']=='passed' and progress['current_stage']=='final_readback'
            and progress['world_order']==progress['completed_worlds']==config['world_order']
            and progress['execution_config_sha256']==CONFIG_SHA and progress['batch_gpu_name']==GPU
            and progress['resume_supported'] is False, 'Progress/config/order differs')
    index=load(RUN/'drive_file_index.json');remote={x['path']:x for x in index}
    require(len(remote)==len(index) and set(remote)==set(backup['files'])|{'backup_manifest.json'}, 'Remote inventory differs')
    require(int(remote['backup_manifest.json']['bytes'])==(RUN/'backup_manifest.json').stat().st_size,
            'Current remote backup receipt size differs')
    require(not any('candidate' in Path(p).name for p in backup['files']), 'Unexpected candidate-seal stage in A2 evidence')
    local=[];remote_only=[]
    for relative,item in backup['files'].items():
        path=RUN/relative
        require(path.resolve().is_relative_to(RUN.resolve()) and int(remote[relative]['bytes'])==item['bytes']
                and item['source_stable_during_copy'] is True, 'Backup path/size/stability differs')
        if path.is_file():
            require(record(path)=={k:item[k] for k in ('bytes','sha256')}, 'Local backup bytes differ: '+relative);local.append(relative)
        else:
            require(relative.endswith('/final_model/model.safetensors'), 'Missing nonweight evidence: '+relative);remote_only.append(relative)
    require(len(package['source_files'])==337 and package['zip']==release['bundle'] and package['source_files']==release['source_files'], 'Released source provenance differs')
    for relative,item in package['source_files'].items():require(record(ROOT/relative)==item, 'Released source changed: '+relative)
    binding=load(RUN/'reference_package_binding.json')
    require(binding['path']==config['reference']['path'] and binding['record']==record(ROOT/binding['path'])
            and binding['record']==package['source_files'][binding['path']], 'Packaged historical reference binding differs')
    admission=verify_admission(config,package)
    reference=verify_reference(config)
    baseline=load(args.baseline)['sha256'];changed_baseline=[p for p,h in baseline.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    require(len(baseline)==5835 and not changed_baseline,'Pre-result baseline changed/denominator differs: '+repr(changed_baseline))
    processes={};raw_processes={}
    for path in sorted(RUN.glob('*_process.json')):
        p=load(path);raw_processes[path.name]=p
        require(p['status']=='process_completed' and p['returncode']==0 and p['independent_deadline_fired'] is False, 'Supervised process failed: '+path.name)
        require(p['elapsed_seconds']<p.get('effective_timeout_seconds',p['timeout_seconds'])+2, 'Process deadline differs')
        require(time(p['started_utc'])<time(p['finished_utc']), 'Nonpositive process wall interval')
        processes[path.name]={k:p[k] for k in ('elapsed_seconds','timeout_seconds','started_utc','finished_utc')}
    expected_scientific=[];expected_commands={}
    remote_work='/content/pea_controlled_runs/'+RUN_ID
    remote_source=remote_work+'/source/Pretraining_Exposure_Audit'
    remote_python=remote_work+'/venv/bin/python'
    remote_scientific=remote_source+'/evidence/controlled_scientific/'+RUN_ID
    for i,key in enumerate(config['world_order'],1):
        row=next(w for w in config['worlds'] if w['world_key']==key);prefix=f'world_{i:02}_{key}'
        expected_scientific.extend([prefix+'_preflight_process.json',prefix+'_evaluate_F_process.json'])
        common=[remote_python,remote_source+'/scripts/run_correction_a2_v01.py','--config',remote_source+'/'+CONFIG,'--world',key,'--output',remote_scientific+'/'+key]
        expected_commands[prefix+'_preflight_process.json']=(common+['--stage','preflight','--gate-result',remote_source+'/evidence/controlled_startup/'+RUN_ID+'_b8_gate/result.json'],60)
        expected_commands[prefix+'_evaluate_F_process.json']=(common+['--stage','evaluate','--policy','F'],300)
        for policy in row['arm_order']:
            expected_scientific.extend([prefix+'_train_'+policy+'_process.json',prefix+'_evaluate_'+policy+'_process.json'])
            expected_commands[prefix+'_train_'+policy+'_process.json']=(common+['--stage','train','--policy',policy],1200)
            expected_commands[prefix+'_evaluate_'+policy+'_process.json']=(common+['--stage','evaluate','--policy',policy],300)
        expected_scientific.append(prefix+'_completion_process.json')
        expected_commands[prefix+'_completion_process.json']=([remote_python,remote_source+'/scripts/aggregate_correction_a2_v01.py','--config',remote_source+'/'+CONFIG,'--results-dir',remote_scientific,'--world',key,'--output',remote_scientific+'/'+key+'/completion.json'],300)
    expected_scientific.append('aggregate_all_a2_seed_cells_process.json')
    expected_commands['aggregate_all_a2_seed_cells_process.json']=([remote_python,remote_source+'/scripts/aggregate_correction_a2_v01.py','--config',remote_source+'/'+CONFIG,'--results-dir',remote_scientific,'--output',remote_scientific+'/batch_result.json'],600)
    for name,(command,timeout) in expected_commands.items():
        p=raw_processes[name]
        require(p['command']==command and p['label']+'_process.json'==name and p['timeout_seconds']==timeout
                and 0<p['effective_timeout_seconds']<=timeout and p['scientific_C_E_experiment'] is True,'Supervised scientific command/timeout differs: '+name)
    require(len({raw_processes[n]['batch_absolute_deadline_monotonic'] for n in expected_scientific})==1,'Batch launch deadline differs between stages')
    require({k for k in processes if k.startswith(('world_','seal_','aggregate_'))}==set(expected_scientific), 'Scientific process roster differs')
    expected_setup=['00a_bootstrap_uv','00b_install_python312','01_create_venv','02_install_torch','03_install_packages',
                    '04_pip_check','05_pip_freeze','06_cuda_environment_check','07_download_pinned_model','08_engineering_b8_gate']
    expected_all=[name+'_process.json' for name in expected_setup]+expected_scientific
    require(set(processes)==set(expected_all) and len(processes)==41, 'Setup/scientific process denominator differs')
    require(all(time(processes[a]['finished_utc'])<=time(processes[b]['started_utc']) for a,b in zip(expected_all,expected_all[1:])), 'Supervised setup/world/arm/completion/scoring order differs')
    gate=RUN/'engineering_gate';g=load(gate/'result.json');gp=g['platform']
    require(g['status']=='passed' and g['actual_verified_optimizer_updates']==g['actual_forward_calls']==2
            and g['actual_consumed_training_examples']==16 and g['base_all_state_unchanged'] is True
            and g['device']=='cuda' and g['batch_size']==8 and g['planned_steps']==2
            and g['gradient_accumulation_steps']==1 and g['dtype']=='float32' and g['finetune_mode']=='full'
            and g['revision']==REV and g['model']==config['model']['id'], 'Engineering gate incomplete')
    require(gp['cuda_device_name']==GPU and GPU in config['environment']['gpu_names_allowed_exact']
            and gp['cuda_capability']==[8,0] and gp['visible_gpu_count']==1 and gp['cuda_available'] is True
            and gp['python']=='3.12.11' and gp['compiled_cuda']=='13.2' and gp['torch_runtime_version']=='2.15.0+cu132'
            and g['cuda_device_probe']['arithmetic_probe_passed'] is True
            and g['cuda_device_probe']['driver_versions']==['580.82.07'], 'Gate GPU/device/software differs')
    require(all(g[k] is False for k in ('study_dataset_opened','evaluation_data_opened','scientific_C_E_experiment','effect_metrics_computed')), 'Engineering gate crossed scientific boundary')
    require(g['script_hashes']=={name:sha(ROOT/'scripts'/name) for name in ('smoke_controlled_training_cuda.py','controlled_training_cuda_runtime.py')}, 'Engineering sources differ')
    require(g['artifact_hashes']=={n:v['sha256'] for n,v in config['model']['artifacts'].items()},'Pinned base artifact hashes differ')
    require(g['versions']=={k:v for k,v in config['environment']['required_packages'].items() if k!='numpy'}
            and g['cuda_execution_settings']==dict(matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False,float32_matmul_precision='highest',exact_bitwise_reproducibility_claimed=False),'Engineering precision/dependencies differ')
    gate_process=raw_processes['08_engineering_b8_gate_process.json']
    require(gate_process['command']==[remote_python,remote_source+'/scripts/smoke_controlled_training_cuda.py','--device','cuda','--steps','2','--batch-size','8','--output',remote_source+'/evidence/controlled_startup/'+RUN_ID+'_b8_gate']
            and time(gate_process['started_utc'])<=time(g['created_utc'])<=time(g['finished_utc'])<=time(gate_process['finished_utc']),'Engineering gate command/interval differs')
    with np.load(gate/'engineering_background.npz',allow_pickle=False) as a:bg=a['fragments'].copy()
    require(bg.dtype==np.float32 and bg.shape==(8,144) and np.isfinite(bg).all()
            and g['engineering_data_sha256']==sha(gate/'engineering_background.npz'),'Independent engineering fragments differ')
    gate_intended=load(gate/'intended_schedule.json')
    require(gate_intended['seed']==73190421 and gate_intended['batches']==expected_batches(bg,[list(range(8))]*2),'Engineering seed/schedule differs')
    gl=ledger(gate/'audit.json',expected_batches(bg,[list(range(8))]*2),2)
    base_state=state(gate/'base_initial_state.json',BASE)
    require(gl['final_state_sha256']==g['clone_final_state_sha256'] and base_state==state(gate/'base_final_state.json',BASE), 'Engineering model evidence differs')
    state(gate/'clone_final_state.json',gl['final_state_sha256'])
    worlds={};weights={};configs=[];last_end=time(g['finished_utc']);states=[];completion_processes=[]
    require({p.name for p in (RUN/'scientific').iterdir() if p.is_dir()}==set(keys),'Unexpected/missing scientific world directory')
    for key in config['world_order']:
        row=next(w for w in config['worlds'] if w['world_key']==key);out=RUN/'scientific'/key
        prefix=f"world_{config['world_order'].index(key)+1:02}_{key}"
        training=dict(config['training'],seed=row['training_seed'],data_seed=row['source_training_seed'])
        identity=dict(config_sha256=CONFIG_SHA,execution_config_sha256=CONFIG_SHA,runner_sha256=sha(ROOT/'scripts/run_correction_a2_v01.py'),
            design_sha256=config['design']['sha256'],source_design_sha256=config['source_design']['sha256'],
            data_manifest_sha256=config['source_data_manifest']['sha256'],world_key=key,world_id=row['world_id'],
            source_world_key=row['source_world_key'],source_world_id=row['source_world_id'],repeat_id=row['repeat_id'],base_revision=REV,
            experiment_id='correction_a2_v01',execution_id=config['execution_id'],training_seed=row['training_seed'],
            source_training_seed=row['source_training_seed'],training_data_seed=row['source_training_seed'],
            training_rng_seed=row['training_seed'],data_sampler_seed=row['source_training_seed'],
            new_generated_world=False,reused_source_inputs=True,data_seed=row['data_seed'],
            cohort_role='targeted_fixed_input_new_training_seed_sensitivity',base_world=row['base_world'],group_level=row['group_level'],part_id=1,
            independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False)
        ev,metadata,expected=verify_inputs(row)
        pre=load(out/'preflight.json');whole=load(out/'completion.json');gr=load(out/'gate_receipt.json');scored=load(out/'result.json')
        require({p.name for p in (out/'arms').iterdir() if p.is_dir()}==set(POLICIES)
                and {p.name for p in (out/'evaluation').iterdir() if p.is_dir()}==set(MODELS),'World arm/evaluation denominator differs')
        for value in (pre,whole,scored):require(value['status']=='passed' and all(value[k]==v for k,v in identity.items()), 'World identity differs')
        require(pre['batch_run_id']==whole['batch_run_id']==RUN_ID and pre['batch_gpu_name']==whole['batch_gpu_name']==GPU
                and pre['gate_batch_run_id']==RUN_ID+'_b8_gate' and pre['intended_batches']==expected
                and record(out/'gate_receipt.json')==pre['gate_receipt'], 'Preflight binding differs')
        contexts=np.concatenate([ev['pre_context'],ev['post_context'],ev['repeat_context']])
        require(pre['intended_evaluation_context_hashes']==[ah(contexts[i:i+8]) for i in range(0,192,8)]
                and pre['actual_training_updates']==0 and pre['model_predictions_generated'] is False
                and pre['scientific_effects_computed'] is False and pre['effect_metrics_computed'] is False, 'Preflight data/scoring boundary differs')
        gate_relative='evidence/controlled_startup/'+RUN_ID+'_b8_gate/result.json'
        require(pre['gate_result_relative_path']==gr['gate_result_relative_path']==gate_relative
                and gr['batch_run_id']==RUN_ID and gr['status']=='passed' and gr['result']==g, 'Wrong engineering gate receipt')
        for name,item in gr['files'].items():require(record(gate/name)==item, 'Gate receipt payload differs')
        require(last_end<=time(pre['created_utc']), 'World order differs');last_end=time(pre['created_utc'])
        p=processes[prefix+'_preflight_process.json']
        require(time(p['started_utc'])<=last_end<=time(p['finished_utc']),'Preflight lies outside supervised process')
        ef=verify_evaluation(out,'F',identity,row,ev,whole,base_state,processes[prefix+'_evaluate_F_process.json'],last_end,config['environment'])
        last_end=time(ef['finished_utc']);arms={};evaluations={'F':dict(seconds=ef['elapsed_seconds'],state_sha256=BASE,forwards=24)}
        for policy in row['arm_order']:
            directory=out/'arms'/policy;r=load(directory/'result.json')
            require(r['status']=='passed' and r['arm']==r['policy_id']==policy and all(r[k]==v for k,v in identity.items()), 'Arm identity differs')
            require(r['configuration']==training and r['final_weights_serialization_verified'] is True
                    and r['evaluation_arrays_loaded'] is False and r['effect_metrics_computed'] is False
                    and r['resume_supported'] is False and r['optimizer_checkpoint_saved'] is False, 'Arm configuration/boundaries differ')
            runtime(r,config['environment'])
            require(r['actual_verified_optimizer_updates']==r['actual_forward_calls']==96 and r['actual_consumed_training_examples']==768
                    and r['base_all_state_unchanged'] is True and r['base_initial_state_sha256']==r['base_final_state_sha256']==BASE
                    and r['parameter_count']==r['trainable_parameter_count']==118985888, 'Arm training/base/counts differ')
            require(backup['actual_scientific_counts'][key][policy]==dict(forward_attempted=96,verified_optimizer_updates=96), 'Backup dose differs')
            require(last_end<=time(r['created_utc'])<time(r['finished_utc']), 'Policy training chronology differs');last_end=time(r['finished_utc'])
            process=processes[prefix+'_train_'+policy+'_process.json']
            require(time(process['started_utc'])<=time(r['created_utc'])<=time(r['finished_utc'])<=time(process['finished_utc']), 'Training lies outside supervised process')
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
            events=load(directory/'audit.json')['events']
            require(time(r['created_utc'])<=time(events[0]['utc'])<=time(events[-1]['utc'])<=time(r['finished_utc']), 'Training ledger outside arm interval')
            canonical=sum(count for i,count in audit['fragment_counts'].items() if metadata[policy]['fragments'][i]['label_source']=='canonical_eval_pre')
            dose=r['actual_dose'];windows=0 if policy=='C' else 128;labels=windows*16
            require(dose['policy_id']==policy and dose['canonical_target_pre_window_presentations']==canonical==windows
                    and dose['canonical_target_pre_label_presentations']==labels and dose['fragment_presentations']==768
                    and dose['unique_fragments']==192 and dose['label_scalar_presentations']==12288
                    and dose['per_fragment_presentations']=={str(i):4 for i in range(192)}, 'Committed policy exposure differs')
            require(state(directory/'base_initial_state.json',BASE)==state(directory/'base_final_state.json',BASE)==base_state, 'Base state manifest changed')
            final=state(directory/'clone_final_state.json',audit['final_state_sha256']);states.append(final['sha256'])
            weight=directory/'final_model/model.safetensors';name=weight.relative_to(RUN).as_posix()
            require(not weight.exists(),'This audit scope excludes local weight tensor inspection; do not mislabel it')
            weights[name]=dict(**{k:backup['files'][name][k] for k in ('bytes','sha256')},drive_id=remote[name]['id'],
                current_drive_metadata_size_verified=True,remote_final_full_readback_recorded=True,local_payload_verified=False,local_tensors_verified=0)
            configs.append(load(directory/'final_model/config.json'))
            e=verify_evaluation(out,policy,identity,row,ev,whole,final,processes[prefix+'_evaluate_'+policy+'_process.json'],last_end,config['environment'])
            last_end=time(e['finished_utc']);evaluations[policy]=dict(seconds=e['elapsed_seconds'],state_sha256=final['sha256'],forwards=24)
            audit.pop('fragment_counts')
            arms[policy]=dict(**audit,canonical_windows=windows,canonical_labels=labels,
                train_seconds=r['training_elapsed_seconds_including_audit'],train_stage_seconds=r['elapsed_seconds'],
                peak_allocated_bytes=r['peak_cuda_allocated_bytes'],peak_reserved_bytes=r['peak_cuda_reserved_bytes'],
                driver=r['historical_environment_contract']['driver_version'],driver_matches_historical=r['historical_environment_contract']['driver_matches_historical'])
        require(whole['arm_order']==row['arm_order'] and time(whole['finished_utc'])==last_end
                and whole['actual_optimizer_updates_per_policy']=={p:96 for p in POLICIES}
                and whole['actual_evaluation_forwards_per_model']=={p:24 for p in MODELS}
                and whole['actual_canonical_windows_per_policy']=={p:0 if p=='C' else 128 for p in POLICIES}
                and whole['actual_canonical_labels_per_policy']=={p:0 if p=='C' else 2048 for p in POLICIES}
                and whole['independent_base_worlds']==1 and whole['new_independent_base_worlds']==0
                and whole['cell_not_independent_of_other_seeds_or_G'] is True
                and whole['new_policy_count']==6 and whole['evaluation_model_count']==7
                and whole['final_model_weights_saved'] is True and whole['model_predictions_saved'] is True
                and whole['effect_metrics_computed'] is False and whole['comparison_metrics_computed'] is False
                and whole['scoring_deferred_until_all_a2_cells_validated'] is True
                and whole['aggregator_sha256']==sha(ROOT/'scripts/aggregate_correction_a2_v01.py'), 'World completion differs')
        require(set(whole['arm_result_files'])==set(POLICIES) and set(whole['evaluation_result_files'])==set(whole['prediction_provenance'])==set(MODELS),'Completion denominator differs')
        for k,v in whole.items():
            if k!='comparison_metrics_computed':require(scored[k]==v,'Scored completion metadata differs: '+k)
        require(scored['effect_metrics_computed'] is False and scored['comparison_metrics_computed'] is True
                and scored['all_a2_cells_validated_before_scoring'] is True
                and scored['completion_file']==record(out/'completion.json')
                and scored['comparison_rows_referencing_cell']==210, 'A2 scored completion provenance differs')
        cp=processes[prefix+'_completion_process.json'];completion_processes.append(cp)
        require(last_end<=time(cp['started_utc']), 'Completion process precedes finished evaluations')
        last_end=time(cp['finished_utc'])
        worlds[key]=dict(world_id=row['world_id'],source_world_key=row['source_world_key'],source_world_id=row['source_world_id'],
            repeat_id=row['repeat_id'],data_seed=row['data_seed'],training_seed=row['training_seed'],
            arm_order=row['arm_order'],started_utc=pre['created_utc'],finished_utc=whole['finished_utc'],arms=arms,evaluations=evaluations)
    summary=load(RUN/'scientific/batch_result.json')
    require(summary['status']=='passed' and summary['batch_run_id']==RUN_ID and summary['batch_gpu_name']==GPU
            and summary['execution_config_sha256']==CONFIG_SHA
            and summary['aggregator_sha256']==sha(ROOT/'scripts/aggregate_correction_a2_v01.py')
            and summary['runner_sha256']==sha(ROOT/'scripts/run_correction_a2_v01.py')
            and summary['scoring_sha256']==sha(ROOT/'scripts/correction_a2_scoring_v01.py')
            and summary['world_count']==summary['completed_worlds']==summary['training_cells']==2
            and summary['new_policy_count']==12 and summary['evaluation_model_count']==14
            and summary['actual_total_optimizer_updates']==1152 and summary['actual_total_evaluation_forwards']==336
            and summary['actual_total_canonical_windows']==1280 and summary['actual_total_canonical_labels']==20480
            and summary['development_only'] is True and summary['independent_validation_design'] is False
            and summary['independent_base_worlds']==1 and summary['new_independent_base_worlds']==0
            and summary['new_generated_world'] is False and summary['reused_source_inputs'] is True
            and summary['effect_metrics_computed'] is False and summary['comparison_metrics_computed'] is True
            and summary['all_a2_cells_validated_before_scoring'] is True and summary['final_correction_analysis'] is False
            and summary['A3_auto_started'] is False and summary['requires_local_audit'] is True
            and summary['new_model_execution_by_aggregator'] is False
            and summary['statistical_confirmation_claimed'] is False
            and all(summary[k] is None for k in ('confidence_intervals','p_values','power'))
            and summary['seed_sensitivity_gate_applied'] is False and 'engineering_gate_passed' not in summary
            and summary['finite_policy_contrasts_computed'] is True and summary['seed_values_total']==2,
            'A2 batch completion differs; cross-seed differences have no pass gate')
    require(summary['reference_arrays']==14 and summary['new_prediction_arrays']==14
            and summary['reference_manifest']==record(ROOT/config['reference']['path'])
            and summary['original_reference_read_only'] is True and summary['A1_admission']==config['A1_admission'],
            'Original/new prediction denominator, admission or reference role differs')
    require(record(RUN/'scientific/seed_comparisons.csv')==summary['comparison_table'], 'Comparison table backup differs')
    expected_tables={'seed_comparisons':420,'policy_contrasts':600,'policy_seed_changes':300,
                     'p0_state_slices':480,'p0_state_seed_changes':240}
    require(summary['diagnostic_row_counts']==expected_tables and summary['descriptive_rows']==420
            and summary['primary_sensitivity_rows']==60 and len(summary['comparison_rows'])==420,
            'A2 descriptive diagnostic denominator differs')
    require(set(summary['diagnostic_rows'])==set(expected_tables)-{'seed_comparisons'}
            and set(summary['diagnostic_tables'])=={name+'.csv' for name in expected_tables if name!='seed_comparisons'},
            'A2 missing/extra diagnostic tables')
    for name,count in expected_tables.items():
        csv_path=RUN/'scientific'/(name+'.csv')
        if name!='seed_comparisons':
            require(len(summary['diagnostic_rows'][name])==count and record(csv_path)==summary['diagnostic_tables'][name+'.csv'],
                    'A2 diagnostic JSON/CSV fingerprint differs: '+name)
        with csv_path.open(newline='') as stream:
            require(len(list(csv.DictReader(stream)))==count, 'A2 diagnostic CSV row denominator differs: '+name)
    require([w['world_key'] for w in summary['worlds']]==summary['world_order']==config['world_order'], 'Batch cell roster differs')
    for w in summary['worlds']:require(w==load(RUN/'scientific'/w['world_key']/'result.json'), 'Batch embedded cell differs')
    aggregate_process=processes['aggregate_all_a2_seed_cells_process.json']
    require(all(time(p['finished_utc'])<=time(aggregate_process['started_utc'])<=time(summary['reference_read_started_utc']) for p in completion_processes)
            and time(aggregate_process['started_utc'])<=time(summary['created_utc'])<=time(aggregate_process['finished_utc'])
            and time(backup['copied_utc'])>=time(aggregate_process['finished_utc']), 'Both-cell completion/reference comparison/final backup order differs')
    require(backup['seed_sensitivity_gate_applied'] is False and 'engineering_gate_passed' not in backup and backup['execution_complete'] is True,
            'Final backup improperly confounds scientific gate and execution completion')
    require(all(c==configs[0] for c in configs), 'Saved architectures differ')
    require(len(weights)==len(remote_only)==12 and set(remote_only)==set(weights), 'Unexpected saved weight roster')
    require(sum(w['bytes'] for w in weights.values())==config['completion']['weight_bytes']==5711560416,'Final weight byte denominator differs')
    require(all(w['bytes']==475963368 for w in weights.values()), 'Individual final weight file byte count differs')
    require('torch' not in sys.modules, 'Unexpected model runtime import')
    changed_baseline=[p for p,h in baseline.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    require(not changed_baseline,'Baseline changed during audit: '+repr(changed_baseline))
    report=dict(status='passed_independent_local_nonweight_and_runtime_evidence_integrity',
        verified_utc=datetime.now(timezone.utc).isoformat(),run_id=RUN_ID,actual_batch_gpu=GPU,
        independent_base_worlds=1,new_independent_base_worlds=0,dependent_training_cells=2,final_correction_analysis=False,
        seed_sensitivity_gate_applied=False,cross_seed_outcome_never_controls_execution_success=True,
        backup_payloads=len(backup['files']),remote_inventory_files=len(remote),local_payloads_verified=len(local),
        remote_only_weight_files=remote_only,remote_only_weight_bytes=sum(backup['files'][p]['bytes'] for p in remote_only),
        remote_final_full_readback_recorded=True,source_files_verified=len(package['source_files']),frozen_execution_files_verified=len(config['frozen_files']),
        pre_result_baseline_files_preserved=len(baseline),baseline_path=str(args.baseline),worlds=worlds,processes=processes,weight_files=weights,
        denominators=dict(training_cells=dict(planned=2,passed=2,failed=0,missing=0),independent_base_worlds=dict(planned=1,passed=1,failed=0,missing=0),trained_policies=dict(planned=12,passed=12,failed=0,missing=0),
            evaluated_models=dict(planned=14,passed=14,failed=0,missing=0),supervised_processes=dict(planned=41,passed=41,failed=0,missing=0),
            nonweight_payloads=dict(planned=len(backup['files'])-12,verified=len(local),missing=0),
            actual_weight_tensors=dict(planned=2040,locally_verified=0,not_locally_inspected=2040)),
        scientific_updates=1152,scientific_fragment_presentations=9216,scientific_label_scalar_presentations=147456,scientific_ledger_events=10380,
        canonical_target_pre_windows=1280,canonical_target_pre_labels=20480,evaluation_forwards=336,evaluation_independent_inputs=2688,
        native_float32_prediction_scalars=43008,final_state_manifests_verified=12,final_state_manifest_tensor_records=2040,
        evaluation_model_state_manifests_verified=14,evaluation_state_manifest_tensor_records=2380,unique_final_state_hashes=len(set(states)),
        actual_local_weight_tensors_verified=0,engineering_gate=dict(updates=2,presentations=16,events=19,same_run=True),
        world_order=config['world_order'],all_saved_model_configs_identical=True,all_two_unscored_completions_before_comparison_verified=True,
        old_reference_provenance_verified=True,reference_pack=reference,reference_package_binding=binding,A1_admission=admission,
        diagnostic_table_rows=expected_tables,new_training_seed=3102646579,unchanged_sampler_seed=2275522031,
        all_new_prediction_inputs_freshly_executed=True,no_missing_or_failed_cells_excluded=True,A2_completed=True,A3_launched=False,
        resource_totals=dict(training_including_audit_seconds=sum(a['train_seconds'] for w in worlds.values() for a in w['arms'].values()),
            training_stage_seconds=sum(a['train_stage_seconds'] for w in worlds.values() for a in w['arms'].values()),
            evaluation_stage_seconds=sum(e['seconds'] for w in worlds.values() for e in w['evaluations'].values()),
            scientific_supervised_process_seconds=sum(p['elapsed_seconds'] for n,p in processes.items() if n.startswith(('world_','aggregate_'))),
            batch_progress_seconds_before_final_readback=progress['elapsed_seconds'],final_full_readback_utc=backup['copied_utc']),
        scope='Independent CPU integrity audit of two fresh A2 new-seed cells reusing one base world, 12 trained policies and 14 evaluations. No scientific effect recomputation, production runner/scorer import, model loading, training or inference.',
        temporal_evidence_boundary='Source-pinned immutable completion receipts and supervised process order support both-cell validation before comparison; no claim of independent live observation of each remote operation.',
        weight_verification_boundary='All 12 actual final weight payloads remain remote and zero actual tensors were reread locally. Stable final full-byte readback, runtime serialization/reload state chains and current Drive sizes are recorded evidence, not local tensor inspection.',
        input_fingerprints={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/CONFIG,ROOT/'scripts/verify_replication_result_v01_independent.py',
            ROOT/'dist/correction_a2_bundle_manifest_v01.json',RUN/'backup_manifest.json',RUN/'drive_file_index.json',RUN/'package_receipt.json',RUN/'reference_package_binding.json',ROOT/config['reference']['path']]})
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('worlds','processes','weight_files','input_fingerprints','remote_only_weight_files')},indent=2))


if __name__=='__main__':main()
