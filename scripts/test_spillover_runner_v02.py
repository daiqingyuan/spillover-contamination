"""CPU contracts and tiny synthetic model checks; no scientific/model-cache execution."""
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import run_spillover_stress_v02 as p


def runtime_fixture(c, driver='581.01.01'):
    e=c['environment']
    return dict(versions=deepcopy(e['required_packages']),
        platform=dict(python='3.12.11',system='Linux',machine='x86_64',cuda_device_name=e['gpu_names_allowed_exact'][0],
                      compiled_cuda='13.2',capability=[8,0]),
        precision=dict(dtype='float32',matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False,
                       exact_bitwise_reproducibility_claimed=False),
        cuda_device_probe=dict(driver_versions=[driver],arithmetic_probe_passed=True),
        historical_environment_contract=dict(cuda_device_name=e['gpu_names_allowed_exact'][0],batch_gpu_name=e['gpu_names_allowed_exact'][0],capability=[8,0],device_count=1,
            driver_version=driver,historical_driver=e['historical_driver'],driver_matches_historical=driver==e['historical_driver'],
            accepted=True,driver_compatibility_gate_passed=True,bitwise_common_random_numbers_verified=False))


def state_fixture(arrays):
    tensors={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=p.array_hash(v)) for k,v in sorted(arrays.items())}
    return dict(tensors=tensors,tensor_count=len(tensors),
                sha256=hashlib.sha256(json.dumps(tensors,sort_keys=True,separators=(',',':')).encode()).hexdigest())


def engineering_receipt_fixture(directory,c,gpu='NVIDIA A100-SXM4-40GB'):
    """Artificial, ephemeral ledger bytes for contract tests; never CUDA evidence."""
    directory.mkdir(parents=True)
    fragments=np.arange(8*144,dtype=np.float32).reshape(8,144)/100
    expected=p.expected_input_batches(fragments,[list(range(8))]*2)
    events=[dict(kind='training_initialized',initial_state_sha256=p.BASE_SHA,fresh_optimizer_state=True)]
    chain=p.BASE_SHA
    for index,batch in enumerate(expected):
        final=hashlib.sha256(('artificial_state_'+str(index)).encode()).hexdigest()
        for phase in p.legacy.PHASES:
            event=dict(kind=phase,schedule_index=index,artificial_fixture=True)
            if phase=='drawn':event['fragment_ids']=batch['fragment_ids']
            if phase=='forward_attempted':event.update(device='cuda',actual_batch_hashes={k:v for k,v in batch.items() if k.endswith('_hash')})
            if phase=='finite_native_training_loss':event['value']=1.
            if phase=='finite_gradients_before_optimizer':event.update(finite=True,gradient_tensors=1,gradient_device='cuda',l2_norm_after_native_clipping=.5)
            if phase=='raw_optimizer_step_returned':event['cuda_synchronized']=True
            if phase=='update_completed':event.update(optimizer_step=index+1,fragment_ids=batch['fragment_ids'],state_before=chain,state_after=final,all_state_finite=True,changed_parameter_tensor_count=1)
            events.append(event)
        chain=final
    audit=dict(status='passed',artificial_fixture=True,intended_batches=expected,events=events,actual_consumed_training_examples=16,
        **{k:2 for k in ['drawn_batches','training_steps_entered','forward_attempted','backward_completed','raw_optimizer_step_attempted','raw_optimizer_step_returned','update_completed']})
    np.savez(directory/'engineering_background.npz',fragments=fragments)
    p.write_json(directory/'audit.json',audit);p.write_json(directory/'intended_schedule.json',dict(batches=expected))
    p.write_json(directory/'result.json',dict(status='passed',artificial_fixture=True,device='cuda',batch_size=8,planned_steps=2,
        gradient_accumulation_steps=1,actual_verified_optimizer_updates=2,actual_forward_calls=2,actual_consumed_training_examples=16,
        base_all_state_unchanged=True,base_initial_state_sha256=p.BASE_SHA,base_final_state_sha256=p.BASE_SHA,
        study_dataset_opened=False,evaluation_data_opened=False,scientific_C_E_experiment=False,effect_metrics_computed=False,
        revision=c['model']['revision'],model=c['model']['id'],dtype='float32',finetune_mode='full',clone_final_state_sha256=chain,
        script_hashes={name:c['frozen_files']['scripts/'+name]['sha256'] for name in ['smoke_controlled_training_cuda.py','controlled_training_cuda_runtime.py']},
        engineering_data_sha256=p.file_hash(directory/'engineering_background.npz'),
        platform=dict(cuda_device_name=gpu,cuda_capability=[8,0],visible_gpu_count=1,cuda_available=True,python='3.12.11',compiled_cuda='13.2',torch_runtime_version='2.15.0+cu132'),
        cuda_device_probe=dict(arithmetic_probe_passed=True,driver_versions=['580.82.07'])))
    from spillover_parallel_contract_v02 import make_ack,assemble_binding
    run_id=directory.name.removesuffix('_b8_gate');source=p.parallel_source();part=c['part_id']
    pair={str(k):dict(schema='spillover_parallel_ready_v02',part_id=k,
        run_id=run_id if k==part else f'spillover_stress_v02_part{k}_peer_fixture',gpu=gpu,
        source_binding=source,science_started=False,artificial_fixture=True) for k in (1,2)}
    binding=assemble_binding(part,pair,{k:make_ack(v,pair) for k,v in pair.items()},source)
    p.write_json(directory/'parallel_pair_binding.json',binding)
    return directory/'result.json' 


class PolicyContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.execution=p.validate_execution_config()
        cls.c=p.load_world_config(p.ROOT/p.CONFIG,'world_01')
        cls.identity=p.stage_identity(p.ROOT/p.CONFIG,cls.c)
        cls.policy='E_original'
        cls.fragments,cls.meta,cls.slots=p.load_training(cls.c,cls.policy)

    def test_all_eight_world_seeds_orders_and_thirty_two_native_schedules(self):
        for row in self.execution['worlds']:
            c=p.load_world_config(p.ROOT/p.CONFIG,row['world_key'])
            self.assertEqual(c['source_world_id'],row['world_id'])
            self.assertEqual(c['world_id'],'spillover_stress_v01_'+row['world_key'])
            self.assertEqual(c['training']['seed'],row['training_seed'])
            self.assertEqual(c['training']['data_seed'],row['training_seed'])
            self.assertEqual(c['arm_order'],row['arm_order'])
            for policy in p.POLICIES:
                fragments,meta,slots=p.load_training(c,policy)
                self.assertEqual(len(slots),96)
                self.assertEqual(fragments.dtype,np.float32)
                self.assertEqual(sum(f['label_source']=='canonical_eval_pre' for f in meta['fragments']),0 if policy=='C' else 32)

    def test_modified_config_bytes_and_unreviewed_path_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/p.CONFIG;path.parent.mkdir(parents=True)
            path.write_bytes((p.ROOT/p.CONFIG).read_bytes()+b' ')
            with self.assertRaisesRegex(RuntimeError,'configuration changed'):p.validate_execution_config(root=root)
        with self.assertRaisesRegex(RuntimeError,'config path'):p.validate_execution_config(p.ROOT/'other.json')

    def test_training_loader_opens_only_requested_training_archive(self):
        original=p.np.load;opened=[]
        def traced(path,*args,**kwargs):
            opened.append(Path(path));return original(path,*args,**kwargs)
        with patch.object(p.np,'load',side_effect=traced):p.load_training(self.c,self.policy)
        self.assertEqual(opened,[p.ROOT/self.c['dataset_dir']/self.policy/'train.npz'])
        source=inspect.getsource(p.do_train)
        self.assertNotIn("evaluation.npz",source)
        self.assertNotIn('score_predictions',source)

    def test_wrong_policy_and_policy_identity_mislabelling_rejected(self):
        for policy in ['E','F','unknown']:
            with self.assertRaises(RuntimeError):p.load_training(self.c,policy)
        bad=deepcopy(self.meta);bad['policy']=next(x for x in p.POLICIES if x!=self.policy)
        with self.assertRaises(RuntimeError):p.validate_schedule(bad,self.fragments,self.policy)
        bad=deepcopy(self.meta);bad['fragments'][128]['original_Z']^=1
        with self.assertRaises(RuntimeError):p.validate_schedule(bad,self.fragments,self.policy)

    def test_training_value_isolation_dose_and_order_tampering_rejected(self):
        edits=[lambda m:m['batches'][0].update(group_ids=[0]*8),
            lambda m:m['batches'][0].update(round=3),
            lambda m:m['batches'][0].update(optimizer_step=1),
            lambda m:m['batches'][0].update(policy='E'),
            lambda m:m['units'][0].update(policy_exposed=2),
            lambda m:m['fragments'][128].update(label_source='canonical_early_unscored')]
        for edit in edits:
            bad=deepcopy(self.meta);edit(bad)
            with self.assertRaises(RuntimeError):p.validate_schedule(bad,self.fragments,self.policy)
        changed=self.fragments.copy();changed[0,0]+=1
        with self.assertRaisesRegex(RuntimeError,'numerical hash'):p.validate_schedule(self.meta,changed,self.policy)

    def test_completed_dose_uses_only_committed_policy_exposure(self):
        events=[dict(kind='drawn',fragment_ids=list(range(8)))]
        events += [dict(kind='update_completed',fragment_ids=ids) for ids in self.slots]
        dose=p.completed_dose(dict(events=events),self.meta,self.policy)
        self.assertEqual(dose['canonical_target_pre_window_presentations'],128)
        self.assertEqual(dose['canonical_target_pre_label_presentations'],2048)
        self.assertEqual(dose['fragment_presentations'],768)
        for altered in [events[:-1],events+[events[-1]]]:
            with self.assertRaises(RuntimeError):p.completed_dose(dict(events=altered),self.meta,self.policy)
        altered=deepcopy(events);altered[-1]['fragment_ids']=[0]*8
        with self.assertRaises(RuntimeError):p.completed_dose(dict(events=altered),self.meta,self.policy)

    def test_policy_source_config_identity_required_on_every_event(self):
        keys=dict(policy_id=self.policy,source_world_key=self.identity['world_key'],
            source_world_id=self.identity['source_world_id'],execution_config_sha256=self.identity['execution_config_sha256'])
        audit=dict(metadata=dict(**keys,seed=self.identity['training_seed'],model_revision=self.identity['base_revision'],
                                 base_initial_state_sha256=p.BASE_SHA),events=[keys.copy(),keys.copy()])
        p.validate_policy_ledger_identity(audit,self.policy,self.identity)
        for field in keys:
            bad=deepcopy(audit);bad['events'][1].pop(field)
            with self.assertRaises(RuntimeError):p.validate_policy_ledger_identity(bad,self.policy,self.identity)
        bad=deepcopy(audit);bad['metadata']['seed']+=1
        with self.assertRaises(RuntimeError):p.validate_policy_ledger_identity(bad,self.policy,self.identity)

    def test_fresh_gate_binds_current_run_suffix(self):
        output=p.ROOT/'evidence/controlled_scientific/spillover_stress_v02_part1_test/world_01'
        expected=p.ROOT/'evidence/controlled_startup/spillover_stress_v02_part1_test_b8_gate/result.json'
        p.validate_fresh_gate_path(output,expected)
        for bad in [expected.parent.parent/'historical_b8_gate/result.json',
                    expected.parent.parent/'spillover_stress_v02_part1_test/result.json']:
            with self.assertRaises(RuntimeError):p.validate_fresh_gate_path(output,bad)

    def test_fresh_gate_rejects_symlink_before_scientific_array_load(self):
        with tempfile.TemporaryDirectory() as td,patch.object(p,'ROOT',Path(td)):
            root=Path(td);real=root/'real';real.mkdir()
            startup=root/'evidence/controlled_startup';startup.mkdir(parents=True)
            (startup/'spillover_stress_v02_part1_test_b8_gate').symlink_to(real,target_is_directory=True)
            output=root/'evidence/controlled_scientific/spillover_stress_v02_part1_test/world_01'
            with patch.object(p.np,'load',side_effect=AssertionError('array touched')):
                with self.assertRaisesRegex(RuntimeError,'same fresh batch'):
                    p.do_preflight(output,self.c,self.identity,startup/'spillover_stress_v02_part1_test_b8_gate/result.json')

    def test_failed_gate_stops_before_scientific_arrays(self):
        output=p.ROOT/'evidence/controlled_scientific/spillover_stress_v02_part1_test/world_01'
        gate=p.ROOT/'evidence/controlled_startup/spillover_stress_v02_part1_test_b8_gate/result.json'
        with patch.object(p.legacy,'validate_gate',side_effect=RuntimeError('bad gate')), \
             patch.object(p.np,'load',side_effect=AssertionError('array touched')):
            with self.assertRaisesRegex(RuntimeError,'bad gate'):p.do_preflight(output,self.c,self.identity,gate)

    def test_preflight_reconstructs_thirty_two_policy_arms_without_model(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve();(root/'data').symlink_to(p.ROOT/'data',target_is_directory=True)
            gate=engineering_receipt_fixture(root/'evidence/controlled_startup/spillover_stress_v02_part1_fixture_b8_gate',self.c)
            for row in self.execution['worlds']:
                c=p.load_world_config(p.ROOT/p.CONFIG,row['world_key']);identity=p.stage_identity(p.ROOT/p.CONFIG,c)
                output=root/'evidence/controlled_scientific/spillover_stress_v02_part1_fixture'/c['world_key'];output.mkdir(parents=True)
                with patch.object(p,'ROOT',root):
                    p.do_preflight(output,c,identity,gate)
                result=p.verify_preflight(output,identity)
                self.assertFalse(result['scientific_effects_computed'])
                self.assertFalse(result['effect_metrics_computed'])
                self.assertEqual(result['actual_training_updates'],0)
                self.assertEqual(result['batch_run_id'],'spillover_stress_v02_part1_fixture')
                for policy in p.POLICIES:
                    self.assertEqual(result['policies'][policy]['exact_intended_horizon_hits'],0 if policy=='C' else 32)
                result['batch_run_id']='spillover_stress_v02_part1_different';p.write_json(output/'preflight.json',result)
                with self.assertRaises(RuntimeError):p.verify_preflight(output,identity)

    def test_preflight_from_other_live_run_rejected_before_cuda(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'spillover_stress_v02_part1_current/world_01'
            with patch.object(p,'verify_preflight',return_value=dict(batch_run_id='old')), \
                patch.object(p,'cuda_runtime',side_effect=AssertionError('CUDA touched')):
                for stage in [p.do_train,p.do_evaluate]:
                    with self.assertRaisesRegex(RuntimeError,'different live batch'):stage(output,self.policy,self.c,self.identity)

    def test_training_order_checks_f_before_all_policy_receipts_without_array_load(self):
        with tempfile.TemporaryDirectory() as td,patch.object(p,'verify_evaluation') as verify:
            for policy in self.c['arm_order']:
                verify.reset_mock();p.require_training_order(Path(td),policy,self.c,self.identity)
                called=[call.args[1] for call in verify.call_args_list]
                self.assertEqual(called,['F']+self.c['arm_order'][:self.c['arm_order'].index(policy)])
                self.assertTrue(all(call.kwargs['_load_predictions'] is False for call in verify.call_args_list))

    def test_control_has_zero_actual_canonical_dose(self):
        _,meta,slots=p.load_training(self.c,'C')
        events=[dict(kind='update_completed',fragment_ids=ids) for ids in slots]
        dose=p.completed_dose(dict(events=events),meta,'C')
        self.assertEqual(dose['canonical_target_pre_window_presentations'],0)
        self.assertEqual(dose['canonical_target_pre_label_presentations'],0)
        self.assertEqual(dose['fragment_presentations'],768)

    def test_f_replay_or_training_before_f_refused_without_cuda(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'spillover_stress_v02_part1_fixture/world_01'
            (output/'arms'/'C').mkdir(parents=True)
            with patch.object(p,'verify_preflight',return_value=dict(batch_run_id=output.parent.name,batch_gpu_name=p.ALLOWED_GPUS[0])),patch.object(p,'cuda_runtime',side_effect=AssertionError('CUDA touched')):
                with self.assertRaisesRegex(RuntimeError,'before any policy'):p.do_evaluate(output,'F',self.c,self.identity)
                with self.assertRaisesRegex(RuntimeError,'Policy outside'):p.do_train(output,'F',self.c,self.identity)

    def test_policy_order_requires_completed_previous_evaluation(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)
            with patch.object(p,'verify_evaluation',side_effect=RuntimeError('missing evaluation')):
                with self.assertRaisesRegex(RuntimeError,'missing evaluation'):
                    p.require_training_order(output,self.c['arm_order'][1],self.c,self.identity)
            (output/'arms'/self.c['arm_order'][1]).mkdir(parents=True)
            with patch.object(p,'verify_evaluation'):
                with self.assertRaisesRegex(RuntimeError,'Future policy'):
                    p.require_training_order(output,self.c['arm_order'][0],self.c,self.identity)

    def test_train_and_evaluate_refuse_replay_before_cuda(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'spillover_stress_v02_part1_fixture/world_01'
            (output/'arms'/self.policy).mkdir(parents=True)
            (output/'evaluation'/self.policy).mkdir(parents=True)
            with patch.object(p,'verify_preflight',return_value=dict(batch_run_id=output.parent.name,batch_gpu_name=p.ALLOWED_GPUS[0])), \
                 patch.object(p,'require_training_order'),patch.object(p,'verify_arm',return_value={'clone_final_state_sha256':'fixture'}), \
                 patch.object(p,'cuda_runtime',side_effect=AssertionError('CUDA touched')):
                for stage in [p.do_train,p.do_evaluate]:
                    with self.assertRaises(FileExistsError):stage(output,self.policy,self.c,self.identity)

    def test_output_refuses_old_experiment_or_wrong_world(self):
        correct=p.ROOT/'evidence/controlled_scientific/spillover_stress_v02_part1_test/world_01'
        p.validate_world_output(correct,self.c)
        for path in [correct.parent/'world_02',correct.parent.parent/'controlled_replication_v01_test/world_01']:
            with self.assertRaises(RuntimeError):p.validate_world_output(path,self.c)

    def test_environment_accepts_compatible_changed_driver_but_not_fallback(self):
        good=runtime_fixture(self.c);p.verify_runtime_record(good,self.c)
        self.assertFalse(good['historical_environment_contract']['driver_matches_historical'])
        edits=[lambda x:x['versions'].update(numpy='2.0.0'),
               lambda x:x['platform'].update(cuda_device_name='Tesla T4'),
               lambda x:x['platform'].update(machine='arm64'),
               lambda x:x['precision'].update(matmul_tf32=True),
               lambda x:x['historical_environment_contract'].update(device_count=2),
               lambda x:x['historical_environment_contract'].update(driver_matches_historical=True),
               lambda x:x['cuda_device_probe'].update(arithmetic_probe_passed=False)]
        for edit in edits:
            bad=deepcopy(good);edit(bad)
            with self.assertRaises(RuntimeError):p.verify_runtime_record(bad,self.c)

    def test_legacy_four_version_fields_gain_verified_numpy(self):
        record=runtime_fixture(self.c)
        record['versions'].pop('numpy')
        record.pop('historical_environment_contract')
        record['platform'].pop('system');record['platform'].pop('machine')
        torch=SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda i:self.c['environment']['gpu_names_allowed_exact'][0],
            get_device_capability=lambda i:(8,0),device_count=lambda:1),version=SimpleNamespace(cuda='13.2'))
        def old_runtime(report):
            report.update(deepcopy(record));return torch,None
        output={}
        with patch.object(p.legacy,'cuda_runtime',side_effect=old_runtime), \
             patch.object(p,'version',side_effect=self.c['environment']['required_packages'].__getitem__), \
             patch.object(p.platform,'system',return_value='Linux'),patch.object(p.platform,'machine',return_value='x86_64'), \
             patch.object(p.subprocess,'run',return_value=SimpleNamespace(stdout='581.01.01\n')):
            p.cuda_runtime(output,dict(self.c,batch_gpu_name=p.ALLOWED_GPUS[0]))
        self.assertEqual(output['versions'],self.c['environment']['required_packages'])

    def test_inference_disallows_future_labels_changed_context_or_group_sharing(self):
        x=np.arange(1024,dtype=np.float32).reshape(8,128)
        good=dict(context=x,future_covariates=np.full((8,16),np.nan,np.float32),group_ids=np.arange(8),num_output_patches=1)
        self.assertEqual(p.validate_prediction_batch(good,x)['input_count'],8)
        for bad in [{**good,'future_target':np.ones((8,16),np.float32)},
                    {**good,'future_covariates':np.zeros((8,16),np.float32)},
                    {**good,'group_ids':np.zeros(8,dtype=np.int64)},
                    {**good,'context':x[::-1]}]:
            with self.assertRaises(RuntimeError):p.validate_prediction_batch(bad,x)

    def test_native_median_no_interpolation_nonfinite_or_missing_input(self):
        outputs=[np.zeros((1,3,16),np.float32) for _ in range(8)]
        self.assertEqual(p.extract_native_median(outputs,[.1,.5,.9],8).dtype,np.float32)
        for q in [[.1,.4,.9],[.5,.5,.9]]:
            with self.assertRaises(RuntimeError):p.extract_native_median(outputs,q,8)
        with self.assertRaises(RuntimeError):p.extract_native_median(outputs[:-1],[.1,.5,.9],8)
        outputs[0][0,1,0]=np.nan
        with self.assertRaises(RuntimeError):p.extract_native_median(outputs,[.1,.5,.9],8)

    def test_actual_serialized_weight_bytes_rehashed_and_tamper_rejected(self):
        from safetensors.numpy import save_file
        tensors={'tiny':np.arange(6,dtype=np.float32).reshape(2,3)};state=state_fixture(tensors)
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'model.safetensors';save_file(tensors,str(path))
            p.verify_serialized_weights(path,state)
            tensors['tiny'][0,0]+=1;save_file(tensors,str(path))
            with self.assertRaisesRegex(RuntimeError,'committed final'):p.verify_serialized_weights(path,state)


class EvaluationReceiptContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.output=Path(self.temp.name)/'artificial_world';self.c=p.load_world_config(p.ROOT/p.CONFIG,'world_01')
        self.policy='E_original';self.identity=p.stage_identity(p.ROOT/p.CONFIG,self.c)
        d=self.output/'evaluation'/self.policy;d.mkdir(parents=True);self.directory=d
        train=self.output/'arms'/self.policy;train.mkdir(parents=True);p.write_json(train/'result.json',{'artificial_fixture':True})
        state=state_fixture({'tiny':np.ones(3,np.float32)});self.trained={'clone_final_state_sha256':state['sha256']}
        p.write_json(d/'evaluation_model_state.json',state)
        with np.load(p.ROOT/self.c['source_dataset_dir']/'evaluation.npz') as archive:
            contexts=np.concatenate([archive['pre_context'],archive['post_context'],archive['repeat_context']])
        self.preflight={'batch_gpu_name':p.ALLOWED_GPUS[0],'intended_evaluation_context_hashes':[p.array_hash(contexts[i:i+8]) for i in range(0,192,8)]}
        events=[]
        for k in range(24):
            groups=np.arange(8,dtype=np.int64)
            arrays=dict(context=contexts[k*8:k*8+8],future_covariates=np.full((8,16),np.nan,np.float32),group_ids=groups,num_output_patches=1)
            events.append(dict(arm=self.policy,policy_id=self.policy,world_id=self.c['world_id'],source_world_key=self.c['world_key'],
                source_world_id=self.c['source_world_id'],execution_config_sha256=self.identity['execution_config_sha256'],
                input_start=k*8,input_end_exclusive=k*8+8,device='cuda',group_ids=groups.tolist(),group_ids_dtype='int64',
                num_output_patches=1,**p.validate_prediction_batch(arrays,arrays['context'])))
        p.write_json(d/'prediction_audit.json',dict(status='passed',policy_id=self.policy,**self.identity,
            events=events,forward_calls=24,independent_inputs=192,cross_learning=False,artificial_fixture=True))
        p.write_json(d/'evaluation_state.json',dict(status='passed',policy_id=self.policy,**self.identity,
            sha256=state['sha256'],state_unchanged=True,native_quantiles=[.1,.5,.9],prediction_shape=[3,64,16],
            native_prediction_dtype='float32',forward_calls=24,independent_univariate_inputs=192,cross_learning=False))
        np.savez(d/'predictions.npz',median=np.zeros((3,64,16),np.float32))
        self.result=dict(status='passed',arm=self.policy,policy_id=self.policy,**self.identity,**runtime_fixture(self.c),
            model_predictions_saved=True,effect_metrics_computed=False,actual_forward_calls=24,
            independent_univariate_inputs=192,prediction_shape=[3,64,16],native_prediction_dtype='float32',
            model_state_unchanged=True,model_origin='fresh_trained_policy',training_result=p.record(train/'result.json'),evaluation_model_state_sha256=state['sha256'])
        self.save_result()

    def save_result(self):
        self.result['artifacts']={x:p.record(self.directory/x) for x in
            ['predictions.npz','prediction_audit.json','evaluation_state.json','evaluation_model_state.json']}
        p.write_json(self.directory/'result.json',self.result)

    def verify(self):
        with patch.object(p,'verify_arm',return_value=self.trained),patch.object(p,'verify_preflight',return_value=self.preflight):
            return p.verify_evaluation(self.output,self.policy,self.c,self.identity)

    def test_complete_artificial_receipt_validates_in_relocated_directory(self):
        self.assertEqual(self.verify()['actual_forward_calls'],24)

    def test_training_guard_checks_receipt_without_loading_any_numpy_archive(self):
        with patch.object(p,'verify_arm',return_value=self.trained),patch.object(p,'verify_preflight',return_value=self.preflight),patch.object(p.np,'load',side_effect=AssertionError('No evaluation arrays in training guard')):
            result=p.verify_evaluation(self.output,self.policy,self.c,self.identity,_load_predictions=False)
        self.assertEqual(result['actual_forward_calls'],24)

    def test_prediction_bytes_changed_without_receipt_update_rejected(self):
        np.savez(self.directory/'predictions.npz',median=np.ones((3,64,16),np.float32))
        with self.assertRaises(RuntimeError):self.verify()

    def test_rehashed_wrong_native_prediction_dtype_rejected(self):
        np.savez(self.directory/'predictions.npz',median=np.ones((3,64,16),np.float64));self.save_result()
        with self.assertRaisesRegex(RuntimeError,'native predictions'):self.verify()

    def test_rehashed_forward_hash_source_identity_and_truncation_rejected(self):
        path=self.directory/'prediction_audit.json';original=p.read_json(path)
        edits=[lambda a:a['events'][0].update(context_hash='bad'),
               lambda a:a['events'][0].update(source_world_id='replication_v01_world_08'),
               lambda a:a['events'][0].update(group_ids=[0]*8),
               lambda a:a['events'].pop()]
        for edit in edits:
            bad=deepcopy(original);edit(bad);p.write_json(path,bad);self.save_result()
            with self.assertRaises(RuntimeError):self.verify()

    def test_rehashed_reload_state_and_nonunique_median_rejected(self):
        path=self.directory/'evaluation_state.json';original=p.read_json(path)
        for field,value in [('sha256','other'),('native_quantiles',[.5,.5]),('state_unchanged',False)]:
            bad=deepcopy(original);bad[field]=value;p.write_json(path,bad);self.save_result()
            with self.assertRaises(RuntimeError):self.verify()


class FrozenBaseReceiptContracts(EvaluationReceiptContracts):
    def setUp(self):
        super().setUp()
        old=self.policy;self.policy='F'
        self.directory.rename(self.output/'evaluation/F');self.directory=self.output/'evaluation/F'
        for file in ('prediction_audit.json','evaluation_state.json'):
            value=p.read_json(self.directory/file);value['policy_id']='F'
            if 'events' in value:
                for event in value['events']:event['arm']=event['policy_id']='F'
            p.write_json(self.directory/file,value)
        self.result.update(arm='F',policy_id='F',model_origin='frozen_base',training_result=None)
        self.save_result()

    def verify(self):
        with patch.object(p,'BASE_SHA',self.trained['clone_final_state_sha256']),patch.object(p,'verify_preflight',return_value=self.preflight),patch.object(p,'verify_arm',side_effect=AssertionError('F has no training')):
            return p.verify_evaluation(self.output,'F',self.c,self.identity)

    def test_training_guard_checks_receipt_without_loading_any_numpy_archive(self):
        with patch.object(p,'BASE_SHA',self.trained['clone_final_state_sha256']),patch.object(p,'verify_preflight',return_value=self.preflight),patch.object(p.np,'load',side_effect=AssertionError('No evaluation arrays')):
            result=p.verify_evaluation(self.output,'F',self.c,self.identity,_load_predictions=False)
        self.assertEqual(result['model_origin'],'frozen_base')

    def test_f_training_receipt_or_wrong_origin_rejected(self):
        original=deepcopy(self.result)
        for change in [dict(training_result={'bytes':1,'sha256':'wrong'}),dict(model_origin='fresh_trained_policy')]:
            self.result=deepcopy(original);self.result.update(change);self.save_result()
            with self.assertRaises(RuntimeError):self.verify()

    def test_f_requires_frozen_base_not_any_saved_state(self):
        with patch.object(p,'verify_preflight',return_value=self.preflight):
            with self.assertRaisesRegex(RuntimeError,'state/median'):p.verify_evaluation(self.output,'F',self.c,self.identity)

    def test_f_cannot_have_training_directory(self):
        (self.output/'arms/F').mkdir()
        with self.assertRaisesRegex(RuntimeError,'no training'):self.verify()


class HardwareAmendmentContracts(unittest.TestCase):
    def setUp(self):
        self.c=p.load_world_config(p.ROOT/p.CONFIG,'world_01')
        self.identity=p.stage_identity(p.ROOT/p.CONFIG,self.c)

    def gate(self,name):
        return dict(platform=dict(cuda_device_name=name,cuda_capability=[8,0],visible_gpu_count=1,
            cuda_available=True,python='3.12.11',compiled_cuda='13.2',torch_runtime_version='2.15.0+cu132'),
            cuda_device_probe=dict(arithmetic_probe_passed=True,driver_versions=['580.82.07']))

    def test_actual_80gb_gate_supported_but_similarly_named_other_devices_rejected(self):
        for name in p.ALLOWED_GPUS:
            self.assertEqual(p.validate_gate_hardware(self.gate(name)),name)
        for name in ['NVIDIA L4','NVIDIA H100 80GB HBM3','NVIDIA A100-PCIE-40GB',
                     'NVIDIA A100-SXM4-80GB-MIG','A100-SXM4-80GB','NVIDIA A100-SXM4-80GB ']:
            with self.assertRaises(RuntimeError):p.validate_gate_hardware(self.gate(name))

    def test_allowed_name_does_not_bypass_gate_capability_driver_or_build(self):
        for field,value in [('cuda_capability',[9,0]),('visible_gpu_count',2),('cuda_available',False),
                            ('python','3.13.0'),('compiled_cuda','12.8'),('torch_runtime_version','2.15.0')]:
            bad=self.gate(p.ALLOWED_GPUS[1]);bad['platform'][field]=value
            with self.assertRaises(RuntimeError):p.validate_gate_hardware(bad)
        for field,value in [('arithmetic_probe_passed',False),('driver_versions',['579.01']),
                            ('driver_versions',['580.82.07','580.82.07'])]:
            bad=self.gate(p.ALLOWED_GPUS[1]);bad['cuda_device_probe'][field]=value
            with self.assertRaises(RuntimeError):p.validate_gate_hardware(bad)

    def test_actual_runtime_80gb_evidence_binds_to_gate_and_rejects_mixed_stage(self):
        for name in p.ALLOWED_GPUS:
            good=runtime_fixture(self.c)
            good['platform']['cuda_device_name']=name
            good['historical_environment_contract'].update(cuda_device_name=name,batch_gpu_name=name)
            p.verify_runtime_record(good,self.c,expected_gpu=name)
            other=next(g for g in p.ALLOWED_GPUS if g!=name)
            with self.assertRaisesRegex(RuntimeError,'batch engineering gate'):
                p.verify_runtime_record(good,self.c,expected_gpu=other)
        bad=deepcopy(good);bad['historical_environment_contract']['cuda_device_name']=p.ALLOWED_GPUS[0]
        with self.assertRaises(RuntimeError):p.verify_runtime_record(bad,self.c,expected_gpu=name)

    def test_mixed_world_preflight_stops_before_scientific_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();run=root/'evidence/controlled_scientific/spillover_stress_v02_part1_fixture'
            output=run/'world_01';output.mkdir(parents=True)
            (run/'world_02').mkdir()
            p.write_json(run/'world_02/preflight.json',{'batch_gpu_name':p.ALLOWED_GPUS[0]})
            gate=root/'evidence/controlled_startup/spillover_stress_v02_part1_fixture_b8_gate/result.json'
            with patch.object(p,'ROOT',root),patch.object(p.legacy,'validate_gate',return_value={'result':self.gate(p.ALLOWED_GPUS[1])}), \
                 patch.object(p.np,'load',side_effect=AssertionError('Scientific arrays opened')):
                with self.assertRaisesRegex(RuntimeError,'GPU model changed'):
                    p.do_preflight(output,self.c,self.identity,gate)

    def test_full_80gb_preflight_uses_real_gate_validator_and_saved_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();(root/'data').symlink_to(p.ROOT/'data',target_is_directory=True)
            output=root/'evidence/controlled_scientific/spillover_stress_v02_part1_fixture/world_01';output.mkdir(parents=True)
            gate=engineering_receipt_fixture(root/'evidence/controlled_startup/spillover_stress_v02_part1_fixture_b8_gate',self.c,p.ALLOWED_GPUS[1])
            with patch.object(p,'ROOT',root):p.do_preflight(output,self.c,self.identity,gate)
            value=p.verify_preflight(output,self.identity)
            self.assertEqual(value['batch_gpu_name'],p.ALLOWED_GPUS[1])
            self.assertFalse(value['effect_metrics_computed'])
            value['batch_gpu_name']=p.ALLOWED_GPUS[0];p.write_json(output/'preflight.json',value)
            with self.assertRaisesRegex(RuntimeError,'differs from its engineering gate'):p.verify_preflight(output,self.identity)

    def test_two_execution_parts_reject_each_others_cells(self):
        for part,wrong in [(1,'world_09'),(2,'world_01')]:
            cfg=p.ROOT/f'protocol/spillover_execution_v02_part{part}.json'
            with self.assertRaisesRegex(RuntimeError,'another execution part'):p.load_world_config(cfg,wrong)
        self.assertEqual(self.c['world_id'],'spillover_stress_v01_world_01')
        self.assertEqual(self.c['base_world'],'base_01')


class TinySyntheticChronosContract(unittest.TestCase):
    def test_native_cpu_training_serialization_reload_and_inference_interfaces(self):
        # Random 1-layer toy config only; never load a pretrained/cache checkpoint.
        import torch
        from chronos import Chronos2Pipeline
        from chronos.chronos2.config import Chronos2CoreConfig
        from chronos.chronos2.model import Chronos2Model
        import controlled_training_cuda_runtime as rt
        quantiles=[.01,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99]
        config=Chronos2CoreConfig(d_model=16,d_kv=8,d_ff=32,num_layers=1,num_heads=2,dropout_rate=0,
            chronos_config=dict(context_length=128,output_patch_size=16,input_patch_size=16,input_patch_stride=16,
                quantiles=quantiles,max_output_patches=1,use_reg_token=True,use_arcsinh=True))
        torch.manual_seed(71);base=Chronos2Model(config).to(device='cpu',dtype=torch.float32)
        initial=state_fixture({k:v.detach().numpy().copy() for k,v in base.state_dict().items()})
        clone=Chronos2Model(deepcopy(base.config));clone.load_state_dict(base.state_dict());clone.train()
        self.assertTrue(all(a.data_ptr()!=b.data_ptr() for a,b in zip(base.parameters(),clone.parameters())))
        fragments=np.stack([np.sin(np.arange(144)/7).astype(np.float32),np.cos(np.arange(144)/13).astype(np.float32)])
        with tempfile.TemporaryDirectory() as td,patch('huggingface_hub.hf_hub_download',side_effect=AssertionError('No download')):
            directory=Path(td);expected=rt.expected_batches(fragments,[[1,0]])
            ledger=rt.AuditLedger(directory/'toy_ledger.json',expected,{'artificial_fixture':True})
            dataset=rt.ScheduledChronos2Dataset(fragments,[[1,0]],ledger)
            batch=next(iter(dataset));batch.pop('_audit')
            validator=rt.AuditedChronos2Trainer.__new__(rt.AuditedChronos2Trainer);validator.audit=ledger
            validator._validate_batch(batch,0)
            optimizer=torch.optim.AdamW(clone.parameters(),lr=1e-4)
            optimizer.zero_grad();loss=clone(**batch).loss;self.assertTrue(torch.isfinite(loss).item())
            loss.backward();torch.nn.utils.clip_grad_norm_(clone.parameters(),1.);optimizer.step()
            final=state_fixture({k:v.detach().numpy() for k,v in clone.state_dict().items()})
            self.assertNotEqual(initial['sha256'],final['sha256'])
            self.assertEqual(initial,state_fixture({k:v.detach().numpy() for k,v in base.state_dict().items()}))
            saved=directory/'toy_model';clone.save_pretrained(str(saved),safe_serialization=True)
            p.verify_serialized_weights(saved/'model.safetensors',final)
            pipe=Chronos2Pipeline.from_pretrained(str(saved),device_map='cpu',dtype=torch.float32,local_files_only=True)
            self.assertEqual(final,state_fixture({k:v.detach().numpy() for k,v in pipe.model.state_dict().items()}))
            pipe.model.eval();contexts=fragments[:,:128];seen=[]
            def hook(model,args,kwargs):
                arrays={k:(v.detach().numpy() if hasattr(v,'detach') else v) for k,v in kwargs.items()}
                seen.append(p.validate_prediction_batch(arrays,contexts))
            handle=pipe.model.register_forward_pre_hook(hook,with_kwargs=True)
            try:outputs=pipe.predict([x.copy() for x in contexts],prediction_length=16,batch_size=2,context_length=128,cross_learning=False)
            finally:handle.remove()
            median=p.extract_native_median(outputs,pipe.quantiles,2)
            self.assertEqual(median.shape,(2,16));self.assertEqual(median.dtype,np.float32);self.assertEqual(len(seen),1)
            self.assertEqual(final,state_fixture({k:v.detach().numpy() for k,v in pipe.model.state_dict().items()}))
            # Toy draw is deliberately not evidence of committed CUDA scientific exposure.
            self.assertEqual(ledger.data['update_completed'],0)


if __name__=='__main__':unittest.main()
