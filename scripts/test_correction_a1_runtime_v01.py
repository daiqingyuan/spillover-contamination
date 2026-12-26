"""CPU contracts for same-source repeat identity; never execute pretrained models."""
from collections import Counter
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
import run_correction_a1_v01 as p


def runtime_fixture(c,driver='580.82.07'):
    e=c['environment'];gpu=p.ALLOWED_GPUS[0]
    return dict(versions=deepcopy(e['required_packages']),
        platform=dict(python='3.12.11',system='Linux',machine='x86_64',cuda_device_name=gpu,compiled_cuda='13.2',capability=[8,0]),
        precision=dict(dtype='float32',matmul_tf32=False,cudnn_tf32=False,cudnn_benchmark=False,exact_bitwise_reproducibility_claimed=False),
        cuda_device_probe=dict(driver_versions=[driver],arithmetic_probe_passed=True),
        historical_environment_contract=dict(cuda_device_name=gpu,batch_gpu_name=gpu,capability=[8,0],device_count=1,
            driver_version=driver,historical_driver=e['historical_driver'],driver_matches_historical=driver==e['historical_driver'],
            accepted=True,driver_compatibility_gate_passed=True,bitwise_common_random_numbers_verified=False))


def engineering_fixture(directory,c):
    """Artificial two-update engineering ledger, never real CUDA evidence."""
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
        platform=dict(cuda_device_name=p.ALLOWED_GPUS[0],cuda_capability=[8,0],visible_gpu_count=1,cuda_available=True,python='3.12.11',compiled_cuda='13.2',torch_runtime_version='2.15.0+cu132'),
        cuda_device_probe=dict(arithmetic_probe_passed=True,driver_versions=[p.REQUIRED_DRIVER])))
    return directory/'result.json'


class A1RuntimeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.execution=p.validate_execution_config()
        cls.c=p.load_world_config(p.ROOT/p.CONFIG,'repeat_A_G0')
        cls.identity=p.stage_identity(p.ROOT/p.CONFIG,cls.c)
        cls.fragments,cls.meta,cls.slots=p.load_training(cls.c,'E_original')

    def test_all_twenty_four_inputs_are_exact_old_policy_schedules(self):
        old=p.read_json(p.ROOT/p.SOURCE_DESIGN)
        self.assertEqual(len(self.execution['worlds']),4)
        for row in self.execution['worlds']:
            c=p.load_world_config(p.ROOT/p.CONFIG,row['world_key'])
            source=next(w for w in old['worlds'] if w['world_key']==c['source_world_key'])
            self.assertEqual(c['training']['seed'],source['training_seed'])
            self.assertEqual(c['training']['data_seed'],source['training_seed'])
            self.assertEqual(c['data_seed'],source['data_seed'])
            for arm in p.POLICIES:
                fragments,meta,slots=p.load_training(c,arm)
                original=p.ROOT/source['dataset_dir']/arm
                with np.load(original/'train.npz') as a:self.assertTrue(np.array_equal(a['fragments'],fragments))
                self.assertEqual(meta,p.read_json(original/'schedule.json'))
                self.assertEqual(len(slots),96)
                self.assertEqual(Counter(i for ids in slots for i in ids),Counter({i:4 for i in range(192)}))

    def test_repeat_identity_differs_but_source_inputs_and_seed_match(self):
        for g in (0,1):
            a=p.load_world_config(p.ROOT/p.CONFIG,f'repeat_A_G{g}');b=p.load_world_config(p.ROOT/p.CONFIG,f'repeat_B_G{g}')
            self.assertNotEqual(a['world_key'],b['world_key']);self.assertNotEqual(a['world_id'],b['world_id'])
            for key in ('source_world_key','source_world_id','dataset_dir','training','data_seed'):self.assertEqual(a[key],b[key])
            ia=p.stage_identity(p.ROOT/p.CONFIG,a);ib=p.stage_identity(p.ROOT/p.CONFIG,b)
            self.assertFalse(ia['new_generated_world']);self.assertTrue(ia['reused_source_inputs'])
            self.assertNotEqual(ia,ib);self.assertEqual(ia['source_world_key'],'world_03' if g==0 else 'world_04')

    def test_old_world_keys_and_unknown_repeat_refused(self):
        for key in ('world_03','world_04','repeat_C_G0','repeat_A_G2'):
            with self.assertRaises(RuntimeError):p.load_world_config(p.ROOT/p.CONFIG,key)

    def test_modified_execution_or_unreviewed_path_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);target=root/p.CONFIG;target.parent.mkdir();target.write_bytes((p.ROOT/p.CONFIG).read_bytes()+b' ')
            with self.assertRaisesRegex(RuntimeError,'configuration changed'):p.validate_execution_config(root=root)
        with self.assertRaisesRegex(RuntimeError,'config path'):p.validate_execution_config(p.ROOT/'other.json')

    def test_historical_source_is_not_new_cell_identity(self):
        self.assertEqual(self.c['source_world_id'],'spillover_correction_v01_world_03')
        self.assertEqual(self.c['world_id'],'correction_a1_v01_repeat_A_G0')
        self.assertNotEqual(self.identity['design_sha256'],self.identity['source_design_sha256'])
        self.assertEqual(self.identity['source_design_sha256'],p.SOURCE_DESIGN_SHA)

    def test_training_loader_opens_only_own_archive_and_no_evaluation(self):
        original=p.np.load;opened=[]
        def traced(path,*a,**kw):opened.append(Path(path));return original(path,*a,**kw)
        with patch.object(p.np,'load',side_effect=traced):p.load_training(self.c,'E_P0')
        self.assertEqual(opened,[p.ROOT/self.c['dataset_dir']/'E_P0/train.npz'])
        self.assertNotIn('evaluation.npz',inspect.getsource(p.do_train))
        for arm in ('F','E_P1','E_P2','E_P3','unknown'):
            with self.assertRaises(RuntimeError):p.load_training(self.c,arm)

    def test_schedule_changes_and_uncommitted_dose_rejected(self):
        altered=deepcopy(self.meta);altered['batches'][0]['fragment_ids'][0]=altered['batches'][0]['fragment_ids'][1]
        with self.assertRaises(RuntimeError):p.validate_schedule(altered,self.fragments,'E_original')
        changed=self.fragments.copy();changed[0,0]+=1
        with self.assertRaises(RuntimeError):p.validate_schedule(self.meta,changed,'E_original')
        events=[dict(kind='update_completed',fragment_ids=ids) for ids in self.slots]
        dose=p.completed_dose(dict(events=events),self.meta,'E_original')
        self.assertEqual(dose['canonical_target_pre_window_presentations'],128)
        self.assertEqual(dose['canonical_target_pre_label_presentations'],2048)
        with self.assertRaises(RuntimeError):p.completed_dose(dict(events=events[:-1]),self.meta,'E_original')
        _,cm,cs=p.load_training(self.c,'C')
        self.assertEqual(p.completed_dose(dict(events=[dict(kind='update_completed',fragment_ids=ids) for ids in cs]),cm,'C')['canonical_target_pre_window_presentations'],0)

    def test_event_source_and_new_cell_and_repeat_are_all_required(self):
        i=self.identity;keys=dict(policy_id='E_original',source_world_key=i['source_world_key'],diagnostic_cell_key=i['world_key'],repeat_id=i['repeat_id'],source_world_id=i['source_world_id'],execution_config_sha256=i['execution_config_sha256'])
        data=dict(metadata=dict(**keys,seed=i['training_seed'],model_revision=i['base_revision'],base_initial_state_sha256=p.BASE_SHA),events=[keys.copy()])
        p.validate_policy_ledger_identity(data,'E_original',i)
        for key in keys:
            bad=deepcopy(data);bad['events'][0].pop(key)
            with self.assertRaises(RuntimeError):p.validate_policy_ledger_identity(bad,'E_original',i)

    def test_gate_requires_exact_gpu_driver_python_and_build(self):
        good=dict(platform=dict(cuda_device_name=p.ALLOWED_GPUS[0],cuda_capability=[8,0],visible_gpu_count=1,cuda_available=True,python='3.12.11',compiled_cuda='13.2',torch_runtime_version='2.15.0+cu132'),cuda_device_probe=dict(arithmetic_probe_passed=True,driver_versions=[p.REQUIRED_DRIVER]))
        self.assertEqual(p.validate_gate_hardware(good),p.ALLOWED_GPUS[0])
        for field,value in [('cuda_device_name','NVIDIA A100-SXM4-40GB'),('cuda_device_name','NVIDIA L4'),('python','3.13.16'),('compiled_cuda','13.1'),('cuda_capability',[9,0])]:
            bad=deepcopy(good);bad['platform'][field]=value
            with self.assertRaises(RuntimeError):p.validate_gate_hardware(bad)
        for driver in ('581.01.01','580.82.08','579.0'):
            bad=deepcopy(good);bad['cuda_device_probe']['driver_versions']=[driver]
            with self.assertRaises(RuntimeError):p.validate_gate_hardware(bad)

    def test_recorded_runtime_cannot_claim_changed_driver_or_precision(self):
        good=runtime_fixture(self.c);p.verify_runtime_record(good,self.c)
        with self.assertRaises(RuntimeError):p.verify_runtime_record(runtime_fixture(self.c,'581.01.01'),self.c)
        for mutate in [lambda d:d['precision'].update(matmul_tf32=True),lambda d:d['versions'].update(numpy='2.0.0'),lambda d:d['platform'].update(machine='arm64'),lambda d:d['historical_environment_contract'].update(bitwise_common_random_numbers_verified=True)]:
            bad=deepcopy(good);mutate(bad)
            with self.assertRaises(RuntimeError):p.verify_runtime_record(bad,self.c)

    def test_failed_gate_stops_before_source_scientific_arrays(self):
        output=p.ROOT/'evidence/controlled_scientific/correction_a1_v01_fixture/repeat_A_G0'
        gate=p.ROOT/'evidence/controlled_startup/correction_a1_v01_fixture_b8_gate/result.json'
        with patch.object(p.legacy,'validate_gate',side_effect=RuntimeError('failed gate')),patch.object(p.np,'load',side_effect=AssertionError('scientific input opened')):
            with self.assertRaisesRegex(RuntimeError,'failed gate'):p.do_preflight(output,self.c,self.identity,gate)

    def test_full_artificial_gate_preflight_binds_old_source_new_cell(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve();(root/'data').symlink_to(p.ROOT/'data',target_is_directory=True)
            output=root/'evidence/controlled_scientific/correction_a1_v01_fixture/repeat_A_G0';output.mkdir(parents=True)
            gate=engineering_fixture(root/'evidence/controlled_startup/correction_a1_v01_fixture_b8_gate',self.c)
            with patch.object(p,'ROOT',root):p.do_preflight(output,self.c,self.identity,gate)
            receipt=p.verify_preflight(output,self.identity)
            self.assertEqual(receipt['world_key'],'repeat_A_G0');self.assertEqual(receipt['source_world_key'],'world_03')
            self.assertEqual(set(receipt['intended_batches']),set(p.POLICIES));self.assertEqual(len(receipt['intended_evaluation_context_hashes']),24)
            self.assertFalse(receipt['new_generated_world']);self.assertFalse(receipt['effect_metrics_computed'])
            wrong=dict(receipt,repeat_id='B');p.write_json(output/'preflight.json',wrong)
            with self.assertRaises(RuntimeError):p.verify_preflight(output,self.identity)

    def test_gate_and_output_refuse_historical_run_or_wrong_repeat(self):
        output=p.ROOT/'evidence/controlled_scientific/correction_a1_v01_fixture/repeat_A_G0'
        p.validate_world_output(output,self.c)
        gate=p.ROOT/'evidence/controlled_startup/correction_a1_v01_fixture_b8_gate/result.json'
        p.validate_fresh_gate_path(output,gate)
        for bad in [output.parent/'repeat_B_G0',p.ROOT/'evidence/controlled_scientific/spillover_correction_v01_fixture/repeat_A_G0']:
            with self.assertRaises(RuntimeError):p.validate_world_output(bad,self.c)
        with self.assertRaises(RuntimeError):p.validate_fresh_gate_path(output,gate.parent.parent/'historical_b8_gate/result.json')

    def test_evaluate_and_train_refuse_replay_before_model_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'correction_a1_v01_fixture/repeat_A_G0';(output/'arms/E_original').mkdir(parents=True);(output/'evaluation/E_original').mkdir(parents=True)
            with patch.object(p,'verify_preflight',return_value=dict(batch_run_id=output.parent.name,batch_gpu_name=p.ALLOWED_GPUS[0])),patch.object(p,'require_training_order'),patch.object(p,'verify_arm',return_value=dict(clone_final_state_sha256='artificial')),patch.object(p,'cuda_runtime',side_effect=AssertionError('GPU runtime touched')):
                for stage in (p.do_train,p.do_evaluate):
                    with self.assertRaises(FileExistsError):stage(output,'E_original',self.c,self.identity)

    def test_three_period_native_median_shape_and_group_isolation(self):
        contexts=np.arange(8*128,dtype=np.float32).reshape(8,128)
        arrays=dict(context=contexts,future_covariates=np.full((8,16),np.nan,dtype=np.float32),group_ids=np.arange(8,dtype=np.int64),num_output_patches=1)
        self.assertEqual(p.validate_prediction_batch(arrays,contexts)['input_count'],8)
        with self.assertRaises(RuntimeError):p.validate_prediction_batch(dict(arrays,group_ids=np.zeros(8,dtype=np.int64)),contexts)
        text=inspect.getsource(p.do_evaluate)
        self.assertIn('predictions=median.reshape(3,64,16)',text);self.assertIn('len(records)==24',text)
        self.assertIn("source_world_key=c['source_world_key']",text)


if __name__=='__main__':unittest.main()
