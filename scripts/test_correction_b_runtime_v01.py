"""B runtime and unscored-worker contracts; artificial ledgers, no GPU/model loads."""
from collections import Counter
from copy import deepcopy
from datetime import datetime,timezone,timedelta
import hashlib,inspect,json,shutil,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run_correction_b_v01 as p
import aggregate_correction_b_worker_v01 as a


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
    directory.mkdir(parents=True)
    fragments=np.arange(8*144,dtype=np.float32).reshape(8,144)/100
    expected=p.expected_input_batches(fragments,[list(range(8))]*2)
    events=[dict(kind='training_initialized',initial_state_sha256=p.BASE_SHA,fresh_optimizer_state=True)];chain=p.BASE_SHA
    for index,batch in enumerate(expected):
        final=hashlib.sha256(('artificial_'+str(index)).encode()).hexdigest()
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


def pair_fixture(directory,c):
    directory.mkdir(parents=True,exist_ok=True);worker=c['worker_id'];peer=3-worker;own=directory.name
    runs={worker:own,peer:f'correction_b_v01_worker{peer}_artificial_peer'}
    pair=dict(experiment_id='correction_b_v01',design_sha256=p.DESIGN_SHA,bundle_sha256='f'*64,
        gpu_name=p.ALLOWED_GPUS[0],driver_version=p.REQUIRED_DRIVER,
        workers=[dict(worker_id=w,run_id=runs[w],config_sha256=p.CONFIG_HASHES[p.CONFIGS[w-1]]) for w in (1,2)])
    pair_id=hashlib.sha256(json.dumps(pair,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    def contract(w):
        return dict(experiment_id='correction_b_v01',worker_id=w,repeat_id=p.WORKER_REPEATS[w],own_run_id=runs[w],
            own_config_sha256=p.CONFIG_HASHES[p.CONFIGS[w-1]],peer_config_sha256=p.CONFIG_HASHES[p.CONFIGS[2-w]],
            design_sha256=p.DESIGN_SHA,bundle_sha256='f'*64,gpu_name=p.ALLOWED_GPUS[0],driver_version=p.REQUIRED_DRIVER)
    ready_records={}
    for which,w in [('own',worker),('peer',peer)]:
        target=directory/f'parallel_{which}_readiness.json'
        p.write_json(target,dict(**contract(w),status='ready_after_fresh_engineering_gate',
            world_order=p.read_json(p.ROOT/p.CONFIGS[w-1])['world_order'],engineering_gate_record=dict(bytes=1,sha256='e'*64)))
        ready_records[which+'_readiness_record']=p.record(target)
    proposal_records={}
    for which,w in [('own',worker),('peer',peer)]:
        target=directory/f'parallel_{which}_proposal.json';other='peer' if which=='own' else 'own'
        p.write_json(target,dict(**contract(w),status='proposed_parallel_binding',peer_worker_id=3-w,
            peer_run_id=runs[3-w],pair_identity=pair,pair_id=pair_id,
            own_readiness_record=ready_records[which+'_readiness_record'],peer_readiness_record=ready_records[other+'_readiness_record']))
        proposal_records[which+'_proposal_record']=p.record(target)
    binding=dict(**contract(worker),status='passed_mutual_parallel_binding',pair_identity=pair,pair_id=pair_id,
        peer_run_id=runs[peer],peer_worker_id=peer,physical_gpu_identity_controlled=False,drive_transaction_lock_claimed=False,
        **ready_records,**proposal_records)
    p.write_json(directory/'parallel_pair_binding.json',binding)
    p.write_json(directory/'package_receipt.json',dict(run_id=own,zip=dict(sha256='f'*64),
        source_files={**{name:dict(sha256=value) for name,value in p.CONFIG_HASHES.items()},
        'scripts/run_correction_b_v01.py':dict(sha256=p.file_hash(p.__file__))}))
    return binding


class BRuntimeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.executions=[p.validate_execution_config(p.ROOT/name) for name in p.CONFIGS]
        cls.c=p.load_world_config(p.ROOT/p.CONFIGS[0],'s01_G0_R1')
        cls.identity=p.stage_identity(p.ROOT/p.CONFIGS[0],cls.c)
        cls.fragments,cls.meta,cls.slots=p.load_training(cls.c,'P_A0')

    def test_two_workers_have_disjoint_cells_and_same_seed_G_pairs(self):
        one,two=self.executions
        self.assertEqual(len(one['worlds']),6);self.assertEqual(len(two['worlds']),6)
        self.assertFalse(set(one['world_order'])&set(two['world_order']))
        for left in one['worlds']:
            right=next(w for w in two['worlds'] if (w['seed_id'],w['group_level'])==(left['seed_id'],left['group_level']))
            self.assertEqual(left['training_seed'],right['training_seed']);self.assertEqual(left['dataset_dir'],right['dataset_dir'])
            self.assertEqual(left['repeat_id'],'R1');self.assertEqual(right['repeat_id'],'R2')
            self.assertEqual(left['data_seed'],3842651779);self.assertEqual(left['source_training_seed'],2275522031)

    def test_all_96_training_paths_use_fixed_source_schedule_and_dose(self):
        checked=0
        for config in p.CONFIGS:
            for row in p.validate_execution_config(p.ROOT/config)['worlds']:
                c=p.load_world_config(p.ROOT/config,row['world_key'])
                source=p.read_json(p.ROOT/c['source_dataset_dir']/'C/schedule.json')['batches']
                self.assertEqual(c['training']['data_seed'],p.SOURCE_TRAINING_SEED)
                for policy in p.POLICIES:
                    fragments,meta,slots=p.load_training(c,policy)
                    self.assertEqual(slots,[x['fragment_ids'] for x in source]);self.assertEqual(len(slots),96)
                    self.assertEqual(Counter(i for ids in slots for i in ids),Counter({i:4 for i in range(192)}))
                    dose=p.completed_dose(dict(events=[dict(kind='update_completed',fragment_ids=ids) for ids in slots]),meta,policy)
                    self.assertEqual(dose['canonical_target_pre_window_presentations'],128);checked+=1
        self.assertEqual(checked,96)

    def test_new_source_and_worker_seed_identity_are_explicit(self):
        i=self.identity;self.assertEqual(i['worker_id'],1);self.assertEqual(i['seed_id'],'s01')
        self.assertEqual(i['world_id'],'correction_b_v01_s01_G0_R1');self.assertEqual(i['source_world_id'],'spillover_correction_v01_world_03')
        self.assertEqual(i['data_sampler_seed'],2275522031);self.assertNotEqual(i['training_rng_seed'],i['data_sampler_seed'])
        self.assertFalse(i['new_generated_world']);self.assertTrue(i['reused_source_inputs'])

    def test_wrong_worker_cell_historical_and_unknown_keys_refused(self):
        for key in ('world_03','seed2_G0','s01_G0_R2','s04_G0_R1','s01_G2_R1'):
            with self.assertRaises(RuntimeError):p.load_world_config(p.ROOT/p.CONFIGS[0],key)
        with self.assertRaises(RuntimeError):p.validate_execution_config(p.ROOT/'other.json')

    def test_changed_execution_byte_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);target=root/p.CONFIG;target.parent.mkdir();target.write_bytes((p.ROOT/p.CONFIG).read_bytes()+b' ')
            with self.assertRaisesRegex(RuntimeError,'configuration changed'):p.validate_execution_config(root=root)

    def test_eight_policy_panels_preserve_composition_and_four_states(self):
        with np.load(p.ROOT/self.c['source_dataset_dir']/'evaluation.npz',allow_pickle=False) as z:ev={k:z[k] for k in z.files}
        masks=p.validate_evaluation_arrays(ev,self.c)
        for panel in ('A','B'):
            codes=np.stack([2*masks[f'P_{panel}{k}'][::2]+masks[f'P_{panel}{k}'][1::2] for k in range(4)])
            self.assertTrue(np.array_equal(np.sort(codes,axis=0),np.tile(np.arange(4)[:,None],(1,32))))
            for row in codes:
                for f in range(4):self.assertEqual(np.bincount(row[f*8:f*8+8],minlength=4).tolist(),[2,2,2,2])

    def test_admission_is_complete_and_failed_audit_rejected(self):
        admission=p.validate_admission(self.executions[0]);self.assertEqual(len(admission['files']),6)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve();shutil.copytree(p.ROOT/'data/b_admission_v01',root/'data/b_admission_v01')
            execution=deepcopy(self.executions[0]);manifest_path=root/'data/b_admission_v01/manifest.json'
            m=p.read_json(manifest_path);item=m['files']['a1_arithmetic'];target=root/item['path'];audit=p.read_json(target)
            audit['engineering_gate_passed']=False;p.write_json(target,audit);item.update(p.record(target));p.write_json(manifest_path,m)
            execution['admission'].update(p.record(manifest_path))
            with self.assertRaisesRegex(RuntimeError,'A1 repeat prerequisite'):p.validate_admission(execution,root)

    def test_training_loader_only_opens_own_archive(self):
        actual=p.np.load;opened=[]
        def trace(path,*args,**kwargs):opened.append(Path(path));return actual(path,*args,**kwargs)
        with patch.object(p.np,'load',side_effect=trace):p.load_training(self.c,'P_B3')
        self.assertEqual(opened,[p.ROOT/self.c['dataset_dir']/'P_B3/train.npz'])
        self.assertNotIn('evaluation.npz',inspect.getsource(p.do_train))
        for policy in ('F','C','E_P0','unknown'):
            with self.assertRaises(RuntimeError):p.load_training(self.c,policy)

    def test_schedule_and_uncommitted_dose_rejected(self):
        bad=deepcopy(self.meta);bad['batches'][0]['fragment_ids'][0]=bad['batches'][0]['fragment_ids'][1]
        with self.assertRaises(RuntimeError):p.validate_schedule(bad,self.fragments,'P_A0')
        bad=self.fragments.copy();bad[0,0]+=1
        with self.assertRaises(RuntimeError):p.validate_schedule(self.meta,bad,'P_A0')
        with self.assertRaises(RuntimeError):p.completed_dose(dict(events=[]),self.meta,'P_A0')

    def test_ledger_events_require_worker_seed_source_and_rng_metadata(self):
        i=self.identity;keys=dict(policy_id='P_A0',worker_id=i['worker_id'],seed_id=i['seed_id'],
            source_world_key=i['source_world_key'],diagnostic_cell_key=i['world_key'],repeat_id=i['repeat_id'],
            source_world_id=i['source_world_id'],execution_config_sha256=i['execution_config_sha256'],
            source_training_seed=i['source_training_seed'],training_data_seed=i['training_data_seed'],
            training_rng_seed=i['training_rng_seed'],data_sampler_seed=i['data_sampler_seed'])
        audit=dict(metadata=dict(**keys,seed=i['training_seed'],model_revision=i['base_revision'],base_initial_state_sha256=p.BASE_SHA),events=[keys.copy()])
        p.validate_policy_ledger_identity(audit,'P_A0',i)
        for key in keys:
            bad=deepcopy(audit);bad['events'][0].pop(key)
            with self.assertRaises(RuntimeError):p.validate_policy_ledger_identity(bad,'P_A0',i)

    def test_mutual_pair_binding_package_and_exact_worker_identity(self):
        with tempfile.TemporaryDirectory() as td:
            directory=Path(td).resolve()/'correction_b_v01_worker1_artificial';b=pair_fixture(directory,self.c)
            self.assertEqual(p.validate_parallel_binding(directory,self.c),b)
            for field,value in [('worker_id',2),('own_run_id','old_run'),('peer_run_id',directory.name),
                ('peer_config_sha256','0'*64),('pair_id','0'*64),('driver_version','581.0'),('status','proposed')]:
                bad=dict(b);bad[field]=value;p.write_json(directory/'parallel_pair_binding.json',bad)
                with self.assertRaises(RuntimeError):p.validate_parallel_binding(directory,self.c)
            p.write_json(directory/'parallel_pair_binding.json',b)
            package=p.read_json(directory/'package_receipt.json');package['zip']['sha256']='a'*64;p.write_json(directory/'package_receipt.json',package)
            with self.assertRaises(RuntimeError):p.validate_parallel_binding(directory,self.c)
            b=pair_fixture(directory,self.c)
            proof=directory/'parallel_peer_proposal.json';bad=p.read_json(proof);bad['peer_run_id']='other_run';p.write_json(proof,bad)
            b['peer_proposal_record']=p.record(proof);p.write_json(directory/'parallel_pair_binding.json',b)
            with self.assertRaisesRegex(RuntimeError,'Mutual peer proposal'):p.validate_parallel_binding(directory,self.c)
            b=pair_fixture(directory,self.c);(directory/'parallel_peer_readiness.json').unlink()
            with self.assertRaises(FileNotFoundError):p.validate_parallel_binding(directory,self.c)

    def test_pair_binding_missing_stops_before_scientific_arrays(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve();shutil.copytree(p.ROOT/'data/b_admission_v01',root/'data/b_admission_v01')
            output=root/'evidence/controlled_scientific/correction_b_v01_worker1_artificial/s01_G0_R1';output.mkdir(parents=True)
            gate=engineering_fixture(root/'evidence/controlled_startup/correction_b_v01_worker1_artificial_b8_gate',self.c)
            actual=p.np.load
            def guarded(path,*args,**kwargs):
                if Path(path).name!='engineering_background.npz':raise AssertionError('scientific arrays opened')
                return actual(path,*args,**kwargs)
            with patch.object(p,'ROOT',root),patch.object(p.np,'load',side_effect=guarded):
                with self.assertRaises(FileNotFoundError):p.do_preflight(output,self.c,self.identity,gate)

    def test_gate_failure_stops_before_scientific_arrays(self):
        output=p.ROOT/'evidence/controlled_scientific/correction_b_v01_worker1_fixture/s01_G0_R1'
        gate=p.ROOT/'evidence/controlled_startup/correction_b_v01_worker1_fixture_b8_gate/result.json'
        with patch.object(p.legacy,'validate_gate',side_effect=RuntimeError('failed gate')),patch.object(p.np,'load',side_effect=AssertionError('scientific input opened')):
            with self.assertRaisesRegex(RuntimeError,'failed gate'):p.do_preflight(output,self.c,self.identity,gate)

    def test_artificial_preflight_binds_pair_and_new_policies(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve();(root/'data').mkdir();(root/'data/controlled').symlink_to(p.ROOT/'data/controlled',target_is_directory=True)
            (root/'protocol').symlink_to(p.ROOT/'protocol',target_is_directory=True)
            shutil.copytree(p.ROOT/'data/b_admission_v01',root/'data/b_admission_v01')
            output=root/'evidence/controlled_scientific/correction_b_v01_worker1_fixture/s01_G0_R1';output.mkdir(parents=True)
            pair_fixture(output.parent,self.c)
            gate=engineering_fixture(root/'evidence/controlled_startup/correction_b_v01_worker1_fixture_b8_gate',self.c)
            with patch.object(p,'ROOT',root):p.do_preflight(output,self.c,self.identity,gate)
            receipt=p.verify_preflight(output,self.identity)
            self.assertEqual(len(receipt['intended_batches']),8);self.assertEqual(len(receipt['intended_evaluation_context_hashes']),24)
            self.assertEqual(receipt['parallel_pair_binding']['worker_id'],1);self.assertFalse(receipt['effect_metrics_computed'])
            p.write_json(output.parent/'parallel_pair_binding.json',dict(receipt['parallel_pair_binding'],peer_run_id='different'))
            with self.assertRaises(RuntimeError):p.verify_preflight(output,self.identity)

    def test_exact_gpu_driver_precision_contracts(self):
        good=runtime_fixture(self.c);p.verify_runtime_record(good,self.c)
        for change in [lambda x:x['precision'].update(matmul_tf32=True),lambda x:x['versions'].update(numpy='0'),
            lambda x:x['historical_environment_contract'].update(driver_version='581.0')]:
            bad=deepcopy(good);change(bad)
            with self.assertRaises(RuntimeError):p.verify_runtime_record(bad,self.c)
        with self.assertRaises(RuntimeError):p.verify_runtime_record(runtime_fixture(self.c,'580.82.08'),self.c)

    def test_outputs_and_gate_refuse_other_worker_or_old_run(self):
        output=p.ROOT/'evidence/controlled_scientific/correction_b_v01_worker1_fixture/s01_G0_R1'
        p.validate_world_output(output,self.c)
        for bad in [output.with_name('s01_G0_R2'),output.parent.with_name('correction_b_v01_worker2_fixture')/output.name]:
            with self.assertRaises(RuntimeError):p.validate_world_output(bad,self.c)
        with self.assertRaises(RuntimeError):p.validate_fresh_gate_path(output,p.ROOT/'old_gate/result.json')

    def test_replay_is_refused_before_model_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)/'correction_b_v01_worker1_fixture/s01_G0_R1';(output/'arms/P_A0').mkdir(parents=True);(output/'evaluation/P_A0').mkdir(parents=True)
            with patch.object(p,'verify_preflight',return_value=dict(batch_run_id=output.parent.name,batch_gpu_name=p.ALLOWED_GPUS[0])),patch.object(p,'require_training_order'),patch.object(p,'verify_arm',return_value=dict(clone_final_state_sha256='artificial')),patch.object(p,'cuda_runtime',side_effect=AssertionError('GPU touched')):
                for stage in (p.do_train,p.do_evaluate):
                    with self.assertRaises(FileExistsError):stage(output,'P_A0',self.c,self.identity)

    def test_native_median_and_isolation_contracts(self):
        contexts=np.arange(8*128,dtype=np.float32).reshape(8,128)
        args=dict(context=contexts,future_covariates=np.full((8,16),np.nan,dtype=np.float32),group_ids=np.arange(8,dtype=np.int64),num_output_patches=1)
        self.assertEqual(p.validate_prediction_batch(args,contexts)['input_count'],8)
        with self.assertRaises(RuntimeError):p.validate_prediction_batch(dict(args,group_ids=np.zeros(8,dtype=np.int64)),contexts)
        source=inspect.getsource(p.do_evaluate);self.assertIn('predictions=median.reshape(3,64,16)',source)
        self.assertIn("worker_id=c['worker_id'],seed_id=c['seed_id']",source)


class WorkerAggregateContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name).resolve()/'correction_b_v01_worker1_artificial';self.folder.mkdir()
        self.config_path=p.ROOT/p.CONFIGS[0];self.config=p.validate_execution_config(self.config_path)
        self.binding=pair_fixture(self.folder,self.config);self.cells={};self.events=[]
        for index,key in enumerate(self.config['world_order']):
            (self.folder/key).mkdir();c=p.load_world_config(self.config_path,key)
            self.cells[key]=dict(p.stage_identity(self.config_path,c),status='passed',batch_run_id=self.folder.name,
                batch_gpu_name=p.ALLOWED_GPUS[0],started_utc=f'2026-11-06T00:{index*2:02d}:00+00:00',
                finished_utc=f'2026-11-06T00:{index*2+1:02d}:00+00:00',parallel_pair_binding=self.binding)
    def completion(self,folder,config,key,require_saved=False):
        self.assertTrue(require_saved);self.events.append(key);return self.cells[key]
    def aggregate(self):
        with patch.object(a,'verify_world',side_effect=self.completion):return a.aggregate(self.folder,self.config_path)
    def test_all_six_complete_without_scoring_or_peer_array_reads(self):
        result=self.aggregate();self.assertEqual(len(self.events),6)
        self.assertEqual(result['new_policy_count'],48);self.assertEqual(result['evaluation_model_count'],54)
        self.assertEqual(result['actual_total_optimizer_updates'],4608);self.assertEqual(result['actual_total_evaluation_forwards'],1296)
        self.assertFalse(result['diagnostic_metrics_computed']);self.assertTrue(result['awaiting_peer_and_local_audit'])
        self.assertNotIn('comparison_rows',result);self.assertNotIn('engineering_gate_passed',result)
    def test_missing_replayed_mixed_worker_or_peer_rejected(self):
        target=self.folder/self.config['world_order'][0];(target/'result.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError,'replay'):self.aggregate()
        (target/'result.json').unlink();key=self.config['world_order'][0]
        self.cells[key]['batch_run_id']='other'
        with self.assertRaises(RuntimeError):self.aggregate()
        self.cells[key]['batch_run_id']=self.folder.name;self.cells[key]['parallel_pair_binding']=dict(self.binding,pair_id='0'*64)
        with self.assertRaises(RuntimeError):self.aggregate()
    def test_chronology_and_missing_cell_rejected(self):
        key=self.config['world_order'][0];self.cells[key]['finished_utc']='2026-11-07T00:00:00+00:00'
        with self.assertRaises(RuntimeError):self.aggregate()
        (self.folder/key).rename(self.folder/'unexpected')
        with self.assertRaises(RuntimeError):self.aggregate()

class UnscoredCellContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name).resolve()/'correction_b_v01_worker1_artificial';self.folder.mkdir()
        self.cfg=p.ROOT/p.CONFIGS[0];self.key='s01_G0_R1';self.c=p.load_world_config(self.cfg,self.key)
        self.directory=self.folder/self.key;self.directory.mkdir();self.data={}
        binding=pair_fixture(self.folder,self.c);env=runtime_fixture(self.c)
        initial=datetime(2026,11,6,tzinfo=timezone.utc)
        stamp=lambda v:(initial+timedelta(seconds=v)).isoformat()
        self.preflight=dict(created_utc=stamp(0),batch_run_id=self.folder.name,batch_gpu_name=p.ALLOWED_GPUS[0],
            parallel_pair_binding=binding,parallel_pair_binding_file=p.record(self.folder/'parallel_pair_binding.json'),
            package_receipt_file=p.record(self.folder/'package_receipt.json'))
        for model in p.MODELS:
            e=self.directory/'evaluation'/model;e.mkdir(parents=True)
            np.savez(e/'predictions.npz',median=np.zeros((3,64,16),dtype=np.float32))
            if model=='F':start=.1;end=.3;training=None
            else:
                j=self.c['arm_order'].index(model);start=1+j*2;end=start+.9
                t=self.directory/'arms'/model;t.mkdir(parents=True)
                training=dict(created_utc=stamp(start),finished_utc=stamp(start+.4),**deepcopy(env));p.write_json(t/'result.json',training)
            evaluation=dict(created_utc=stamp(start if model=='F' else start+.5),finished_utc=stamp(end),
                model_origin='frozen_base' if model=='F' else 'fresh_trained_policy',evaluation_model_state_sha256='a'*64,**deepcopy(env))
            p.write_json(e/'result.json',evaluation)
            self.data[model]=dict(training=training,evaluation=evaluation,prediction_file=str(e/'predictions.npz'),prediction_record=p.record(e/'predictions.npz'))
    def verify(self,require_saved=False):
        with patch.object(p,'verify_preflight',return_value=self.preflight),patch.object(p,'validate_completed_policy',side_effect=lambda directory,model,*args:self.data[model]):
            return a.verify_world(self.folder,self.cfg,self.key,require_saved=require_saved)
    def test_actual_cellcompletion_is_unscored_and_exactly_eight_policy(self):
        out=self.verify();self.assertEqual(out['new_policy_count'],8);self.assertEqual(out['evaluation_model_count'],9)
        self.assertFalse(out['diagnostic_metrics_computed']);self.assertFalse(out['comparison_metrics_computed'])
        self.assertTrue(out['scoring_deferred_until_both_workers_locally_validated'])
        self.assertEqual(out['actual_canonical_windows_per_policy'],{policy:128 for policy in p.POLICIES})
        self.assertEqual(out['parallel_pair_binding'],self.preflight['parallel_pair_binding'])
        p.write_json(self.directory/'completion.json',out);self.assertEqual(out,self.verify(require_saved=True))
        out['actual_optimizer_updates_per_policy']['P_A0']=95;p.write_json(self.directory/'completion.json',out)
        with self.assertRaisesRegex(RuntimeError,'Saved B completion'):self.verify(require_saved=True)
    def test_cellcompletion_rejects_source_substitution_extra_policy_or_order(self):
        identity=p.stage_identity(self.cfg,self.c)
        with patch.object(p,'stage_identity',return_value=dict(identity,source_world_id=identity['world_id'])):
            with self.assertRaisesRegex(RuntimeError,'identity'):self.verify()
        extra=self.directory/'arms/P_A4';extra.mkdir()
        with self.assertRaisesRegex(RuntimeError,'Missing/extra'):self.verify()
        extra.rmdir();self.data[self.c['arm_order'][0]]['training']['created_utc']='2026-11-05T00:00:00+00:00'
        with self.assertRaisesRegex(RuntimeError,'chronology'):self.verify()

if __name__=='__main__':unittest.main()
