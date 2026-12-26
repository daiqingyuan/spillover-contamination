"""Synthetic delivery contracts for the B CPU-only global analyzer.

These temporary fixtures assert an artificial audit schema only for testing. They
are not scientific integrity reports, contain no trained weights, and must never
be used to admit real model results. Native arrays are target-plus-fixed offsets.
"""
from copy import deepcopy
from pathlib import Path
import hashlib,json,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
import analyze_correction_b_v01 as m

GPU='NVIDIA A100-SXM4-80GB'
DRIVER='580.82.07'
ARTIFICIAL='artificial_CPU_contract_fixture_not_scientific_integrity_evidence'

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

class ArtificialDeliveries:
    def __init__(self,root):
        self.root=Path(root).resolve();self.configs={w:m.read(m.ROOT/m.CONFIGS[w]) for w in (1,2)}
        self.dirs={w:self.root/f'worker{w}' for w in (1,2)}
        self.audit_paths={w:self.root/f'artificial_worker{w}_audit.json' for w in (1,2)}
        self.run_ids={w:f'correction_b_v01_worker{w}_artificial_fixture' for w in (1,2)}
        self.source_hashes=dict(runner_sha256=m.record(m.ROOT/'scripts/run_correction_b_v01.py')['sha256'],
            aggregator_sha256=m.record(m.ROOT/'scripts/aggregate_correction_b_worker_v01.py')['sha256'])
        self.bundle='f'*64;self.bindings={};self.batches={};self.weights={};self.backup_overrides={1:{},2:{}}
        pair=dict(experiment_id='correction_b_v01',design_sha256=self.configs[1]['design']['sha256'],
            bundle_sha256=self.bundle,gpu_name=GPU,driver_version=DRIVER,
            workers=[dict(worker_id=w,run_id=self.run_ids[w],config_sha256=m.record(m.ROOT/m.CONFIGS[w])['sha256']) for w in (1,2)])
        pair_id=hashlib.sha256(json.dumps(pair,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.targets={};self.scales={}
        for g in (0,1):
            cell=next(c for c in self.configs[1]['worlds'] if c['group_level']==g)
            with np.load(m.ROOT/cell['dataset_dir']/'evaluation.npz',allow_pickle=False) as z:
                self.targets[g]=np.stack([z[p+'_target'] for p in m.PERIODS]);self.scales[g]=z['scale_lag7_fixed_pre_context'].copy()
        for w in (1,2):
            binding=dict(status='passed_mutual_parallel_binding',worker_id=w,repeat_id=f'R{w}',own_run_id=self.run_ids[w],
                peer_worker_id=3-w,peer_run_id=self.run_ids[3-w],pair_identity=deepcopy(pair),pair_id=pair_id,
                own_config_sha256=m.record(m.ROOT/m.CONFIGS[w])['sha256'],peer_config_sha256=m.record(m.ROOT/m.CONFIGS[3-w])['sha256'],
                design_sha256=pair['design_sha256'],bundle_sha256=self.bundle,gpu_name=GPU,driver_version=DRIVER,
                physical_gpu_identity_controlled=False,drive_transaction_lock_claimed=False,artificial_fixture=ARTIFICIAL)
            self.bindings[w]=binding
            rows=[];weights={}
            for cell in self.configs[w]['worlds']:
                row=dict(deepcopy(cell),status='passed',batch_run_id=self.run_ids[w],batch_gpu_name=GPU,
                    experiment_id='correction_b_v01',execution_id=self.configs[w]['execution_id'],
                    execution_config_sha256=m.record(m.ROOT/m.CONFIGS[w])['sha256'],**self.source_hashes,
                    independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False,
                    new_generated_world=False,reused_source_inputs=True,new_policy_count=8,evaluation_model_count=9,
                    actual_optimizer_updates_per_policy={p:96 for p in m.POLICIES},actual_evaluation_forwards_per_model={p:24 for p in m.MODELS},
                    actual_canonical_windows_per_policy={p:128 for p in m.POLICIES},actual_canonical_labels_per_policy={p:2048 for p in m.POLICIES},
                    final_model_weights_saved=True,model_predictions_saved=True,effect_metrics_computed=False,
                    comparison_metrics_computed=False,diagnostic_metrics_computed=False,
                    scoring_deferred_until_both_workers_locally_validated=True,awaiting_peer_and_local_audit=True,
                    parallel_pair_binding=deepcopy(binding),prediction_provenance={},evaluation_model_state_sha256_per_model={},
                    artificial_fixture=ARTIFICIAL)
                rows.append(row)
                for policy in m.POLICIES:
                    relative=f"scientific/{cell['world_key']}/arms/{policy}/final_model/model.safetensors"
                    weights[relative]=dict(bytes=m.WEIGHT_BYTES,sha256='e'*64,source_stable_during_copy=True)
            self.weights[w]=weights
            self.batches[w]=dict(status='passed',experiment_id='correction_b_v01',execution_id=self.configs[w]['execution_id'],
                worker_id=w,repeat_id=f'R{w}',batch_run_id=self.run_ids[w],batch_gpu_name=GPU,world_count=6,completed_worlds=6,
                training_cells=6,new_policy_count=48,evaluation_model_count=54,actual_total_optimizer_updates=4608,
                actual_total_evaluation_forwards=1296,actual_total_canonical_windows=6144,actual_total_canonical_labels=98304,
                independent_base_worlds=1,new_independent_base_worlds=0,new_generated_world=False,reused_source_inputs=True,
                independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False,
                world_order=self.configs[w]['world_order'],worlds=rows,parallel_pair_binding=deepcopy(binding),
                effect_metrics_computed=False,comparison_metrics_computed=False,diagnostic_metrics_computed=False,
                all_worker_cells_validated_unscored=True,scoring_deferred_until_both_workers_locally_validated=True,
                awaiting_peer_and_local_audit=True,final_correction_analysis=False,automatic_next_experiment=False,
                execution_config_sha256=m.record(m.ROOT/m.CONFIGS[w])['sha256'],**self.source_hashes,artificial_fixture=ARTIFICIAL)
        self.set_offsets()

    def set_offsets(self,panel_B=.001,worker2_shift=0.):
        for w in (1,2):
            for row in self.batches[w]['worlds']:
                g=row['group_level'];target=self.targets[g];scale=self.scales[g]
                for model in m.MODELS:
                    offset=.5 if model=='F' else .02+(panel_B if model.startswith('P_B') else 0)+(worker2_shift if w==2 else 0)
                    predictions=(target.astype(np.float64)+offset*scale.astype(np.float64)[None,:,None]).astype(np.float32)
                    rel=f"scientific/{row['world_key']}/evaluation/{model}/predictions.npz";p=self.dirs[w]/rel;p.parent.mkdir(parents=True,exist_ok=True)
                    np.savez(p,median=predictions)
                    row['prediction_provenance'][model]=dict(path=f'evaluation/{model}/predictions.npz',
                        source='fresh_frozen_base_evaluation' if model=='F' else 'fresh_audited_policy_training_and_evaluation',**m.record(p))
                    identity='F' if model=='F' else f"{row['seed_id']}_{g}_{model}_{worker2_shift if w==2 else 0}"
                    row['evaluation_model_state_sha256_per_model'][model]=hashlib.sha256(identity.encode()).hexdigest()
            self.refresh(w)

    def refresh(self,w):
        directory=self.dirs[w];batch=self.batches[w];binding=self.bindings[w]
        batch['parallel_pair_binding']=deepcopy(binding)
        write(directory/'scientific/parallel_pair_binding.json',binding)
        for row in batch['worlds']:
            row['parallel_pair_binding']=deepcopy(binding)
            for name in ('completion.json','result.json'):write(directory/f"scientific/{row['world_key']}/{name}",row)
        write(directory/'scientific/batch_result.json',batch)
        files={str(p.relative_to(directory)):dict(**m.record(p),source_stable_during_copy=True)
            for p in directory.rglob('*') if p.is_file() and p.name!='backup_manifest.json'}
        files.update(deepcopy(self.weights[w]))
        backup=dict(run_id=self.run_ids[w],execution_complete=True,scientific_result_passed=True,
            copy_readback_passed=True,final_full_readback_passed=True,completed_worlds=self.configs[w]['world_order'],
            world_full_readback_passed=self.configs[w]['world_order'],files=files,artificial_fixture=ARTIFICIAL)
        backup.update(self.backup_overrides[w])
        write(directory/'backup_manifest.json',backup)
        proof=dict(schema=m.AUDIT_SCHEMA,audit_passed=True,completed_worker=True,worker_id=w,run_id=self.run_ids[w],
            execution_config_sha256=m.record(m.ROOT/m.CONFIGS[w])['sha256'],runner_sha256=batch['runner_sha256'],
            worker_aggregator_sha256=batch['aggregator_sha256'],bundle_sha256=binding['bundle_sha256'],
            all_actual_input_batches_verified=True,all_serialization_reload_chains_verified=True,
            remote_weight_current_inventory_verified=True,trained_models=48,optimizer_updates=4608,evaluated_models=54,
            evaluation_forwards=1296,remote_weight_files=48,remote_weight_bytes=48*m.WEIGHT_BYTES,
            backup_manifest=m.record(directory/'backup_manifest.json'),scientific_batch_result=m.record(directory/'scientific/batch_result.json'),
            artificial_fixture=ARTIFICIAL,actual_model_execution=False,actual_weight_files=0,actual_local_weight_tensors_verified=0,
            actual_local_weight_tensors_read=0,weight_verification_boundary='Artificial metadata-only CPU fixture; no real model or weight tensors exist.')
        write(self.audit_paths[w],proof)

    def analyze(self):return m.analyze(self.dirs[1],self.audit_paths[1],self.dirs[2],self.audit_paths[2])


class BLocalAnalysisContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.fixture=ArtificialDeliveries(Path(self.temp.name).resolve())
        self.release_patch=patch.object(m,'release_bundle_record',return_value=dict(bytes=1,sha256=self.fixture.bundle))
        self.release_patch.start();self.addCleanup(self.release_patch.stop)
    def reject_before_arrays(self,types=(RuntimeError,FileNotFoundError,KeyError)):
        with patch.object(m.np,'load',side_effect=AssertionError('Arrays decoded before complete mutual audit proofs')):
            with self.assertRaises(types):self.fixture.analyze()
    def test_valid_both_workers_zero_repeat_small_identity_and_no_models(self):
        f=self.fixture;self.assertEqual(sum(len(list(d.rglob('predictions.npz'))) for d in f.dirs.values()),108)
        self.assertFalse(any(list(d.rglob('*.safetensors')) for d in f.dirs.values()))
        result=f.analyze();self.assertEqual(result['repeat_full_rows'],1620);self.assertEqual(result['identity_full_rows'],1800)
        self.assertTrue(result['all_workers_independently_validated_before_numeric_loading'])
        self.assertTrue(result['operational_repeat_gate_passed']);self.assertTrue(result['fixed_composition_identity_gate_passed'])
        self.assertEqual(result['maximum_primary_repeat_loss_rms'],0);self.assertLess(result['maximum_primary_identity_loss_rms'],.005)
        self.assertFalse(result['new_model_execution']);self.assertNotIn('torch',sys.modules)
    def test_first_and_second_proofs_both_precede_all_numeric_loading(self):
        f=self.fixture;original=m.load_delivery;events=[];original_native=m.native
        def load(*args):
            value=original(*args);events.append(args[-1]);return value
        def native(path,*args,**kwargs):
            self.assertEqual(events,[1,2]);return original_native(path,*args,**kwargs)
        with patch.object(m,'load_delivery',side_effect=load),patch.object(m,'native',side_effect=native):f.analyze()
    def test_missing_or_failed_second_proof_refused_before_arrays(self):
        f=self.fixture;path=f.audit_paths[2];saved=path.read_bytes();path.unlink();self.reject_before_arrays()
        path.write_bytes(saved);proof=m.read(path);proof['audit_passed']=False;write(path,proof);self.reject_before_arrays()
    def test_bad_worker_schema_source_hash_or_deep_audit_refused_before_arrays(self):
        f=self.fixture;path=f.audit_paths[2];base=m.read(path)
        for key,value in [('schema','preparation_not_result'),('worker_id',1),('execution_config_sha256','0'*64),
            ('all_actual_input_batches_verified',False),('all_serialization_reload_chains_verified',False),
            ('remote_weight_current_inventory_verified',False),('trained_models',47),('remote_weight_bytes',1)]:
            proof=deepcopy(base);proof[key]=value;write(path,proof);self.reject_before_arrays()
        write(path,base)
    def test_actual_frozen_source_hash_guard_is_before_arrays(self):
        f=self.fixture;real=m.read;bad=deepcopy(f.configs[2]);name=next(iter(bad['frozen_files']));bad['frozen_files'][name]['sha256']='0'*64
        def read(path):return bad if Path(path)==m.ROOT/m.CONFIGS[2] else real(path)
        with patch.object(m,'read',side_effect=read):self.reject_before_arrays()
    def test_wrong_current_release_bundle_rejected_before_arrays(self):
        with patch.object(m,'release_bundle_record',return_value=dict(bytes=1,sha256='a'*64)):
            self.reject_before_arrays()
    def test_tampered_npz_rejected_before_arrays(self):
        f=self.fixture;row=f.batches[2]['worlds'][0];p=f.dirs[2]/f"scientific/{row['world_key']}/evaluation/P_A0/predictions.npz"
        with p.open('ab') as out:out.write(b'tampered')
        self.reject_before_arrays()
    def test_missing_weight_count_or_unfinished_readback_rejected(self):
        f=self.fixture;f.weights[2].pop(next(iter(f.weights[2])));f.refresh(2);self.reject_before_arrays()
    def test_unfinished_readback_rejected_even_with_rebound_proof(self):
        f=self.fixture;f.backup_overrides[2]['final_full_readback_passed']=False;f.refresh(2);self.reject_before_arrays()
    def test_changed_execution_code_hash_rejected_even_consistently_rebound(self):
        f=self.fixture;f.batches[2]['runner_sha256']='0'*64;f.refresh(2);self.reject_before_arrays()
    def test_mixed_peer_selfpeer_and_cohort_rejected_before_arrays(self):
        f=self.fixture;base=deepcopy(f.bindings[2])
        for change in [('peer_run_id','correction_b_v01_worker1_foreign'),('peer_run_id',f.run_ids[2]),('pair_id','0'*64)]:
            f.bindings[2]=deepcopy(base);f.bindings[2][change[0]]=change[1];f.refresh(2);self.reject_before_arrays()
        f.bindings[2]=deepcopy(base);f.bindings[2]['pair_identity']['design_sha256']='0'*64;f.refresh(2);self.reject_before_arrays()
    def test_duplicate_worker_or_audit_refused_before_arrays(self):
        f=self.fixture
        with patch.object(m.np,'load',side_effect=AssertionError('Arrays decoded before distinct worker audit')):
            with self.assertRaises(RuntimeError):m.analyze(f.dirs[1],f.audit_paths[1],f.dirs[1],f.audit_paths[1])
        first=m.load_delivery(f.dirs[1],f.audit_paths[1],1)
        with self.assertRaises(RuntimeError):m.validate_pair(first,first)
    def test_historical_prediction_source_and_wrong_cell_identity_refused(self):
        f=self.fixture;row=f.batches[2]['worlds'][0];row['prediction_provenance']['P_A0']['source']='historical_reference'
        f.refresh(2);self.reject_before_arrays()
        row['prediction_provenance']['P_A0']['source']='fresh_audited_policy_training_and_evaluation';row['source_world_id']='wrong_source'
        f.refresh(2);self.reject_before_arrays()
    def test_repeat_gate_failure_is_complete_saved_observation(self):
        f=self.fixture;f.set_offsets(worker2_shift=.01);result=f.analyze()
        self.assertFalse(result['operational_repeat_gate_passed']);self.assertTrue(result['fixed_composition_identity_gate_passed'])
        self.assertFalse(result['identity_interpretation_admissible']);self.assertFalse(result['diagnostic_joint_gate_passed'])
        saved=m.save_result(result,Path(self.temp.name).resolve()/'repeat_failed_saved')
        self.assertEqual(saved['status'],'completed_global_fixed_composition_diagnostic')
        self.assertFalse(saved['operational_repeat_gate_passed']);self.assertGreater(saved['repeat_failure_count'],0)
    def test_identity_gate_failure_preserved_without_effect_stopping(self):
        f=self.fixture;f.set_offsets(panel_B=.02);result=f.analyze()
        self.assertTrue(result['operational_repeat_gate_passed']);self.assertFalse(result['fixed_composition_identity_gate_passed'])
        self.assertTrue(result['identity_interpretation_admissible']);self.assertGreater(result['identity_failure_count'],0)
        saved=m.save_result(result,Path(self.temp.name).resolve()/'identity_failed_saved')
        self.assertFalse(saved['fixed_composition_identity_gate_passed']);self.assertFalse(saved['automatic_next_experiment'])
    def test_output_replay_refused_and_both_tables_fingerprinted(self):
        f=self.fixture;result=f.analyze();target=Path(self.temp.name).resolve()/'output'
        saved=m.save_result(result,target)
        self.assertEqual(set(saved['comparison_tables']),{'repeat_comparisons.csv','identity_comparisons.csv'})
        self.assertEqual(m.read(target/'combined_result.json')['parallel_pair_id'],result['parallel_pair_id'])
        with self.assertRaisesRegex(RuntimeError,'replay'):m.save_result(result,target)

if __name__=='__main__':unittest.main()
