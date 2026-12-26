"""CPU analytic contrasts and completeness contracts for the fixed paired-seed panel."""
from copy import deepcopy
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,tempfile,unittest
from unittest.mock import patch
import numpy as np
import aggregate_correction_a2_v01 as a
import correction_a2_scoring_v01 as s
import run_correction_a2_v01 as r

def artificial_panel():
    pred={label:{m:np.ones((3,64,16),dtype=np.float32) for m in s.MODELS} for label in s.LABELS}
    hashes={label:{m:'a'*64 for m in s.MODELS} for label in s.LABELS}
    masks=dict(C=np.zeros(64,dtype=np.int8),E_original=np.tile([0,1],32).astype(np.int8),
        E_block=np.tile([0,0,1,1],16).astype(np.int8),E_P0=np.tile([0,0,0,1,1,0,1,1],8).astype(np.int8))
    masks['E_complement']=1-masks['E_original'];masks['E_block_complement']=1-masks['E_block']
    return pred,np.zeros((3,64,16),dtype=np.float32),np.ones(64,dtype=np.float32),hashes,masks

def both_groups(pred=None):
    p,y,scale,h,m=artificial_panel()
    if pred is not None:p=pred
    first=s.compare_panel(p,y,scale,h,m,0);second=s.compare_panel(p,y,scale,h,m,1)
    return {k:first[k]+second[k] for k in first}

class SeedMathematics(unittest.TestCase):
    def test_identical_seed_arrays_zero_all_tables_and_no_gate(self):
        tables=both_groups();out=s.summarize(tables)
        self.assertEqual(out['descriptive_rows'],420);self.assertEqual(out['primary_sensitivity_rows'],60)
        self.assertNotIn('engineering_gate_passed',out);self.assertFalse(out['seed_sensitivity_gate_applied'])
        self.assertTrue(all(x['loss_difference_rms']==0 for rows in tables.values() for x in rows))
    def test_arbitrarily_large_seed_changes_remain_valid_observations(self):
        p,*_=artificial_panel();p['seed2']['C']+=100
        out=s.summarize(both_groups(p));self.assertGreater(out['maximum_pre_scaled_trained_seed_loss_rms'],99)
        self.assertNotIn('engineering_gate_passed',out)
    def test_loss_kink_does_not_hide_forecast_change(self):
        p,y,scale,h,m=artificial_panel();p['seed2']['C']*=-1
        row=next(x for x in s.compare_panel(p,y,scale,h,m,0)['seed_comparisons'] if x['model']=='C')
        self.assertEqual(row['loss_difference_rms'],0);self.assertEqual(row['native_prediction_rms'],2)
        self.assertFalse(row['bitwise_prediction_equal'])
    def test_paired_contrast_change_is_vector_difference_not_RMS_difference(self):
        p,y,scale,h,m=artificial_panel();p['original']['E_original'].fill(2)
        p['seed2']['C'].fill(3);p['seed2']['E_original'].fill(2)
        row=next(x for x in s.compare_panel(p,y,scale,h,m,0)['policy_seed_changes'] if x['policy']=='E_original')
        self.assertEqual(row['left_loss_mean'],1);self.assertEqual(row['right_loss_mean'],-1)
        self.assertEqual(row['loss_difference_mean'],-2);self.assertEqual(row['loss_difference_rms'],2)
    def test_common_C_shift_removed_before_paired_comparison(self):
        p,y,scale,h,m=artificial_panel()
        for model in s.ARMS:p['seed2'][model]+=2
        out=s.compare_panel(p,y,scale,h,m,0)
        self.assertTrue(all(x['loss_difference_rms']==0 for x in out['policy_seed_changes']))
        self.assertTrue(all(x['loss_difference_rms']==0 for x in out['p0_state_seed_changes']))
        self.assertTrue(any(x['loss_difference_rms']==2 for x in out['seed_comparisons']))
    def test_P0_observed_state_slice_support_and_direction(self):
        p,y,scale,h,m=artificial_panel()
        for model in ('E_original','E_complement','E_block','E_block_complement'):p['seed2'][model]+=2
        tables=s.compare_panel(p,y,scale,h,m,0)
        rows=tables['p0_state_slices'];self.assertEqual(len(rows),240)
        for x in rows:
            self.assertEqual(x['unit_count'],16 if x['scope']=='all' else 4)
            self.assertEqual(x['loss_difference_mean'],2 if x['seed_label']=='seed2' else 0)
            self.assertFalse(x['overall_composition_fixed'])
        self.assertTrue(all(x['loss_difference_mean']==2 for x in tables['p0_state_seed_changes']))
    def test_per_unit_scale_is_fixed_and_applied_before_RMS(self):
        p,y,scale,h,m=artificial_panel();p['seed2']['C']+=4;scale[:16]=2
        rows=s.compare_panel(p,y,scale,h,m,0)['seed_comparisons']
        selected=[x for x in rows if x['model']=='C' and x['scope']=='ar1' and x['period']=='pre']
        self.assertEqual([x['loss_difference_rms'] for x in selected],[2,4])
    def test_signed_zero_is_not_bitwise_equal(self):
        p,y,scale,h,m=artificial_panel()
        for label in s.LABELS:
            for model in s.MODELS:p[label][model].fill(0)
        p['seed2']['C'].fill(-0.)
        row=next(x for x in s.compare_panel(p,y,scale,h,m,0)['seed_comparisons'] if x['model']=='C')
        self.assertEqual(row['native_prediction_rms'],0);self.assertFalse(row['bitwise_prediction_equal'])
    def test_F_descriptive_only_and_not_a_policy_contrast(self):
        p,*_=artificial_panel();p['seed2']['F']+=100;tables=both_groups(p)
        self.assertEqual(s.summarize(tables)['maximum_pre_scaled_trained_seed_loss_rms'],0)
        self.assertFalse(any(x.get('policy')=='F' for x in tables['policy_contrasts']))
    def test_missing_seed_bad_native_array_scale_or_state_support_refused(self):
        p,y,scale,h,m=artificial_panel()
        bad=deepcopy(p);del bad['seed2']
        with self.assertRaises(RuntimeError):s.compare_panel(bad,y,scale,h,m,0)
        bad=deepcopy(p);bad['seed2']['C']=bad['seed2']['C'].astype(np.float64)
        with self.assertRaises(RuntimeError):s.compare_panel(bad,y,scale,h,m,0)
        scale[0]=0
        with self.assertRaises(RuntimeError):s.compare_panel(p,y,scale,h,m,0)
        scale[:]=1;m['E_P0'][:]=0
        with self.assertRaises(RuntimeError):s.compare_panel(p,y,scale,h,m,0)
    def test_missing_duplicate_and_hidden_gate_refused(self):
        tables=both_groups();bad=deepcopy(tables);bad['seed_comparisons'].pop()
        with self.assertRaises(RuntimeError):s.summarize(bad)
        bad=deepcopy(tables);bad['p0_state_slices'][-1]=bad['p0_state_slices'][0]
        with self.assertRaises(RuntimeError):s.summarize(bad)
        bad=deepcopy(tables);bad['seed_comparisons'][0]['seed_sensitivity_gate_applied']=True
        with self.assertRaises(RuntimeError):s.summarize(bad)
        bad=deepcopy(tables);bad['policy_contrasts'][0]['seed_label']='other_seed'
        with self.assertRaises(RuntimeError):s.summarize(bad)
        bad=deepcopy(tables);bad['seed_comparisons'][0]['primary_sensitivity_focus']=True
        with self.assertRaises(RuntimeError):s.summarize(bad)

class ReferenceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=r.validate_execution_config();cls.cs=[r.load_world_config(r.ROOT/r.CONFIG,k) for k in cls.cfg['world_order']]
    def test_actual_original_reference_14_arrays_without_model_import(self):
        p,h,o,e,record=a.load_reference(self.cfg,self.cs)
        self.assertEqual(sum(len(v) for v in p.values()),14)
        self.assertEqual({x['source_world_key'] for x in o.values()},{'world_03','world_04'})
        self.assertTrue(all(x['historical_predictions_read_only'] for x in o.values()))
    def test_reference_digest_wrong_source_missing_model_and_state_rejected(self):
        bad=deepcopy(self.cfg);bad['reference']['sha256']='0'*64
        with self.assertRaises(RuntimeError):a.load_reference(bad,self.cs)
        reference=r.read_json(r.ROOT/self.cfg['reference']['path']);original=r.read_json
        edits=[lambda d:d['worlds']['world_03'].update(world_id='old_other_source'),
            lambda d:d['worlds']['world_03']['models'].pop('E_P0'),
            lambda d:d['worlds']['world_03']['models']['C'].update(training_state_sha256='0'*64)]
        for edit in edits:
            value=deepcopy(reference);edit(value)
            def read(path):return value if Path(path)==r.ROOT/self.cfg['reference']['path'] else original(path)
            with patch.object(r,'read_json',side_effect=read):
                with self.assertRaises(RuntimeError):a.load_reference(self.cfg,self.cs)
    def test_reference_paths_and_prediction_receipt_extra_fields(self):
        with self.assertRaises(RuntimeError):a.safe_file(r.ROOT,'../outside')
        with self.assertRaises(RuntimeError):a.safe_file(r.ROOT,'/absolute')
        ref=r.read_json(r.ROOT/self.cfg['reference']['path']);item=ref['worlds']['world_03']['models']['C']['prediction']
        pred=a.load_prediction(r.ROOT/item['path'],dict(item,source_stable_during_copy=True))
        self.assertEqual(pred.shape,(3,64,16))

class AggregateFlow(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name).resolve()/'correction_a2_v01_artificial';self.folder.mkdir()
        self.config_path=r.ROOT/r.CONFIG;self.config=r.validate_execution_config();self.order=self.config['world_order'];self.events=[];self.complete={}
        world_configs=[r.load_world_config(self.config_path,k) for k in self.order]
        old,states,_,environments,_=a.load_reference(self.config,world_configs)
        for index,c in enumerate(world_configs):
            key=c['world_key'];out=self.folder/key;out.mkdir();provenance={}
            for m in s.MODELS:
                directory=out/'evaluation'/m;directory.mkdir(parents=True)
                pred=old[c['group_level']][m].copy()
                if m!='F':pred+=np.float32(.025 if c['repeat_id']=='A' else .05)
                np.savez(directory/'predictions.npz',median=pred)
                provenance[m]=dict(path=f'evaluation/{m}/predictions.npz',**r.record(directory/'predictions.npz'))
            complete=dict(r.stage_identity(self.config_path,c),status='passed',batch_run_id=self.folder.name,batch_gpu_name=r.ALLOWED_GPUS[0],
                effect_metrics_computed=False,comparison_metrics_computed=False,
                started_utc=f'2026-11-06T00:00:{index*2:02d}+00:00',finished_utc=f'2026-11-06T00:00:{index*2+1:02d}+00:00',
                prediction_provenance=provenance,evaluation_model_state_sha256_per_model=states[c['group_level']],
                runtime_environment_per_model={m:environments[c['group_level']] for m in s.MODELS})
            r.write_json(out/'completion.json',complete);self.complete[key]=complete
    def completion(self,folder,config,key,require_saved=False):
        self.assertTrue(require_saved);self.events.append('verify:'+key);return self.complete[key]
    def aggregate(self):
        real=a.load_reference
        def load(*args):
            self.assertEqual(len(self.events),2);self.events.append('reference');return real(*args)
        with patch.object(a,'verify_world',side_effect=self.completion),patch.object(a,'load_reference',side_effect=load):return a.aggregate(self.folder,self.config_path)
    def test_all_completions_before_reference_and_large_change_still_complete(self):
        value=self.aggregate()
        self.assertEqual(value['status'],'passed');self.assertNotIn('engineering_gate_passed',value);self.assertFalse(value['seed_sensitivity_gate_applied'])
        self.assertTrue(value['comparison_metrics_computed']);self.assertFalse(value['effect_metrics_computed'])
        self.assertEqual(value['new_policy_count'],12);self.assertEqual(value['actual_total_optimizer_updates'],1152)
        self.assertEqual(value['actual_total_evaluation_forwards'],336);self.assertEqual(len(value['comparison_rows']),420)
        self.assertEqual(value['new_independent_base_worlds'],0);self.assertFalse(value['A3_auto_started'])
        self.assertTrue(all(v['comparison_rows_referencing_cell']==210 for v in value['worlds']))
    def test_missing_cell_and_replayed_score_refused_before_reference(self):
        target=self.folder/self.order[0];saved=target/'result.json';saved.write_text('{}')
        with self.assertRaisesRegex(RuntimeError,'replay'):self.aggregate()
        self.assertEqual(self.events,[])
        saved.unlink();backup=target.with_name('removed');target.rename(backup)
        with self.assertRaises(RuntimeError):self.aggregate()
    def test_mixed_gpu_wrong_batch_and_chronology_refused_before_reference(self):
        key=self.order[0];original=deepcopy(self.complete[key])
        for edit in [lambda x:x.update(batch_gpu_name='NVIDIA L4'),lambda x:x.update(batch_run_id='old_batch'),lambda x:x.update(finished_utc='2026-11-07T00:00:00+00:00')]:
            self.events=[];self.complete[key]=deepcopy(original);edit(self.complete[key])
            with self.assertRaises(RuntimeError):self.aggregate()
            self.assertNotIn('reference',self.events)
    def test_frozen_gate_config_mismatch_rejected(self):
        bad=deepcopy(self.config);bad['reporting']['no_seed_difference_threshold']=False
        with patch.object(r,'validate_execution_config',return_value=bad):
            with self.assertRaisesRegex(RuntimeError,'semantics'):a.aggregate(self.folder,self.config_path)

class UnscoredCompletion(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name).resolve()/'correction_a2_v01_artificial';self.folder.mkdir()
        self.cfg=r.ROOT/r.CONFIG;self.key='seed2_G0';self.c=r.load_world_config(self.cfg,self.key)
        self.directory=self.folder/self.key;self.directory.mkdir();self.data={}
        environment=a.load_reference(r.validate_execution_config(),[r.load_world_config(self.cfg,k) for k in a.EXPECTED_WORLD_KEYS])[3][0]
        initial=datetime(2026,11,6,tzinfo=timezone.utc)
        stamp=lambda v:(initial+timedelta(seconds=v)).isoformat()
        self.preflight=dict(created_utc=stamp(0),batch_run_id=self.folder.name,batch_gpu_name=r.ALLOWED_GPUS[0])
        for j,model in enumerate(s.MODELS):
            e=self.directory/'evaluation'/model;e.mkdir(parents=True)
            np.savez(e/'predictions.npz',median=np.zeros((3,64,16),dtype=np.float32))
            if model=='F':start=.1;end=.3;training=None
            else:
                j=self.c['arm_order'].index(model);start=1+j*2;end=start+.9
                t=self.directory/'arms'/model;t.mkdir(parents=True)
                training=dict(created_utc=stamp(start),finished_utc=stamp(start+.4),**deepcopy(environment))
                r.write_json(t/'result.json',training)
            evaluation=dict(created_utc=stamp(start if model=='F' else start+.5),finished_utc=stamp(end),
                model_origin='frozen_base' if model=='F' else 'fresh_trained_policy',evaluation_model_state_sha256='a'*64,**deepcopy(environment))
            r.write_json(e/'result.json',evaluation)
            self.data[model]=dict(training=training,evaluation=evaluation,prediction_file=str(e/'predictions.npz'),prediction_record=r.record(e/'predictions.npz'))
    def verify(self,require_saved=False):
        with patch.object(r,'verify_preflight',return_value=self.preflight),patch.object(r,'validate_completed_policy',side_effect=lambda directory,model,*args:self.data[model]):
            return a.verify_world(self.folder,self.cfg,self.key,require_saved=require_saved)
    def test_actual_unscored_completion_fields_and_regeneration(self):
        out=self.verify();self.assertEqual(out['new_policy_count'],6);self.assertEqual(out['evaluation_model_count'],7)
        self.assertFalse(out['comparison_metrics_computed']);self.assertFalse(out['new_generated_world'])
        self.assertEqual(out['source_world_key'],'world_03');self.assertNotEqual(out['world_id'],out['source_world_id'])
        self.assertTrue(out['scoring_deferred_until_all_a2_cells_validated'])
        r.write_json(self.directory/'completion.json',out);self.assertEqual(out,self.verify(require_saved=True))
        out['actual_optimizer_updates_per_policy']['C']=95;r.write_json(self.directory/'completion.json',out)
        with self.assertRaisesRegex(RuntimeError,'Saved A2'):self.verify(require_saved=True)
    def test_old_identity_extra_policy_and_bad_training_order_rejected(self):
        original=r.stage_identity(self.cfg,self.c)
        with patch.object(r,'stage_identity',return_value=dict(original,source_world_id=original['world_id'])):
            with self.assertRaisesRegex(RuntimeError,'identity'):self.verify()
        extra=self.directory/'arms/E_P1';extra.mkdir()
        with self.assertRaisesRegex(RuntimeError,'Missing/extra'):self.verify()
        extra.rmdir();self.data['E_P0']['training']['created_utc']='2026-11-05T23:59:00+00:00'
        with self.assertRaisesRegex(RuntimeError,'chronology'):self.verify()

if __name__=='__main__':unittest.main()
