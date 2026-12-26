"""Artificial repeat arrays and temporary evidence test A1 comparisons only."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone,timedelta
import json,tempfile,unittest
from unittest.mock import patch
import numpy as np
import aggregate_correction_a1_v01 as a
import correction_a1_scoring_v01 as s
import run_correction_a1_v01 as r

def artificial_panel():
    pred={label:{m:np.ones((3,64,16),dtype=np.float32) for m in s.MODELS} for label in s.REPLICATES}
    hashes={label:{m:'a'*64 for m in s.MODELS} for label in s.REPLICATES}
    return pred,np.zeros((3,64,16),dtype=np.float32),np.ones(64,dtype=np.float32),hashes

def both_groups(pred=None):
    p,y,scale,h=artificial_panel()
    if pred is not None:p=pred
    return s.compare_panel(p,y,scale,h,0)+s.compare_panel(p,y,scale,h,1)

class RepeatMathematics(unittest.TestCase):
    def test_exact_repetition_zero_and_full_denominators(self):
        rows=both_groups();out=s.summarize(rows)
        self.assertEqual(len(rows),1260);self.assertEqual(out['primary_engineering_rows'],180)
        self.assertTrue(out['engineering_gate_passed']);self.assertEqual(out['maximum_primary_loss_rms'],0.)
        self.assertTrue(all(r['bitwise_prediction_equal'] and r['model_state_sha256_equal'] for r in rows))
    def test_loss_kink_cannot_hide_prediction_differences(self):
        p,y,scale,h=artificial_panel()
        for m in s.MODELS:p['A'][m]*=-1
        rows=s.compare_panel(p,y,scale,h,0)+s.compare_panel(p,y,scale,h,1)
        self.assertTrue(s.summarize(rows)['engineering_gate_passed'])
        selected=next(x for x in rows if x['left']=='original' and x['right']=='A' and x['model']=='C' and x['scope']=='all')
        self.assertEqual(selected['loss_difference_rms'],0.);self.assertEqual(selected['prediction_rms'],2.)
        self.assertFalse(selected['bitwise_prediction_equal'])
    def test_gate_threshold_inclusive_and_excludes_F(self):
        rows=both_groups();p=next(r for r in rows if r['primary_engineering_gate'])
        p['loss_difference_rms']=s.THRESHOLD;p['engineering_tolerance_passed']=True
        self.assertTrue(s.summarize(rows)['engineering_gate_passed'])
        p['loss_difference_rms']=float(np.nextafter(s.THRESHOLD,np.inf));p['engineering_tolerance_passed']=False
        self.assertFalse(s.summarize(rows)['engineering_gate_passed'])
        pred,_,_,_=artificial_panel();pred['A']['F']+=100
        self.assertTrue(s.summarize(both_groups(pred))['engineering_gate_passed'])
    def test_all_pairs_and_every_family_are_conjunctive(self):
        p,y,scale,h=artificial_panel();p['A']['E_P0'][:,16:32,:]+=.003
        rows=s.compare_panel(p,y,scale,h,0)+s.compare_panel(p,y,scale,h,1);out=s.summarize(rows)
        self.assertFalse(out['engineering_gate_passed'])
        weekly=[x for x in out['engineering_gate_failures'] if x['scope']=='weekly']
        self.assertTrue(any(x['left']=='A' and x['right']=='B' for x in weekly))
        self.assertFalse(any(x['left']=='original' and x['right']=='B' for x in out['engineering_gate_failures']))
    def test_loss_uses_float64_and_fixed_pre_scale(self):
        p,y,scale,h=artificial_panel();p['A']['C']+=.004;scale[:16]=4.
        rows=s.compare_panel(p,y,scale,h,0)
        raw=next(x for x in rows if x['model']=='C' and x['left']=='original' and x['right']=='A' and x['period']=='pre' and x['metric']=='mae' and x['scope']=='ar1')
        scaled=next(x for x in rows if x['model']=='C' and x['left']=='original' and x['right']=='A' and x['period']=='pre' and x['metric']=='scaled_mae' and x['scope']=='ar1')
        self.assertAlmostEqual(raw['loss_difference_rms']/4,scaled['loss_difference_rms'],places=15)
        self.assertEqual(raw['native_prediction_rms'],scaled['native_prediction_rms'])
    def test_bitwise_comparison_detects_signed_zero(self):
        p,y,scale,h=artificial_panel()
        for label in s.REPLICATES:
            for m in s.MODELS:p[label][m].fill(0.)
        p['A']['C'].fill(-0.)
        rows=s.compare_panel(p,y,scale,h,0)
        one=next(x for x in rows if x['model']=='C' and x['left']=='original' and x['right']=='A')
        self.assertEqual(one['prediction_rms'],0.);self.assertFalse(one['bitwise_prediction_equal'])
    def test_missing_replicate_policy_shape_dtype_nan_and_scale_rejected(self):
        p,y,scale,h=artificial_panel()
        bad=deepcopy(p);del bad['B']
        with self.assertRaises(RuntimeError):s.compare_panel(bad,y,scale,h,0)
        bad=deepcopy(p);del bad['A']['C']
        with self.assertRaises(RuntimeError):s.compare_panel(bad,y,scale,h,0)
        for replacement in [p['A']['C'][:2],p['A']['C'].astype(float),p['A']['C']*np.nan]:
            bad=deepcopy(p);bad['A']['C']=replacement
            with self.assertRaises(RuntimeError):s.compare_panel(bad,y,scale,h,0)
        scale[0]=0
        with self.assertRaises(RuntimeError):s.compare_panel(p,y,scale,h,0)
    def test_missing_duplicate_rows_and_relabelled_gate_rejected(self):
        rows=both_groups()
        with self.assertRaises(RuntimeError):s.summarize(rows[:-1])
        bad=deepcopy(rows);bad[-1]=bad[0]
        with self.assertRaises(RuntimeError):s.summarize(bad)
        bad=deepcopy(rows);bad[0]['primary_engineering_gate']=not bad[0]['primary_engineering_gate']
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
        self.folder=Path(self.temp.name).resolve()/'correction_a1_v01_artificial';self.folder.mkdir()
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
            self.assertEqual(len(self.events),4);self.events.append('reference');return real(*args)
        with patch.object(a,'verify_world',side_effect=self.completion),patch.object(a,'load_reference',side_effect=load):return a.aggregate(self.folder,self.config_path)
    def test_all_completions_before_reference_and_gate_failure_still_complete(self):
        value=self.aggregate()
        self.assertEqual(value['status'],'passed');self.assertFalse(value['engineering_gate_passed'])
        self.assertTrue(value['comparison_metrics_computed']);self.assertFalse(value['effect_metrics_computed'])
        self.assertEqual(value['new_policy_count'],24);self.assertEqual(value['actual_total_optimizer_updates'],2304)
        self.assertEqual(value['actual_total_evaluation_forwards'],672);self.assertEqual(len(value['comparison_rows']),1260)
        self.assertEqual(value['new_independent_base_worlds'],0);self.assertFalse(value['A2_auto_started'])
        self.assertTrue(all(v['comparison_rows_referencing_cell']==420 for v in value['worlds']))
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
        bad=deepcopy(self.config);bad['comparison_gate']['threshold']=.005
        with patch.object(r,'validate_execution_config',return_value=bad):
            with self.assertRaisesRegex(RuntimeError,'semantics'):a.aggregate(self.folder,self.config_path)

class UnscoredCompletion(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name).resolve()/'correction_a1_v01_artificial';self.folder.mkdir()
        self.cfg=r.ROOT/r.CONFIG;self.key='repeat_A_G0';self.c=r.load_world_config(self.cfg,self.key)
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
        self.assertTrue(out['scoring_deferred_until_all_a1_cells_validated'])
        r.write_json(self.directory/'completion.json',out);self.assertEqual(out,self.verify(require_saved=True))
        out['actual_optimizer_updates_per_policy']['C']=95;r.write_json(self.directory/'completion.json',out)
        with self.assertRaisesRegex(RuntimeError,'Saved A1'):self.verify(require_saved=True)
    def test_old_identity_extra_policy_and_bad_training_order_rejected(self):
        original=r.stage_identity(self.cfg,self.c)
        with patch.object(r,'stage_identity',return_value=dict(original,source_world_id=original['world_id'])):
            with self.assertRaisesRegex(RuntimeError,'identity'):self.verify()
        extra=self.directory/'arms/E_P1';extra.mkdir()
        with self.assertRaisesRegex(RuntimeError,'Missing/extra'):self.verify()
        extra.rmdir();self.data['E_P0']['training']['created_utc']='2026-11-05T23:59:00+00:00'
        with self.assertRaisesRegex(RuntimeError,'chronology'):self.verify()

if __name__=='__main__':unittest.main()
