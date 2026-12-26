"""Analytic and isolation fixtures only, never evidence of scientific success."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import spillover_correction_observable_v01 as o
import aggregate_spillover_correction_v01 as r
import analyze_spillover_correction_v01 as a
from prepare_spillover_correction_v01 import assignments,validate_assignments

def fixture(global_shift=0.,direct=-.3,neighbor=-.2,interaction=-.1):
    masks=assignments(8123);masks['F']=np.zeros(64,dtype=np.int8)
    u=np.arange(64);constant=2+u/100;loss={}
    for name,z in masks.items():
        y=constant+direct*z+neighbor*z[u^1]+interaction*z*z[u^1]+global_shift*z.mean()
        loss[name]={'scaled_mae':np.stack([y,y+.1*z,y-.2*z]),'mae':np.stack([2*y,2*y+.2*z,2*y-.4*z])}
    candidate={'values':{metric:o.calculate_candidate({m:loss[m][metric] for m in o.ALLOWED},masks) for metric in o.METRICS}}
    return masks,loss,candidate

class Mathematics(unittest.TestCase):
    def test_local_only_correction_and_same_fixed_reference(self):
        masks,loss,c=fixture();s=r.score_reference(c,loss,masks)
        for f in ('all',)+o.FAMILIES:
            x=s['scores']['scaled_mae'][f]
            self.assertAlmostEqual(x['reference'],-.3)
            self.assertAlmostEqual(x['pre_only'],-.1)
            self.assertAlmostEqual(x['local00'],-.3)
            self.assertAlmostEqual(x['local00_bias'],0.)
            self.assertAlmostEqual(s['same_state_mapping']['scaled_mae'][f]['pre']['rms'],0.)
    def test_global_common_shift_defeats_same_state_check(self):
        m,l,c=fixture(.4);s=r.score_reference(c,l,m)['scores']['scaled_mae']['all']
        self.assertAlmostEqual(s['local00'],-.3);self.assertAlmostEqual(s['reference'],-.1)
        self.assertAlmostEqual(s['local00_bias'],-.2)
        self.assertAlmostEqual(r.score_reference(c,l,m)['same_state_mapping']['scaled_mae']['all']['pre']['rms'],0.)
    def test_null_direct_only_sign_and_temporal_identity(self):
        for direct,neighbor in [(0.,0.),(-.3,0.),(.3,.2)]:
            m,l,c=fixture(direct=direct,neighbor=neighbor,interaction=0)
            for metric in o.METRICS:
                x=r.score_reference(c,l,m)['scores'][metric]['all']
                self.assertAlmostEqual(x['local00'],x['reference'])
                for t in ('low_T','high_T'):self.assertAlmostEqual(x['original_did'][t]['bias'],-x['cross_pre']-x['original_did'][t]['Qpost'])
    def test_label_swap_invariance(self):
        m,l,c=fixture();mm=deepcopy(m);ll=deepcopy(l)
        mm['E_original'],mm['E_complement']=mm['E_complement'],mm['E_original']
        ll['E_original'],ll['E_complement']=ll['E_complement'],ll['E_original']
        cc={'values':{metric:o.calculate_candidate({p:ll[p][metric] for p in o.ALLOWED},mm) for metric in o.METRICS}}
        self.assertEqual(c,cc)
    def test_state_coverage_and_balances_reject_omissions(self):
        m=assignments(8123);validate_assignments(m)
        m['E_P3']=m['E_P2'].copy()
        with self.assertRaises(RuntimeError):validate_assignments(m)
        with self.assertRaises(RuntimeError):o.state_indices(m)
    def test_candidate_rejects_C_and_malformed_predictions(self):
        m,l,c=fixture();values={p:l[p]['mae'] for p in o.ALLOWED};values['C']=l['C']['mae']
        with self.assertRaises(RuntimeError):o.calculate_candidate(values,m)
        ev={p+'_target':np.zeros((64,16),dtype=np.float32) for p in o.PERIODS};ev['scale_lag7_fixed_pre_context']=np.full(64,2,dtype=np.float32)
        pred=np.ones((3,64,16),dtype=np.float32);loss=o.prediction_losses(pred,ev)
        np.testing.assert_array_equal(loss['scaled_mae'],np.full((3,64),.5))
        for bad in [pred.astype(float),pred[:2],pred*np.nan]:
            with self.assertRaises(RuntimeError):o.prediction_losses(bad,ev)
        ev['scale_lag7_fixed_pre_context'][0]=0
        with self.assertRaises(RuntimeError):o.prediction_losses(pred,ev)
    def test_distant_assignment_mismatch_is_detected(self):
        m,l,c=fixture();l['E_block']['scaled_mae'][0]+=0.03
        self.assertGreater(r.score_reference(c,l,m)['same_state_mapping']['scaled_mae']['all']['pre']['rms'],.005)
    def worlds(self,shift=0.):
        m,l,c=fixture(shift);scores=r.score_reference(c,l,m)
        return [dict(base_world=f'base_{b:02d}',group_level=g,**deepcopy(scores)) for b in range(1,5) for g in (0,1)]
    def test_gate_pass_local_fail_global_and_partial_rejected(self):
        self.assertTrue(a.evaluate_gate(self.worlds())['development_gate_passed'])
        self.assertFalse(a.evaluate_gate(self.worlds(.4))['development_gate_passed'])
        with self.assertRaises(RuntimeError):a.evaluate_gate(self.worlds()[:-1])
    def test_gate_zero_ties_raw_and_family_guard(self):
        w=self.worlds()
        for x in w:
            for metric in o.METRICS:
                for f in ('all',)+o.FAMILIES:x['scores'][metric][f].update(pre_only_bias=0.,local00_bias=0.)
        z=a.evaluate_gate(w);self.assertFalse(z['development_gate_passed'])
        self.assertIsNone(z['grid']['1']['scaled_mae']['all']['relative_rmse_reduction'])
        w=self.worlds();w[0]['scores']['scaled_mae']['ar1']['local00_bias']=1.
        self.assertFalse(a.evaluate_gate(w)['gate_checks']['no_scaled_family_worsening_over_ten_percent'])
        w=self.worlds()
        for x in w:x['scores']['mae']['all']['local00_bias']=1.
        self.assertFalse(a.evaluate_gate(w)['gate_checks']['high_G_raw_mae_rmse_improves'])

class CandidateFileIsolation(unittest.TestCase):
    def test_real_file_allowlist_seal_and_replay(self):
        # Synthetic predictions in a temporary directory. Trace actual np.load:
        # any C/F/block read is a hard test failure, even if no value is used.
        cfg=json.loads((o.ROOT/'protocol/spillover_correction_execution_v01_part1.json').read_text())
        actual_load=np.load
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve();folder=root/'spillover_correction_v01_part1_fixture';folder.mkdir()
            cp=root/'config.json';cp.write_text(json.dumps(cfg));completion_paths=[]
            # Link generated targets only; the candidate uses the same fixed input byte records.
            (root/'data').symlink_to(o.ROOT/'data',target_is_directory=True)
            # Avoid symlink input rejection by copying only the eight tiny metadata archives.
            (root/'data').unlink()
            import shutil
            for w in cfg['worlds']:
                data=root/w['dataset_dir'];data.mkdir(parents=True)
                for name in ['evaluation.npz','assignments.npz']:shutil.copyfile(o.ROOT/w['dataset_dir']/name,data/name)
                key=w['world_key'];dr=folder/key;dr.mkdir();prov={}
                for m in o.ALLOWED:
                    dest=dr/'evaluation'/m;dest.mkdir(parents=True)
                    np.savez(dest/'predictions.npz',median=np.zeros((3,64,16),dtype=np.float32))
                    prov[m]=dict(path=f'evaluation/{m}/predictions.npz',**o.record(dest/'predictions.npz'))
                o.write_new(dr/'completion.json',dict(status='passed',world_key=key,batch_run_id=folder.name,
                    effect_metrics_computed=False,new_policy_count=9,execution_config_sha256=o.record(cp)['sha256'],prediction_provenance=prov))
            opened=[]
            def traced(path,*args,**kwargs):
                p=Path(path);opened.append(str(p))
                if 'evaluation' in p.parts:self.assertIn(p.parent.name,o.ALLOWED)
                return actual_load(path,*args,**kwargs)
            with patch.object(o,'ROOT',root),patch.object(np,'load',side_effect=traced):
                seal=o.seal_candidates(folder,cp)
                self.assertEqual(len(opened),32);self.assertEqual(len(seal['candidates']),4)
                self.assertFalse(seal['C_or_F_prediction_access'])
                with self.assertRaisesRegex(RuntimeError,'replay'):o.seal_candidates(folder,cp)
            for k in cfg['world_order']:self.assertEqual(o.record(folder/k/'candidate.json'),seal['candidates'][k])

if __name__=='__main__':unittest.main()
