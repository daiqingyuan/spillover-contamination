"""Adversarial offline tests; artificial controls are not trained-model results."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from prepare_controlled_exposure import build,verify,array_hash
from controlled_exposure_scoring import CELLS,decomposition,score_predictions

ROOT=Path(__file__).resolve().parents[1]


def cells():
    return {a:{k:2. for k in CELLS} for a in ['C','E','F']}


class ScoringTests(unittest.TestCase):
    def test_no_intervention_can_have_nonzero_audit_under_drift(self):
        x=cells();x['C']['target_post']=x['E']['target_post']=4.
        r=decomposition(x)
        self.assertEqual(r['target_pre_policy_effect'],0.)
        self.assertEqual(r['theta_E'],-2.)
        self.assertEqual(r['audit_minus_target_pre_effect'],-2.)

    def test_persistent_benefit_can_cancel_in_audit(self):
        x=cells();x['E']['target_pre']=x['E']['target_post']=1.5
        r=decomposition(x)
        self.assertEqual(r['target_pre_policy_effect'],-.5)
        self.assertEqual(r['theta_E'],0.)
        self.assertEqual(r['audit_minus_target_pre_effect'],.5)

    def test_sentinel_spillover_attenuates_audit(self):
        x=cells();x['E']['target_pre']=1.4;x['E']['sentinel_pre']=1.6
        r=decomposition(x)
        self.assertAlmostEqual(r['target_pre_policy_effect'],-.6)
        self.assertAlmostEqual(r['theta_E'],-.2)
        self.assertAlmostEqual(r['deviation_components']['sentinel_pre'],.4)
        self.assertAlmostEqual(r['deviation_identity_residual'],0.)

    def test_artificial_lookup_positive_control(self):
        ev=dict(pre_target=np.zeros((4,16)),post_target=np.zeros((4,16)),
                assigned_target=np.array([0,1,0,1]),scale_lag7_fixed_pre_context=np.array([1.,2.,1.,2.]))
        pred={a:np.ones((2,4,16)) for a in ['C','E','F']}
        pred['E'][0,ev['assigned_target']==1]=ev['pre_target'][ev['assigned_target']==1]
        r=decomposition(score_predictions(pred,ev)['cell_losses'])
        self.assertEqual(r['target_pre_policy_effect'],-.5)
        self.assertEqual(r['theta_E'],-.5)
        self.assertEqual(r['contrast_identity_residual'],0.)
        ev['scale_lag7_fixed_pre_context'][0]=0.
        with self.assertRaises(ValueError):score_predictions(pred,ev)


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=json.loads((ROOT/'protocol/controlled_exposure_config_v0.1.json').read_text())

    def test_actual_planned_values_and_reproducibility(self):
        a,ma=build(self.config);b,mb=build(self.config)
        self.assertTrue(np.array_equal(a['train_C'],b['train_C']))
        self.assertTrue(np.array_equal(a['train_E'],b['train_E']))
        self.assertEqual(ma,mb)
        self.assertEqual(verify(self.config,a,ma)['actual_optimizer_steps'],0)

    def test_label_leak_into_control_is_rejected(self):
        data,meta=build(self.config);n=len(meta['units']);h=self.config['prediction_length']
        data['train_C'][2*n,-h:]=data['evaluation']['pre_target'][0]
        # Even if a malicious edit refreshed the schedule hashes, the full-window
        # equality scan or between-arm comparison must reject unintended exposure.
        with self.assertRaises(AssertionError):verify(self.config,data,meta)

    def test_shared_post_window_leak_is_rejected_even_with_fresh_hashes(self):
        data,meta=build(self.config);h=self.config['prediction_length']
        for arm in ['C','E']:
            data['train_'+arm][0,:h]=data['evaluation']['post_target'][0]
        for b in meta['batches']:
            for arm in ['C','E']:
                b[arm+'_target_hash']=array_hash(data['train_'+arm][b['fragment_ids']])
        with self.assertRaisesRegex(AssertionError,'Control contains an exact evaluation horizon'):
            verify(self.config,data,meta)

    def test_aligned_post_drift_does_not_change_training(self):
        a,ma=build(self.config)
        cfg=copy.deepcopy(self.config);cfg['scenario']='selection_aligned_drift'
        b,mb=build(cfg)
        self.assertTrue(np.array_equal(a['train_C'],b['train_C']))
        self.assertTrue(np.array_equal(a['train_E'],b['train_E']))
        self.assertTrue(np.array_equal(a['evaluation']['pre_target'],b['evaluation']['pre_target']))
        z=a['evaluation']['assigned_target'].astype(bool)
        self.assertTrue(np.array_equal(a['evaluation']['post_target'][~z],b['evaluation']['post_target'][~z]))
        self.assertFalse(np.array_equal(a['evaluation']['post_target'][z],b['evaluation']['post_target'][z]))
        verify(cfg,b,mb)


if __name__=='__main__':unittest.main()
