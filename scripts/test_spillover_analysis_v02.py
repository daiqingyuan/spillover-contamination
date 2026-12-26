"""Analytical artificial fixtures, never study model predictions."""
from copy import deepcopy
import unittest
import numpy as np
from aggregate_spillover_stress_v02 import score_three_periods,FAMILIES
from analyze_spillover_factorial_v02 import analyze,direction
import run_spillover_stress_v02 as rt

def fixture(active=True):
    z=np.tile([0,1],32).astype(np.int8);r=np.tile([1,0,0,1],16).astype(np.int8)
    masks={'E_original':z,'E_complement':1-z,'E_random':r};ev={k:np.zeros((64,128 if k.endswith('context') else 16),np.float32)
        for k in ['pre_context','pre_target','post_context','post_target','repeat_context','repeat_target']}
    ev.update(assigned_target=z,scale_lag7_fixed_pre_context=np.ones(64,np.float32));families=np.repeat(FAMILIES,16)
    worlds=[]
    for b in range(1,9):
        for g in (0,1):
            pred={m:np.full((3,64,16),3,np.float32) for m in ['C','F',*masks]}
            if active:
                for p,m in masks.items():
                    pred[p][0,m==1]=2.;pred[p][0,m==0]=3.-.2*g
                    pred[p][2,m==1]=2.4;pred[p][2,m==0]=3.-.1*g
            worlds.append(dict(base_world=f'base_{b:02d}',group_level=g,condition_scores=score_three_periods(pred,ev,masks,families)))
    return worlds,pred,ev,masks,families

class MathContracts(unittest.TestCase):
    def test_null_pressure_never_masquerades_as_success(self):
        worlds,*_=fixture(False);result=analyze(worlds)
        self.assertFalse(result['primary']['pressure_activated']);self.assertFalse(result['primary']['bounded_stress_advantage'])
        self.assertEqual(result['primary']['value'],0.)
    def test_known_cross_and_persistence_bias_not_cancelled_by_complement(self):
        worlds,*_=fixture();result=analyze(worlds);s=result['results']['overall']['mae']
        self.assertAlmostEqual(s['activation']['A_G'],.2,places=6);self.assertAlmostEqual(s['activation']['A_T'],.6,places=6)
        self.assertTrue(s['activation']['both_activated'])
        high=worlds[1]['condition_scores']['high']['overall']['mae']
        self.assertAlmostEqual(high['pairs']['complement']['audit_bias'],.7,places=6)
        self.assertAlmostEqual(high['pairs']['complement']['common_C_component'],0.)
        self.assertEqual(result['independent_base_worlds'],8);self.assertEqual(result['factorial_cells'],32)
    def test_pre_target_and_policy_reference_identical_across_time(self):
        worlds,*_=fixture()
        for w in worlds:
            for metric in ['scaled_mae','mae']:
                for p in ['E_original','E_complement','E_random']:
                    a=w['condition_scores']['low']['overall'][metric]['policies'][p]
                    b=w['condition_scores']['high']['overall'][metric]['policies'][p]
                    for key in ['own_pre_effect','cross_pre_effect']:self.assertEqual(a[key],b[key])
    def test_missing_duplicate_or_partial_base_world_rejected(self):
        worlds,*_=fixture()
        for bad in [worlds[:8],worlds[:-1],worlds[:-1]+[worlds[0]]]:
            with self.assertRaises(RuntimeError):analyze(bad)
    def test_all_three_periods_and_native_dtype_checked(self):
        _,pred,ev,masks,families=fixture()
        for bad in [pred['C'][:2],pred['C'].astype(np.float64),np.full((3,64,16),np.nan,np.float32)]:
            q=dict(pred,C=bad)
            with self.assertRaises(RuntimeError):score_three_periods(q,ev,masks,families)
    def test_strict_direction_including_subnormal_and_negative_zero(self):
        tiny=np.nextafter(0.,1.);self.assertEqual(direction(tiny),'higher_error');self.assertEqual(direction(-tiny),'lower_error')
        self.assertEqual(direction(-0.),'tie')
    def test_factor_contrasts_are_within_base(self):
        worlds,*_=fixture();r=analyze(worlds)
        for m in ['complement','random']:
            v=r['results']['overall']['mae']['paired_factor_contrasts'][m]
            self.assertEqual(len(v),8)
            for row in v:
                self.assertAlmostEqual(row['G'],(.04+.49-.36)/2,places=6)
                self.assertAlmostEqual(row['T'],(.36+.49-.04)/2,places=6)
                self.assertAlmostEqual(row['interaction'],.49-.04-.36,places=6)

if __name__=='__main__':unittest.main()
