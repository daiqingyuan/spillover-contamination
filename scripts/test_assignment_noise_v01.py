"""Small artificial finite populations verify the analytic formula exactly."""
import itertools
import math
import unittest
import numpy as np
import diagnose_assignment_noise_v01 as diagnostic


def enumerate_contrasts(x,n_target):
    x=np.asarray(x,dtype=float);values=[]
    for selected in itertools.combinations(range(len(x)),n_target):
        z=np.zeros(len(x),dtype=bool);z[list(selected)]=True
        values.append(x[z].mean()-x[~z].mean())
    return np.asarray(values)


class AnalyticAssignmentChecks(unittest.TestCase):
    def test_four_unit_balanced_exhaustive_moments(self):
        x=np.arange(4,dtype=float);all_contrasts=enumerate_contrasts(x,2)
        result=diagnostic.family_moments(x,np.zeros(4),[1,1,0,0],1.)
        self.assertAlmostEqual(all_contrasts.mean(),0)
        self.assertAlmostEqual(np.var(all_contrasts,ddof=0),result['variance_contribution'])
        self.assertAlmostEqual(result['variance_contribution'],5/3)

    def test_unbalanced_fixture_finite_population_formula(self):
        x=np.array([-2,1,4,5,9],dtype=float)
        result=diagnostic.family_moments(x,np.zeros(5),[1,1,0,0,0],1.)
        self.assertAlmostEqual(np.var(enumerate_contrasts(x,2)),result['variance_contribution'])

    def test_independent_blocks_weight_squared(self):
        a=np.array([0,1,2,3.]);b=np.array([-1,0,0,5.])
        da=enumerate_contrasts(a,2);db=enumerate_contrasts(b,2)
        joint=np.array([.25*x+.75*y for x in da for y in db])
        va=diagnostic.family_moments(a,np.zeros(4),[1,1,0,0],.25)['variance_contribution']
        vb=diagnostic.family_moments(b,np.zeros(4),[1,1,0,0],.75)['variance_contribution']
        self.assertAlmostEqual(np.var(joint),va+vb)

    def test_shift_and_scale_properties(self):
        a=np.array([1,4,2,8.]);b=np.array([2,0,-1,3.]);z=[1,0,1,0]
        r=diagnostic.family_moments(a,b,z,.25)
        shifted=diagnostic.family_moments(a+123,b+5,z,.25)
        scaled=diagnostic.family_moments(3*a,3*b,z,.25)
        self.assertAlmostEqual(r['variance_contribution'],shifted['variance_contribution'])
        self.assertAlmostEqual(9*r['variance_contribution'],scaled['variance_contribution'])
        self.assertAlmostEqual(3*r['observed_family_contrast'],scaled['observed_family_contrast'])

    def test_constant_gap_has_zero_variance(self):
        r=diagnostic.family_moments(np.arange(4.)+7,np.arange(4.),[1,1,0,0],.25)
        self.assertEqual(r['sample_var_x'],0)
        self.assertEqual(r['variance_contribution'],0)
        self.assertEqual(r['observed_family_contrast'],0)

    def test_pre_post_covariance_identity(self):
        r=diagnostic.family_moments([1,2,5,8],[2,1,7,4],[1,0,1,0],.25)
        self.assertAlmostEqual(r['sample_var_x'],r['sample_var_g_pre']+r['sample_var_g_post']-2*r['sample_cov_pre_post'])
        self.assertAlmostEqual(r['variance_contribution'],r['weighted_pre_variance_contribution']+r['weighted_post_variance_contribution']+r['weighted_negative_twice_covariance_contribution'])

    def test_invalid_input_rejected(self):
        for a,b,z in [([1,float('nan')],[1,2],[0,1]),([1,2],[1,2],[1,1]),([1,2],[1,2],[.5,1]),([1,2],[1],[0,1])]:
            with self.assertRaises(RuntimeError):diagnostic.family_moments(a,b,z,.25)


if __name__=='__main__':unittest.main()
