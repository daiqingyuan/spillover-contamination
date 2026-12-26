"""Artificial fixtures only: no research predictions or model execution."""
import inspect
import json
import unittest

import numpy as np

from complement_policy_scoring_v01 import FAMILIES, native_loss_metrics, observable_pair, reference_pair


class ComplementPolicyScoringTests(unittest.TestCase):
    def setUp(self):
        self.families = np.repeat(FAMILIES, 16)
        self.z = np.tile(np.r_[np.ones(8, dtype=np.int8), np.zeros(8, dtype=np.int8)], 4)
        self.s = 1-self.z
        self.r = np.tile(np.array([1, 0]*8, dtype=np.int8), 4)
        self.f = np.ones((2, 64), dtype=np.float64)
        self.c = self.f.copy()

    def cells(self, values):
        zp, sp, zq, sq = values
        return np.array([np.where(self.z, zp, sp), np.where(self.z, zq, sq)], dtype=np.float64)

    def evaluate(self, ez, second, mask=None, c=None, f=None):
        return reference_pair(ez, second, self.f if f is None else f, self.c if c is None else c,
                              self.z, self.s if mask is None else mask, self.families)

    def test_native_float64_arithmetic_precedes_subtraction(self):
        prediction = np.full((2, 64, 16), 1e8, dtype=np.float32)
        target = np.ones_like(prediction)
        scale = np.full(64, 3., dtype=np.float32)
        result = native_loss_metrics(prediction, target, scale)
        np.testing.assert_array_equal(result['mae'], np.full((2, 64), 99999999., dtype=np.float64))
        np.testing.assert_array_equal(result['scaled_mae'], result['mae']/3)
        self.assertEqual(result['scaled_mae'].dtype, np.float64)

    def test_native_dtype_shape_scale_and_missing_guards(self):
        p = np.zeros((2, 64, 16), dtype=np.float32)
        s = np.ones(64, dtype=np.float32)
        for prediction, target, scale in [(None, p, s), (p.astype(np.float64), p, s),
                                           (p, p.astype(np.float64), s), (p, p, s.astype(np.float64)),
                                           (p[:, :63], p, s), (p, p, s[:63]),
                                           (p, p, np.zeros(64, dtype=np.float32)),
                                           (p, p, np.full(64, np.nan, dtype=np.float32)),
                                           (np.full_like(p, np.inf), p, s)]:
            with self.subTest(shapes=(np.shape(prediction), np.shape(target), np.shape(scale))):
                with self.assertRaises(ValueError): native_loss_metrics(prediction, target, scale)

    def test_ideal_no_cross_or_post_effects(self):
        result = self.evaluate(self.cells([.9, 1, 1, 1]), self.cells([1, .8, 1, 1]))
        self.assertAlmostEqual(result['pair']['audit_estimate'], -.15)
        self.assertAlmostEqual(result['pair']['own_exposed_policy_average_effect'], -.15)
        self.assertAlmostEqual(result['pair']['audit_bias'], 0.)
        self.assertEqual(result['pair']['common_C_component'], 0.)
        self.assertAlmostEqual(result['observable']['complement_kappa_pre'], -.15)
        self.assertEqual(result['observable']['complement_kappa_post'], 0.)

    def test_nonzero_background_cancels_with_correct_orientation(self):
        c = self.cells([1.2, 1, 1, 1])
        result = self.evaluate(self.cells([1.1, 1, 1, 1]), self.cells([1.2, .9, 1, 1]), c=c)
        self.assertAlmostEqual(result['policies']['original']['theta_C'], .2)
        self.assertAlmostEqual(result['policies']['second']['theta_C'], -.2)
        self.assertAlmostEqual(result['policies']['original']['audit'], .1)
        self.assertAlmostEqual(result['pair']['audit_estimate'], -.1)
        self.assertAlmostEqual(result['pair']['audit_bias'], 0.)

    def test_F_changes_each_audit_but_cancels_in_complement_pair(self):
        ez = self.cells([.9, 1, 1, 1]); es = self.cells([1, .8, 1, 1])
        a = self.evaluate(ez, es)
        b = self.evaluate(ez, es, f=self.cells([3, .7, .5, 2]))
        self.assertNotEqual(a['policies']['original']['audit'], b['policies']['original']['audit'])
        self.assertAlmostEqual(a['pair']['audit_estimate'], b['pair']['audit_estimate'])
        self.assertAlmostEqual(b['observable']['complement_identity_residual'], 0.)

    def test_C_changes_reference_not_observable_result(self):
        self.assertNotIn('loss_C', inspect.signature(observable_pair).parameters)
        ez = self.cells([.9, 1, 1, 1]); es = self.cells([1, .8, 1, 1])
        a = self.evaluate(ez, es)
        b = self.evaluate(ez, es, c=self.cells([.5, .6, 1, 1]))
        self.assertEqual(a['observable'], b['observable'])
        self.assertNotEqual(a['pair']['own_exposed_policy_average_effect'], b['pair']['own_exposed_policy_average_effect'])
        self.assertNotEqual(a['pair']['audit_bias'], b['pair']['audit_bias'])

    def test_independent_balanced_mask_does_not_force_C_cancellation(self):
        c = self.cells([2, 1, 1, 1])
        ez = c.copy(); ez[0, self.z.astype(bool)] -= .2
        er = c.copy(); er[0, self.r.astype(bool)] -= .1
        result = self.evaluate(ez, er, mask=self.r, c=c)
        self.assertFalse(result['observable']['masks_are_complements'])
        self.assertAlmostEqual(result['pair']['common_C_component'], .5)
        self.assertAlmostEqual(result['pair']['audit_bias'], .5)
        self.assertIsNone(result['pair']['complement_C_cancellation_residual'])
        self.assertIsNone(result['observable']['complement_reduced_form'])
        self.assertEqual(set(result['observable']['overlap_by_family'].values()), {4})

    def test_identical_alternative_mask_is_retained_not_resampled(self):
        ez = self.cells([.9, 1, 1, 1])
        result = self.evaluate(ez, ez, mask=self.z)
        self.assertTrue(result['observable']['masks_are_equal'])
        self.assertFalse(result['observable']['masks_are_complements'])
        self.assertAlmostEqual(result['pair']['audit_estimate'], result['policies']['original']['audit'])

    def test_common_gain_is_invisible_to_oriented_pair(self):
        ez = self.cells([.9, .9, 1, 1])
        result = self.evaluate(ez, ez)
        self.assertAlmostEqual(result['pair']['audit_estimate'], 0.)
        self.assertAlmostEqual(result['pair']['own_exposed_policy_average_effect'], -.1)
        self.assertAlmostEqual(result['pair']['cross_pre_policy_average_effect'], -.1)
        self.assertAlmostEqual(result['pair']['audit_bias'], .1)
        self.assertAlmostEqual(result['pair']['all_unit_pre_policy_average_effect_vs_C'], -.1)

    def test_cross_spillover_can_reverse_pair_sign_and_worsen_original(self):
        result = self.evaluate(self.cells([.9, 1, 1, 1]), self.cells([.6, .9, 1, 1]))
        self.assertAlmostEqual(result['policies']['original']['audit_minus_own_pre_effect'], 0.)
        self.assertAlmostEqual(result['pair']['audit_estimate'], .1)
        self.assertAlmostEqual(result['pair']['own_exposed_policy_average_effect'], -.1)
        self.assertAlmostEqual(result['pair']['audit_bias'], .2)
        self.assertAlmostEqual(result['pair']['mean_r'], .2)

    def test_post_effect_remains_after_C_cancellation(self):
        result = self.evaluate(self.cells([.9, 1, .7, 1]), self.cells([1, .9, 1, .7]))
        self.assertAlmostEqual(result['pair']['common_C_component'], 0.)
        self.assertAlmostEqual(result['pair']['directed_post_effect'], -.3)
        self.assertAlmostEqual(result['pair']['audit_estimate'], .2)
        self.assertAlmostEqual(result['pair']['audit_bias'], .3)

    def test_Jensen_reduction_is_identity_not_accuracy_guarantee(self):
        result = self.evaluate(self.cells([.9, 1, 1, 1]), self.cells([.6, .9, 1, 1]))
        j = result['averaging_identity_not_performance_evidence']
        self.assertAlmostEqual(j['mean_squared_policy_bias'], .08)
        self.assertAlmostEqual(j['squared_pair_bias'], .04)
        self.assertAlmostEqual(j['jensen_gap'], j['quarter_squared_bias_difference'])
        self.assertGreater(j['squared_pair_bias'], result['policies']['original']['audit_minus_own_pre_effect']**2)

    def test_different_second_policy_produces_different_finite_pair_target(self):
        ez = self.cells([.9, 1, 1, 1])
        es = self.cells([1, .8, 1, 1])
        er = self.c.copy(); er[0, self.r.astype(bool)] -= .4
        comp = self.evaluate(ez, es)
        random = self.evaluate(ez, er, mask=self.r)
        self.assertAlmostEqual(comp['pair']['own_exposed_policy_average_effect'], -.15)
        self.assertAlmostEqual(random['pair']['own_exposed_policy_average_effect'], -.25)
        self.assertEqual(comp['reference_estimand'], 'own_exposed_policy_average_effect')

    def test_unit_order_and_family_weights(self):
        ez = self.f.copy(); es = self.f.copy()
        for j, family in enumerate(FAMILIES):
            ids = self.families == family
            ez[0, ids & self.z.astype(bool)] -= .1*(j+1)
            es[0, ids & self.s.astype(bool)] -= .05*(j+1)
        expected = -.075*np.mean([1, 2, 3, 4])
        a = self.evaluate(ez, es)
        self.assertAlmostEqual(a['pair']['audit_estimate'], expected)
        order = np.arange(63, -1, -1)
        b = reference_pair(ez[:, order], es[:, order], self.f[:, order], self.c[:, order],
                           self.z[order], self.s[order], self.families[order])
        self.assertEqual(a, b)

    def test_invalid_losses_assignments_and_missing_results_are_refused(self):
        invalid_losses = [None, self.f.astype(np.float32), self.f[:, :63],
                          np.full_like(self.f, np.nan), np.full_like(self.f, -1.)]
        for loss in invalid_losses:
            with self.assertRaises(ValueError): observable_pair(loss, self.f, self.f, self.z, self.s, self.families)
        for missing_index in range(4):
            args = [self.f, self.f, self.f, self.c, self.z, self.s, self.families]
            args[missing_index] = None
            with self.assertRaises(ValueError): reference_pair(*args)
        bad_mask = self.z.copy(); bad_mask[0] = 0
        nonbinary = self.z.copy(); nonbinary[0] = 2
        for mask in [None, self.z[:63], self.z.astype(np.float64), bad_mask, nonbinary]:
            with self.assertRaises(ValueError): observable_pair(self.f, self.f, self.f, self.z, mask, self.families)
        bad_family = self.families.copy(); bad_family[0] = 'weekly'
        with self.assertRaises(ValueError): observable_pair(self.f, self.f, self.f, self.z, self.s, bad_family)

    def test_records_are_finite_JSON_without_model_or_C_fallback(self):
        result = self.evaluate(self.cells([.9, 1, 1, 1]), self.cells([1, .8, 1, 1]))
        encoded = json.dumps(result, allow_nan=False)
        self.assertEqual(json.loads(encoded), result)
        self.assertFalse(result['observable']['C_used'])
        self.assertEqual(result['observable']['prediction_policy_count'], 2)


if __name__ == '__main__':
    unittest.main()
