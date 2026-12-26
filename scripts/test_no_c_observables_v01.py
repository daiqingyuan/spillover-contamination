"""Small artificial fixtures; no study predictions, C input, or model execution."""
import unittest
import numpy as np
from diagnose_no_c_observables_v01 import FAMILIES, observed_record


class ObservableDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.family = np.repeat(FAMILIES, 16)
        self.z = np.tile(np.repeat([1, 0], 8), 4)

    def record(self, x):
        return observed_record(x, np.zeros(64), self.z, self.family)

    def test_closed_form_deletion_and_decomposition(self):
        x = (np.arange(64, dtype=float)**2)/100
        r = self.record(x)
        for j in range(64):
            ids = (self.family == self.family[j]) & (self.z == self.z[j])
            group_mean = x[ids].mean()
            change = (group_mean-x[j])/28 if self.z[j] else (x[j]-group_mean)/28
            self.assertAlmostEqual(r['loo']['values'][j], r['theta_E']+change, places=12)
        self.assertAlmostEqual(r['dispersion_squared'], r['within_group_component']+r['between_group_component'], places=12)

    def test_pure_group_signal_is_not_noise(self):
        r = self.record(2*self.z.astype(float))
        self.assertEqual(r['theta_E'], 2.)
        self.assertEqual(r['within_group_component'], 0.)
        self.assertAlmostEqual(r['between_group_share'], 1.)
        self.assertGreater(r['dispersion_score'], 0.)
        self.assertEqual(r['loo']['max_absolute_change'], 0.)

    def test_constant_and_zero_cases(self):
        r = self.record(np.ones(64)*3)
        self.assertEqual(r['dispersion_score'], 0.)
        self.assertIsNone(r['between_group_share'])
        self.assertEqual(r['zero_crossing_budget'], 0.)
        self.assertTrue(r['loo']['full_theta_is_zero'])
        self.assertEqual(r['loo']['exact_zero_count'], 64)
        self.assertEqual(r['loo']['strict_sign_flip_count'], 0)

    def test_sign_fragility_without_label_changes(self):
        x = np.zeros(64)
        x[0] = 8.
        x[8:16] = .5
        r = self.record(x)
        self.assertAlmostEqual(r['theta_E'], .125)
        self.assertEqual(r['loo']['strict_sign_flip_count'], 1)
        self.assertLess(r['loo']['values'][0], 0.)

    def test_shift_scale_and_unit_order(self):
        x = np.sin(np.arange(64))
        a = self.record(x)
        b = self.record(3*x+10)
        self.assertAlmostEqual(b['theta_E'], 3*a['theta_E'])
        self.assertAlmostEqual(b['dispersion_squared'], 9*a['dispersion_squared'])
        self.assertAlmostEqual(b['loo']['max_absolute_change'], 3*a['loo']['max_absolute_change'])
        order = np.arange(63, -1, -1)
        c = observed_record(x[order], np.zeros(64), self.z[order], self.family[order])
        self.assertAlmostEqual(c['theta_E'], a['theta_E'])
        np.testing.assert_allclose(np.array(c['loo']['values'])[order], a['loo']['values'], atol=1e-14)

    def test_invalid_inputs(self):
        for bad in [np.full(64, np.nan), np.zeros(63)]:
            with self.assertRaises(ValueError): self.record(bad)
        wrong_z = self.z.copy(); wrong_z[0] = 0
        with self.assertRaises(ValueError): observed_record(np.zeros(64), np.zeros(64), wrong_z, self.family)


if __name__ == '__main__':
    unittest.main()
