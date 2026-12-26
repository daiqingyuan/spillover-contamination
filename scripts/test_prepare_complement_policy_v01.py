import unittest
import numpy as np
from prepare_complement_policy_v01 import FAMILIES, assign_random, build_arm, exact_hits, replace_probes


class PolicyPreparationTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(17)
        self.c = r.normal(size=(192, 144)).astype(np.float32)
        self.z = np.tile([1]*8+[0]*8, 4).astype(np.int8)
        self.families = np.repeat(FAMILIES, 16)
        self.ev = dict(pre_context=self.c[128:, :128].copy(), pre_target=r.normal(100, 2, (64, 16)).astype(np.float32), post_target=r.normal(200, 2, (64, 16)).astype(np.float32))
        self.e = replace_probes(self.c, self.ev['pre_target'], self.z)
        self.batches = [dict(optimizer_step=k, round=k//24, fragment_ids=list(range(8*(k % 24), 8*(k % 24)+8)), group_ids=list(range(8))) for k in range(96)]

    def build(self, mask):
        return build_arm(self.c, self.e, self.ev, self.z, mask, self.families, self.batches, 'fixture')

    def test_complement_and_source_immutability(self):
        before = self.c.copy()
        train, schedule, audit = self.build(1-self.z)
        np.testing.assert_array_equal(self.c, before)
        self.assertEqual(audit['intended_canonical_pre_window_presentations'], 128)
        self.assertEqual(audit['actual_optimizer_updates'], 0)
        self.assertEqual(len(exact_hits(train, self.ev)), 32)
        self.assertEqual(len(schedule['batches']), 96)

    def test_seeded_random_balance_and_no_rejection(self):
        a = assign_random(2026110502, 1, self.families)
        np.testing.assert_array_equal(a, assign_random(2026110502, 1, self.families))
        for family in FAMILIES: self.assertEqual(int(a[self.families == family].sum()), 8)
        # A valid second policy equal to original is accepted, not redrawn.
        train, _, _ = self.build(self.z)
        np.testing.assert_array_equal(train, self.e)

    def test_scalar_equalities_do_not_change_label_dose(self):
        unit = 8
        self.ev['pre_target'][unit, 0] = self.c[128+unit, 128]
        _, _, audit = self.build(1-self.z)
        self.assertEqual(audit['replacement_label_positions'], 512)
        self.assertEqual(audit['actual_distinct_changed_scalar_values'], 511)
        self.assertEqual(audit['intended_canonical_pre_label_presentations'], 2048)

    def test_accidental_horizon_rejected(self):
        self.c[0, :16] = self.ev['post_target'][0]
        self.e = replace_probes(self.c, self.ev['pre_target'], self.z)
        with self.assertRaisesRegex(ValueError, 'Unintended'): self.build(1-self.z)

    def test_original_label_reconstruction_and_schedule(self):
        self.e[0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'Original E'): self.build(1-self.z)
        self.e = replace_probes(self.c, self.ev['pre_target'], self.z)
        self.batches[0]['fragment_ids'][0] = self.batches[0]['fragment_ids'][1]
        with self.assertRaisesRegex(ValueError, 'schedule'): self.build(1-self.z)

    def test_invalid_mask_and_nonfinite(self):
        with self.assertRaises(ValueError): self.build(np.zeros(64, dtype=np.int8))
        self.c[0, 0] = np.nan
        with self.assertRaises(ValueError): self.build(1-self.z)


if __name__ == '__main__': unittest.main()
