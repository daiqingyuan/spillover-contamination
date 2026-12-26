"""Independent scalar and analytical fixtures for the B scorer.

Synthetic arrays only; no model, runner, generator, historical predictions,
or B outcome arrays are imported or read. Expected arithmetic uses scalar
own/twin selection and math.fsum rather than the scorer's vectorization.
"""
from copy import deepcopy
import math
import unittest

import numpy as np

import correction_b_scoring_v01 as subject

POLICIES = tuple(f'P_{panel}{index}' for panel in ('A', 'B') for index in range(4))
MODELS = ('F',) + POLICIES
PERIODS = ('pre', 'post', 'repeat')
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
FIELDS = ('left_loss_mean', 'right_loss_mean', 'loss_difference_mean',
          'loss_difference_rms', 'loss_difference_max_abs', 'prediction_rms',
          'prediction_max_abs', 'native_prediction_rms', 'native_prediction_max_abs')


def masks_fixture():
    output = {}
    for panel in ('A', 'B'):
        phases = ([0, 0, 1, 1, 2, 2, 3, 3] if panel == 'A'
                  else [0, 1, 2, 3, 0, 1, 2, 3])
        cycle = [0, 1, 2, 3] if panel == 'A' else [2, 0, 3, 1]
        for policy in range(4):
            mask = []
            for family in range(4):
                for phase in phases:
                    code = cycle[(phase + policy + family) % 4]
                    mask.extend((code // 2, code % 2))
            output[f'P_{panel}{policy}'] = np.array(mask, dtype=np.int8)
    return output


def policy_for(masks, panel, unit, state):
    own, twin = divmod(state, 2)
    found = []
    for policy in POLICIES:
        if (policy.startswith('P_' + panel) and int(masks[policy][unit]) == own
                and int(masks[policy][unit ^ 1]) == twin):
            found.append(policy)
    if len(found) != 1:
        raise AssertionError('Fixture has no unique conditional policy')
    return found[0]


def scalar_statistics(entries):
    """Each entry is (left horizon, right horizon, target horizon, fixed scale)."""
    left_losses, right_losses, changes, native, normalized = [], [], [], [], []
    for left, right, target, denominator in entries:
        left_loss = math.fsum(abs(float(left[h]) - float(target[h])) for h in range(16)) / 16
        right_loss = math.fsum(abs(float(right[h]) - float(target[h])) for h in range(16)) / 16
        left_losses.append(left_loss / denominator)
        right_losses.append(right_loss / denominator)
        changes.append((right_loss - left_loss) / denominator)
        for horizon in range(16):
            change = float(right[horizon]) - float(left[horizon])
            native.append(change)
            normalized.append(change / denominator)
    average = lambda values: math.fsum(values) / len(values)
    rms = lambda values: math.sqrt(average([value * value for value in values]))
    return dict(left_loss_mean=average(left_losses), right_loss_mean=average(right_losses),
        loss_difference_mean=average(changes), loss_difference_rms=rms(changes),
        loss_difference_max_abs=max(abs(value) for value in changes),
        prediction_rms=rms(normalized), prediction_max_abs=max(abs(value) for value in normalized),
        native_prediction_rms=rms(native), native_prediction_max_abs=max(abs(value) for value in native))


def selected_units(scope):
    if scope == 'all':
        return list(range(64))
    family = FAMILIES.index(scope)
    return list(range(16 * family, 16 * family + 16))


class IndependentBScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.masks = masks_fixture()
        generator = np.random.default_rng(923071)
        cls.targets = generator.normal(size=(3, 64, 16)).astype(np.float32)
        cls.scale = np.array([2. ** (unit % 4 - 1) for unit in range(64)], dtype=np.float32)
        cls.blocks = {}
        for seed in ('s01', 's02', 's03'):
            for group in (0, 1):
                for repeat in ('R1', 'R2'):
                    cls.blocks[(seed, group, repeat)] = {
                        model: generator.normal(size=(3, 64, 16)).astype(np.float32)
                        for model in MODELS}
        cls.first_states = {model: '1' * 64 for model in MODELS}
        cls.second_states = {model: ('1' if model == 'F' else '2') * 64 for model in MODELS}
        cls.repeat_rows = []
        cls.identity_rows = []
        for seed in ('s01', 's02', 's03'):
            for group in (0, 1):
                cls.repeat_rows.extend(subject.repeat_comparisons(
                    cls.blocks[(seed, group, 'R1')], cls.blocks[(seed, group, 'R2')],
                    cls.first_states, cls.second_states, cls.targets, cls.scale, seed, group))
                for repeat in ('R1', 'R2'):
                    cls.identity_rows.extend(subject.identity_comparisons(
                        cls.blocks[(seed, group, repeat)], cls.targets, cls.scale,
                        cls.masks, seed, group, repeat))

    def assert_scalar_fields(self, actual, expected):
        for field in FIELDS:
            self.assertTrue(math.isclose(actual[field], expected[field], rel_tol=2e-14, abs_tol=2e-14),
                            (field, actual[field], expected[field]))

    def test_every_repeat_row_matches_independent_scalar_formula(self):
        self.assertEqual(len(self.repeat_rows), 1620)
        self.assertEqual(sum(row['primary_repeat_diagnostic'] for row in self.repeat_rows), 240)
        for row in self.repeat_rows:
            period = PERIODS.index(row['period'])
            units = selected_units(row['scope'])
            left = self.blocks[(row['seed_id'], row['G'], 'R1')][row['model']]
            right = self.blocks[(row['seed_id'], row['G'], 'R2')][row['model']]
            entries = [(left[period, unit], right[period, unit], self.targets[period, unit],
                        float(self.scale[unit]) if row['metric'] == 'scaled_mae' else 1.) for unit in units]
            self.assert_scalar_fields(row, scalar_statistics(entries))
            self.assertEqual(row['entry_count'], len(units))

    def test_every_identity_row_matches_scalar_own_twin_matching(self):
        self.assertEqual(len(self.identity_rows), 1800)
        self.assertEqual(sum(row['primary_identity_diagnostic'] for row in self.identity_rows), 300)
        for row in self.identity_rows:
            period = PERIODS.index(row['period'])
            predictions = self.blocks[(row['seed_id'], row['G'], row['repeat_id'])]
            states = range(4) if row['local_state'] == 'all_states' else [int(row['local_state'], 2)]
            units = selected_units(row['scope'])
            entries = []
            for unit in units:
                for state in states:
                    left = policy_for(self.masks, 'A', unit, state)
                    right = policy_for(self.masks, 'B', unit, state)
                    denominator = float(self.scale[unit]) if row['metric'] == 'scaled_mae' else 1.
                    entries.append((predictions[left][period, unit], predictions[right][period, unit],
                                    self.targets[period, unit], denominator))
            self.assert_scalar_fields(row, scalar_statistics(entries))
            self.assertEqual(row['entry_count'], len(units) * len(states))
            self.assertEqual(row['unique_units'], len(units))
            self.assertIs(row['entries_are_independent_sample_size'], False)

    def test_matching_indices_use_focal_unit_orientation_and_nonlocal_changes(self):
        selected = subject.matched_policy_indices(self.masks)
        for unit in range(64):
            for state in range(4):
                for panel in ('A', 'B'):
                    self.assertEqual(selected[panel][4 * unit + state],
                                     policy_for(self.masks, panel, unit, state))
                left, right = selected['A'][4 * unit + state], selected['B'][4 * unit + state]
                self.assertEqual(self.masks[left][unit], self.masks[right][unit])
                self.assertEqual(self.masks[left][unit ^ 1], self.masks[right][unit ^ 1])
                self.assertGreater(sum(int(self.masks[left][remote] != self.masks[right][remote])
                    for remote in range(64) if remote not in (unit, unit ^ 1)), 0)
        duplicate = {policy: mask.copy() for policy, mask in self.masks.items()}
        for index in range(4):
            duplicate[f'P_B{index}'] = duplicate[f'P_A{index}'].copy()
        with self.assertRaisesRegex(RuntimeError, 'Degenerate'):
            subject.matched_policy_indices(duplicate)

    def test_rms_precedes_signed_mean_and_four_state_pooling(self):
        left, right = np.array([1., 3.]), np.array([3., 1.])
        row = subject.stat(left, right, np.array([[2.] * 16, [-2.] * 16]), np.ones(2), np.arange(2))
        self.assertEqual(row['loss_difference_mean'], 0.)
        self.assertEqual(row['loss_difference_rms'], 2.)
        self.assertEqual(row['native_prediction_rms'], 2.)
        pooled = [row for row in self.identity_rows if row['local_state'] == 'all_states']
        self.assertTrue(all(row['entry_count'] == (256 if row['scope'] == 'all' else 64) for row in pooled))
        state_rows = [row for row in self.identity_rows if row['local_state'] != 'all_states']
        self.assertTrue(all(row['entry_count'] == (64 if row['scope'] == 'all' else 16) for row in state_rows))

    def test_mae_kink_preserves_prediction_change_when_loss_is_equal(self):
        target = np.zeros((3, 64, 16), dtype=np.float32)
        first = {model: np.ones_like(target) for model in MODELS}
        second = {model: -np.ones_like(target) for model in MODELS}
        rows = subject.repeat_comparisons(first, second, self.first_states, self.second_states,
                                          target, np.ones(64, dtype=np.float32), 's01', 0)
        self.assertTrue(all(row['loss_difference_rms'] == 0. and row['native_prediction_rms'] == 2.
                            and row['bitwise_prediction_equal'] is False for row in rows))

    def test_signed_zero_is_bitwise_distinct_but_has_zero_loss_difference(self):
        target = np.zeros((3, 64, 16), dtype=np.float32)
        first = {model: target.copy() for model in MODELS}
        second = {model: np.negative(target) for model in MODELS}
        rows = subject.repeat_comparisons(first, second, self.first_states, self.second_states,
                                          target, np.ones(64, dtype=np.float32), 's01', 0)
        self.assertTrue(all(row['loss_difference_rms'] == 0.
                            and row['bitwise_prediction_equal'] is False for row in rows))

    def passing_rows(self):
        repeats, identities = deepcopy(self.repeat_rows), deepcopy(self.identity_rows)
        for rows, flag, threshold in ((repeats, 'primary_repeat_diagnostic', .001),
                                      (identities, 'primary_identity_diagnostic', .005)):
            for row in rows:
                row['loss_difference_rms'] = threshold if row[flag] else 0.
                row['within_tolerance'] = True if row[flag] else None
        return repeats, identities

    def test_thresholds_are_inclusive_and_F_is_descriptive_only(self):
        repeats, identities = self.passing_rows()
        for row in repeats:
            if row['model'] == 'F':
                row['loss_difference_rms'] = 1e6
                self.assertIs(row['primary_repeat_diagnostic'], False)
                self.assertIsNone(row['threshold'])
                self.assertIsNone(row['within_tolerance'])
        summary = subject.summarize(repeats, identities)
        self.assertIs(summary['diagnostic_joint_gate_passed'], True)
        self.assertEqual(summary['maximum_primary_repeat_loss_rms'], .001)
        self.assertEqual(summary['maximum_primary_identity_loss_rms'], .005)

    def test_one_family_failure_blocks_repeat_interpretation_and_keeps_identity_gate(self):
        repeats, identities = self.passing_rows()
        selected = next(row for row in repeats if row['primary_repeat_diagnostic']
                        and row['seed_id'] == 's02' and row['G'] == 1
                        and row['scope'] == 'weekly' and row['model'] == 'P_B2')
        selected['loss_difference_rms'] = math.nextafter(.001, math.inf)
        selected['within_tolerance'] = False
        summary = subject.summarize(repeats, identities)
        self.assertIs(summary['operational_repeat_gate_passed'], False)
        self.assertIs(summary['identity_interpretation_admissible'], False)
        self.assertIs(summary['fixed_composition_identity_gate_passed'], True)
        self.assertEqual(summary['repeat_failure_count'], 1)
        self.assertEqual(len(repeats), 1620)
        self.assertEqual(len(identities), 1800)

    def test_one_identity_state_failure_is_not_averaged_away(self):
        repeats, identities = self.passing_rows()
        selected = next(row for row in identities if row['primary_identity_diagnostic']
                        and row['seed_id'] == 's03' and row['G'] == 0
                        and row['repeat_id'] == 'R2' and row['scope'] == 'ar1'
                        and row['local_state'] == '10')
        selected['loss_difference_rms'] = math.nextafter(.005, math.inf)
        selected['within_tolerance'] = False
        summary = subject.summarize(repeats, identities)
        self.assertIs(summary['operational_repeat_gate_passed'], True)
        self.assertIs(summary['identity_interpretation_admissible'], True)
        self.assertIs(summary['fixed_composition_identity_gate_passed'], False)
        self.assertEqual(summary['identity_failure_count'], 1)

    def test_missing_duplicate_unknown_or_relabelled_rows_are_rejected(self):
        repeats, identities = self.passing_rows()
        with self.assertRaises(RuntimeError):
            subject.summarize(repeats[:-1], identities)
        duplicate = deepcopy(repeats)
        duplicate[-1] = deepcopy(duplicate[0])
        with self.assertRaises(RuntimeError):
            subject.summarize(duplicate, identities)
        tampered = deepcopy(identities)
        tampered[0]['within_tolerance'] = not tampered[0]['within_tolerance']
        with self.assertRaises(RuntimeError):
            subject.summarize(repeats, tampered)
        tampered = deepcopy(repeats)
        next(row for row in tampered if row['model'] == 'F')['primary_repeat_diagnostic'] = True
        with self.assertRaises(RuntimeError):
            subject.summarize(tampered, identities)


if __name__ == '__main__':
    unittest.main()
