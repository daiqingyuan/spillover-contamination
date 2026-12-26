"""CPU-only numerical and failure-boundary checks; never execute a model."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

import aggregate_controlled_replication_v01 as aggregate
import run_controlled_scientific_pilot as original

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT/'evidence/colab_scientific_completed_v01'


def synthetic_summary(delta, bias, control=2.):
    # Deliberately asymmetric cells: auditing only a mean sign misses cancellation.
    cells = {m: {c: control for c in aggregate.CELLS} for m in aggregate.MODELS}
    cells['E']['target_pre'] += delta
    cells['F']['target_pre'] -= bias
    d = aggregate.independent.derive(cells)
    return dict(cell_losses=cells, decomposition=d,
                target_pre_relative_improvement_percent=-100*delta/control)


class AggregateChecks(unittest.TestCase):
    def test_world_sample_sd_and_mcse(self):
        result = aggregate.describe(range(1,9))
        self.assertEqual(result['mean'], 4.5)
        self.assertAlmostEqual(result['sample_standard_deviation'], np.sqrt(6))
        self.assertAlmostEqual(result['descriptive_mcse'], np.sqrt(6)/np.sqrt(8))

    def test_partial_and_nonfinite_rejected(self):
        for values in ([1]*7, [1]*9, [1]*7+[float('nan')], [1]*7+[float('inf')]):
            with self.assertRaises(RuntimeError): aggregate.describe(values)
        with self.assertRaises(RuntimeError): aggregate.summarize_metrics([synthetic_summary(-.1,.2)]*7)

    def test_absolute_and_rms_retain_cancelled_bias(self):
        result = aggregate.summarize_metrics([synthetic_summary(-.1,b) for b in [-1,1]*4])
        self.assertAlmostEqual(result['contrasts']['audit_minus_target_pre_effect']['mean'], 0)
        self.assertAlmostEqual(result['mean_absolute_audit_deviation'], 1)
        self.assertAlmostEqual(result['root_mean_squared_audit_deviation'], 1)
        self.assertEqual(result['reference_negative_worlds'], 8)
        self.assertEqual(result['strict_opposite_point_sign_worlds'], 4)

    def test_zero_is_not_opposite_sign(self):
        result = aggregate.summarize_metrics([synthetic_summary(0,1)]*8)
        self.assertEqual(result['strict_opposite_point_sign_worlds'],0)
        self.assertEqual(result['reference_exact_zero_worlds'],8)
        self.assertEqual(result['either_reference_or_audit_exact_zero_worlds'],8)

    def test_relative_world_and_pooled_definitions_differ(self):
        result = aggregate.summarize_metrics([synthetic_summary(-1,0,2)]*4+[synthetic_summary(-1,0,4)]*4)
        self.assertAlmostEqual(result['target_pre_world_relative_improvement_percent']['mean'],37.5)
        self.assertAlmostEqual(result['target_pre_pooled_cell_relative_improvement_percent'],100/3)

    def test_incomplete_or_extra_worlds_fail_before_scoring(self):
        batch = aggregate.runtime.validate_batch_config()
        with tempfile.TemporaryDirectory() as temp, patch.object(aggregate,'verify_world') as verify:
            path=Path(temp)
            with self.assertRaises(RuntimeError): aggregate.aggregate(path,batch)
            for key in batch['world_order']: (path/key).mkdir()
            with self.assertRaises(RuntimeError): aggregate.aggregate(path,batch)
            (path/'old_development').mkdir()
            with self.assertRaises(RuntimeError): aggregate.aggregate(path,batch)
            verify.assert_not_called()
            self.assertFalse((path/'batch_result.json').exists())

    def test_frozen_batch_rejects_selection(self):
        batch=aggregate.runtime.validate_batch_config(); altered=deepcopy(batch)
        altered['worlds']=altered['worlds'][:7]
        with self.assertRaises(RuntimeError): aggregate.runtime.validate_batch_config(altered)

    def test_actual_world_order_checked_from_timestamps(self):
        worlds=[dict(world_key='a',started_utc='2026-11-05T01:00:00+00:00',finished_utc='2026-11-05T01:01:00+00:00'),
                dict(world_key='b',started_utc='2026-11-05T01:02:00+00:00',finished_utc='2026-11-05T01:03:00+00:00')]
        aggregate.verify_world_sequence(worlds,['a','b'])
        with self.assertRaises(RuntimeError): aggregate.verify_world_sequence(worlds,['b','a'])
        worlds[1]['started_utc']='2026-11-05T01:00:30+00:00'
        with self.assertRaises(RuntimeError): aggregate.verify_world_sequence(worlds,['a','b'])

    @unittest.skipUnless((HISTORICAL/'scientific/result.json').is_file(), 'Historical local fixture is not distributed')
    def test_saved_pilot_1028_values_recomputed_without_model(self):
        result=aggregate.recompute_saved_predictions(HISTORICAL/'scientific',ROOT/'data/controlled/development_v01')
        self.assertEqual(result['numeric_values_checked'],1028)
        self.assertLessEqual(result['maximum_absolute_recomputation_difference'],1e-12)
        self.assertAlmostEqual(result['overall']['scaled_mae']['decomposition']['target_pre_policy_effect'],-.017398777682929634)

    @unittest.skipUnless((HISTORICAL/'scientific/arms/C/final_model/model.safetensors').is_file(), 'Historical large fixture not distributed')
    def test_full_historical_evidence_through_new_verifier(self):
        # Only identity/config adapters use the historical version. All file,
        # update, evaluation audit and arithmetic checks below are the new path.
        row=dict(world_key='scientific',world_id='development_v01_balanced_drift_seed20261104',
                 data_seed=20261104,training_seed=20261105,arm_order=['C','E'],
                 configuration='protocol/controlled_scientific_pilot_v01.json',
                 dataset_dir='data/controlled/development_v01')
        with patch.object(aggregate.runtime,'validate_config',original.validate_config), \
             patch.object(aggregate.runtime,'stage_identity',original.stage_identity):
            result=aggregate.verify_world(HISTORICAL,row)
        self.assertEqual(result['actual_canonical_windows'],{'C':0,'E':128})
        self.assertEqual(result['numeric_values_checked'],1028)


if __name__ == '__main__': unittest.main()
