"""CPU-only artificial fixtures and fail-closed aggregate boundary tests.

Fixtures are deliberately labelled artificial. No new policy scientific result
or model execution is created by this module.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

import aggregate_complement_policy_v01 as aggregate


class ComplementAggregateChecks(unittest.TestCase):
    def setUp(self):
        self.families = np.repeat(aggregate.FAMILIES, 16)
        z = np.tile(np.r_[np.ones(8, dtype=np.int8), np.zeros(8, dtype=np.int8)], 4)
        self.masks = dict(E_original=z, E_complement=1-z,
                          E_random=np.tile(np.array([1, 0]*8, dtype=np.int8), 4))
        self.losses = {m: np.full((2, 64), 10., dtype=np.float64) for m in aggregate.MODELS}

    def record(self, losses=None):
        return aggregate.metric_record(self.losses if losses is None else losses, self.masks, self.families)

    def native_fixture(self):
        predictions = {m: np.repeat(a[:, :, None], 16, axis=2).astype(np.float32) for m, a in self.losses.items()}
        evaluation = dict(pre_target=np.zeros((64, 16), np.float32),
                          post_target=np.zeros((64, 16), np.float32),
                          scale_lag7_fixed_pre_context=np.full(64, 2., np.float32))
        return predictions, evaluation

    def test_true_family_cells_and_equal_family_linear_contrasts(self):
        for j, family in enumerate(aggregate.FAMILIES, 1):
            ids = self.families == family
            self.losses['E_original'][0, ids & (self.masks['E_original'] == 1)] -= j
            self.losses['E_complement'][0, ids & (self.masks['E_complement'] == 1)] -= .5*j
        predictions, evaluation = self.native_fixture()
        result = aggregate.score_predictions(predictions, evaluation, self.masks, self.families)
        self.assertEqual(set(result['family_descriptive']), set(aggregate.FAMILIES))
        self.assertAlmostEqual(result['overall']['mae']['pairs']['complement']['audit_estimate'], -.75*2.5)
        self.assertEqual(result['overall']['mae']['unit_count'], 64)
        for j, family in enumerate(aggregate.FAMILIES, 1):
            r = result['family_descriptive'][family]['mae']
            self.assertEqual(r['unit_count'], 16)
            self.assertEqual(r['family_count'], 1)
            self.assertFalse(r['independent_training_replicates_inferred_from_units'])
            self.assertEqual(r['policies']['E_original']['cell_losses']['E_original']['own_pre'], 10-j)
            self.assertAlmostEqual(r['pairs']['complement']['audit_estimate'], -.75*j)
            self.assertAlmostEqual(result['family_descriptive'][family]['scaled_mae']['pairs']['complement']['audit_estimate'], -.375*j)

    def test_native_float64_cast_precedes_subtraction_and_scale(self):
        predictions, evaluation = self.native_fixture()
        for value in predictions.values(): value.fill(1e8)
        evaluation['pre_target'].fill(1)
        evaluation['post_target'].fill(1)
        result = aggregate.score_predictions(predictions, evaluation, self.masks, self.families)
        self.assertEqual(result['overall']['mae']['per_unit_losses']['C'][0][0], 99999999.)
        self.assertEqual(result['overall']['scaled_mae']['per_unit_losses']['C'][0][0], 49999999.5)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_each_pair_keeps_its_own_finite_reference(self):
        for policy, gain in [('E_original', .2), ('E_complement', .4), ('E_random', .8)]:
            self.losses[policy][0, self.masks[policy].astype(bool)] -= gain
        result = self.record()
        self.assertAlmostEqual(result['pairs']['complement']['own_exposed_policy_average_effect'], -.3)
        self.assertAlmostEqual(result['pairs']['random']['own_exposed_policy_average_effect'], -.5)
        self.assertAlmostEqual(result['comparison']['finite_reference_difference_complement_minus_random'], .2)
        self.assertAlmostEqual(result['pairs']['complement']['audit_bias'], 0)

    def test_complement_cancellation_does_not_cancel_cross_or_post(self):
        z = self.masks['E_original'].astype(bool)
        self.losses['C'][0, z] += 2
        for policy in aggregate.POLICIES:
            self.losses[policy] = self.losses['C'].copy()
            own = self.masks[policy].astype(bool)
            self.losses[policy][0, own] -= 1
            self.losses[policy][0, ~own] -= .25
            self.losses[policy][1, own] -= .5
        r = self.record()
        self.assertAlmostEqual(r['pairs']['complement']['common_C_component'], 0)
        self.assertAlmostEqual(r['pairs']['complement']['audit_bias'], .75)
        self.assertAlmostEqual(r['pairs']['complement']['cross_pre_policy_average_effect'], -.25)
        self.assertAlmostEqual(r['pairs']['complement']['directed_post_effect'], -.5)
        self.assertAlmostEqual(r['pairs']['random']['common_C_component'], 1)
        self.assertAlmostEqual(r['comparison']['squared_error_difference_complement_minus_random'], .75**2-1.75**2)

    def test_random_mask_coincidence_retained_without_relabeling(self):
        self.masks['E_random'] = self.masks['E_original'].copy()
        result = self.record()
        self.assertEqual(result['pairs']['random']['second_policy'], 'E_random')
        self.masks['E_random'] = self.masks['E_complement'].copy()
        self.assertEqual(self.record()['pairs']['random']['second_policy'], 'E_random')

    def test_missing_policy_native_dtype_nonfinite_and_scale_rejected(self):
        predictions, evaluation = self.native_fixture()
        for key in aggregate.MODELS:
            bad = dict(predictions); del bad[key]
            with self.assertRaises(RuntimeError): aggregate.score_predictions(bad, evaluation, self.masks, self.families)
        for value in (predictions['E_random'].astype(np.float64), predictions['E_random'][:, :63],
                      np.full_like(predictions['E_random'], np.nan)):
            bad = dict(predictions); bad['E_random'] = value
            with self.assertRaises(ValueError): aggregate.score_predictions(bad, evaluation, self.masks, self.families)
        evaluation['scale_lag7_fixed_pre_context'][:] = 0
        with self.assertRaises(ValueError): aggregate.score_predictions(predictions, evaluation, self.masks, self.families)

    def test_mask_identity_and_complete_family_guards(self):
        for policy in aggregate.POLICIES:
            bad = deepcopy(self.masks); bad[policy][0] = 2
            with self.assertRaises(RuntimeError): aggregate.metric_record(self.losses, bad, self.families)
            bad = deepcopy(self.masks); bad[policy][0] = 0
            if not np.array_equal(bad[policy], self.masks[policy]):
                with self.assertRaises(RuntimeError): aggregate.metric_record(self.losses, bad, self.families)
        bad = deepcopy(self.masks); bad['E_complement'] = self.masks['E_original'].copy()
        with self.assertRaises(RuntimeError): aggregate.metric_record(self.losses, bad, self.families)
        subset = np.zeros(64, bool); subset[:8] = True; subset[16:24] = True
        with self.assertRaises(RuntimeError): aggregate.metric_record(self.losses, self.masks, self.families, subset)

    def test_all_eight_world_rmse_mae_do_not_hide_cancelled_bias(self):
        records = []
        for bias in [-1., 1.]*4:
            losses = deepcopy(self.losses)
            for policy in aggregate.POLICIES:
                own = self.masks[policy].astype(bool)
                losses[policy][0, own] -= .5
                losses[policy][0, ~own] -= bias
            records.append(self.record(losses))
        result = aggregate.summarize_metrics(records)
        for method in ['complement', 'random']:
            pair = result['pairs'][method]
            self.assertEqual(pair['audit_bias']['mean'], 0)
            self.assertEqual(pair['mean_absolute_error'], 1)
            self.assertEqual(pair['root_mean_squared_error'], 1)
            self.assertEqual(pair['strict_opposite_point_sign_worlds'], 4)
        self.assertEqual(result['policies']['E_original']['cell_losses']['C']['own_pre']['n_worlds'], 8)
        self.assertTrue(result['equal_world_weight'])

    def test_zero_not_opposite_sign_and_eight_finite_only(self):
        r = self.record()
        self.assertFalse(r['pairs']['complement']['strict_opposite_point_sign'])
        self.assertTrue(r['pairs']['complement']['either_audit_or_reference_exact_zero'])
        for values in ([1]*7, [1]*9, [1]*7+[float('nan')], [1]*7+[float('inf')]):
            with self.assertRaises(RuntimeError): aggregate.describe(values)
        for n in [7, 9]:
            with self.assertRaises(RuntimeError): aggregate.summarize_metrics([r]*n)

    def test_unit_permutation_preserves_cell_results(self):
        for policy in aggregate.POLICIES:
            self.losses[policy][0, self.masks[policy].astype(bool)] -= .5
        reference = self.record()
        permutation = np.arange(63, -1, -1)
        actual = aggregate.metric_record({m: x[:, permutation] for m, x in self.losses.items()},
            {p: x[permutation] for p, x in self.masks.items()}, self.families[permutation])
        self.assertEqual(reference, actual)

    def fake_runtime(self, directory):
        """Synthetic stage adapters test aggregator orchestration, never ledger truth."""
        c = dict(world_key='world_01', world_id='complement_policy_v01_world_01',
                 source_world_id='replication_v01_world_01', arm_order=['E_complement', 'E_random'], training=dict(seed=123))
        identity = {k: c[k] for k in ['world_key', 'world_id', 'source_world_id']}
        completed = {}
        for policy, hour in [('E_complement', 1), ('E_random', 3)]:
            completed[policy] = dict(training=dict(created_utc=f'2026-11-05T0{hour}:00:00+00:00',
                finished_utc=f'2026-11-05T0{hour}:30:00+00:00'),
                evaluation=dict(created_utc=f'2026-11-05T0{hour}:30:01+00:00',
                    finished_utc=f'2026-11-05T0{hour+1}:00:00+00:00'))
        rt = types.SimpleNamespace(load_world_config=Mock(return_value=c),
            stage_identity=Mock(return_value=identity),
            verify_preflight=Mock(return_value=dict(created_utc='2026-11-05T00:00:00+00:00', batch_run_id='synthetic-only-test')),
            validate_completed_policy=Mock(side_effect=lambda output, policy, config, ident: completed[policy]),
            file_hash=Mock(return_value='synthetic-test-hash'), record=Mock(return_value={'bytes': 0, 'sha256': 'synthetic-test-hash'}),
            read_json=lambda path: json.loads(Path(path).read_text()))
        for stage in ['arms', 'evaluation']:
            for policy in aggregate.NEW_POLICIES: (directory/'world_01'/stage/policy).mkdir(parents=True)
        return rt, c, identity, completed

    def test_world_revalidates_both_policies_and_saved_score(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            rt, c, identity, completed = self.fake_runtime(directory)
            predictions, ev = self.native_fixture()
            with patch.object(aggregate, 'runtime', return_value=rt), patch.object(aggregate, 'load_predictions_for_world',
                    return_value=(predictions, ev, self.masks, self.families, {'fixture': 'artificial'})):
                result = aggregate.verify_world(directory, Path('artificial-config'), 'world_01')
                self.assertEqual(rt.validate_completed_policy.call_count, 2)
                self.assertEqual([c.args[1] for c in rt.validate_completed_policy.call_args_list], list(aggregate.NEW_POLICIES))
                self.assertEqual(result['new_policy_count'], 2)
                self.assertEqual(result['world_id'], 'complement_policy_v01_world_01')
                saved = directory/'world_01/result.json'
                saved.write_text(json.dumps(result))
                self.assertEqual(aggregate.verify_world(directory, Path('artificial-config'), 'world_01', True), result)
                tampered = deepcopy(result); tampered['overall']['mae']['pairs']['random']['audit_bias'] = 999
                saved.write_text(json.dumps(tampered))
                with self.assertRaisesRegex(RuntimeError, 'independent revalidation'):
                    aggregate.verify_world(directory, Path('artificial-config'), 'world_01', True)

    def test_deep_validation_failure_blocks_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp).resolve(); rt, _, _, _ = self.fake_runtime(directory)
            rt.validate_completed_policy.side_effect = RuntimeError('artificial invalid actual input hash')
            with patch.object(aggregate, 'runtime', return_value=rt), patch.object(aggregate, 'load_predictions_for_world') as load:
                with self.assertRaisesRegex(RuntimeError, 'actual input hash'):
                    aggregate.verify_world(directory, Path('artificial-config'), 'world_01')
                load.assert_not_called()
            self.assertFalse((directory/'world_01/result.json').exists())

    def test_world_identity_extra_policy_and_frozen_stage_order_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp).resolve(); rt, _, identity, completed = self.fake_runtime(directory)
            with patch.object(aggregate, 'runtime', return_value=rt), patch.object(aggregate, 'load_predictions_for_world') as load:
                identity['world_id'] = 'replication_v01_world_01'
                with self.assertRaisesRegex(RuntimeError, 'experiment identity'): aggregate.verify_world(directory, Path('x'), 'world_01')
                identity['world_id'] = 'complement_policy_v01_world_01'
                completed['E_complement']['training']['finished_utc'] = '2026-11-05T02:30:00+00:00'
                with self.assertRaisesRegex(RuntimeError, 'chronology'): aggregate.verify_world(directory, Path('x'), 'world_01')
                completed['E_complement']['training']['finished_utc'] = '2026-11-05T01:30:00+00:00'
                completed['E_random']['training']['created_utc'] = '2026-11-05T00:30:00+00:00'
                with self.assertRaisesRegex(RuntimeError, 'sequentially'): aggregate.verify_world(directory, Path('x'), 'world_01')
                (directory/'world_01/arms/E_duplicate').mkdir()
                with self.assertRaisesRegex(RuntimeError, 'two new policy'): aggregate.verify_world(directory, Path('x'), 'world_01')
                load.assert_not_called()

    def test_partial_extra_missing_batch_results_never_scored(self):
        fake = types.SimpleNamespace(load_world_config=Mock(return_value={}))
        with tempfile.TemporaryDirectory() as temp, patch.object(aggregate, 'runtime', return_value=fake), \
                patch.object(aggregate, 'verify_world') as verify:
            directory = Path(temp).resolve()
            with self.assertRaisesRegex(RuntimeError, 'eight exact'): aggregate.aggregate(directory, Path('x'))
            for key in aggregate.EXPECTED_WORLD_KEYS: (directory/key).mkdir()
            with self.assertRaisesRegex(RuntimeError, 'all world results'): aggregate.aggregate(directory, Path('x'))
            (directory/'world_09').mkdir()
            with self.assertRaisesRegex(RuntimeError, 'eight exact'): aggregate.aggregate(directory, Path('x'))
            verify.assert_not_called()
            self.assertFalse((directory/'batch_result.json').exists())

    def test_all_eight_revalidated_worlds_and_all_families_retained(self):
        predictions, evaluation = self.native_fixture()
        scores = aggregate.score_predictions(predictions, evaluation, self.masks, self.families)
        order = list(reversed(aggregate.EXPECTED_WORLD_KEYS))
        worlds = {key: dict(world_key=key, batch_run_id='synthetic-only-test', started_utc=f'2026-11-05T{i:02d}:00:00+00:00',
                    finished_utc=f'2026-11-05T{i:02d}:30:00+00:00', **deepcopy(scores)) for i, key in enumerate(order)}
        fake = types.SimpleNamespace(load_world_config=Mock(return_value={}),
            read_json=Mock(return_value={'world_order': order}), file_hash=Mock(return_value='synthetic-test-hash'))
        with tempfile.TemporaryDirectory() as temp, patch.object(aggregate, 'runtime', return_value=fake), \
                patch.object(aggregate, 'verify_world', side_effect=lambda d, c, key, require_saved: worlds[key]) as verify:
            directory = Path(temp).resolve()
            for key in order:
                (directory/key).mkdir(); (directory/key/'result.json').write_text('{"fixture":"artificial"}')
            result = aggregate.aggregate(directory, Path('artificial-config'))
            self.assertEqual(verify.call_count, 8)
            self.assertTrue(all(call.kwargs['require_saved'] for call in verify.call_args_list))
            self.assertEqual(result['world_order'], order)
            self.assertEqual([w['world_key'] for w in result['worlds']], order)
            self.assertEqual(result['completed_worlds'], 8)
            self.assertEqual(result['runner_sha256'], 'synthetic-test-hash')
            self.assertEqual(result['execution_config_sha256'], 'synthetic-test-hash')
            self.assertEqual(result['aggregator_sha256'], 'synthetic-test-hash')
            self.assertEqual(set(result['overall']), {'mae', 'scaled_mae'})
            self.assertEqual(set(result['family_descriptive']), set(aggregate.FAMILIES))
            self.assertIsNone(result['confidence_intervals'])
            self.assertIsNone(result['p_values'])
            self.assertIsNone(result['power'])
            self.assertFalse(result['independent_confirmation'])
            self.assertFalse((directory/'batch_result.json').exists())
            worlds[order[-1]]['batch_run_id'] = 'another-artificial-run'
            with self.assertRaisesRegex(RuntimeError, 'different policy runs'):
                aggregate.aggregate(directory, Path('artificial-config'))

    def test_prediction_file_hash_and_exact_policy_path_are_checked(self):
        def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        def record(path): return dict(bytes=Path(path).stat().st_size, sha256=digest(path))
        def verify(path, expected):
            aggregate.require(record(path) == expected, 'Artificial prediction bytes differ')
        fake = types.SimpleNamespace(file_hash=digest, record=record, verify_record=verify,
            read_json=lambda path: json.loads(Path(path).read_text()))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            c = dict(world_key='world_01', source_dataset_dir='source', dataset_dir='derived')
            (root/'source').mkdir(); (root/'derived').mkdir(); (root/'protocol').mkdir()
            context = np.tile(np.arange(128, dtype=np.float32), (64, 1))
            predictions, ev = self.native_fixture()
            ev.update(pre_context=context, post_context=context, assigned_target=self.masks['E_original'])
            ev['scale_lag7_fixed_pre_context'] = np.full(64, 7, np.float32)
            np.savez(root/'source/evaluation.npz', **ev)
            schedule = {'units': [dict(unit_id=i, family=str(self.families[i]), assigned_target=int(self.masks['E_original'][i])) for i in range(64)]}
            (root/'source/schedule.json').write_text(json.dumps(schedule))
            np.savez(root/'derived/assignments.npz', original_Z=self.masks['E_original'],
                     E_complement=self.masks['E_complement'], E_random=self.masks['E_random'])
            design = dict(data_input_sha256={p: digest(root/p) for p in ['source/evaluation.npz', 'source/schedule.json']},
                          existing_prediction_sha256_for_future_reference={})
            for model in ['C', 'E', 'F']:
                relative = 'evidence/colab_replication_completed_v01/scientific/world_01/evaluation/'+model+'_predictions.npz'
                path = root/relative; path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, median=predictions['E_original' if model == 'E' else model])
                design['existing_prediction_sha256_for_future_reference'][relative] = digest(path)
            world = root/'synthetic-only/world_01'
            completed = {}
            for policy in aggregate.NEW_POLICIES:
                path = world/'evaluation'/policy/'predictions.npz'; path.parent.mkdir(parents=True)
                np.savez(path, median=predictions[policy])
                completed[policy] = dict(prediction_file=str(path), prediction_record=record(path))
            design_file = root/aggregate.DESIGN_PATH; design_file.write_text(json.dumps(design))
            with patch.object(aggregate, 'runtime', return_value=fake), patch.object(aggregate, 'DESIGN_SHA', digest(design_file)):
                values = aggregate.load_predictions_for_world(world, c, completed, root)
                self.assertEqual(set(values[0]), set(aggregate.MODELS))
                self.assertEqual(values[4]['E_original']['source'], 'frozen_prior_completed_run')
                bad = deepcopy(completed); bad['E_random']['prediction_record']['sha256'] = 'wrong'
                with self.assertRaisesRegex(RuntimeError, 'bytes differ'):
                    aggregate.load_predictions_for_world(world, c, bad, root)
                bad = deepcopy(completed); bad['E_random'] = deepcopy(completed['E_complement'])
                with self.assertRaisesRegex(RuntimeError, 'path changed'):
                    aggregate.load_predictions_for_world(world, c, bad, root)
                (root/'source/schedule.json').write_text('{}')
                with self.assertRaisesRegex(RuntimeError, 'Source evaluation metadata changed'):
                    aggregate.load_predictions_for_world(world, c, completed, root)

    def test_world_execution_order_and_overlap_are_checked(self):
        worlds = [dict(world_key='a', started_utc='2026-11-05T00:00:00+00:00', finished_utc='2026-11-05T01:00:00+00:00'),
                  dict(world_key='b', started_utc='2026-11-05T02:00:00+00:00', finished_utc='2026-11-05T03:00:00+00:00')]
        aggregate.verify_world_sequence(worlds, ['a', 'b'])
        with self.assertRaises(RuntimeError): aggregate.verify_world_sequence(worlds, ['b', 'a'])
        worlds[1]['started_utc'] = '2026-11-05T00:30:00+00:00'
        with self.assertRaises(RuntimeError): aggregate.verify_world_sequence(worlds, ['a', 'b'])

    def test_cli_requires_exact_child_and_refuses_overwrite_before_validation(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(aggregate, 'verify_world') as verify:
            directory = Path(temp).resolve(); (directory/'world_01').mkdir()
            for output in [directory/'wrong.json', directory/'world_01/result.json']:
                if output.name == 'result.json': output.write_text('existing')
                argv = ['aggregate', '--config', 'artificial-config', '--results-dir', str(directory),
                        '--world', 'world_01', '--output', str(output)]
                with patch('sys.argv', argv), self.assertRaises(RuntimeError): aggregate.main()
            verify.assert_not_called()


if __name__ == '__main__':
    unittest.main()
