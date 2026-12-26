"""Block-1 scoring math (paper/FORMAL_FRAMEWORK_v01.md sections 2-6) and the local analyzer.

Artificial losses and artificial worker deliveries only; real frozen masks, strata and evaluation
targets are used as fixtures. No model results exist or are created.
"""
from copy import deepcopy
import csv
import hashlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import real_exposure_scoring_v01 as s
import analyze_real_exposure_v01 as an
import run_real_exposure_v01 as rt

STRATA = np.repeat(np.arange(4), 16)
sha = lambda payload: hashlib.sha256(payload).hexdigest()


def real_masks(world):
    with np.load(rt.ROOT/rt.DATA/f'world_{world:02d}/assignments.npz', allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def random_losses(seed, low=0.05, high=4.0):
    rng = np.random.default_rng(seed)
    return {m: rng.uniform(low, high, (3, 64)) for m in s.MODELS}


def homogeneous_losses(masks, d, sp, seed=0):
    """Y_it(z) - Y_it(0) = d_t z_i + s_t (1 - z_i), integer-valued Y(0), F and dyadic d, s: exact arithmetic."""
    rng = np.random.default_rng(seed)
    out = {'C': rng.integers(20, 60, (3, 64)).astype(np.float64), 'F': rng.integers(20, 60, (3, 64)).astype(np.float64)}
    for policy in s.TREATED:
        z = masks[policy].astype(np.float64)[None, :]
        out[policy] = out['C']+np.asarray(d)[:, None]*z+np.asarray(sp)[:, None]*(1-z)
    return out


def m(vector, mask, group, ks=range(4)):
    return sum(vector[(STRATA == k) & (mask == group)].mean() for k in ks)/len(ks)


class LossContracts(unittest.TestCase):
    def test_native_losses_cast_to_float64_before_arithmetic_and_use_frozen_scale(self):
        rng = np.random.default_rng(3)
        targets = rng.uniform(10, 5000, (3, 64, 16)).astype(np.float32)
        predictions = (targets*rng.uniform(.7, 1.3, targets.shape)).astype(np.float32)
        scale = rng.uniform(1, 90, 64).astype(np.float32)
        out = s.native_losses(predictions, targets, scale)
        mae = np.mean(np.abs(predictions.astype(np.float64)-targets.astype(np.float64)), axis=2)
        self.assertTrue(np.array_equal(out['mae'], mae))
        self.assertTrue(np.array_equal(out['scaled_mae'], mae/scale.astype(np.float64)[None, :]))
        self.assertEqual(out['mae'].dtype, np.float64)
        for bad in [(predictions.astype(np.float64), targets, scale), (predictions[:2], targets, scale),
                    (predictions, targets, np.zeros(64, dtype=np.float32)), (predictions, targets, scale.astype(np.float64)),
                    (np.where(predictions > 4000, np.nan, predictions).astype(np.float32), targets, scale)]:
            with self.assertRaises(s.ScoringError):
                s.native_losses(*bad)

    def test_group_means_weight_similarity_strata_equally(self):
        vector = np.arange(64, dtype=np.float64)**2
        mask = real_masks(3)['L']
        self.assertAlmostEqual(s.group_mean(vector, mask, STRATA, 'overall', 1), m(vector, mask, 1), places=10)
        self.assertAlmostEqual(s.group_mean(vector, mask, STRATA, 'stratum_2', 0), m(vector, mask, 0, [2]), places=10)
        self.assertAlmostEqual(s.scope_mean(vector, STRATA, 'stratum_1'), vector[16:32].mean(), places=10)
        with self.assertRaises(s.ScoringError):
            s.group_mean(vector, np.zeros(64, dtype=np.int8), STRATA, 'overall', 1)

    def test_invalid_masks_strata_and_losses_are_rejected(self):
        masks = real_masks(1)
        losses = {metric: random_losses(1) for metric in s.METRICS}
        s.world_records(1, losses, masks, STRATA)
        bad = deepcopy(masks)
        bad['Z_complement'][0] = 1-bad['Z_complement'][0]
        with self.assertRaises(s.ScoringError):
            s.world_records(1, losses, bad, STRATA)
        bad = deepcopy(masks)
        low = bad['L']
        src = int(np.flatnonzero(low[:16])[0])
        low[src] = 0
        low[next(i for i in range(16, 32) if low[i] == 0)] = 1
        with self.assertRaises(s.ScoringError):
            s.world_records(1, losses, bad, STRATA)
        with self.assertRaises(s.ScoringError):
            s.world_records(1, losses, masks, STRATA[::-1].copy())
        for change in (lambda x: x['scaled_mae'].pop('F'), lambda x: x['mae'].update(C=-x['mae']['C']),
                       lambda x: x['mae'].update(Z=x['mae']['Z'].astype(np.float32)), lambda x: x.pop('mae')):
            broken = deepcopy(losses)
            change(broken)
            with self.assertRaises(s.ScoringError):
                s.world_records(1, broken, masks, STRATA)


class FrameworkIdentityContracts(unittest.TestCase):
    def test_section4_identities_hold_for_every_world_policy_scope_and_metric(self):
        worst = 0.0
        for world in range(1, 9):
            masks = real_masks(world)
            for seed in range(3):
                losses = {metric: random_losses(100*world+seed+k) for k, metric in enumerate(s.METRICS)}
                records, pairs = s.world_records(world, losses, masks, STRATA)
                self.assertEqual((len(records), len(pairs)), (40, 20))
                for r in records:
                    worst = max(worst, r['max_identity_residual'])
                    loss = losses[r['metric']]
                    z = masks[r['policy']]
                    ks = s.scope_strata(r['scope'])
                    delta, D, Phi = loss[r['policy']]-loss['C'], loss[r['policy']]-loss['F'], loss['C']-loss['F']
                    self.assertAlmostEqual(r['tau'], m(delta[0], z, 1, ks), places=11)
                    self.assertAlmostEqual(r['sigma_X'], m(delta[0], z, 0, ks), places=11)
                    self.assertAlmostEqual(r['sigma_T_far'], m(delta[2], z, 1, ks), places=11)
                    self.assertAlmostEqual(r['sigma_XT_near'], m(delta[1], z, 0, ks), places=11)
                    self.assertAlmostEqual(r['Ghat'], m(D[0], z, 1, ks)-m(D[0], z, 0, ks), places=11)
                    self.assertAlmostEqual(r['bT_near'], m(Phi[0], z, 1, ks)-m(Phi[1], z, 1, ks), places=11)
                    self.assertAlmostEqual(r['Ghat']-r['tau'], -r['sigma_X']+r['bG'], places=11)
                    for n in ('near', 'far'):
                        self.assertAlmostEqual(r['That_'+n]-r['tau'], -r['sigma_T_'+n]+r['bT_'+n], places=11)
                        self.assertAlmostEqual(r['Theta_'+n]-r['tau'], -r['sigma_X']-r['sigma_T_'+n]+r['sigma_XT_'+n]+r['bTheta_'+n], places=11)
                        a_theta = 1-r['lambda_X']-r['lambda_T_'+n]+r['lambda_XT_'+n]
                        self.assertAlmostEqual(r['Theta_'+n]-r['bTheta_'+n], a_theta*r['tau'], places=10)
                        self.assertAlmostEqual(a_theta, (1-r['lambda_X'])*(1-r['lambda_T_'+n])+(r['lambda_XT_'+n]-r['lambda_X']*r['lambda_T_'+n]),
                                               delta=1e-9*max(1, abs(r['lambda_X']*r['lambda_T_'+n])))
                    self.assertAlmostEqual(r['Ghat'], r['DE']+r['bG'], places=11)
                    self.assertAlmostEqual(r['I'], r['saturation']*r['tau']+(1-r['saturation'])*r['sigma_X'], places=11)
                    self.assertAlmostEqual(r['Ghat']-r['bG'], (1-r['lambda_X'])*r['tau'], places=10)
        self.assertLess(worst, 1e-13)

    def test_homogeneous_spillover_model_gives_exact_known_estimands(self):
        masks = real_masks(5)
        d, sp = [-0.5, -0.25, -0.125], [-0.125, -0.0625, 0.03125]
        losses = homogeneous_losses(masks, d, sp)
        records, pairs = s.world_records(5, {'scaled_mae': losses, 'mae': losses}, masks, STRATA)
        for r in records:
            self.assertEqual((r['tau'], r['sigma_X']), (d[0], sp[0]))
            self.assertEqual((r['sigma_T_near'], r['sigma_T_far'], r['sigma_XT_near'], r['sigma_XT_far']), (d[1], d[2], sp[1], sp[2]))
            self.assertEqual(r['DE'], d[0]-sp[0])
            self.assertEqual(r['I'], r['saturation']*d[0]+(1-r['saturation'])*sp[0])
            self.assertEqual((r['lambda_X'], r['lambda_T_near'], r['lambda_XT_far']), (sp[0]/d[0], d[1]/d[0], sp[2]/d[0]))
        for p in [x for x in pairs if x['pair'] == 'complement']:
            self.assertEqual(p['captured_G'], 1-sp[0]/d[0])
            self.assertEqual(p['captured_Theta_far'], 1-(sp[0]+d[2]-sp[2])/d[0])
            self.assertEqual(p['tau_pair'], d[0])

    def test_complement_cancels_group_and_triple_backgrounds_exactly_but_not_temporal(self):
        nonzero_trend = nonzero_random = 0
        for world in range(1, 9):
            masks = real_masks(world)
            losses = {metric: random_losses(7000+world+k) for k, metric in enumerate(s.METRICS)}
            records, pairs = s.world_records(world, losses, masks, STRATA)
            index = {(r['metric'], r['scope'], r['policy']): r for r in records}
            for p in pairs:
                if p['pair'] == 'complement':
                    a, b = index[(p['metric'], p['scope'], 'Z')], index[(p['metric'], p['scope'], 'Z_complement')]
                    self.assertEqual(a['bG']+b['bG'], 0.0)
                    self.assertEqual(p['bG_sum'], 0.0)
                    for n in ('near', 'far'):
                        self.assertEqual(a['bTheta_'+n]+b['bTheta_'+n], 0.0)
                        self.assertAlmostEqual(p['bT_sum_'+n], 2*p['delta_trend_'+n], places=12)
                        nonzero_trend += p['bT_sum_'+n] != 0
                        self.assertAlmostEqual(p['That_'+n+'_pair']-p['tau_pair'], -p['sigma_T_'+n+'_pair']+p['delta_trend_'+n], places=12)
                        self.assertAlmostEqual(p['Theta_'+n+'_pair']-p['tau_pair'],
                                               -p['sigma_X_pair']-p['sigma_T_'+n+'_pair']+p['sigma_XT_'+n+'_pair'], places=12)
                    self.assertAlmostEqual(p['Ghat_pair']-p['tau_pair'], -p['sigma_X_pair'], places=12)
                else:
                    nonzero_random += p['bG_sum'] != 0
        self.assertEqual(nonzero_trend, 8*2*5*2)
        self.assertEqual(nonzero_random, 8*2*5)

    def test_complement_group_and_triple_comparisons_need_no_reference_model(self):
        masks = real_masks(2)
        losses = random_losses(11)
        other = dict(losses, F=np.random.default_rng(12).uniform(0.05, 4, (3, 64)))
        one = s.world_records(2, {'scaled_mae': losses, 'mae': losses}, masks, STRATA)
        two = s.world_records(2, {'scaled_mae': other, 'mae': other}, masks, STRATA)
        first = {(p['metric'], p['scope'], p['pair']): p for p in one[1]}
        second = {(p['metric'], p['scope'], p['pair']): p for p in two[1]}
        for key, p in first.items():
            q = second[key]
            if p['pair'] == 'complement':
                self.assertAlmostEqual(p['Ghat_pair'], q['Ghat_pair'], places=12)
                self.assertAlmostEqual(p['Theta_near_pair'], q['Theta_near_pair'], places=12)
                self.assertAlmostEqual(p['Theta_far_pair'], q['Theta_far_pair'], places=12)
                self.assertNotAlmostEqual(p['That_near_pair'], q['That_near_pair'], places=6)
            else:
                self.assertNotAlmostEqual(p['Ghat_pair'], q['Ghat_pair'], places=6)
        singles = {(r['metric'], r['scope'], r['policy']): r for r in two[0]}
        for r in one[0]:
            self.assertNotAlmostEqual(r['Ghat'], singles[(r['metric'], r['scope'], r['policy'])]['Ghat'], places=6)
            self.assertEqual(r['tau'], singles[(r['metric'], r['scope'], r['policy'])]['tau'])

    def test_zero_total_effect_yields_undefined_ratios_and_valid_json(self):
        masks = real_masks(4)
        losses = homogeneous_losses(masks, [0.0, -0.25, 0.5], [0.125, 0.0, -0.25])
        records, pairs = s.world_records(4, {'scaled_mae': losses, 'mae': losses}, masks, STRATA)
        self.assertTrue(all(r['lambda_X'] is None and r['captured_G'] is None for r in records))
        self.assertTrue(all(p['captured_G'] is None for p in pairs))
        summary = s.summarize(records, pairs)
        json.dumps(summary, allow_nan=False)
        self.assertIsNone(summary['lambdas']['mae']['overall']['by_group']['Z']['X']['ratio_of_means'])
        self.assertEqual(summary['lambdas']['mae']['overall']['by_group']['Z']['X']['per_record']['n_defined'], 0)

    def test_identity_violation_is_detected(self):
        masks = real_masks(6)
        losses = random_losses(5)
        with patch.object(s, 'scope_mean', side_effect=lambda *args: 123.0):
            with self.assertRaisesRegex(s.ScoringError, 'identity'):
                s.policy_record(s.validate_losses(losses), 'Z', s.validate_masks(masks), STRATA, 'overall')


class SummaryContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.pairs = [], []
        for world in (1, 2, 3):
            losses = {metric: random_losses(900+world+k) for k, metric in enumerate(s.METRICS)}
            r, p = s.world_records(world, losses, real_masks(world), STRATA)
            cls.records += r
            cls.pairs += p
        cls.summary = s.summarize(cls.records, cls.pairs)

    def rows(self, metric, scope, policy):
        return [r for r in self.records if (r['metric'], r['scope'], r['policy']) == (metric, scope, policy)]

    def test_lambda_ratio_of_means_by_stratum_and_pooled_half_saturation(self):
        self.assertEqual(self.summary['independent_units'], 3)
        for scope in s.SCOPES:
            rows = self.rows('scaled_mae', scope, 'R')
            lam = self.summary['lambdas']['scaled_mae'][scope]['by_group']['R']
            self.assertAlmostEqual(lam['X']['ratio_of_means'], np.mean([r['sigma_X'] for r in rows])/np.mean([r['tau'] for r in rows]), places=10)
            self.assertEqual(lam['T_far']['per_record']['n'], 3)
            half = [r for q in s.HALF for r in self.rows('scaled_mae', scope, q)]
            pooled = self.summary['lambdas']['scaled_mae'][scope]['by_group']['saturation_half_pooled']
            self.assertAlmostEqual(pooled['XT_near']['ratio_of_means'],
                                   np.mean([r['sigma_XT_near'] for r in half])/np.mean([r['tau'] for r in half]), places=10)
            sat = self.summary['saturation']['scaled_mae'][scope]['X']
            self.assertEqual(sat['half_ratio_of_means'], pooled['X']['ratio_of_means'])
            low = self.rows('scaled_mae', scope, 'L')
            diffs = []
            for row in low:
                h = [r for r in half if r['world'] == row['world']]
                diffs.append(row['lambda_X']-np.mean([r['sigma_X'] for r in h])/np.mean([r['tau'] for r in h]))
            self.assertAlmostEqual(sat['L_minus_half_per_world']['mean'], float(np.mean(diffs)), places=10)
        near_far = self.summary['lambdas']['mae']['stratum_3']['T_near_minus_far_per_record']['Z']
        rows = self.rows('mae', 'stratum_3', 'Z')
        self.assertAlmostEqual(near_far['median'], float(np.median([r['lambda_T_near']-r['lambda_T_far'] for r in rows])), places=10)

    def test_captured_shares_and_sign_flips_for_single_policies_and_pairs(self):
        cell = self.summary['captured_shares']['scaled_mae']['overall']
        rows = self.rows('scaled_mae', 'overall', 'L')
        self.assertEqual(cell['single']['L']['Theta_near']['sign_flips'],
                         sum(np.sign(r['Theta_near']) != np.sign(r['tau']) for r in rows))
        self.assertAlmostEqual(cell['single']['L']['G']['share']['max'], max(r['Ghat']/r['tau'] for r in rows), places=10)
        pairs = [p for p in self.pairs if (p['metric'], p['scope'], p['pair']) == ('scaled_mae', 'overall', 'random')]
        self.assertAlmostEqual(cell['pairs']['random']['T_far']['share']['median'],
                               float(np.median([p['That_far_pair']/p['tau_pair'] for p in pairs])), places=10)
        self.assertEqual(set(cell['pairs']), {'complement', 'random'})
        checks = self.summary['identity_checks']
        self.assertEqual((checks['complement_max_abs_bG_sum'], checks['complement_max_abs_bTheta_sum']), (0.0, 0.0))
        self.assertLess(checks['max_identity_residual'], 1e-13)
        self.assertIsNone(self.summary['p_values'])
        self.assertIsNone(self.summary['confidence_intervals'])
        json.dumps(self.summary, allow_nan=False)


def fixture_predictions(world_key):
    with np.load(rt.ROOT/rt.DATA/world_key/'evaluation.npz', allow_pickle=False) as z:
        targets = rt.evaluation_targets({k: z[k] for k in z.files})
    rng = np.random.default_rng(int(world_key[-2:]))
    return {model: (targets*rng.uniform(.6, 1.4, targets.shape)+i).astype(np.float32) for i, model in enumerate(rt.MODELS)}


class DeliveryFixture:
    def __init__(self, base):
        self.base = Path(base).resolve()
        self.release = dict(bundle=dict(file=an.Path(rt.ROOT).name+'.zip', bytes=1234, sha256='e'*64),
                            source_files={rel: an.record(rt.ROOT/rel) for rel in an.KEY_SOURCES})
        self.roots = {w: self.worker(w) for w in an.WORKERS}

    def worker(self, worker):
        config_path = rt.ROOT/rt.CONFIGS[worker-1]
        config = rt.validate_execution_config(config_path)
        run_id = config['run_prefix']+'artificial'
        root = self.base/run_id
        files = {}

        def put(relative, payload):
            path = root/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            files[relative] = dict(bytes=len(payload), sha256=sha(payload), source_stable_during_copy=True)

        def put_json(relative, value):
            put(relative, (json.dumps(value, indent=2)+'\n').encode())
        gpu = rt.ALLOWED_GPUS[worker-1]
        put_json('package_receipt.json', dict(zip=self.release['bundle'], source_files=self.release['source_files'], run_id=run_id))
        put_json('engineering_gate_summary.json', dict(status='passed', model=rt.MODEL['id'], revision=rt.MODEL['revision'],
                 base_initial_state_sha256=rt.BASE_SHA, base_final_state_sha256=rt.BASE_SHA, scientific_C_E_experiment=False))
        put('08_engineering_b8_gate.log', b'artificial log\n')
        hashes = dict(execution_config_sha256=an.record(config_path)['sha256'], runner_sha256=an.record(rt.ROOT/an.RUNNER)['sha256'],
                      aggregator_sha256=an.record(rt.ROOT/an.AGGREGATOR)['sha256'])
        rows = []
        for w in config['worlds']:
            key = w['world_key']
            provenance, weights = {}, {}
            for model, median in fixture_predictions(key).items():
                buffer = io.BytesIO()
                np.savez(buffer, median=median)
                payload = buffer.getvalue()
                put(f'scientific/{key}/evaluation/{model}/predictions.npz', payload)
                provenance[model] = dict(path=f'evaluation/{model}/predictions.npz', bytes=len(payload), sha256=sha(payload),
                    source='fresh_frozen_base_evaluation' if model == 'F' else 'fresh_audited_policy_training_and_evaluation')
            for policy in rt.POLICIES:
                payload = f'artificial weights {key} {policy}'.encode()
                files[f'scientific/{key}/arms/{policy}/final_model/model.safetensors'] = dict(bytes=len(payload), sha256=sha(payload),
                                                                                                   source_stable_during_copy=True)
                weights[policy] = dict(bytes=len(payload), sha256=sha(payload))
            row = dict(status='passed', world_key=key, world_id=w['world_id'], world=w['world'], worker_id=worker,
                       training_seed=w['training_seed'], arm_order=w['arm_order'], batch_run_id=run_id, batch_gpu_name=gpu,
                       base_initial_state_sha256=rt.BASE_SHA, base_model_id=rt.MODEL['id'], base_revision=rt.MODEL['revision'],
                       effect_metrics_computed=False, scoring_deferred_until_both_workers_locally_validated=True,
                       actual_canonical_windows_per_policy=dict(rt.CANONICAL_DOSE),
                       actual_optimizer_updates_per_policy={q: 96 for q in rt.POLICIES},
                       actual_evaluation_forwards_per_model={q: 24 for q in rt.MODELS},
                       prediction_provenance=provenance, final_weight_files=weights, **hashes)
            put_json(f'scientific/{key}/completion.json', row)
            put_json(f'scientific/{key}/result.json', row)
            rows.append(row)
        put_json('scientific/batch_result.json', dict(status='passed', worker_id=worker, batch_run_id=run_id, world_count=4,
            completed_worlds=4, world_order=config['world_order'], new_policy_count=20, evaluation_model_count=24,
            actual_total_optimizer_updates=1920, actual_total_evaluation_forwards=576, actual_total_canonical_windows=1248,
            final_weight_files=20, effect_metrics_computed=False, comparison_metrics_computed=False, awaiting_peer_and_local_audit=True,
            scoring_deferred_until_both_workers_locally_validated=True, batch_gpu_name=gpu, worlds=rows, **hashes))
        backup = dict(run_id=run_id, files=files, execution_complete=True, scientific_result_passed=True, copy_readback_passed=True,
                      final_full_readback_passed=True, scientific_stage_attempted=True, scientific_training_started=True,
                      worker_id=worker, effect_metrics_computed=False, awaiting_peer_and_local_audit=True, resume_supported=False,
                      completed_worlds=config['world_order'], world_full_readback_passed=config['world_order'])
        (root/'backup_manifest.json').write_text(json.dumps(backup, indent=2))
        return root

    def analyze(self, **kwargs):
        with patch.object(an, 'release_manifest', return_value=self.release):
            return an.analyze(self.roots, **kwargs)

    def rewrite(self, worker, relative, change):
        """Change a delivered JSON file and keep the backup manifest consistent (a coherent but wrong delivery)."""
        root = self.roots[worker]
        value = json.loads((root/relative).read_text())
        change(value)
        payload = (json.dumps(value, indent=2)+'\n').encode()
        (root/relative).write_bytes(payload)
        backup = json.loads((root/'backup_manifest.json').read_text())
        backup['files'][relative] = dict(bytes=len(payload), sha256=sha(payload), source_stable_during_copy=True)
        (root/'backup_manifest.json').write_text(json.dumps(backup, indent=2))


class AnalyzerDeliveryContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = DeliveryFixture(self.tmp.name)

    def test_complete_artificial_deliveries_are_scored_and_outputs_never_overwritten(self):
        result, records, pairs = self.fixture.analyze()
        self.assertEqual(result['status'], 'passed_block1_descriptive_scoring')
        self.assertEqual((result['record_count'], result['pair_record_count']), (320, 160))
        self.assertEqual(result['summary']['independent_units'], 8)
        self.assertEqual(sorted(result['inputs']), [f'world_{w:02d}' for w in range(1, 9)])
        self.assertEqual({d['batch_gpu_name'] for d in result['deliveries'].values()}, set(rt.ALLOWED_GPUS))
        self.assertEqual([d['local_weights_verified'] for d in result['deliveries'].values()], [0, 0])
        checks = result['summary']['identity_checks']
        self.assertEqual((checks['complement_max_abs_bG_sum'], checks['complement_max_abs_bTheta_sum']), (0.0, 0.0))
        self.assertLess(checks['max_identity_residual'], 1e-12)
        self.assertEqual(result['preregistered_analysis'], rt.read_json(rt.ROOT/rt.DESIGN)['analysis_preregistered'])
        self.assertIsNone(result['p_values'])
        base = Path(self.tmp.name)
        outputs = (base/'result.json', base/'records.csv', base/'pairs.csv')
        an.write_outputs(result, records, pairs, *outputs)
        with outputs[1].open() as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual(len(table), 320)
        self.assertEqual(tuple(table[0]), s.RECORD_FIELDS)
        self.assertEqual(json.loads(outputs[0].read_text())['record_count'], 320)
        with self.assertRaisesRegex(RuntimeError, 'refuse to overwrite'):
            an.write_outputs(result, records, pairs, *outputs)

    def test_local_weights_are_rehashed_when_present(self):
        root = self.fixture.roots[2]
        relative = 'scientific/world_06/arms/R/final_model/model.safetensors'
        target = root/relative
        target.parent.mkdir(parents=True)
        target.write_bytes(b'artificial weights world_06 R')
        result, _, _ = self.fixture.analyze()
        self.assertEqual(result['deliveries']['2']['local_weights_verified'], 1)
        target.write_bytes(b'corrupted weights')
        with self.assertRaisesRegex(RuntimeError, 'Changed or missing payload'):
            self.fixture.analyze()

    def test_corrupted_missing_or_relabelled_predictions_are_rejected(self):
        root = self.fixture.roots[1]
        path = root/'scientific/world_03/evaluation/Z/predictions.npz'
        original = path.read_bytes()
        path.write_bytes(original[:-1]+bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(RuntimeError, 'Changed or missing payload'):
            self.fixture.analyze()
        path.write_bytes(original)
        path.unlink()
        with self.assertRaisesRegex(RuntimeError, 'Changed or missing payload'):
            self.fixture.analyze()
        path.write_bytes(original)
        self.fixture.rewrite(1, 'scientific/batch_result.json',
                             lambda v: v['worlds'][2]['prediction_provenance']['Z'].update(source='historical_prediction'))
        with self.assertRaises(RuntimeError):
            self.fixture.analyze()

    def test_scored_early_incomplete_or_foreign_deliveries_are_rejected(self):
        cases = [(1, 'scientific/batch_result.json', lambda v: v.update(effect_metrics_computed=True)),
                 (2, 'scientific/batch_result.json', lambda v: v.update(actual_total_optimizer_updates=1919)),
                 (1, 'engineering_gate_summary.json', lambda v: v.update(model='autogluon/chronos-2-synth')),
                 (2, 'package_receipt.json', lambda v: v['zip'].update(sha256='0'*64))]
        for worker, relative, change in cases:
            fixture = DeliveryFixture(Path(self.tmp.name)/relative.replace('/', '_')/str(worker))
            fixture.rewrite(worker, relative, change)
            with self.assertRaises(RuntimeError, msg=relative):
                fixture.analyze()
        backup_path = self.fixture.roots[2]/'backup_manifest.json'
        backup = json.loads(backup_path.read_text())
        backup['files'].pop('scientific/world_08/arms/L/final_model/model.safetensors')
        backup_path.write_text(json.dumps(backup))
        with self.assertRaisesRegex(RuntimeError, 'weight inventory'):
            self.fixture.analyze()
        with self.assertRaisesRegex(RuntimeError, 'Exactly both'):
            with patch.object(an, 'release_manifest', return_value=self.fixture.release):
                an.analyze({1: self.fixture.roots[1]})
        with self.assertRaisesRegex(RuntimeError, 'run identity'):
            with patch.object(an, 'release_manifest', return_value=self.fixture.release):
                an.analyze({1: self.fixture.roots[2], 2: self.fixture.roots[1]})

    def test_deep_reverify_reruns_the_frozen_aggregator_per_world(self):
        import aggregate_real_exposure_worker_v01 as aggregator
        seen = []

        def fake(results_dir, config_path, key, require_saved=False):
            seen.append((Path(results_dir).parent.name[:26], key, require_saved))
            return json.loads((Path(results_dir)/key/'completion.json').read_text())
        with patch.object(aggregator, 'verify_world', side_effect=fake):
            result, _, _ = self.fixture.analyze(deep_reverify=True)
        self.assertEqual(len(seen), 8)
        self.assertTrue(all(flag for _, _, flag in seen))
        self.assertTrue(all(d['deep_reverified'] for d in result['deliveries'].values()))


if __name__ == '__main__':
    unittest.main()
