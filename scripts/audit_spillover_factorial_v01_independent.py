"""Independent native-prediction reconstruction of the complete frozen design.

No released runner, scorer or factorial analyzer is imported. Contrast-weight
loss algebra is reused only from the independent audit, then factorial effects
are reconstructed with array axes and a fixed contrast matrix.
"""
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
import audit_confirmation_effects_v02 as algebra

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/SPILLOVER_FACTORIAL_INDEPENDENT_AUDIT_v01.json'
INPUTS = {}
MODELS = ('F', 'C', 'E_original', 'E_complement', 'E_random')
POLICIES = MODELS[2:]
GROUPS = ('overall', 'ar1', 'weekly', 'level_shift', 'variance_shift')
METRICS = ('scaled_mae', 'mae')
TIMES = ('low', 'high')
METHODS = ('complement', 'random')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    data = path.read_bytes()
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def arrays(path):
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k].copy() for k in a.files}


def direction(x):
    return 'lower_error' if x < 0 else 'higher_error' if x > 0 else 'tie'


def rms(x):
    a = np.asarray(x, dtype=np.float64)
    return float(np.linalg.norm(a) / np.sqrt(a.size))


def csv_out(name, rows):
    with (ROOT / 'evidence' / name).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    require(not OUT.exists(), 'Preserve completed independent audit')
    fixtures = algebra.self_tests()
    # Analytic factorial contrasts on an additive plus interaction fixture.
    contrast = np.array([[-.5, -.5, .5, .5], [-.5, .5, -.5, .5], [1., -1., -1., 1.]])
    require(np.array_equal(contrast @ np.array([1., 4., 3., 10.]), [4., 5., 4.]), 'Factorial contrast fixture')
    require(direction(-1.) == 'lower_error' and direction(0.) == 'tie' and direction(1.) == 'higher_error', 'Sign fixture')
    fixtures += ['additive_and_interaction_contrasts', 'strict_primary_direction']
    released = read(ROOT / 'evidence/SPILLOVER_FACTORIAL_RESULT_v01.json')
    require(released['status'] == 'passed_complete_factorial_analysis', 'Missing completed factorial output')
    require(released['gpu'] == 'NVIDIA A100-SXM4-80GB', 'Combined hardware mismatch')
    published_source = ROOT / 'scripts/analyze_spillover_factorial_v01.py'
    require(hashlib.sha256(published_source.read_bytes()).hexdigest() == released['source_sha256'], 'Factorial source changed')
    records, metadata, baselines, run_ids = {}, {}, {}, []
    native_scalars = 0
    for part in (1, 2):
        run = ROOT / f'evidence/colab_spillover_part{part}_completed_v01'
        config = read(ROOT / f'protocol/spillover_execution_v01_part{part}.json')
        integrity = read(ROOT / f'evidence/SPILLOVER_PART{part}_RESULT_INTEGRITY_v01.json')
        numeric = read(ROOT / f'evidence/SPILLOVER_PART{part}_EFFECT_AUDIT_v01.json')
        require(integrity['status'] == 'passed_independent_local_nonweight_and_runtime_evidence_integrity', 'Part integrity failed')
        require(numeric['status'] == f'passed_independent_part{part}_score_reconstruction', 'Part numeric audit failed')
        backup = read(run / 'backup_manifest.json')
        batch = read(run / 'scientific/batch_result.json')
        require(backup['final_full_readback_passed'] is True and backup['scientific_result_passed'] is True, 'Incomplete backup')
        require(batch['part_id'] == part and batch['batch_run_id'] == integrity['run_id'] == numeric['run_id'] == backup['run_id'], 'Part identity mismatch')
        require(batch['batch_gpu_name'] == released['gpu'] and batch['final_factorial_analysis'] is False, 'Part hardware or scoring scope')
        run_ids.append(batch['batch_run_id'])
        for row in config['worlds']:
            key, base, g = row['world_key'], row['base_world'], row['group_level']
            require((base, g) not in metadata, 'Duplicate base/G cell')
            metadata[base, g] = row
            folder = run / 'scientific' / key
            data = ROOT / row['dataset_dir']
            saved = read(folder / 'result.json')
            require(saved == next(w for w in batch['worlds'] if w['world_key'] == key), 'Embedded world mismatch')
            require(all(saved[k] == row[k] for k in ('base_world', 'group_level', 'part_id', 'world_id')), 'World identity mismatch')
            ev = arrays(data / 'evaluation.npz')
            assignment = arrays(data / 'assignments.npz')
            masks = {'E_original': assignment['original_Z'], 'E_complement': assignment['E_complement'], 'E_random': assignment['E_random']}
            require(np.array_equal(masks['E_complement'], 1 - masks['E_original']), 'Complement mismatch')
            require(all(np.all(x.reshape(32, 2).sum(axis=1) == 1) for x in masks.values()), 'Twin-pair assignment mismatch')
            invariant = (row['data_seed'], row['training_seed'], {k: v.tobytes() for k, v in masks.items()})
            if base in baselines:
                require(invariant == baselines[base], 'Paired G seeds or assignments differ')
            else:
                baselines[base] = invariant
            units = read(data / 'C/schedule.json')['units']
            families = np.array([u['family'] for u in units])
            target = np.stack([ev[p + '_target'] for p in ('pre', 'post', 'repeat')])
            scale = ev['scale_lag7_fixed_pre_context'].astype(np.float64)
            require(target.dtype == np.float32 and target.shape == (3, 64, 16) and np.isfinite(target).all(), 'Native target')
            require(scale.shape == (64,) and np.isfinite(scale).all() and (scale > 0).all(), 'Scale')
            losses = {}
            for model in MODELS:
                path = folder / 'evaluation' / model / 'predictions.npz'
                content = path.read_bytes()
                pin = backup['files'][str(path.relative_to(run))]
                require(len(content) == pin['bytes'] and hashlib.sha256(content).hexdigest() == pin['sha256'], 'Prediction backup differs')
                pred = arrays(path)['median']
                require(pred.dtype == np.float32 and pred.shape == (3, 64, 16) and np.isfinite(pred).all(), 'Native predictions')
                native_scalars += pred.size
                loss = np.abs(pred.astype(np.float64) - target.astype(np.float64)).mean(axis=2, dtype=np.float64)
                losses[model] = {'mae': loss, 'scaled_mae': loss / scale[None, :]}
            for t, ti in zip(TIMES, (1, 2)):
                computed = {'overall': {}, 'family_descriptive': {f: {} for f in GROUPS[1:]}}
                for metric in METRICS:
                    loss = {m: losses[m][metric][[0, ti]] for m in MODELS}
                    for group in GROUPS:
                        ids = np.arange(64) if group == 'overall' else np.flatnonzero(families == group)
                        value = algebra.score(loss, masks, ids)
                        if group == 'overall':
                            value['per_unit_losses'] = {m: loss[m].tolist() for m in MODELS}
                            computed['overall'][metric] = value
                        else:
                            computed['family_descriptive'][group][metric] = value
                        records[base, g, t, group, metric] = value
                algebra.compare(computed, saved['condition_scores'][t], key + '/' + t)
    bases = sorted(baselines)
    require(bases == [f'base_{i:02}' for i in range(1, 9)] and len(metadata) == 16, 'Eight complete bases required')
    require(set(metadata) == {(b, g) for b in bases for g in (0, 1)}, 'Incomplete paired G cells')
    require(run_ids == released['source_run_ids'] and native_scalars == 245760, 'Combined source identity/count')
    outputs, grid_rows, world_rows, activation_rows = {}, [], [], []
    for group in GROUPS:
        outputs[group] = {}
        for metric in METRICS:
            get = lambda b, g, t: records[b, g, t, group, metric]
            # Axes are base, G, T, policy/method.
            biases = np.array([[[[get(b, g, t)['pairs'][m]['audit_bias'] for m in METHODS] for t in TIMES] for g in (0, 1)] for b in bases])
            cross_pre = np.array([[[[get(b, g, t)['policies'][p]['cross_pre_effect'] for p in POLICIES] for t in TIMES] for g in (0, 1)] for b in bases])
            own_post = np.array([[[[get(b, g, t)['policies'][p]['own_post_effect'] for p in POLICIES] for t in TIMES] for g in (0, 1)] for b in bases])
            require(np.array_equal(cross_pre[:, :, 0], cross_pre[:, :, 1]), 'T changed shared pre effects')
            kg = np.linalg.norm(cross_pre[:, :, 0], axis=-1) / np.sqrt(3.)
            kt = np.linalg.norm(own_post, axis=-1) / np.sqrt(3.)
            ag = kg[:, 1] - kg[:, 0]
            at = (kt[:, :, 1] - kt[:, :, 0]).mean(axis=1)
            ag_mean, at_mean = float(ag.mean()), float(at.mean())
            activated = ag_mean > 0 and at_mean > 0
            high_d = float((biases[:, 1, 1, 0] ** 2 - biases[:, 1, 1, 1] ** 2).mean())
            grid = {}
            for g in (0, 1):
                for ti, t in enumerate(TIMES):
                    values = [get(b, g, t) for b in bases]
                    summary = algebra.summarize(values)
                    summary['inference_scope'] = 'Eight base worlds; G, T, families and policies are dependent within each base world. No statistical confirmation.'
                    grid[f'G{g}_T{t}'] = summary
                    errors = biases[:, g, ti, :]
                    row = dict(group=group, metric=metric, G=g, T=t, n_base_worlds=8,
                        complement_rmse=rms(errors[:, 0]), random_rmse=rms(errors[:, 1]),
                        D=float(np.mean(errors[:, 0] ** 2 - errors[:, 1] ** 2)),
                        complement_smaller=int(np.sum(np.abs(errors[:, 0]) < np.abs(errors[:, 1]))),
                        ties=int(np.sum(np.abs(errors[:, 0]) == np.abs(errors[:, 1]))),
                        complement_larger=int(np.sum(np.abs(errors[:, 0]) > np.abs(errors[:, 1]))))
                    row['rmse_reduction_percent'] = 100 * (1 - row['complement_rmse'] / row['random_rmse']) if row['random_rmse'] else None
                    row['finite_reference_difference_rms'] = rms([v['comparison']['finite_reference_difference_complement_minus_random'] for v in values])
                    for method in METHODS:
                        ps = [v['pairs'][method] for v in values]
                        theta = np.array([p['common_C_component'] for p in ps])
                        remainder = np.array([p['mean_r'] for p in ps])
                        row[method + '_background_rms'] = rms(theta)
                        row[method + '_remainder_rms'] = rms(remainder)
                        row[method + '_background_remainder_cross_term'] = float(2 * np.mean(theta * remainder))
                        row[method + '_opposite_sign_count'] = sum(p['strict_opposite_point_sign'] for p in ps)
                        algebra.near(row[method + '_rmse'] ** 2, float(np.mean(theta ** 2) + np.mean(remainder ** 2) + 2 * np.mean(theta * remainder)), 'MSE decomposition')
                    grid_rows.append(row)
                    for b, value in zip(bases, values):
                        w = dict(base_world=b, world_key=metadata[b, g]['world_key'], group=group, metric=metric, G=g, T=t,
                            D=value['comparison']['squared_error_difference_complement_minus_random'])
                        for method in METHODS:
                            for k in ('audit_estimate', 'own_exposed_policy_average_effect', 'audit_bias', 'common_C_component', 'mean_r', 'cross_pre_policy_average_effect', 'directed_post_effect', 'strict_opposite_point_sign'):
                                w[method + '_' + k] = value['pairs'][method][k]
                        world_rows.append(w)
            contrasts = {}
            for mi, method in enumerate(METHODS):
                values = (biases[:, :, :, mi] ** 2).reshape(8, 4) @ contrast.T
                contrasts[method] = [dict(base_world=b, G=float(v[0]), T=float(v[1]), interaction=float(v[2])) for b, v in zip(bases, values)]
            bounds = []
            for b in bases:
                for g in (0, 1):
                    for t in TIMES:
                        value = get(b, g, t)
                        parts = np.array([[value['policies'][p][k] for k in ('cross_pre_effect', 'own_post_effect', 'cross_post_effect')] for p in ('E_original', 'E_complement')])
                        bound = float(np.abs(parts).sum(axis=1).mean())
                        actual = abs(value['pairs']['complement']['audit_bias'])
                        require(actual <= bound + 2e-12 * max(1., bound), 'Remainder bound violation')
                        bounds.append(dict(base_world=b, G=g, T=t, absolute_bias=actual, bound=bound))
            output = dict(grid=grid, activation=dict(A_G=ag_mean, A_T=at_mean, A_G_by_base=ag.tolist(), A_T_by_base=at.tolist(), both_activated=activated,
                interpretation='pressure_activated' if activated else 'pressure_not_activated'), high_high_D=high_d, direction=direction(high_d), paired_factor_contrasts=contrasts, remainder_bounds=bounds)
            outputs[group][metric] = output
            algebra.compare(output, released['results'][group][metric], group + '/' + metric)
            for bi, b in enumerate(bases):
                activation_rows.append(dict(group=group, metric=metric, base_world=b, A_G=float(ag[bi]), A_T=float(at[bi]),
                    K_G_low=float(kg[bi, 0]), K_G_high=float(kg[bi, 1]),
                    K_T_low_mean_G=float(kt[bi, :, 0].mean()), K_T_high_mean_G=float(kt[bi, :, 1].mean())))
    main_result = outputs['overall']['scaled_mae']
    primary = dict(metric='scaled_mae', condition='G=.95,T=.95', value=main_result['high_high_D'], direction=main_result['direction'],
        pressure_activated=main_result['activation']['both_activated'], bounded_stress_advantage=main_result['activation']['both_activated'] and main_result['high_high_D'] < 0)
    algebra.compare(primary, released['primary'], 'primary')
    require(all(released[k] is None for k in ('confidence_intervals', 'p_values', 'power')), 'Unexpected inference')
    require(released['old_worlds_pooled'] == 0 and released['statistical_confirmation_claimed'] is False, 'Pooled/unplanned claim')
    require(not any(n in sys.modules for n in ('torch', 'analyze_spillover_factorial_v01', 'aggregate_spillover_stress_v01', 'complement_policy_scoring_v01')), 'Released scorer/model runtime imported')
    for name, rows in [('SPILLOVER_FACTORIAL_GRID_v01.csv', grid_rows), ('SPILLOVER_FACTORIAL_WORLDS_v01.csv', world_rows), ('SPILLOVER_FACTORIAL_ACTIVATION_v01.csv', activation_rows)]:
        csv_out(name, rows)
    result = dict(status='passed_independent_complete_factorial_reconstruction', verified_utc=datetime.now(timezone.utc).isoformat(),
        source_run_ids=run_ids, independent_base_worlds=8, training_cells=16, factorial_conditions=32,
        native_prediction_arrays=80, native_prediction_scalars=native_scalars, checks=dict(algebra.CHECKS), fixtures_passed=fixtures,
        grid_table_rows=len(grid_rows), world_table_rows=len(world_rows), activation_table_rows=len(activation_rows),
        primary=primary, overall_grid=[r for r in grid_rows if r['group'] == 'overall'],
        new_model_execution=False, released_scorer_or_factorial_imported=False, old_worlds_pooled=0, confidence_intervals=None, p_values=None, power=None,
        finite_reference_scope='Each pair has its own finite policy reference; RMSE reduction is audit deviation reduction, not forecasting accuracy gain.',
        input_sha256=INPUTS, audit_source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), ROOT / 'scripts/audit_confirmation_effects_v02.py']})
    with OUT.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_sha256', 'audit_source_sha256', 'overall_grid')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
