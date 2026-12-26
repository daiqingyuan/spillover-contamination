"""Observed E/F diagnostics, with no C prediction or reference-effect input.

Dispersion and single-unit deletion are descriptive, not sampling inference.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'protocol/no_c_feasibility_v01.json'
PLAN_SHA = '2b017199f7ad75b9806f779197e01268a7a4a48437c596731fc6628dad33e4f2'
OUTPUT = ROOT/'evidence/NO_C_OBSERVABLE_DIAGNOSTICS_v01.json'
FAMILIES = ['ar1', 'weekly', 'level_shift', 'variance_shift']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def contrast(x, z, families, keep=None):
    if keep is None:
        keep = np.ones(len(x), dtype=bool)
    differences = []
    for family in FAMILIES:
        ids = (families == family) & keep
        differences.append(float(x[ids & (z == 1)].mean() - x[ids & (z == 0)].mean()))
    return math.fsum(differences)/4


def observed_record(g_pre, g_post, assignment, family):
    pre = np.asarray(g_pre, dtype=np.float64)
    post = np.asarray(g_post, dtype=np.float64)
    z = np.asarray(assignment)
    families = np.asarray(family)
    require(pre.shape == post.shape == z.shape == families.shape == (64,), 'Expected 64 unit vectors')
    require(np.isfinite(pre).all() and np.isfinite(post).all(), 'Non-finite observed gap')
    require(np.isin(z, [0, 1]).all() and set(families.tolist()) == set(FAMILIES), 'Invalid groups/families')
    x = pre-post
    family_contrasts = {}
    within = []
    between = []
    pooled = []
    for label in FAMILIES:
        ids = families == label
        require(np.count_nonzero(ids) == 16 and np.sum(z[ids]) == 8, 'Expected 16 units, 8 per group in each family')
        target = x[ids & (z == 1)]
        sentinel = x[ids & (z == 0)]
        d = float(target.mean()-sentinel.mean())
        family_contrasts[label] = d
        within.append(float(7*(np.var(target, ddof=1)+np.var(sentinel, ddof=1))/960))
        between.append(4*d*d/960)
        pooled.append(float(np.var(x[ids], ddof=1)/64))
    dispersion2 = math.fsum(pooled)
    within_total = math.fsum(within)
    between_total = math.fsum(between)
    require(abs(dispersion2-within_total-between_total) <= 1e-12*max(1, dispersion2), 'Dispersion decomposition mismatch')
    theta = contrast(x, z, families)
    deleted = []
    for unit in range(64):
        keep = np.ones(64, dtype=bool)
        keep[unit] = False
        deleted.append(contrast(x, z, families, keep))
    strict_flips = sum((value < 0 < theta) or (theta < 0 < value) for value in deleted)
    return dict(theta_E=theta, dispersion_squared=dispersion2, dispersion_score=math.sqrt(dispersion2),
        within_group_component=within_total, between_group_component=between_total,
        between_group_share=between_total/dispersion2 if dispersion2 > 0 else None,
        family_contrasts=family_contrasts, unit_x=x.tolist(), g_pre=pre.tolist(), g_post=post.tolist(),
        assignment=z.tolist(), family=families.tolist(),
        loo=dict(values=deleted, minimum=min(deleted), maximum=max(deleted),
                 max_absolute_change=max(abs(value-theta) for value in deleted),
                 strict_sign_flip_count=int(strict_flips), exact_zero_count=sum(value == 0 for value in deleted),
                 full_theta_is_zero=theta == 0),
        zero_crossing_budget=abs(theta))


def calculate():
    require(sha(PLAN) == PLAN_SHA, 'Plan changed')
    plan = read(PLAN)
    for path, fingerprint in plan['input_sha256'].items():
        require(sha(ROOT/path) == fingerprint, 'Input changed: '+path)
    batch = read(ROOT/'protocol/controlled_replication_v01.json')
    backup = read(ROOT/'evidence/colab_replication_completed_v01/backup_manifest.json')
    require(backup['run_id'] == plan['source_run_id'] and backup['final_full_readback_passed'], 'Backup mismatch')
    worlds_by_key = {row['world_key']: row for row in batch['worlds']}
    worlds = []
    for key in plan['world_keys']:
        row = worlds_by_key[key]
        data = ROOT/row['dataset_dir']
        schedule = read(data/'schedule.json')
        with np.load(data/'evaluation.npz', allow_pickle=False) as archive:
            ev = {name: archive[name].copy() for name in archive.files}
        z = ev['assigned_target']
        families = np.array([unit['family'] for unit in schedule['units']])
        require(np.array_equal(z, [unit['assigned_target'] for unit in schedule['units']]) and
                np.array_equal([unit['unit_id'] for unit in schedule['units']], np.arange(64)), 'Unit order mismatch')
        targets = np.stack([ev['pre_target'], ev['post_target']])
        scale = ev['scale_lag7_fixed_pre_context']
        require(targets.shape == (2, 64, 16) and targets.dtype == np.float32 and np.isfinite(targets).all(), 'Invalid targets')
        require(scale.shape == (64,) and scale.dtype == np.float32 and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid frozen scale')
        reconstructed = np.mean(np.abs(ev['pre_context'][:, 7:]-ev['pre_context'][:, :-7]), axis=1).astype(np.float32)
        require(np.array_equal(scale, reconstructed), 'Scale construction changed')
        losses = {}
        for model in ['E', 'F']:
            relative = 'scientific/'+key+'/evaluation/'+model+'_predictions.npz'
            path = ROOT/'evidence/colab_replication_completed_v01'/relative
            require(sha(path) == backup['files'][relative]['sha256'], 'Native prediction fingerprint mismatch')
            with np.load(path, allow_pickle=False) as archive:
                require(set(archive.files) == {'median'}, 'Prediction keys changed')
                prediction = archive['median'].copy()
            require(prediction.shape == targets.shape and prediction.dtype == np.float32 and np.isfinite(prediction).all(), 'Invalid native prediction')
            losses[model] = np.mean(np.abs(prediction.astype(np.float64)-targets.astype(np.float64)), axis=2)
        metrics = {}
        for metric in plan['metrics']:
            divisor = scale.astype(np.float64)[None, :] if metric == 'scaled_mae' else 1.
            gaps = (losses['E']/divisor)-(losses['F']/divisor)
            metrics[metric] = observed_record(gaps[0], gaps[1], z, families)
        worlds.append(dict(world_key=key, metrics=metrics))
    return dict(status='completed_posthoc_E_F_only_observed_diagnostics', created_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=PLAN_SHA, script_sha256=sha(__file__), source_run_id=plan['source_run_id'],
        posthoc=True, independent_confirmation=False, prediction_arms_read=['E', 'F'],
        oracle_effect_file_read=False, C_predictions_read=False, new_model_execution=False,
        new_data_generated=False, research_label_reassignment=False, confidence_intervals=None, p_values=None,
        worlds=worlds, input_sha256=plan['input_sha256'],
        interpretation='Fixed-output heterogeneity, observed-unit deletion sensitivity, and algebraic budget threshold only. D_E is not an E standard error. Deletion does not undo training exposure. No justified error budget is inferred.')


if __name__ == '__main__':
    require(not OUTPUT.exists(), 'Refusing to overwrite completed observable diagnostics')
    result = calculate()
    with OUTPUT.open('x') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': result['status'], 'worlds': len(result['worlds']), 'output': str(OUTPUT),
                      'plan_sha256': PLAN_SHA, 'output_sha256': sha(OUTPUT)}, indent=2))
