"""Post-hoc feasibility: observable correction first, C reference evaluation second.

Only saved arrays are scored. No model runtime, fitting, resampling, or new data
generation is used. Each stage creates new artifacts and refuses to overwrite.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = 'protocol/spillover_correction_feasibility_v01.json'
PLAN_SHA = 'a74327c234c9904f6ecb5c7938a1f6b4fdc1c92c44c87b681984a344e6e3ceb8'
GROUPS = ('overall', 'ar1', 'weekly', 'level_shift', 'variance_shift')
METRICS = ('scaled_mae', 'mae')
OBS = 'evidence/SPILLOVER_CORRECTION_OBSERVABLE_v01.json'
OUT = 'evidence/SPILLOVER_CORRECTION_RESULT_v01.json'
INPUTS = {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def track(relative):
    path = ROOT / relative
    INPUTS[str(path.relative_to(ROOT))] = digest(path)
    return path


def read(relative):
    return json.loads(track(relative).read_text())


def arrays(relative):
    with np.load(track(relative), allow_pickle=False) as a:
        return {key: a[key].copy() for key in a.files}


def write(relative, value):
    with (ROOT / relative).open('x') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')


def csv_write(relative, rows):
    with (ROOT / relative).open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rms(values):
    a = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(a * a)))


def prediction(row, name):
    return arrays(f"evidence/colab_spillover_part{row['part_id']}_completed_v01/scientific/{row['world_key']}/evaluation/{name}/predictions.npz")['median']


def native_loss(pred, target):
    assert pred.shape == target.shape == (3, 64, 16)
    assert pred.dtype == target.dtype == np.float32
    assert np.isfinite(pred).all() and np.isfinite(target).all()
    return np.abs(pred.astype(np.float64) - target.astype(np.float64)).mean(axis=2)


def setup():
    assert digest(ROOT / PLAN) == PLAN_SHA
    plan = read(PLAN)
    design = read('protocol/spillover_design_v01.json')
    assert plan['existing_results_already_seen'] and not plan['independent_validation_claimed']
    return plan, design


def observable():
    plan, design = setup()
    rows = []
    for world in design['worlds']:
        data = world['dataset_dir']
        ev = arrays(data + '/evaluation.npz')
        z = arrays(data + '/assignments.npz')['original_Z'].astype(np.float64)
        family = np.array(read(data + '/world_metadata.json')['family_labels'])
        target = np.stack([ev[p + '_target'] for p in ('pre', 'post', 'repeat')])
        a, b = [native_loss(prediction(world, name), target) for name in ('E_original', 'E_complement')]
        for group in GROUPS:
            ids = np.arange(64) if group == 'overall' else np.flatnonzero(family == group)
            assert np.sum(z[ids]) == len(ids) / 2
            for metric in METRICS:
                scale = ev['scale_lag7_fixed_pre_context'].astype(np.float64) if metric == 'scaled_mae' else np.ones(64)
                q = np.mean((2*z[ids]-1)[None, :] * ((a-b)/scale[None, :])[:, ids], axis=1)
                for time, index in (('low', 1), ('high', 2)):
                    rows.append(dict(base_world=world['base_world'], world_key=world['world_key'],
                                     G=world['group_level'], T=time, group=group, metric=metric,
                                     original_audit=float(q[0]-q[index]), observable_post_correction=float(q[index]),
                                     pre_only_audit=float(q[0])))
    assert len(rows) == 320
    assert all('/evaluation/C/' not in p and '/evaluation/F/' not in p
               and '/evaluation/E_random/' not in p and not p.endswith('/result.json') for p in INPUTS)
    result = dict(status='computed_from_two_complementary_models_without_C_or_F',
                  created_utc=datetime.now(timezone.utc).isoformat(), post_hoc=True,
                  fitted_parameters=0, models_executed=0, observable_prediction_arrays=32,
                  rows=rows, input_sha256=INPUTS, script_sha256=digest(Path(__file__)),
                  scope='Candidate formula fixed after seeing prior results; C-free computation is not blind validation.')
    write(OBS, result)
    write('evidence/SPILLOVER_CORRECTION_OBSERVABLE_SEAL_v01.json',
          dict(created_utc=datetime.now(timezone.utc).isoformat(), sha256=digest(ROOT / OBS),
               reference_stage_started=False))
    print(json.dumps({'status': result['status'], 'rows': len(rows), 'input_files': len(INPUTS)}))


def evaluate():
    plan, design = setup()
    observable_result = read(OBS)
    seal = read('evidence/SPILLOVER_CORRECTION_OBSERVABLE_SEAL_v01.json')
    assert digest(ROOT / OBS) == seal['sha256']
    for path, expected in observable_result['input_sha256'].items():
        assert digest(ROOT / path) == expected, path
    obs_index = {(r['world_key'], r['T'], r['group'], r['metric']): r for r in observable_result['rows']}
    rows, errors = [], []
    for world in design['worlds']:
        data = world['dataset_dir']
        ev = arrays(data + '/evaluation.npz')
        mask = arrays(data + '/assignments.npz')['original_Z'].astype(bool)
        family = np.array(read(data + '/world_metadata.json')['family_labels'])
        target = np.stack([ev[p + '_target'] for p in ('pre', 'post', 'repeat')])
        loss = {name: native_loss(prediction(world, name), target) for name in ('C', 'E_original', 'E_complement')}
        saved = read(f"evidence/colab_spillover_part{world['part_id']}_completed_v01/scientific/{world['world_key']}/result.json")
        for group in GROUPS:
            ids = np.arange(64) if group == 'overall' else np.flatnonzero(family == group)
            own, other = ids[mask[ids]], ids[~mask[ids]]
            for metric in METRICS:
                scale = ev['scale_lag7_fixed_pre_context'].astype(np.float64) if metric == 'scaled_mae' else np.ones(64)
                a, b, c = [loss[k] / scale[None, :] for k in ('E_original', 'E_complement', 'C')]
                # Independent cell means, not the signed dot product used in stage one.
                own_loss = (a[:, own].mean(axis=1) + b[:, other].mean(axis=1)) / 2
                cross_loss = (a[:, other].mean(axis=1) + b[:, own].mean(axis=1)) / 2
                delta = float(own_loss[0] - c[0, ids].mean())
                cross = float(cross_loss[0] - c[0, ids].mean())
                for time, index in (('low', 1), ('high', 2)):
                    row = dict(obs_index[world['world_key'], time, group, metric])
                    q_pre = float(own_loss[0] - cross_loss[0])
                    q_post = float(own_loss[index] - cross_loss[index])
                    previous = saved['condition_scores'][time]
                    previous = previous['overall'][metric] if group == 'overall' else previous['family_descriptive'][group][metric]
                    pair = previous['pairs']['complement']
                    for x, y in [(q_pre, row['pre_only_audit']), (q_post, row['observable_post_correction']),
                                 (q_pre-q_post, row['original_audit']), (delta, pair['own_exposed_policy_average_effect']),
                                 (cross, pair['cross_pre_policy_average_effect']), (q_post, pair['directed_post_effect']),
                                 (row['original_audit'], pair['audit_estimate']),
                                 (row['pre_only_audit']-delta, -cross)]:
                        errors.append(abs(x-y))
                        assert abs(x-y) < 2e-12
                    row.update(reference=delta, cross_pre_spillover=cross,
                               original_bias=row['original_audit']-delta,
                               pre_only_bias=row['pre_only_audit']-delta)
                    rows.append(row)
    grid = []
    for group in GROUPS:
        for metric in METRICS:
            for g in (0, 1):
                for time in ('low', 'high'):
                    selected = sorted([r for r in rows if (r['group'], r['metric'], r['G'], r['T']) == (group, metric, g, time)], key=lambda r:r['base_world'])
                    assert len(selected) == 8
                    old = np.array([r['original_bias'] for r in selected])
                    new = np.array([r['pre_only_bias'] for r in selected])
                    ref = np.array([r['reference'] for r in selected])
                    entry = dict(group=group, metric=metric, G=g, T=time, n_base_worlds=8,
                                 original_rmse=rms(old), pre_only_rmse=rms(new),
                                 rmse_change_percent=100*(rms(new)/rms(old)-1),
                                 original_mean_absolute_error=float(np.abs(old).mean()), pre_only_mean_absolute_error=float(np.abs(new).mean()),
                                 original_mean_bias=float(old.mean()), pre_only_mean_bias=float(new.mean()),
                                 pre_only_better_worlds=int(np.sum(new**2 < old**2)),
                                 pre_only_worse_worlds=int(np.sum(new**2 > old**2)),
                                 original_opposite_sign_worlds=int(np.sum((ref+old)*ref < 0)),
                                 pre_only_opposite_sign_worlds=int(np.sum((ref+new)*ref < 0)),
                                 reference_mean=float(ref.mean()),
                                 pre_only_mean=float(np.mean([r['pre_only_audit'] for r in selected])),
                                 cross_pre_rmse=rms([r['cross_pre_spillover'] for r in selected]),
                                 directed_post_rmse=rms([r['observable_post_correction'] for r in selected]))
                    grid.append(entry)
    sensitivity = []
    for g in (0, 1):
        selected = [r for r in rows if (r['group'], r['metric'], r['G'], r['T']) == ('overall', 'scaled_mae', g, 'low')]
        for budget in plan['sensitivity_budgets_scaled_mae']:
            sensitivity.append(dict(G=g, budget=budget, n_base_worlds=8,
                                    references_in_assumption_interval=sum(abs(r['cross_pre_spillover']) <= budget for r in selected),
                                    intervals_excluding_zero=sum(abs(r['pre_only_audit']) > budget for r in selected)))
    result = dict(status='passed_post_hoc_observable_correction_reference_evaluation',
                  created_utc=datetime.now(timezone.utc).isoformat(), independent_base_worlds=8,
                  observable_seal_sha256=seal['sha256'], rows=rows, grid=grid, sensitivity=sensitivity,
                  checks=dict(numeric_comparisons=len(errors), maximum_absolute_difference=max(errors)),
                  parameter_fitting=False, model_execution=False, new_data_generation=False,
                  statistical_confirmation_claimed=False, reference_used_only_in_evaluation=True,
                  interpretation='Temporal contrast can be removed algebraically; remaining error is exactly negative cross-pre spillover. Pre-only is a simple baseline, not an identified new correction method.',
                  input_sha256=INPUTS, script_sha256=digest(Path(__file__)))
    csv_write('evidence/SPILLOVER_CORRECTION_WORLDS_v01.csv', rows)
    csv_write('evidence/SPILLOVER_CORRECTION_GRID_v01.csv', grid)
    write(OUT, result)
    print(json.dumps({'status':result['status'], 'checks':result['checks'],
                      'overall':[r for r in grid if r['group']=='overall']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['observable', 'evaluate'])
    args = parser.parse_args()
    (observable if args.stage == 'observable' else evaluate)()
