"""Independent NumPy recomputation of the first fixed C/E development result.

Reads saved native predictions only. No model, inference, training, resampling,
confidence intervals, p-values, or new development/holdout worlds are generated.
The original scoring module is deliberately not imported.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'evidence/colab_scientific_completed_v01'
DATA = ROOT / 'data/controlled/development_v01'
OUT = ROOT / 'evidence/CONTROLLED_SCIENTIFIC_EFFECT_RECOMPUTATION.json'
CELLS = ('target_pre', 'sentinel_pre', 'target_post', 'sentinel_post')
MODELS = ('F', 'C', 'E')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(x) for x in value.values())
    if isinstance(value, list):
        return all(finite_tree(x) for x in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def contrast(values):
    return values['target_pre'] - values['sentinel_pre'] - values['target_post'] + values['sentinel_post']


def cells_from_losses(losses, assignment, subset):
    cells = {}
    for model in MODELS:
        cells[model] = {}
        for period, index in [('pre', 0), ('post', 1)]:
            for label, z in [('target', 1), ('sentinel', 0)]:
                ids = np.flatnonzero(subset & (assignment == z))
                assert len(ids) > 0
                # Explicit unit summation, separate from the production scorer.
                cells[model][label + '_' + period] = float(sum(float(losses[model][index, i]) for i in ids) / len(ids))
    return cells


def derive(cells):
    differences = {cell: cells['E'][cell] - cells['C'][cell] for cell in CELLS}
    theta = {}
    for model in ('C', 'E'):
        gaps = {cell: cells[model][cell] - cells['F'][cell] for cell in CELLS}
        theta[model] = contrast(gaps)
    ref = differences['target_pre']
    components = {'clean_comparison': theta['C'], 'sentinel_pre': -differences['sentinel_pre'],
                  'target_post': -differences['target_post'], 'sentinel_post': differences['sentinel_post']}
    bias = theta['E'] - ref
    return {'theta_C': theta['C'], 'theta_E': theta['E'],
            'paired_training_policy_effects': differences,
            'target_pre_policy_effect': ref, 'audit_minus_target_pre_effect': bias,
            'deviation_components': components,
            'contrast_identity_residual': theta['E'] - theta['C'] - contrast(differences),
            'deviation_identity_residual': bias - sum(components.values())}


def compare(actual, saved, name, differences):
    """Compare every independently calculated numeric element to saved values."""
    if isinstance(actual, dict):
        for key in actual:
            compare(actual[key], saved[key], name + '/' + key, differences)
    elif isinstance(actual, list):
        assert np.asarray(actual).shape == np.asarray(saved).shape, name
        for index, (x, y) in enumerate(zip(actual, saved)):
            compare(x, y, name + '/' + str(index), differences)
    else:
        assert isinstance(actual, (float, int, np.floating)), name
        error = abs(float(actual) - float(saved))
        assert error <= 1e-12, (name, actual, saved, error)
        differences.append(error)


def summarize_effect_units(losses, assignment, families, subset):
    effect = losses['E'] - losses['C']
    summary = {}
    for period, t in [('pre', 0), ('post', 1)]:
        for label, z in [('target', 1), ('sentinel', 0)]:
            ids = np.flatnonzero(subset & (assignment == z))
            values = effect[t, ids]
            summary[label + '_' + period] = {
                'n_units': int(len(ids)), 'improved_count': int(np.count_nonzero(values < 0)),
                'worsened_count': int(np.count_nonzero(values > 0)), 'exact_tie_count': int(np.count_nonzero(values == 0)),
                'minimum': float(values.min()), 'maximum': float(values.max()),
                'median': float(np.median(values)),
                'unit_effects': [{'unit_id': int(i), 'family': str(families[i]), 'E_minus_C': float(effect[t, i])} for i in ids],
                'interpretation': 'Descriptive units sharing the same paired models; not independent training replicates.'}
    return summary


def main():
    saved = load(RUN / 'scientific/evaluation/scores.json')
    result = load(RUN / 'scientific/result.json')
    manifest = load(DATA / 'manifest.json')
    backup = load(RUN / 'backup_manifest.json')
    assert result['status'] == 'passed' and result['independent_worlds'] == 1
    assert result['actual_optimizer_updates_per_arm'] == {'C': 96, 'E': 96}
    assert saved['scoring_dtype'] == 'float64' and saved['confidence_intervals'] is None and saved['p_values'] is None
    assert sha(DATA / 'evaluation.npz') == manifest['files']['evaluation.npz']
    assert sha(DATA / 'schedule.json') == manifest['files']['schedule.json']
    prediction_path = RUN / 'scientific/evaluation/predictions.npz'
    assert sha(prediction_path) == backup['files']['scientific/evaluation/predictions.npz']['sha256']
    with np.load(prediction_path, allow_pickle=False) as archive:
        assert set(archive.files) == set(MODELS)
        native = {model: archive[model].copy() for model in MODELS}
    with np.load(DATA / 'evaluation.npz', allow_pickle=False) as archive:
        ev = {key: archive[key].copy() for key in archive.files}
    schedule = load(DATA / 'schedule.json')
    assignment = ev['assigned_target']
    families = np.array([unit['family'] for unit in schedule['units']])
    assert np.array_equal(assignment, np.array([unit['assigned_target'] for unit in schedule['units']]))
    assert np.array_equal(np.array([u['unit_id'] for u in schedule['units']]), np.arange(64))
    assert len(assignment) == 64 and int(assignment.sum()) == 32
    # This checks the stored denominator in its original construction precision.
    scale_check = np.mean(np.abs(ev['pre_context'][:, 7:] - ev['pre_context'][:, :-7]), axis=1).astype(np.float32)
    assert np.array_equal(scale_check, ev['scale_lag7_fixed_pre_context'])
    scale = ev['scale_lag7_fixed_pre_context'].astype(np.float64)
    assert np.isfinite(scale).all() and np.all(scale > 0)
    targets = np.stack([ev['pre_target'], ev['post_target']]).astype(np.float64)
    losses = {}
    for model in MODELS:
        assert native[model].shape == (2, 64, 16) and native[model].dtype == np.float32 and np.isfinite(native[model]).all()
        part_path = RUN / 'scientific/evaluation' / (model + '_predictions.npz')
        with np.load(part_path, allow_pickle=False) as archive:
            assert set(archive.files) == {'median'} and np.array_equal(archive['median'], native[model])
        error = np.abs(native[model].astype(np.float64) - targets)
        losses[model] = np.sum(error, axis=2, dtype=np.float64) / 16.0
    metrics = {'mae': losses, 'scaled_mae': {model: losses[model] / scale[None, :] for model in MODELS}}
    all_units = np.ones(64, dtype=bool)
    computed = {}; family_result = {}; diffs = []
    for metric, metric_losses in metrics.items():
        cells = cells_from_losses(metric_losses, assignment, all_units)
        d = derive(cells)
        per_unit = {model: metric_losses[model].tolist() for model in MODELS}
        compare(cells, saved['overall'][metric]['cell_losses'], metric + '/cells', diffs)
        compare(d, saved['overall'][metric]['decomposition'], metric + '/decomposition', diffs)
        compare(per_unit, saved['overall'][metric]['per_unit_losses'], metric + '/per_unit_losses', diffs)
        relative_improvement = 100.0 * (cells['C']['target_pre'] - cells['E']['target_pre']) / cells['C']['target_pre']
        computed[metric] = {'cell_losses': cells, 'decomposition': d, 'per_unit_losses': per_unit,
                            'target_pre_relative_improvement_percent': relative_improvement,
                            'percentage_definition': '100*(mean_loss_C_target_pre-mean_loss_E_target_pre)/mean_loss_C_target_pre; not an average of per-unit percentages.',
                            'unit_heterogeneity': summarize_effect_units(metric_losses, assignment, families, all_units)}
        for family in sorted(set(families)):
            subset = families == family
            family_cells = cells_from_losses(metric_losses, assignment, subset)
            fd = derive(family_cells)
            compare(family_cells, saved['family_descriptive'][family][metric]['cell_losses'], family + '/' + metric + '/cells', diffs)
            compare(fd, saved['family_descriptive'][family][metric]['decomposition'], family + '/' + metric + '/decomp', diffs)
            family_result.setdefault(str(family), {})[metric] = {'cell_losses': family_cells, 'decomposition': fd,
                'target_pre_relative_improvement_percent': 100.0 * (family_cells['C']['target_pre'] - family_cells['E']['target_pre']) / family_cells['C']['target_pre'],
                'unit_heterogeneity': summarize_effect_units(metric_losses, assignment, families, subset)}
    output = {'status': 'passed_independent_saved_prediction_recomputation',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'run_id': backup['run_id'],
              'independent_worlds': 1, 'development_only': True,
              'scoring_dtype': 'float64', 'native_prediction_dtype': 'float32',
              'saved_numeric_values_checked': len(diffs), 'maximum_absolute_difference_from_saved_scores': max(diffs),
              'overall': computed, 'family_descriptive': family_result,
              'input_hashes': {str(path.relative_to(ROOT)): sha(path) for path in
                  [prediction_path, DATA / 'evaluation.npz', DATA / 'schedule.json',
                   RUN / 'scientific/evaluation/scores.json', RUN / 'scientific/result.json', RUN / 'backup_manifest.json']},
              'analyzer_sha256': sha(__file__), 'confidence_intervals': None, 'p_values': None,
              'new_model_execution': False,
              'interpretation': 'One fixed controlled extra-label replacement comparison; no population, original-pretraining contamination, or confirmatory generalization claim.'}
    assert finite_tree(output)
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': output['status'], 'saved_numeric_values_checked': len(diffs),
                     'maximum_absolute_difference': max(diffs),
                     'overall_scaled': {k: v for k, v in computed['scaled_mae'].items() if k not in ['per_unit_losses', 'unit_heterogeneity']},
                     'target_pre_heterogeneity': {k: v for k, v in computed['scaled_mae']['unit_heterogeneity']['target_pre'].items() if k != 'unit_effects'},
                     'families': {f: {'scaled_relative_improvement_percent': family_result[f]['scaled_mae']['target_pre_relative_improvement_percent'],
                                       'target_pre_counts': {k: v for k, v in family_result[f]['scaled_mae']['unit_heterogeneity']['target_pre'].items() if k != 'unit_effects'}} for f in family_result}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
