"""Recompute Part 2 scores from native predictions, without a released scorer.

Use the earlier independent contrast-weight algebra for each frozen T view.
Do not compute the final eight-base-world statistic or select on its direction.
"""
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from audit_confirmation_effects_v02 import score, compare, self_tests, CHECKS

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'evidence/colab_spillover_part2_completed_v01'
OUT = ROOT / 'evidence/SPILLOVER_PART2_EFFECT_AUDIT_v01.json'
CONFIG = ROOT / 'protocol/spillover_execution_v01_part2.json'
MODELS = ('F', 'C', 'E_original', 'E_complement', 'E_random')
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
INPUTS = {}


def read(path):
    data = path.read_bytes()
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def arrays(path):
    INPUTS[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as a:
        return {key: a[key].copy() for key in a.files}


def main():
    assert not OUT.exists()
    fixtures = self_tests()
    config = read(CONFIG)
    batch = read(RUN / 'scientific/batch_result.json')
    integrity = read(ROOT / 'evidence/SPILLOVER_PART2_RESULT_INTEGRITY_v01.json')
    assert integrity['status'] == 'passed_independent_local_nonweight_and_runtime_evidence_integrity'
    assert batch['part_id'] == 2 and batch['final_factorial_analysis'] is False
    assert batch['primary_comparison'] is None and len(batch['worlds']) == 8
    pairs = []
    prediction_scalars = 0
    for world in config['worlds']:
        key = world['world_key']
        folder = RUN / 'scientific' / key
        saved = read(folder / 'result.json')
        assert next(w for w in batch['worlds'] if w['world_key'] == key) == saved
        assert all(saved[k] == world[k] for k in ('world_key', 'world_id', 'base_world', 'group_level', 'part_id'))
        data = ROOT / world['dataset_dir']
        ev = arrays(data / 'evaluation.npz')
        assignment = arrays(data / 'assignments.npz')
        masks = {'E_original': assignment['original_Z'], 'E_complement': assignment['E_complement'], 'E_random': assignment['E_random']}
        assert np.array_equal(masks['E_complement'], 1 - masks['E_original'])
        assert np.array_equal(masks['E_original'], ev['assigned_target'])
        for mask in masks.values():
            assert mask.shape == (64,) and np.isin(mask, [0, 1]).all()
            assert np.all(mask.reshape(32, 2).sum(axis=1) == 1)
        units = read(data / 'C/schedule.json')['units']
        assert [x['unit_id'] for x in units] == list(range(64))
        families = np.array([x['family'] for x in units])
        scale = ev['scale_lag7_fixed_pre_context']
        assert np.array_equal(scale, np.mean(np.abs(ev['pre_context'][:, 7:] - ev['pre_context'][:, :-7]), axis=1).astype(np.float32))
        assert scale.dtype == np.float32 and np.isfinite(scale).all() and (scale > 0).all()
        target = np.stack([ev[p + '_target'] for p in ('pre', 'post', 'repeat')])
        assert target.shape == (3, 64, 16) and target.dtype == np.float32 and np.isfinite(target).all()
        losses = {}
        for model in MODELS:
            archive = arrays(folder / 'evaluation' / model / 'predictions.npz')
            assert set(archive) == {'median'}
            pred = archive['median']
            assert pred.shape == (3, 64, 16) and pred.dtype == np.float32 and np.isfinite(pred).all()
            prediction_scalars += pred.size
            raw = np.mean(np.abs(pred.astype(np.float64) - target.astype(np.float64)), axis=2, dtype=np.float64)
            losses[model] = {'mae': raw, 'scaled_mae': raw / scale.astype(np.float64)[None, :]}
        for condition, post in [('low', 1), ('high', 2)]:
            computed = {'overall': {}, 'family_descriptive': {f: {} for f in FAMILIES}}
            for metric in ('scaled_mae', 'mae'):
                current = {m: losses[m][metric][[0, post]] for m in MODELS}
                computed['overall'][metric] = score(current, masks, np.arange(64))
                computed['overall'][metric]['per_unit_losses'] = {m: current[m].tolist() for m in MODELS}
                for family in FAMILIES:
                    computed['family_descriptive'][family][metric] = score(current, masks, np.flatnonzero(families == family))
                for group in ('overall', *FAMILIES):
                    stats = computed['overall'][metric] if group == 'overall' else computed['family_descriptive'][group][metric]
                    for method, values in stats['pairs'].items():
                        pairs.append(dict(world_key=key, base_world=world['base_world'], G=world['group_level'], T=condition,
                            group=group, metric=metric, method=method, audit=values['audit_estimate'],
                            finite_reference=values['own_exposed_policy_average_effect'], bias=values['audit_bias'],
                            squared_error=values['squared_error'], background=values['common_C_component'], remainder=values['mean_r']))
            compare(computed, saved['condition_scores'][condition], key + '/' + condition)
        for metric in ('scaled_mae', 'mae'):
            a = saved['condition_scores']['low']['overall'][metric]['per_unit_losses']
            b = saved['condition_scores']['high']['overall'][metric]['per_unit_losses']
            assert all(a[m][0] == b[m][0] for m in MODELS), 'T conditions must share the exact pre predictions and loss'
    assert len(pairs) == 320 and prediction_scalars == 122880
    assert 'torch' not in sys.modules
    table = ROOT / 'evidence/SPILLOVER_PART2_EFFECT_PAIRS_v01.csv'
    with table.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    result = dict(status='passed_independent_part2_score_reconstruction', verified_utc=datetime.now(timezone.utc).isoformat(),
        run_id=batch['batch_run_id'], part_id=2, independent_base_worlds=4, dependent_G_training_cells=8,
        T_conditions_per_cell=2, native_prediction_arrays=40, native_prediction_scalars=prediction_scalars,
        checked_metrics=['scaled_mae', 'mae'], checked_groups=['overall', *FAMILIES], checks=dict(CHECKS),
        independent_math_fixtures_passed=fixtures, pair_table_rows=len(pairs),
        final_factorial_analysis=False, main_study_comparison_computed=False, part2_predictions_accessed=True,
        new_model_execution=False, outcome_direction_used_for_proceed_decision=False,
        scope='Independent native-prediction score verification only. Four base worlds with dependent G/T conditions; full study conclusions require separate merged verification.',
        independent_algebra_source='scripts/audit_confirmation_effects_v02.py',
        input_sha256=INPUTS,
        audit_source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), ROOT / 'scripts/audit_confirmation_effects_v02.py']})
    with OUT.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_sha256', 'audit_source_sha256')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
