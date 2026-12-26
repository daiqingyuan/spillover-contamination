# Public copy (2026-12-23); the original, SHA-256 fb4408a11ae553591b988f9251816897f3ef100a977b51e83e418b8950e74691, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Independent, read-only reconstruction of the A1 original/A/B comparisons.

This audit imports neither the production scorer nor a model runtime. Native
saved float32 arrays are scored with Python float/``math.fsum`` reductions. The
only writes are this audit's new JSON and CSV evidence files. A separate completed
integrity audit is a mandatory prerequisite for reading the downloaded run.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('C', 'E_original', 'E_complement', 'E_P0', 'E_block', 'E_block_complement')
MODELS = ('F',) + ARMS
PERIODS = ('pre', 'post', 'repeat')
METRICS = ('scaled_mae', 'mae')
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
SCOPES = ('all',) + FAMILIES
PAIRS = (('original', 'A'), ('original', 'B'), ('A', 'B'))
THRESHOLD = .001
CONFIG_SHA = 'fa9d42ba3f89a9b6374f9ba600e5a32efdcd6bfee5454ede0a4afd758c9270d6'
RUN_ID = 'correction_a1_v01_20261106T012655_079317Z'
KEYS = ('G', 'model', 'left', 'right', 'period', 'metric', 'scope')
OUT_JSON = ROOT / 'evidence/CORRECTION_A1_RESULT_EFFECT_AUDIT_v01.json'
OUT_CSV = ROOT / 'evidence/CORRECTION_A1_INDEPENDENT_COMPARISONS_v01.csv'


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def read_json(path):
    with Path(path).open() as f:
        return json.load(f)


def record(path):
    p = Path(path)
    return {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}


def safe_path(root, name):
    require(isinstance(name, str) and not Path(name).is_absolute(), 'Absolute/untyped payload path')
    p = root / name
    require(p.resolve() == p and p.is_relative_to(root), 'Redirected/escaped payload path: ' + name)
    return p


def check_file(path, expected):
    actual = record(path)
    require(actual == {k: expected[k] for k in actual}, 'File fingerprint mismatch: ' + str(path))
    return actual


def fingerprint_array(array):
    return dict(shape=list(array.shape), dtype=str(array.dtype),
                native_bytes_sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest())


def load_prediction(path, expected):
    check_file(path, expected)
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == {'median'}, 'Unexpected saved prediction fields')
        prediction = archive['median'].copy()
    require(prediction.dtype == np.float32 and prediction.shape == (3, 64, 16)
            and np.isfinite(prediction).all(), 'Malformed saved native prediction')
    return prediction


def average(values):
    values = tuple(float(v) for v in values)
    require(values and all(math.isfinite(v) for v in values), 'Nonfinite/empty reduction')
    return math.fsum(values) / len(values)


def rms(values):
    return math.sqrt(average(float(v) * float(v) for v in values))


def bitwise_equal(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and left.tobytes(order='C') == right.tobytes(order='C'))


def primary_row(row):
    return row['model'] in ARMS and row['period'] == 'pre' and row['metric'] == 'scaled_mae'


def reconstruct(predictions, targets, scale, states, g):
    """Python scalar arithmetic; deliberately no call to production scorer."""
    losses = {}
    for label in ('original', 'A', 'B'):
        losses[label] = {}
        for model in MODELS:
            pred = predictions[label][model]
            losses[label][model] = [[average(abs(float(pred[t, u, h]) - float(targets[t, u, h]))
                                                    for h in range(16))
                                           for u in range(64)] for t in range(3)]
    rows = []
    for left, right in PAIRS:
        for model in MODELS:
            for t, period in enumerate(PERIODS):
                for metric in METRICS:
                    denominators = [float(s) for s in scale] if metric == 'scaled_mae' else [1.] * 64
                    # Divide the raw loss difference once, as frozen in the design.
                    differences = [(losses[right][model][t][u] - losses[left][model][t][u])
                                   / denominators[u] for u in range(64)]
                    for scope in SCOPES:
                        units = list(range(64)) if scope == 'all' else list(range(
                            16 * FAMILIES.index(scope), 16 * (FAMILIES.index(scope) + 1)))
                        d = [differences[u] for u in units]
                        native = [float(predictions[right][model][t, u, h])
                                  - float(predictions[left][model][t, u, h])
                                  for u in units for h in range(16)]
                        normalized = [value / denominators[u] for u in units
                                      for value in [float(predictions[right][model][t, u, h])
                                                    - float(predictions[left][model][t, u, h])
                                                    for h in range(16)]]
                        gate = model in ARMS and period == 'pre' and metric == 'scaled_mae'
                        loss_rms = rms(d)
                        rows.append(dict(G=g, model=model, left=left, right=right,
                            period=period, metric=metric, scope=scope, unit_count=len(units),
                            loss_difference_direction='right_minus_left',
                            loss_difference_mean=average(d), loss_difference_rms=loss_rms,
                            loss_difference_max_abs=max(abs(x) for x in d),
                            left_loss_mean=average(losses[left][model][t][u] / denominators[u] for u in units),
                            right_loss_mean=average(losses[right][model][t][u] / denominators[u] for u in units),
                            prediction_rms=rms(normalized), prediction_max_abs=max(abs(x) for x in normalized),
                            native_prediction_rms=rms(native), native_prediction_max_abs=max(abs(x) for x in native),
                            bitwise_prediction_equal=bitwise_equal(predictions[left][model][t, units],
                                                                  predictions[right][model][t, units]),
                            model_state_sha256_equal=states[left][model] == states[right][model],
                            primary_engineering_gate=gate, threshold=THRESHOLD if gate else None,
                            engineering_tolerance_passed=(loss_rms <= THRESHOLD) if gate else None))
    require(len(rows) == 630, 'Incorrect per-G comparison count')
    return rows


def identity(row):
    return tuple(row[k] for k in KEYS)


def summarize(rows):
    require(len(rows) == 1260 and len({identity(r) for r in rows}) == 1260, 'Missing/duplicate row')
    expected = {(g, m, l, r, p, metric, s) for g in (0, 1) for m in MODELS
                for l, r in PAIRS for p in PERIODS for metric in METRICS for s in SCOPES}
    require({identity(r) for r in rows} == expected, 'Incorrect comparison population')
    primary = [r for r in rows if primary_row(r)]
    require(len(primary) == 180, 'Incorrect primary gate denominator')
    failures = [{k: r[k] for k in ('G', 'model', 'left', 'right', 'scope', 'loss_difference_rms')}
                for r in primary if r['loss_difference_rms'] > THRESHOLD]
    for r in rows:
        p = primary_row(r)
        require(r['primary_engineering_gate'] is p and r['threshold'] == (THRESHOLD if p else None),
                'Gate membership/threshold differs')
        require(r['engineering_tolerance_passed'] is ((r['loss_difference_rms'] <= THRESHOLD) if p else None),
                'Noninclusive gate decision')
    return dict(engineering_gate_passed=not failures, engineering_gate_threshold=THRESHOLD,
                primary_engineering_rows=180, descriptive_rows=1260,
                maximum_primary_loss_rms=max(r['loss_difference_rms'] for r in primary),
                engineering_gate_failures=failures)


def compare_rows(actual, expected, csv_mode=False):
    require(len(actual) == len(expected), 'Saved row count differs')
    if csv_mode:
        parsed = []
        for got, wanted in zip(actual, expected):
            require(set(got) == set(wanted), 'CSV field population differs')
            parsed.append({key: (None if value is None and got[key] == '' else
                                got[key] == 'True' if isinstance(value, bool) and got[key] in ('True', 'False') else
                                int(got[key]) if isinstance(value, int) and not isinstance(value, bool) else
                                float(got[key]) if isinstance(value, float) else got[key])
                           for key, value in wanted.items()})
        actual = parsed
    require(len({identity(row) for row in actual}) == len(actual), 'Duplicate saved identity')
    indexed = {identity(row): row for row in actual}
    require(set(indexed) == {identity(row) for row in expected}, 'Saved identity population differs')
    maximum = 0.
    field_counts = {}
    for wanted in expected:
        got = indexed[identity(wanted)]
        require(set(got) == set(wanted), 'Saved JSON/CSV fields differ')
        for key, value in wanted.items():
            if isinstance(value, float):
                require(type(got[key]) in (int, float) and math.isfinite(got[key]), 'Nonnumeric/nonfinite saved float')
                difference = abs(got[key] - value)
                maximum = max(maximum, difference)
                require(math.isclose(got[key], value, rel_tol=1e-12, abs_tol=1e-12),
                        f'Saved numerical mismatch {identity(wanted)} {key}: {got[key]} != {value}')
                field_counts[key] = field_counts.get(key, 0) + 1
            else:
                require(type(got[key]) is type(value) and got[key] == value,
                        f'Saved categorical/decision mismatch {identity(wanted)} {key}')
    return dict(rows=len(expected), maximum_absolute_float_difference=maximum, float_fields_checked=field_counts,
                identities_and_all_nonnumeric_fields_equal=True)


def compare_tree(actual, expected, where='summary'):
    """Check every nested summary field, without requiring reduction-order identity."""
    if isinstance(expected, float):
        require(type(actual) in (int, float) and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
                'Saved nested numeric field differs: ' + where)
        return abs(actual - expected)
    require(type(actual) is type(expected), 'Saved nested type differs: ' + where)
    if isinstance(expected, dict):
        require(set(actual) == set(expected), 'Saved nested keys differ: ' + where)
        return max((compare_tree(actual[k], v, where + '.' + k) for k, v in expected.items()), default=0.)
    if isinstance(expected, list):
        require(len(actual) == len(expected), 'Saved nested length differs: ' + where)
        return max((compare_tree(a, e, where + '.' + str(i)) for i, (a, e) in enumerate(zip(actual, expected))), default=0.)
    require(actual == expected, 'Saved nested value differs: ' + where)
    return 0.


def validate_source_role(source, new_path, old_path):
    """Payload equality is allowed; substituting historical provenance is not."""
    require(source == 'fresh_frozen_base_evaluation' or source == 'fresh_audited_policy_training_and_evaluation',
            'New prediction lacks fresh evaluation provenance')
    require(new_path != old_path and '/evaluation/' in new_path and '/a1_reference_v01/' in old_path,
            'Historical/new prediction identity conflated')


def fixtures():
    y = np.zeros((3, 64, 16), dtype=np.float32)
    scale = np.ones(64, dtype=np.float32)
    states = {label: {m: 'a' * 64 for m in MODELS} for label in ('original', 'A', 'B')}
    pred = {label: {m: y.copy() for m in MODELS} for label in ('original', 'A', 'B')}
    exact = reconstruct(pred, y, scale, states, 0)
    require(all(r['loss_difference_rms'] == r['prediction_rms'] == 0 and r['bitwise_prediction_equal'] for r in exact), 'Exact fixture failed')
    boundary_rows = reconstruct(pred, y, scale, states, 0) + reconstruct(pred, y, scale, states, 1)
    boundary = next(r for r in boundary_rows if primary_row(r))
    boundary['loss_difference_rms'] = THRESHOLD
    boundary['engineering_tolerance_passed'] = True
    require(summarize(boundary_rows)['engineering_gate_passed'], 'Inclusive exact-boundary fixture failed')
    boundary['loss_difference_rms'] = float(np.nextafter(THRESHOLD, math.inf))
    boundary['engineering_tolerance_passed'] = False
    require(not summarize(boundary_rows)['engineering_gate_passed'], 'Next-float-outside boundary fixture failed')
    pred['original']['C'].fill(-1); pred['A']['C'].fill(1)
    kink = next(r for r in reconstruct(pred, y, scale, states, 0)
                if (r['left'], r['right'], r['model'], r['period'], r['metric'], r['scope'])
                == ('original', 'A', 'C', 'pre', 'scaled_mae', 'all'))
    require(kink['loss_difference_rms'] == 0 and kink['prediction_rms'] == 2
            and not kink['bitwise_prediction_equal'] and kink['engineering_tolerance_passed'], 'Loss-kink fixture failed')
    pred['original']['C'].fill(0); pred['A']['C'].fill(-0.)
    signed = next(r for r in reconstruct(pred, y, scale, states, 0)
                  if (r['left'], r['right'], r['model'], r['period'], r['metric'], r['scope'])
                  == ('original', 'A', 'C', 'pre', 'scaled_mae', 'all'))
    require(signed['loss_difference_rms'] == signed['prediction_rms'] == 0
            and not signed['bitwise_prediction_equal'], 'Signed-zero fixture failed')
    pred['A']['C'].fill(0); pred['A']['C'][0, 0, :].fill(.006)
    family = reconstruct(pred, y, scale, states, 0)
    select = lambda scope: next(r for r in family if (r['left'], r['right'], r['model'], r['period'], r['metric'], r['scope'])
                               == ('original', 'A', 'C', 'pre', 'scaled_mae', scope))
    require(select('all')['engineering_tolerance_passed'] and not select('ar1')['engineering_tolerance_passed'],
            'Family conjunction fixture failed')
    for label in pred:
        for model in MODELS:
            pred[label][model].fill(0)
    pred['A']['F'].fill(100)
    f_rows = reconstruct(pred, y, scale, states, 0) + reconstruct(pred, y, scale, states, 1)
    require(summarize(f_rows)['engineering_gate_passed'], 'F incorrectly included in primary gate')
    validate_source_role('fresh_audited_policy_training_and_evaluation',
                         '/new/evaluation/C/predictions.npz', '/data/a1_reference_v01/C/predictions.npz')
    rejected = False
    try:
        validate_source_role('historical_read_only', '/data/a1_reference_v01/C/predictions.npz',
                             '/data/a1_reference_v01/C/predictions.npz')
    except AssertionError:
        rejected = True
    require(rejected, 'Old-as-new source substitution fixture failed')
    return dict(exact=True, inclusive_threshold_and_next_float_outside=True,
                equal_mae_with_distinct_prediction_loss_kink=True, signed_zero_bitwise_aware=True,
                family_failure_not_hidden_by_all_mean=True, frozen_F_descriptive_only=True,
                equal_payload_can_have_distinct_fresh_source=True, historical_as_new_source_rejected=True)


def audit(run, integrity_path):
    require('torch' not in sys.modules, 'Model runtime unexpectedly imported')
    fixture_report = fixtures()
    integrity = read_json(integrity_path)
    require(integrity.get('audit_passed') is True or integrity.get('passed') is True
            or str(integrity.get('status', '')).startswith('passed'), 'Independent integrity audit has not passed')
    config_path = ROOT / 'protocol/correction_a1_execution_v01.json'
    require(record(config_path)['sha256'] == CONFIG_SHA, 'Frozen execution config changed')
    config = read_json(config_path)
    for name, item in config['frozen_files'].items():
        check_file(safe_path(ROOT, name), item)
    ref_path = safe_path(ROOT, config['reference']['path'])
    check_file(ref_path, config['reference'])
    ref = read_json(ref_path)
    require(ref['status'] == 'frozen_read_only_original_reference' and ref['historical_predictions_only']
            and not ref['new_predictions_generated'] and ref['source_native_prediction_arrays'] == 14,
            'Wrong historical reference role')
    for name, item in ref['files'].items():
        check_file(safe_path(ROOT, name), item)
    data_path = safe_path(ROOT, config['source_data_manifest']['path'])
    check_file(data_path, config['source_data_manifest'])
    require(ref['source_data_manifest'] == config['source_data_manifest'], 'Original/new input manifest differs')
    source_data = read_json(data_path)
    batch = read_json(run / 'scientific/batch_result.json')
    require(batch['batch_run_id'] == RUN_ID and batch['all_a1_cells_validated_before_scoring'] is True,
            'Wrong/unvalidated batch')
    all_rows = []
    bindings = []
    state_pairs = []
    prediction_inventory = []
    for g, oldkey in ((0, 'world_03'), (1, 'world_04')):
        old = ref['worlds'][oldkey]
        source = next(w for w in source_data['worlds'] if w['world_key'] == oldkey)
        selected = [w for w in config['worlds'] if w['group_level'] == g]
        require(len(selected) == 2 and {w['repeat_id'] for w in selected} == {'A', 'B'}, 'Incomplete repeat panel')
        evaluation_path = safe_path(ROOT, old['dataset_dir'] + '/evaluation.npz')
        evaluation_record = check_file(evaluation_path, config['frozen_files'][str(evaluation_path.relative_to(ROOT))])
        with np.load(evaluation_path, allow_pickle=False) as archive:
            require(set(archive.files) == {'pre_context', 'pre_target', 'post_context', 'post_target',
                'repeat_context', 'repeat_target', 'assigned_target', 'scale_lag7_fixed_pre_context'}, 'Unexpected evaluation fields')
            arrays = {k: archive[k].copy() for k in archive.files}
        targets = np.stack([arrays[p + '_target'] for p in PERIODS])
        scale = arrays['scale_lag7_fixed_pre_context']
        require(targets.dtype == np.float32 and targets.shape == (3, 64, 16)
                and np.isfinite(targets).all() and scale.dtype == np.float32
                and scale.shape == (64,) and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid target/scale')
        computed_scale = np.mean(np.abs(arrays['pre_context'][:, 7:] - arrays['pre_context'][:, :-7]), axis=1).astype(np.float32)
        require(bitwise_equal(computed_scale, scale), 'Frozen pre-context lag7 scale differs')
        predictions = {'original': {}}
        states = {'original': {}}
        training_states = {'original': {}}
        old_training = {}
        for model in MODELS:
            item = old['models'][model]
            path = safe_path(ROOT, item['prediction']['path'])
            predictions['original'][model] = load_prediction(path, item['prediction'])
            ev = read_json(safe_path(ROOT, item['evaluation_result']['path']))
            require(ev['status'] == 'passed' and ev['policy_id'] == model
                    and ev['world_id'] == old['world_id'] and ev['training_seed'] == old['training_seed']
                    and ev['data_seed'] == old['data_seed'] and ev['data_manifest_sha256'] == config['source_data_manifest']['sha256']
                    and ev['evaluation_model_state_sha256'] == item['evaluation_state_sha256']
                    and ev['model_origin'] == ('frozen_base' if model == 'F' else 'fresh_trained_policy'),
                    'Original evaluation binding differs')
            states['original'][model] = ev['evaluation_model_state_sha256']
            if model in ARMS:
                train = read_json(safe_path(ROOT, item['training_result']['path']))
                require(train['clone_final_state_sha256'] == states['original'][model]
                        == item['training_state_sha256'], 'Original training/reload state differs')
                old_training[model] = train
                training_states['original'][model] = train['clone_final_state_sha256']
            else:
                require(item['training_result'] is None and item['training_state_sha256'] is None, 'F was trained')
            prediction_inventory.append(dict(G=g, replicate='original', model=model,
                path=str(path.relative_to(ROOT)), file=record(path), array=fingerprint_array(predictions['original'][model])))
        for world in selected:
            label = world['repeat_id']
            cell = run / 'scientific' / world['world_key']
            completion = read_json(cell / 'completion.json')
            scored = read_json(cell / 'result.json')
            for key in ('base_world', 'group_level', 'training_seed', 'data_seed'):
                require(world[key] == old[key] == source[key] == completion[key] == scored[key], 'Source/seed equality failed: ' + key)
            require(world['source_world_key'] == oldkey == source['world_key'] == completion['source_world_key']
                    and world['source_world_id'] == old['world_id'] == source['world_id'] == completion['source_world_id']
                    and world['source_dataset_dir'] == old['dataset_dir'] == source['dataset_dir']
                    and completion['new_generated_world'] is False and completion['reused_source_inputs'] is True,
                    'Old/new input source identity differs')
            predictions[label] = {}
            states[label] = {}
            training_states[label] = {}
            for model in MODELS:
                ev = read_json(cell / 'evaluation' / model / 'result.json')
                require(ev['status'] == 'passed' and ev['world_key'] == world['world_key']
                        and ev['world_id'] == world['world_id'] and ev['repeat_id'] == label
                        and ev['source_world_key'] == oldkey and ev['source_world_id'] == old['world_id']
                        and ev['policy_id'] == model and ev['training_seed'] == old['training_seed']
                        and ev['data_seed'] == old['data_seed']
                        and ev['data_manifest_sha256'] == config['source_data_manifest']['sha256']
                        and ev['execution_config_sha256'] == CONFIG_SHA
                        and ev['model_origin'] == ('frozen_base' if model == 'F' else 'fresh_trained_policy'),
                        'New evaluation source/seed binding differs')
                item = completion['prediction_provenance'][model]
                require(item == scored['prediction_provenance'][model]
                        and item['path'] == f'evaluation/{model}/predictions.npz'
                        and item['source'] == ('fresh_frozen_base_evaluation' if model == 'F'
                                              else 'fresh_audited_policy_training_and_evaluation'),
                        'Fresh prediction path/source differs')
                path = cell / item['path']
                validate_source_role(item['source'], str(path), str(safe_path(ROOT, old['models'][model]['prediction']['path'])))
                check_file(path, ev['artifacts']['predictions.npz'])
                predictions[label][model] = load_prediction(path, item)
                states[label][model] = ev['evaluation_model_state_sha256']
                require(states[label][model] == completion['evaluation_model_state_sha256_per_model'][model]
                        == scored['evaluation_model_state_sha256_per_model'][model], 'New evaluation state differs')
                if model in ARMS:
                    train = read_json(cell / 'arms' / model / 'result.json')
                    require(train['configuration'] == old_training[model]['configuration']
                            and train['training_seed'] == old['training_seed']
                            and train['clone_final_state_sha256'] == states[label][model], 'Training configuration/reload identity differs')
                    training_states[label][model] = train['clone_final_state_sha256']
                prediction_inventory.append(dict(G=g, replicate=label, model=model,
                    path=str(path.relative_to(ROOT)), file=record(path), array=fingerprint_array(predictions[label][model])))
            bindings.append(dict(G=g, repeat=label, source_world_key=oldkey,
                data_seed=old['data_seed'], training_seed=old['training_seed'],
                old_new_source_dataset_exactly_equal=True, old_new_training_configuration_exactly_equal=True,
                evaluation_archive=evaluation_record, targets=fingerprint_array(targets), scale=fingerprint_array(scale),
                target_and_scale_source='same immutable original evaluation archive for original/A/B'))
        for left, right in PAIRS:
            for model in MODELS:
                state_pairs.append(dict(G=g, left=left, right=right, model=model,
                    full_native_prediction_bitwise_equal=bitwise_equal(predictions[left][model], predictions[right][model]),
                    evaluation_model_state_sha256_equal=states[left][model] == states[right][model],
                    trained_model_state_sha256_equal=(training_states[left][model] == training_states[right][model]) if model in ARMS else None,
                    left_model_state_sha256=states[left][model], right_model_state_sha256=states[right][model]))
        all_rows.extend(reconstruct(predictions, targets, scale, states, g))
        check_file(evaluation_path, evaluation_record)
    summary = summarize(all_rows)
    json_check = compare_rows(batch['comparison_rows'], all_rows)
    with (run / 'scientific/repeat_comparisons.csv').open(newline='') as f:
        csv_check = compare_rows(list(csv.DictReader(f)), all_rows, csv_mode=True)
    summary_max_difference = compare_tree({key: batch[key] for key in summary}, summary)
    maxima = {}
    for left, right in PAIRS:
        rows = [r for r in all_rows if (r['left'], r['right']) == (left, right)]
        primary = [r for r in rows if primary_row(r)]
        maxima[f'{left}_vs_{right}'] = dict(
            maximum_primary_loss_rms=max(r['loss_difference_rms'] for r in primary),
            maximum_primary_loss_max_abs=max(r['loss_difference_max_abs'] for r in primary),
            maximum_primary_scaled_prediction_rms=max(r['prediction_rms'] for r in primary),
            maximum_primary_scaled_prediction_max_abs=max(r['prediction_max_abs'] for r in primary),
            maximum_raw_loss_rms=max(r['loss_difference_rms'] for r in rows if r['metric'] == 'mae'),
            maximum_native_prediction_rms=max(r['native_prediction_rms'] for r in rows),
            maximum_native_prediction_max_abs=max(r['native_prediction_max_abs'] for r in rows),
            primary_rows=len(primary), primary_failed=sum(not r['engineering_tolerance_passed'] for r in primary),
            all_native_prediction_arrays_bitwise_equal=all(s['full_native_prediction_bitwise_equal'] for s in state_pairs if (s['left'], s['right']) == (left, right)),
            all_evaluation_model_states_equal=all(s['evaluation_model_state_sha256_equal'] for s in state_pairs if (s['left'], s['right']) == (left, right)),
            all_trained_model_states_equal=all(s['trained_model_state_sha256_equal'] for s in state_pairs if s['model'] in ARMS and (s['left'], s['right']) == (left, right)))
    require(len(prediction_inventory) == 42 and len(state_pairs) == 42 and len(bindings) == 4,
            'Wrong array/state/source denominator')
    require('torch' not in sys.modules and not any(name in sys.modules for name in
        ('correction_a1_scoring_v01', 'aggregate_correction_a1_v01', 'run_correction_a1_v01')), 'Production/model module imported')
    output = dict(status='passed_independent_a1_original_and_repeat_comparison_reconstruction',
        audit_passed=True, created_utc=datetime.now(timezone.utc).isoformat(), run_id=RUN_ID,
        audit_script=record(Path(__file__)), prerequisite_integrity_audit=dict(path=str(integrity_path.relative_to(ROOT)), **record(integrity_path)),
        execution_config=record(config_path), original_reference_manifest=record(ref_path),
        production_batch=record(run / 'scientific/batch_result.json'),
        production_csv=record(run / 'scientific/repeat_comparisons.csv'),
        scorer_implementation='independent Python float and math.fsum scalar reductions; no production imports',
        numerical_validation_tolerance=dict(relative=1e-12, absolute=1e-12),
        gate_decision_tolerance='exact inclusive <=0.001; numerical comparison tolerance never applied to gate',
        fixture_results=fixture_report, original_arrays=14, new_arrays=28,
        json_comparison=json_check, csv_comparison=csv_check,
        summary_maximum_absolute_float_difference=summary_max_difference,
        all_native_prediction_arrays_bitwise_equal=all(s['full_native_prediction_bitwise_equal'] for s in state_pairs),
        native_prediction_full_array_pair_count=len(state_pairs),
        trained_state_pair_count=sum(s['model'] in ARMS for s in state_pairs),
        all_evaluation_model_state_hashes_equal=all(s['evaluation_model_state_sha256_equal'] for s in state_pairs),
        all_trained_model_state_hashes_equal=all(s['trained_model_state_sha256_equal'] for s in state_pairs if s['model'] in ARMS),
        maxima_by_pair=maxima, source_seed_target_scale_bindings=bindings,
        prediction_array_inventory=prediction_inventory, model_state_and_prediction_pairs=state_pairs,
        independent_base_worlds=1, base_world='base_02', new_independent_worlds=0,
        scientific_effect_estimated=False, statistical_confirmation_claimed=False,
        models_loaded=False, inference_executed=False, production_scorer_imported=False,
        independent_validation_claimed=False, confidence_intervals=None, p_values=None, power=None,
        inference_scope='Selected existing base_02 only; original/A/B and G/family/unit/policy/period comparisons are dependent. Engineering repeat tolerance, not efficacy or independent confirmation.',
        A2_started=False, A2_preparation_performed=False,
        engineering_meaning_for_A2=('The predefined same-input/same-seed repeat gate passes for this base_02. This removes an observed operational-repeat obstacle in this configuration only; A2 still needs its separate local design audit.'
            if summary['engineering_gate_passed'] else 'The predefined repeat gate fails; diagnose operational variability before designing/launching A2. Do not subtract this variability as noise variance.'),
        **summary)
    OUT_JSON.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    with OUT_CSV.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
    print(json.dumps({k: output[k] for k in ('status', 'engineering_gate_passed', 'descriptive_rows',
        'primary_engineering_rows', 'maximum_primary_loss_rms', 'all_native_prediction_arrays_bitwise_equal',
        'all_evaluation_model_state_hashes_equal', 'all_trained_model_state_hashes_equal', 'maxima_by_pair')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixtures-only', action='store_true')
    parser.add_argument('--run', type=Path, default=ROOT / 'evidence/colab_correction_a1_completed_v01')
    parser.add_argument('--integrity', type=Path, default=ROOT / 'evidence/CORRECTION_A1_RESULT_INTEGRITY_v01.json')
    args = parser.parse_args()
    if args.fixtures_only:
        print(json.dumps(fixtures(), indent=2))
    else:
        audit(args.run.resolve(), args.integrity.resolve())
