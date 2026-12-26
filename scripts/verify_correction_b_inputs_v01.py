"""Independent frozen B design, assignment, dose and input reconstruction.

NumPy and standard-library only.  Never imports the B generator, runner,
aggregator, scorer, Torch, or a model, and never reads B predictions.
"""
import ast
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/correction_b_design_v01.json'
CONFIGS = tuple(f'protocol/correction_b_execution_v01_worker{i}.json' for i in (1, 2))
OUT = 'evidence/CORRECTION_B_INPUT_VERIFICATION_v01.json'
DATA = 'data/controlled/correction_b_v01'
SOURCE_DATA = 'data/controlled/spillover_correction_v01'
POLICIES = tuple(f'P_{panel}{k}' for panel in ('A', 'B') for k in range(4))
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
TRAINING_SEEDS = dict(s01=2344691015, s02=2049167148, s03=1742824499)
PANEL_SEEDS = dict(A=4095317347, B=1234223899)
SOURCE_TRAINING_SEED = 2275522031
DATA_SEED = 3842651779


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def safe(relative):
    path = (ROOT / relative).resolve()
    require(path.is_relative_to(ROOT.resolve()), 'Path escaped project: ' + str(relative))
    return path


def read(relative):
    return json.loads(safe(relative).read_text())


def record(relative):
    payload = safe(relative).read_bytes()
    return dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())


def verify(item):
    actual = record(item['path'])
    require(actual == {key: item[key] for key in ('bytes', 'sha256')},
            'Pinned input changed: ' + item['path'])
    return actual


def ah(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(str(array.dtype).encode() + json.dumps(array.shape).encode()
                          + array.tobytes()).hexdigest()


def rng(seed, unit, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, unit, stream]))


def noise(seed, stream, length, group_correlation):
    common = rng(seed, stream, 500).normal(size=(32, length))
    own = rng(seed, stream, 501).normal(size=(64, length))
    return (np.sqrt(group_correlation) * common[np.arange(64) // 2]
            + np.sqrt(1 - group_correlation) * own)


def recurrence(epsilon, coefficients):
    columns = [epsilon[:, 0] / np.sqrt(1 - coefficients ** 2)]
    for column in range(1, epsilon.shape[1]):
        columns.append(coefficients * columns[-1] + epsilon[:, column])
    return np.stack(columns, axis=1)


def independent_source_arrays(group_correlation):
    """Rebuild fixed base02 arrays directly from the published DGP equations."""
    generator = rng(DATA_SEED, 0, 600)
    pair = np.arange(64) // 2
    mean = generator.uniform(20, 60, 32)[pair]
    sigma = generator.uniform(.5, 2, 32)[pair]
    coefficients = generator.uniform(.1, .85, 32)[pair]
    amplitude = generator.uniform(2, 8, 32)[pair]
    amplitude[:16] = 0
    phase = generator.uniform(0, 2 * np.pi, 32)[pair]
    level = mean[:, None] + amplitude[:, None] * np.sin(
        2 * np.pi * np.arange(144)[None, :] / 7 + phase[:, None])
    epsilon = noise(DATA_SEED, 0, 144, group_correlation)
    other = noise(DATA_SEED, 1, 144, group_correlation)
    states = recurrence(epsilon, coefficients)
    pre = (level + sigma[:, None] * states).astype(np.float32)
    early = (level + sigma[:, None] * recurrence(
        noise(DATA_SEED, 2, 144, group_correlation), coefficients)).astype(np.float32)
    shifted = level.copy()
    shifted[32:48] += 8 * sigma[32:48, None]
    post_sigma = sigma.copy()
    post_sigma[48:] *= 4
    post = (shifted + post_sigma[:, None] * recurrence(other, coefficients)).astype(np.float32)
    repeat = (shifted + post_sigma[:, None] * recurrence(
        .95 * epsilon + np.sqrt(1 - .95 ** 2) * other, coefficients)).astype(np.float32)
    alternate_noise = noise(DATA_SEED, 3, 16, group_correlation)
    last = states[:, 127]
    future = []
    for index in range(16):
        last = coefficients * last + alternate_noise[:, index]
        future.append(level[:, 128 + index] + sigma * last)
    alternate = np.stack(future, axis=1).astype(np.float32)
    background = []
    for unit in range(64):
        generator = rng(DATA_SEED, 10000 + unit, 0)
        mean0 = generator.uniform(20, 60)
        sigma0 = generator.uniform(.5, 2)
        coefficient0 = generator.uniform(.1, .85)
        amplitude0 = 0. if unit < 16 else generator.uniform(2, 8)
        phase0 = generator.uniform(0, 2 * np.pi)
        series = np.empty(144)
        series[0] = generator.normal(0, sigma0 / np.sqrt(1 - coefficient0 ** 2))
        for index in range(1, 144):
            series[index] = coefficient0 * series[index - 1] + generator.normal(0, sigma0)
        background.append((mean0 + amplitude0 * np.sin(
            2 * np.pi * np.arange(144) / 7 + phase0) + series).astype(np.float32))
    control = np.concatenate([background, early,
                              np.concatenate([pre[:, :128], alternate], axis=1)])
    return control, dict(pre=pre, post=post, repeat=repeat)


def independent_panels():
    panels = {}
    for panel, seed in PANEL_SEEDS.items():
        generator = np.random.default_rng(seed)
        masks = np.empty((4, 64), dtype=np.int8)
        for family in range(4):
            phase = generator.permutation(np.repeat(np.arange(4), 2))
            cycle = generator.permutation(4)
            codes = cycle[(phase[None, :] + np.arange(4)[:, None]) % 4]
            masks[:, 16 * family:16 * family + 16:2] = codes // 2
            masks[:, 16 * family + 1:16 * family + 16:2] = codes % 2
        for index in range(4):
            panels[f'P_{panel}{index}'] = masks[index]
    return panels


def matching_rows(panels):
    rows = []
    for unit in range(64):
        remote = np.ones(64, dtype=bool)
        remote[[unit, unit ^ 1]] = False
        for state in range(4):
            matches = {}
            for panel in ('A', 'B'):
                matches[panel] = [policy for policy in POLICIES if policy.startswith('P_' + panel)
                                  and 2 * int(panels[policy][unit])
                                  + int(panels[policy][unit ^ 1]) == state]
                require(len(matches[panel]) == 1, 'Same-state match is not unique')
            left, right = matches['A'][0], matches['B'][0]
            distance = int(np.count_nonzero(panels[left][remote] != panels[right][remote]))
            require(distance > 0, 'Matched policies have identical remote assignment')
            rows.append(dict(unit=unit, family=FAMILIES[unit // 16], state=f'{state:02b}',
                             policy_A=left, policy_B=right, remote_unit_hamming=distance))
    return rows


def independent_batches(fragments, order):
    batches = []
    for index, ids in enumerate(order):
        array = fragments[ids]
        size = len(ids)
        batches.append(dict(schedule_index=index, fragment_ids=list(ids),
            context_hash=ah(array[:, :128]), target_hash=ah(array[:, 128:]),
            full_window_hash=ah(array), context_mask_hash=ah(np.ones((size, 128), dtype=bool)),
            target_mask_hash=ah(np.ones((size, 16), dtype=bool)),
            future_covariates_hash=ah(np.full((size, 16), np.nan, dtype=np.float32)),
            group_ids=list(range(size)), group_ids_hash=ah(np.arange(size, dtype=np.int64)),
            context_length=128, prediction_length=16, num_output_patches=1))
    return batches


def admission(spec):
    verify(spec)
    manifest = read(spec['path'])
    require(manifest['status'] == 'passed_A1_A2_audits_admit_fixed_composition_B',
            'A1/A2 admission status differs')
    originals = dict(
        a1_integrity='evidence/CORRECTION_A1_RESULT_INTEGRITY_v01.json',
        a1_arithmetic='evidence/CORRECTION_A1_RESULT_EFFECT_AUDIT_v01.json',
        a2_integrity='evidence/CORRECTION_A2_RESULT_INTEGRITY_v01.json',
        a2_arithmetic='evidence/CORRECTION_A2_RESULT_EFFECT_AUDIT_v01.json',
        a2_download='evidence/CORRECTION_A2_RESULT_DOWNLOAD_v01.json',
        a2_verification='evidence/CORRECTION_A2_RESULT_VERIFICATION_v01.json')
    require(set(manifest['files']) == set(originals), 'Admission audit roster differs')
    audits = {}
    for role, item in manifest['files'].items():
        verify(item)
        require(safe(item['path']).parent == safe('data/b_admission_v01'),
                'Admission copy outside immutable B directory')
        require(record(item['path']) == record(originals[role]),
                'Admission is not an exact copy of the completed audit')
        audit = read(item['path'])
        expected_run = ('correction_a1_v01_20261106T012655_079317Z' if role.startswith('a1_')
                        else 'correction_a2_v01_20261106T042846_230358Z')
        require(audit['run_id'] == expected_run, 'Admission audit run identity differs')
        audits[role] = audit
    first = audits['a1_arithmetic']
    require(first['audit_passed'] is True and first['engineering_gate_passed'] is True
            and first['primary_engineering_rows'] == 180
            and first['maximum_primary_loss_rms'] == 0, 'A1 engineering admission failed')
    require(audits['a1_integrity']['scientific_updates'] == 2304
            and audits['a1_integrity']['status'] ==
            'passed_independent_local_nonweight_and_runtime_evidence_integrity',
            'A1 integrity admission failed')
    second = audits['a2_arithmetic']
    require(second['audit_passed'] is True and second['seed_values_total'] == 2
            and second['seed_sensitivity_gate_applied'] is False
            and sum(second['diagnostic_row_counts'].values()) == 2040,
            'A2 audited sensitivity admission failed')
    require(audits['a2_integrity']['scientific_updates'] == 1152
            and audits['a2_integrity']['status'].startswith('passed_'),
            'A2 integrity admission failed')
    require(audits['a2_download']['manifest_stable_during_local_audit'] is True
            and audits['a2_download']['final_full_readback_passed'] is True,
            'A2 stable readback admission failed')
    require(audits['a2_verification']['status'] == 'passed_completed_A2_result_audit'
            and audits['a2_verification']['original_efficacy_gate_unchanged'] is True,
            'A2 final admission failed')
    return dict(manifest=record(spec['path']), audit_payloads=6,
                exact_original_copies=True)


def runtime_pins():
    assignments = {}
    for node in ast.parse(safe('scripts/run_correction_b_v01.py').read_text()).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            assignments[node.targets[0].id] = node.value
    require(ast.literal_eval(assignments['CONFIGS']) == CONFIGS, 'Runtime worker configs differ')
    pins = assignments['CONFIG_HASHES']
    require(isinstance(pins, ast.Dict) and len(pins.values) == 2, 'Runtime pin roster differs')
    for index, (config, key_node, node) in enumerate(zip(CONFIGS, pins.keys, pins.values)):
        require(isinstance(key_node, ast.Subscript) and isinstance(key_node.value, ast.Name)
                and key_node.value.id == 'CONFIGS' and ast.literal_eval(key_node.slice) == index,
                'Runtime config pin key differs')
        require(ast.literal_eval(node) == record(config)['sha256'], 'Runtime config pin differs')
    require(ast.literal_eval(assignments['DESIGN']) == DESIGN
            and ast.literal_eval(assignments['DESIGN_SHA']) == record(DESIGN)['sha256'],
            'Runtime frozen B design pin differs')
    require(ast.literal_eval(assignments['DATA']) == DATA
            and ast.literal_eval(assignments['DATA_SHA']) == record(DATA + '/manifest.json')['sha256'],
            'Runtime frozen B data pin differs')
    require(ast.literal_eval(assignments['ALLOWED_GPUS']) == ('NVIDIA A100-SXM4-80GB',)
            and ast.literal_eval(assignments['REQUIRED_DRIVER']) == '580.82.07',
            'Runtime hardware contract differs')
    require(ast.literal_eval(assignments['SOURCE_TRAINING_SEED']) == SOURCE_TRAINING_SEED,
            'Runtime source sampling seed differs')
    require(ast.literal_eval(assignments['SOURCE_DESIGN']) == 'protocol/spillover_correction_design_v01.json'
            and ast.literal_eval(assignments['SOURCE_DESIGN_SHA']) ==
            record('protocol/spillover_correction_design_v01.json')['sha256']
            and ast.literal_eval(assignments['SOURCE_DATA']) == SOURCE_DATA
            and ast.literal_eval(assignments['SOURCE_DATA_SHA']) ==
            record(SOURCE_DATA + '/manifest.json')['sha256'], 'Runtime source provenance pins differ')


def verify_design(design):
    require(design['design_id'] == 'correction_b_v01' and design['development_only'] is True
            and design['independent_validation_design'] is False
            and design['statistical_confirmation_claimed'] is False
            and design['existing_independent_base_worlds'] == 1
            and design['new_independent_base_worlds'] == 0
            and design['new_worlds_generated'] is False, 'B inferential scope differs')
    require(design['training_seeds'] == TRAINING_SEEDS and design['panel_seeds'] == PANEL_SEEDS,
            'Declared panel/training seeds differ')
    seeds = dict(TRAINING_SEEDS, panel_A=PANEL_SEEDS['A'], panel_B=PANEL_SEEDS['B'], order=574253628)
    require(set(design['seed_derivations']) == set(seeds), 'Seed derivation roster differs')
    for label, seed in seeds.items():
        literal = 'Pretraining_Exposure_Audit/correction_b_v01/' + label
        digest = hashlib.sha256(literal.encode()).hexdigest()
        require(design['seed_derivations'][label] == dict(literal=literal, sha256=digest, seed=seed)
                and int.from_bytes(bytes.fromhex(digest)[:4], 'big') == seed,
                'Independent SHA seed derivation differs')
    require(len(set(TRAINING_SEEDS.values())) == 3
            and not set(TRAINING_SEEDS.values()) & {SOURCE_TRAINING_SEED, 3102646579},
            'Stage B seeds are not three distinct fresh values')
    require(design['policies'] == list(POLICIES) and design['models'] == ['F'] + list(POLICIES)
            and design['data_sampler_seed'] == SOURCE_TRAINING_SEED
            and design['data_generation_seed'] == DATA_SEED, 'Policy or sampling roster differs')
    require(design['numpy_version'] == np.__version__, 'Assignment NumPy version differs')
    verify(design['source_design'])
    verify(design['source_data_manifest'])
    for path, spec in design['source_files'].items():
        require(record(path) == spec, 'Original source input changed: ' + path)
    require(record('scripts/prepare_correction_b_v01.py') == design['generator'],
            'Frozen generator source changed')
    source_design = read(design['source_design']['path'])
    require(design['training'] == source_design['training'] and design['model'] == source_design['model'],
            'Scientific optimizer or base-model contract changed')
    diagnostics = design['diagnostics']
    values = dict(periods=['pre', 'post', 'repeat'], metrics=['scaled_mae', 'mae'],
        scopes=['all'] + list(FAMILIES), states=['all_states', '00', '01', '10', '11'],
        repeat_full_rows=1620, repeat_primary_rows=240, identity_full_rows=1800,
        identity_primary_rows=300, primary_period='pre', primary_metric='scaled_mae',
        repeat_threshold=.001, identity_threshold=.005, inequality='<=',
        identity_direction='panel_B_unique_matched_policy_minus_panel_A_unique_matched_policy',
        unit_state_entries_per_state_overall=64, unit_state_entries_per_state_family=16,
        pooled_unit_state_entries_overall=256, pooled_unit_state_entries_family=64,
        counts_not_independent_sample_sizes=True, identity_interpretation_requires_repeat_gate=True,
        all_workers_completed_and_independently_audited_before_diagnostics=True,
        variance_subtraction=False, efficacy_gate_changed=False, CI=False, p_values=False,
        power=False, automatic_next_experiment=False)
    require(all(diagnostics[key] == value for key, value in values.items()),
            'Frozen diagnostic scopes, counts, inequalities or limitations differ')
    totals = dict(training_cells=12, new_training_models=96, optimizer_updates=9216,
        evaluation_models=108, evaluation_forwards=2592, canonical_pre_windows=12288,
        canonical_pre_labels=196608, fragment_presentations=73728, weight_bytes=45692483328)
    require(design['totals'] == totals
            and design['per_worker'] == {key: value // 2 for key, value in totals.items()},
            'Frozen scientific denominators differ')
    parallel = design['parallel']
    require(parallel['worker_count'] == 2 and parallel['disjoint_tasks'] is True
            and parallel['matching_within_worker'] is True and parallel['cross_session_repeat'] is True
            and parallel['mutual_engineering_binding_before_scientific_arrays'] is True
            and parallel['physical_card_identity_not_controlled'] is True,
            'Parallel allocation or interpretation changed')
    return source_design


def verify_configs(design):
    configs = [read(path) for path in CONFIGS]
    require(configs[0]['admission'] == configs[1]['admission'] == design['admission'],
            'Worker prerequisite manifests differ')
    admitted = admission(design['admission'])
    by_key = {row['world_key']: row for row in design['worlds']}
    expected_keys = {f's{seed:02d}_G{group}_R{repeat}' for seed in (1, 2, 3)
                     for group in (0, 1) for repeat in (1, 2)}
    require(len(design['worlds']) == len(by_key) == 12 and set(by_key) == expected_keys,
            'Design omits or duplicates a seed/G/repeat cell')
    require(len(design['world_order']) == 12 and set(design['world_order']) == expected_keys,
            'Global execution order differs')
    protected = set()
    workers = []
    for index, config in enumerate(configs, 1):
        for key in ('design', 'source_design', 'source_data_manifest', 'data_manifest', 'admission'):
            verify(config[key])
        for path, spec in config['frozen_files'].items():
            require(record(path) == spec, 'Frozen worker input changed: ' + path)
            protected.add(path)
        expected_worker = {key for key in expected_keys if key.endswith(f'_R{index}')}
        rows = [by_key[key] for key in design['worker_orders'][str(index)]]
        require(config['worker_id'] == config['part_id'] == index
                and config['peer_worker_id'] == 3 - index and config['repeat_id'] == f'R{index}'
                and config['worlds'] == rows and {row['world_key'] for row in rows} == expected_worker
                and config['world_order'] == design['worker_orders'][str(index)]
                and len(config['world_order']) == 6 and set(config['world_order']) == expected_worker,
                'Worker seed/G/repeat task partition differs')
        require(config['policies'] == list(POLICIES) and config['models'] == ['F'] + list(POLICIES)
                and config['training_seeds'] == TRAINING_SEEDS and config['training'] == design['training']
                and config['model'] == design['model'] and config['diagnostics'] == design['diagnostics']
                and config['parallel'] == design['parallel'], 'Worker scientific contract differs')
        environment = config['environment']
        require(environment['gpu_names_allowed_exact'] == ['NVIDIA A100-SXM4-80GB']
                and environment['driver_required_exact'] == '580.82.07'
                and environment['training_python'] == '3.12.11'
                and environment['torch_cuda'] == '13.2'
                and environment['exact_bitwise_reproducibility_claimed'] is False,
                'Worker operational environment differs')
        failure = config['failure_policy']
        require(all(failure[key] is False for key in ('automatic_retry', 'resume', 'seed_replacement',
                'partial_batch_estimate', 'effect_based_stopping', 'relabel_old_prediction_as_new_policy'))
                and failure['preserve_partial_evidence'] is True, 'Worker result-dependent selection allowed')
        completion = config['completion']
        expected_completion = dict(training_arms=48, optimizer_updates=4608, evaluation_models=54,
            evaluation_forwards=1296, canonical_windows=6144, canonical_labels=98304,
            fragment_presentations=36864, final_weight_files=48, weight_bytes=22846241664)
        require(all(completion[key] == value for key, value in expected_completion.items())
                and completion['diagnostic_metrics_computed'] is False
                and completion['awaiting_peer_and_local_audit'] is True
                and completion['gate_failure_blocks_execution_success'] is False,
                'Worker completion denominator or deferred diagnostic differs')
        evaluation = config['evaluation']
        require(evaluation['models'] == ['F'] + list(POLICIES)
                and evaluation['expected_prediction_shape'] == [3, 64, 16]
                and evaluation['per_model_forward_calls'] == 24
                and evaluation['old_predictions_allowed'] is False
                and evaluation['diagnostics_deferred_until_both_workers_locally_validated'] is True,
                'Fresh evaluation and result-audit boundary differs')
        workers.append(dict(worker=index, repeat=f'R{index}', cells=6,
                            execution_config=record(CONFIGS[index - 1]),
                            frozen_files=len(config['frozen_files'])))
    for row in design['worlds']:
        group, repeat, seed_id = row['group_level'], row['repeat_id'], row['seed_id']
        source = 'world_03' if group == 0 else 'world_04'
        require(group in (0, 1) and seed_id in TRAINING_SEEDS
                and row['world_key'] == f'{seed_id}_G{group}_{repeat}'
                and row['world_id'] == 'correction_b_v01_' + row['world_key']
                and row['world_id'] != row['source_world_id']
                and row['source_world_key'] == source
                and row['source_world_id'] == 'spillover_correction_v01_' + source
                and row['source_dataset_dir'] == SOURCE_DATA + '/' + source
                and row['dataset_dir'] == DATA + '/' + source and row['base_world'] == 'base_02'
                and row['training_seed'] == TRAINING_SEEDS[seed_id]
                and row['source_training_seed'] == row['data_sampler_seed'] == SOURCE_TRAINING_SEED
                and row['data_seed'] == DATA_SEED and row['new_generated_world'] is False
                and len(row['arm_order']) == 8 and set(row['arm_order']) == set(POLICIES),
                'Fresh execution/source/data/seed identity differs')
        peer_key = f'{seed_id}_G{group}_' + ('R2' if repeat == 'R1' else 'R1')
        require(row['arm_order'] == by_key[peer_key]['arm_order'], 'Repeat policy order differs')
    require(set(configs[0]['world_order']).isdisjoint(configs[1]['world_order']),
            'Workers have overlapping model tasks')
    return admitted, workers, len(protected)


def exact_hits(fragments, windows):
    targets = {}
    for period, window in windows.items():
        for unit, target in enumerate(window[:, 128:]):
            targets.setdefault(target.tobytes(), []).append((period, unit))
    found = []
    for fragment, values in enumerate(fragments):
        for start in range(129):
            found.extend((period, unit, fragment, start)
                         for period, unit in targets.get(values[start:start + 16].tobytes(), []))
    return sorted(found)


def verify_data(design, source_design):
    manifest = read(DATA + '/manifest.json')
    require(manifest['status'] == 'prepared_fixed_composition_inputs_no_models'
            and manifest['design_sha256'] == record(DESIGN)['sha256']
            and manifest['builder_sha256'] == record('scripts/prepare_correction_b_v01.py')['sha256']
            and manifest['actual_optimizer_updates'] == 0 and manifest['model_predictions_exist'] is False
            and manifest['new_worlds_generated'] is False, 'Prepared-data status or pin differs')
    expected_summary = dict(independent_base_worlds=1, new_independent_base_worlds=0,
        source_G_cells=2, assignment_panels=2, training_seed_values=3, fresh_repeats=2,
        planned_training_models=96, planned_optimizer_updates=9216, matched_unit_states=256)
    require(all(manifest[key] == value for key, value in expected_summary.items())
            and manifest['policies'] == list(POLICIES), 'Prepared-data summary differs')
    # Policy manifests are payloads; only the top-level manifest excludes itself.
    files = {str(path.relative_to(safe(DATA))) for path in safe(DATA).rglob('*')
             if path.is_file() and path != safe(DATA + '/manifest.json')}
    require(files == set(manifest['files']) and len(files) == 60, 'Prepared payload roster differs')
    for path, spec in manifest['files'].items():
        require(record(DATA + '/' + path) == spec, 'Prepared data pin differs: ' + path)
    panels = independent_panels()
    randomization = read(DATA + '/panel_randomization.json')
    require(randomization['panel_seeds'] == PANEL_SEEDS
            and randomization['policies'] == list(POLICIES)
            and randomization['redraw_performed'] is False
            and all(randomization['masks'][policy] == mask.tolist() for policy, mask in panels.items()),
            'Independent panel mask reconstruction differs')
    matches = matching_rows(panels)
    expected_csv = [dict(unit_id=str(row['unit']), pair_id=str(row['unit'] // 2), family=row['family'],
        local_state=row['state'], policy_A=row['policy_A'], policy_B=row['policy_B'],
        remote_hamming_excluding_local_pair=str(row['remote_unit_hamming'])) for row in matches]
    with safe(DATA + '/matched_assignments.csv').open(newline='') as handle:
        actual_csv = list(csv.DictReader(handle))
    require(actual_csv == expected_csv and randomization['remote_hamming_min'] == 22
            and randomization['remote_hamming_max'] == 44, 'Independent same-state/Hamming table differs')
    for policy, mask in panels.items():
        codes = 2 * mask[::2] + mask[1::2]
        require(mask.shape == (64,) and mask.dtype == np.int8
                and np.isin(mask, [0, 1]).all() and int(mask.sum()) == 32, 'Exposure count differs')
        for family in range(4):
            require(np.array_equal(np.bincount(codes[8 * family:8 * family + 8], minlength=4), [2] * 4),
                    'Pair-state histogram differs')
            local = 2 * mask[16 * family:16 * family + 16] + mask[
                np.arange(16 * family, 16 * family + 16) ^ 1]
            require(np.array_equal(np.bincount(local, minlength=4), [4] * 4), 'Unit-state histogram differs')
    coins = rng(DATA_SEED, 0, 601).integers(0, 2, 32, dtype=np.int8)
    original_z = np.stack([coins, 1 - coins], axis=1).ravel()
    reports = []
    train_scalars = evaluation_scalars = control_scalars = hash_fields = total_hits = 0
    for source in design['source_worlds']:
        key = source['source_world_key']
        old = next(row for row in source_design['worlds'] if row['world_key'] == key)
        require(key in ('world_03', 'world_04') and source['source_world_id'] == old['world_id']
                and source['base_world'] == old['base_world'] == 'base_02'
                and source['data_seed'] == old['data_seed'] == DATA_SEED
                and source['source_training_seed'] == old['training_seed'] == SOURCE_TRAINING_SEED
                and source['group_level'] == old['group_level']
                and source['group_correlation'] == old['group_correlation']
                and source['original_Z'] == original_z.tolist(), 'Source world identity differs')
        source_dir, directory = source['source_dataset_dir'], source['dataset_dir']
        world_meta = read(directory + '/world_metadata.json')
        require(all(world_meta[key] == value for key, value in source.items())
                and world_meta['design_sha256'] == record(DESIGN)['sha256']
                and world_meta['new_generated_world'] is False
                and world_meta['reused_source_inputs'] is True
                and world_meta['independent_base_worlds'] == 1
                and world_meta['family_labels'] == np.repeat(FAMILIES, 16).tolist()
                and world_meta['pair_ids'] == np.repeat(np.arange(32), 2).tolist(),
                'Prepared world source/family/pair metadata differs')
        for name in ('C/train.npz', 'C/schedule.json', 'evaluation.npz'):
            require(safe(directory + '/' + name).read_bytes() == safe(source_dir + '/' + name).read_bytes(),
                    'Frozen source payload was changed or reserialized')
        control, windows = independent_source_arrays(old['group_correlation'])
        with np.load(safe(directory + '/C/train.npz'), allow_pickle=False) as archive:
            require(set(archive.files) == {'fragments'} and np.array_equal(archive['fragments'], control)
                    and archive['fragments'].dtype == np.float32, 'Independent source C reconstruction differs')
        require(exact_hits(control, windows) == [], 'Control has canonical evaluation horizon exposure')
        control_scalars += control.size
        with np.load(safe(directory + '/evaluation.npz'), allow_pickle=False) as archive:
            require(set(archive.files) == {period + suffix for period in windows
                    for suffix in ('_context', '_target')} | {'assigned_target', 'scale_lag7_fixed_pre_context'},
                    'Evaluation field roster differs')
            for period, window in windows.items():
                for suffix, expected in (('_context', window[:, :128]), ('_target', window[:, 128:])):
                    require(archive[period + suffix].dtype == np.float32
                            and np.array_equal(archive[period + suffix], expected),
                            'Independent evaluation reconstruction differs')
                    evaluation_scalars += expected.size
            scale = np.mean(np.abs(windows['pre'][:, 7:128] - windows['pre'][:, :121]), axis=1).astype(np.float32)
            require(np.array_equal(archive['assigned_target'], original_z)
                    and np.array_equal(archive['scale_lag7_fixed_pre_context'], scale)
                    and np.isfinite(scale).all() and (scale > 0).all(), 'Frozen assignment/scale differs')
        with np.load(safe(directory + '/assignments.npz'), allow_pickle=False) as archive:
            require(set(archive.files) == {'original_Z'} | set(POLICIES)
                    and np.array_equal(archive['original_Z'], original_z), 'Assignment archive roster differs')
            for policy, mask in panels.items():
                require(archive[policy].dtype == np.int8 and np.array_equal(archive[policy], mask),
                        'Independent policy assignment differs')
        order = []
        for epoch in range(4):
            indices = rng(DATA_SEED, epoch, 101).permutation(192).tolist()
            order.extend(indices[start:start + 8] for start in range(0, 192, 8))
        source_schedule = read(source_dir + '/C/schedule.json')
        require([batch['fragment_ids'] for batch in source_schedule['batches']] == order,
                'Independent source schedule differs')
        arms = []
        for policy, mask in panels.items():
            arm = directory + '/' + policy
            metadata, schedule = read(arm + '/manifest.json'), read(arm + '/schedule.json')
            expected = control.copy()
            ids = np.flatnonzero(mask)
            expected[128 + ids, 128:] = windows['pre'][ids, 128:]
            with np.load(safe(arm + '/train.npz'), allow_pickle=False) as archive:
                require(set(archive.files) == {'fragments'} and archive['fragments'].dtype == np.float32
                        and np.array_equal(archive['fragments'], expected) and np.isfinite(expected).all(),
                        'Independent canonical-label training reconstruction differs')
            hits = exact_hits(expected, windows)
            require(hits == [('pre', int(unit), 128 + int(unit), 128) for unit in ids],
                    'Unexpected canonical pre/post/repeat horizon exposure')
            require(metadata['policy'] == schedule['policy'] == policy
                    and metadata['world_id'] == metadata['source_world_id'] == old['world_id']
                    and metadata['source_training_seed'] == metadata['data_sampler_seed'] == SOURCE_TRAINING_SEED
                    and metadata['training_executed'] is False and metadata['model_predictions_exist'] is False
                    and metadata['design_sha256'] == record(DESIGN)['sha256']
                    and metadata['evaluation_sha256'] == record(directory + '/evaluation.npz')['sha256']
                    and metadata['assignments_sha256'] == record(directory + '/assignments.npz')['sha256'],
                    'Prepared policy source/fresh-run boundary differs')
            for name, spec in metadata['files'].items():
                require(record(arm + '/' + name) == spec, 'Policy payload pin differs')
            require(len(schedule['batches']) == 96 and len(schedule['units']) == 64
                    and len(schedule['fragments']) == 192, 'Training schedule denominator differs')
            for unit, item in enumerate(schedule['units']):
                require(item == dict(unit_id=unit, family=FAMILIES[unit // 16],
                    original_Z=int(original_z[unit]), policy_exposed=int(mask[unit])),
                    'Per-unit schedule exposure differs')
            for fragment, item in enumerate(schedule['fragments']):
                unit = fragment % 64
                expected_item = dict(fragment_id=fragment,
                    kind='background' if fragment < 64 else 'early_history' if fragment < 128 else 'probe',
                    unit_id=10000 + fragment if fragment < 64 else unit,
                    original_Z=None if fragment < 64 else int(original_z[unit]),
                    policy_exposed=None if fragment < 64 else int(mask[unit]),
                    label_source=('canonical_eval_pre' if mask[unit] else 'conditional_alternate')
                    if fragment >= 128 else 'canonical_early_unscored')
                require(item == expected_item, 'Per-fragment label-source metadata differs')
            for index, batch in enumerate(schedule['batches']):
                require(batch == dict(optimizer_step=index, round=index // 24, fragment_ids=order[index],
                    group_ids=list(range(8)), policy=policy,
                    expected_fragment_batch_array_sha256=ah(expected[order[index]])),
                    'Independent ordered batch input hash differs')
            require(Counter(index for batch in order for index in batch) == Counter({i: 4 for i in range(192)}),
                    'Canonical presentation dose differs')
            audit = metadata['audit']
            require(audit['exposed_units'] == 32 and audit['planned_optimizer_updates'] == 96
                    and audit['planned_fragment_presentations'] == 768
                    and audit['canonical_target_pre_window_presentations'] == 128
                    and audit['canonical_target_pre_label_presentations'] == 2048
                    and audit['replaced_probe_label_positions'] == 512
                    and audit['actual_distinct_changed_scalars'] == int(np.count_nonzero(expected != control))
                    and audit['actual_optimizer_updates'] == 0 and audit['model_predictions_generated'] is False,
                    'Prepared exposure/dose audit differs')
            expected_hits = [dict(period='pre', unit_id=int(unit), fragment_id=128 + int(unit),
                start=128, entirely_in_labels=True) for unit in ids]
            require(audit['exact_horizon_hits'] == expected_hits, 'Exact-horizon audit roster differs')
            manifest_world = next(row for row in manifest['worlds'] if row['source_world_key'] == key)
            require(all(manifest_world[key0] == value for key0, value in source.items())
                    and manifest_world['policies'][policy] == audit,
                    'Top-level source/policy audit differs')
            batches = independent_batches(expected, order)
            hash_fields += sum(sum(key.endswith('_hash') for key in batch) for batch in batches)
            train_scalars += expected.size
            total_hits += len(hits)
            arms.append(dict(policy=policy, unique_canonical_pre_hits=len(hits), ordered_batches=96,
                training_payload=record(arm + '/train.npz'), schedule_payload=record(arm + '/schedule.json'),
                ordered_model_input_contract_sha256=hashlib.sha256(json.dumps(
                    batches, sort_keys=True, separators=(',', ':')).encode()).hexdigest()))
        reports.append(dict(source_world_key=key, new_data_dir=directory,
                            independent_base_world='base_02', arms=arms))
    require(len(reports) == 2 and train_scalars == 16 * 192 * 144 and total_hits == 512,
            'Unique-input reconstruction denominator differs')
    return dict(payload_files_verified=60, source_G_cells=2, unique_policy_input_archives=16,
        source_control_scalars_reconstructed=control_scalars,
        training_scalars_reconstructed=train_scalars, evaluation_scalars_reconstructed=evaluation_scalars,
        unique_canonical_pre_hits=total_hits, unintended_post_or_repeat_hits=0,
        unique_ordered_model_input_batches_reconstructed=16 * 96,
        unique_ordered_model_input_hash_fields_reconstructed=hash_fields,
        planned_model_input_batches=96 * 96, matched_unit_states=len(matches),
        remote_hamming_min=22, remote_hamming_max=44, redraw_performed=False, worlds=reports)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true', help='Do not create the final input receipt')
    parser.add_argument('--draft', action='store_true', help='Draft checks only; skip runtime pins, requires --check-only')
    args = parser.parse_args()
    require(not args.draft or args.check_only, 'Draft checking cannot create a final receipt')
    baseline = read('evidence/CORRECTION_B_EXECUTION_BASELINE_v01.json')['sha256']
    require(len(baseline) == 6122, 'Prior-file protection scope differs')
    for path, digest in baseline.items():
        require(record(path)['sha256'] == digest, 'Prior frozen artifact changed: ' + path)
    design = read(DESIGN)
    source_design = verify_design(design)
    admitted, workers, protected = verify_configs(design)
    inputs = verify_data(design, source_design)
    if not args.draft:
        runtime_pins()
    require(not list(safe('evidence/controlled_scientific').glob('correction_b_v01_*/**/predictions.npz')),
            'B predictions exist before frozen-input verification')
    require('torch' not in sys.modules and not any(name in sys.modules for name in (
        'prepare_correction_b_v01', 'run_correction_b_v01', 'correction_b_scoring_v01',
        'aggregate_correction_b_worker_v01')), 'Production or model module was imported')
    result = dict(status=('passed_independent_b_input_seed_assignment_and_provenance' if not args.draft
                          else 'draft_input_reconstruction_passed_runtime_pins_pending'),
        verified_utc=datetime.now(timezone.utc).isoformat(), prior_frozen_files_preserved=len(baseline),
        unique_frozen_execution_files=protected, admission=admitted, workers=workers, inputs=inputs,
        original_inputs_reserialized=False, new_base_worlds=0, existing_base_worlds=1,
        training_seed_values=TRAINING_SEEDS, panel_seed_values=PANEL_SEEDS,
        source_training_seed=SOURCE_TRAINING_SEED, data_sampler_seed=SOURCE_TRAINING_SEED,
        data_generation_seed=DATA_SEED, new_training_models_planned=96, new_optimizer_updates_planned=9216,
        new_evaluation_models_planned=108, new_evaluation_forwards_planned=2592,
        full_repeat_diagnostic_rows=1620, primary_repeat_diagnostic_rows=240,
        full_identity_diagnostic_rows=1800, primary_identity_diagnostic_rows=300,
        two_workers_disjoint_and_complete=True, identity_comparisons_within_worker=True,
        repeat_comparison_cross_session=True, counts_are_not_independent_sample_sizes=True,
        runtime_pins_verified=not args.draft, model_execution=False, gpu_execution=False,
        new_predictions_generated=False, new_worlds_generated=False, production_modules_imported=False,
        source_design=record(design['source_design']['path']), design=record(DESIGN),
        data_manifest=record(DATA + '/manifest.json'), script=record(str(Path(__file__).relative_to(ROOT))))
    if not args.check_only:
        with safe(OUT).open('x') as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write('\n')
    compact = {key: value for key, value in result.items() if key not in ('inputs', 'workers', 'admission')}
    compact.update(unique_policy_inputs=16, payload_files_verified=60, matched_unit_states=256,
                   remote_hamming_min=22, remote_hamming_max=44,
                   receipt_written=not args.check_only)
    print(json.dumps(compact, indent=2))


if __name__ == '__main__':
    main()

