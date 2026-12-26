"""Independent, model-free reconstruction of the frozen 07 input cohort.

Only the unchanged original DGP build is reused. Policy construction, assignment,
order, schedules, numeric hashes, exact-window search, and all audits below are
independent of prepare_confirmation_policy_v01 and its policy helper imports.
No training, forecasting, or scientific scoring is performed.
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import prepare_controlled_exposure as dgp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/controlled/confirmation_policy_v01'
DESIGN = 'protocol/confirmation_design_v01.json'
EXECUTION = 'protocol/confirmation_execution_v01.json'
BASELINE = 'evidence/CONFIRMATION_BASELINE_v01.json'
PINS = {
    DESIGN: '09489f06a17ac213629cd5f822d531554c7b627bc55a8896280faf69ad670e9d',
    EXECUTION: '87f304657dff480cff2127b9a21b7829d404a50ceb6061155a10e231f6c4ab3e',
    'data/controlled/confirmation_policy_v01/manifest.json':
        '60256a321bd757872d29eab002af3b7e4bc70ffe29ed3f21ce216da1bd37d082',
    'scripts/prepare_controlled_exposure.py':
        '222c33296db3dc215da3b1a80cda67580c4f1719421fcae9477bf9ba25c6f3a2',
}
POLICIES = ['C', 'E_original', 'E_complement', 'E_random']
FAMILIES = ['ar1', 'weekly', 'level_shift', 'variance_shift']
WILLIAMS = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]
JSON_REPORT = ROOT / 'evidence/CONFIRMATION_DATA_INDEPENDENT_v01.json'
MD_REPORT = ROOT / 'evidence/CONFIRMATION_DATA_INDEPENDENT_v01.md'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def pin(path, record):
    require(path.is_file(), f'Missing pinned file: {path}')
    require(path.stat().st_size == record['bytes'], f'Byte count: {path}')
    require(sha(path) == record['sha256'], f'File SHA256: {path}')


def array_hash(array):
    packed = np.ascontiguousarray(array)
    payload = str(packed.dtype).encode() + json.dumps(packed.shape).encode()
    return hashlib.sha256(payload + packed.tobytes()).hexdigest()


def arrays_equal(actual, expected, message):
    require(actual.dtype == expected.dtype and actual.shape == expected.shape,
            f'Array dtype/shape: {message}')
    require(np.isfinite(actual).all(), f'Nonfinite array: {message}')
    require(actual.tobytes() == expected.tobytes(), f'Array bytes: {message}')


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def exact_hits(training, evaluation, context, horizon):
    # Every possible full-H subwindow, including context/label boundary crossings.
    targets = {}
    for period in ['pre', 'post']:
        for unit, target in enumerate(evaluation[period + '_target']):
            targets.setdefault(target.tobytes(), []).append((period, unit))
    found = []
    for fragment, segment in enumerate(training):
        for start in range(len(segment) - horizon + 1):
            for period, unit in targets.get(segment[start:start+horizon].tobytes(), []):
                found.append({'period': period, 'unit_id': unit,
                              'fragment_id': fragment, 'start': start,
                              'entirely_in_labels': start >= context})
    return sorted(found, key=lambda x: (x['period'], x['unit_id'], x['fragment_id'], x['start']))


def seed_values(value):
    values = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if (key == 'seed' or key.endswith('_seed')) and isinstance(item, int) and not isinstance(item, bool):
                values.add(item)
            values.update(seed_values(item))
    elif isinstance(value, list):
        for item in value:
            values.update(seed_values(item))
    return values


def audit():
    for name, expected in PINS.items():
        require(sha(ROOT / name) == expected, f'External frozen pin: {name}')
    design, execution = read(ROOT / DESIGN), read(ROOT / EXECUTION)
    manifest, baseline = read(DATA / 'manifest.json'), read(ROOT / BASELINE)
    require(design['status_at_freeze'] == 'before_new_world_generation_or_model_results', 'Design freeze status')
    require(np.__version__ == design['numpy_version'], 'Frozen NumPy version')
    require(datetime.fromisoformat(design['created_utc']) < datetime.fromisoformat(manifest['created_utc'])
            < datetime.fromisoformat(execution['created_utc']), 'Recorded freeze chronology')
    require(len(baseline['sha256']) == 904, 'Old baseline size')
    for name, expected in baseline['sha256'].items():
        require(sha(ROOT / name) == expected, f'Old artifact changed: {name}')
    for name, record in design['frozen_source_files'].items():
        pin(ROOT / name, record)
    require(len(execution['frozen_files']) == 138, 'Execution pin count')
    for name, record in execution['frozen_files'].items():
        pin(ROOT / name, record)
    pin(ROOT / execution['design']['path'], execution['design'])
    pin(ROOT / execution['root_data']['path'], execution['root_data'])
    for key in ['world_count', 'worlds', 'world_order', 'policies', 'model', 'training',
                'environment', 'evaluation', 'analysis', 'engineering_gate',
                'failure_policy', 'completion', 'budget_basis']:
        require(execution[key] == design[key], f'Execution/design discrepancy: {key}')
    require({k: v for k, v in execution['limits'].items() if k != 'scope'} ==
            {k: v for k, v in design['limits'].items() if k != 'scope'}, 'All numeric execution/design limits')
    require(execution['limits']['scope'] == '21600-second scientific launch/subprocess deadline, after fresh gate; elapsed backups count against next launch; Drive mount I/O not forcibly interruptible', 'Execution limit scope clarification')
    actual_data_files = {str(p.relative_to(DATA)) for p in DATA.rglob('*') if p.is_file()}
    require(len(manifest['files']) == 120, 'Root payload file count')
    require(actual_data_files == set(manifest['files']) | {'manifest.json'}, 'Root complete file set')
    for name, record in manifest['files'].items():
        pin(DATA / name, record)
    master = design['master_seed']
    labels = np.random.default_rng(np.random.SeedSequence([master, 0, 20])).permutation(POLICIES).tolist()
    rows = np.random.default_rng(np.random.SeedSequence([master, 0, 21])).permutation(np.tile(np.arange(4), 2)).tolist()
    order = np.random.default_rng(np.random.SeedSequence([master, 0, 22])).permutation(np.arange(1, 9)).tolist()
    expected_world_order = [f'world_{i:02d}' for i in order]
    require(design['order_layout'] == {'labels': labels, 'row_indices': rows}, 'Williams randomized layout')
    require(design['world_order'] == expected_world_order == manifest['world_order'], 'World order recipe')
    positions, adjacency, precedence = Counter(), Counter(), Counter()
    expected_worlds, seeds = [], []
    for i in range(1, 9):
        data_seed, training_seed = [int(np.random.SeedSequence([master, i, stream]).generate_state(1, dtype=np.uint32)[0]) for stream in [0, 1]]
        arm_order = [labels[j] for j in WILLIAMS[rows[i-1]]]
        key = f'world_{i:02d}'
        expected_worlds.append({'world_key': key, 'world_id': 'confirmation_policy_v01_' + key,
                                'data_seed': data_seed, 'training_seed': training_seed,
                                'arm_order': arm_order, 'dataset_dir': 'data/controlled/confirmation_policy_v01/' + key})
        seeds.extend([data_seed, training_seed])
        positions.update((arm, index) for index, arm in enumerate(arm_order))
        adjacency.update(zip(arm_order, arm_order[1:]))
        precedence.update((a, b) for j, a in enumerate(arm_order) for b in arm_order[j+1:])
    require(design['worlds'] == expected_worlds, 'World/seed recipe')
    require(positions == Counter({(arm, j): 2 for arm in POLICIES for j in range(4)}), 'Position balance')
    require(adjacency == Counter({(a, b): 2 for a in POLICIES for b in POLICIES if a != b}), 'Directed adjacency balance')
    require(precedence == Counter({(a, b): 4 for a in POLICIES for b in POLICIES if a != b}), 'Precedence balance')
    old_seeds = set()
    for name in ['protocol/controlled_exposure_config_v0.1.json', 'protocol/controlled_scientific_pilot_v01.json',
                 'protocol/controlled_replication_v01.json', 'protocol/complement_policy_design_v01.json']:
        old_seeds.update(seed_values(read(ROOT / name)))
    require(old_seeds == set(design['excluded_prior_seeds']), 'Independent old seed inventory')
    require(len(seeds) == len(set(seeds)) == 16 and not set(seeds) & old_seeds, 'New/old seed separation')
    old_evaluations = [ROOT / 'data/controlled/development_v01/evaluation.npz']
    old_evaluations += sorted((ROOT / 'data/controlled/replication_v01').glob('world_*/evaluation.npz'))
    require(len(old_evaluations) == 9, 'Prior evaluation inventory')
    old_arrays = [load_arrays(p) for p in old_evaluations]
    totals = Counter()
    world_reports = []
    new_evaluation_fingerprints = []
    for index, world in enumerate(expected_worlds, 1):
        folder = ROOT / world['dataset_dir']
        cfg = deepcopy(design['generator_config']); cfg['seed'] = world['data_seed']
        reconstructed, original_metadata = dgp.build(cfg)
        expected_eval = reconstructed['evaluation']
        evaluation = load_arrays(folder / 'evaluation.npz')
        require(set(evaluation) == set(expected_eval), 'Evaluation field set')
        for key, expected in expected_eval.items():
            arrays_equal(evaluation[key], expected, world['world_key'] + '/' + key)
            totals['reconstructed_float32_positions' if expected.dtype == np.float32 else 'reconstructed_int8_positions'] += expected.size
        fingerprint = hashlib.sha256(json.dumps({k: array_hash(v) for k, v in sorted(evaluation.items())}, sort_keys=True).encode()).hexdigest()
        new_evaluation_fingerprints.append(fingerprint)
        for old in old_arrays:
            for key, new in evaluation.items():
                if new.dtype == np.float32:
                    require(not np.array_equal(new, old[key]), 'New/old float evaluation collision')
            totals['old_new_evaluation_pairs_checked'] += 1
        n, context, horizon = len(evaluation['assigned_target']), cfg['context_length'], cfg['prediction_length']
        require((n, context, horizon) == (64, 128, 16), 'Frozen array dimensions')
        family_ids = np.repeat(FAMILIES, 16)
        original = np.zeros(n, dtype=np.int8)
        random = np.zeros(n, dtype=np.int8)
        for j, family in enumerate(FAMILIES):
            ids = np.flatnonzero(family_ids == family)
            original[np.random.default_rng(np.random.SeedSequence([world['data_seed'], j, 99])).permutation(ids)[:8]] = 1
            random[np.random.default_rng(np.random.SeedSequence([master, index, 2, j])).permutation(ids)[:8]] = 1
        arrays_equal(evaluation['assigned_target'], original, 'Original mask first draw')
        expected_assignment = {'original_Z': original, 'E_complement': 1-original, 'E_random': random}
        assignment = load_arrays(folder / 'assignments.npz')
        require(set(assignment) == set(expected_assignment), 'Assignment field set')
        for key, value in expected_assignment.items():
            arrays_equal(assignment[key], value, 'First draw assignment ' + key)
            totals['reconstructed_int8_positions'] += value.size
        masks = {'C': np.zeros(n, dtype=np.int8), 'E_original': original,
                 'E_complement': 1-original, 'E_random': random}
        metadata = read(folder / 'world_metadata.json')
        expected_metadata = dict(world, generator_config=cfg, design_sha256=PINS[DESIGN],
                                 generator_sha256=PINS['scripts/prepare_controlled_exposure.py'],
                                 units=original_metadata['units'], families=FAMILIES,
                                 new_generated_world=True, cohort_role='prospective_independent_validation',
                                 scientific_training_executed=False)
        require(metadata == expected_metadata, 'Exact world metadata')
        control = reconstructed['train_C']
        schedules = []
        for repetition in range(4):
            ids = np.random.default_rng(np.random.SeedSequence([world['data_seed'], repetition, 101])).permutation(3*n).tolist()
            for start in range(0, 3*n, 8):
                schedules.append((repetition, ids[start:start+8]))
        reports = {}
        for policy in POLICIES:
            policy_folder = folder / policy
            mask = masks[policy]
            train = control.copy()
            exposed = np.flatnonzero(mask)
            train[2*n + exposed, context:] = evaluation['pre_target'][exposed]
            stored = load_arrays(policy_folder / 'train.npz')
            require(set(stored) == {'fragments'}, 'Training archive field set')
            arrays_equal(stored['fragments'], train, world['world_key'] + '/' + policy)
            totals['reconstructed_float32_positions'] += train.size
            if policy == 'E_original':
                arrays_equal(train, reconstructed['train_E'], 'Original policy equals unchanged DGP E')
            require(np.array_equal(train[:, :context], control[:, :context]), 'Common contexts')
            require(np.array_equal(train[:2*n], control[:2*n]), 'Common backgrounds/history')
            require(np.array_equal(train[2*n + np.flatnonzero(1-mask)], control[2*n + np.flatnonzero(1-mask)]), 'Unexposed probe unchanged')
            require(all(int(mask[family_ids == family].sum()) == (0 if policy == 'C' else 8) for family in FAMILIES), 'Family exposure balance')
            expected_units = [{'unit_id': u, 'family': str(family_ids[u]), 'original_Z': int(original[u]), 'policy_exposed': int(mask[u])} for u in range(n)]
            expected_fragments = []
            for f in range(3*n):
                expected_fragments.append({'fragment_id': f, 'kind': 'background' if f<n else 'early_history' if f<2*n else 'probe',
                    'unit_id': 10000+f if f<n else f%n, 'original_Z': None if f<n else int(original[f%n]),
                    'policy_exposed': None if f<n else int(mask[f%n]),
                    'label_source': 'canonical_early_unscored' if f<2*n else 'canonical_eval_pre' if mask[f%n] else 'conditional_alternate'})
            batches = [{'optimizer_step': b, 'round': r, 'fragment_ids': ids, 'group_ids': list(range(8)),
                        'policy': policy, 'expected_fragment_batch_array_sha256': array_hash(train[ids])}
                       for b, (r, ids) in enumerate(schedules)]
            schedule = read(policy_folder / 'schedule.json')
            require(schedule == {'policy': policy, 'units': expected_units, 'fragments': expected_fragments, 'batches': batches}, 'Exact independently constructed schedule')
            counts = Counter(f for batch in batches for f in batch['fragment_ids'])
            require(counts == Counter({f: 4 for f in range(3*n)}), 'Four presentations per fragment')
            hits = exact_hits(train, evaluation, context, horizon)
            expected_hits = [{'period': 'pre', 'unit_id': int(u), 'fragment_id': 2*n+int(u), 'start': context, 'entirely_in_labels': True} for u in exposed]
            require(hits == expected_hits, 'Exact all-window exposure paths')
            dose = sum(counts[hit['fragment_id']] for hit in hits)
            require(dose == (0 if policy == 'C' else 128), 'Canonical window dose')
            policy_audit = {'policy': policy, 'exposed_units': len(exposed), 'planned_optimizer_updates': len(batches),
                            'planned_fragment_presentations': sum(counts.values()),
                            'canonical_target_pre_window_presentations': dose,
                            'canonical_target_pre_label_presentations': dose*horizon,
                            'replaced_probe_label_positions': len(exposed)*horizon,
                            'actual_distinct_changed_scalars': int(np.count_nonzero(train != control)),
                            'exact_horizon_hits': hits, 'actual_optimizer_updates': 0,
                            'model_predictions_generated': False}
            policy_manifest = read(policy_folder / 'manifest.json')
            expected_policy_manifest = {'policy': policy, 'world_key': world['world_key'], 'world_id': world['world_id'],
                'design_sha256': PINS[DESIGN], 'training_seed': world['training_seed'],
                'evaluation_sha256': sha(folder / 'evaluation.npz'), 'assignments_sha256': sha(folder / 'assignments.npz'),
                'files': {name: {'bytes': (policy_folder/name).stat().st_size, 'sha256': sha(policy_folder/name)} for name in ['train.npz', 'schedule.json']},
                'audit': policy_audit, 'training_executed': False, 'model_predictions_exist': False}
            require(policy_manifest == expected_policy_manifest, 'Exact policy manifest')
            require(manifest['worlds'][index-1]['policies'][policy] == policy_audit, 'Root policy audit')
            reports[policy] = {k: v for k, v in policy_audit.items() if k != 'exact_horizon_hits'}
            reports[policy]['exact_horizon_hit_count'] = len(hits)
            totals['independent_batch_numeric_hashes'] += len(batches)
            totals['all_length_H_training_subwindows_checked'] += len(train)*(train.shape[1]-horizon+1)
            totals['canonical_distinct_exact_horizon_hits'] += len(hits)
            totals['canonical_window_presentations_planned'] += dose
            totals['canonical_label_presentations_planned'] += dose*horizon
            totals['training_fragment_presentations_planned'] += sum(counts.values())
        overlaps = {family: int(np.sum(original[family_ids==family] * random[family_ids==family])) for family in FAMILIES}
        root_world = manifest['worlds'][index-1]
        require(root_world == dict(world, policies={p: read(folder/p/'manifest.json')['audit'] for p in POLICIES},
                                   random_overlap_with_original_by_family=overlaps), 'Exact root world entry')
        world_reports.append(dict(world, float_evaluation_fingerprint=fingerprint,
                                  random_overlap_with_original_by_family=overlaps, policies=reports))
    require(len(set(new_evaluation_fingerprints)) == 8, 'All new evaluation payloads distinct')
    root_metadata_expected = {'status': 'prepared_independent_validation_inputs_no_model_results',
        'design_sha256': PINS[DESIGN], 'builder_sha256': sha(ROOT/'scripts/prepare_confirmation_policy_v01.py'),
        'world_count': 8, 'new_worlds_generated': 8, 'old_worlds_reused': 0, 'training_policies': POLICIES,
        'planned_training_arms': 32, 'planned_optimizer_updates': 3072, 'actual_optimizer_updates': 0,
        'model_predictions_exist': False, 'cohort_role': 'prospective_independent_validation'}
    require(all(manifest[k] == v for k, v in root_metadata_expected.items()), 'Root preparation status/counts')
    require(totals['reconstructed_float32_positions'] == 1032704 and totals['reconstructed_int8_positions'] == 2048, 'All stored numeric scalar position count')
    require(totals['canonical_window_presentations_planned'] == design['completion']['canonical_windows'] == 3072, 'Cohort window count')
    require(totals['canonical_label_presentations_planned'] == design['completion']['canonical_labels'] == 49152, 'Cohort label count')
    new_run_paths = sorted(str(p.relative_to(ROOT)) for p in (ROOT/execution['output_root']).glob(execution['run_prefix']+'*'))
    require(not new_run_paths, 'Unexpected new cohort model evidence exists')
    forbidden = [p for p in DATA.rglob('*') if p.is_file() and ('prediction' in p.name.lower() or p.suffix in {'.safetensors', '.pt', '.pth'})]
    require(not forbidden, 'Predictions/model files found in prepared data')
    # Check old files again after all reconstruction; this script performs no source/data writes.
    for name, expected in baseline['sha256'].items():
        require(sha(ROOT / name) == expected, f'Old artifact changed during audit: {name}')
    return {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'scope': 'Offline independent input reconstruction only; no model training, inference, scientific score or effect computed',
            'method': 'Only original unchanged DGP build imported; all policy masks/replacements/order/schedules/numeric hashes/full-H scans independently expressed',
            'limitations': ['Recorded timestamps establish artifact chronology, not an external trusted timestamp attestation',
                            'Random mask equals the first frozen stream draw; no outputs-only audit can prove unrecorded historical actions',
                            'No new cohort result directories and preparation counters are zero; this is local artifact evidence, not a claim about external machines',
                            'Scalar counts count stored array positions including intentional duplication across arms; metadata scalars are not included',
                            'Exact-H scan does not test approximate duplicates or single-scalar coincidences'],
            'pins': PINS, 'audit_script_sha256': sha(Path(__file__)), 'baseline_sha256': sha(ROOT/BASELINE),
            'execution_scope_wording_clarification': {'design': design['limits']['scope'],
                'execution': execution['limits']['scope'], 'all_other_limit_fields_exactly_equal': True},
            'verified_counts': {'worlds': 8, 'new_distinct_data_and_training_seeds': 16,
                'old_seed_values': len(old_seeds), 'new_old_seed_intersection': 0,
                'data_payload_files': 120, 'data_files_including_root_manifest': 121,
                'execution_file_pins': 138, 'design_source_pins': len(design['frozen_source_files']),
                'old_baseline_files_unchanged_before_and_after': 904,
                'training_arms_prepared': 32, 'evaluation_archives_reconstructed': 8,
                'assignment_archives_reconstructed': 8, 'new_model_run_directories': 0,
                'actual_optimizer_updates_in_manifests': 0,
                'all_reconstructed_numeric_array_positions': sum(totals[k] for k in ['reconstructed_float32_positions','reconstructed_int8_positions']),
                **dict(totals)},
            'williams': {'position_count_per_arm': 2, 'ordered_adjacent_pair_count': 2,
                         'ordered_precedence_pair_count': 4, 'world_order': expected_world_order,
                         'randomized_labels': labels, 'row_indices': rows},
            'worlds': world_reports, 'model_executed_by_audit': False, 'scientific_scores_computed': False}


def markdown(report):
    counts = report['verified_counts']
    return '\n'.join([
        '# 07 独立输入核验 v01', '', '结论：通过。只核验输入、随机化、排程与文件完整性；没有模型训练、推理或科学效果计算。', '',
        '## 独立重建', '',
        '- 仅复用冻结且未改动的原始 DGP `prepare_controlled_exposure.build`；没有导入新 builder 或其 policy 辅助函数。',
        '- 从冻结种子重建 8 个新 world 的全部评测数组、三张身份 mask 和 32 个训练臂。数组 dtype、shape 与全部字节逐项一致。',
        f"- 重建并核对 {counts['reconstructed_float32_positions']:,} 个 float32 与 {counts['reconstructed_int8_positions']:,} 个 int8 数组位置，共 {counts['all_reconstructed_numeric_array_positions']:,} 个。该计数包含四臂有意复用的上下文，未将元数据字段计入。",
        '- 每个 E 臂每族恰好暴露 8/16 单位；complement 恰为 1−Z；random 恰为规定种子流的第一次平衡抽样。记录 overlap，不按 overlap 筛选或重新抽样。',
        f"- 独立核验 {counts['independent_batch_numeric_hashes']:,} 个批次的数值哈希；每个 fragment 呈现 4 次，全部 4 臂的排程、背景、早期历史和上下文一致。",
        f"- 对训练片段中全部 {counts['all_length_H_training_subwindows_checked']:,} 个长度为 16 的滑窗做精确匹配，包括跨越 context/label 边界的窗口；C 没有 canonical pre/post target 命中，其他臂仅有规定的 32 个 pre label 窗口。",
        '- 每个 E 臂计划呈现 canonical 窗口 128 次、标签值 2,048 次；全批次为 3,072 次窗口与 49,152 次标签值。它们是计划剂量，实际 optimizer update 仍为 0。', '',
        '## 随机化、历史与冻结', '',
        '- 16 个新 data/training seed 彼此不同，且与独立整理的 21 个历史 seed 无交集。新评测数组之间不同，并与 9 个旧评测集的每个 float32 字段逐一不同（72 组比较）。',
        '- Williams 排序：每个 arm 在每个位置 2 次；每个有向相邻 arm 对 2 次；每个完整先后关系 4 次。已独立重建随机 label 映射、row 分配和 world 执行顺序。',
        '- 核对 121 个数据文件、138 个 execution 文件 pin 和 16 个 design source pin；904 个旧文件在核验前后哈希均未改变。',
        '- execution 对 limits.scope 的文字作了具体化（fresh gate 后的 21,600 秒启动预算与备份计时边界）；所有其他 limit 字段与 design 完全一致。该唯一描述差异在 JSON 中逐字保存。',
        '- 记录的时间顺序为 design freeze → data generation → execution freeze。新实验结果目录、预测和权重文件均未出现。', '',
        '## 证据边界', '',
        '- 本次通过表示输入与冻结规则一致，不表示结果方向、统计显著性、功效或模型训练已经通过。',
        '- 文件内时间戳不是第三方可信时间证明；第一次抽样结果一致也不能从输出单独证明历史上未发生任何未记录动作。',
        '- 未发现新 cohort 模型输出仅指当前本地证据；全滑窗检验只覆盖精确完整 horizon 重复，不涵盖近似重复或单个数值巧合。', '',
        '机器可读逐 world/arm 记录：`evidence/CONFIRMATION_DATA_INDEPENDENT_v01.json`。',
        '可重跑核验：`.venv/bin/python scripts/verify_confirmation_preparation_v01_independent.py`；只有显式 `--write-report` 才创建报告，且拒绝覆盖。', ''
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-report', action='store_true')
    args = parser.parse_args()
    if args.write_report:
        require(not JSON_REPORT.exists() and not MD_REPORT.exists(), 'Refusing to overwrite an audit report')
    report = audit()
    if args.write_report:
        JSON_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        MD_REPORT.write_text(markdown(report))
    print(json.dumps({'status': report['status'], 'verified_counts': report['verified_counts'],
                      'reports_written': args.write_report}, ensure_ascii=False))


if __name__ == '__main__':
    main()
