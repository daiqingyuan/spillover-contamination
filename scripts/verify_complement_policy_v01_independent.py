"""Independent byte-level verification of offline complementary/random policies.

No project builder imports, model packages, training, inference or predictions.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'protocol/complement_policy_design_v01.json'
CONFIG_SHA = '6f1689bdab6127ec97e7f249f10783489b83ace46347c3481408d33823820730'
DATA = ROOT/'data/controlled/complement_policy_v01'
OUTPUT = ROOT/'evidence/COMPLEMENT_POLICY_INDEPENDENT_v01.json'


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def array_digest(array):
    array = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(json.dumps(array.shape).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def verify_hashes(mapping):
    for relative, expected in mapping.items():
        path = (ROOT/relative).resolve()
        assert path.is_relative_to(ROOT)
        assert digest(path) == expected, relative
    return len(mapping)


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def independent_assignments(plan, world_index, z, families):
    complement = np.asarray([1-int(value) for value in z], dtype=np.int8)
    random = np.zeros(64, dtype=np.int8)
    master = plan['assignment_recipe']['master_seed']
    for index, family in enumerate(plan['data_contract']['families']):
        units = np.flatnonzero(families == family)
        rng = np.random.default_rng(np.random.SeedSequence([master, world_index, 0, index]))
        for unit in rng.permutation(units)[:8]:
            random[int(unit)] = 1
    return {'E_complement': complement, 'E_random': random}


def independently_reconstruct(control, targets, exposure):
    result = control.copy()
    for unit in range(64):
        if exposure[unit]:
            for lead in range(16):
                result[128+unit, 128+lead] = targets[unit, lead]
    return result


def exact_horizon_scan(fragments, evaluation):
    """Direct equality of every H-subwindow, without builder hash lookup."""
    windows = np.lib.stride_tricks.sliding_window_view(fragments, 16, axis=1)
    assert windows.shape == (192, 129, 16)
    matches = []
    for period in ['pre', 'post']:
        for unit in range(64):
            target = evaluation[period+'_target'][unit]
            equal = np.all(windows == target[None, None, :], axis=2)
            for fragment, start in np.argwhere(equal):
                matches.append((period, unit, int(fragment), int(start)))
    return sorted(matches)


def independent_batch_hashes(fragments, ids):
    data = fragments[ids]
    return dict(full=array_digest(data), context=array_digest(data[:, :128]),
                target=array_digest(data[:, 128:]))


def main():
    assert not OUTPUT.exists(), 'Refusing to overwrite independent verification'
    assert digest(CONFIG) == CONFIG_SHA
    plan = read(CONFIG)
    assert np.__version__ == plan['assignment_recipe']['numpy_version'] == '2.5.4'
    baseline = read(ROOT/'evidence/COMPLEMENT_POLICY_BASELINE_v01.json')
    baseline_count = verify_hashes(baseline['sha256'])
    data_count = verify_hashes(plan['data_input_sha256'])
    prediction_count = verify_hashes(plan['existing_prediction_sha256_for_future_reference'])
    assert (baseline_count, data_count, prediction_count) == (442, 51, 24)
    root = read(DATA/'manifest.json')
    assert digest(DATA/'manifest.json') == '835c9ba19f354bb7b1ae04bde8c3e3b18dfd9818bf05e17eb7c4926c10ddae1c'
    assert root['design_sha256'] == CONFIG_SHA
    assert root['builder_sha256'] == digest(ROOT/'scripts/prepare_complement_policy_v01.py')
    assert root['status'] == 'offline_data_preparation_passed_no_training'
    assert root['new_worlds_generated'] == root['actual_total_updates'] == 0
    assert root['old_development_worlds_reused'] == 8 and root['new_policy_arms_prepared'] == 16
    assert root['intended_total_updates'] == 1536
    assert root['intended_canonical_windows'] == 2048 and root['intended_canonical_labels'] == 32768
    assert root['predictions_exist'] is False and root['GPU_run_ready'] is False
    assert root['data_input_sha256'] == plan['data_input_sha256']
    expected_files = set()
    for row in plan['worlds']:
        key = row['world_key']
        expected_files.add(key+'/assignments.npz')
        for policy in ['E_complement', 'E_random']:
            for name in ['train.npz', 'schedule.json', 'manifest.json']:
                expected_files.add(key+'/'+policy+'/'+name)
    assert set(root['files']) == expected_files
    assert {str(p.relative_to(DATA)) for p in DATA.rglob('*') if p.is_file()} == expected_files|{'manifest.json'}
    for path, fingerprint in root['files'].items():
        assert digest(DATA/path) == fingerprint
    master = plan['assignment_recipe']['master_seed']
    order_bits = np.random.default_rng(np.random.SeedSequence([master, 0, 2])).permutation([0]*4+[1]*4)
    world_order = np.random.default_rng(np.random.SeedSequence([master, 0, 3])).permutation(np.arange(1, 9))
    assert root['world_order'] == [f'world_{index:02d}' for index in world_order]
    assert len(root['worlds']) == 8
    result_worlds = []
    checked_scalars = checked_batches = checked_units = checked_fragments = full_hits = 0
    for world_index, (source, declared) in enumerate(zip(plan['worlds'], root['worlds']), 1):
        key = source['world_key']
        assert declared['world_key'] == key and declared['training_seed'] == source['training_seed']
        order = ['E_complement', 'E_random'] if order_bits[world_index-1] == 0 else ['E_random', 'E_complement']
        assert declared['new_arm_order'] == order
        old_path = ROOT/source['dataset_dir']
        original_schedule = read(old_path/'schedule.json')
        evaluation = archive(old_path/'evaluation.npz')
        control = archive(old_path/'train_C.npz')['fragments']
        original_e = archive(old_path/'train_E.npz')['fragments']
        z = evaluation['assigned_target']
        assert z.dtype == np.int8 and z.shape == (64,)
        families = np.array([row['family'] for row in original_schedule['units']])
        assert np.array_equal(z, [row['assigned_target'] for row in original_schedule['units']])
        assert control.dtype == original_e.dtype == np.float32 and control.shape == original_e.shape == (192, 144)
        assert np.array_equal(independently_reconstruct(control, evaluation['pre_target'], z), original_e)
        scale = np.mean(np.abs(evaluation['pre_context'][:, 7:]-evaluation['pre_context'][:, :-7]), axis=1).astype(np.float32)
        assert np.array_equal(scale, evaluation['scale_lag7_fixed_pre_context']) and np.all(scale > 0)
        expected_masks = independent_assignments(plan, world_index, z, families)
        assignments_path = DATA/key/'assignments.npz'
        assignments = archive(assignments_path)
        assert set(assignments) == {'original_Z', 'E_complement', 'E_random'}
        assert np.array_equal(assignments['original_Z'], z)
        overlap = {family: int(np.sum(z[families == family]*expected_masks['E_random'][families == family]))
                   for family in plan['data_contract']['families']}
        assert declared['random_overlap_with_original_by_family'] == overlap
        assert declared['random_equal_original'] == np.array_equal(expected_masks['E_random'], z)
        assert declared['random_equal_complement'] == np.array_equal(expected_masks['E_random'], 1-z)
        policies = {}
        for policy, mask in expected_masks.items():
            assert assignments[policy].dtype == np.int8 and np.array_equal(assignments[policy], mask)
            assert all(int(np.sum(mask[families == family])) == 8 for family in plan['data_contract']['families'])
            directory = DATA/key/policy
            saved = archive(directory/'train.npz')
            assert set(saved) == {'fragments'}
            fragments = saved['fragments']
            rebuilt = independently_reconstruct(control, evaluation['pre_target'], mask)
            assert fragments.dtype == np.float32 and fragments.shape == (192, 144) and np.isfinite(fragments).all()
            assert fragments.tobytes() == rebuilt.tobytes()
            checked_scalars += fragments.size
            assert np.array_equal(fragments[:, :128], control[:, :128])
            assert np.array_equal(fragments[:128], control[:128])
            changed_rows = np.flatnonzero(np.any(fragments != control, axis=1)).tolist()
            assert changed_rows == [128+i for i in range(64) if mask[i]]
            changed_scalars = int(np.count_nonzero(fragments != control))
            assert np.array_equal(fragments[128:][mask == 0], control[128:][mask == 0])
            metadata = read(directory/'schedule.json')
            assert set(metadata) == {'policy', 'units', 'fragments', 'batches'} and metadata['policy'] == policy
            assert len(metadata['units']) == 64 and len(metadata['fragments']) == 192 and len(metadata['batches']) == 96
            for unit, row in enumerate(metadata['units']):
                assert row == dict(unit_id=unit, family=str(families[unit]), original_Z=int(z[unit]), policy_exposed=int(mask[unit]))
                checked_units += 1
            for fragment, row in enumerate(metadata['fragments']):
                unit = fragment % 64
                kind = ['background', 'early_history', 'probe'][fragment//64]
                source_label = ('canonical_eval_pre' if mask[unit] else 'conditional_alternate') if kind == 'probe' else 'canonical_early_unscored'
                expected = dict(fragment_id=fragment, kind=kind, unit_id=10000+unit if kind == 'background' else unit,
                    original_Z=None if kind == 'background' else int(z[unit]),
                    policy_exposed=None if kind == 'background' else int(mask[unit]), label_source=source_label)
                assert row == expected
                checked_fragments += 1
            counts = Counter()
            canonical_presentations = 0
            for step, (old, batch) in enumerate(zip(original_schedule['batches'], metadata['batches'])):
                assert batch['optimizer_step'] == old['optimizer_step'] == step
                assert batch['round'] == old['round'] == step//24
                assert batch['fragment_ids'] == old['fragment_ids']
                assert batch['group_ids'] == old['group_ids'] == list(range(8))
                assert batch['policy'] == policy
                ids = batch['fragment_ids']
                assert len(ids) == len(set(ids)) == 8
                assert batch['expected_fragment_batch_array_sha256'] == independent_batch_hashes(fragments, ids)['full']
                counts.update(ids)
                canonical_presentations += sum(fragment >= 128 and mask[fragment-128] == 1 for fragment in ids)
                checked_batches += 1
            assert counts == Counter({fragment: 4 for fragment in range(192)})
            assert canonical_presentations == 128
            hits = exact_horizon_scan(fragments, evaluation)
            expected_hits = [('pre', unit, 128+unit, 128) for unit in range(64) if mask[unit]]
            assert hits == expected_hits
            full_hits += len(hits)
            manifest = read(directory/'manifest.json')
            assert manifest['design_sha256'] == CONFIG_SHA and manifest['policy'] == policy and manifest['world_key'] == key
            assert manifest['original_dataset_dir'] == source['dataset_dir'] and manifest['training_seed'] == source['training_seed']
            assert manifest['source_evaluation_sha256'] == digest(old_path/'evaluation.npz')
            assert manifest['assignment_file_sha256'] == digest(assignments_path)
            assert manifest['files'] == {name: digest(directory/name) for name in ['train.npz', 'schedule.json']}
            assert manifest['training_executed'] is False and manifest['predictions_exist'] is False and manifest['executable_runner_provided'] is False
            audit = manifest['audit']
            expected_hits_json = [dict(period=p, unit_id=u, fragment_id=f, start=s, entirely_in_labels=True) for p, u, f, s in hits]
            assert audit == dict(status='passed_offline_intended_exposure_only', policy=policy, units=64, exposed_units=32,
                planned_updates=96, planned_fragment_presentations=768, replaced_probe_fragments=32,
                replacement_label_positions=512, actual_distinct_changed_scalar_values=changed_scalars,
                intended_canonical_pre_window_presentations=128, intended_canonical_pre_label_presentations=2048,
                actual_optimizer_updates=0, actual_consumed_training_examples=0, model_predictions_generated=False,
                exact_horizon_hits=expected_hits_json, all_contexts_and_background_history_unchanged=True,
                original_E_reconstruction_verified=True, input_array_sha256=array_digest(fragments))
            assert declared['policies'][policy] == dict(manifest_sha256=digest(directory/'manifest.json'), audit=audit)
            policies[policy] = dict(array_byte_equal=True, actual_differing_scalars=changed_scalars,
                expected_exposed_probe_count=32, exact_horizon_hits=len(hits), planned_updates=96,
                planned_fragment_presentations=768, planned_canonical_window_presentations=128,
                planned_canonical_label_presentations=2048, actual_updates=0, train_file_sha256=digest(directory/'train.npz'))
        result_worlds.append(dict(world_key=key, training_seed=source['training_seed'], new_arm_order=order,
            random_overlap_with_original_by_family=overlap, policies=policies))
    assert checked_scalars == 442368 and checked_batches == 1536 and checked_units == 1024 and checked_fragments == 3072 and full_hits == 512
    verify_hashes(baseline['sha256'])
    result = dict(status='PASS_offline_preparation_only', created_utc=datetime.now(timezone.utc).isoformat(),
        config_sha256=CONFIG_SHA, root_manifest_sha256=digest(DATA/'manifest.json'), verifier_sha256=digest(__file__),
        baseline_files_verified_unchanged=baseline_count, data_input_hashes_verified=data_count,
        old_prediction_file_hashes_verified_without_loading_predictions=prediction_count,
        prepared_payload_files_verified=len(expected_files), worlds_verified=8, policies_verified=16,
        training_float32_values_reconstructed_byte_identically=checked_scalars,
        schedule_batches_verified=checked_batches, unit_identity_rows_verified=checked_units,
        fragment_identity_rows_verified=checked_fragments, exact_intended_unique_horizon_hits=full_hits,
        exact_scan_scope='All 192x129 complete H=16 input/label subwindows against 128 pre/post evaluation horizons in every new arm; direct element equality',
        world_order=root['world_order'], worlds=result_worlds,
        intended_totals=dict(updates=1536, fragment_presentations=12288, canonical_windows=2048, canonical_labels=32768),
        actual_totals=dict(model_updates=0, model_forward_calls=0, model_predictions=0),
        execution=dict(project_builder_imported=False, new_worlds_generated=False, model_loaded=False,
            training=False, inference=False, new_prediction_values_read=False, scoring_experiment_run=False),
        interpretation='Only offline identity, assignment, numerical construction and planned dose were independently verified. No new policy model or effect exists; no runnable GPU package verified.')
    with OUTPUT.open('x') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: result[key] for key in ['status', 'baseline_files_verified_unchanged', 'data_input_hashes_verified',
        'prepared_payload_files_verified', 'policies_verified', 'training_float32_values_reconstructed_byte_identically',
        'schedule_batches_verified', 'exact_intended_unique_horizon_hits']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
