"""Prepare two new training policies on old development arrays, without ML.

This does not train, infer, reinterpret old E predictions, or simulate effects.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'protocol/complement_policy_design_v01.json'
PLAN_SHA = '6f1689bdab6127ec97e7f249f10783489b83ace46347c3481408d33823820730'
OUTPUT = ROOT/'data/controlled/complement_policy_v01'
FAMILIES = ['ar1', 'weekly', 'level_shift', 'variance_shift']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(str(a.dtype).encode()+json.dumps(a.shape).encode()+a.tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with path.open('x') as stream:
        stream.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def validate_mask(mask, families):
    require(mask.shape == families.shape == (64,) and np.isin(mask, [0, 1]).all(), 'Invalid policy mask')
    require(set(families.tolist()) == set(FAMILIES), 'Unexpected families')
    for family in FAMILIES:
        ids = families == family
        require(np.count_nonzero(ids) == 16 and np.sum(mask[ids]) == 8, 'Policy must expose 8/16 in every family')


def assign_random(master, world_index, families):
    mask = np.zeros(64, dtype=np.int8)
    for j, family in enumerate(FAMILIES):
        ids = np.flatnonzero(families == family)
        rng = np.random.default_rng(np.random.SeedSequence([master, world_index, 0, j]))
        mask[rng.permutation(ids)[:8]] = 1
    validate_mask(mask, families)
    return mask


def replace_probes(control, canonical, mask):
    require(control.dtype == canonical.dtype == np.float32, 'Native float32 required')
    require(control.shape == (192, 144) and canonical.shape == (64, 16), 'Fixed data shapes required')
    require(np.isfinite(control).all() and np.isfinite(canonical).all(), 'Non-finite labels')
    require(mask.shape == (64,) and np.isin(mask, [0, 1]).all(), 'Invalid assignment')
    result = control.copy()
    units = np.flatnonzero(mask)
    result[128+units, 128:] = canonical[units]
    return result


def exact_hits(train, evaluation):
    target_lookup = {}
    for period in ['pre', 'post']:
        target = evaluation[period+'_target']
        require(target.shape == (64, 16) and target.dtype == np.float32 and np.isfinite(target).all(), 'Invalid target array')
        for unit, values in enumerate(target):
            target_lookup.setdefault(values.tobytes(), []).append((period, unit))
    found = []
    for fragment, values in enumerate(train):
        for start in range(129):
            for period, unit in target_lookup.get(values[start:start+16].tobytes(), []):
                found.append(dict(period=period, unit_id=unit, fragment_id=fragment, start=start, entirely_in_labels=start >= 128))
    return found


def build_arm(control, original_e, evaluation, original_z, new_mask, families, source_batches, policy):
    validate_mask(original_z, families)
    validate_mask(new_mask, families)
    require(np.array_equal(original_e, replace_probes(control, evaluation['pre_target'], original_z)), 'Original E cannot be reconstructed from C')
    train = replace_probes(control, evaluation['pre_target'], new_mask)
    require(np.array_equal(train[:, :128], control[:, :128]) and np.array_equal(train[:128], control[:128]), 'Non-probe data changed')
    require(np.array_equal(control[128:, :128], evaluation['pre_context']), 'Probe evaluation contexts do not match')
    changed = np.flatnonzero(np.any(train != control, axis=1))
    require(np.array_equal(changed, 128+np.flatnonzero(new_mask)), 'Changed fragments differ from exposure mask')
    batches = []
    counts = Counter()
    require(len(source_batches) == 96, 'Expected 96 existing batches')
    for step, source in enumerate(source_batches):
        ids = source['fragment_ids']
        require(source['optimizer_step'] == step and len(ids) == len(set(ids)) == 8, 'Invalid source schedule')
        require(all(isinstance(i, int) and 0 <= i < 192 for i in ids), 'Invalid fragment identity')
        require(source['group_ids'] == list(range(8)), 'Input instance isolation changed')
        counts.update(ids)
        batches.append(dict(optimizer_step=step, round=source['round'], fragment_ids=ids,
            group_ids=list(range(8)), policy=policy, expected_fragment_batch_array_sha256=array_hash(train[ids])))
    require(counts == Counter({i: 4 for i in range(192)}), 'Fragments must occur exactly four times')
    hits = exact_hits(train, evaluation)
    expected = [dict(period='pre', unit_id=int(i), fragment_id=128+int(i), start=128, entirely_in_labels=True) for i in np.flatnonzero(new_mask)]
    require(hits == expected, 'Unintended exact horizon exposure or missing expected exposure')
    actual_scalar_changes = int(np.count_nonzero(train != control))
    audit = dict(status='passed_offline_intended_exposure_only', policy=policy, units=64, exposed_units=32,
        planned_updates=96, planned_fragment_presentations=768, replaced_probe_fragments=32,
        replacement_label_positions=512, actual_distinct_changed_scalar_values=actual_scalar_changes,
        intended_canonical_pre_window_presentations=128, intended_canonical_pre_label_presentations=2048,
        actual_optimizer_updates=0, actual_consumed_training_examples=0, model_predictions_generated=False,
        exact_horizon_hits=hits, all_contexts_and_background_history_unchanged=True,
        original_E_reconstruction_verified=True, input_array_sha256=array_hash(train))
    units = [dict(unit_id=i, family=str(families[i]), original_Z=int(original_z[i]), policy_exposed=int(new_mask[i])) for i in range(64)]
    fragments = [dict(fragment_id=k, kind='background' if k < 64 else 'early_history' if k < 128 else 'probe',
        unit_id=10000+k if k < 64 else k % 64, original_Z=None if k < 64 else int(original_z[k % 64]),
        policy_exposed=None if k < 64 else int(new_mask[k % 64]),
        label_source=('canonical_eval_pre' if new_mask[k % 64] else 'conditional_alternate') if k >= 128 else 'canonical_early_unscored') for k in range(192)]
    return train, dict(policy=policy, units=units, fragments=fragments, batches=batches), audit


def main():
    require(not OUTPUT.exists(), 'Refusing to overwrite new-policy data; inspect partial output on failure')
    require(sha(PLAN) == PLAN_SHA, 'Frozen design changed')
    plan = read(PLAN)
    require(np.__version__ == plan['assignment_recipe']['numpy_version'], 'Assignment NumPy version changed')
    for path, digest in plan['data_input_sha256'].items():
        require(sha(ROOT/path) == digest, 'Source changed: '+path)
    master = plan['assignment_recipe']['master_seed']
    orders = np.random.default_rng(np.random.SeedSequence([master, 0, 2])).permutation([0]*4+[1]*4)
    order = np.random.default_rng(np.random.SeedSequence([master, 0, 3])).permutation(np.arange(1, 9))
    OUTPUT.mkdir(parents=True)
    summaries = []
    for world_index, row in enumerate(plan['worlds'], 1):
        data = ROOT/row['dataset_dir']
        control = load_npz(data/'train_C.npz')['fragments']
        original_e = load_npz(data/'train_E.npz')['fragments']
        ev = load_npz(data/'evaluation.npz')
        schedule = read(data/'schedule.json')
        require([u['unit_id'] for u in schedule['units']] == list(range(64)), 'Source unit order changed')
        families = np.array([u['family'] for u in schedule['units']])
        z = ev['assigned_target'].copy()
        require(np.array_equal(z, [u['assigned_target'] for u in schedule['units']]), 'Original identity differs')
        require(exact_hits(control, ev) == [], 'Control contains an evaluation horizon')
        masks = dict(E_complement=(1-z).astype(np.int8), E_random=assign_random(master, world_index, families))
        world_out = OUTPUT/row['world_key']
        world_out.mkdir()
        np.savez(world_out/'assignments.npz', original_Z=z, **masks)
        policy_order = list(plan['new_policies_per_world'])
        if orders[world_index-1]:
            policy_order.reverse()
        policy_records = {}
        for policy in plan['new_policies_per_world']:
            train, new_schedule, audit = build_arm(control, original_e, ev, z, masks[policy], families, schedule['batches'], policy)
            directory = world_out/policy
            directory.mkdir()
            np.savez(directory/'train.npz', fragments=train)
            write(directory/'schedule.json', new_schedule)
            manifest = dict(design_sha256=PLAN_SHA, policy=policy, world_key=row['world_key'],
                original_dataset_dir=row['dataset_dir'], training_seed=row['training_seed'],
                source_evaluation_sha256=sha(data/'evaluation.npz'), assignment_file_sha256=sha(world_out/'assignments.npz'),
                files={name: sha(directory/name) for name in ['train.npz', 'schedule.json']}, audit=audit,
                training_executed=False, predictions_exist=False, executable_runner_provided=False)
            write(directory/'manifest.json', manifest)
            policy_records[policy] = dict(manifest_sha256=sha(directory/'manifest.json'), audit=audit)
        overlap = {family: int(np.sum(z[families == family]*masks['E_random'][families == family])) for family in FAMILIES}
        summaries.append(dict(world_key=row['world_key'], training_seed=row['training_seed'], new_arm_order=policy_order,
            random_overlap_with_original_by_family=overlap, random_equal_original=bool(np.array_equal(masks['E_random'], z)),
            random_equal_complement=bool(np.array_equal(masks['E_random'], 1-z)), policies=policy_records))
    write(OUTPUT/'manifest.json', dict(status='offline_data_preparation_passed_no_training', created_utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=PLAN_SHA, builder_sha256=sha(__file__), new_worlds_generated=0, old_development_worlds_reused=8,
        new_policy_arms_prepared=16, intended_total_updates=1536, actual_total_updates=0,
        intended_canonical_windows=2048, intended_canonical_labels=32768, predictions_exist=False,
        GPU_run_ready=False, world_order=['world_'+f'{int(i):02d}' for i in order], worlds=summaries,
        data_input_sha256=plan['data_input_sha256'],
        files={str(path.relative_to(OUTPUT)): sha(path) for path in sorted(OUTPUT.rglob('*')) if path.is_file()}))
    print(json.dumps(dict(status='offline_data_preparation_passed_no_training', worlds=8, arms=16, actual_updates=0,
                         output=str(OUTPUT), manifest_sha256=sha(OUTPUT/'manifest.json')), indent=2))


if __name__ == '__main__':
    main()
