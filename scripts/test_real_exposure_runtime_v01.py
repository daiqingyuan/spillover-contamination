"""Block-1 runner, schedule/dose, evaluation, assignment, gate and unscored-worker contracts.

Artificial ledgers, gates and runtime records only; no GPU, Torch, pretrained model or Colab.
"""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import run_real_exposure_v01 as p
import aggregate_real_exposure_worker_v01 as a

QUANTILES = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
SYNTH_BASE_SHA = '8ef35054319c8002c037b7f4bcdc93f7f3d08b998a6714ab8a61867e22d548a8'
COUNTERS = ['drawn_batches', 'training_steps_entered', 'forward_attempted', 'backward_completed',
            'raw_optimizer_step_attempted', 'raw_optimizer_step_returned', 'update_completed']


def config_path(worker):
    return p.ROOT/p.CONFIGS[worker-1]


def runtime_fixture(c, gpu=None, driver='580.82.07'):
    e = c['environment']
    gpu = gpu or p.ALLOWED_GPUS[0]
    return dict(versions=deepcopy(e['required_packages']),
        platform=dict(python='3.12.11', system='Linux', machine='x86_64', cuda_device_name=gpu, compiled_cuda='13.2', capability=[8, 0]),
        precision=dict(dtype='float32', matmul_tf32=False, cudnn_tf32=False, cudnn_benchmark=False, exact_bitwise_reproducibility_claimed=False),
        cuda_device_probe=dict(driver_versions=[driver], arithmetic_probe_passed=True),
        historical_environment_contract=dict(cuda_device_name=gpu, batch_gpu_name=gpu, capability=[8, 0], device_count=1,
            driver_version=driver, historical_driver=e['historical_driver'], driver_matches_historical=driver == e['historical_driver'],
            accepted=True, driver_compatibility_gate_passed=True, bitwise_common_random_numbers_verified=False))


def artificial_ledger(expected, base_sha, fields=None, metadata=None):
    fields = fields or {}
    events = [dict(kind='training_initialized', initial_state_sha256=base_sha, fresh_optimizer_state=True, **fields)]
    chain = base_sha
    for index, batch in enumerate(expected):
        final = hashlib.sha256(('artificial_'+str(index)).encode()).hexdigest()
        for phase in p.legacy.PHASES:
            event = dict(kind=phase, schedule_index=index, artificial_fixture=True, **fields)
            if phase == 'drawn':
                event['fragment_ids'] = batch['fragment_ids']
            if phase == 'forward_attempted':
                event.update(device='cuda', actual_batch_hashes={k: v for k, v in batch.items() if k.endswith('_hash')})
            if phase == 'finite_native_training_loss':
                event['value'] = 1.
            if phase == 'finite_gradients_before_optimizer':
                event.update(finite=True, gradient_tensors=1, gradient_device='cuda', l2_norm_after_native_clipping=.5)
            if phase == 'raw_optimizer_step_returned':
                event['cuda_synchronized'] = True
            if phase == 'update_completed':
                event.update(optimizer_step=index+1, fragment_ids=batch['fragment_ids'], state_before=chain, state_after=final,
                             all_state_finite=True, changed_parameter_tensor_count=1)
            events.append(event)
        chain = final
    steps = len(expected)
    audit = dict(status='passed', artificial_fixture=True, intended_batches=expected, events=events,
                 actual_consumed_training_examples=steps*8, metadata=metadata or {}, scientific_effect_experiment=bool(fields),
                 **{k: steps for k in COUNTERS})
    return audit, chain


def engineering_fixture(directory, c, gpu=None, **overrides):
    directory.mkdir(parents=True)
    fragments = np.arange(8*144, dtype=np.float32).reshape(8, 144)/100
    expected = p.expected_input_batches(fragments, [list(range(8))]*2)
    audit, chain = artificial_ledger(expected, p.BASE_SHA)
    np.savez(directory/'engineering_background.npz', fragments=fragments)
    p.write_json(directory/'audit.json', audit)
    p.write_json(directory/'intended_schedule.json', dict(batches=expected))
    result = dict(status='passed', artificial_fixture=True, device='cuda', batch_size=8, planned_steps=2, gradient_accumulation_steps=1,
        actual_verified_optimizer_updates=2, actual_forward_calls=2, actual_consumed_training_examples=16, base_all_state_unchanged=True,
        base_initial_state_sha256=p.BASE_SHA, base_final_state_sha256=p.BASE_SHA, expected_base_initial_state_sha256=p.BASE_SHA,
        study_dataset_opened=False, evaluation_data_opened=False, scientific_C_E_experiment=False, effect_metrics_computed=False,
        revision=c['model']['revision'], model=c['model']['id'], dtype='float32', finetune_mode='full', clone_final_state_sha256=chain,
        artifact_hashes={n: x['sha256'] for n, x in p.MODEL['artifacts'].items()}, native_quantiles=list(QUANTILES),
        script_hashes={n: c['frozen_files']['scripts/'+n]['sha256'] for n in (p.GATE_SCRIPT, p.RUNTIME_SCRIPT)},
        engineering_data_sha256=p.file_hash(directory/'engineering_background.npz'),
        platform=dict(cuda_device_name=gpu or p.ALLOWED_GPUS[0], cuda_capability=[8, 0], visible_gpu_count=1, cuda_available=True,
                      python='3.12.11', compiled_cuda='13.2', torch_runtime_version='2.15.0+cu132'),
        cuda_device_probe=dict(arithmetic_probe_passed=True, driver_versions=['580.82.07']))
    result.update(overrides)
    p.write_json(directory/'result.json', result)
    return directory/'result.json'


def shadow_root(td):
    """Temporary project view: real frozen inputs through symlinks, fresh evidence folders."""
    root = Path(td).resolve()
    (root/'data').mkdir()
    (root/'data/controlled').symlink_to(p.ROOT/'data/controlled', target_is_directory=True)
    (root/'protocol').symlink_to(p.ROOT/'protocol', target_is_directory=True)
    return root


def design_masks(world):
    """Independent re-derivation of the frozen assignment rules in protocol/real_exposure_design_v01.json."""
    master = p.read_json(p.ROOT/p.DESIGN)['master_seed']
    rng = lambda *key: np.random.default_rng(np.random.SeedSequence(list(key)))
    w = world-1
    out = {'C': np.zeros(64, dtype=np.int8)}
    z = np.zeros(64, dtype=np.int8)
    z[2*np.arange(32)+rng(master, 20, w).integers(0, 2, 32)] = 1
    out['Z'], out['Z_complement'] = z, (1-z).astype(np.int8)
    r = np.zeros(64, dtype=np.int8)
    r[2*np.arange(32)+rng(master, 21, w).integers(0, 2, 32)] = 1
    out['R'] = r
    bits = rng(master, 23, w).integers(0, 2, 32)
    low = np.zeros(64, dtype=np.int8)
    for s in range(4):
        for k in rng(master, 22, w, s).permutation(8)[:2]:
            pair = 8*s+int(k)
            low[2*pair+int(bits[pair])] = 1
    out['L'] = low
    return out


class ConfigContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.executions = {w: p.validate_execution_config(config_path(w)) for w in (1, 2)}

    def test_two_workers_own_disjoint_worlds_with_frozen_seeds_and_rotated_orders(self):
        one, two = self.executions[1], self.executions[2]
        self.assertEqual(one['world_order'], ['world_01', 'world_02', 'world_03', 'world_04'])
        self.assertEqual(two['world_order'], ['world_05', 'world_06', 'world_07', 'world_08'])
        self.assertFalse(set(one['world_order']) & set(two['world_order']))
        design = p.read_json(p.ROOT/p.DESIGN)
        manifest = p.read_json(p.ROOT/p.DATA/'manifest.json')
        positions = Counter()
        for worker in (1, 2):
            for row in self.executions[worker]['worlds']:
                c = p.load_world_config(config_path(worker), row['world_key'])
                seed = int(np.random.SeedSequence([design['master_seed'], 10, row['world']-1]).generate_state(1)[0])
                meta = p.read_json(p.ROOT/c['dataset_dir']/'world_metadata.json')
                self.assertEqual(c['training']['seed'], seed)
                self.assertEqual(c['training']['data_seed'], seed)
                self.assertEqual(meta['training_seed'], seed)
                self.assertEqual([w for w in manifest['worlds'] if w['world'] == row['world']][0]['training_seed'], seed)
                self.assertEqual(c['arm_order'], p.policy_order(row['world']))
                self.assertEqual(sorted(c['arm_order']), sorted(p.POLICIES))
                positions.update((policy, i) for i, policy in enumerate(c['arm_order']))
        self.assertEqual(set(positions), {(q, i) for q in p.POLICIES for i in range(5)})
        self.assertEqual(sum(positions.values()), 40)

    def test_frozen_inventory_pins_world_data_and_execution_sources_only(self):
        required_scripts = {'scripts/controlled_training_cuda_runtime.py', 'scripts/run_controlled_replication_world_v01.py',
                            'scripts/smoke_real_exposure_cuda_v01.py', 'scripts/aggregate_real_exposure_worker_v01.py',
                            'scripts/real_exposure_scoring_v01.py', 'scripts/analyze_real_exposure_v01.py'}
        for worker, execution in self.executions.items():
            frozen = set(execution['frozen_files'])
            self.assertTrue(required_scripts <= frozen)
            self.assertTrue({p.DESIGN, p.AMENDMENT, p.DATA+'/manifest.json'} <= frozen)
            for key in execution['world_order']:
                d = f'{p.DATA}/{key}'
                self.assertTrue({f'{d}/evaluation.npz', f'{d}/assignments.npz', f'{d}/world_metadata.json'} <= frozen)
                self.assertTrue({f'{d}/{q}/{n}' for q in p.POLICIES for n in ('train.npz', 'schedule.json')} <= frozen)
            other = self.executions[3-worker]['world_order']
            self.assertFalse(any(any(f'/{k}/' in name for k in other) for name in frozen))
            self.assertNotIn('scripts/run_real_exposure_v01.py', frozen)
            self.assertFalse(any(name.startswith(('evidence/', 'dist/', 'notebooks/')) or name.endswith('.safetensors') for name in frozen))

    def test_base_pin_is_full_chronos2_never_the_synth_base(self):
        for execution in self.executions.values():
            self.assertEqual(execution['model'], p.MODEL)
            self.assertEqual(execution['engineering_gate']['script'], 'scripts/'+p.GATE_SCRIPT)
            self.assertEqual(execution['engineering_gate']['expected_base_initial_state_sha256'], p.BASE_SHA)
            self.assertEqual(tuple(execution['environment']['gpu_names_allowed_exact']), p.ALLOWED_GPUS)
            self.assertIs(execution['environment']['cross_worker_gpu_equality_required'], False)
            self.assertIs(execution['pairing_handshake'], False)
        self.assertEqual(p.MODEL['id'], 'autogluon/chronos-2')
        self.assertNotEqual(p.BASE_SHA, SYNTH_BASE_SHA)
        self.assertEqual(p.legacy.BASE_SHA, SYNTH_BASE_SHA)
        self.assertEqual(p.CACHE_REPO_DIR, 'models--autogluon--chronos-2')
        self.assertEqual(p.CANONICAL_DOSE, {'C': 0, 'Z': 96, 'Z_complement': 96, 'R': 96, 'L': 24})
        import smoke_real_exposure_cuda_v01 as gate
        self.assertEqual((gate.MODEL, gate.REVISION, gate.EXPECTED_BASE_SHA, gate.CACHE_REPO_DIR),
                         (p.MODEL['id'], p.MODEL['revision'], p.BASE_SHA, p.CACHE_REPO_DIR))
        self.assertEqual({n: dict(bytes=s, sha256=h) for n, (s, h) in gate.ARTIFACTS.items()}, p.MODEL['artifacts'])

    def test_changed_config_byte_unknown_path_and_outside_path_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            target = root/p.CONFIGS[0]
            target.parent.mkdir(parents=True)
            target.write_bytes(config_path(1).read_bytes()+b' ')
            with self.assertRaisesRegex(RuntimeError, 'configuration changed'):
                p.validate_execution_config(root=root)
            with self.assertRaisesRegex(RuntimeError, 'outside the project'):
                p.validate_execution_config(target)
        with self.assertRaisesRegex(RuntimeError, 'Unreviewed'):
            p.validate_execution_config(p.ROOT/'protocol/spillover_execution_v01_part1.json')

    def test_changed_frozen_input_is_rejected(self):
        execution = self.executions[1]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            for relative in list(execution['frozen_files'])+[p.CONFIGS[0]]:
                (root/relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p.ROOT/relative, root/relative)
            self.assertEqual(p.validate_execution_config(root/p.CONFIGS[0], root)['worker_id'], 1)
            victim = root/p.DATA/'world_02/L/train.npz'
            payload = bytearray(victim.read_bytes())
            payload[-40] ^= 1
            victim.write_bytes(bytes(payload))
            with self.assertRaisesRegex(RuntimeError, 'File content changed'):
                p.validate_execution_config(root/p.CONFIGS[0], root)

    def test_wrong_worker_historical_and_malformed_world_keys_refused(self):
        for key in ('world_05', 'world_09', 'world_1', 'world_00', 's01_G0_R1', 'world_01/../world_05'):
            with self.assertRaises(RuntimeError):
                p.load_world_config(config_path(1), key)
        with self.assertRaises(RuntimeError):
            p.load_world_config(config_path(2), 'world_01')


class ScheduleAndDoseContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = p.load_world_config(config_path(1), 'world_02')
        cls.fragments, cls.meta, cls.slots = p.load_training(cls.c, 'Z')

    def test_all_forty_policy_schedules_share_world_batches_and_complete_doses(self):
        checked = 0
        for worker in (1, 2):
            for key in p.validate_execution_config(config_path(worker))['world_order']:
                c = p.load_world_config(config_path(worker), key)
                _, _, control = p.load_training(c, 'C')
                for policy in p.POLICIES:
                    fragments, meta, slots = p.load_training(c, policy)
                    self.assertEqual(slots, control)
                    self.assertEqual(Counter(i for ids in slots for i in ids), Counter({i: 3 for i in range(256)}))
                    for r in range(3):
                        self.assertEqual(sorted(i for ids in slots[32*r:32*r+32] for i in ids), list(range(256)))
                    dose = p.completed_dose(dict(events=[dict(kind='update_completed', fragment_ids=ids) for ids in slots]), meta, policy)
                    self.assertEqual(dose['canonical_target_pre_window_presentations'], p.CANONICAL_DOSE[policy])
                    self.assertEqual(dose['canonical_target_pre_label_presentations'], 16*p.CANONICAL_DOSE[policy])
                    self.assertEqual(dose['fragment_presentations'], 768)
                    self.assertEqual(dose['exposed_evaluation_units'], p.EXPOSED_UNITS[policy])
                    checked += 1
        self.assertEqual(checked, 40)

    def test_tampered_schedules_are_rejected(self):
        def mutate(change):
            bad = deepcopy(self.meta)
            change(bad)
            with self.assertRaises(RuntimeError):
                p.validate_schedule(bad, self.fragments, 'Z', self.c['world'])
        mutate(lambda m: m['batches'][0]['fragment_ids'].__setitem__(0, m['batches'][0]['fragment_ids'][1]))
        mutate(lambda m: m['batches'][5].update(round=1))
        mutate(lambda m: m['batches'][1].update(optimizer_step=True))
        mutate(lambda m: m['batches'][3].update(policy='Z'))
        mutate(lambda m: m['batches'][7]['fragment_ids'].__setitem__(2, 256))
        mutate(lambda m: m['batches'].pop())
        mutate(lambda m: m.update(rounds=4))
        mutate(lambda m: m.update(policy='R'))
        mutate(lambda m: m.update(world=3))
        mutate(lambda m: m['fragment_kinds'].__setitem__(200, 'internal_pre_context'))
        mutate(lambda m: m['probe_slot_exposed'].__setitem__(m['probe_slot_exposed'].index(0), 1))
        mutate(lambda m: m.update(extra=True))
        swap = deepcopy(self.meta)
        a_ids, b_ids = swap['batches'][0]['fragment_ids'], swap['batches'][40]['fragment_ids']
        a_ids[0], b_ids[0] = b_ids[0], a_ids[0]
        with self.assertRaisesRegex(RuntimeError, 'exactly once'):
            p.validate_schedule(swap, self.fragments, 'Z', self.c['world'])

    def test_tampered_fragments_are_rejected(self):
        for bad in (self.fragments.astype(np.float64), self.fragments[:192], np.where(np.arange(256)[:, None] == 3, np.nan, self.fragments).astype(np.float32)):
            with self.assertRaises(RuntimeError):
                p.validate_schedule(self.meta, bad, 'Z', self.c['world'])

    def test_completed_dose_rejects_partial_duplicated_or_relabelled_training(self):
        commits = [dict(kind='update_completed', fragment_ids=ids) for ids in self.slots]
        with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
            p.completed_dose(dict(events=commits[:-1]), self.meta, 'Z')
        twice = deepcopy(commits)
        twice[0]['fragment_ids'] = twice[1]['fragment_ids']
        with self.assertRaisesRegex(RuntimeError, 'fragment dose'):
            p.completed_dose(dict(events=twice), self.meta, 'Z')
        with self.assertRaises(RuntimeError):
            p.completed_dose(dict(events=commits), self.meta, 'R')
        relabel = deepcopy(self.meta)
        relabel['probe_slot_exposed'] = [0]*64
        with self.assertRaises(RuntimeError):
            p.completed_dose(dict(events=commits), relabel, 'Z')

    def test_training_loader_opens_only_its_own_policy_archive(self):
        actual, opened = p.np.load, []

        def trace(path, *args, **kwargs):
            opened.append(Path(path))
            return actual(path, *args, **kwargs)
        with patch.object(p.np, 'load', side_effect=trace):
            p.load_training(self.c, 'L')
        self.assertEqual(opened, [p.ROOT/self.c['dataset_dir']/'L/train.npz'])
        self.assertNotIn('evaluation.npz', inspect.getsource(p.do_train))
        for policy in ('F', 'E_original', 'P_A0', 'unknown'):
            with self.assertRaises(RuntimeError):
                p.load_training(self.c, policy)


class EvaluationAndAssignmentContracts(unittest.TestCase):
    def evaluation(self, c):
        with np.load(p.ROOT/c['dataset_dir']/'evaluation.npz', allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files}

    def test_all_worlds_arrays_masks_metadata_and_leak_scan_validate(self):
        for worker in (1, 2):
            for key in p.validate_execution_config(config_path(worker))['world_order']:
                c = p.load_world_config(config_path(worker), key)
                ev = self.evaluation(c)
                masks = p.validate_evaluation_arrays(ev, c)
                meta = p.validate_world_metadata(c, masks)
                self.assertEqual([u['stratum'] for u in meta['units']], [i//16 for i in range(64)])
                for name, expected in design_masks(c['world']).items():
                    self.assertTrue(np.array_equal(masks[name], expected), name)
                self.assertEqual(p.evaluation_contexts(ev).shape, (192, 128))
                self.assertTrue(np.array_equal(p.evaluation_contexts(ev)[64:128], ev['post_near_context']))
                self.assertEqual(p.evaluation_targets(ev).shape, (3, 64, 16))
                control, _, _ = p.load_training(c, 'C')
                self.assertEqual(p.exact_hits(control, ev['pre_target']), [])
                self.assertEqual(p.exact_hits(control, np.concatenate([ev['post_near_target'], ev['post_far_target']])), [])

    def test_tampered_evaluation_arrays_are_rejected(self):
        c = p.load_world_config(config_path(2), 'world_06')
        good = self.evaluation(c)
        p.validate_evaluation_arrays(good, c)

        def reject(change):
            bad = {k: v.copy() for k, v in good.items()}
            change(bad)
            with self.assertRaises(RuntimeError):
                p.validate_evaluation_arrays(bad, c)
        reject(lambda e: e.pop('post_far_target'))
        reject(lambda e: e.update(assigned_target=np.zeros(64, dtype=np.int8)))
        reject(lambda e: e.update(pre_target=e['pre_target'].astype(np.float64)))
        reject(lambda e: e.update(post_far_context=e['post_far_context'][:, 1:]))
        reject(lambda e: e['post_near_target'].__setitem__((3, 4), np.nan))
        reject(lambda e: e['post_far_target'].__setitem__((5, 0), -1.0))
        reject(lambda e: e['scale_lag7_fixed_pre_context'].__setitem__(7, np.nextafter(e['scale_lag7_fixed_pre_context'][7], np.float32(1e9))))
        reject(lambda e: e['post_near_context'].__setitem__((0, -1), e['post_near_context'][0, -1]+1))

    def test_tampered_assignments_are_rejected(self):
        good = design_masks(1)
        p.validate_assignments(good)

        def reject(change):
            bad = {k: v.copy() for k, v in good.items()}
            change(bad)
            with self.assertRaises(RuntimeError):
                p.validate_assignments(bad)
        reject(lambda m: m['Z_complement'].__setitem__(0, 1-m['Z_complement'][0]))
        reject(lambda m: m['R'].__setitem__(slice(0, 2), [1, 1]))
        reject(lambda m: m['C'].__setitem__(5, 1))
        reject(lambda m: m.update(Z=m['Z'].astype(np.int64)))
        reject(lambda m: m.pop('L'))
        moved = {k: v.copy() for k, v in good.items()}
        low = moved['L']
        src = int(np.flatnonzero(low[:16])[0])
        dst = next(i for i in range(16, 32) if low[i] == 0 and low[i ^ 1] == 0)
        low[src], low[dst] = 0, 1
        with self.assertRaisesRegex(RuntimeError, 'strata'):
            p.validate_assignments(moved)

    def test_exact_hit_scanner_finds_planted_windows_only(self):
        fragments = np.arange(4*144, dtype=np.float32).reshape(4, 144)
        targets = np.stack([fragments[2, 50:66], np.full(16, -7, dtype=np.float32)])
        self.assertEqual(p.exact_hits(fragments, targets), [(2, 50, 0)])
        fragments[0, 128:] = targets[1]
        self.assertEqual(p.exact_hits(fragments, targets), [(0, 128, 1), (2, 50, 0)])


class PreflightAndGateContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = p.load_world_config(config_path(1), 'world_01')
        cls.identity = p.stage_identity(config_path(1), cls.c)

    def test_artificial_preflight_binds_gate_and_all_five_policies(self):
        with tempfile.TemporaryDirectory() as td:
            root = shadow_root(td)
            output = root/'evidence/controlled_scientific/real_exposure_v01_worker1_fixture/world_01'
            output.mkdir(parents=True)
            gate = engineering_fixture(root/'evidence/controlled_startup/real_exposure_v01_worker1_fixture_b8_gate', self.c,
                                       gpu='NVIDIA A100-SXM4-80GB')
            with patch.object(p, 'ROOT', root):
                p.do_preflight(output, self.c, self.identity, gate)
            receipt = p.verify_preflight(output, self.identity)
            self.assertEqual(receipt['batch_gpu_name'], 'NVIDIA A100-SXM4-80GB')
            self.assertEqual(sorted(receipt['intended_batches']), sorted(p.POLICIES))
            self.assertTrue(all(len(v) == 96 for v in receipt['intended_batches'].values()))
            self.assertEqual(len(receipt['intended_evaluation_context_hashes']), 24)
            self.assertEqual(receipt['arm_order'], self.c['arm_order'])
            for policy, report in receipt['policies'].items():
                self.assertEqual(report['policy_exposed_units'], p.EXPOSED_UNITS[policy])
                self.assertEqual(report['changed_fragment_rows_vs_C'], p.EXPOSED_UNITS[policy])
                self.assertEqual(report['exact_pre_target_hits'], p.EXPOSED_UNITS[policy])
                self.assertEqual(report['planned_canonical_window_presentations'], p.CANONICAL_DOSE[policy])
            self.assertFalse(receipt['effect_metrics_computed'])
            self.assertEqual(receipt['actual_training_updates'], 0)
            bad = dict(receipt, batch_run_id='real_exposure_v01_worker2_other')
            p.write_json(output/'preflight.json', bad)
            with self.assertRaises(RuntimeError):
                p.verify_preflight(output, self.identity)

    def test_gpu_model_change_within_one_worker_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = shadow_root(td)
            run = root/'evidence/controlled_scientific/real_exposure_v01_worker1_fixture'
            previous = run/'world_01'
            previous.mkdir(parents=True)
            p.write_json(previous/'preflight.json', dict(batch_gpu_name='NVIDIA A100-SXM4-80GB'))
            output = run/'world_02'
            output.mkdir()
            c = p.load_world_config(config_path(1), 'world_02')
            gate = engineering_fixture(root/'evidence/controlled_startup/real_exposure_v01_worker1_fixture_b8_gate', c, gpu='NVIDIA A100-SXM4-40GB')
            with patch.object(p, 'ROOT', root):
                with self.assertRaisesRegex(RuntimeError, 'GPU model changed'):
                    p.do_preflight(output, c, p.stage_identity(config_path(1), c), gate)
            self.assertFalse((output/'preflight.json').exists())

    def test_gate_failure_stops_before_scientific_arrays(self):
        output = p.ROOT/'evidence/controlled_scientific/real_exposure_v01_worker1_fixture/world_01'
        gate = p.ROOT/'evidence/controlled_startup/real_exposure_v01_worker1_fixture_b8_gate/result.json'
        with patch.object(p, 'validate_gate', side_effect=RuntimeError('failed gate')), \
                patch.object(p.np, 'load', side_effect=AssertionError('scientific input opened')):
            with self.assertRaisesRegex(RuntimeError, 'failed gate'):
                p.do_preflight(output, self.c, self.identity, gate)

    def test_gate_refuses_synth_base_wrong_model_sources_artifacts_or_settings(self):
        synth = {'config.json': '01fd2b164b1ea49588624d369c37fcd67acfc12735c1082d79f5ec14a4d7cf37',
                 'model.safetensors': '920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e'}
        cases = [dict(base_initial_state_sha256=SYNTH_BASE_SHA), dict(base_final_state_sha256=SYNTH_BASE_SHA),
                 dict(expected_base_initial_state_sha256=SYNTH_BASE_SHA), dict(model='autogluon/chronos-2-synth'),
                 dict(revision='3607918a9fd027d5c465d8213e46b98e2c041cea'), dict(artifact_hashes=synth),
                 dict(script_hashes={'smoke_controlled_training_cuda.py': '0'*64, p.RUNTIME_SCRIPT: '0'*64}),
                 dict(native_quantiles=[0.1, 0.5, 0.9]), dict(planned_steps=3), dict(batch_size=2), dict(study_dataset_opened=True),
                 dict(dtype='bfloat16'), dict(actual_verified_optimizer_updates=1)]
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            good = engineering_fixture(base/'good', self.c)
            self.assertEqual(p.validate_gate(good, self.c)['status'], 'passed')
            for i, override in enumerate(cases):
                path = engineering_fixture(base/f'bad_{i}', self.c, **override)
                with self.assertRaises(RuntimeError, msg=str(override)):
                    p.validate_gate(path, self.c)
            tampered = engineering_fixture(base/'tampered', self.c)
            np.savez(tampered.parent/'engineering_background.npz', fragments=np.zeros((8, 144), dtype=np.float32))
            with self.assertRaisesRegex(RuntimeError, 'engineering data hash'):
                p.validate_gate(tampered, self.c)

    def test_gate_hardware_binds_either_a100_and_rejects_other_devices(self):
        with tempfile.TemporaryDirectory() as td:
            gate = p.read_json(engineering_fixture(Path(td)/'g', self.c))
        for name in p.ALLOWED_GPUS:
            g = deepcopy(gate)
            g['platform']['cuda_device_name'] = name
            self.assertEqual(p.validate_gate_hardware(g), name)
        for path, value in [(('platform', 'cuda_device_name'), 'NVIDIA L4'), (('platform', 'cuda_device_name'), 'NVIDIA H100 80GB HBM3'),
                            (('platform', 'cuda_capability'), [9, 0]), (('platform', 'python'), '3.12.10'),
                            (('platform', 'torch_runtime_version'), '2.15.0+cpu'), (('cuda_device_probe', 'driver_versions'), ['575.57.08']),
                            (('cuda_device_probe', 'driver_versions'), ['580.82.07', '580.82.07'])]:
            g = deepcopy(gate)
            g[path[0]][path[1]] = value
            with self.assertRaises(RuntimeError):
                p.validate_gate_hardware(g)

    def test_fresh_gate_path_and_output_identity(self):
        output = p.ROOT/'evidence/controlled_scientific/real_exposure_v01_worker1_fixture/world_01'
        p.validate_world_output(output, self.c)
        p.validate_fresh_gate_path(output, p.ROOT/'evidence/controlled_startup/real_exposure_v01_worker1_fixture_b8_gate/result.json')
        for bad in [output.with_name('world_02'), output.parent.with_name('real_exposure_v01_worker2_fixture')/'world_01',
                    output.parent.with_name('real_exposure_v01_worker1_')/'world_01', p.ROOT/'evidence/other/real_exposure_v01_worker1_x/world_01']:
            with self.assertRaises(RuntimeError):
                p.validate_world_output(bad, self.c)
        for gate in [p.ROOT/'evidence/controlled_startup/spillover_stress_v01_part1_x_b8_gate/result.json',
                     p.ROOT/'evidence/controlled_startup/real_exposure_v01_worker1_older_b8_gate/result.json']:
            with self.assertRaises(RuntimeError):
                p.validate_fresh_gate_path(output, gate)


class RuntimeRecordContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = p.load_world_config(config_path(2), 'world_05')
        cls.identity = p.stage_identity(config_path(2), cls.c)

    def test_runtime_record_accepts_bound_a100_and_rejects_drift(self):
        for gpu in p.ALLOWED_GPUS:
            p.verify_runtime_record(runtime_fixture(self.c, gpu), self.c, expected_gpu=gpu)
        p.verify_runtime_record(runtime_fixture(self.c, driver='590.10.01'), self.c)
        good = runtime_fixture(self.c)
        for change in [lambda x: x['precision'].update(matmul_tf32=True), lambda x: x['versions'].update(numpy='2.2.6'),
                       lambda x: x['historical_environment_contract'].update(bitwise_common_random_numbers_verified=True),
                       lambda x: x['platform'].update(capability=[9, 0]), lambda x: x['platform'].update(python='3.12.10'),
                       lambda x: x['cuda_device_probe'].update(driver_versions=['580.82.08'])]:
            bad = deepcopy(good)
            change(bad)
            with self.assertRaises(RuntimeError):
                p.verify_runtime_record(bad, self.c)
        with self.assertRaises(RuntimeError):
            p.verify_runtime_record(runtime_fixture(self.c, driver='575.57.08'), self.c)
        with self.assertRaises(RuntimeError):
            p.verify_runtime_record(runtime_fixture(self.c, 'NVIDIA A100-SXM4-40GB'), self.c, expected_gpu='NVIDIA A100-SXM4-80GB')

    def test_cached_base_accepts_only_the_pinned_full_model_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            payloads = {'config.json': b'{"artificial": true}', 'model.safetensors': b'artificial-weights'}
            model = deepcopy(p.MODEL)
            model['artifacts'] = {n: dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest()) for n, b in payloads.items()}

            def layout(repo_dir, revision, split=False):
                paths = {}
                for i, (name, payload) in enumerate(payloads.items()):
                    rev = revision if not (split and i) else revision+'_other'
                    path = base/repo_dir/'snapshots'/rev/name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)
                    paths[name] = path
                return paths

            def run(paths, c_model=model):
                hub = types.ModuleType('huggingface_hub')
                hub.hf_hub_download = lambda repo, name, revision, local_files_only, token: str(paths[name])
                with patch.dict(sys.modules, {'huggingface_hub': hub}), patch.object(p, 'MODEL', model):
                    return p.cached_base(dict(self.c, model=c_model))
            good = layout('a/models--autogluon--chronos-2', p.MODEL['revision'])
            self.assertEqual(run(good), good['config.json'].parent)
            for bad in [layout('b/models--autogluon--chronos-2-synth', p.MODEL['revision']),
                        layout('c/models--autogluon--chronos-2', '3607918a9fd027d5c465d8213e46b98e2c041cea'),
                        layout('d/models--autogluon--chronos-2', p.MODEL['revision'], split=True)]:
                with self.assertRaises(RuntimeError):
                    run(bad)
            corrupted = layout('e/models--autogluon--chronos-2', p.MODEL['revision'])
            corrupted['model.safetensors'].write_bytes(b'artificial-weightZ')
            with self.assertRaisesRegex(RuntimeError, 'File content changed'):
                run(corrupted)
            with self.assertRaisesRegex(RuntimeError, 'Only the reviewed'):
                run(good, c_model=dict(model, revision='0'*40))

    def test_replay_and_overwrite_are_refused_before_model_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td)/'real_exposure_v01_worker2_fixture/world_05'
            (output/'arms/L').mkdir(parents=True)
            (output/'evaluation/L').mkdir(parents=True)
            with patch.object(p, 'verify_preflight', return_value=dict(batch_run_id=output.parent.name, batch_gpu_name=p.ALLOWED_GPUS[0])), \
                    patch.object(p, 'require_training_order'), patch.object(p, 'verify_arm', return_value=dict(clone_final_state_sha256='a'*64)), \
                    patch.object(p, 'cuda_runtime', side_effect=AssertionError('GPU touched')):
                for stage in (p.do_train, p.do_evaluate):
                    with self.assertRaises(FileExistsError):
                        stage(output, 'L', self.c, self.identity)
            (output/'evaluation/F').mkdir()
            with patch.object(p, 'verify_preflight', return_value=dict(batch_run_id=output.parent.name, batch_gpu_name=p.ALLOWED_GPUS[0])), \
                    patch.object(p, 'cuda_runtime', side_effect=AssertionError('GPU touched')):
                with self.assertRaisesRegex(RuntimeError, 'Frozen F must be evaluated before'):
                    p.do_evaluate(output, 'F', self.c, self.identity)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            existing = root/'evidence/controlled_scientific/real_exposure_v01_worker2_x/world_05'
            existing.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                p.legacy.prepare_run(existing, create=True, root=root)
            with self.assertRaises(RuntimeError):
                p.legacy.prepare_run(root/'elsewhere/world_05', create=True, root=root)

    def test_training_order_requires_f_and_predecessors_and_no_future(self):
        order = self.c['arm_order']
        calls = []
        with tempfile.TemporaryDirectory() as td:
            output = Path(td)/'world_05'
            output.mkdir()
            with patch.object(p, 'verify_evaluation', side_effect=lambda o, m, *x, **k: calls.append(m)):
                p.require_training_order(output, order[2], self.c, self.identity)
                self.assertEqual(calls, ['F', order[0], order[1]])
                (output/'arms'/order[4]).mkdir(parents=True)
                with self.assertRaisesRegex(RuntimeError, 'Future policy'):
                    p.require_training_order(output, order[2], self.c, self.identity)
            with self.assertRaises(RuntimeError):
                p.require_training_order(output, 'F', self.c, self.identity)

    def test_native_median_contexts_and_isolation(self):
        contexts = np.arange(8*128, dtype=np.float32).reshape(8, 128)
        args = dict(context=contexts, future_covariates=np.full((8, 16), np.nan, dtype=np.float32),
                    group_ids=np.arange(8, dtype=np.int64), num_output_patches=1)
        self.assertEqual(p.validate_prediction_batch(args, contexts)['input_count'], 8)
        for bad in (dict(args, group_ids=np.zeros(8, dtype=np.int64)), dict(args, future_covariates=np.zeros((8, 16), dtype=np.float32)),
                    dict(args, context=contexts[::-1].copy()), dict(args, future_target=np.zeros((8, 16), dtype=np.float32))):
            with self.assertRaises(RuntimeError):
                p.validate_prediction_batch(bad, contexts)
        outputs = [np.arange(21*16, dtype=np.float32).reshape(1, 21, 16)+i for i in range(3)]
        median = p.extract_native_median(outputs, QUANTILES, 3)
        self.assertTrue(np.array_equal(median[1], outputs[1][0, 10]))
        with self.assertRaises(RuntimeError):
            p.extract_native_median(outputs, [q for q in QUANTILES if q != 0.5]+[0.51], 3)
        source = inspect.getsource(p.do_evaluate)
        self.assertIn('cross_learning=False', source)
        self.assertIn('predictions = median.reshape(len(PERIODS), UNITS, HORIZON)', source)
        self.assertEqual(p.PERIODS, ('pre', 'post_near', 'post_far'))

    def test_ledger_validation_requires_full_base_and_policy_identity(self):
        fragments, meta, slots = p.load_training(self.c, 'L')
        expected = p.expected_input_batches(fragments, slots)
        keys = p.ledger_keys('L', self.identity)
        metadata = dict(arm='L', world_id=self.c['world_id'], **keys, base_initial_state_sha256=p.BASE_SHA,
                        seed=self.c['training']['seed'], model_revision=p.MODEL['revision'], model_id=p.MODEL['id'])
        audit, chain = artificial_ledger(expected, p.BASE_SHA, dict(arm='L', world_id=self.c['world_id'], **keys), metadata)
        self.assertEqual(p.validate_ledger(audit, expected, 96, 8, arm='L', world_id=self.c['world_id']), chain)
        p.validate_policy_ledger_identity(audit, 'L', self.identity)
        synth, _ = artificial_ledger(expected, SYNTH_BASE_SHA, dict(arm='L', world_id=self.c['world_id'], **keys), metadata)
        with self.assertRaises(RuntimeError):
            p.validate_ledger(synth, expected, 96, 8, arm='L', world_id=self.c['world_id'])
        for key in keys:
            bad = deepcopy(audit)
            bad['events'][17].pop(key)
            with self.assertRaises(RuntimeError):
                p.validate_policy_ledger_identity(bad, 'L', self.identity)
        bad = deepcopy(audit)
        bad['metadata']['model_id'] = 'autogluon/chronos-2-synth'
        with self.assertRaises(RuntimeError):
            p.validate_policy_ledger_identity(bad, 'L', self.identity)
        short = deepcopy(audit)
        short['events'] = short['events'][:-9]
        with self.assertRaises(RuntimeError):
            p.validate_ledger(short, expected, 96, 8, arm='L', world_id=self.c['world_id'])


class WorkerAggregateContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name).resolve()/'real_exposure_v01_worker1_artificial'
        self.folder.mkdir()
        self.cfg = config_path(1)
        self.config = p.validate_execution_config(self.cfg)
        self.cells, self.events = {}, []
        for index, key in enumerate(self.config['world_order']):
            (self.folder/key).mkdir()
            c = p.load_world_config(self.cfg, key)
            self.cells[key] = dict(p.stage_identity(self.cfg, c), status='passed', batch_run_id=self.folder.name,
                batch_gpu_name=p.ALLOWED_GPUS[1], started_utc=f'2026-11-07T00:{index*2:02d}:00+00:00',
                finished_utc=f'2026-11-07T00:{index*2+1:02d}:00+00:00', actual_canonical_windows_per_policy=dict(p.CANONICAL_DOSE),
                final_weight_files={q: dict(bytes=477930472, sha256=str(index)*64) for q in p.POLICIES})

    def completion(self, folder, config, key, require_saved=False):
        self.assertTrue(require_saved)
        self.events.append(key)
        return self.cells[key]

    def aggregate(self):
        with patch.object(a, 'verify_world', side_effect=self.completion):
            return a.aggregate(self.folder, self.cfg)

    def test_all_four_worlds_complete_without_scoring(self):
        result = self.aggregate()
        self.assertEqual(self.events, self.config['world_order'])
        self.assertEqual((result['new_policy_count'], result['evaluation_model_count']), (20, 24))
        self.assertEqual((result['actual_total_optimizer_updates'], result['actual_total_evaluation_forwards']), (1920, 576))
        self.assertEqual(result['actual_total_canonical_windows'], 1248)
        self.assertEqual((result['final_weight_files'], result['weight_bytes']), (20, 20*477930472))
        self.assertFalse(result['effect_metrics_computed'])
        self.assertTrue(result['awaiting_peer_and_local_audit'])
        self.assertEqual(result['batch_gpu_name'], p.ALLOWED_GPUS[1])

    def test_replay_mixed_run_gpu_order_extra_or_missing_world_rejected(self):
        first = self.config['world_order'][0]
        (self.folder/first/'result.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError, 'replay'):
            self.aggregate()
        (self.folder/first/'result.json').unlink()
        for field, value in [('batch_run_id', 'other'), ('batch_gpu_name', p.ALLOWED_GPUS[0]), ('finished_utc', '2026-11-08T00:00:00+00:00')]:
            original = self.cells[first][field]
            self.cells[first][field] = value
            with self.assertRaises(RuntimeError):
                self.aggregate()
            self.cells[first][field] = original
        self.cells[first]['actual_canonical_windows_per_policy'] = dict(p.CANONICAL_DOSE, L=23)
        with self.assertRaisesRegex(RuntimeError, 'canonical'):
            self.aggregate()
        self.cells[first]['actual_canonical_windows_per_policy'] = dict(p.CANONICAL_DOSE)
        (self.folder/'world_05').mkdir()
        with self.assertRaisesRegex(RuntimeError, 'four-world'):
            self.aggregate()
        (self.folder/'world_05').rmdir()
        (self.folder/first).rename(self.folder/'moved')
        with self.assertRaises(RuntimeError):
            self.aggregate()


class UnscoredWorldContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name).resolve()/'real_exposure_v01_worker2_artificial'
        self.folder.mkdir()
        self.cfg = config_path(2)
        self.key = 'world_07'
        self.c = p.load_world_config(self.cfg, self.key)
        self.directory = self.folder/self.key
        self.directory.mkdir()
        env = runtime_fixture(self.c, p.ALLOWED_GPUS[0])
        start = datetime(2026, 11, 7, tzinfo=timezone.utc)
        stamp = lambda seconds: (start+timedelta(seconds=seconds)).isoformat()
        p.write_json(self.directory/'preflight.json', dict(artificial=True))
        self.preflight = dict(created_utc=stamp(0), batch_run_id=self.folder.name, batch_gpu_name=p.ALLOWED_GPUS[0], arm_order=self.c['arm_order'])
        self.data = {}
        for model in p.MODELS:
            e = self.directory/'evaluation'/model
            e.mkdir(parents=True)
            np.savez(e/'predictions.npz', median=np.zeros((3, 64, 16), dtype=np.float32))
            if model == 'F':
                begin, training = .1, None
            else:
                begin = 1+self.c['arm_order'].index(model)*2
                t = self.directory/'arms'/model
                t.mkdir(parents=True)
                training = dict(created_utc=stamp(begin), finished_utc=stamp(begin+.4),
                                actual_dose=dict(canonical_target_pre_window_presentations=p.CANONICAL_DOSE[model], fragment_presentations=768),
                                artifacts={'final_model/model.safetensors': dict(bytes=477930472, sha256=model[0]*64)}, **deepcopy(env))
                p.write_json(t/'result.json', training)
            evaluation = dict(created_utc=stamp(begin+.5), finished_utc=stamp(begin+.9),
                              model_origin='frozen_base' if model == 'F' else 'fresh_trained_policy',
                              evaluation_model_state_sha256='a'*64, **deepcopy(env))
            p.write_json(e/'result.json', evaluation)
            self.data[model] = dict(training=training, evaluation=evaluation, prediction_file=str(e/'predictions.npz'),
                                    prediction_record=p.record(e/'predictions.npz'))

    def verify(self, require_saved=False):
        with patch.object(p, 'verify_preflight', return_value=self.preflight), \
                patch.object(p, 'validate_completed_policy', side_effect=lambda directory, model, *args: self.data[model]):
            return a.verify_world(self.folder, self.cfg, self.key, require_saved=require_saved)

    def test_world_completion_is_unscored_exact_and_replay_checked(self):
        out = self.verify()
        self.assertEqual((out['new_policy_count'], out['evaluation_model_count']), (5, 6))
        self.assertEqual(out['actual_canonical_windows_per_policy'], p.CANONICAL_DOSE)
        self.assertEqual(out['actual_canonical_labels_per_policy'], {q: 16*n for q, n in p.CANONICAL_DOSE.items()})
        self.assertFalse(out['effect_metrics_computed'])
        self.assertFalse(out['comparison_metrics_computed'])
        self.assertTrue(out['scoring_deferred_until_both_workers_locally_validated'])
        self.assertEqual(set(out['prediction_provenance']), set(p.MODELS))
        self.assertEqual(out['arm_order'], p.policy_order(7))
        self.assertEqual(out['base_initial_state_sha256'], p.BASE_SHA)
        p.write_json(self.directory/'completion.json', out)
        self.assertEqual(out, self.verify(require_saved=True))
        out['actual_optimizer_updates_per_policy']['Z'] = 95
        p.write_json(self.directory/'completion.json', out)
        with self.assertRaisesRegex(RuntimeError, 'Saved block-1 completion'):
            self.verify(require_saved=True)

    def test_world_completion_rejects_extra_policy_failure_chronology_dose_or_gpu_drift(self):
        extra = self.directory/'arms/E_original'
        extra.mkdir()
        with self.assertRaisesRegex(RuntimeError, 'Missing/extra'):
            self.verify()
        extra.rmdir()
        (self.directory/'failure_train_Z.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError, 'failed stage'):
            self.verify()
        (self.directory/'failure_train_Z.json').unlink()
        first = self.c['arm_order'][0]
        original = self.data[first]['training']['created_utc']
        self.data[first]['training']['created_utc'] = '2026-11-06T00:00:00+00:00'
        with self.assertRaisesRegex(RuntimeError, 'chronology'):
            self.verify()
        self.data[first]['training']['created_utc'] = original
        self.data['L']['training']['actual_dose']['canonical_target_pre_window_presentations'] = 23
        with self.assertRaisesRegex(RuntimeError, 'canonical dose'):
            self.verify()
        self.data['L']['training']['actual_dose']['canonical_target_pre_window_presentations'] = 24
        self.data['R']['evaluation']['historical_environment_contract']['cuda_device_name'] = p.ALLOWED_GPUS[1]
        with self.assertRaisesRegex(RuntimeError, 'different GPU'):
            self.verify()


if __name__ == '__main__':
    unittest.main()
