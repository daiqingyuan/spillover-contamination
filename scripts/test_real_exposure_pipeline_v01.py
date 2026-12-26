"""Artificial end-to-end dry run of both block-1 workers on CPU through a fake model runtime.

Real code under test: the runner CLI stages (preflight, evaluate F, train/evaluate in the frozen
order, all verification chains), the worker aggregator CLI, the notebook completion, stage-validation
and Drive-mirror functions, and the local analyzer. Faked: Torch, Chronos, Transformers and
safetensors objects (a tiny NumPy 'model'), CUDA runtime records and the engineering gate. The ledger
class, state fingerprint and batch-hash functions are the real ones from controlled_training_cuda_runtime.py.
Nothing produced here is a model result.
"""
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import time
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import run_real_exposure_v01 as p
import aggregate_real_exposure_worker_v01 as a
import analyze_real_exposure_v01 as an
import build_real_exposure_colab_v01 as b
import test_real_exposure_runtime_v01 as runtime_tests
import test_real_exposure_bundle_v01 as bundle_tests

REAL_ROOT = p.ROOT
QUANTILES = runtime_tests.QUANTILES
RUNTIME_SOURCE = (REAL_ROOT/'scripts/controlled_training_cuda_runtime.py').read_text()


def extract_runtime(names):
    nodes = [n for n in ast.parse(RUNTIME_SOURCE).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    ns = dict(np=np, json=json, hashlib=hashlib, Path=Path, time=time, datetime=datetime, timezone=timezone, synchronize=lambda: None)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'controlled_training_cuda_runtime.py(extract)', 'exec'), ns)
    return ns


RUNTIME = extract_runtime({'utc_now', 'atomic_json', 'array_hash', 'state_snapshot', 'expected_batches', 'AuditLedger'})


class FastLedger(RUNTIME['AuditLedger']):
    """The real ledger; only the per-event rewrite of the growing JSON file is deferred to status changes."""
    def persist(self):
        if self.data.get('status') != 'initialized':
            super().persist()


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)
        self.shape = self.array.shape
        self.device = SimpleNamespace(type='cuda')

    def detach(self):
        return self

    def cpu(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def contiguous(self):
        return self

    def numpy(self):
        return self.array

    def __len__(self):
        return len(self.array)


class FakeParam:
    requires_grad = True

    def __init__(self, array):
        self.array = array

    def requires_grad_(self, flag=True):
        return self

    def data_ptr(self):
        return self.array.__array_interface__['data'][0]

    def numel(self):
        return int(self.array.size)


BASE_ARRAYS = {'b': np.zeros(8, dtype=np.float32), 'scale': np.ones(1, dtype=np.float32),
               'w': np.linspace(-1, 1, 64, dtype=np.float32).reshape(8, 8)}


class FakeModel:
    def __init__(self, arrays=None, config=None):
        source = arrays if arrays is not None else {k: np.zeros_like(v) for k, v in BASE_ARRAYS.items()}
        self.arrays = {k: np.array(v, dtype=np.float32, copy=True) for k, v in source.items()}
        self.config = config or {'artificial_model': True}
        self.training = True
        self.hooks = []

    def eval(self):
        self.training = False
        return self

    def to(self, device=None, dtype=None):
        return self

    def parameters(self):
        return [FakeParam(a) for a in self.arrays.values()]

    def named_parameters(self):
        return [(k, FakeParam(a)) for k, a in self.arrays.items()]

    def state_dict(self):
        return {k: FakeTensor(a) for k, a in self.arrays.items()}

    def load_state_dict(self, state):
        self.arrays = {k: np.array(v.numpy(), copy=True) for k, v in state.items()}

    def register_forward_pre_hook(self, hook, with_kwargs=False):
        assert with_kwargs
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))

    def save_pretrained(self, path, safe_serialization=True):
        assert safe_serialization
        path = Path(path)
        path.mkdir(parents=True)
        (path/'config.json').write_text(json.dumps(self.config))
        with (path/'model.safetensors').open('wb') as stream:
            np.savez(stream, **self.arrays)


class FakePipeline:
    quantiles = list(QUANTILES)

    def __init__(self, model):
        self.model = model

    @classmethod
    def from_pretrained(cls, path, device_map=None, dtype=None, local_files_only=False):
        assert device_map == 'cuda:0' and local_files_only is True and dtype == 'float32'
        with np.load(Path(path)/'model.safetensors', allow_pickle=False) as z:
            arrays = {k: z[k].copy() for k in z.files}
        return cls(FakeModel(arrays, json.loads((Path(path)/'config.json').read_text())))

    def predict(self, inputs, prediction_length, batch_size, context_length, cross_learning, limit_prediction_length):
        assert (prediction_length, batch_size, context_length, cross_learning, limit_prediction_length) == (16, 8, 128, False, True)
        level = np.float32(1+0.05*np.tanh(float(self.model.arrays['w'].sum())*100))
        outputs = []
        for start in range(0, len(inputs), batch_size):
            batch = np.stack(inputs[start:start+batch_size]).astype(np.float32)
            kwargs = dict(context=FakeTensor(batch), future_covariates=FakeTensor(np.full((len(batch), 16), np.nan, dtype=np.float32)),
                          group_ids=FakeTensor(np.arange(len(batch), dtype=np.int64)), num_output_patches=1)
            for hook in list(self.model.hooks):
                hook(self.model, (), kwargs)
            for row in batch:
                median = row[-16:]*level
                outputs.append(np.stack([median*np.float32(0.8+0.02*i) for i in range(21)])[None].astype(np.float32))
        return outputs


class FakeDataset:
    def __init__(self, fragments, schedule, ledger):
        self.fragments = np.asarray(fragments, dtype=np.float32).copy()
        self.schedule = [list(ids) for ids in schedule]


class FakeTrainer:
    """Emits the audited event sequence of AuditedChronos2Trainer around a deterministic data-dependent update."""
    def __init__(self, model, args, train_dataset, audit_ledger):
        self.model, self.dataset, self.audit = model, train_dataset, audit_ledger
        self.pending = None
        self.state = SimpleNamespace(global_step=0)

    def train(self):
        a, snapshot = self.audit, RUNTIME['state_snapshot']
        chain = snapshot(self.model)['sha256']
        if chain != a.data['metadata']['base_initial_state_sha256']:
            raise RuntimeError('Clone initialization differs from base before training')
        a.event('training_initialized', initial_state_sha256=chain, optimizer_class='AdamW', fresh_optimizer_state=True)
        for index, ids in enumerate(self.dataset.schedule):
            a.data['drawn_batches'] += 1
            a.event('drawn', schedule_index=index, fragment_ids=ids, not_yet_counted_as_training_exposure=True)
            a.data['training_steps_entered'] += 1
            a.event('training_step_entered', schedule_index=index)
            actual = RUNTIME['expected_batches'](self.dataset.fragments, [ids])[0]
            a.data['forward_attempted'] += 1
            a.event('forward_attempted', schedule_index=index, actual_batch_hashes={k: v for k, v in actual.items() if k.endswith('_hash')},
                    device='cuda', not_yet_optimizer_committed=True)
            batch = self.dataset.fragments[ids]
            a.event('finite_native_training_loss', schedule_index=index, value=float(np.abs(batch[:, 128:]-batch[:, 127:128]).mean()))
            a.data['backward_completed'] += 1
            a.event('backward_completed', schedule_index=index, not_yet_optimizer_committed=True)
            a.event('finite_gradients_before_optimizer', schedule_index=index, gradient_tensors=3, finite=True,
                    l2_norm_after_native_clipping=0.5, checked_at='artificial', gradient_device='cuda')
            a.data['raw_optimizer_step_attempted'] += 1
            a.event('raw_optimizer_step_attempted', schedule_index=index)
            self.model.arrays['w'] += np.float32(1e-4)*np.float32(np.tanh(float(batch[:, 128:].mean())/1000))
            a.data['raw_optimizer_step_returned'] += 1
            a.event('raw_optimizer_step_returned', schedule_index=index, cuda_synchronized=True, not_yet_full_update_audited=True)
            new = snapshot(self.model)['sha256']
            a.data['update_completed'] += 1
            a.data['actual_consumed_training_examples'] += len(ids)
            a.event('update_completed', optimizer_step=index+1, schedule_index=index, fragment_ids=ids, state_before=chain, state_after=new,
                    changed_state_tensor_count=1, all_state_finite=True, changed_parameter_tensor_count=1)
            chain = new
            self.state.global_step = index+1

    def close_audit_hooks(self):
        pass


class FakeSafeOpen:
    def __init__(self, path, framework):
        assert framework == 'numpy'
        self.archive = np.load(path, allow_pickle=False)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.archive.close()

    def keys(self):
        return list(self.archive.files)

    def get_tensor(self, name):
        return self.archive[name].copy()


def fake_load_file(path, device='cpu'):
    with np.load(path, allow_pickle=False) as z:
        return {k: FakeTensor(z[k].copy()) for k in z.files}


def fake_modules():
    chronos, c2, c2m = types.ModuleType('chronos'), types.ModuleType('chronos.chronos2'), types.ModuleType('chronos.chronos2.model')
    chronos.Chronos2Pipeline, c2m.Chronos2Model = FakePipeline, FakeModel
    transformers = types.ModuleType('transformers')
    transformers.TrainingArguments = lambda **kwargs: SimpleNamespace(device=SimpleNamespace(type='cuda'), **kwargs)
    safetensors, st_torch = types.ModuleType('safetensors'), types.ModuleType('safetensors.torch')
    safetensors.safe_open, st_torch.load_file = FakeSafeOpen, fake_load_file
    return {'chronos': chronos, 'chronos.chronos2': c2, 'chronos.chronos2.model': c2m, 'transformers': transformers,
            'safetensors': safetensors, 'safetensors.torch': st_torch}


FAKE_TORCH = SimpleNamespace(float32='float32', manual_seed=lambda seed: None,
                             cuda=SimpleNamespace(manual_seed_all=lambda seed: None, max_memory_allocated=lambda i=0: 0,
                                                  max_memory_reserved=lambda i=0: 0, empty_cache=lambda: None))
FAKE_RT = SimpleNamespace(expected_batches=RUNTIME['expected_batches'], state_snapshot=RUNTIME['state_snapshot'], AuditLedger=FastLedger,
                          ScheduledChronos2Dataset=FakeDataset, AuditedChronos2Trainer=FakeTrainer, synchronize=lambda: None)


def fake_cuda_runtime(report, c):
    report.update(deepcopy(runtime_tests.runtime_fixture(c, c['batch_gpu_name'])))
    p.verify_runtime_record(report, c)
    return FAKE_TORCH, FAKE_RT


class DryRun:
    """One shadow project with both workers executed stage by stage like the notebook batch cell."""
    def __init__(self, base):
        self.root = Path(base).resolve()/'Pretraining_Exposure_Audit'
        files = set(p.CONFIGS) | {an.RUNNER}
        for config in p.CONFIGS:
            files |= set(p.read_json(REAL_ROOT/config)['frozen_files'])
        for relative in files:
            (self.root/relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REAL_ROOT/relative, self.root/relative)
        self.snapshot = Path(base).resolve()/'hf_cache/models--autogluon--chronos-2/snapshots'/p.MODEL['revision']
        FakeModel(BASE_ARRAYS).save_pretrained(self.snapshot)
        self.base_sha = RUNTIME['state_snapshot'](FakeModel(BASE_ARRAYS))['sha256']
        self.drive = Path(base).resolve()/'drive'
        self.remote = {}

    def patches(self):
        return [patch.object(p, 'ROOT', self.root), patch.object(a, 'ROOT', self.root), patch.object(an, 'ROOT', self.root),
                patch.object(p, 'BASE_SHA', self.base_sha), patch.object(p, 'cuda_runtime', side_effect=fake_cuda_runtime),
                patch.object(p, 'cached_base', return_value=self.snapshot), patch.dict(sys.modules, fake_modules())]

    def cli(self, module, args):
        with patch.object(sys, 'argv', ['artificial']+[str(x) for x in args]), patch('builtins.print'):
            module.main()

    def run_worker(self, worker):
        config = self.root/p.CONFIGS[worker-1]
        execution = p.read_json(config)
        run_id = execution['run_prefix']+'artificial_'+str(worker)
        gpu = p.ALLOWED_GPUS[worker-1]
        render = b.render(worker)
        scientific = self.root/'evidence/controlled_scientific'/run_id
        startup = self.root/'evidence/controlled_startup'/(run_id+'_b8_gate')
        evidence = self.root.parent/('local_evidence_'+str(worker))
        evidence.mkdir()
        c0 = p.load_world_config(config, execution['world_order'][0])
        gate = runtime_tests.engineering_fixture(startup, c0, gpu=gpu)
        gate_result = p.read_json(gate)
        p.write_json(evidence/'preinstall_environment.json', dict(status='passed_static_gate', gpu=gpu, driver='580.82.07'))
        p.write_json(evidence/'engineering_gate_summary.json', gate_result)
        p.write_json(evidence/'package_receipt.json', dict(zip=dict(file=b.ZIP_NAME, bytes=1, sha256='d'*64), run_id=run_id,
                     source_files={rel: an.record(self.root/rel) for rel in an.KEY_SOURCES if (self.root/rel).exists()}))
        ns = dict(SCIENTIFIC=scientific, EVIDENCE=evidence, STARTUP=startup, RUN_ID=run_id, PROJECT_ROOT=self.root, json=json, Path=Path,
                  PurePosixPath=PurePosixPath, hashlib=hashlib, datetime=datetime, timezone=timezone, REMOTE_RUN=self.drive/'runs'/run_id,
                  SCIENTIFIC_STARTED=True, _MIRROR_CACHE={}, stream_hash=lambda path: b.sha(Path(path).read_bytes()))
        bundle_tests.statements(render['bootstrap'], ns, assigns=bundle_tests.COMPLETION_NAMES,
                                functions={'bound_batch_gpu', 'expected_world', 'world_completion', 'final_batch_completion', 'atomic_bytes',
                                           'file_signature', 'evidence_files', 'copy_and_readback', 'mirror_evidence'})
        bundle_tests.statements(render['batch'], ns, functions={'validate_identity', 'validate_training', 'validate_evaluation'},
                                assigns={'EXEC_CONFIG', 'RUNNER', 'AGGREGATOR', 'EXPECTED_CONFIG_SHA256', 'EXPECTED_BASE_SHA256'})
        ns['EXPECTED_BASE_SHA256'] = self.base_sha
        for w in execution['worlds']:
            key, output = w['world_key'], scientific/w['world_key']
            common = ['--config', config, '--world', key, '--output', output]
            self.cli(p, common+['--stage', 'preflight', '--gate-result', gate])
            self.cli(p, common+['--stage', 'evaluate', '--policy', 'F'])
            ns['validate_evaluation'](p.read_json(output/'evaluation/F/result.json'), 'F', w)
            for policy in w['arm_order']:
                self.cli(p, common+['--stage', 'train', '--policy', policy])
                ns['validate_training'](p.read_json(output/'arms'/policy/'result.json'), policy, w)
                self.cli(p, common+['--stage', 'evaluate', '--policy', policy])
                ns['validate_evaluation'](p.read_json(output/'evaluation'/policy/'result.json'), policy, w)
            self.cli(a, ['--config', config, '--results-dir', scientific, '--world', key, '--output', output/'completion.json'])
            assert ns['world_completion'](key), key
        self.cli(a, ['--config', config, '--results-dir', scientific, '--output', scientific/'batch_result.json'])
        assert ns['final_batch_completion'](execution['world_order'])
        p.write_json(evidence/'real_exposure_progress.json', dict(status='passed', run_id=run_id, current_stage='final_readback',
                                                                    completed_worlds=execution['world_order']))
        receipt = ns['mirror_evidence'](force_verify=True)
        self.remote[worker] = ns['REMOTE_RUN']
        return dict(ns=ns, receipt=receipt, scientific=scientific, config=config, execution=execution, run_id=run_id)


class EndToEndDryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dry = DryRun(cls.tmp.name)
        cls.stack = cls.dry.patches()
        for item in cls.stack:
            item.start()
        try:
            cls.workers = {w: cls.dry.run_worker(w) for w in (1, 2)}
            receipt = p.read_json(cls.dry.remote[1]/'package_receipt.json')
            cls.release = dict(bundle=receipt['zip'], source_files=receipt['source_files'])
            with patch.object(an, 'release_manifest', return_value=cls.release):
                cls.result, cls.records, cls.pairs = an.analyze(cls.dry.remote)
        except BaseException:
            cls.tearDownClass()
            raise

    @classmethod
    def tearDownClass(cls):
        for item in reversed(cls.stack):
            item.stop()
        cls.tmp.cleanup()

    def test_every_stage_produced_audited_fresh_models_in_the_frozen_order(self):
        for worker, run in self.workers.items():
            batch = p.read_json(run['scientific']/'batch_result.json')
            self.assertEqual((batch['status'], batch['worker_id'], batch['batch_gpu_name']), ('passed', worker, p.ALLOWED_GPUS[worker-1]))
            self.assertEqual((batch['actual_total_optimizer_updates'], batch['actual_total_evaluation_forwards'], batch['final_weight_files']), (1920, 576, 20))
            self.assertEqual(batch['actual_total_canonical_windows'], 1248)
            self.assertFalse(batch['effect_metrics_computed'])
            for row in batch['worlds']:
                directory = run['scientific']/row['world_key']
                self.assertEqual(row['arm_order'], p.policy_order(row['world']))
                self.assertEqual(row['actual_canonical_windows_per_policy'], p.CANONICAL_DOSE)
                times = [p.read_json(directory/'evaluation/F/result.json')['finished_utc']]
                for policy in row['arm_order']:
                    train, evaluate = p.read_json(directory/'arms'/policy/'result.json'), p.read_json(directory/'evaluation'/policy/'result.json')
                    self.assertEqual(train['actual_dose']['canonical_target_pre_window_presentations'], p.CANONICAL_DOSE[policy])
                    self.assertEqual(train['base_initial_state_sha256'], self.dry.base_sha)
                    self.assertEqual(evaluate['evaluation_model_state_sha256'], train['clone_final_state_sha256'])
                    times += [train['created_utc'], train['finished_utc'], evaluate['created_utc'], evaluate['finished_utc']]
                    audit = p.read_json(directory/'arms'/policy/'audit.json')
                    self.assertEqual((audit['update_completed'], audit['forward_attempted'], audit['actual_consumed_training_examples']), (96, 96, 768))
                self.assertEqual(times, sorted(times))
                states = {p.read_json(directory/'arms'/q/'result.json')['clone_final_state_sha256'] for q in p.POLICIES}
                self.assertEqual(len(states), 5)
                with np.load(directory/'evaluation/F/predictions.npz') as z:
                    self.assertEqual((z['median'].shape, z['median'].dtype), ((3, 64, 16), np.float32))

    def test_stages_refuse_replay_overwrite_and_out_of_order_execution(self):
        run = self.workers[1]
        key = run['execution']['world_order'][0]
        output = run['scientific']/key
        common = ['--config', run['config'], '--world', key, '--output', output]
        for args in (['--stage', 'preflight', '--gate-result', self.dry.root/'evidence/controlled_startup'/(run['run_id']+'_b8_gate')/'result.json'],
                     ['--stage', 'train', '--policy', 'Z'], ['--stage', 'evaluate', '--policy', 'L'], ['--stage', 'evaluate', '--policy', 'F']):
            with self.assertRaises((FileExistsError, RuntimeError)):
                self.dry.cli(p, common+args)
        with self.assertRaisesRegex(RuntimeError, 'replayed'):
            self.dry.cli(a, ['--config', run['config'], '--results-dir', run['scientific'], '--output', run['scientific']/'batch_result.json'])
        with self.assertRaisesRegex(RuntimeError, 'F cannot be trained'):
            self.dry.cli(p, common+['--stage', 'train', '--policy', 'F'])
        with self.assertRaises(RuntimeError):
            self.dry.cli(p, ['--config', run['config'], '--world', 'world_05', '--output', run['scientific']/'world_05', '--stage', 'evaluate', '--policy', 'F'])

    def test_notebook_mirror_reads_back_every_file_and_marks_completion(self):
        for worker, run in self.workers.items():
            receipt = run['receipt']
            self.assertTrue(receipt['final_full_readback_passed'] and receipt['execution_complete'] and receipt['scientific_training_started'])
            self.assertEqual(receipt['world_full_readback_passed'], run['execution']['world_order'])
            self.assertEqual(len([f for f in receipt['files'] if f.endswith('/final_model/model.safetensors')]), 20)
            for relative, item in receipt['files'].items():
                payload = (self.dry.remote[worker]/relative).read_bytes()
                self.assertEqual((len(payload), b.sha(payload)), (item['bytes'], item['sha256']))

    def test_analyzer_scores_the_dry_run_deliveries_with_exact_identities(self):
        self.assertEqual(self.result['status'], 'passed_block1_descriptive_scoring')
        self.assertEqual((self.result['record_count'], self.result['pair_record_count']), (320, 160))
        self.assertEqual([d['local_weights_verified'] for d in self.result['deliveries'].values()], [20, 20])
        checks = self.result['summary']['identity_checks']
        self.assertEqual((checks['complement_max_abs_bG_sum'], checks['complement_max_abs_bTheta_sum']), (0.0, 0.0))
        self.assertLess(checks['max_identity_residual'], 1e-12)
        json.dumps(self.result, allow_nan=False)
        tampered = self.dry.remote[2]/'scientific/world_07/evaluation/R/prediction_audit.json'
        original = tampered.read_bytes()
        tampered.write_bytes(original+b' ')
        try:
            with patch.object(an, 'release_manifest', return_value=self.release):
                with self.assertRaisesRegex(RuntimeError, 'Changed or missing payload'):
                    an.analyze(self.dry.remote)
        finally:
            tampered.write_bytes(original)


if __name__ == '__main__':
    unittest.main()
