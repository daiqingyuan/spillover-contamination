"""Block-1 notebooks and common ZIP: six stages, static GPU gate, replay refusal, orchestration order,
unscored completion, full readback and archive safety. Artificial files only; no Colab, GPU or model."""
import ast
import hashlib
import io
import json
import stat
import tempfile
import time
import unittest
import zipfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import build_real_exposure_colab_v01 as b
import run_real_exposure_v01 as rt
import smoke_real_exposure_cuda_v01 as gate

QUANTILES = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
STAGES = ('bootstrap', 'supervisor', 'install', 'download', 'gate', 'batch')
COMPLETION_NAMES = {'_WORLD_READBACK', 'WORKER_ID', 'EXPECTED_WORLD_KEYS', 'ARMS', 'MODELS', 'ALLOWED_GPUS', 'CANONICAL_WINDOWS',
                    'EXEC_CONFIG_RELATIVE', 'RUNNER_RELATIVE', 'AGGREGATOR_RELATIVE', 'RUN_PREFIX'}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value))
    temp.replace(path)


def record(path):
    return {'bytes': path.stat().st_size, 'sha256': b.sha(path.read_bytes())}


def statements(source, ns, functions=(), assigns=()):
    """Execute selected top-level function definitions and constant assignments of a notebook stage."""
    nodes = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id in assigns for t in node.targets):
            nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<block1-artificial-contract>', 'exec'), ns)
    return ns


class NotebookContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.renders = {w: b.render(w) for w in b.WORKERS}

    def test_both_notebooks_have_six_unexecuted_parseable_stages_and_disjoint_worlds(self):
        self.assertEqual(self.renders[1]['keys'], ['world_01', 'world_02', 'world_03', 'world_04'])
        self.assertEqual(self.renders[2]['keys'], ['world_05', 'world_06', 'world_07', 'world_08'])
        for w, x in self.renders.items():
            cells = x['notebook']['cells']
            codes = [c for c in cells if c['cell_type'] == 'code']
            self.assertEqual(len(codes), 6)
            for cell, stage in zip(codes, STAGES):
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
                self.assertEqual(''.join(cell['source']), x[stage])
                ast.parse(x[stage])
            ids = [c['id'] for c in cells]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(all(i.startswith(f'pea-b1-w{w}-') for i in ids))
            self.assertEqual(x['notebook']['metadata']['colab']['name'], b.NOTEBOOK_NAMES[w])
            self.assertIn(f"'real_exposure_v01_worker{w}_%Y%m%dT%H%M%S_%fZ'", x['bootstrap'])
            self.assertIn(repr(b.ZIP_NAME), x['bootstrap'])
            self.assertIn(repr(b.MANIFEST_NAME), x['bootstrap'])
            self.assertIn(f"EXEC_CONFIG_RELATIVE={b.CONFIGS[w]!r}", x['bootstrap'])
            self.assertIn(f"EXPECTED_CONFIG_SHA256={x['config_sha']!r}", x['batch'])
            self.assertIn("get('actual_total_optimizer_updates')==1920", x['bootstrap'])
            self.assertIn("get('effect_metrics_computed') is False", x['bootstrap'])
            self.assertIn("'planned_trained_models':20", x['bootstrap'])
            self.assertIn('At least 24 GiB', x['batch'])
            joined = ''.join(x[s] for s in STAGES)
            for forbidden in ('parallel_pair_binding', 'bind_parallel_workers', 'validate_b_admission', 'correction_b',
                              'confirmation_policy_v02_', 'chronos-2-synth', 'smoke_controlled_training_cuda.py',
                              'run_confirmation_policy_v02', 'aggregate_confirmation_policy_v02', '3607918a9fd027d5c465d8213e46b98e2c041cea'):
                self.assertNotIn(forbidden, joined)

    def test_download_and_gate_cells_pin_the_full_chronos2_base(self):
        for x in self.renders.values():
            code = next(n for n in ast.parse(x['download']).body if isinstance(n, ast.Assign) and n.targets[0].id == 'DOWNLOAD_CODE')
            download = ast.literal_eval(code.value)
            namespace = {}
            body = [n for n in ast.parse(download).body if isinstance(n, ast.Assign) and n.targets[0].id in ('repo', 'revision', 'expected')]
            exec(compile(ast.Module(body=body, type_ignores=[]), '<download>', 'exec'), namespace)
            self.assertEqual((namespace['repo'], namespace['revision']), (rt.MODEL['id'], rt.MODEL['revision']))
            self.assertEqual({k: dict(bytes=s, sha256=h) for k, (s, h) in namespace['expected'].items()}, rt.MODEL['artifacts'])
            self.assertIn("'scripts/smoke_real_exposure_cuda_v01.py'", x['gate'])
            self.assertIn(rt.BASE_SHA, x['gate'])
            self.assertIn("len(result['native_quantiles']) == 21", x['gate'])
        self.assertEqual((b.MODEL_ID, b.REVISION, b.BASE_SHA), (rt.MODEL['id'], rt.MODEL['revision'], rt.BASE_SHA))
        self.assertEqual({k: dict(bytes=s, sha256=h) for k, (s, h) in b.ARTIFACTS.items()}, rt.MODEL['artifacts'])

    def static_gate(self, gpu='NVIDIA A100-SXM4-40GB', driver='580.82.07', capability='8.0', host=(3, 12)):
        writes = []
        ns = dict(sys=SimpleNamespace(version='artificial', version_info=host),
                  platform=SimpleNamespace(platform=lambda: 'Linux-artificial', machine=lambda: 'x86_64',
                                           python_implementation=lambda: 'CPython', system=lambda: 'Linux'),
                  subprocess=SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=0, stdout=f'{gpu}, {driver}, {capability}\n', stderr='')),
                  write_json=lambda p, v: writes.append(deepcopy(v)), mirror_evidence=lambda **k: None, EVIDENCE=Path('/artificial'), json=json,
                  print=lambda *a, **k: None)
        exec(self.renders[1]['supervisor'], ns)
        return writes[-1]

    def test_static_gate_accepts_both_a100_models_and_rejects_other_hosts(self):
        for gpu in rt.ALLOWED_GPUS:
            self.assertEqual(self.static_gate(gpu=gpu)['status'], 'passed_static_gate')
        self.assertEqual(self.static_gate(driver='590.48.01')['status'], 'passed_static_gate')
        for args in (dict(gpu='NVIDIA L4'), dict(gpu='NVIDIA H100 80GB HBM3'), dict(driver='575.57.08'), dict(capability='9.0'), dict(host=(3, 10))):
            with self.assertRaises(RuntimeError, msg=str(args)):
                self.static_gate(**args)

    def test_replay_guard_is_worker_specific_and_blocks_runs_that_started_science(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            current = root/'runs/real_exposure_v01_worker1_current'
            ns = statements(self.renders[1]['bootstrap'], dict(DRIVE_PROJECT=root, REMOTE_RUN=current, json=json),
                            functions={'refuse_scientific_replay'}, assigns={'RUN_PREFIX'})
            write(current/'backup_manifest.json', dict(scientific_stage_attempted=True))
            write(root/'runs/real_exposure_v01_worker2_started/backup_manifest.json', dict(scientific_training_started=True))
            write(root/'runs/real_exposure_v01_worker1_gate_failed/backup_manifest.json', dict(scientific_stage_attempted=False))
            ns['refuse_scientific_replay']()
            for name, value, folder in [('a', dict(scientific_stage_attempted=True), False), ('b', dict(scientific_training_started=True), False),
                                        ('c', dict(scientific_stage_attempted=False), True)]:
                directory = root/f'runs/real_exposure_v01_worker1_{name}'
                write(directory/'backup_manifest.json', value)
                if folder:
                    (directory/'scientific').mkdir()
                with self.assertRaisesRegex(RuntimeError, 'already started science'):
                    ns['refuse_scientific_replay']()
                for item in sorted(directory.rglob('*'), reverse=True):
                    item.rmdir() if item.is_dir() else item.unlink()
                directory.rmdir()
            ns['refuse_scientific_replay']()

    def batch_namespace(self, worker, root, calls):
        x = self.renders[worker]
        config = json.loads((b.ROOT/x['config']).read_text())
        run = f'real_exposure_v01_worker{worker}_artificial'
        gpu = rt.ALLOWED_GPUS[worker-1]
        startup = root/(run+'_b8_gate')
        write(startup/'result.json', dict(status='passed', artificial=True))
        evidence = root/'evidence'
        write(evidence/'engineering_gate_summary.json', dict(status='passed', artificial=True))
        stream_hash = lambda p: b.sha(Path(p).read_bytes())
        worlds = {w['world_key']: w for w in config['worlds']}

        def supervise(label, command, timeout_seconds, env=None, absolute_deadline=None):
            calls.append((label, command, timeout_seconds))
            if 'run_real_exposure_v01.py' not in command[1]:
                return
            stage = command[command.index('--stage')+1]
            key = command[command.index('--world')+1]
            output = Path(command[command.index('--output')+1])
            w = worlds[key]
            identity = dict(world_key=key, world_id=w['world_id'], world=w['world'], worker_id=worker, training_seed=w['training_seed'],
                            experiment_id='real_exposure_v01', new_generated_world=True, real_data_world=True,
                            execution_config_sha256=stream_hash(b.ROOT/x['config']), runner_sha256=stream_hash(b.ROOT/b.RUNNER),
                            historical_environment_contract=dict(batch_gpu_name=gpu, cuda_device_name=gpu))
            if stage == 'preflight':
                output.mkdir(parents=True)
                return
            policy = command[command.index('--policy')+1]
            if stage == 'train':
                write(output/'arms'/policy/'result.json', dict(identity, status='passed', policy_id=policy, arm=policy,
                      actual_verified_optimizer_updates=96, actual_forward_calls=96, actual_consumed_training_examples=768,
                      base_all_state_unchanged=True, base_initial_state_sha256=b.BASE_SHA, base_final_state_sha256=b.BASE_SHA,
                      final_weights_serialization_verified=True,
                      actual_dose=dict(canonical_target_pre_window_presentations=rt.CANONICAL_DOSE[policy], fragment_presentations=768, unique_fragments=256)))
            else:
                write(output/'evaluation'/policy/'result.json', dict(identity, status='passed', policy_id=policy, arm=policy,
                      model_origin='frozen_base' if policy == 'F' else 'fresh_trained_policy', actual_forward_calls=24,
                      independent_univariate_inputs=192, prediction_shape=[3, 64, 16], native_prediction_dtype='float32',
                      model_predictions_saved=True, effect_metrics_computed=False, model_state_unchanged=True))
        ns = dict(json=json, time=time, shutil=SimpleNamespace(disk_usage=lambda p: SimpleNamespace(free=10**12)), Path=Path,
                  write_json=write, stream_hash=stream_hash, bound_batch_gpu=lambda: gpu, refuse_scientific_replay=lambda: calls.append('replay_check'),
                  supervise=supervise, world_completion=lambda key: True, final_batch_completion=lambda keys: True,
                  mirror_evidence=lambda force_verify=False, verify_world=None: dict(world_full_readback_passed=list(worlds),
                                                                                      final_full_readback_passed=True, files={}),
                  PYTHON=Path('/artificial/python'), TRAIN_ENV={}, STARTUP=startup, EVIDENCE=evidence, SCIENTIFIC=root/'scientific'/run,
                  LOCAL_RUN=root, RUN_ID=run, REMOTE_RUN=root/'remote', PROJECT_ROOT=b.ROOT, SCIENTIFIC_STARTED=False, print=lambda *a, **k: None)
        statements(x['bootstrap'], ns, assigns=COMPLETION_NAMES)
        statements(x['batch'], ns, functions={'validate_identity', 'validate_training', 'validate_evaluation', 'run_real_exposure_worker'},
                   assigns={'EXEC_CONFIG', 'RUNNER', 'AGGREGATOR', 'EXPECTED_CONFIG_SHA256', 'EXPECTED_BASE_SHA256'})
        return ns, config

    def test_batch_cell_orchestrates_preflight_f_rotated_policies_and_unscored_aggregation(self):
        for worker in b.WORKERS:
            with tempfile.TemporaryDirectory() as td:
                calls = []
                ns, config = self.batch_namespace(worker, Path(td), calls)
                ns['run_real_exposure_worker']()
                self.assertTrue(ns['SCIENTIFIC_STARTED'])
                labels = [c[0] for c in calls if c != 'replay_check']
                expected = []
                for i, w in enumerate(config['worlds'], 1):
                    prefix = f"world_{i:02d}_{w['world_key']}"
                    expected += [prefix+'_preflight', prefix+'_evaluate_F']
                    for policy in rt.policy_order(w['world']):
                        expected += [prefix+'_train_'+policy, prefix+'_evaluate_'+policy]
                    expected.append(prefix+'_completion')
                expected.append('aggregate_worker_unscored')
                self.assertEqual(labels, expected)
                self.assertEqual(calls[0], 'replay_check')
                preflight = [c for c in calls if c != 'replay_check' and c[0].endswith('_preflight')]
                self.assertTrue(all('--gate-result' in c[1] and c[2] == config['limits']['preflight_seconds'] for c in preflight))
                trains = [c for c in calls if c != 'replay_check' and '_train_' in c[0]]
                self.assertTrue(all(c[2] == config['limits']['train_seconds'] and '--gate-result' not in c[1] for c in trains))
                progress = json.loads((ns['EVIDENCE']/'real_exposure_progress.json').read_text())
                self.assertEqual((progress['status'], progress['current_stage']), ('passed', 'final_readback'))
                self.assertEqual(progress['completed_worlds'], config['world_order'])

    def test_batch_cell_stops_on_identity_dose_or_existing_science(self):
        with tempfile.TemporaryDirectory() as td:
            calls = []
            ns, _ = self.batch_namespace(1, Path(td), calls)
            ns['SCIENTIFIC'].mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, 'Scientific batch already started'):
                ns['run_real_exposure_worker']()
            self.assertFalse(ns['SCIENTIFIC_STARTED'])
            self.assertEqual(calls, [])
        with tempfile.TemporaryDirectory() as td:
            calls = []
            ns, _ = self.batch_namespace(1, Path(td), calls)
            real = ns['supervise']

            def low_dose(label, command, timeout_seconds, env=None, absolute_deadline=None):
                real(label, command, timeout_seconds, env, absolute_deadline)
                if '_train_' in label:
                    path = Path(command[command.index('--output')+1])/'arms'/command[command.index('--policy')+1]/'result.json'
                    value = json.loads(path.read_text())
                    value['actual_dose']['canonical_target_pre_window_presentations'] -= 1
                    write(path, value)
            ns['supervise'] = low_dose
            with self.assertRaisesRegex(RuntimeError, 'Incomplete fresh policy training'):
                ns['run_real_exposure_worker']()
            progress = json.loads((ns['EVIDENCE']/'real_exposure_progress.json').read_text())
            self.assertEqual(progress['status'], 'failed')

    def completion_fixture(self, root, worker=1):
        x = self.renders[worker]
        config = json.loads((b.ROOT/x['config']).read_text())
        run = f'real_exposure_v01_worker{worker}_artificial'
        gpu = rt.ALLOWED_GPUS[worker-1]
        scientific, evidence = root/'scientific', root/'local'
        scientific.mkdir()
        evidence.mkdir()
        hashes = dict(execution_config_sha256=b.sha((b.ROOT/x['config']).read_bytes()), runner_sha256=b.sha((b.ROOT/b.RUNNER).read_bytes()),
                      aggregator_sha256=b.sha((b.ROOT/b.AGGREGATOR).read_bytes()))
        completions = []
        for w in config['worlds']:
            key = w['world_key']
            directory = scientific/key
            value = dict(status='passed', world_key=key, world_id=w['world_id'], worker_id=worker, batch_run_id=run, batch_gpu_name=gpu,
                         training_seed=w['training_seed'], arm_order=w['arm_order'], new_policy_count=5, evaluation_model_count=6,
                         actual_optimizer_updates_per_policy={p: 96 for p in b.ARMS}, actual_evaluation_forwards_per_model={p: 24 for p in ('F',)+b.ARMS},
                         actual_canonical_windows_per_policy=dict(rt.CANONICAL_DOSE), statistical_confirmation_claimed=False,
                         effect_metrics_computed=False, comparison_metrics_computed=False, scoring_deferred_until_both_workers_locally_validated=True,
                         model_predictions_saved=True, final_model_weights_saved=True, **hashes)
            write(directory/'completion.json', value)
            completions.append(value)
            for arm in b.ARMS:
                weight = directory/'arms'/arm/'final_model/model.safetensors'
                weight.parent.mkdir(parents=True)
                weight.write_bytes(f'artificial-not-tensors {key} {arm}'.encode())
                write(directory/'arms'/arm/'audit.json', dict(artificial_fixture=True, forward_attempted=96, update_completed=96))
            for model in ('F',)+b.ARMS:
                for name in ('result.json', 'predictions.npz', 'prediction_audit.json', 'evaluation_model_state.json'):
                    path = directory/'evaluation'/model/name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b'artificial')
        summary = dict(status='passed', worker_id=worker, world_count=4, completed_worlds=4, batch_run_id=run, new_policy_count=20,
                       evaluation_model_count=24, batch_gpu_name=gpu, actual_total_optimizer_updates=1920, actual_total_evaluation_forwards=576,
                       actual_total_canonical_windows=1248, final_weight_files=20, statistical_confirmation_claimed=False,
                       effect_metrics_computed=False, comparison_metrics_computed=False, awaiting_peer_and_local_audit=True,
                       worlds=completions, **hashes)
        write(scientific/'batch_result.json', summary)
        ns = dict(SCIENTIFIC=scientific, EVIDENCE=evidence, RUN_ID=run, PROJECT_ROOT=b.ROOT, json=json,
                  stream_hash=lambda p: b.sha(Path(p).read_bytes()), bound_batch_gpu=lambda: gpu)
        statements(x['bootstrap'], ns, functions={'expected_world', 'world_completion', 'final_batch_completion'}, assigns=COMPLETION_NAMES)
        return ns, summary, config

    def test_worker_completion_requires_full_unscored_counts(self):
        for worker in b.WORKERS:
            with tempfile.TemporaryDirectory() as td:
                ns, summary, config = self.completion_fixture(Path(td), worker)
                keys = ns['EXPECTED_WORLD_KEYS']
                self.assertEqual(keys, config['world_order'])
                self.assertTrue(all(ns['world_completion'](k) for k in keys))
                self.assertTrue(ns['final_batch_completion'](keys))
                for field, value in [('actual_total_optimizer_updates', 1919), ('effect_metrics_computed', True),
                                     ('actual_total_canonical_windows', 1247), ('batch_run_id', 'other'), ('worker_id', 3-worker)]:
                    bad = deepcopy(summary)
                    bad[field] = value
                    write(ns['SCIENTIFIC']/'batch_result.json', bad)
                    self.assertFalse(ns['final_batch_completion'](keys), field)
                write(ns['SCIENTIFIC']/'batch_result.json', summary)
                path = ns['SCIENTIFIC']/keys[1]/'completion.json'
                value = json.loads(path.read_text())
                for field, bad in [('actual_canonical_windows_per_policy', dict(rt.CANONICAL_DOSE, L=23)), ('arm_order', list(b.ARMS)[::-1]),
                                   ('comparison_metrics_computed', True), ('training_seed', 1)]:
                    write(path, dict(value, **{field: bad}))
                    self.assertFalse(ns['world_completion'](keys[1]), field)
                write(path, value)
                (ns['SCIENTIFIC']/keys[0]/'arms'/'L'/'final_model/model.safetensors').unlink()
                self.assertFalse(ns['world_completion'](keys[0]))
                self.assertFalse(ns['final_batch_completion'](keys[1:]))

    def test_final_full_readback_copies_all_twenty_artificial_weights(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ns, _, _ = self.completion_fixture(root, 2)
            ns.update(Path=Path, PurePosixPath=PurePosixPath, hashlib=hashlib, datetime=datetime, timezone=timezone, STARTUP=root/'startup',
                      REMOTE_RUN=root/'remote', SCIENTIFIC_STARTED=True, _MIRROR_CACHE={})
            write(ns['EVIDENCE']/'real_exposure_progress.json', dict(status='passed', run_id=ns['RUN_ID'], current_stage='final_readback',
                                                                       completed_worlds=ns['EXPECTED_WORLD_KEYS']))
            statements(self.renders[2]['bootstrap'], ns, functions={'atomic_bytes', 'file_signature', 'stream_hash', 'evidence_files',
                                                                    'copy_and_readback', 'mirror_evidence'})
            receipt = ns['mirror_evidence'](force_verify=True)
            self.assertTrue(receipt['execution_complete'] and receipt['final_full_readback_passed'] and receipt['scientific_training_started'])
            self.assertFalse(receipt['effect_metrics_computed'])
            self.assertEqual((receipt['planned_trained_models'], receipt['worker_id']), (20, 2))
            self.assertEqual(receipt['world_full_readback_passed'], ns['EXPECTED_WORLD_KEYS'])
            weights = [p for p in receipt['files'] if p.endswith('/model.safetensors')]
            self.assertEqual(len(weights), 20)
            for p, item in receipt['files'].items():
                payload = (ns['REMOTE_RUN']/p).read_bytes()
                self.assertEqual((len(payload), b.sha(payload)), (item['bytes'], item['sha256']))
            self.assertEqual(json.loads((ns['REMOTE_RUN']/'backup_manifest.json').read_text()), receipt)
            partial = ns['mirror_evidence'](force_verify=True, verify_world='world_06')
            self.assertFalse(partial['final_full_readback_passed'])
            with self.assertRaisesRegex(RuntimeError, 'Unknown world'):
                ns['mirror_evidence'](verify_world='world_01')


class PackageContracts(unittest.TestCase):
    def test_source_closure_is_complete_and_excludes_results_and_unrelated_data(self):
        paths = set(b.source_paths())
        required = set(b.CONFIGS.values()) | {b.RUNNER, b.AGGREGATOR, b.GATE_SCRIPT, b.SCORER, b.ANALYZER, b.BUILDER, b.VERIFIER,
            'scripts/controlled_training_cuda_runtime.py', 'scripts/run_controlled_replication_world_v01.py',
            'scripts/build_confirmation_colab_bundle_v02.py', 'scripts/test_real_exposure_runtime_v01.py',
            'scripts/test_real_exposure_scoring_v01.py', 'scripts/test_real_exposure_bundle_v01.py', rt.DESIGN, rt.AMENDMENT}
        self.assertTrue(required <= paths, required-paths)
        data = {p for p in paths if p.startswith('data/')}
        self.assertEqual(len(data), 8*13+1)
        self.assertTrue(all(p.startswith('data/controlled/real_exposure_v01/') for p in data))
        for p in paths:
            self.assertFalse(p.startswith(('evidence/', 'notebooks/', 'dist/', 'runs/')) or p.endswith('.safetensors'), p)
        self.assertNotIn('scripts/acquire_real_exposure_v01.py', paths)

    def test_zip_corruption_duplicates_symlinks_and_traversal_refused(self):
        bootstrap = b.render(1)['bootstrap']
        for names, symlink, valid in [(['Pretraining_Exposure_Audit/test.txt'], False, True), (['../escape'], False, False),
                                      (['Pretraining_Exposure_Audit/x', 'Pretraining_Exposure_Audit/x'], False, False),
                                      (['Pretraining_Exposure_Audit/link'], True, False), (['Other/test.txt'], False, False)]:
            buffer = io.BytesIO()
            data = b'artificial'
            with zipfile.ZipFile(buffer, 'w') as z:
                for name in names:
                    info = zipfile.ZipInfo(name)
                    info.external_attr = ((stat.S_IFLNK if symlink else stat.S_IFREG) | 0o644) << 16
                    z.writestr(info, data)
            expected = {name: dict(bytes=len(data), sha256=b.sha(data)) for name in names}
            with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as z:
                if valid:
                    b.validate_archive(z, expected, bootstrap)
                    wrong = deepcopy(expected)
                    wrong[names[0]]['sha256'] = '0'*64
                    with self.assertRaises(RuntimeError):
                        b.validate_archive(z, wrong, bootstrap)
                    with self.assertRaises(RuntimeError):
                        b.validate_archive(z, dict(expected, **{'Pretraining_Exposure_Audit/missing': expected[names[0]]}), bootstrap)
                else:
                    with self.assertRaises(RuntimeError):
                        b.validate_archive(z, expected, bootstrap)

    def test_build_is_deterministic_self_consistent_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            first, second = b.build(one), b.build(two)
            self.assertEqual(first, second)
            names = (['dist/'+b.ZIP_NAME, 'dist/'+b.MANIFEST_NAME] + ['notebooks/'+n for n in b.NOTEBOOK_NAMES.values()]
                     + ['dist/'+n for n in b.INSTRUCTIONS_NAMES.values()])
            for name in names:
                self.assertEqual((Path(one)/name).read_bytes(), (Path(two)/name).read_bytes(), name)
            manifest = json.loads((Path(one)/'dist'/b.MANIFEST_NAME).read_text())
            self.assertEqual((manifest['training_models'], manifest['scientific_updates'], manifest['evaluation_models'],
                              manifest['evaluation_forwards']), (40, 3840, 48, 1152))
            self.assertIs(manifest['pairing_handshake'], False)
            self.assertIs(manifest['effect_metrics_computed'], False)
            self.assertEqual(manifest['bundle'], dict(file=b.ZIP_NAME, **record(Path(one)/'dist'/b.ZIP_NAME)))
            self.assertEqual(manifest['source_files'], {p: record(b.ROOT/p) for p in b.source_paths()})
            with zipfile.ZipFile(Path(one)/'dist'/b.ZIP_NAME) as z:
                self.assertEqual(set(z.namelist()), set(manifest['zip_entries']))
                self.assertEqual(json.loads(z.read(b.PREFIX+'SOURCE_CHECKSUMS.json')), manifest['source_files'])
                self.assertTrue(all(i.date_time == b.ZIP_DATE for i in z.infolist()))
                for x in (b.render(1), b.render(2)):
                    b.validate_archive(z, manifest['zip_entries'], x['bootstrap'])
            for w in b.WORKERS:
                row = manifest['workers'][str(w)]
                self.assertEqual((row['training_models'], row['scientific_updates'], row['evaluation_models'], row['evaluation_forwards']),
                                 (20, 1920, 24, 576))
                self.assertEqual(row['execution_config_sha256'], rt.CONFIG_HASHES[b.CONFIGS[w]])
                notebook = json.loads((Path(one)/'notebooks'/b.NOTEBOOK_NAMES[w]).read_text())
                self.assertEqual(notebook, b.render(w)['notebook'])
                self.assertEqual(row['notebook'], dict(file=b.NOTEBOOK_NAMES[w], **record(Path(one)/'notebooks'/b.NOTEBOOK_NAMES[w])))
                text = (Path(one)/'dist'/b.INSTRUCTIONS_NAMES[w]).read_text()
                self.assertIn(b.NOTEBOOK_NAMES[w], text)
                self.assertNotIn('@', text)
            with self.assertRaises(FileExistsError):
                b.build(one)

    def test_gate_script_confines_output_and_refuses_synth_snapshots(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            (root/'evidence/controlled_startup').mkdir(parents=True)
            out = gate.prepare_output_path(root/'evidence/controlled_startup/run_b8_gate', root)
            self.assertTrue(out.is_dir())
            with self.assertRaises(FileExistsError):
                gate.prepare_output_path(out, root)
            for bad in (root/'evidence/other/run_b8_gate', root/'evidence/controlled_startup'):
                with self.assertRaises(RuntimeError):
                    gate.prepare_output_path(bad, root)
        good = Path('/x/hub/models--autogluon--chronos-2/snapshots')/gate.REVISION/'config.json'
        self.assertEqual(gate.check_snapshot_path(good), good.parent)
        for bad in (Path('/x/hub/models--autogluon--chronos-2-synth/snapshots')/gate.REVISION/'config.json',
                    Path('/x/hub/models--autogluon--chronos-2/snapshots/3607918a9fd027d5c465d8213e46b98e2c041cea/config.json')):
            with self.assertRaises(RuntimeError):
                gate.check_snapshot_path(bad)
        self.assertEqual(gate.check_quantiles(QUANTILES), QUANTILES)
        for bad in ([0.1, 0.5, 0.9], [q for q in QUANTILES if q != 0.5]+[0.52]):
            with self.assertRaises(RuntimeError):
                gate.check_quantiles(bad)
        top = {alias.name.split('.')[0] for node in ast.parse(Path(gate.__file__).read_text()).body
               if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
        self.assertFalse(top & {'torch', 'chronos', 'transformers', 'numpy'})


if __name__ == '__main__':
    unittest.main()
