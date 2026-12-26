"""Synthetic fixtures for scripts/audit_real_exposure_worker_v01.py.

The fixtures are ARTIFICIAL. They read the real frozen block-1 release, configs, notebooks and prepared inputs of
this project (read-only) plus the frozen 170-tensor base state manifest of the delivered worker1 engineering gate
(read-only; its aggregate is the pinned base fingerprint f0bbb638...), and fabricate a self-consistent worker
delivery (process records, logs, ledgers, state manifests, backup manifest, export index) inside a temporary
directory. They contain no trained weights and no real predictions and must never be used as evidence.
Run from the project root:
    python3 -B -m unittest discover -s scripts -p test_audit_real_exposure_worker_v01.py -v
"""
import ast
from collections import Counter
import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_real_exposure_worker_v01 as A  # noqa: E402

ROOT = A.ROOT
BASE_MANIFEST = ROOT / 'evidence/colab_real_exposure_v01_worker1_completed_v01/engineering_gate/base_initial_state.json'
GPU, DRIVER = 'NVIDIA A100-SXM4-40GB', '580.82.07'
QUANTILES = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
             0.9, 0.95, 0.99]
PERIODS = ('pre', 'post_near', 'post_far')


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def fhash(array):
    """Fixture-side copy of the documented runtime array fingerprint (not imported from the auditor)."""
    array = np.ascontiguousarray(array)
    return sha(str(array.dtype).encode() + json.dumps(array.shape).encode() + array.tobytes())


def frec(path):
    payload = Path(path).read_bytes()
    return {'bytes': len(payload), 'sha256': sha(payload)}


def dump(path, value, indent=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=indent, allow_nan=False) + '\n')


def rjson(path):
    return json.loads(Path(path).read_text())


def digest(tensors):
    return sha(json.dumps(tensors, sort_keys=True, separators=(',', ':')).encode())


class Clock:
    def __init__(self, start):
        self.moment = start

    def __call__(self, seconds=0.001):
        self.moment += timedelta(seconds=seconds)
        return self.moment.isoformat()


def batches(fragments, slots):
    out = []
    for index, ids in enumerate(slots):
        window = fragments[ids]
        out.append(dict(schedule_index=index, fragment_ids=list(ids), context_hash=fhash(window[:, :128]),
                        target_hash=fhash(window[:, 128:]), full_window_hash=fhash(window),
                        context_mask_hash=fhash(np.ones((len(ids), 128), dtype=bool)),
                        target_mask_hash=fhash(np.ones((len(ids), 16), dtype=bool)),
                        future_covariates_hash=fhash(np.full((len(ids), 16), np.nan, dtype=np.float32)),
                        group_ids=list(range(len(ids))), group_ids_hash=fhash(np.arange(len(ids), dtype=np.int64)),
                        context_length=128, prediction_length=16, num_output_patches=1))
    return out


def notebook_literals(worker):
    """Fixture-side parse of the released notebook literals (never executed)."""
    notebook = rjson(ROOT / f'notebooks/13_colab_real_exposure_v01_worker{worker}.ipynb')
    found = {}
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    found[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return found


def frozen_expectations(dataset_dir):
    d = ROOT / dataset_dir
    with np.load(d / 'evaluation.npz') as z:
        ev = {k: z[k].copy() for k in z.files}
    with np.load(d / 'assignments.npz') as z:
        masks = {k: z[k].copy() for k in z.files}
    with np.load(d / 'C/train.npz') as z:
        control = z['fragments'].copy()
    out = dict(batches={}, reports={}, masks=masks)
    for p in A.POLICIES:
        with np.load(d / p / 'train.npz') as z:
            x = z['fragments'].copy()
        meta = rjson(d / p / 'schedule.json')
        out['batches'][p] = batches(x, [b['fragment_ids'] for b in meta['batches']])
        exposed = np.flatnonzero(masks[p])
        out['reports'][p] = dict(policy_exposed_units=int(len(exposed)), exposed_unit_ids=exposed.tolist(),
                                 saturation=A.SATURATION[p], planned_canonical_window_presentations=3 * len(exposed),
                                 exact_pre_target_hits=int(len(exposed)), post_target_exact_hits=0,
                                 changed_fragment_rows_vs_C=int(np.any(x != control, axis=1).sum()),
                                 changed_scalars_vs_C=int(np.count_nonzero(x != control)),
                                 training_file=frec(d / p / 'train.npz'), schedule_file=frec(d / p / 'schedule.json'))
    contexts = np.concatenate([ev[p + '_context'] for p in PERIODS])
    out['eval_hashes'] = [fhash(contexts[i:i + 8]) for i in range(0, 192, 8)]
    out['metadata_file'] = frec(d / 'world_metadata.json')
    return out


_EXPECTATIONS = {}


def expectations(dataset_dir):
    """Cached frozen expectations; every caller gets its own deep copy so test hooks cannot leak."""
    if dataset_dir not in _EXPECTATIONS:
        _EXPECTATIONS[dataset_dir] = frozen_expectations(dataset_dir)
    return copy.deepcopy(_EXPECTATIONS[dataset_dir])


def write_export(dirs, path, hook=None):
    workers = {}
    for w, root in dirs.items():
        raw = (root / 'backup_manifest.json').read_bytes()
        manifest = json.loads(raw)
        inventory = {rel: item['bytes'] for rel, item in manifest['files'].items()}
        inventory['backup_manifest.json'] = len(raw)
        weights = {rel: {'manifest_bytes': it['bytes'], 'current_bytes': it['bytes'], 'manifest_sha256': it['sha256']}
                   for rel, it in manifest['files'].items() if it['bytes'] >= 50_000_000}
        nonweight = [rel for rel, it in manifest['files'].items() if it['bytes'] < 50_000_000]
        workers[f'worker{w}'] = dict(run_id=A.RUN_IDS[w], manifest_bytes=len(raw), manifest_sha256=sha(raw),
            manifest_files=len(manifest['files']), current_inventory_files=len(inventory), missing_from_drive=[],
            extra_on_drive=[], extra_exported=[], nonweight_exported=len(nonweight),
            nonweight_bytes=sum(manifest['files'][r]['bytes'] for r in nonweight), nonweight_mismatched=[],
            weights_present=len(weights), weight_bytes_current=sum(v['current_bytes'] for v in weights.values()),
            weight_size_mismatch=[], weights=weights, current_inventory=inventory)
    index = dict(schema='real_exposure_nonweight_export_v01', created_utc='20261106T224805Z', read_only_on_run_folders=True,
                 weights_read=0, workers=workers, archive_name='artificial_fixture.tar.xz', archive_bytes=0,
                 archive_sha256='0' * 64, part_bytes=3500000, parts=[], status='passed', problems=[], elapsed_seconds=0.0)
    if hook:
        hook(index)
    Path(path).write_text(json.dumps(index, indent=1, sort_keys=True))


def reseal(dirs, worker, export_path):
    """Re-record the local payloads of one artificial delivery after a test mutation (weights kept remote)."""
    root = dirs[worker]
    manifest = rjson(root / 'backup_manifest.json')
    weights = {rel: item for rel, item in manifest['files'].items() if rel.endswith('model.safetensors')}
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name != 'backup_manifest.json':
            payload = path.read_bytes()
            files[path.relative_to(root).as_posix()] = {'sha256': sha(payload), 'bytes': len(payload),
                                                        'source_stable_during_copy': True}
    files.update(weights)
    manifest['files'] = files
    (root / 'backup_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    write_export(dirs, export_path)


class Delivery:
    """Artificial completed deliveries: `full` workers get all 438 payloads, the others a light peer set."""

    def __init__(self, base, full=(1,), hooks=None, gpu=GPU, driver=DRIVER):
        self.base = Path(base)
        self.full = set(full)
        self.hooks = hooks or {}
        self.gpu, self.driver = gpu, driver
        self.manifest = rjson(ROOT / A.BUNDLE_MANIFEST)
        self.sources = self.manifest['source_files']
        self.configs = {w: rjson(ROOT / A.CONFIGS[w]) for w in (1, 2)}
        self.literals = {w: notebook_literals(w) for w in (1, 2)}
        self.base_state = rjson(BASE_MANIFEST)
        self.elements = sum(int(np.prod(t['shape'])) for t in self.base_state['tensors'].values())
        self.dirs = {w: self.base / f'worker{w}' for w in (1, 2)}
        self.export_path = self.base / 'export_index.json'
        self.clocks = {1: Clock(datetime(2026, 11, 6, 14, 0, 35, tzinfo=timezone.utc)),
                       2: Clock(datetime(2026, 11, 6, 14, 1, 43, tzinfo=timezone.utc))}
        self.weights = {1: {}, 2: {}}
        self.gate_results = {}

    def hook(self, name, value, **context):
        function = self.hooks.get(name)
        if function is not None:
            function(value, **context)
        return value

    def build(self):
        for w in (1, 2):
            self.dirs[w].mkdir(parents=True)
            if w in self.full:
                self.setup_and_gate(w)
                self.science(w)
            else:
                self.light_peer(w)
            self.seal(w)
        write_export(self.dirs, self.export_path, self.hooks.get('export'))
        return self

    # ------------------------------------------------------------------ helpers
    def paths(self, w):
        run = A.RUN_IDS[w]
        work = '/content/pea_controlled_runs/' + run
        src = work + '/source/Pretraining_Exposure_Audit'
        return dict(run=run, work=work, src=src, py=work + '/venv/bin/python', evidence=work + '/evidence',
                    sci=src + '/evidence/controlled_scientific/' + run,
                    startup=src + '/evidence/controlled_startup/' + run + '_b8_gate', config=src + '/' + A.CONFIGS[w],
                    runner=src + '/' + A.RUNNER, aggregator=src + '/' + A.AGGREGATOR)

    def process(self, w, label, start, end, timeout, command, scientific, log=None):
        record = dict(label=label, command=command, timeout_seconds=timeout, status='process_completed',
                      started_utc=start, scientific_C_E_experiment=scientific, pid=4242, elapsed_seconds=0.5,
                      returncode=0, independent_deadline_fired=False, finished_utc=end)
        if scientific:
            record.update(effective_timeout_seconds=timeout, batch_absolute_deadline_monotonic=21947.5)
        dump(self.dirs[w] / (label + '_process.json'), record)
        (self.dirs[w] / (label + '.log')).write_text(log if log is not None else 'artificial fixture log\n')

    def contract(self):
        return dict(cuda_device_name=self.gpu, batch_gpu_name=self.gpu, capability=[8, 0], driver_version=self.driver,
                    device_count=1, historical_driver='580.82.07', driver_matches_historical=self.driver == '580.82.07',
                    accepted=True, driver_compatibility_gate_passed=True, bitwise_common_random_numbers_verified=False)

    def runtime(self):
        return dict(versions=dict(A.REQUIRED_PACKAGES),
                    cuda_device_probe=dict(driver_versions=[self.driver], arithmetic_probe_passed=True, probe_scope='fixture'),
                    platform=dict(python='3.12.11', platform='Linux-artificial', cuda_device_name=self.gpu,
                                  capability=[8, 0], compiled_cuda='13.2', system='Linux', machine='x86_64'),
                    precision=dict(A.PRECISION), historical_environment_contract=self.contract())

    def clone_state(self, label):
        tensors = {n: dict(r, sha256=sha(f'{label}/{n}'.encode())) for n, r in self.base_state['tensors'].items()}
        return dict(sha256=digest(tensors), tensor_count=len(tensors), tensors=tensors)

    def ledger(self, clock, expected, steps, identity, metadata, scientific, label, final):
        events = []
        ident = identity or {}

        def event(kind, **fields):
            events.append(dict(kind=kind, utc=clock(), **fields, **ident))
        created = clock()
        event('training_initialized', initial_state_sha256=A.BASE_SHA, optimizer_class='AdamW', fresh_optimizer_state=True)
        chain = A.BASE_SHA
        for i in range(steps):
            b = expected[i]
            event('drawn', schedule_index=i, fragment_ids=b['fragment_ids'], not_yet_counted_as_training_exposure=True)
            event('training_step_entered', schedule_index=i)
            event('forward_attempted', schedule_index=i, actual_batch_hashes={k: b[k] for k in A.HASH_KEYS}, device='cuda',
                  not_yet_optimizer_committed=True)
            event('finite_native_training_loss', schedule_index=i, value=2.0 - i / 1000, scope='artificial')
            event('backward_completed', schedule_index=i, not_yet_optimizer_committed=True)
            gradient = dict(gradient_tensors=170, finite=True, l2_norm_after_native_clipping=0.99999995,
                            checked_at='on_pre_optimizer_step_before_zero_grad', gradient_device='cuda')
            event('finite_gradients_before_optimizer', schedule_index=i, **gradient)
            event('raw_optimizer_step_attempted', schedule_index=i)
            event('raw_optimizer_step_returned', schedule_index=i, cuda_synchronized=True, not_yet_full_update_audited=True)
            after = final if i == steps - 1 else sha(f'{label}/state/{i}'.encode())
            event('update_completed', optimizer_step=i + 1, schedule_index=i, fragment_ids=b['fragment_ids'],
                  state_before=chain, state_after=after, changed_state_tensor_count=146, all_state_finite=True,
                  changed_parameter_tensor_count=146, gradient_evidence=gradient, elapsed_seconds_including_audit=0.1,
                  current_cuda_allocated_bytes=1, current_cuda_reserved_bytes=1, peak_cuda_allocated_bytes=1,
                  peak_cuda_reserved_bytes=1)
            chain = after
        counters = {k: steps for k in A.LEDGER_COUNTERS}
        return dict(status='passed', created_utc=created, metadata=metadata, intended_batches=expected, events=events,
                    **counters, actual_consumed_training_examples=steps * 8, resume_supported=False,
                    scientific_effect_experiment=scientific, updated_utc=clock(), elapsed_seconds_including_audit=1.0)

    def gate_result(self, created, finished, clone_sha, data_sha):
        return dict(status='passed', created_utc=created, purpose=A.GATE_PURPOSE, device='cuda', dtype='float32',
                    finetune_mode='full', planned_steps=2, batch_size=8, gradient_accumulation_steps=1, context_length=128,
                    prediction_length=16, model=A.MODEL_ID, revision=A.REVISION,
                    expected_base_initial_state_sha256=A.BASE_SHA, training_data_source='artificial',
                    study_dataset_opened=False, evaluation_data_opened=False, scientific_C_E_experiment=False,
                    model_predictions_saved=False, effect_metrics_computed=False, resume_supported=False,
                    hard_timeout_requirement='artificial', actual_verified_optimizer_updates=2,
                    actual_consumed_training_examples=16, versions=dict(A.GATE_VERSIONS),
                    cuda_device_probe=dict(driver_versions=[self.driver], arithmetic_probe_passed=True, probe_scope='fixture'),
                    platform=dict(python='3.12.11', platform='Linux-artificial', cuda_available=True, compiled_cuda='13.2',
                                  torch_runtime_version='2.15.0+cu132', visible_gpu_count=1, cuda_device_name=self.gpu,
                                  cuda_capability=[8, 0]),
                    script_hashes={Path(n).name: self.sources[n]['sha256'] for n in (A.GATE_SCRIPT, A.RUNTIME_SCRIPT)},
                    cuda_execution_settings=dict(A.CUDA_SETTINGS),
                    artifact_hashes={n: v['sha256'] for n, v in A.BASE_ARTIFACTS.items()},
                    engineering_data_sha256=data_sha, native_quantiles=list(QUANTILES), base_initial_state_sha256=A.BASE_SHA,
                    parameter_count=self.elements, trainable_parameter_count=self.elements, clone_initial_equals_base=True,
                    training_elapsed_seconds_including_audit=1.0, base_final_state_sha256=A.BASE_SHA,
                    base_all_state_unchanged=True, clone_final_state_sha256=clone_sha, clone_parameters_changed=True,
                    actual_forward_calls=2, final_cuda_allocated_bytes=1, final_cuda_reserved_bytes=1,
                    peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=1, timing_caveat='artificial',
                    elapsed_seconds_including_loading_and_audit=2.0, finished_utc=finished)

    def identity(self, w, row):
        cfg = self.configs[w]
        return dict(config_sha256=A.CONFIG_SHA[w], execution_config_sha256=A.CONFIG_SHA[w],
                    runner_sha256=self.sources[A.RUNNER]['sha256'], design_sha256=A.DESIGN_SHA,
                    amendment_sha256=A.AMENDMENT_SHA, data_manifest_sha256=A.DATA_SHA, experiment_id='real_exposure_v01',
                    execution_id=cfg['execution_id'], worker_id=w, part_id=w, world=row['world'],
                    world_key=row['world_key'], world_id=row['world_id'], new_generated_world=True, real_data_world=True,
                    cohort_role=A.COHORT_ROLE, prospective_frozen_design=True, development_only=False,
                    statistical_confirmation_claimed=False, base_model_id=A.MODEL_ID, base_revision=A.REVISION,
                    base_initial_state_sha256=A.BASE_SHA, training_seed=row['training_seed'])

    # ------------------------------------------------------------------- stages
    def setup_and_gate(self, w):
        d, clock, p, lit = self.dirs[w], self.clocks[w], self.paths(w), self.literals[w]
        dump(d / 'package_receipt.json', {'zip': self.manifest['bundle'], 'source_files': self.sources,
             'run_id': p['run'], 'scope': 'artificial', 'scientific_C_E_experiment': False, 'cuda_execution_verified': False})
        dump(d / 'preinstall_environment.json', dict(python='3.13 artificial', platform='Linux', machine='x86_64',
             python_implementation='CPython', training_python_expected='3.12.11', host_python_is_not_training_python=True,
             cuda_runtime_executed=False, training_started=False, nvidia_smi=f'{self.gpu}, {self.driver}, 8.0\n',
             nvidia_smi_stderr='', status='passed_static_gate', gpu=self.gpu, driver=self.driver, compute_capability='8.0',
             historical_driver='580.82.07', driver_differs_from_historical=self.driver != '580.82.07',
             runtime_compatibility_gate_still_required=True, exact_bitwise_reproducibility_claimed=False))
        interpreter = dict(implementation='CPython', version=[3, 12, 11])
        managed = p['work'] + '/managed_python/cpython-3.12.11-linux-x86_64-gnu'
        dump(d / 'training_python.json', dict(host_python='artificial', managed_python_request='cpython-3.12.11-linux-x86_64-gnu',
             base_interpreter=dict(interpreter, executable=managed + '/bin/python3.12', prefix=managed, base_prefix=managed),
             venv_interpreter=dict(interpreter, executable=p['py'], prefix=p['work'] + '/venv', base_prefix=managed),
             training_started=False))
        dump(d / 'torch_install_report.json', dict(version='1', install=[dict(metadata=dict(name='torch', version='2.15.0+cu132'),
             download_info=dict(url='artificial', archive_info=dict(hashes=dict(sha256=A.TORCH_WHEEL_SHA))))]))
        dump(d / 'packages_install_report.json', dict(version='1', install=[
            dict(metadata=dict(name=pinned.split('==')[0].replace('huggingface-hub', 'huggingface_hub'),
                               version=pinned.split('==')[1])) for pinned in A.INSTALL_PACKAGES]))
        (d / 'torch_constraint.txt').write_text(A.TORCH_PIN + '\n')
        freeze = '\n'.join(sorted([A.TORCH_PIN, 'huggingface_hub==2.4.0'] +
                                  [x for x in A.INSTALL_PACKAGES if 'hub' not in x])) + '\n'
        cuda_log = json.dumps(dict(versions=A.GATE_VERSIONS, cuda_build='13.2', device=self.gpu, capability=[8, 0],
                                   arch_list=['sm_80'], fp32_matmul_finite=True, training_started=False), indent=2) + '\n'
        download_log = 'Warning: artificial\n' + json.dumps(dict(model=A.MODEL_ID, revision=A.REVISION,
                                                                 files=A.BASE_ARTIFACTS, training_started=False), indent=2) + '\n'
        py, ev, host = p['py'], p['evidence'], '/usr/bin/python3'
        setup = [('00a_bootstrap_uv', 300, [host, '-I', '-c', lit['UV_BOOTSTRAP_CODE'], p['work'] + '/bootstrap_tools'], None),
                 ('00b_install_python312', 600, [p['work'] + '/bootstrap_tools/uv', '--no-config', 'python', 'install',
                  '--no-bin', '--no-registry', 'cpython-3.12.11-linux-x86_64-gnu'], None),
                 ('01_create_venv', 180, [host, '-I', '-c', lit['CREATE_TRAINING_ENV_CODE'], p['work'] + '/bootstrap_tools/uv',
                  p['work'] + '/managed_python', p['work'] + '/venv', ev], None),
                 ('02_install_torch', 1800, [py, '-m', 'pip', '--isolated', 'install', '--only-binary=:all:', '--index-url',
                  'https://download.pytorch.org/whl/cu132', '--report', ev + '/torch_install_report.json', A.TORCH_PIN], None),
                 ('03_install_packages', 1800, [py, '-m', 'pip', '--isolated', 'install', '--only-binary=:all:', '--index-url',
                  'https://pypi.org/simple', '--constraint', ev + '/torch_constraint.txt', '--report',
                  ev + '/packages_install_report.json'] + A.INSTALL_PACKAGES, None),
                 ('04_pip_check', 120, [py, '-m', 'pip', 'check'], 'No broken requirements found.\n'),
                 ('05_pip_freeze', 120, [py, '-m', 'pip', 'freeze', '--all'], freeze),
                 ('06_cuda_environment_check', 120, [py, '-c', lit['CUDA_CHECK']], cuda_log),
                 ('07_download_pinned_model', 900, [py, '-c', lit['DOWNLOAD_CODE']], download_log)]
        for label, timeout, command, log in setup:
            self.process(w, label, clock(), clock(), timeout, command, False, log)
        gate = d / 'engineering_gate'
        gate.mkdir()
        fragments = np.random.default_rng(73190421).normal(20, 1, (8, 144)).astype(np.float32)
        np.savez(gate / 'engineering_background.npz', fragments=fragments)
        expected = batches(fragments, [list(range(8))] * 2)
        start = clock()
        created = clock()
        clone = self.clone_state(f'gate/{w}')
        audit = self.ledger(clock, expected, 2, None, dict(base_initial_state_sha256=A.BASE_SHA, seed=73190421,
                            model_revision=A.REVISION, model_id=A.MODEL_ID, purpose=A.GATE_PURPOSE), False, f'gate/{w}',
                            clone['sha256'])
        dump(gate / 'audit.json', audit)
        dump(gate / 'intended_schedule.json', dict(seed=73190421, batches=expected, scope='artificial'))
        dump(gate / 'base_initial_state.json', self.base_state)
        dump(gate / 'base_final_state.json', self.base_state)
        dump(gate / 'clone_final_state.json', clone)
        result = self.gate_result(created, clock(), clone['sha256'], frec(gate / 'engineering_background.npz')['sha256'])
        dump(gate / 'result.json', result)
        dump(d / 'engineering_gate_summary.json', result)
        self.gate_results[w] = result
        tail = json.dumps(dict(status='passed', actual_verified_optimizer_updates=2, actual_consumed_training_examples=16,
                               scientific_C_E_experiment=False)) + '\n'
        self.process(w, '08_engineering_b8_gate', start, clock(), 300, [py, p['src'] + '/' + A.GATE_SCRIPT, '--device', 'cuda',
                     '--steps', '2', '--batch-size', '8', '--output', p['startup']], False, 'Loading weights\n' + tail)

    def science(self, w):
        d, clock, p, cfg = self.dirs[w], self.clocks[w], self.paths(w), self.configs[w]
        sci = d / 'scientific'
        sci.mkdir()
        gate_rel = 'evidence/controlled_startup/' + p['run'] + '_b8_gate/result.json'
        runtime = self.runtime()
        aggregate_tail = json.dumps(dict(status='passed', effect_metrics_computed=False, awaiting_peer_and_local_audit=True,
                                         worker_id=w, automatic_next_experiment=False)) + '\n'
        aggregator_sha = self.sources[A.AGGREGATOR]['sha256']
        completions = []
        for position, key in enumerate(cfg['world_order'], 1):
            row = next(r for r in cfg['worlds'] if r['world_key'] == key)
            prefix, cell, out = f'world_{position:02d}_{key}', sci / key, p['sci'] + '/' + key
            inputs = expectations(row['dataset_dir'])
            identity = self.identity(w, row)
            common = [p['py'], p['runner'], '--config', p['config'], '--world', key, '--output', out]
            start = clock()
            dump(cell / 'gate_receipt.json', dict(status='passed', result=self.gate_results[w],
                 files={n: frec(d / 'engineering_gate' / n) for n in A.GATE_FILES_IN_RECEIPT}, batch_run_id=p['run'],
                 gate_result_relative_path=gate_rel))
            preflight = dict(status='passed', created_utc=clock(), **identity, batch_run_id=p['run'], batch_gpu_name=self.gpu,
                             gate_batch_run_id=p['run'] + '_b8_gate', gate_result_relative_path=gate_rel,
                             gate_receipt=frec(cell / 'gate_receipt.json'), arm_order=row['arm_order'],
                             policy_order_rule=A.POLICY_ORDER_RULE, policies=inputs['reports'],
                             intended_batches=inputs['batches'], intended_evaluation_context_hashes=inputs['eval_hashes'],
                             evaluation_period_order=list(PERIODS), world_metadata_file=inputs['metadata_file'],
                             evaluation_arrays_loaded=True, evaluation_load_scope=A.EVAL_LOAD_SCOPE,
                             actual_training_updates=0, model_predictions_generated=False, scientific_effects_computed=False,
                             effect_metrics_computed=False)
            self.hook('preflight', preflight, worker=w, key=key)
            dump(cell / 'preflight.json', preflight)
            self.process(w, prefix + '_preflight', start, clock(), 120, common + ['--stage', 'preflight', '--gate-result',
                         p['startup'] + '/result.json'], True, '')
            finished = {'F': self.evaluate(w, row, cell, prefix, 'F', self.base_state, None, identity, inputs, runtime, common)}
            for policy in row['arm_order']:
                start = clock()
                arm = cell / 'arms' / policy
                created = clock()
                label = f'{w}/{key}/{policy}'
                clone = self.clone_state(label)
                expected = inputs['batches'][policy]
                event_identity = dict(arm=policy, world_id=row['world_id'], policy_id=policy, world_key=key, worker_id=w,
                                      execution_config_sha256=A.CONFIG_SHA[w])
                metadata = dict(event_identity, base_initial_state_sha256=A.BASE_SHA, seed=row['training_seed'],
                                model_revision=A.REVISION, model_id=A.MODEL_ID)
                audit = self.ledger(clock, expected, 96, event_identity, metadata, True, label, clone['sha256'])
                self.hook('ledger', audit, worker=w, key=key, policy=policy)
                dump(arm / 'audit.json', audit, indent=None)
                dump(arm / 'intended_schedule.json', dict(arm=policy, world_id=row['world_id'], batches=expected), indent=None)
                dump(arm / 'base_initial_state.json', self.base_state)
                dump(arm / 'base_final_state.json', self.base_state)
                dump(arm / 'clone_final_state.json', clone)
                dump(arm / 'final_model/config.json', {'architectures': ['Chronos2Model'], 'artificial_fixture': True,
                     'chronos_config': {'quantiles': list(QUANTILES), 'input_patch_size': 16, 'output_patch_size': 16}})
                weight = {'sha256': sha(f'weight/{label}'.encode()), 'bytes': A.WEIGHT_BYTES}
                self.hook('weight', weight, worker=w, key=key, policy=policy)
                self.weights[w][A.weight_path(key, policy)] = weight
                artifacts = {n: frec(arm / n) for n in ('audit.json', 'base_final_state.json', 'base_initial_state.json',
                                                         'clone_final_state.json', 'final_model/config.json',
                                                         'intended_schedule.json')}
                artifacts['final_model/model.safetensors'] = dict(weight)
                ids = [i for b in expected for i in b['fragment_ids']]
                counts = Counter(ids)
                mask = inputs['masks'][policy]
                canonical = sum(1 for i in ids if i >= 192 and mask[i - 192] == 1)
                dose = dict(policy_id=policy, fragment_presentations=len(ids), unique_fragments=len(counts),
                            per_fragment_presentations={str(i): counts[i] for i in sorted(counts)},
                            label_scalar_presentations=len(ids) * 16, exposed_evaluation_units=int(mask.sum()),
                            canonical_target_pre_window_presentations=canonical,
                            canonical_target_pre_label_presentations=canonical * 16, scope=A.DOSE_SCOPE)
                result = dict(status='passed', created_utc=created, arm=policy, policy_id=policy, **identity,
                              evaluation_arrays_loaded=False, effect_metrics_computed=False,
                              actual_verified_optimizer_updates=96, actual_forward_calls=96,
                              actual_consumed_training_examples=768,
                              configuration=dict(cfg['training'], seed=row['training_seed'], data_seed=row['training_seed']),
                              resume_supported=False, optimizer_checkpoint_saved=False, hard_timeout_seconds=1200, **runtime,
                              parameter_count=self.elements, trainable_parameter_count=self.elements,
                              training_elapsed_seconds_including_audit=200.0, actual_dose=dose,
                              base_final_state_sha256=A.BASE_SHA, base_all_state_unchanged=True,
                              clone_final_state_sha256=clone['sha256'], artifacts=artifacts,
                              final_weights_serialization_verified=True, peak_cuda_allocated_bytes=1,
                              peak_cuda_reserved_bytes=1, finished_utc=clock(), elapsed_seconds=210.0)
                self.hook('train_result', result, worker=w, key=key, policy=policy)
                dump(arm / 'result.json', result)
                tail = json.dumps(dict(status='passed', arm=policy, actual_verified_optimizer_updates=96)) + '\n'
                self.process(w, prefix + '_train_' + policy, start, clock(), 1200,
                             common + ['--stage', 'train', '--policy', policy], True, 'trainer noise\n' + tail)
                finished[policy] = self.evaluate(w, row, cell, prefix, policy, clone, arm / 'result.json', identity, inputs,
                                                 runtime, common)
            evaluations = {m: rjson(cell / 'evaluation' / m / 'result.json') for m in A.MODELS}
            completion = dict(identity, status='passed', batch_run_id=p['run'], batch_gpu_name=self.gpu, independent_unit='world',
                new_policy_count=5, evaluation_model_count=6, arm_order=row['arm_order'], policy_order_rule=A.POLICY_ORDER_RULE,
                started_utc=preflight['created_utc'], finished_utc=finished[row['arm_order'][-1]],
                actual_optimizer_updates_per_policy={x: 96 for x in A.POLICIES},
                actual_evaluation_forwards_per_model={m: 24 for m in A.MODELS},
                actual_canonical_windows_per_policy=dict(A.CANONICAL_DOSE),
                actual_canonical_labels_per_policy={x: n * 16 for x, n in A.CANONICAL_DOSE.items()},
                final_weight_files={x: dict(self.weights[w][A.weight_path(key, x)]) for x in A.POLICIES},
                final_model_weights_saved=True, model_predictions_saved=True, effect_metrics_computed=False,
                comparison_metrics_computed=False, scoring_deferred_until_both_workers_locally_validated=True,
                awaiting_peer_and_local_audit=True, preflight_file=frec(cell / 'preflight.json'),
                aggregator_sha256=aggregator_sha,
                prediction_provenance={m: dict(path=f'evaluation/{m}/predictions.npz', source='fresh_frozen_base_evaluation'
                    if m == 'F' else 'fresh_audited_policy_training_and_evaluation',
                    **frec(cell / 'evaluation' / m / 'predictions.npz')) for m in A.MODELS},
                evaluation_model_state_sha256_per_model={m: evaluations[m]['evaluation_model_state_sha256'] for m in A.MODELS},
                runtime_environment_per_model={m: {k: evaluations[m][k] for k in A.RUNTIME_KEYS} for m in A.MODELS},
                arm_result_files={x: frec(cell / 'arms' / x / 'result.json') for x in A.POLICIES},
                evaluation_result_files={m: frec(cell / 'evaluation' / m / 'result.json') for m in A.MODELS})
            self.hook('completion', completion, worker=w, key=key)
            start = clock()
            dump(cell / 'completion.json', completion)
            self.process(w, prefix + '_completion', start, clock(), 300, [p['py'], p['aggregator'], '--config', p['config'],
                         '--results-dir', p['sci'], '--world', key, '--output', out + '/completion.json'], True, aggregate_tail)
            completions.append(completion)
        start = clock()
        for completion in completions:
            dump(sci / completion['world_key'] / 'result.json', completion)
        batch = dict(status='passed', execution_id=cfg['execution_id'], experiment_id='real_exposure_v01', worker_id=w,
                     batch_run_id=p['run'], batch_gpu_name=self.gpu, created_utc=clock(), world_count=4, completed_worlds=4,
                     world_order=cfg['world_order'], new_policy_count=20, evaluation_model_count=24,
                     actual_total_optimizer_updates=1920, actual_total_evaluation_forwards=576,
                     actual_total_canonical_windows=1248, actual_total_canonical_labels=19968,
                     actual_total_fragment_presentations=15360, final_weight_files=20, weight_bytes=20 * A.WEIGHT_BYTES,
                     worlds=completions, independent_unit='world', prospective_frozen_design=True,
                     statistical_confirmation_claimed=False, effect_metrics_computed=False, comparison_metrics_computed=False,
                     all_worker_worlds_validated_unscored=True, scoring_deferred_until_both_workers_locally_validated=True,
                     awaiting_peer_and_local_audit=True, automatic_next_experiment=False,
                     execution_config_sha256=A.CONFIG_SHA[w], runner_sha256=self.sources[A.RUNNER]['sha256'],
                     aggregator_sha256=aggregator_sha, new_model_execution_by_aggregator=False)
        self.hook('batch', batch, worker=w)
        dump(sci / 'batch_result.json', batch)
        self.process(w, 'aggregate_worker_unscored', start, clock(), 600, [p['py'], p['aggregator'], '--config', p['config'],
                     '--results-dir', p['sci'], '--output', p['sci'] + '/batch_result.json'], True, aggregate_tail)
        self.progress(w)

    def progress(self, w):
        cfg = self.configs[w]
        dump(self.dirs[w] / 'real_exposure_progress.json', dict(status='passed', run_id=A.RUN_IDS[w], worker_id=w, world_count=4,
             world_order=cfg['world_order'], completed_worlds=cfg['world_order'], resume_supported=False,
             execution_config_sha256=A.CONFIG_SHA[w], prospective_frozen_design=True, statistical_confirmation_claimed=False,
             batch_gpu_name=self.gpu, pairing_handshake=False, budget_semantics='artificial',
             current_world=cfg['world_order'][-1], current_stage='final_readback', elapsed_seconds=99.0))

    def evaluate(self, w, row, cell, prefix, model, state, training_path, identity, inputs, runtime, common):
        clock = self.clocks[w]
        start = clock()
        directory = cell / 'evaluation' / model
        created = clock()
        manifest = json.loads(json.dumps(state))
        self.hook('eval_model_state', manifest, worker=w, key=row['world_key'], model=model)
        dump(directory / 'evaluation_model_state.json', manifest)
        buffer = io.BytesIO()
        np.savez(buffer, median=np.zeros((3, 64, 16), dtype=np.float32))
        (directory / 'predictions.npz').write_bytes(buffer.getvalue())
        events = []
        for k in range(24):
            groups = list(range(8))
            events.append(dict(arm=model, world_id=row['world_id'], policy_id=model, world_key=row['world_key'], worker_id=w,
                               execution_config_sha256=A.CONFIG_SHA[w], utc=clock(), input_start=8 * k,
                               input_end_exclusive=8 * k + 8, device='cuda', group_ids=groups, group_ids_dtype='int64',
                               num_output_patches=1, context_hash=inputs['eval_hashes'][k],
                               group_ids_hash=fhash(np.asarray(groups, dtype=np.int64)),
                               future_covariates_hash=fhash(np.full((8, 16), np.nan, dtype=np.float32)), input_count=8))
        self.hook('eval_events', events, worker=w, key=row['world_key'], model=model)
        dump(directory / 'evaluation_state.json', dict(status='passed', policy_id=model, **identity, sha256=state['sha256'],
             state_unchanged=True, native_quantiles=list(QUANTILES), prediction_shape=[3, 64, 16],
             native_prediction_dtype='float32', forward_calls=24, independent_univariate_inputs=192, cross_learning=False,
             period_order=list(PERIODS)))
        dump(directory / 'prediction_audit.json', dict(status='passed', policy_id=model, **identity, events=events,
             forward_calls=24, independent_inputs=192, cross_learning=False, period_order=list(PERIODS)))
        result = dict(status='passed', created_utc=created, arm=model, policy_id=model, **identity, effect_metrics_computed=False,
                      model_predictions_saved=True, actual_forward_calls=24, independent_univariate_inputs=192,
                      model_origin='frozen_base' if model == 'F' else 'fresh_trained_policy',
                      training_result=None if model == 'F' else frec(training_path), hard_timeout_seconds=300, **runtime,
                      prediction_shape=[3, 64, 16], native_prediction_dtype='float32',
                      evaluation_model_state_sha256=state['sha256'], model_state_unchanged=True,
                      peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=1,
                      artifacts={n: frec(directory / n) for n in sorted(A.EVAL_ARTIFACTS)}, finished_utc=clock(),
                      elapsed_seconds=9.0)
        self.hook('eval_result', result, worker=w, key=row['world_key'], model=model)
        dump(directory / 'result.json', result)
        tail = json.dumps(dict(status='passed', policy_id=model, actual_forward_calls=24, effect_metrics_computed=False)) + '\n'
        self.process(w, prefix + '_evaluate_' + model, start, clock(), 300, common + ['--stage', 'evaluate', '--policy', model],
                     True, 'Loading weights\n' + tail)
        return result['finished_utc']

    def light_peer(self, w):
        """Minimal peer delivery for the cross-check: receipt, gate summary, progress, unscored batch, weights."""
        d, cfg, clock = self.dirs[w], self.configs[w], self.clocks[w]
        dump(d / 'package_receipt.json', {'zip': self.manifest['bundle'], 'source_files': self.sources, 'run_id': A.RUN_IDS[w],
             'scope': 'artificial', 'scientific_C_E_experiment': False, 'cuda_execution_verified': False})
        dump(d / 'engineering_gate_summary.json', self.gate_result(clock(), clock(), 'c' * 64, 'd' * 64))
        dump(d / 'scientific/batch_result.json', dict(status='passed', worker_id=w, batch_run_id=A.RUN_IDS[w],
             world_order=cfg['world_order'], effect_metrics_computed=False, comparison_metrics_computed=False,
             execution_config_sha256=A.CONFIG_SHA[w], runner_sha256=self.sources[A.RUNNER]['sha256'],
             aggregator_sha256=self.sources[A.AGGREGATOR]['sha256'], batch_gpu_name=self.gpu, new_policy_count=20,
             actual_total_optimizer_updates=1920, evaluation_model_count=24, actual_total_evaluation_forwards=576,
             final_weight_files=20))
        self.progress(w)
        for key in cfg['world_order']:
            for policy in A.POLICIES:
                self.weights[w][A.weight_path(key, policy)] = {'sha256': sha(f'peer/{key}/{policy}'.encode()),
                                                               'bytes': A.WEIGHT_BYTES}

    def seal(self, w):
        d, cfg = self.dirs[w], self.configs[w]
        files = {}
        for path in sorted(d.rglob('*')):
            if path.is_file():
                payload = path.read_bytes()
                files[path.relative_to(d).as_posix()] = {'sha256': sha(payload), 'bytes': len(payload),
                                                         'source_stable_during_copy': True}
        for rel, item in self.weights[w].items():
            files[rel] = dict(item, source_stable_during_copy=True)
        order = cfg['world_order']
        manifest = dict(run_id=A.RUN_IDS[w], copied_utc=self.clocks[w](1.0), files=files, scientific_stage_attempted=True,
                        scientific_training_started=True,
                        actual_scientific_counts={k: {x: {'forward_attempted': 96, 'verified_optimizer_updates': 96}
                                                      for x in A.POLICIES} for k in order},
                        planned_world_count=4, planned_trained_models=20, completed_worlds=list(order),
                        world_full_readback_passed=list(order), scientific_result_passed=True, copy_readback_passed=True,
                        execution_complete=True, worker_id=w, effect_metrics_computed=False,
                        awaiting_peer_and_local_audit=True, final_full_readback_passed=True,
                        source_snapshot_scope='artificial', resume_supported=False)
        self.hook('backup', manifest, worker=w)
        (d / 'backup_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


@unittest.skipUnless(BASE_MANIFEST.is_file(), 'frozen base state manifest not available')
class AuditRealExposureWorkerFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.top = Path(tempfile.mkdtemp(prefix='audit_re_fixture_')).resolve()
        cls.valid = Delivery(cls.top / 'valid').build()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.top, ignore_errors=True)

    def copy(self):
        """Independent copy of the valid worker1 delivery (light worker2 peer) for one mutation."""
        target = Path(tempfile.mkdtemp(prefix='case_', dir=self.top)).resolve() / 'd'
        shutil.copytree(self.valid.base, target)
        return {1: target / 'worker1', 2: target / 'worker2'}, target / 'export_index.json'

    def audit(self, dirs, export, worker=1, peer=True):
        return A.run_audit(worker, dirs[worker], export, dirs[3 - worker] if peer else None)

    def assertFailed(self, proof, needle, *flags):
        reasons = ' | '.join(f"{f['section']}: {f['reason']}" for f in proof['failures'])
        self.assertFalse(proof['audit_passed'], reasons)
        self.assertIn(needle, reasons)
        for flag in flags:
            self.assertIs(proof[flag], False, flag)
        self.assertEqual(proof['actual_local_weight_tensors_read'], 0)

    def edit_json(self, path, change):
        value = rjson(path)
        change(value)
        dump(path, value)

    # ----------------------------------------------------------------- passes
    def test_valid_delivery_passes_and_output_is_never_overwritten(self):
        dirs, export = self.copy()
        output = dirs[1].parent / 'proof_worker1.json'
        argv = ['--worker', '1', '--results', str(dirs[1]), '--export-index', str(export), '--output', str(output),
                '--peer-results', str(dirs[2])]
        self.assertEqual(A.main(argv), 0)
        proof = rjson(output)
        self.assertEqual(proof['failures'], [])
        for field in A.FIELD_CONTRACT['required_true_fields']:
            self.assertIs(proof[field], True, field)
        for field, value in A.FIELD_CONTRACT['required_per_worker_counts'].items():
            self.assertEqual(proof[field], value, field)
        self.assertEqual((proof['trained_models'], proof['optimizer_updates'], proof['evaluated_models'],
                          proof['evaluation_forwards'], proof['remote_weight_files']), (20, 1920, 24, 576, 20))
        self.assertEqual(proof['schema'], A.SCHEMA)
        self.assertEqual(proof['worker_id'], 1)
        self.assertEqual(proof['run_id'], A.RUN_IDS[1])
        self.assertEqual(proof['execution_config_sha256'], A.CONFIG_SHA[1])
        self.assertEqual(proof['bundle_sha256'], A.BUNDLE_SHA)
        self.assertEqual(proof['backup_manifest'], frec(dirs[1] / 'backup_manifest.json'))
        self.assertEqual(proof['scientific_batch_result'], frec(dirs[1] / 'scientific/batch_result.json'))
        self.assertEqual(proof['actual_local_weight_tensors_read'], 0)
        self.assertTrue(proof['weight_verification_boundary'].strip())
        self.assertIs(proof['peer_results_cross_checked'], True)
        self.assertEqual(proof['delivery_record_scope'], 'not_applicable_delivery_record_describes_another_export_index')
        self.assertEqual(proof['section_summary'], dict(total=74, passed=74, failed=0, not_verified=0))
        self.assertEqual(proof['verification_counts']['actual_input_batches_verified'], 20 * 96 + 2)
        self.assertEqual(proof['verification_counts']['evaluation_forwards_verified'], 576)
        self.assertEqual(proof['verification_counts']['design_seed_rule_worlds_verified'], 4)
        before = output.read_bytes()
        self.assertEqual(A.main(argv), 2)  # refuses to overwrite
        self.assertEqual(output.read_bytes(), before)
        inside = dirs[1] / 'proof.json'
        self.assertEqual(A.main(argv[:-4] + ['--output', str(inside)]), 2)  # never writes into the delivery
        self.assertFalse(inside.exists())
        nowhere = dirs[1].parent / 'missing_dir' / 'proof.json'
        self.assertEqual(A.main(argv[:-4] + ['--output', str(nowhere)]), 2)  # output directory must exist
        self.assertFalse(nowhere.parent.exists())
        self.assertEqual([m for m in A.FORBIDDEN_MODULES if m in sys.modules], [])
        without_peer = self.audit(dirs, export, peer=False)
        self.assertTrue(without_peer['audit_passed'], without_peer['failures'])
        self.assertIs(without_peer['peer_results_cross_checked'], False)

    def test_worker2_full_delivery_passes(self):
        delivery = Delivery(self.top / 'valid_worker2', full=(2,)).build()
        proof = self.audit(delivery.dirs, delivery.export_path, worker=2)
        self.assertTrue(proof['audit_passed'], proof['failures'])
        self.assertEqual(proof['run_id'], A.RUN_IDS[2])
        self.assertEqual(sorted(proof['worlds']), ['world_05', 'world_06', 'world_07', 'world_08'])

    # ----------------------------------------------------- recorded-evidence faults
    def test_recorded_actual_input_fingerprint_mismatch_fails(self):
        def bad_forward(audit, worker, key, policy):
            if key == 'world_02' and policy == 'R':
                audit['events'][1 + 9 * 40 + 2]['actual_batch_hashes']['target_hash'] = '0' * 64
        delivery = Delivery(self.top / 'bad_forward', hooks={'ledger': bad_forward}).build()
        proof = self.audit(delivery.dirs, delivery.export_path)
        self.assertFailed(proof, 'Actual model input fingerprints differ from independent recomputation at step 40',
                          'all_actual_input_batches_verified')

    def test_preflight_intended_batch_and_evaluation_context_drift_fail(self):
        def preflight(record, worker, key):
            if key == 'world_03':
                record['intended_batches']['L'][5]['context_hash'] = '1' * 64

        def eval_events(events, worker, key, model):
            if key == 'world_01' and model == 'F':
                events[7]['context_hash'] = '2' * 64
        delivery = Delivery(self.top / 'bad_inputs', hooks={'preflight': preflight, 'eval_events': eval_events}).build()
        proof = self.audit(delivery.dirs, delivery.export_path)
        self.assertFailed(proof, 'world_03/preflight: Preflight intended input batches differ from independent recomputation',
                          'all_actual_input_batches_verified')
        self.assertFailed(proof, 'world_01/evaluate_F: Forward 7 actual input fingerprints differ from independent '
                          'recomputation', 'completed_worker')

    def test_broken_state_chain_reload_mismatch_and_short_training_fail(self):
        def ledger(audit, worker, key, policy):
            if key == 'world_01' and policy == 'Z':
                audit['events'][1 + 9 * 10 + 8]['state_before'] = 'f' * 64
            if key == 'world_04' and policy == 'L':  # one optimizer update missing
                del audit['events'][-9:]
                for counter in A.LEDGER_COUNTERS:
                    audit[counter] = 95

        def wrong_reload(manifest, worker, key, model):
            if key == 'world_03' and model == 'Z_complement':
                name = sorted(manifest['tensors'])[0]
                manifest['tensors'][name]['sha256'] = 'e' * 64
                manifest['sha256'] = digest(manifest['tensors'])
        delivery = Delivery(self.top / 'bad_chain', hooks={'ledger': ledger, 'eval_model_state': wrong_reload}).build()
        proof = self.audit(delivery.dirs, delivery.export_path)
        self.assertFailed(proof, 'Committed state chain broken at step 10', 'all_serialization_reload_chains_verified',
                          'completed_worker')
        self.assertFailed(proof, 'world_03/evaluate_Z_complement')
        self.assertFailed(proof, 'Ledger counter drawn_batches differs: world_04/L')

    def test_scored_worker_batch_or_completion_fails(self):
        def scored(batch, worker):
            batch['effect_metrics_computed'] = True
        delivery = Delivery(self.top / 'scored', hooks={'batch': scored}).build()
        proof = self.audit(delivery.dirs, delivery.export_path)
        self.assertFailed(proof, 'Unscored worker batch differs: effect_metrics_computed', 'completed_worker')
        dirs, export = self.copy()
        for name in ('completion.json', 'result.json'):
            self.edit_json(dirs[1] / 'scientific/world_02' / name, lambda c: c.update(scaled_mae={'Z': 0.5}))
        reseal(dirs, 1, export)
        self.assertFailed(self.audit(dirs, export), "Record fields differ (completion world_02): extra ['scaled_mae']",
                          'completed_worker')

    def test_weight_equal_to_frozen_base_fails(self):
        def base_weight(weight, worker, key, policy):
            if key == 'world_03' and policy == 'C':
                weight['sha256'] = A.BASE_WEIGHT_SHA
        delivery = Delivery(self.top / 'base_weight', hooks={'weight': base_weight}).build()
        proof = self.audit(delivery.dirs, delivery.export_path)
        self.assertFailed(proof, 'Trained weight file equals the frozen base model file')
        self.assertFailed(proof, 'Remote weight record differs or equals the frozen base',
                          'remote_weight_current_inventory_verified')

    # ------------------------------------------------------------ delivery faults
    def test_tampered_or_missing_local_payload_fails(self):
        dirs, export = self.copy()
        (dirs[1] / '04_pip_check.log').rename(dirs[1].parent / 'moved_out.log')
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Non-weight payloads missing locally: 04_pip_check.log', 'completed_worker')
        dirs, export = self.copy()
        target = dirs[1] / 'scientific/world_02/evaluation/F/prediction_audit.json'
        target.write_bytes(target.read_bytes() + b' ')
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Local payload bytes/SHA-256 differ from backup manifest', 'completed_worker')

    def test_backup_readback_flag_and_unstable_copy_fail(self):
        dirs, export = self.copy()
        self.edit_json(dirs[1] / 'backup_manifest.json', lambda m: m.update(final_full_readback_passed=False))
        write_export(dirs, export)
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'final_full_readback_passed', 'completed_worker', 'remote_weight_current_inventory_verified')
        dirs, export = self.copy()
        self.edit_json(dirs[1] / 'backup_manifest.json',
                       lambda m: m['files']['real_exposure_progress.json'].update(source_stable_during_copy=False))
        write_export(dirs, export)
        self.assertFailed(self.audit(dirs, export), 'Source not stable during copy: real_exposure_progress.json')
        dirs, export = self.copy()
        self.edit_json(dirs[1] / 'backup_manifest.json', lambda m: m['actual_scientific_counts']['world_02']['R'].update(
            verified_optimizer_updates=95))
        write_export(dirs, export)
        self.assertFailed(self.audit(dirs, export), 'Backup per-policy update counts differ from 96', 'completed_worker')

    def test_current_drive_weight_size_mismatch_fails(self):
        dirs, export = self.copy()
        rel = A.weight_path('world_04', 'Z')
        value = rjson(export)
        entry = value['workers']['worker1']
        entry['current_inventory'][rel] -= 1
        entry['weights'][rel]['current_bytes'] -= 1
        export.write_text(json.dumps(value))
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Current Drive inventory sizes differ', 'remote_weight_current_inventory_verified')

    def test_disallowed_or_mixed_gpu_and_old_driver_fail(self):
        dirs, export = self.copy()
        path = dirs[1] / 'scientific/world_01/evaluation/R/result.json'
        self.edit_json(path, lambda r: (r['platform'].update(cuda_device_name='NVIDIA H100 80GB HBM3'),
                                        r['historical_environment_contract'].update(cuda_device_name='NVIDIA H100 80GB HBM3',
                                                                                    batch_gpu_name='NVIDIA H100 80GB HBM3')))
        reseal(dirs, 1, export)
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Recorded platform/GPU differs: evaluate R')
        self.assertFailed(proof, 'Observed GPU records are not one allowed A100 model')
        dirs, export = self.copy()
        path = dirs[1] / 'scientific/world_02/arms/L/result.json'
        other = 'NVIDIA A100-SXM4-80GB'  # allowed model, but not the one this worker's gates bound
        self.edit_json(path, lambda r: (r['platform'].update(cuda_device_name=other),
                                        r['historical_environment_contract'].update(cuda_device_name=other,
                                                                                    batch_gpu_name=other)))
        reseal(dirs, 1, export)
        self.assertFailed(self.audit(dirs, export), 'Observed GPU records are not one allowed A100 model')
        delivery = Delivery(self.top / 'old_driver', driver='575.57.08').build()
        proof = self.audit(delivery.dirs, delivery.export_path)
        self.assertFailed(proof, 'nvidia-smi GPU/driver outside the block-1 contract')
        self.assertFailed(proof, 'Engineering gate driver/probe differs')

    def test_process_command_or_stage_log_differs_fails(self):
        dirs, export = self.copy()
        self.edit_json(dirs[1] / '06_cuda_environment_check_process.json',
                       lambda r: r['command'].__setitem__(2, r['command'][2] + '\nprint(1)'))
        reseal(dirs, 1, export)
        self.assertFailed(self.audit(dirs, export), 'Supervised command differs from the frozen notebook: 06_cuda_environment_check',
                          'completed_worker')
        dirs, export = self.copy()
        log = dirs[1] / 'world_03_world_03_train_Z.log'
        log.write_text(log.read_text() + 'Traceback: artificial failure\n')
        reseal(dirs, 1, export)
        self.assertFailed(self.audit(dirs, export), 'world_03_world_03_train_Z')

    def test_package_receipt_bundle_mismatch_fails(self):
        dirs, export = self.copy()
        self.edit_json(dirs[1] / 'package_receipt.json', lambda r: r['zip'].update(sha256='a' * 64))
        reseal(dirs, 1, export)
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Package receipt differs from the frozen release')

    def test_unexpected_payload_wrong_worker_and_cli_failure_exit(self):
        dirs, export = self.copy()
        (dirs[1] / 'scientific/world_01/scores.csv').write_text('artificial\n')
        reseal(dirs, 1, export)
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Backup payload roster differs (unexpected: scientific/world_01/scores.csv', 'completed_worker')
        output = dirs[1].parent / 'failed_proof.json'
        self.assertEqual(A.main(['--worker', '1', '--results', str(dirs[1]), '--export-index', str(export),
                                 '--output', str(output)]), 1)  # written, but failed
        self.assertIs(rjson(output)['audit_passed'], False)
        dirs, export = self.copy()
        proof = A.run_audit(2, dirs[1], export, dirs[2])
        self.assertFailed(proof, 'Backup run/worker identity differs', 'completed_worker')


if __name__ == '__main__':
    unittest.main()
