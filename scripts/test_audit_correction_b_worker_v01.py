"""Synthetic fixtures for scripts/audit_correction_b_worker_v01.py.

The fixtures are ARTIFICIAL.  They read the real frozen B release, configs and
prepared inputs of this project (read-only) and fabricate a self-consistent
worker delivery (process records, ledgers, state manifests, binding proofs,
backup manifest, export index) inside a temporary directory.  They contain no
trained weights and no real predictions and must never be used as evidence.
Run from the project root:  python3 -B -m unittest discover -s scripts -p test_audit_correction_b_worker_v01.py -v
"""
from collections import Counter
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
import audit_correction_b_worker_v01 as A  # noqa: E402

ROOT = A.ROOT
# Frozen 170-tensor base manifest (aggregate == A.BASE_SHA) from the audited A2 delivery; read-only.
BASE_MANIFEST = ROOT / 'evidence/colab_correction_a2_completed_v01/engineering_gate/base_initial_state.json'
SRC = A.SOURCE_TRAINING_SEED
QUANTILES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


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


def frozen_expectations(dataset_dir):
    d = ROOT / dataset_dir
    with np.load(d / 'evaluation.npz') as z:
        ev = {k: z[k].copy() for k in z.files}
    with np.load(d / 'assignments.npz') as z:
        masks = {k: z[k].copy() for k in z.files}
    with np.load(d / 'C/train.npz') as z:
        control = z['fragments'].copy()
    out = dict(batches={}, reports={}, meta={})
    for p in A.POLICIES:
        with np.load(d / p / 'train.npz') as z:
            x = z['fragments'].copy()
        meta = rjson(d / p / 'schedule.json')
        out['batches'][p] = batches(x, [b['fragment_ids'] for b in meta['batches']])
        exposed = int(masks[p].sum())
        out['reports'][p] = dict(policy_exposed_units=exposed, exact_intended_horizon_hits=exposed,
                                 replaced_label_positions=exposed * 16, actual_changed_scalars=int(np.count_nonzero(x != control)),
                                 training_file=frec(d / p / 'train.npz'), schedule_file=frec(d / p / 'schedule.json'))
        out['meta'][p] = meta
    contexts = np.concatenate([ev['pre_context'], ev['post_context'], ev['repeat_context']])
    out['eval_hashes'] = [fhash(contexts[i:i + 8]) for i in range(0, 192, 8)]
    return out


_EXPECTATIONS = {}


def expectations(dataset_dir):
    if dataset_dir not in _EXPECTATIONS:
        _EXPECTATIONS[dataset_dir] = frozen_expectations(dataset_dir)
    return _EXPECTATIONS[dataset_dir]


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
    index = dict(schema='correction_b_nonweight_export_v01', created_utc='20261106T130000Z', read_only_on_run_folders=True,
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
    """Artificial completed deliveries: `full` workers get all 908 payloads, others a light peer proof set."""

    def __init__(self, base, full=(1,), hooks=None):
        self.base = Path(base)
        self.full = set(full)
        self.hooks = hooks or {}
        self.manifest = rjson(ROOT / A.BUNDLE_MANIFEST)
        self.bundle = self.manifest['bundle']['sha256']
        self.configs = {w: rjson(ROOT / A.CONFIGS[w]) for w in (1, 2)}
        self.base_state = rjson(BASE_MANIFEST)
        self.dirs = {w: self.base / f'worker{w}' for w in (1, 2)}
        self.export_path = self.base / 'export_index.json'
        self.clocks = {1: Clock(datetime(2026, 11, 6, 8, 46, 17, tzinfo=timezone.utc)),
                       2: Clock(datetime(2026, 11, 6, 8, 46, 7, tzinfo=timezone.utc))}
        self.weights = {1: {}, 2: {}}
        self.gate_results = {}
        self.bindings = {}

    def hook(self, name, value, **context):
        function = self.hooks.get(name)
        if function is not None:
            function(value, **context)
        return value

    def build(self):
        for w in (1, 2):
            self.dirs[w].mkdir(parents=True)
            self.setup_and_gate(w)
        self.handshake()
        for w in (1, 2):
            if w in self.full:
                self.science(w)
            else:
                (self.dirs[w] / 'scientific').mkdir()
                shutil.copyfile(self.dirs[w] / 'parallel_pair_binding.json', self.dirs[w] / 'scientific/parallel_pair_binding.json')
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
                    startup=src + '/evidence/controlled_startup/' + run + '_b8_gate', config=src + '/' + A.CONFIGS[w])

    def process(self, w, label, start, end, timeout, command, scientific, log=None):
        record = dict(label=label, command=command, timeout_seconds=timeout, status='process_completed', started_utc=start,
                      scientific_C_E_experiment=scientific, pid=4242, elapsed_seconds=0.5, returncode=0,
                      independent_deadline_fired=False, finished_utc=end)
        if scientific:
            record.update(effective_timeout_seconds=timeout, batch_absolute_deadline_monotonic=98765.25)
        dump(self.dirs[w] / (label + '_process.json'), record)
        (self.dirs[w] / (label + '.log')).write_text(log if log is not None else 'artificial fixture log\n')

    def runtime(self):
        return dict(versions=dict(A.REQUIRED_PACKAGES),
                    cuda_device_probe=dict(driver_versions=[A.DRIVER], arithmetic_probe_passed=True, probe_scope='fixture'),
                    platform=dict(python='3.12.11', platform='Linux-artificial', cuda_device_name=A.GPU, capability=[8, 0],
                                  compiled_cuda='13.2', system='Linux', machine='x86_64'),
                    precision=dict(A.PRECISION), historical_environment_contract=dict(A.HISTORICAL_CONTRACT))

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
            event('update_completed', optimizer_step=i + 1, schedule_index=i, fragment_ids=b['fragment_ids'], state_before=chain,
                  state_after=after, changed_state_tensor_count=146, all_state_finite=True, changed_parameter_tensor_count=146,
                  gradient_evidence=gradient, elapsed_seconds_including_audit=0.1, current_cuda_allocated_bytes=1,
                  current_cuda_reserved_bytes=1, peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=1)
            chain = after
        counters = {k: steps for k in ('drawn_batches', 'training_steps_entered', 'forward_attempted', 'backward_completed',
                                       'raw_optimizer_step_attempted', 'raw_optimizer_step_returned', 'update_completed')}
        return dict(status='passed', created_utc=created, metadata=metadata, intended_batches=expected, events=events,
                    **counters, actual_consumed_training_examples=steps * 8, resume_supported=False,
                    scientific_effect_experiment=scientific, updated_utc=clock(), elapsed_seconds_including_audit=1.0)

    def gate_result(self, w, created, finished, clone_sha, data_sha):
        cfg = self.configs[w]
        return dict(status='passed', created_utc=created,
                    purpose='Engineering-only CUDA training startup; independent synthetic background data', device='cuda',
                    dtype='float32', finetune_mode='full', planned_steps=2, batch_size=8, gradient_accumulation_steps=1,
                    context_length=128, prediction_length=16, model=A.MODEL_ID, revision=A.REVISION,
                    training_data_source='artificial', study_dataset_opened=False, evaluation_data_opened=False,
                    scientific_C_E_experiment=False, model_predictions_saved=False, effect_metrics_computed=False,
                    resume_supported=False, hard_timeout_requirement='artificial', actual_verified_optimizer_updates=2,
                    actual_consumed_training_examples=16, versions=dict(A.GATE_VERSIONS),
                    cuda_device_probe=dict(driver_versions=[A.DRIVER], arithmetic_probe_passed=True, probe_scope='fixture'),
                    platform=dict(python='3.12.11', platform='Linux-artificial', cuda_available=True, compiled_cuda='13.2',
                                  torch_runtime_version='2.15.0+cu132', visible_gpu_count=1, cuda_device_name=A.GPU,
                                  cuda_capability=[8, 0]),
                    script_hashes={n: self.manifest['source_files']['scripts/' + n]['sha256'] for n in A.GATE_SCRIPTS},
                    cuda_execution_settings=dict(A.CUDA_SETTINGS),
                    artifact_hashes={n: v['sha256'] for n, v in cfg['model']['artifacts'].items()},
                    engineering_data_sha256=data_sha, base_initial_state_sha256=A.BASE_SHA, parameter_count=A.PARAMETERS,
                    trainable_parameter_count=A.PARAMETERS, clone_initial_equals_base=True,
                    training_elapsed_seconds_including_audit=1.0, base_final_state_sha256=A.BASE_SHA,
                    base_all_state_unchanged=True, clone_final_state_sha256=clone_sha, clone_parameters_changed=True,
                    actual_forward_calls=2, final_cuda_allocated_bytes=1, final_cuda_reserved_bytes=1,
                    peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=1, timing_caveat='artificial',
                    elapsed_seconds_including_loading_and_audit=2.0, finished_utc=finished)

    # ------------------------------------------------------------------- stages
    def setup_and_gate(self, w):
        d, clock, p, cfg = self.dirs[w], self.clocks[w], self.paths(w), self.configs[w]
        gate = d / 'engineering_gate'
        gate.mkdir()
        fragments = np.random.default_rng(73190421).normal(20, 1, (8, 144)).astype(np.float32)
        np.savez(gate / 'engineering_background.npz', fragments=fragments)
        expected = batches(fragments, [list(range(8))] * 2)
        if w in self.full:
            dump(d / 'package_receipt.json', {'zip': self.manifest['bundle'], 'source_files': self.manifest['source_files'],
                 'run_id': p['run'], 'scope': 'artificial', 'scientific_C_E_experiment': False, 'cuda_execution_verified': False})
            spec = cfg['admission']
            dump(d / 'B_admission_binding.json', dict(path=spec['path'], record=frec(ROOT / spec['path']),
                 copied_audit_files=rjson(ROOT / spec['path'])['files'], verified=True, scope=A.ADMISSION_SCOPE))
            dump(d / 'preinstall_environment.json', dict(python='3.13 artificial', platform='Linux', machine='x86_64',
                 python_implementation='CPython', training_python_expected='3.12.11', host_python_is_not_training_python=True,
                 cuda_runtime_executed=False, training_started=False, nvidia_smi=f'{A.GPU}, {A.DRIVER}, 8.0\n',
                 nvidia_smi_stderr='', status='passed_static_gate', gpu=A.GPU, driver=A.DRIVER, compute_capability='8.0',
                 historical_driver=A.DRIVER, driver_differs_from_historical=False,
                 runtime_compatibility_gate_still_required=True, exact_bitwise_reproducibility_claimed=False))
            interpreter = dict(implementation='CPython', version=[3, 12, 11])
            dump(d / 'training_python.json', dict(host_python='artificial', managed_python_request='cpython-3.12.11-linux-x86_64-gnu',
                 base_interpreter=dict(interpreter, prefix=p['work'] + '/managed_python'),
                 venv_interpreter=dict(interpreter, prefix=p['work'] + '/venv'), training_started=False))
            dump(d / 'torch_install_report.json', dict(version='1', install=[dict(metadata=dict(name='torch', version='2.15.0+cu132'),
                 download_info=dict(url='artificial', archive_info=dict(hashes=dict(sha256=A.TORCH_WHEEL_SHA))))]))
            dump(d / 'packages_install_report.json', dict(version='1', install=[
                dict(metadata=dict(name=pin.split('==')[0].replace('huggingface-hub', 'huggingface_hub'), version=pin.split('==')[1]))
                for pin in A.INSTALL_PACKAGES]))
            (d / 'torch_constraint.txt').write_text(A.TORCH_PIN + '\n')
            freeze = '\n'.join(sorted([A.TORCH_PIN, 'huggingface_hub==2.4.0'] + [x for x in A.INSTALL_PACKAGES if 'hub' not in x])) + '\n'
            cuda_log = json.dumps(dict(versions=A.GATE_VERSIONS, cuda_build='13.2', device=A.GPU, capability=[8, 0],
                                       arch_list=['sm_80'], fp32_matmul_finite=True, training_started=False), indent=2) + '\n'
            download_log = 'Warning: artificial\n' + json.dumps(dict(model=A.MODEL_ID, revision=A.REVISION, files={
                n: {'bytes': v['bytes'], 'sha256': v['sha256']} for n, v in cfg['model']['artifacts'].items()},
                training_started=False), indent=2) + '\n'
            py, ev = p['py'], p['evidence']
            setup = [('00a_bootstrap_uv', 300, ['/usr/bin/python3', '-I', '-c', 'artificial', p['work'] + '/bootstrap_tools'], None),
                     ('00b_install_python312', 600, [p['work'] + '/bootstrap_tools/uv', 'python', 'install'], None),
                     ('01_create_venv', 180, ['/usr/bin/python3', '-I', '-c', 'artificial'], None),
                     ('02_install_torch', 1800, [py, '-m', 'pip', '--isolated', 'install', '--only-binary=:all:', '--index-url',
                      'https://download.pytorch.org/whl/cu132', '--report', ev + '/torch_install_report.json', A.TORCH_PIN], None),
                     ('03_install_packages', 1800, [py, '-m', 'pip', '--isolated', 'install', '--only-binary=:all:', '--index-url',
                      'https://pypi.org/simple', '--constraint', ev + '/torch_constraint.txt', '--report',
                      ev + '/packages_install_report.json'] + A.INSTALL_PACKAGES, None),
                     ('04_pip_check', 120, [py, '-m', 'pip', 'check'], 'No broken requirements found.\n'),
                     ('05_pip_freeze', 120, [py, '-m', 'pip', 'freeze', '--all'], freeze),
                     ('06_cuda_environment_check', 120, [py, '-c', "from controlled_training_cuda_runtime import verify_source_pins\n"
                      "assert torch.version.cuda == '13.2' and torch.cuda.is_available()"], cuda_log),
                     ('07_download_pinned_model', 900, [py, '-c', f"revision = '{A.REVISION}'\n'model.safetensors': "
                      f"({A.WEIGHT_BYTES}, '{A.BASE_WEIGHT_SHA}')"], download_log)]
            for label, timeout, command, log in setup:
                self.process(w, label, clock(), clock(), timeout, command, False, log)
        start = clock()
        created = clock()
        clone = self.clone_state(f'gate/{w}')
        audit = self.ledger(clock, expected, 2, None, dict(base_initial_state_sha256=A.BASE_SHA, seed=73190421,
                            model_revision=A.REVISION, purpose='Engineering-only CUDA training startup; independent synthetic background data'),
                            False, f'gate/{w}', clone['sha256'])
        dump(gate / 'audit.json', audit)
        dump(gate / 'intended_schedule.json', dict(seed=73190421, batches=expected, scope='artificial'))
        dump(gate / 'base_initial_state.json', self.base_state)
        dump(gate / 'base_final_state.json', self.base_state)
        dump(gate / 'clone_final_state.json', clone)
        result = self.gate_result(w, created, clock(), clone['sha256'], frec(gate / 'engineering_background.npz')['sha256'])
        dump(gate / 'result.json', result)
        dump(d / 'engineering_gate_summary.json', result)
        self.gate_results[w] = result
        if w in self.full:
            self.process(w, '08_engineering_b8_gate', start, clock(), 300, [p['py'], p['src'] + '/scripts/smoke_controlled_training_cuda.py',
                         '--device', 'cuda', '--steps', '2', '--batch-size', '8', '--output', p['startup']], False)
        else:
            shutil.rmtree(gate)

    def handshake(self):
        pair = dict(experiment_id='correction_b_v01', design_sha256=A.DESIGN_SHA, bundle_sha256=self.bundle, gpu_name=A.GPU,
                    driver_version=A.DRIVER, workers=[dict(worker_id=i, run_id=A.RUN_IDS[i], config_sha256=A.CONFIG_SHA[i]) for i in (1, 2)])
        pair_id = sha(json.dumps(pair, sort_keys=True, separators=(',', ':')).encode())

        def contract(i):
            return dict(experiment_id='correction_b_v01', worker_id=i, repeat_id=f'R{i}', own_run_id=A.RUN_IDS[i],
                        own_config_sha256=A.CONFIG_SHA[i], peer_config_sha256=A.CONFIG_SHA[3 - i], design_sha256=A.DESIGN_SHA,
                        bundle_sha256=self.bundle, gpu_name=A.GPU, driver_version=A.DRIVER)
        for i in (1, 2):
            d = self.dirs[i]
            dump(d / 'parallel_readiness.json', dict(contract(i), status='ready_after_fresh_engineering_gate', created_utc=self.clocks[i](),
                 engineering_gate_record=frec(d / 'engineering_gate_summary.json'), world_order=self.configs[i]['world_order']))
        for i in (1, 2):
            shutil.copyfile(self.dirs[3 - i] / 'parallel_readiness.json', self.dirs[i] / 'parallel_peer_readiness.json')
        commons = {}
        for i in (1, 2):
            d = self.dirs[i]
            commons[i] = dict(contract(i), peer_worker_id=3 - i, peer_run_id=A.RUN_IDS[3 - i], pair_identity=pair, pair_id=pair_id,
                              own_readiness_record=frec(d / 'parallel_readiness.json'),
                              peer_readiness_record=frec(d / 'parallel_peer_readiness.json'))
            dump(d / 'parallel_binding_proposal.json', dict(commons[i], status='proposed_parallel_binding', created_utc=self.clocks[i]()))
        for i in (1, 2):
            shutil.copyfile(self.dirs[3 - i] / 'parallel_binding_proposal.json', self.dirs[i] / 'parallel_peer_proposal.json')
        for i in (1, 2):
            d = self.dirs[i]
            binding = dict(commons[i], status='passed_mutual_parallel_binding', created_utc=self.clocks[i](),
                           own_proposal_record=frec(d / 'parallel_binding_proposal.json'),
                           peer_proposal_record=frec(d / 'parallel_peer_proposal.json'),
                           physical_gpu_identity_controlled=False, drive_transaction_lock_claimed=False)
            self.hook('binding', binding, worker=i)
            dump(d / 'parallel_pair_binding.json', binding)
            self.bindings[i] = binding
        self.pair_id = pair_id

    def identity(self, w, row):
        cfg = self.configs[w]
        return dict(config_sha256=A.CONFIG_SHA[w], execution_config_sha256=A.CONFIG_SHA[w],
                    runner_sha256=self.manifest['source_files'][A.RUNNER]['sha256'], design_sha256=A.DESIGN_SHA,
                    source_design_sha256=A.SOURCE_DESIGN_SHA, data_manifest_sha256=A.DATA_SHA, base_world='base_02',
                    group_level=row['group_level'], part_id=w, worker_id=w, seed_id=row['seed_id'], world_key=row['world_key'],
                    world_id=row['world_id'], source_world_key=row['source_world_key'], source_world_id=row['source_world_id'],
                    repeat_id=f'R{w}', new_generated_world=False, reused_source_inputs=True, data_seed=row['data_seed'],
                    cohort_role=A.COHORT_ROLE, independent_validation_design=False, development_only=True,
                    statistical_confirmation_claimed=False, base_revision=A.REVISION, experiment_id='correction_b_v01',
                    execution_id=cfg['execution_id'], training_seed=row['training_seed'], source_training_seed=SRC,
                    training_data_seed=SRC, training_rng_seed=row['training_seed'], data_sampler_seed=SRC,
                    admission_manifest_sha256=cfg['admission']['sha256'])

    def science(self, w):
        d, clock, p, cfg = self.dirs[w], self.clocks[w], self.paths(w), self.configs[w]
        sci = d / 'scientific'
        sci.mkdir()
        for original, copy in A.SCIENTIFIC_COPIES.items():
            shutil.copyfile(d / original, sci / copy)
        binding = self.bindings[w]
        runner, aggregator = p['src'] + '/' + A.RUNNER, p['src'] + '/' + A.AGGREGATOR
        gate_rel = 'evidence/controlled_startup/' + p['run'] + '_b8_gate/result.json'
        runtime = self.runtime()
        completions = []
        for position, key in enumerate(cfg['world_order'], 1):
            row = next(r for r in cfg['worlds'] if r['world_key'] == key)
            prefix, cell, out = f'world_{position:02d}_{key}', sci / key, p['sci'] + '/' + key
            inputs = expectations(row['dataset_dir'])
            identity = self.identity(w, row)
            common = [p['py'], runner, '--config', p['config'], '--world', key, '--output', out]
            start = clock()
            dump(cell / 'gate_receipt.json', dict(status='passed', result=self.gate_results[w], files={n: frec(d / 'engineering_gate' / n)
                 for n in ('result.json', 'audit.json', 'intended_schedule.json', 'engineering_background.npz')},
                 batch_run_id=p['run'], gate_result_relative_path=gate_rel))
            preflight = dict(status='passed', created_utc=clock(), **identity, batch_run_id=p['run'], batch_gpu_name=A.GPU,
                             gate_batch_run_id=p['run'] + '_b8_gate', gate_result_relative_path=gate_rel,
                             gate_receipt=frec(cell / 'gate_receipt.json'), admission_validated=True,
                             parallel_pair_binding=binding, parallel_pair_binding_file=frec(sci / 'parallel_pair_binding.json'),
                             package_receipt_file=frec(sci / 'package_receipt.json'), policies=inputs['reports'],
                             intended_batches=inputs['batches'], intended_evaluation_context_hashes=inputs['eval_hashes'],
                             evaluation_arrays_loaded=True, evaluation_load_scope='artificial', actual_training_updates=0,
                             model_predictions_generated=False, scientific_effects_computed=False, effect_metrics_computed=False)
            dump(cell / 'preflight.json', preflight)
            self.process(w, prefix + '_preflight', start, clock(), 60, common + ['--stage', 'preflight', '--gate-result',
                         p['startup'] + '/result.json'], True)
            finished = {}
            finished['F'] = self.evaluate(w, row, cell, prefix, 'F', self.base_state, None, identity, inputs, runtime, common)
            for policy in row['arm_order']:
                start = clock()
                arm = cell / 'arms' / policy
                created = clock()
                label = f'{w}/{key}/{policy}'
                clone = self.clone_state(label)
                expected = inputs['batches'][policy]
                event_identity = dict(arm=policy, world_id=row['world_id'], policy_id=policy, worker_id=w, seed_id=row['seed_id'],
                                      source_world_key=row['source_world_key'], diagnostic_cell_key=key, repeat_id=f'R{w}',
                                      source_world_id=row['source_world_id'], execution_config_sha256=A.CONFIG_SHA[w],
                                      source_training_seed=SRC, training_data_seed=SRC, training_rng_seed=row['training_seed'],
                                      data_sampler_seed=SRC)
                metadata = dict(event_identity, base_initial_state_sha256=A.BASE_SHA, seed=row['training_seed'], model_revision=A.REVISION)
                audit = self.ledger(clock, expected, 96, event_identity, metadata, True, label, clone['sha256'])
                self.hook('ledger', audit, worker=w, key=key, policy=policy)
                dump(arm / 'audit.json', audit, indent=None)
                dump(arm / 'intended_schedule.json', dict(arm=policy, world_id=row['world_id'], batches=expected), indent=None)
                dump(arm / 'base_initial_state.json', self.base_state)
                dump(arm / 'base_final_state.json', self.base_state)
                dump(arm / 'clone_final_state.json', clone)
                dump(arm / 'final_model/config.json', {'architectures': ['Chronos2Model'], 'artificial_fixture': True})
                weight = {'sha256': sha(f'weight/{label}'.encode()), 'bytes': A.WEIGHT_BYTES}
                self.weights[w][A.weight_path(key, policy)] = weight
                artifacts = {n: frec(arm / n) for n in ('audit.json', 'base_final_state.json', 'base_initial_state.json',
                                                         'clone_final_state.json', 'final_model/config.json', 'intended_schedule.json')}
                artifacts['final_model/model.safetensors'] = {'bytes': weight['bytes'], 'sha256': weight['sha256']}
                ids = [i for b in expected for i in b['fragment_ids']]
                counts = Counter(ids)
                canonical = sum(inputs['meta'][policy]['fragments'][i]['label_source'] == 'canonical_eval_pre' for i in ids)
                dose = dict(policy_id=policy, fragment_presentations=len(ids), unique_fragments=len(counts),
                            per_fragment_presentations={str(i): counts[i] for i in sorted(counts)},
                            label_scalar_presentations=len(ids) * 16, canonical_target_pre_window_presentations=canonical,
                            canonical_target_pre_label_presentations=canonical * 16, scope=A.DOSE_SCOPE)
                result = dict(status='passed', created_utc=created, arm=policy, policy_id=policy, **identity,
                              evaluation_arrays_loaded=False, effect_metrics_computed=False, actual_verified_optimizer_updates=96,
                              actual_forward_calls=96, actual_consumed_training_examples=768,
                              configuration=dict(cfg['training'], seed=row['training_seed'], data_seed=SRC), resume_supported=False,
                              optimizer_checkpoint_saved=False, hard_timeout_seconds=1200, **runtime,
                              base_initial_state_sha256=A.BASE_SHA, parameter_count=A.PARAMETERS,
                              trainable_parameter_count=A.PARAMETERS, training_elapsed_seconds_including_audit=200.0,
                              actual_dose=dose, base_final_state_sha256=A.BASE_SHA, base_all_state_unchanged=True,
                              clone_final_state_sha256=clone['sha256'], artifacts=artifacts, final_weights_serialization_verified=True,
                              peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=1, finished_utc=clock(), elapsed_seconds=210.0)
                self.hook('train_result', result, worker=w, key=key, policy=policy)
                dump(arm / 'result.json', result)
                self.process(w, prefix + '_train_' + policy, start, clock(), 1200, common + ['--stage', 'train', '--policy', policy], True)
                finished[policy] = self.evaluate(w, row, cell, prefix, policy, clone, arm / 'result.json', identity, inputs, runtime, common)
            evaluations = {m: rjson(cell / 'evaluation' / m / 'result.json') for m in A.MODELS}
            completion = dict(identity, status='passed', batch_run_id=p['run'], batch_gpu_name=A.GPU, independent_validation_design=False,
                development_only=True, statistical_confirmation_claimed=False, new_generated_world=False, reused_source_inputs=True,
                independent_base_worlds=1, new_independent_base_worlds=0, cell_not_independent_of_other_seeds_repeats_or_G=True,
                new_policy_count=8, evaluation_model_count=9, arm_order=row['arm_order'], training_seed=row['training_seed'],
                started_utc=preflight['created_utc'], finished_utc=finished[row['arm_order'][-1]],
                actual_optimizer_updates_per_policy={x: 96 for x in A.POLICIES}, actual_evaluation_forwards_per_model={m: 24 for m in A.MODELS},
                actual_canonical_windows_per_policy={x: 128 for x in A.POLICIES}, actual_canonical_labels_per_policy={x: 2048 for x in A.POLICIES},
                final_model_weights_saved=True, model_predictions_saved=True, effect_metrics_computed=False,
                comparison_metrics_computed=False, diagnostic_metrics_computed=False,
                scoring_deferred_until_both_workers_locally_validated=True, awaiting_peer_and_local_audit=True,
                parallel_pair_binding=binding, parallel_pair_binding_file=frec(sci / 'parallel_pair_binding.json'),
                package_receipt_file=frec(sci / 'package_receipt.json'),
                aggregator_sha256=self.manifest['source_files'][A.AGGREGATOR]['sha256'],
                prediction_provenance={m: dict(path=f'evaluation/{m}/predictions.npz', source='fresh_frozen_base_evaluation' if m == 'F'
                    else 'fresh_audited_policy_training_and_evaluation', **frec(cell / 'evaluation' / m / 'predictions.npz')) for m in A.MODELS},
                evaluation_model_state_sha256_per_model={m: evaluations[m]['evaluation_model_state_sha256'] for m in A.MODELS},
                runtime_environment_per_model={m: {k: evaluations[m][k] for k in ('versions', 'platform', 'precision',
                    'cuda_device_probe', 'historical_environment_contract')} for m in A.MODELS},
                arm_result_files={x: frec(cell / 'arms' / x / 'result.json') for x in A.POLICIES},
                evaluation_result_files={m: frec(cell / 'evaluation' / m / 'result.json') for m in A.MODELS})
            start = clock()
            dump(cell / 'completion.json', completion)
            self.process(w, prefix + '_completion', start, clock(), 300, [p['py'], aggregator, '--config', p['config'], '--results-dir',
                         p['sci'], '--world', key, '--output', out + '/completion.json'], True)
            completions.append(completion)
        start = clock()
        for completion in completions:
            dump(sci / completion['world_key'] / 'result.json', completion)
        batch = dict(status='passed', execution_id=cfg['execution_id'], experiment_id='correction_b_v01', worker_id=w, repeat_id=f'R{w}',
                     batch_run_id=p['run'], batch_gpu_name=A.GPU, created_utc=clock(), world_count=6, completed_worlds=6,
                     training_cells=6, new_policy_count=48, evaluation_model_count=54, actual_total_optimizer_updates=4608,
                     actual_total_evaluation_forwards=1296, actual_total_canonical_windows=6144, actual_total_canonical_labels=98304,
                     actual_total_fragment_presentations=36864, final_weight_files=48, weight_bytes=22846241664,
                     independent_base_worlds=1, new_independent_base_worlds=0, new_generated_world=False, reused_source_inputs=True,
                     independent_validation_design=False, development_only=True, statistical_confirmation_claimed=False,
                     world_order=cfg['world_order'], worlds=completions, parallel_pair_binding=binding,
                     parallel_pair_binding_file=frec(sci / 'parallel_pair_binding.json'), package_receipt_file=frec(sci / 'package_receipt.json'),
                     effect_metrics_computed=False, comparison_metrics_computed=False, diagnostic_metrics_computed=False,
                     all_worker_cells_validated_unscored=True, scoring_deferred_until_both_workers_locally_validated=True,
                     awaiting_peer_and_local_audit=True, final_correction_analysis=False, automatic_next_experiment=False,
                     execution_config_sha256=A.CONFIG_SHA[w], runner_sha256=self.manifest['source_files'][A.RUNNER]['sha256'],
                     aggregator_sha256=self.manifest['source_files'][A.AGGREGATOR]['sha256'], new_model_execution_by_aggregator=False)
        self.hook('batch', batch, worker=w)
        dump(sci / 'batch_result.json', batch)
        self.process(w, 'aggregate_all_six_worker_cells', start, clock(), 600, [p['py'], aggregator, '--config', p['config'],
                     '--results-dir', p['sci'], '--output', p['sci'] + '/batch_result.json'], True)
        dump(d / 'b_progress.json', dict(status='passed', run_id=p['run'], world_count=6, world_order=cfg['world_order'],
             completed_worlds=cfg['world_order'], resume_supported=False, execution_config_sha256=A.CONFIG_SHA[w],
             independent_validation_design=False, development_only=True, statistical_confirmation_claimed=False,
             batch_gpu_name=A.GPU, worker_id=w, repeat_id=f'R{w}', parallel_pair_id=self.pair_id, peer_run_id=A.RUN_IDS[3 - w],
             budget_semantics='artificial', current_world=cfg['world_order'][-1], current_stage='final_readback', elapsed_seconds=99.0))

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
            groups = list(range(8 * k, 8 * k + 8))
            events.append(dict(arm=model, policy_id=model, world_id=row['world_id'], worker_id=w, seed_id=row['seed_id'],
                               source_world_key=row['source_world_key'], diagnostic_cell_key=row['world_key'], repeat_id=f'R{w}',
                               source_world_id=row['source_world_id'], execution_config_sha256=A.CONFIG_SHA[w],
                               source_training_seed=SRC, training_data_seed=SRC, training_rng_seed=row['training_seed'],
                               data_sampler_seed=SRC, utc=clock(), input_start=8 * k, input_end_exclusive=8 * k + 8, device='cuda',
                               group_ids=groups, group_ids_dtype='int64', num_output_patches=1, context_hash=inputs['eval_hashes'][k],
                               group_ids_hash=fhash(np.asarray(groups, dtype=np.int64)),
                               future_covariates_hash=fhash(np.full((8, 16), np.nan, dtype=np.float32)), input_count=8))
        dump(directory / 'evaluation_state.json', dict(status='passed', policy_id=model, **identity, sha256=state['sha256'],
             state_unchanged=True, native_quantiles=QUANTILES, prediction_shape=[3, 64, 16], native_prediction_dtype='float32',
             forward_calls=24, independent_univariate_inputs=192, cross_learning=False))
        dump(directory / 'prediction_audit.json', dict(status='passed', policy_id=model, **identity, events=events, forward_calls=24,
             independent_inputs=192, cross_learning=False))
        result = dict(status='passed', created_utc=created, arm=model, policy_id=model, **identity, effect_metrics_computed=False,
                      model_predictions_saved=True, actual_forward_calls=24, independent_univariate_inputs=192,
                      model_origin='frozen_base' if model == 'F' else 'fresh_trained_policy',
                      training_result=None if model == 'F' else frec(training_path), hard_timeout_seconds=300, **runtime,
                      prediction_shape=[3, 64, 16], native_prediction_dtype='float32', evaluation_model_state_sha256=state['sha256'],
                      model_state_unchanged=True, peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=1,
                      artifacts={n: frec(directory / n) for n in sorted(A.EVAL_ARTIFACTS)}, finished_utc=clock(), elapsed_seconds=9.0)
        self.hook('eval_result', result, worker=w, key=row['world_key'], model=model)
        dump(directory / 'result.json', result)
        self.process(w, prefix + '_evaluate_' + model, start, clock(), 300, common + ['--stage', 'evaluate', '--policy', model], True)
        return result['finished_utc']

    def seal(self, w):
        d, cfg = self.dirs[w], self.configs[w]
        files = {}
        for path in sorted(d.rglob('*')):
            if path.is_file():
                payload = path.read_bytes()
                files[path.relative_to(d).as_posix()] = {'sha256': sha(payload), 'bytes': len(payload), 'source_stable_during_copy': True}
        for rel, item in self.weights[w].items():
            files[rel] = dict(item, source_stable_during_copy=True)
        keys = sorted(cfg['world_order'])
        manifest = dict(run_id=A.RUN_IDS[w], copied_utc=self.clocks[w](1.0), files=files, scientific_stage_attempted=True,
                        scientific_training_started=True,
                        actual_scientific_counts={k: {x: {'forward_attempted': 96, 'verified_optimizer_updates': 96} for x in A.POLICIES} for k in keys},
                        planned_world_count=6, planned_trained_models=48, completed_worlds=keys, world_full_readback_passed=keys,
                        scientific_result_passed=True, copy_readback_passed=True, execution_complete=True, worker_id=w,
                        diagnostic_metrics_computed=False, awaiting_peer_and_local_audit=True, final_full_readback_passed=True,
                        source_snapshot_scope='artificial', resume_supported=False)
        self.hook('backup', manifest, worker=w)
        (d / 'backup_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


@unittest.skipUnless(BASE_MANIFEST.is_file(), 'frozen base state manifest not available')
class AuditCorrectionBWorkerFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.top = Path(tempfile.mkdtemp(prefix='audit_b_fixture_')).resolve()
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

    def edit_json(self, path, change):
        value = rjson(path)
        change(value)
        dump(path, value)

    # ----------------------------------------------------------------- passes
    def test_valid_delivery_passes_contract_and_output_is_never_overwritten(self):
        dirs, export = self.copy()
        output = dirs[1].parent / 'proof_worker1.json'
        argv = ['--worker', '1', '--results', str(dirs[1]), '--export-index', str(export), '--output', str(output),
                '--peer-results', str(dirs[2])]
        self.assertEqual(A.main(argv), 0)
        proof = rjson(output)
        self.assertEqual(proof['failures'], [])
        contract = rjson(ROOT / A.CONTRACT)
        for field in contract['required_true_fields']:
            self.assertIs(proof[field], True, field)
        for field, value in contract['required_per_worker_counts'].items():
            self.assertEqual(proof[field], value, field)
        self.assertEqual(proof['schema'], contract['schema'])
        self.assertEqual(proof['worker_id'], 1)
        self.assertEqual(proof['run_id'], A.RUN_IDS[1])
        self.assertEqual(proof['execution_config_sha256'], A.CONFIG_SHA[1])
        self.assertEqual(proof['bundle_sha256'], self.valid.bundle)
        self.assertEqual(proof['backup_manifest'], frec(dirs[1] / 'backup_manifest.json'))
        self.assertEqual(proof['scientific_batch_result'], frec(dirs[1] / 'scientific/batch_result.json'))
        self.assertEqual(proof['actual_local_weight_tensors_read'], 0)
        self.assertTrue(proof['weight_verification_boundary'].strip())
        self.assertIs(proof['peer_results_cross_checked'], True)
        self.assertEqual(proof['verification_counts']['actual_input_batches_verified'], 48 * 96 + 2)
        self.assertEqual(proof['verification_counts']['evaluation_forwards_verified'], 1296)
        before = output.read_bytes()
        self.assertEqual(A.main(argv), 2)  # refuses to overwrite
        self.assertEqual(output.read_bytes(), before)
        inside = dirs[1] / 'proof.json'
        self.assertEqual(A.main(argv[:-4] + ['--output', str(inside)]), 2)  # never writes into the delivery
        self.assertFalse(inside.exists())
        loaded = [m for m in A.FORBIDDEN_MODULES if m in sys.modules]
        self.assertEqual(loaded, [])
        without_peer = self.audit(dirs, export, peer=False)
        self.assertTrue(without_peer['audit_passed'], without_peer['failures'])
        self.assertIs(without_peer['peer_results_cross_checked'], False)

    def test_worker2_reverse_world_order_and_sorted_backup_lists_pass(self):
        delivery = Delivery(self.top / 'valid_worker2', full=(2,)).build()
        proof = self.audit(delivery.dirs, delivery.export_path, worker=2)
        self.assertTrue(proof['audit_passed'], proof['failures'])
        self.assertIs(proof['backup_world_lists_in_configured_world_order'], False)
        self.assertEqual(proof['run_id'], A.RUN_IDS[2])

    # ----------------------------------------------------- recorded-evidence faults
    def test_recorded_actual_input_fingerprint_mismatch_fails(self):
        def bad_forward(audit, worker, key, policy):
            if key == 's02_G1_R1' and policy == 'P_B2':
                audit['events'][1 + 9 * 40 + 2]['actual_batch_hashes']['target_hash'] = '0' * 64
        delivery = Delivery(self.top / 'bad_forward', hooks={'ledger': bad_forward}).build()
        proof = self.audit(delivery.dirs, delivery.export_path)
        self.assertFailed(proof, 'Actual model input fingerprints differ from independent recomputation at step 40',
                          'all_actual_input_batches_verified')
        self.assertTrue(proof['all_serialization_reload_chains_verified'] is False)

    def test_broken_state_chain_and_reload_mismatch_fail(self):
        def broken_chain(audit, worker, key, policy):
            if key == 's01_G0_R1' and policy == 'P_A3':
                audit['events'][1 + 9 * 10 + 8]['state_before'] = 'f' * 64

        def wrong_reload(manifest, worker, key, model):
            if key == 's03_G1_R1' and model == 'P_A1':
                name = sorted(manifest['tensors'])[0]
                manifest['tensors'][name]['sha256'] = 'e' * 64
                manifest['sha256'] = digest(manifest['tensors'])
        delivery = Delivery(self.top / 'bad_chain', hooks={'ledger': broken_chain, 'eval_model_state': wrong_reload}).build()
        proof = self.audit(delivery.dirs, delivery.export_path)
        self.assertFailed(proof, 'Committed state chain broken at step 10', 'all_serialization_reload_chains_verified')
        self.assertFailed(proof, 's03_G1_R1/evaluate_P_A1')

    def test_scored_or_unfinished_worker_batch_fails(self):
        def scored(batch, worker):
            batch['diagnostic_metrics_computed'] = True
        delivery = Delivery(self.top / 'scored', hooks={'batch': scored}).build()
        proof = self.audit(delivery.dirs, delivery.export_path)
        self.assertFailed(proof, 'Unscored worker batch differs: diagnostic_metrics_computed', 'completed_worker')

    # ------------------------------------------------------------ delivery faults
    def test_tampered_or_missing_local_payload_fails(self):
        dirs, export = self.copy()
        target = dirs[1] / 'scientific/s02_G0_R1/evaluation/F/prediction_audit.json'
        target.write_bytes(target.read_bytes() + b' ')
        (dirs[1] / '04_pip_check.log').rename(dirs[1].parent / 'moved_out.log')
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Non-weight payloads missing locally: 04_pip_check.log', 'completed_worker')
        dirs, export = self.copy()
        target = dirs[1] / 'scientific/s02_G0_R1/evaluation/F/prediction_audit.json'
        target.write_bytes(target.read_bytes() + b' ')
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Local payload bytes/SHA-256 differ from backup manifest')

    def test_backup_readback_flag_and_unstable_copy_fail(self):
        dirs, export = self.copy()
        self.edit_json(dirs[1] / 'backup_manifest.json', lambda m: m.update(final_full_readback_passed=False))
        write_export(dirs, export)
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'final_full_readback_passed', 'completed_worker', 'remote_weight_current_inventory_verified')
        dirs, export = self.copy()
        self.edit_json(dirs[1] / 'backup_manifest.json',
                       lambda m: m['files']['b_progress.json'].update(source_stable_during_copy=False))
        write_export(dirs, export)
        self.assertFailed(self.audit(dirs, export), 'Source not stable during copy: b_progress.json')

    def test_current_drive_weight_size_or_missing_weight_fails(self):
        dirs, export = self.copy()
        rel = A.weight_path('s03_G0_R1', 'P_B0')

        def shrink(index):
            entry = index['workers']['worker1']
            entry['current_inventory'][rel] -= 1
            entry['weights'][rel]['current_bytes'] -= 1
        value = rjson(export)
        shrink(value)
        export.write_text(json.dumps(value))
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Current Drive inventory sizes differ', 'remote_weight_current_inventory_verified')
        self.assertEqual(proof['actual_local_weight_tensors_read'], 0)

    def test_wrong_gpu_record_in_one_evaluation_fails(self):
        dirs, export = self.copy()
        path = dirs[1] / 'scientific/s01_G1_R1/evaluation/P_B1/result.json'
        self.edit_json(path, lambda r: r['platform'].update(cuda_device_name='NVIDIA A100-SXM4-40GB'))
        reseal(dirs, 1, export)
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Recorded platform/GPU differs: evaluate P_B1')
        self.assertFailed(proof, 'Observed GPU/driver records are not exclusively')

    def test_nonreciprocal_peer_binding_fails(self):
        dirs, export = self.copy()
        for name in ('parallel_pair_binding.json', 'scientific/parallel_pair_binding.json'):
            self.edit_json(dirs[2] / name, lambda b: b.update(peer_run_id='correction_b_v01_worker1_20261106T000000_000000Z'))
        reseal(dirs, 2, export)
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Peer binding is not reciprocal: peer_run_id')

    def test_package_receipt_bundle_mismatch_fails(self):
        dirs, export = self.copy()
        for name in ('package_receipt.json', 'scientific/package_receipt.json'):
            self.edit_json(dirs[1] / name, lambda r: r['zip'].update(sha256='a' * 64))
        reseal(dirs, 1, export)
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Package receipt differs from the frozen release')

    def test_unexpected_payload_and_wrong_worker_fail(self):
        dirs, export = self.copy()
        (dirs[1] / 'scientific/s01_G0_R1/diagnostics.csv').write_text('artificial\n')
        reseal(dirs, 1, export)
        proof = self.audit(dirs, export)
        self.assertFailed(proof, 'Backup payload roster differs (unexpected: scientific/s01_G0_R1/diagnostics.csv', 'completed_worker')
        dirs, export = self.copy()
        proof = A.run_audit(2, dirs[1], export, dirs[2])
        self.assertFailed(proof, 'Backup run/worker identity differs', 'completed_worker')


if __name__ == '__main__':
    unittest.main()
