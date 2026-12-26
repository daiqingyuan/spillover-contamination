#!/usr/bin/env python3
"""Independent local integrity proof for one completed B worker (correction_b_v01).

Writes the per-worker proof that scripts/analyze_correction_b_v01.py (load_delivery)
requires before any saved B number may be loaded; field contract:
protocol/correction_b_result_audit_contract_v01.json.

Independence and scope
* Standard library + NumPy only.  No production runner, aggregator, scorer,
  analyzer, Torch or safetensors import; no model loading, training or inference.
* No diagnostic, effect or metric computation and no metric-based pass criterion.
  Saved prediction values are never decoded: only the .npy header inside each
  predictions.npz is parsed (dtype/shape/byte length).
* All 96 ordered input-batch fingerprints of every trained model are recomputed
  here from the frozen local training arrays and frozen schedules.  The array
  fingerprint *definition* (SHA-256 over dtype name + JSON shape + C-order bytes)
  necessarily matches the runtime's definition; the implementation is local.
* The 48 final weight payloads are remote-only: zero local weight tensors are read.
* Every failed check is written into the proof (audit_passed false plus reasons);
  evidence is never repaired.  The output is created once and never overwritten.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'correction_b_worker_independent_integrity_v01'
CONTRACT = 'protocol/correction_b_result_audit_contract_v01.json'
CONFIGS = {1: 'protocol/correction_b_execution_v01_worker1.json',
           2: 'protocol/correction_b_execution_v01_worker2.json'}
CONFIG_SHA = {1: '97395d3ee65e8b3a6a1b7c0c1717fcfd06ede5fba5a9e8a5d1091f7d2125e5c1',
              2: '506213f6adf1bff8d5b52a82db4df11b7d1b5a4cdff861c7fa6183c1944c9e62'}
DESIGN = 'protocol/correction_b_design_v01.json'
DESIGN_SHA = 'a7dfea0507d3fb406130a143ff8294cd15c3e31a435d93870c44bb604fc14774'
SOURCE_DESIGN_SHA = '420b19251d27b2b3371630be05406268f0c862c4af5acef6d916382675520643'
DATA_SHA = '3b626c19dbdb7547ccd451aa60f667586d9116fe420a8c1cf53aa13cce04808e'
SOURCE_DATA_SHA = '003409c2898844f8744e9aeec620dfdfb15552e2372523ae581b9c8ab5d059a5'
BUNDLE_MANIFEST = 'dist/correction_b_bundle_manifest_v01.json'
BUNDLE_FILE = 'pretraining_exposure_correction_b_v01.zip'
RUNNER = 'scripts/run_correction_b_v01.py'
AGGREGATOR = 'scripts/aggregate_correction_b_worker_v01.py'
GATE_SCRIPTS = ('smoke_controlled_training_cuda.py', 'controlled_training_cuda_runtime.py')
RUN_IDS = {1: 'correction_b_v01_worker1_20261106T084616_699618Z',
           2: 'correction_b_v01_worker2_20261106T084606_289881Z'}
EXPORT_SCHEMA = 'correction_b_nonweight_export_v01'
POLICIES = tuple(f'P_{panel}{k}' for panel in 'AB' for k in range(4))
MODELS = ('F',) + POLICIES
SEEDS = {'s01': 2344691015, 's02': 2049167148, 's03': 1742824499}
FAMILIES = ('ar1', 'weekly', 'level_shift', 'variance_shift')
GPU = 'NVIDIA A100-SXM4-80GB'
DRIVER = '580.82.07'
MODEL_ID = 'autogluon/chronos-2-synth'
REVISION = '3607918a9fd027d5c465d8213e46b98e2c041cea'
BASE_SHA = '8ef35054319c8002c037b7f4bcdc93f7f3d08b998a6714ab8a61867e22d548a8'
BASE_WEIGHT_SHA = '920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e'
WEIGHT_BYTES = 475963368
WEIGHT_MIN_BYTES = 50_000_000
PARAMETERS = 118985888
TENSORS = 170
STEPS, BATCH, CONTEXT, HORIZON, FRAGMENTS, UNITS, FORWARDS = 96, 8, 128, 16, 192, 64, 24
CELLS, TRAINED, EVALUATED = 6, 48, 54
SOURCE_TRAINING_SEED = 2275522031
DATA_SEED = 3842651779
GATE_SEED = 73190421
TORCH_PIN = 'torch==2.15.0+cu132'
TORCH_WHEEL_SHA = '84936484ed0a2e55fc89f29c7e580be2eff4fb4c9c2c46c88849cf8062281f96'
REQUIRED_PACKAGES = {'torch': '2.15.0+cu132', 'chronos-forecasting': '2.3.2', 'transformers': '5.22.1',
                     'accelerate': '1.15.0', 'numpy': '2.5.4'}
GATE_VERSIONS = {'chronos-forecasting': '2.3.2', 'transformers': '5.22.1', 'accelerate': '1.15.0',
                 'torch': '2.15.0+cu132'}
INSTALL_PACKAGES = ['chronos-forecasting==2.3.2', 'transformers==5.22.1', 'accelerate==1.15.0', 'numpy==2.5.4',
                    'pandas==3.1.0', 'einops==0.8.2', 'huggingface-hub==2.4.0', 'safetensors==0.8.0']
PHASES = ('drawn', 'training_step_entered', 'forward_attempted', 'finite_native_training_loss',
          'backward_completed', 'finite_gradients_before_optimizer', 'raw_optimizer_step_attempted',
          'raw_optimizer_step_returned', 'update_completed')
HASH_KEYS = ('context_hash', 'target_hash', 'full_window_hash', 'context_mask_hash', 'target_mask_hash',
             'future_covariates_hash', 'group_ids_hash')
EVENT_IDENTITY = ('arm', 'world_id', 'policy_id', 'worker_id', 'seed_id', 'source_world_key',
                  'diagnostic_cell_key', 'repeat_id', 'source_world_id', 'execution_config_sha256',
                  'source_training_seed', 'training_data_seed', 'training_rng_seed', 'data_sampler_seed')
EVAL_FIELDS = ('pre_context', 'pre_target', 'post_context', 'post_target', 'repeat_context', 'repeat_target',
               'assigned_target', 'scale_lag7_fixed_pre_context')
ROOT_FILES = ('package_receipt.json', 'B_admission_binding.json', 'preinstall_environment.json',
              'training_python.json', 'torch_install_report.json', 'torch_constraint.txt',
              'packages_install_report.json', 'engineering_gate_summary.json', 'parallel_readiness.json',
              'parallel_peer_readiness.json', 'parallel_binding_proposal.json', 'parallel_peer_proposal.json',
              'parallel_pair_binding.json', 'b_progress.json')
GATE_FILES = ('result.json', 'audit.json', 'intended_schedule.json', 'engineering_background.npz',
              'base_initial_state.json', 'base_final_state.json', 'clone_final_state.json')
SCIENTIFIC_FILES = ('parallel_pair_binding.json', 'package_receipt.json', 'parallel_own_readiness.json',
                    'parallel_peer_readiness.json', 'parallel_own_proposal.json', 'parallel_peer_proposal.json',
                    'batch_result.json')
SCIENTIFIC_COPIES = {'parallel_pair_binding.json': 'parallel_pair_binding.json',
                     'package_receipt.json': 'package_receipt.json',
                     'parallel_readiness.json': 'parallel_own_readiness.json',
                     'parallel_peer_readiness.json': 'parallel_peer_readiness.json',
                     'parallel_binding_proposal.json': 'parallel_own_proposal.json',
                     'parallel_peer_proposal.json': 'parallel_peer_proposal.json'}
CELL_FILES = ('preflight.json', 'gate_receipt.json', 'completion.json', 'result.json')
ARM_FILES = ('result.json', 'audit.json', 'intended_schedule.json', 'base_initial_state.json',
             'base_final_state.json', 'clone_final_state.json', 'final_model/config.json',
             'final_model/model.safetensors')
EVAL_ARTIFACTS = ('predictions.npz', 'prediction_audit.json', 'evaluation_state.json',
                  'evaluation_model_state.json')
SETUP_STAGES = (('00a_bootstrap_uv', 300), ('00b_install_python312', 600), ('01_create_venv', 180),
                ('02_install_torch', 1800), ('03_install_packages', 1800), ('04_pip_check', 120),
                ('05_pip_freeze', 120), ('06_cuda_environment_check', 120), ('07_download_pinned_model', 900),
                ('08_engineering_b8_gate', 300))
FORBIDDEN_MODULES = ('correction_b_scoring_v01', 'analyze_correction_b_v01', 'run_correction_b_v01',
                     'aggregate_correction_b_worker_v01', 'run_controlled_replication_world_v01',
                     'controlled_training_cuda_runtime', 'smoke_controlled_training_cuda', 'torch', 'safetensors',
                     'transformers', 'chronos')
FORBIDDEN_RESULT_KEYS = ('comparison_rows', 'diagnostic_rows', 'diagnostic_tables', 'comparison_table',
                         'repeat_rows', 'identity_rows', 'engineering_gate_passed', 'operational_repeat_gate_passed',
                         'fixed_composition_identity_gate_passed', 'diagnostic_joint_gate_passed',
                         'identity_interpretation_admissible')
PRECISION = dict(dtype='float32', matmul_tf32=False, cudnn_tf32=False, cudnn_benchmark=False,
                 exact_bitwise_reproducibility_claimed=False)
CUDA_SETTINGS = dict(matmul_tf32=False, cudnn_tf32=False, cudnn_benchmark=False,
                     float32_matmul_precision='highest', exact_bitwise_reproducibility_claimed=False)
HISTORICAL_CONTRACT = dict(cuda_device_name=GPU, batch_gpu_name=GPU, capability=[8, 0], driver_version=DRIVER,
                           device_count=1, historical_driver=DRIVER, driver_matches_historical=True, accepted=True,
                           driver_compatibility_gate_passed=True, bitwise_common_random_numbers_verified=False)
DOSE_SCOPE = 'Only committed optimizer updates counted; policy-specific exposure mask, not original Z'
ADMISSION_SCOPE = 'Immutable A1/A2 prerequisites only; not new B model observations'
ADMISSION_ROLES = {'a1_integrity', 'a1_arithmetic', 'a2_integrity', 'a2_arithmetic', 'a2_download',
                   'a2_verification'}
COHORT_ROLE = 'targeted_fixed_composition_remote_assignment_and_repeat_control'
IGNORED_LOCAL_NAMES = ('.DS_Store',)
WEIGHT_BOUNDARY = (
    'All 48 final model.safetensors payloads of this worker are remote-only and absent locally; this audit read '
    'and decoded 0 local weight tensors and 0 weight bytes. Their existence and exact size (475963368 bytes each, '
    '22846241664 bytes in total) rest on the export index current Drive inventory, measured in Colab without '
    'reading weight bytes; their byte identity rests on the backup-manifest SHA-256 (required here to equal each '
    'training receipt artifact record and the export index manifest_sha256) together with the recorded Colab '
    'final full-byte readback flag. Tensor content is established only through the runtime-recorded evidence that '
    'this audit checked for continuity and equality: final_weights_serialization_verified per training receipt, '
    'the committed update-state chain from the frozen base fingerprint to each clone_final_state manifest, and the '
    'evaluation reload state manifest whose 170 per-tensor records equal the trained clone_final_state records. '
    'None of these per-tensor hashes was recomputed from weight bytes.')
EVIDENCE_BOUNDARY = (
    'Timestamps, process records, GPU/driver/package records, gradients, losses and state hashes are records '
    'written by the two Colab sessions; this audit verifies their completeness, pins, reciprocity, ordering and '
    'mutual consistency and recomputes every input fingerprint it can from frozen local data, but it is not an '
    'independent live observation of the remote execution. Physical GPU identity is not controlled. Prediction '
    'values were not decoded and no diagnostic, effect or metric was computed.')


class AuditFailure(Exception):
    """A failed integrity check: recorded in the proof, never repaired."""


def require(condition, message):
    if not condition:
        raise AuditFailure(message)


def _reject_constant(name):
    raise AuditFailure('Nonfinite JSON constant ' + name)


def parse_json(payload, label):
    try:
        return json.loads(payload.decode('utf-8'), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditFailure(f'Malformed JSON {label}: {exc}') from None


def sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def record_bytes(payload):
    return dict(bytes=len(payload), sha256=sha256_bytes(payload))


def file_record(path):
    digest = hashlib.sha256()
    size = 0
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
            size += len(block)
    return dict(bytes=size, sha256=digest.hexdigest())


def pin(item):
    return dict(bytes=item['bytes'], sha256=item['sha256'])


def is_hex64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def is_int(value):
    return type(value) is int


def is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def array_hash(array):
    """Local implementation of the documented runtime array fingerprint definition."""
    array = np.ascontiguousarray(array)
    return hashlib.sha256(str(array.dtype).encode() + json.dumps(list(array.shape)).encode()
                          + array.tobytes()).hexdigest()


def state_digest(tensors):
    return hashlib.sha256(json.dumps(tensors, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def utc(value, label):
    require(isinstance(value, str), 'Missing timestamp: ' + label)
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        raise AuditFailure('Malformed timestamp: ' + label) from None
    require(moment.tzinfo is not None, 'Timestamp without timezone: ' + label)
    return moment


def safe_join(root, relative):
    require(isinstance(relative, str) and relative and not relative.startswith('/') and '\\' not in relative,
            'Unsafe payload path: ' + repr(relative))
    parts = PurePosixPath(relative).parts
    require(all(part not in ('', '.', '..') for part in parts), 'Unsafe payload path: ' + relative)
    path = Path(root).joinpath(*parts)
    require(path.resolve() == path, 'Redirected payload path: ' + relative)
    return path


def load_npz(path, fields):
    require(Path(path).is_file(), 'Missing frozen array archive: ' + str(path))
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == sorted(fields), 'Unexpected array fields in ' + str(path))
        return {name: archive[name].copy() for name in archive.files}


def expected_batches(fragments, slots):
    """Independent expected model-input fingerprints for an ordered list of fragment-id batches."""
    batches = []
    for index, ids in enumerate(slots):
        window = fragments[list(ids)]
        n = len(ids)
        batches.append(dict(schedule_index=index, fragment_ids=list(ids),
            context_hash=array_hash(window[:, :CONTEXT]), target_hash=array_hash(window[:, CONTEXT:]),
            full_window_hash=array_hash(window),
            context_mask_hash=array_hash(np.ones((n, CONTEXT), dtype=bool)),
            target_mask_hash=array_hash(np.ones((n, HORIZON), dtype=bool)),
            future_covariates_hash=array_hash(np.full((n, HORIZON), np.nan, dtype=np.float32)),
            group_ids=list(range(n)), group_ids_hash=array_hash(np.arange(n, dtype=np.int64)),
            context_length=CONTEXT, prediction_length=HORIZON, num_output_patches=1))
    return batches


def target_lookup(evaluation):
    lookup = {}
    for period in ('pre', 'post', 'repeat'):
        for unit, row in enumerate(evaluation[period + '_target']):
            lookup.setdefault(row.tobytes(), []).append((period, unit))
    return lookup


def window_hits(fragments, lookup):
    hits = []
    for fragment_id, row in enumerate(fragments):
        for start in range(CONTEXT + 1):
            for period, unit in lookup.get(row[start:start + HORIZON].tobytes(), ()):
                hits.append((period, unit, fragment_id, start))
    return hits


def npy_header(path):
    """Parse only the .npy header of predictions.npz; float values are never read or decoded."""
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        require([info.filename for info in infos] == ['median.npy'], 'Unexpected prediction archive members')
        info = infos[0]
        with archive.open(info) as stream:
            head = stream.read(10)
            require(len(head) == 10 and head[:6] == b'\x93NUMPY', 'Prediction member is not an .npy array')
            if head[6] == 1:
                length, prefix = int.from_bytes(head[8:10], 'little'), 10
            else:
                require(head[6] in (2, 3), 'Unsupported .npy header version')
                extra = stream.read(2)
                length, prefix = int.from_bytes(head[8:10] + extra, 'little'), 12
            header = stream.read(length).decode('latin1')
        try:
            meta = ast.literal_eval(header.strip())
        except (ValueError, SyntaxError):
            raise AuditFailure('Malformed prediction .npy header') from None
        require(meta == {'descr': '<f4', 'fortran_order': False, 'shape': (3, UNITS, HORIZON)},
                'Prediction archive is not native float32 [3,64,16]: ' + repr(meta))
        require(info.file_size == prefix + length + 3 * UNITS * HORIZON * 4, 'Prediction payload length differs')
        return dict(descr=meta['descr'], shape=list(meta['shape']), member_bytes=info.file_size)


def project_path(path):
    """Project-relative POSIX path when inside the project, else the absolute path; None stays None."""
    if path is None:
        return None
    path = Path(path).absolute()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def weight_path(key, policy):
    return f'scientific/{key}/arms/{policy}/final_model/model.safetensors'


def contract_fields(worker, bundle):
    return dict(experiment_id='correction_b_v01', worker_id=worker, repeat_id=f'R{worker}',
                own_run_id=RUN_IDS[worker], own_config_sha256=CONFIG_SHA[worker],
                peer_config_sha256=CONFIG_SHA[3 - worker], design_sha256=DESIGN_SHA, bundle_sha256=bundle,
                gpu_name=GPU, driver_version=DRIVER)


def mismatched(actual, expected):
    return sorted(k for k, v in expected.items() if not isinstance(actual, dict) or actual.get(k) != v)


class WorkerAudit:
    def __init__(self, worker, results, export_index, peer_results=None):
        self.worker = worker
        self.peer = 3 - worker if worker in (1, 2) else None
        self.args = dict(results=results, export_index=export_index, peer_results=peer_results)
        self.results = self.sci = self.export_path = self.peer_results = None
        self.failures = []
        self.sections = {}
        self._records = {}
        self.order = []
        self.cells = {}
        self.identity = {}
        self.training = {}
        self.inputs = {}
        self.intervals = {}
        self.stage_times = {}
        self.completions = {}
        self.training_passed = {}
        self.evaluation_passed = {}
        self.inputs_verified = set()
        self.chains_verified = set()
        self.reloads_verified = set()
        self.preflights_verified = set()
        self.cell_summaries = {}
        self.clone_states = {}
        self.backup_world_lists_in_world_order = None
        self.weight_paths = set()
        self.backup_record = self.batch_record = self.export_record = None
        self.observed_gpus = Counter()
        self.observed_drivers = Counter()
        self.model_configs = {}
        self.weight_summary = dict(files=0, bytes=0, unique_sha256=0)
        self.counters = Counter()
        self.base_tensors = None
        self.gate_result = None
        self.binding = None
        self.backup = None
        self.export = None
        self.export_entry = None
        self.peer_scope = 'not_checked'
        self.peer_manifest_record = None
        self.contract = None
        self.bundle_manifest = None
        self.local_sources = {}

    # ----------------------------------------------------------------- utilities
    def section(self, name, function, *args, needs=()):
        missing = [item for item in needs if self.sections.get(item) != 'passed']
        if missing:
            self.sections[name] = 'not_verified'
            self.failures.append(dict(section=name, reason='Not verified because prerequisite section(s) did not '
                                      'pass: ' + ', '.join(missing)))
            return None
        try:
            value = function(*args)
        except AuditFailure as exc:
            self.sections[name] = 'failed'
            self.failures.append(dict(section=name, reason=str(exc)))
            return None
        except Exception as exc:  # malformed or missing evidence is a failure, never a pass
            frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == __file__]
            self.sections[name] = 'failed'
            self.failures.append(dict(section=name, reason=f'{type(exc).__name__}: {exc}',
                                      audit_line=frames[-1].lineno if frames else None))
            return None
        self.sections[name] = 'passed'
        return value

    def show(self, path):
        path = Path(path)
        for base, label in ((self.results, '<results>'), (self.peer_results, '<peer>'), (ROOT, '')):
            if base is not None:
                try:
                    relative = path.relative_to(base).as_posix()
                except ValueError:
                    continue
                return label + '/' + relative if label else relative
        return str(path)

    def rec(self, path):
        path = Path(path)
        key = str(path)
        if key not in self._records:
            require(path.is_file() and not path.is_symlink(), 'Missing payload: ' + self.show(path))
            self._records[key] = file_record(path)
        return self._records[key]

    def read(self, path):
        path = Path(path)
        require(path.is_file() and not path.is_symlink(), 'Missing payload: ' + self.show(path))
        payload = path.read_bytes()
        self._records.setdefault(str(path), record_bytes(payload))
        return payload

    def load(self, path):
        return parse_json(self.read(path), self.show(path))

    def interval(self, label):
        require(label in self.intervals, 'No verified supervised process interval for ' + label)
        return self.intervals[label]

    def runtime(self, result, label):
        environment = self.config['environment']
        require(result.get('versions') == REQUIRED_PACKAGES == environment['required_packages'],
                'Recorded package versions differ: ' + label)
        platform = result['platform']
        self.observed_gpus[platform.get('cuda_device_name')] += 1
        self.observed_drivers[result['historical_environment_contract'].get('driver_version')] += 1
        require(platform['python'] == '3.12.11' and platform['system'] == 'Linux' and platform['machine'] == 'x86_64'
                and platform['cuda_device_name'] == GPU and platform['compiled_cuda'] == '13.2'
                and platform['capability'] == [8, 0], 'Recorded platform/GPU differs: ' + label)
        require(result['historical_environment_contract'] == HISTORICAL_CONTRACT,
                'Recorded GPU/driver contract differs: ' + label)
        probe = result['cuda_device_probe']
        require(probe['arithmetic_probe_passed'] is True and probe['driver_versions'] == [DRIVER],
                'Recorded CUDA probe/driver differs: ' + label)
        require(result['precision'] == PRECISION, 'Recorded precision settings differ: ' + label)

    def verify_state(self, path, expected_sha=None):
        state = self.load(path)
        require(set(state) == {'sha256', 'tensor_count', 'tensors'}, 'State manifest fields differ: ' + self.show(path))
        tensors = state['tensors']
        require(isinstance(tensors, dict) and state['tensor_count'] == len(tensors) == TENSORS,
                'State manifest tensor count differs: ' + self.show(path))
        require(state_digest(tensors) == state['sha256'] and (expected_sha is None or state['sha256'] == expected_sha),
                'State manifest aggregate fingerprint differs: ' + self.show(path))
        for item in tensors.values():
            require(set(item) == {'shape', 'dtype', 'sha256'} and item['dtype'] == 'float32'
                    and isinstance(item['shape'], list) and all(is_int(n) and n >= 0 for n in item['shape'])
                    and is_hex64(item['sha256']), 'State tensor record malformed: ' + self.show(path))
        self.counters['state_manifests_verified'] += 1
        return state

    def same_architecture(self, tensors, label):
        require(self.base_tensors is not None, 'Frozen base state manifest unavailable')
        require(set(tensors) == set(self.base_tensors) and all(
            tensors[n]['shape'] == self.base_tensors[n]['shape'] and tensors[n]['dtype'] == 'float32'
            for n in tensors), 'Tensor names/shapes differ from the frozen base: ' + label)

    # ------------------------------------------------------------ global sections
    def check_arguments(self):
        require(self.worker in (1, 2), 'Worker must be 1 or 2')
        results = Path(self.args['results']).absolute()
        require(results.is_dir() and results.resolve() == results, 'Results directory missing or redirected')
        export = Path(self.args['export_index']).absolute()
        require(export.is_file() and export.resolve() == export, 'Export index missing or redirected')
        require(not export.is_relative_to(results), 'Export index must not be part of the worker delivery')
        self.results, self.sci, self.export_path = results, results / 'scientific', export
        if self.args['peer_results'] is not None:
            peer = Path(self.args['peer_results']).absolute()
            require(peer.is_dir() and peer.resolve() == peer and peer != results
                    and not peer.is_relative_to(results) and not results.is_relative_to(peer),
                    'Peer results directory missing, redirected or overlapping')
            self.peer_results = peer
        self.run_id, self.peer_run_id = RUN_IDS[self.worker], RUN_IDS[self.peer]

    def check_configuration(self):
        w = self.worker
        for i in (1, 2):
            require(self.rec(ROOT / CONFIGS[i])['sha256'] == CONFIG_SHA[i], 'Frozen execution config changed: ' + CONFIGS[i])
        cfg = self.load(ROOT / CONFIGS[w])
        peer_cfg = self.load(ROOT / CONFIGS[self.peer])
        design = self.load(ROOT / DESIGN)
        require(self.rec(ROOT / DESIGN)['sha256'] == DESIGN_SHA, 'Frozen design changed')
        self.config, self.design = cfg, design
        require(cfg['worker_id'] == w and cfg['peer_worker_id'] == self.peer and cfg['part_id'] == w
                and cfg['repeat_id'] == f'R{w}' and cfg['experiment_id'] == 'correction_b_v01'
                and cfg['execution_id'] == f'correction_b_execution_v01_worker{w}'
                and cfg['run_prefix'] == f'correction_b_v01_worker{w}_' and self.run_id.startswith(cfg['run_prefix'])
                and peer_cfg['worker_id'] == self.peer and cfg['peer_config'] == CONFIGS[self.peer],
                'Worker configuration identity differs')
        require(cfg['design']['path'] == DESIGN and cfg['design']['sha256'] == DESIGN_SHA
                and cfg['data_manifest']['sha256'] == DATA_SHA and cfg['source_data_manifest']['sha256'] == SOURCE_DATA_SHA
                and cfg['source_design']['sha256'] == SOURCE_DESIGN_SHA, 'Configuration design/data pins differ')
        for item in (cfg['design'], cfg['data_manifest'], cfg['source_data_manifest'], cfg['source_design'], cfg['admission']):
            require(self.rec(safe_join(ROOT, item['path'])) == pin(item), 'Pinned configuration input changed: ' + item['path'])
        self.world_orders = {w: cfg['world_order'], self.peer: peer_cfg['world_order']}
        expected_keys = {f'{s}_G{g}_R{w}' for s in SEEDS for g in (0, 1)}
        order = cfg['world_order']
        require(order == design['worker_orders'][str(w)] and len(order) == CELLS == len(set(order))
                and set(order) == expected_keys and cfg['world_count'] == CELLS, 'Worker cell order/roster differs')
        by_key = {row['world_key']: row for row in design['worlds'] if row['worker_id'] == w}
        require([row['world_key'] for row in cfg['worlds']] == order and cfg['worlds'] == [by_key[k] for k in order],
                'Configuration cells differ from the frozen design')
        require(design['training_seeds'] == SEEDS == cfg['training_seeds'], 'Training seeds differ')
        require(cfg['training'] == design['training'] and cfg['model'] == design['model']
                and cfg['model']['id'] == MODEL_ID and cfg['model']['revision'] == REVISION
                and cfg['model']['expected_initial_state_sha256'] == BASE_SHA
                and cfg['model']['artifacts']['model.safetensors'] == {'sha256': BASE_WEIGHT_SHA, 'bytes': WEIGHT_BYTES},
                'Training/base model configuration differs')
        t = cfg['training']
        require(t['steps'] == STEPS and t['batch_size'] == BATCH and t['gradient_accumulation_steps'] == 1
                and t['context_length'] == CONTEXT and t['prediction_length'] == HORIZON and t['dtype'] == 'float32',
                'Training dimensions differ')
        env = cfg['environment']
        require(env['required_packages'] == REQUIRED_PACKAGES and env['gpu_names_allowed_exact'] == [GPU]
                and env['driver_required_exact'] == DRIVER == env['historical_driver'] and env['torch_cuda'] == '13.2'
                and env['device_count'] == 1 and env['training_python'] == '3.12.11', 'Environment contract differs')
        limits = cfg['limits']
        require(limits['preflight_seconds'] == 60 and limits['evaluation_seconds'] == 300
                and limits['train_seconds'] == 1200 and limits['aggregate_seconds'] == 300
                and limits['batch_aggregate_seconds'] == 600, 'Stage limits differ')
        completion = cfg['completion']
        require(completion['training_arms'] == TRAINED and completion['optimizer_updates'] == TRAINED * STEPS
                and completion['evaluation_models'] == EVALUATED and completion['evaluation_forwards'] == EVALUATED * FORWARDS
                and completion['final_weight_files'] == TRAINED and completion['weight_bytes'] == TRAINED * WEIGHT_BYTES,
                'Configured worker denominators differ')
        for row in cfg['worlds']:
            key, g, seed = row['world_key'], row['group_level'], row['seed_id']
            source = 'world_03' if g == 0 else 'world_04'
            require(row['world_id'] == 'correction_b_v01_' + key and row['worker_id'] == w and row['part_id'] == w
                    and row['repeat_id'] == f'R{w}' and key == f'{seed}_G{g}_R{w}' and row['training_seed'] == SEEDS[seed]
                    and row['source_training_seed'] == SOURCE_TRAINING_SEED == row['data_sampler_seed']
                    and row['data_seed'] == DATA_SEED and row['source_world_key'] == source
                    and row['source_world_id'] == 'spillover_correction_v01_' + source
                    and row['source_dataset_dir'] == 'data/controlled/spillover_correction_v01/' + source
                    and row['dataset_dir'] == 'data/controlled/correction_b_v01/' + source
                    and row['base_world'] == 'base_02' and row['new_generated_world'] is False
                    and len(row['arm_order']) == len(POLICIES) and sorted(row['arm_order']) == sorted(POLICIES),
                    'Cell identity differs: ' + key)
            self.cells[key] = row
            self.training[key] = dict(cfg['training'], seed=row['training_seed'], data_seed=SOURCE_TRAINING_SEED)
            self.identity[key] = dict(
                config_sha256=CONFIG_SHA[w], execution_config_sha256=CONFIG_SHA[w], runner_sha256=None,
                design_sha256=DESIGN_SHA, source_design_sha256=SOURCE_DESIGN_SHA, data_manifest_sha256=DATA_SHA,
                base_world='base_02', group_level=g, part_id=w, worker_id=w, seed_id=seed, world_key=key,
                world_id=row['world_id'], source_world_key=source, source_world_id=row['source_world_id'],
                repeat_id=f'R{w}', new_generated_world=False, reused_source_inputs=True, data_seed=DATA_SEED,
                cohort_role=COHORT_ROLE, independent_validation_design=False, development_only=True,
                statistical_confirmation_claimed=False, base_revision=REVISION, experiment_id='correction_b_v01',
                execution_id=cfg['execution_id'], training_seed=row['training_seed'],
                source_training_seed=SOURCE_TRAINING_SEED, training_data_seed=SOURCE_TRAINING_SEED,
                training_rng_seed=row['training_seed'], data_sampler_seed=SOURCE_TRAINING_SEED,
                admission_manifest_sha256=cfg['admission']['sha256'])
        self.order = list(order)
        runner = self.rec(ROOT / RUNNER)['sha256']
        for value in self.identity.values():
            value['runner_sha256'] = runner
        self.local_sources = dict(runner_sha256=runner, worker_aggregator_sha256=self.rec(ROOT / AGGREGATOR)['sha256'],
                                  execution_config_sha256=self.rec(ROOT / CONFIGS[w])['sha256'])

    def check_contract(self):
        path = ROOT / CONTRACT
        contract = self.load(path)
        require(self.rec(path) == pin(self.config['frozen_files'][CONTRACT]), 'Audit contract differs from its frozen pin')
        require(contract['schema'] == SCHEMA, 'Contract schema differs')
        require(set(contract['required_true_fields']) == {'audit_passed', 'completed_worker',
                'all_actual_input_batches_verified', 'all_serialization_reload_chains_verified',
                'remote_weight_current_inventory_verified'}, 'Contract true-field roster differs')
        require(set(contract['required_identity_fields']) == {'worker_id', 'run_id', 'execution_config_sha256',
                'runner_sha256', 'worker_aggregator_sha256', 'bundle_sha256'}, 'Contract identity roster differs')
        require(set(contract['required_payload_records']) == {'backup_manifest', 'scientific_batch_result'},
                'Contract payload roster differs')
        require(contract['required_per_worker_counts'] == dict(trained_models=TRAINED, optimizer_updates=TRAINED * STEPS,
                evaluated_models=EVALUATED, evaluation_forwards=EVALUATED * FORWARDS, remote_weight_files=TRAINED,
                remote_weight_bytes=TRAINED * WEIGHT_BYTES), 'Contract denominators differ')
        require(set(contract['required_weight_reporting']) == {'actual_local_weight_tensors_read',
                'weight_verification_boundary'}, 'Contract weight-reporting roster differs')
        self.contract = contract

    def check_release(self):
        manifest = self.load(ROOT / BUNDLE_MANIFEST)
        bundle = manifest['bundle']
        require(bundle['file'] == BUNDLE_FILE, 'Release bundle name differs')
        local_zip = ROOT / 'dist' / BUNDLE_FILE
        require(self.rec(local_zip) == pin(bundle), 'Local frozen ZIP differs from the release manifest')
        prefix = 'Pretraining_Exposure_Audit/'
        sources = manifest['source_files']
        expected_entries = {prefix + rel for rel in sources} | {prefix + 'SOURCE_CHECKSUMS.json'}
        require(set(manifest['zip_entries']) == expected_entries, 'Release ZIP allowlist differs from source manifest')
        with zipfile.ZipFile(local_zip) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            require(len(names) == len(set(names)) and set(names) == expected_entries, 'Local ZIP entries differ')
            for info in infos:
                parts = PurePosixPath(info.filename).parts
                require(info.filename.startswith(prefix) and '..' not in parts and not info.is_dir()
                        and '\\' not in info.filename, 'Unsafe ZIP entry ' + info.filename)
                require(record_bytes(archive.read(info)) == pin(manifest['zip_entries'][info.filename]),
                        'ZIP entry bytes differ: ' + info.filename)
            require(parse_json(archive.read(prefix + 'SOURCE_CHECKSUMS.json'), 'SOURCE_CHECKSUMS.json') == sources,
                    'ZIP internal source checksums differ from release manifest')
        changed = [rel for rel, item in sources.items() if self.rec(safe_join(ROOT, rel)) != pin(item)]
        require(not changed, 'Local release sources differ from the frozen bundle: ' + ', '.join(changed[:10]))
        for i in (1, 2):
            require(sources[CONFIGS[i]]['sha256'] == CONFIG_SHA[i], 'Bundle config pin differs: worker' + str(i))
            entry = manifest['workers'][str(i)]
            require(entry['execution_config'] == CONFIGS[i] and entry['execution_config_sha256'] == CONFIG_SHA[i]
                    and entry['training_models'] == TRAINED and entry['scientific_updates'] == TRAINED * STEPS
                    and entry['evaluation_models'] == EVALUATED and entry['evaluation_forwards'] == EVALUATED * FORWARDS,
                    'Release worker contract differs: worker' + str(i))
        notebook = manifest['workers'][str(self.worker)]['notebook']
        require(self.rec(ROOT / 'notebooks' / notebook['file']) == pin(notebook), 'Released worker notebook differs locally')
        for name in (RUNNER, AGGREGATOR, DESIGN, CONTRACT, 'scripts/correction_b_scoring_v01.py',
                     'scripts/analyze_correction_b_v01.py') + tuple('scripts/' + s for s in GATE_SCRIPTS):
            require(name in sources, 'Frozen release omits ' + name)
        require(manifest['experiment_id'] == 'correction_b_v01' and manifest['diagnostic_metrics_computed'] is False
                and manifest['local_audit_required_before_diagnostics'] is True and manifest['worker_count'] == 2,
                'Release manifest role differs')
        self.bundle_manifest = manifest
        self.bundle_sha = bundle['sha256']
        self.runner_sha = sources[RUNNER]['sha256']
        self.aggregator_sha = sources[AGGREGATOR]['sha256']
        self.counters['release_source_files_verified'] = len(sources)
        self.counters['release_zip_entries_verified'] = len(expected_entries)

    def check_frozen_inputs(self):
        cfg = self.config
        changed = [rel for rel, item in cfg['frozen_files'].items() if self.rec(safe_join(ROOT, rel)) != pin(item)]
        require(not changed, 'Frozen execution inputs changed: ' + ', '.join(changed[:10]))
        self.counters['frozen_execution_files_verified'] = len(cfg['frozen_files'])
        data_manifest = self.load(ROOT / cfg['data_manifest']['path'])
        require(data_manifest['design_sha256'] == DESIGN_SHA and data_manifest['actual_optimizer_updates'] == 0
                and data_manifest['model_predictions_exist'] is False, 'Prepared data manifest role differs')
        for relative, item in data_manifest['files'].items():
            require(self.rec(safe_join(ROOT, 'data/controlled/correction_b_v01/' + relative)) == pin(item),
                    'Prepared B data file differs from its manifest: ' + relative)
        for directory in sorted({row['dataset_dir'] for row in self.cells.values()}):
            row = next(r for r in self.cells.values() if r['dataset_dir'] == directory)
            self.inputs[directory] = self.verify_dataset(row)

    def verify_dataset(self, row):
        directory = safe_join(ROOT, row['dataset_dir'])
        source = safe_join(ROOT, row['source_dataset_dir'])
        label = row['dataset_dir']
        require(self.rec(directory / 'evaluation.npz') == self.rec(source / 'evaluation.npz')
                and self.rec(directory / 'C/train.npz') == self.rec(source / 'C/train.npz'),
                'Prepared evaluation/control differ from the reused source world: ' + label)
        ev = load_npz(directory / 'evaluation.npz', EVAL_FIELDS)
        for period in ('pre', 'post', 'repeat'):
            for suffix, shape in (('context', (UNITS, CONTEXT)), ('target', (UNITS, HORIZON))):
                array = ev[f'{period}_{suffix}']
                require(array.dtype == np.float32 and array.shape == shape and np.isfinite(array).all(),
                        'Frozen evaluation array malformed: ' + label)
        scale = ev['scale_lag7_fixed_pre_context']
        require(scale.dtype == np.float32 and scale.shape == (UNITS,) and np.isfinite(scale).all() and (scale > 0).all(),
                'Frozen fixed scale malformed: ' + label)
        masks = load_npz(directory / 'assignments.npz', ('original_Z',) + POLICIES)
        for name, mask in masks.items():
            require(mask.dtype == np.int8 and mask.shape == (UNITS,) and np.isin(mask, [0, 1]).all(),
                    'Assignment malformed: ' + name)
        z = masks['original_Z']
        require(np.array_equal(ev['assigned_target'], z) and np.all(z.reshape(32, 2).sum(axis=1) == 1),
                'Source twin assignment differs: ' + label)
        for panel in 'AB':
            codes = np.stack([2 * masks[f'P_{panel}{k}'][0::2].astype(np.int64) + masks[f'P_{panel}{k}'][1::2]
                              for k in range(4)])
            require(np.array_equal(np.sort(codes, axis=0), np.tile(np.arange(4)[:, None], (1, 32))),
                    'Panel ' + panel + ': a twin pair does not see each local state exactly once')
            for code in codes:
                for f in range(4):
                    require(np.array_equal(np.bincount(code[8 * f:8 * f + 8], minlength=4), [2, 2, 2, 2]),
                            'Panel ' + panel + ': fixed family state composition differs')
        control = load_npz(directory / 'C/train.npz', ('fragments',))['fragments']
        require(control.dtype == np.float32 and control.shape == (FRAGMENTS, CONTEXT + HORIZON)
                and np.isfinite(control).all(), 'Common control malformed: ' + label)
        require(np.array_equal(control[128:, :CONTEXT], ev['pre_context']), 'Probe contexts differ from pre contexts')
        lookup = target_lookup(ev)
        require(window_hits(control, lookup) == [], 'Common control contains a canonical evaluation target window')
        control_schedule = self.load(directory / 'C/schedule.json')
        order = [batch['fragment_ids'] for batch in control_schedule['batches']]
        require(len(order) == STEPS, 'Common control schedule length differs')
        out = dict(batches={}, reports={}, meta={})
        for policy in POLICIES:
            pdir = directory / policy
            x = load_npz(pdir / 'train.npz', ('fragments',))['fragments']
            require(x.dtype == np.float32 and x.shape == control.shape and np.isfinite(x).all(),
                    'Policy training array malformed: ' + policy)
            mask = masks[policy]
            units = np.flatnonzero(mask)
            replaced = control.copy()
            replaced[128 + units, CONTEXT:] = ev['pre_target'][units]
            require(np.array_equal(x, replaced), 'Policy data differ beyond its assigned canonical probe labels: ' + policy)
            hits = window_hits(x, lookup)
            require(hits == [('pre', int(i), 128 + int(i), CONTEXT) for i in units],
                    'Unexpected exact evaluation-window exposure: ' + policy)
            meta = self.load(pdir / 'schedule.json')
            self.validate_schedule(meta, x, policy, mask, z, order)
            manifest = self.load(pdir / 'manifest.json')
            require(manifest['policy'] == policy and manifest['world_key'] == row['source_world_key']
                    and manifest['world_id'] == row['source_world_id'] == manifest['source_world_id']
                    and manifest['source_training_seed'] == SOURCE_TRAINING_SEED == manifest['data_sampler_seed']
                    and manifest['design_sha256'] == DESIGN_SHA
                    and manifest['evaluation_sha256'] == self.rec(directory / 'evaluation.npz')['sha256']
                    and manifest['assignments_sha256'] == self.rec(directory / 'assignments.npz')['sha256']
                    and manifest['training_executed'] is False and manifest['model_predictions_exist'] is False,
                    'Policy input manifest identity differs: ' + policy)
            require(set(manifest['files']) == {'train.npz', 'schedule.json'}
                    and all(self.rec(pdir / n) == pin(item) for n, item in manifest['files'].items()),
                    'Policy input manifest records differ: ' + policy)
            out['batches'][policy] = expected_batches(x, [batch['fragment_ids'] for batch in meta['batches']])
            out['meta'][policy] = meta
            out['reports'][policy] = dict(policy_exposed_units=int(mask.sum()), exact_intended_horizon_hits=len(hits),
                replaced_label_positions=int(mask.sum()) * HORIZON, actual_changed_scalars=int(np.count_nonzero(x != control)),
                training_file=self.rec(pdir / 'train.npz'), schedule_file=self.rec(pdir / 'schedule.json'))
            self.counters['frozen_policy_inputs_verified'] += 1
        contexts = np.concatenate([ev['pre_context'], ev['post_context'], ev['repeat_context']], axis=0)
        out['evaluation_context_hashes'] = [array_hash(contexts[i:i + BATCH]) for i in range(0, 3 * UNITS, BATCH)]
        return out

    def validate_schedule(self, meta, x, policy, mask, z, order):
        require(meta['policy'] == policy and len(meta['units']) == UNITS and len(meta['fragments']) == FRAGMENTS
                and len(meta['batches']) == STEPS, 'Frozen schedule dimensions differ: ' + policy)
        units = meta['units']
        require([u['unit_id'] for u in units] == list(range(UNITS))
                and [u['policy_exposed'] for u in units] == mask.tolist()
                and [u['original_Z'] for u in units] == z.tolist(), 'Frozen schedule unit masks differ: ' + policy)
        for field in ('original_Z', 'policy_exposed'):
            require(Counter((u['family'], u[field]) for u in units) == Counter({(f, v): 8 for f in FAMILIES for v in (0, 1)}),
                    'Frozen schedule family balance differs: ' + policy)
        for k, fragment in enumerate(meta['fragments']):
            unit = 10000 + k if k < 64 else k % 64
            exposed = None if k < 64 else units[unit]['policy_exposed']
            original = None if k < 64 else units[unit]['original_Z']
            kind = 'background' if k < 64 else 'early_history' if k < 128 else 'probe'
            label = 'canonical_early_unscored' if k < 128 else 'canonical_eval_pre' if exposed else 'conditional_alternate'
            require(fragment == dict(fragment_id=k, kind=kind, unit_id=unit, original_Z=original,
                                     policy_exposed=exposed, label_source=label),
                    'Frozen fragment provenance differs: ' + policy)
        presented = Counter()
        for i, batch in enumerate(meta['batches']):
            ids = batch['fragment_ids']
            require(batch['optimizer_step'] == i and batch['round'] == i // 24 and batch['policy'] == policy
                    and batch['group_ids'] == list(range(BATCH)) and len(ids) == len(set(ids)) == BATCH
                    and all(is_int(j) and 0 <= j < FRAGMENTS for j in ids), 'Frozen batch schedule differs: ' + policy)
            require(ids == order[i], 'Frozen fragment order differs from the common control: ' + policy)
            require(array_hash(x[ids]) == batch['expected_fragment_batch_array_sha256'],
                    'Frozen schedule batch fingerprint differs: ' + policy)
            presented.update(ids)
        require(presented == Counter({i: 4 for i in range(FRAGMENTS)}), 'Frozen per-fragment dose differs: ' + policy)

    def check_backup(self):
        path = self.results / 'backup_manifest.json'
        backup = self.load(path)
        self.backup, self.backup_record = backup, self.rec(path)
        require(backup['run_id'] == self.run_id and backup['worker_id'] == self.worker, 'Backup run/worker identity differs')
        utc(backup['copied_utc'], 'backup copied_utc')
        files = backup['files']
        require(isinstance(files, dict) and files, 'Backup file inventory missing')
        for relative, item in files.items():
            parts = PurePosixPath(relative).parts
            require(isinstance(relative, str) and relative and not relative.startswith('/') and '..' not in parts
                    and '\\' not in relative and not any(part.endswith('.tmp') for part in parts)
                    and relative != 'backup_manifest.json', 'Unsafe backup path: ' + repr(relative))
            require(isinstance(item, dict) and is_int(item.get('bytes')) and item['bytes'] >= 0 and is_hex64(item.get('sha256')),
                    'Malformed backup record: ' + relative)
            require(item.get('source_stable_during_copy') is True, 'Source not stable during copy: ' + relative)
        weights = {weight_path(k, p) for k in self.order for p in POLICIES}
        self.weight_paths = weights
        named = {rel for rel in files if rel.endswith('model.safetensors')}
        require(named == weights, 'Backup weight roster differs from the 48 configured policies')
        require(all(files[rel]['bytes'] == WEIGHT_BYTES for rel in weights), 'Backup weight byte count differs')
        large = [rel for rel, item in files.items() if item['bytes'] >= WEIGHT_MIN_BYTES and rel not in weights]
        require(not large, 'Unexpected large non-weight payloads: ' + ', '.join(large[:5]))
        self.counters['backup_records'] = len(files)

    def check_backup_flags(self):
        backup = self.backup
        flags = ('execution_complete', 'scientific_result_passed', 'copy_readback_passed', 'final_full_readback_passed',
                 'scientific_stage_attempted', 'scientific_training_started', 'awaiting_peer_and_local_audit')
        require(all(backup.get(k) is True for k in flags), 'Backup completion/readback flags not all true: '
                + ', '.join(k for k in flags if backup.get(k) is not True))
        require(backup['diagnostic_metrics_computed'] is False and backup['resume_supported'] is False
                and backup['planned_world_count'] == CELLS and backup['planned_trained_models'] == TRAINED,
                'Backup scope/denominator differs')
        completed, readback = backup['completed_worlds'], backup['world_full_readback_passed']
        require(len(completed) == len(set(completed)) == CELLS and len(readback) == len(set(readback)) == CELLS
                and set(completed) == set(readback) == set(self.order),
                'completed_worlds / world_full_readback_passed differ from configured world_order')
        self.backup_world_lists_in_world_order = completed == self.order and readback == self.order
        require(backup['actual_scientific_counts'] == {key: {p: {'forward_attempted': STEPS, 'verified_optimizer_updates': STEPS}
                for p in POLICIES} for key in self.order}, 'Backup per-arm update counts differ from 96')

    def check_local_payloads(self):
        files = self.backup['files']
        mismatched, missing = [], []
        for relative, item in files.items():
            path = safe_join(self.results, relative)
            if relative in self.weight_paths:
                require(not path.exists() and not path.is_symlink(),
                        'Weight payload present locally; this audit scope reads no local weights: ' + relative)
                continue
            if not path.is_file() or path.is_symlink():
                missing.append(relative)
            elif self.rec(path) != pin(item):
                mismatched.append(relative)
        require(not missing, 'Non-weight payloads missing locally: ' + ', '.join(sorted(missing)[:10]))
        require(not mismatched, 'Local payload bytes/SHA-256 differ from backup manifest: '
                + ', '.join(sorted(mismatched)[:10]))
        expected = {rel for rel in files if rel not in self.weight_paths} | {'backup_manifest.json'}
        found, ignored, links = set(), [], []
        for directory, dirnames, filenames in os.walk(self.results, followlinks=False):
            base = Path(directory)
            for name in dirnames + filenames:
                if (base / name).is_symlink():
                    links.append((base / name).relative_to(self.results).as_posix())
            for name in filenames:
                relative = (base / name).relative_to(self.results).as_posix()
                if name in IGNORED_LOCAL_NAMES or name.startswith('._'):
                    ignored.append(relative)
                else:
                    found.add(relative)
        require(not links, 'Symlinks inside the local delivery: ' + ', '.join(links[:5]))
        require(found == expected, 'Local delivery file set differs from backup manifest (extra: '
                + ', '.join(sorted(found - expected)[:5]) + '; missing: ' + ', '.join(sorted(expected - found)[:5]) + ')')
        self.ignored_local_files = sorted(ignored)
        self.counters['nonweight_payloads_verified'] = len(expected) - 1

    def process_plan(self):
        w, run, limits = self.worker, self.run_id, self.config['limits']
        work = '/content/pea_controlled_runs/' + run
        src = work + '/source/Pretraining_Exposure_Audit'
        python = work + '/venv/bin/python'
        evidence = work + '/evidence'
        sci = src + '/evidence/controlled_scientific/' + run
        startup = src + '/evidence/controlled_startup/' + run + '_b8_gate'
        config_path, runner, aggregator = src + '/' + CONFIGS[w], src + '/' + RUNNER, src + '/' + AGGREGATOR
        exact = {
            '02_install_torch': [python, '-m', 'pip', '--isolated', 'install', '--only-binary=:all:', '--index-url',
                                 'https://download.pytorch.org/whl/cu132', '--report', evidence + '/torch_install_report.json',
                                 TORCH_PIN],
            '03_install_packages': [python, '-m', 'pip', '--isolated', 'install', '--only-binary=:all:', '--index-url',
                                    'https://pypi.org/simple', '--constraint', evidence + '/torch_constraint.txt', '--report',
                                    evidence + '/packages_install_report.json'] + INSTALL_PACKAGES,
            '04_pip_check': [python, '-m', 'pip', 'check'],
            '05_pip_freeze': [python, '-m', 'pip', 'freeze', '--all'],
            '08_engineering_b8_gate': [python, src + '/scripts/smoke_controlled_training_cuda.py', '--device', 'cuda',
                                       '--steps', '2', '--batch-size', '8', '--output', startup]}
        code = {'06_cuda_environment_check': (python, ('verify_source_pins', "torch.version.cuda == '13.2'")),
                '07_download_pinned_model': (python, (REVISION, BASE_WEIGHT_SHA, str(WEIGHT_BYTES)))}
        plan = [(label, timeout, exact.get(label), code.get(label), False) for label, timeout in SETUP_STAGES]
        for position, key in enumerate(self.order, 1):
            prefix, out = f'world_{position:02d}_{key}', sci + '/' + key
            common = [python, runner, '--config', config_path, '--world', key, '--output', out]
            plan.append((prefix + '_preflight', limits['preflight_seconds'],
                         common + ['--stage', 'preflight', '--gate-result', startup + '/result.json'], None, True))
            plan.append((prefix + '_evaluate_F', limits['evaluation_seconds'],
                         common + ['--stage', 'evaluate', '--policy', 'F'], None, True))
            for policy in self.cells[key]['arm_order']:
                plan.append((prefix + '_train_' + policy, limits['train_seconds'],
                             common + ['--stage', 'train', '--policy', policy], None, True))
                plan.append((prefix + '_evaluate_' + policy, limits['evaluation_seconds'],
                             common + ['--stage', 'evaluate', '--policy', policy], None, True))
            plan.append((prefix + '_completion', limits['aggregate_seconds'],
                         [python, aggregator, '--config', config_path, '--results-dir', sci, '--world', key, '--output',
                          out + '/completion.json'], None, True))
        plan.append(('aggregate_all_six_worker_cells', limits['batch_aggregate_seconds'],
                     [python, aggregator, '--config', config_path, '--results-dir', sci, '--output', sci + '/batch_result.json'],
                     None, True))
        return plan

    def check_processes(self):
        plan = self.process_plan()
        self.process_labels = [entry[0] for entry in plan]
        present = {p.name for p in self.results.glob('*_process.json')}
        require(present == {label + '_process.json' for label in self.process_labels},
                'Supervised process roster differs (extra: ' + ', '.join(sorted(present - {l + '_process.json' for l in self.process_labels})[:5])
                + '; missing: ' + ', '.join(sorted({l + '_process.json' for l in self.process_labels} - present)[:5]) + ')')
        previous, deadlines = None, set()
        for label, timeout, command, fragments, scientific in plan:
            record = self.load(self.results / (label + '_process.json'))
            require(record['label'] == label and record['status'] == 'process_completed' and record['returncode'] == 0
                    and record['independent_deadline_fired'] is False and record['timeout_seconds'] == timeout
                    and record['scientific_C_E_experiment'] is scientific and 'error_type' not in record,
                    'Supervised stage did not complete cleanly or has wrong limit: ' + label)
            start, end = utc(record['started_utc'], label), utc(record['finished_utc'], label)
            limit = record.get('effective_timeout_seconds', timeout)
            require(start <= end and is_number(record['elapsed_seconds']) and 0 <= record['elapsed_seconds'] < limit + 2,
                    'Supervised stage interval/deadline differs: ' + label)
            if scientific:
                require(is_number(record.get('effective_timeout_seconds')) and 0 < record['effective_timeout_seconds'] <= timeout,
                        'Scientific stage lacks the batch launch deadline: ' + label)
                deadlines.add(record.get('batch_absolute_deadline_monotonic'))
            else:
                require('batch_absolute_deadline_monotonic' not in record, 'Setup stage carries a scientific deadline: ' + label)
            cmd = record['command']
            require(isinstance(cmd, list) and all(isinstance(x, str) for x in cmd), 'Malformed command: ' + label)
            if command is not None:
                require(cmd == command, 'Supervised command differs from the frozen plan: ' + label)
            if fragments is not None:
                python, needles = fragments
                require(len(cmd) == 3 and cmd[:2] == [python, '-c'] and all(n in cmd[2] for n in needles),
                        'Supervised inline check differs: ' + label)
            require(previous is None or previous <= start, 'Supervised stage order differs at ' + label)
            previous = end
            self.intervals[label] = (start, end)
            self.counters['process_records_verified'] += 1
        require(len(deadlines) == 1 and is_number(next(iter(deadlines))), 'Scientific stages do not share one launch deadline')

    def check_roster(self):
        expected = set(ROOT_FILES)
        for label in self.process_plan():
            expected |= {label[0] + '.log', label[0] + '_process.json'}
        expected |= {'engineering_gate/' + n for n in GATE_FILES} | {'scientific/' + n for n in SCIENTIFIC_FILES}
        for key in self.order:
            base = f'scientific/{key}/'
            expected |= {base + n for n in CELL_FILES}
            expected |= {base + f'arms/{p}/' + n for p in POLICIES for n in ARM_FILES}
            expected |= {base + f'evaluation/{m}/' + n for m in MODELS for n in EVAL_ARTIFACTS + ('result.json',)}
        actual = set(self.backup['files'])
        require(actual == expected, 'Backup payload roster differs (unexpected: ' + ', '.join(sorted(actual - expected)[:8])
                + '; missing: ' + ', '.join(sorted(expected - actual)[:8]) + ')')
        self.counters['roster_payloads'] = len(expected)

    def check_export_index(self):
        index = self.load(self.export_path)
        self.export_record = self.rec(self.export_path)
        require(index['schema'] == EXPORT_SCHEMA and index['status'] == 'passed' and index['problems'] == []
                and index['weights_read'] == 0 and index['read_only_on_run_folders'] is True,
                'Export index is not a passed read-only non-weight export')
        require(set(index['workers']) == {'worker1', 'worker2'}, 'Export index worker roster differs')
        for i in (1, 2):
            require(index['workers'][f'worker{i}']['run_id'] == RUN_IDS[i], 'Export index run identity differs: worker' + str(i))
        entry = index['workers'][f'worker{self.worker}']
        files = self.backup['files']
        require(entry['manifest_bytes'] == self.backup_record['bytes'] and entry['manifest_sha256'] == self.backup_record['sha256'],
                'Local backup manifest differs from the exported manifest record')
        inventory = entry['current_inventory']
        require(set(inventory) == set(files) | {'backup_manifest.json'}, 'Current Drive inventory differs from the manifest roster')
        require(all(inventory[rel] == item['bytes'] for rel, item in files.items())
                and inventory['backup_manifest.json'] == self.backup_record['bytes'], 'Current Drive inventory sizes differ')
        nonweight = [rel for rel in files if rel not in self.weight_paths]
        require(entry['manifest_files'] == len(files) and entry['current_inventory_files'] == len(inventory)
                and entry['missing_from_drive'] == [] and entry['extra_on_drive'] == [] and entry['extra_exported'] == []
                and entry['nonweight_mismatched'] == [] and entry['weight_size_mismatch'] == []
                and entry['nonweight_exported'] == len(nonweight)
                and entry['nonweight_bytes'] == sum(files[rel]['bytes'] for rel in nonweight),
                'Export index reports missing/extra/mismatched payloads or wrong denominators')
        require(entry['weights_present'] == TRAINED and entry['weight_bytes_current'] == TRAINED * WEIGHT_BYTES
                and set(entry['weights']) == self.weight_paths, 'Export index weight roster differs')
        for rel in self.weight_paths:
            require(entry['weights'][rel] == dict(manifest_bytes=WEIGHT_BYTES, current_bytes=WEIGHT_BYTES,
                                                  manifest_sha256=files[rel]['sha256']),
                    'Export index weight record differs: ' + rel)
        self.export, self.export_entry = index, entry

    def check_package(self):
        require(self.read(self.results / 'package_receipt.json') == self.read(self.sci / 'package_receipt.json'),
                'Scientific package receipt copy differs from root receipt')
        receipt = self.load(self.results / 'package_receipt.json')
        manifest = self.bundle_manifest
        require(receipt['run_id'] == self.run_id and receipt['zip'] == manifest['bundle']
                and receipt['source_files'] == manifest['source_files'] and receipt['scientific_C_E_experiment'] is False
                and receipt['cuda_execution_verified'] is False, 'Package receipt differs from the frozen release')

    def check_admission(self):
        spec = self.config['admission']
        path = safe_join(ROOT, spec['path'])
        record = self.rec(path)
        require(record == pin(spec) == pin(self.bundle_manifest['source_files'][spec['path']]), 'Admission manifest pin differs')
        admission = self.load(path)
        require(admission['status'] == 'passed_A1_A2_audits_admit_fixed_composition_B'
                and set(admission['files']) == ADMISSION_ROLES, 'Admission manifest role differs')
        for item in admission['files'].values():
            require(item['path'].startswith('data/b_admission_v01/')
                    and self.rec(safe_join(ROOT, item['path'])) == pin(item)
                    == pin(self.bundle_manifest['source_files'][item['path']]), 'Admission audit copy differs: ' + item['path'])
        binding = self.load(self.results / 'B_admission_binding.json')
        require(binding == dict(path=spec['path'], record=record, copied_audit_files=admission['files'], verified=True,
                                scope=ADMISSION_SCOPE), 'Recorded B admission binding differs')

    def check_environment(self):
        run = self.run_id
        pre = self.load(self.results / 'preinstall_environment.json')
        rows = [r.strip() for r in pre['nvidia_smi'].splitlines() if r.strip()]
        require(len(rows) == 1 and [x.strip() for x in rows[0].split(',')] == [GPU, DRIVER, '8.0'],
                'nvidia-smi record differs from A100-SXM4-80GB / 580.82.07 / 8.0')
        require(pre['status'] == 'passed_static_gate' and pre['gpu'] == GPU and pre['driver'] == DRIVER
                and pre['compute_capability'] == '8.0' and pre['historical_driver'] == DRIVER
                and pre['driver_differs_from_historical'] is False and pre['cuda_runtime_executed'] is False
                and pre['training_started'] is False, 'Pre-install GPU/driver gate record differs')
        self.observed_gpus[pre['gpu']] += 1
        self.observed_drivers[pre['driver']] += 1
        log = self.read(self.results / '06_cuda_environment_check.log').decode('utf-8')
        cuda = parse_json(log[log.index('{'):].encode(), '06_cuda_environment_check.log')
        require(cuda['device'] == GPU and cuda['cuda_build'] == '13.2' and cuda['capability'] == [8, 0]
                and cuda['versions'] == GATE_VERSIONS and cuda['fp32_matmul_finite'] is True
                and cuda['training_started'] is False, 'CUDA environment check record differs')
        self.observed_gpus[cuda['device']] += 1
        python = self.load(self.results / 'training_python.json')
        for which in ('base_interpreter', 'venv_interpreter'):
            require(python[which]['implementation'] == 'CPython' and python[which]['version'] == [3, 12, 11],
                    'Training interpreter differs: ' + which)
        require(python['venv_interpreter']['prefix'] == f'/content/pea_controlled_runs/{run}/venv'
                and python['managed_python_request'] == 'cpython-3.12.11-linux-x86_64-gnu'
                and python['training_started'] is False, 'Training venv record differs')
        torch_report = self.load(self.results / 'torch_install_report.json')
        torch = [r for r in torch_report['install'] if r['metadata']['name'].lower() == 'torch']
        require(len(torch) == 1 and torch[0]['metadata']['version'] == '2.15.0+cu132'
                and torch[0]['download_info']['archive_info']['hashes']['sha256'] == TORCH_WHEEL_SHA,
                'Installed torch wheel differs from the reviewed CUDA 13.2 wheel')
        packages = self.load(self.results / 'packages_install_report.json')
        installed = {r['metadata']['name'].lower().replace('_', '-'): r['metadata']['version'] for r in packages['install']}
        for pinned in INSTALL_PACKAGES:
            name, version = pinned.split('==')
            require(installed.get(name) == version, 'Installed package pin differs: ' + pinned)
        require(self.read(self.results / 'torch_constraint.txt') == (TORCH_PIN + '\n').encode(), 'Torch constraint differs')
        freeze = set(self.read(self.results / '05_pip_freeze.log').decode('utf-8').split())
        for pinned in [TORCH_PIN] + [p for p in INSTALL_PACKAGES if not p.startswith('huggingface')]:
            require(pinned in freeze, 'pip freeze lacks pinned ' + pinned)
        require('No broken requirements found.' in self.read(self.results / '04_pip_check.log').decode('utf-8'),
                'pip check did not report a clean environment')
        text = self.read(self.results / '07_download_pinned_model.log').decode('utf-8')
        download = parse_json(text[text.index('{'):].encode(), '07_download_pinned_model.log')
        require(download['model'] == MODEL_ID and download['revision'] == REVISION and download['training_started'] is False
                and download['files'] == {n: pin(v) for n, v in self.config['model']['artifacts'].items()},
                'Pinned base model download record differs')

    def check_gate(self):
        gate_dir = self.results / 'engineering_gate'
        result = self.load(gate_dir / 'result.json')
        # Frozen base manifest first: later per-model checks compare against it.
        initial = self.verify_state(gate_dir / 'base_initial_state.json', BASE_SHA)
        require(initial == self.verify_state(gate_dir / 'base_final_state.json', BASE_SHA), 'Engineering gate base changed')
        require(sum(math.prod(t['shape']) for t in initial['tensors'].values()) == PARAMETERS,
                'Frozen base element count differs from the parameter count')
        self.base_tensors = initial['tensors']
        require(result['status'] == 'passed' and result['device'] == 'cuda' and result['dtype'] == 'float32'
                and result['finetune_mode'] == 'full' and result['planned_steps'] == 2 and result['batch_size'] == BATCH
                and result['gradient_accumulation_steps'] == 1 and result['context_length'] == CONTEXT
                and result['prediction_length'] == HORIZON and result['model'] == MODEL_ID and result['revision'] == REVISION,
                'Engineering gate configuration/status differs')
        require(result['actual_verified_optimizer_updates'] == 2 and result['actual_forward_calls'] == 2
                and result['actual_consumed_training_examples'] == 16 and result['base_all_state_unchanged'] is True
                and result['clone_parameters_changed'] is True and result['clone_initial_equals_base'] is True
                and result['base_initial_state_sha256'] == result['base_final_state_sha256'] == BASE_SHA
                and result['clone_final_state_sha256'] != BASE_SHA, 'Engineering gate execution evidence differs')
        require(all(result[k] is False for k in ('study_dataset_opened', 'evaluation_data_opened', 'scientific_C_E_experiment',
                    'effect_metrics_computed', 'model_predictions_saved', 'resume_supported')),
                'Engineering gate crossed the scientific boundary')
        sources = self.bundle_manifest['source_files']
        require(result['script_hashes'] == {n: sources['scripts/' + n]['sha256'] for n in GATE_SCRIPTS},
                'Engineering gate source hashes differ from the frozen release')
        require(result['artifact_hashes'] == {n: v['sha256'] for n, v in self.config['model']['artifacts'].items()},
                'Engineering gate base artifacts differ')
        require(result['versions'] == GATE_VERSIONS and result['cuda_execution_settings'] == CUDA_SETTINGS,
                'Engineering gate versions/precision differ')
        platform, probe = result['platform'], result['cuda_device_probe']
        require(platform['cuda_device_name'] == GPU and platform['cuda_capability'] == [8, 0]
                and platform['visible_gpu_count'] == 1 and platform['cuda_available'] is True
                and platform['python'] == '3.12.11' and platform['compiled_cuda'] == '13.2'
                and platform['torch_runtime_version'] == '2.15.0+cu132', 'Engineering gate GPU/build differs')
        require(probe['arithmetic_probe_passed'] is True and probe['driver_versions'] == [DRIVER],
                'Engineering gate driver/probe differs')
        self.observed_gpus[platform['cuda_device_name']] += 1
        self.observed_drivers[probe['driver_versions'][0]] += 1
        require(result['parameter_count'] == result['trainable_parameter_count'] == PARAMETERS,
                'Engineering gate parameter count differs')
        background = load_npz(gate_dir / 'engineering_background.npz', ('fragments',))['fragments']
        require(background.dtype == np.float32 and background.shape == (BATCH, CONTEXT + HORIZON)
                and np.isfinite(background).all() and result['engineering_data_sha256'] == self.rec(gate_dir / 'engineering_background.npz')['sha256'],
                'Engineering gate fragments differ')
        expected = expected_batches(background, [list(range(BATCH))] * 2)
        intended = self.load(gate_dir / 'intended_schedule.json')
        require(intended['seed'] == GATE_SEED and intended['batches'] == expected, 'Engineering gate intended inputs differ')
        audit = self.load(gate_dir / 'audit.json')
        require(audit['metadata'] == dict(base_initial_state_sha256=BASE_SHA, seed=GATE_SEED, model_revision=REVISION,
                                          purpose=result['purpose']) and audit['scientific_effect_experiment'] is False,
                'Engineering gate ledger metadata differs')
        self.verify_ledger_inputs(audit, expected, 2, None, 'engineering gate')
        final = self.verify_ledger_chain(audit, 2, None, 'engineering gate')
        require(final == result['clone_final_state_sha256'], 'Engineering gate terminal state differs')
        clone = self.verify_state(gate_dir / 'clone_final_state.json', final)
        self.same_architecture(clone['tensors'], 'engineering gate clone')
        require(self.load(self.results / 'engineering_gate_summary.json') == result, 'Engineering gate summary differs')
        start, end = self.interval('08_engineering_b8_gate')
        require(start <= utc(result['created_utc'], 'gate') <= utc(result['finished_utc'], 'gate') <= end,
                'Engineering gate lies outside its supervised process')
        self.gate_result = result

    def check_binding(self):
        sci, root, w, peer = self.sci, self.results, self.worker, self.peer
        for original, copy in SCIENTIFIC_COPIES.items():
            require(self.read(root / original) == self.read(sci / copy), 'Scientific proof copy differs from root: ' + copy)
        binding = self.load(sci / 'parallel_pair_binding.json')
        self.binding = binding
        bundle = self.bundle_sha
        pair = dict(experiment_id='correction_b_v01', design_sha256=DESIGN_SHA, bundle_sha256=bundle, gpu_name=GPU,
                    driver_version=DRIVER, workers=[dict(worker_id=i, run_id=RUN_IDS[i], config_sha256=CONFIG_SHA[i])
                                                    for i in (1, 2)])
        pair_id = sha256_bytes(json.dumps(pair, sort_keys=True, separators=(',', ':')).encode())
        names = dict(own_readiness_record='parallel_own_readiness.json', peer_readiness_record='parallel_peer_readiness.json',
                     own_proposal_record='parallel_own_proposal.json', peer_proposal_record='parallel_peer_proposal.json')
        common = dict(contract_fields(w, bundle), peer_worker_id=peer, peer_run_id=self.peer_run_id, pair_identity=pair,
                      pair_id=pair_id, own_readiness_record=self.rec(sci / names['own_readiness_record']),
                      peer_readiness_record=self.rec(sci / names['peer_readiness_record']))
        wrong = mismatched(binding, dict(common, status='passed_mutual_parallel_binding',
                                         own_proposal_record=self.rec(sci / names['own_proposal_record']),
                                         peer_proposal_record=self.rec(sci / names['peer_proposal_record']),
                                         physical_gpu_identity_controlled=False, drive_transaction_lock_claimed=False))
        require(not wrong, 'Parallel pair binding differs: ' + ', '.join(wrong))
        proofs = {key: self.load(sci / name) for key, name in names.items()}
        for which, i in (('own', w), ('peer', peer)):
            ready, proposal = proofs[which + '_readiness_record'], proofs[which + '_proposal_record']
            other = 'peer' if which == 'own' else 'own'
            contract = contract_fields(i, bundle)
            wrong = mismatched(ready, dict(contract, status='ready_after_fresh_engineering_gate', world_order=self.world_orders[i]))
            require(not wrong, f'{which} readiness proof differs: ' + ', '.join(wrong))
            gate = ready['engineering_gate_record']
            require(is_int(gate['bytes']) and gate['bytes'] > 0 and is_hex64(gate['sha256']), which + ' readiness gate record malformed')
            wrong = mismatched(proposal, dict(contract, status='proposed_parallel_binding', pair_identity=pair, pair_id=pair_id,
                                              peer_worker_id=3 - i, peer_run_id=RUN_IDS[3 - i],
                                              own_readiness_record=binding[which + '_readiness_record'],
                                              peer_readiness_record=binding[other + '_readiness_record']))
            require(not wrong, f'{which} proposal does not acknowledge the same pair: ' + ', '.join(wrong))
        require(proofs['own_readiness_record']['engineering_gate_record'] == self.rec(root / 'engineering_gate_summary.json'),
                'Own readiness is not bound to this worker\'s engineering gate summary')
        wrong = mismatched(proofs['own_proposal_record'], common)
        require(not wrong, 'Own proposal common fields differ: ' + ', '.join(wrong))
        ready_t = utc(proofs['own_readiness_record']['created_utc'], 'own readiness')
        proposal_t = utc(proofs['own_proposal_record']['created_utc'], 'own proposal')
        binding_t = utc(binding['created_utc'], 'binding')
        require(ready_t <= proposal_t <= binding_t, 'Own readiness/proposal/binding chronology differs')
        require(self.interval('08_engineering_b8_gate')[1] <= ready_t, 'Readiness precedes the fresh engineering gate')
        require(binding_t <= self.interval(f'world_01_{self.order[0]}_preflight')[0], 'Science started before mutual binding')
        self.pair_id = pair_id

    def check_peer(self):
        entry = self.export['workers'][f'worker{self.peer}']
        inventory = entry['current_inventory']
        for peer_name, own_copy in (('parallel_readiness.json', 'parallel_peer_readiness.json'),
                                    ('parallel_binding_proposal.json', 'parallel_peer_proposal.json')):
            require(inventory.get(peer_name) == len(self.read(self.sci / own_copy)),
                    'Peer current Drive inventory size differs from the held peer proof: ' + peer_name)
        if self.peer_results is None:
            self.peer_scope = 'export_inventory_sizes_only_peer_results_not_provided'
            return
        peer = self.peer_results
        payload = self.read(peer / 'backup_manifest.json')
        manifest = parse_json(payload, 'peer backup_manifest.json')
        self.peer_manifest_record = record_bytes(payload)
        require(self.peer_manifest_record == dict(bytes=entry['manifest_bytes'], sha256=entry['manifest_sha256']),
                'Peer backup manifest differs from the exported peer manifest record')
        require(manifest['run_id'] == self.peer_run_id and manifest['worker_id'] == self.peer
                and manifest['execution_complete'] is True and manifest['final_full_readback_passed'] is True,
                'Peer delivery is not the completed final peer run')
        used = ('parallel_readiness.json', 'parallel_peer_readiness.json', 'parallel_binding_proposal.json',
                'parallel_peer_proposal.json', 'parallel_pair_binding.json', 'engineering_gate_summary.json',
                'scientific/parallel_pair_binding.json')
        for name in used:
            item = manifest['files'][name]
            require(item['source_stable_during_copy'] is True and self.rec(safe_join(peer, name)) == pin(item)
                    and inventory.get(name) == item['bytes'], 'Peer proof payload differs from peer manifest/inventory: ' + name)
        for peer_name, own_path in (('parallel_readiness.json', self.sci / 'parallel_peer_readiness.json'),
                                    ('parallel_binding_proposal.json', self.sci / 'parallel_peer_proposal.json'),
                                    ('parallel_peer_readiness.json', self.results / 'parallel_readiness.json'),
                                    ('parallel_peer_proposal.json', self.results / 'parallel_binding_proposal.json')):
            require(self.read(peer / peer_name) == self.read(own_path), 'Peer proof is not reciprocal byte-for-byte: ' + peer_name)
        require(self.read(peer / 'parallel_pair_binding.json') == self.read(peer / 'scientific/parallel_pair_binding.json'),
                'Peer scientific binding copy differs')
        mine = self.binding
        other = self.load(peer / 'parallel_pair_binding.json')
        wrong = mismatched(other, dict(status='passed_mutual_parallel_binding', worker_id=self.peer, own_run_id=self.peer_run_id,
                                       peer_worker_id=self.worker, peer_run_id=self.run_id, pair_identity=mine['pair_identity'],
                                       pair_id=mine['pair_id'], bundle_sha256=mine['bundle_sha256'],
                                       own_readiness_record=mine['peer_readiness_record'],
                                       peer_readiness_record=mine['own_readiness_record'],
                                       own_proposal_record=mine['peer_proposal_record'],
                                       peer_proposal_record=mine['own_proposal_record']))
        require(not wrong and mine['peer_run_id'] == self.peer_run_id, 'Peer binding is not reciprocal: ' + ', '.join(wrong))
        ready = self.load(peer / 'parallel_readiness.json')
        require(ready['engineering_gate_record'] == self.rec(peer / 'engineering_gate_summary.json'),
                'Peer readiness is not bound to the peer engineering gate summary')
        gate = self.load(peer / 'engineering_gate_summary.json')
        require(gate['status'] == 'passed' and gate['scientific_C_E_experiment'] is False
                and gate['platform']['cuda_device_name'] == GPU and gate['cuda_device_probe']['driver_versions'] == [DRIVER],
                'Peer engineering gate GPU/driver differs')
        self.peer_scope = 'peer_delivery_cross_checked'

    # ------------------------------------------------------------------ cells
    def check_cell(self, position, key):
        prefix = f'world_{position:02d}_{key}'
        self.stage_times[key] = []
        self.section(f'{key}/preflight', self.check_preflight, key, prefix)
        self.section(f'{key}/evaluate_F', self.check_evaluation, key, prefix, 'F')
        for policy in self.cells[key]['arm_order']:
            self.section(f'{key}/train_{policy}', self.check_training, key, prefix, policy)
            self.section(f'{key}/evaluate_{policy}', self.check_evaluation, key, prefix, policy)
        self.section(f'{key}/completion', self.check_completion, key, prefix)

    def check_identity(self, value, key, label):
        wrong = mismatched(value, self.identity[key])
        require(not wrong, 'Stage identity differs (' + label + '): ' + ', '.join(wrong))

    def check_preflight(self, key, prefix):
        cell, row = self.sci / key, self.cells[key]
        require(cell.is_dir() and {p.name for p in (cell / 'arms').iterdir() if p.is_dir()} == set(POLICIES)
                and {p.name for p in (cell / 'evaluation').iterdir() if p.is_dir()} == set(MODELS),
                'Cell arm/evaluation directories differ')
        pre = self.load(cell / 'preflight.json')
        require(pre['status'] == 'passed', 'Preflight not passed')
        self.check_identity(pre, key, 'preflight')
        gate_rel = 'evidence/controlled_startup/' + self.run_id + '_b8_gate/result.json'
        require(pre['batch_run_id'] == self.run_id and pre['batch_gpu_name'] == GPU
                and pre['gate_batch_run_id'] == self.run_id + '_b8_gate' and pre['gate_result_relative_path'] == gate_rel
                and pre['gate_receipt'] == self.rec(cell / 'gate_receipt.json') and pre['admission_validated'] is True,
                'Preflight run/GPU/gate binding differs')
        self.observed_gpus[pre['batch_gpu_name']] += 1
        require(pre['parallel_pair_binding'] == self.load(self.sci / 'parallel_pair_binding.json')
                and pre['parallel_pair_binding_file'] == self.rec(self.sci / 'parallel_pair_binding.json')
                and pre['package_receipt_file'] == self.rec(self.sci / 'package_receipt.json'),
                'Preflight pair/package binding differs')
        inputs = self.inputs.get(row['dataset_dir'])
        require(inputs is not None, 'Independently recomputed inputs unavailable for ' + row['dataset_dir'])
        require(set(pre['policies']) == set(POLICIES) and all(pre['policies'][p] == inputs['reports'][p] for p in POLICIES),
                'Preflight policy exposure reports differ from the frozen inputs')
        require(set(pre['intended_batches']) == set(POLICIES)
                and all(pre['intended_batches'][p] == inputs['batches'][p] for p in POLICIES),
                'Preflight intended input batches differ from independent recomputation')
        require(pre['intended_evaluation_context_hashes'] == inputs['evaluation_context_hashes'],
                'Preflight evaluation context fingerprints differ from independent recomputation')
        require(pre['evaluation_arrays_loaded'] is True and pre['actual_training_updates'] == 0
                and pre['model_predictions_generated'] is False and pre['scientific_effects_computed'] is False
                and pre['effect_metrics_computed'] is False, 'Preflight crossed the training/scoring boundary')
        receipt = self.load(cell / 'gate_receipt.json')
        require(self.gate_result is not None, 'Verified engineering gate unavailable')
        require(receipt['status'] == 'passed' and receipt['batch_run_id'] == self.run_id
                and receipt['gate_result_relative_path'] == gate_rel and receipt['result'] == self.gate_result
                and receipt['files'] == {n: self.rec(self.results / 'engineering_gate' / n) for n in
                                         ('result.json', 'audit.json', 'intended_schedule.json', 'engineering_background.npz')},
                'Cell gate receipt differs from this run\'s engineering gate')
        created = utc(pre['created_utc'], 'preflight')
        start, end = self.interval(prefix + '_preflight')
        require(start <= created <= end, 'Preflight lies outside its supervised process')
        self.stage_times[key].append(('preflight', created, created))
        self.preflights_verified.add(key)

    def chronology(self, key, label, created, finished, process):
        require(created <= finished, 'Stage interval reversed: ' + label)
        start, end = self.interval(process)
        require(start <= created and finished <= end, 'Stage lies outside its supervised process: ' + label)
        if self.stage_times[key]:
            require(self.stage_times[key][-1][2] <= created, 'Stage order differs at ' + label)
        self.stage_times[key].append((label, created, finished))

    def check_training(self, key, prefix, policy):
        row, ident = self.cells[key], self.identity[key]
        directory = self.sci / key / 'arms' / policy
        result = self.load(directory / 'result.json')
        require(result['status'] == 'passed' and result['arm'] == result['policy_id'] == policy
                and 'error_type' not in result and 'partial_training_may_exist' not in result, 'Training not passed')
        self.check_identity(result, key, 'train ' + policy)
        require(result['configuration'] == self.training[key], 'Training configuration differs')
        require(result['final_weights_serialization_verified'] is True and result['evaluation_arrays_loaded'] is False
                and result['effect_metrics_computed'] is False and result['resume_supported'] is False
                and result['optimizer_checkpoint_saved'] is False and result['hard_timeout_seconds'] == 1200,
                'Training boundary/serialization flags differ')
        require(result['actual_verified_optimizer_updates'] == STEPS and result['actual_forward_calls'] == STEPS
                and result['actual_consumed_training_examples'] == STEPS * BATCH and result['base_all_state_unchanged'] is True
                and result['base_initial_state_sha256'] == result['base_final_state_sha256'] == BASE_SHA
                and result['parameter_count'] == result['trainable_parameter_count'] == PARAMETERS,
                'Training counts/base state differ')
        self.runtime(result, 'train ' + policy)
        artifacts = result['artifacts']
        require(self.backup is not None, 'Backup manifest unavailable')
        files = self.backup['files']
        base_rel = f'scientific/{key}/arms/{policy}/'
        listed = {rel[len(base_rel):] for rel in files if rel.startswith(base_rel)} - {'result.json'}
        require(set(artifacts) == set(ARM_FILES) - {'result.json'} == listed, 'Training artifact roster differs')
        for name, item in artifacts.items():
            require(item == pin(files[base_rel + name]), 'Training artifact differs from final backup record: ' + name)
            if name != 'final_model/model.safetensors':
                require(self.rec(directory / name) == item, 'Training artifact local bytes differ: ' + name)
        inputs = self.inputs.get(row['dataset_dir'])
        require(inputs is not None, 'Independently recomputed inputs unavailable')
        expected = inputs['batches'][policy]
        require(self.load(directory / 'intended_schedule.json') == dict(arm=policy, world_id=row['world_id'], batches=expected),
                'Saved intended schedule differs from independent recomputation')
        audit = self.load(directory / 'audit.json')
        identity = dict(arm=policy, world_id=row['world_id'], policy_id=policy, worker_id=self.worker, seed_id=row['seed_id'],
                        source_world_key=row['source_world_key'], diagnostic_cell_key=key, repeat_id=f'R{self.worker}',
                        source_world_id=row['source_world_id'], execution_config_sha256=CONFIG_SHA[self.worker],
                        source_training_seed=SOURCE_TRAINING_SEED, training_data_seed=SOURCE_TRAINING_SEED,
                        training_rng_seed=row['training_seed'], data_sampler_seed=SOURCE_TRAINING_SEED)
        require(audit['metadata'] == dict(identity, base_initial_state_sha256=BASE_SHA, seed=row['training_seed'],
                                          model_revision=REVISION) and audit['scientific_effect_experiment'] is True,
                'Training ledger metadata differs')
        ids = self.verify_ledger_inputs(audit, expected, STEPS, identity, f'{key}/{policy}')
        self.inputs_verified.add((key, policy))
        final = self.verify_ledger_chain(audit, STEPS, identity, f'{key}/{policy}')
        require(final == result['clone_final_state_sha256'], 'Committed update chain differs from the saved final state')
        meta = inputs['meta'][policy]
        counts = Counter(ids)
        canonical = sum(meta['fragments'][i]['label_source'] == 'canonical_eval_pre' for i in ids)
        require(counts == Counter({i: 4 for i in range(FRAGMENTS)}) and canonical == 128, 'Committed dose differs')
        require(result['actual_dose'] == dict(policy_id=policy, fragment_presentations=len(ids), unique_fragments=len(counts),
                per_fragment_presentations={str(i): counts[i] for i in sorted(counts)}, label_scalar_presentations=len(ids) * HORIZON,
                canonical_target_pre_window_presentations=canonical, canonical_target_pre_label_presentations=canonical * HORIZON,
                scope=DOSE_SCOPE), 'Recorded actual dose differs from independent recount')
        initial = self.verify_state(directory / 'base_initial_state.json', BASE_SHA)
        require(initial == self.verify_state(directory / 'base_final_state.json', BASE_SHA)
                and initial['tensors'] == self.base_tensors, 'Frozen base state changed during training')
        clone = self.verify_state(directory / 'clone_final_state.json', final)
        require(clone['sha256'] != BASE_SHA, 'Trained state equals the frozen base')
        self.same_architecture(clone['tensors'], f'{key}/{policy}')
        self.clone_states[(key, policy)] = clone
        self.chains_verified.add((key, policy))
        config = self.load(directory / 'final_model/config.json')
        self.model_configs.setdefault('reference', config)
        require(config == self.model_configs['reference'], 'Saved model architecture config differs between models')
        created, finished = utc(result['created_utc'], 'train'), utc(result['finished_utc'], 'train')
        events = audit['events']
        require(created <= utc(events[0]['utc'], 'ledger') and utc(events[-1]['utc'], 'ledger') <= finished,
                'Training ledger lies outside its training stage')
        self.chronology(key, 'train_' + policy, created, finished, prefix + '_train_' + policy)
        self.training_passed[(key, policy)] = STEPS
        summary = self.cell_summaries.setdefault(key, dict(world_id=row['world_id'], seed_id=row['seed_id'],
                                                           group_level=row['group_level'], training_seed=row['training_seed'],
                                                           arm_order=row['arm_order'], policies={}))
        norms = [e['l2_norm_after_native_clipping'] for e in events if e['kind'] == 'finite_gradients_before_optimizer']
        summary['policies'][policy] = dict(final_state_sha256=final, weight_sha256=files[base_rel + 'final_model/model.safetensors']['sha256'],
                                           verified_updates=STEPS, ordered_input_batches_verified=STEPS,
                                           canonical_window_presentations=canonical,
                                           minimum_clipped_gradient_norm=min(norms), maximum_clipped_gradient_norm=max(norms))
        return result

    def verify_ledger_inputs(self, audit, expected, steps, identity, label):
        require(audit['status'] == 'passed' and audit['resume_supported'] is False, 'Ledger not passed: ' + label)
        for counter in ('drawn_batches', 'training_steps_entered', 'forward_attempted', 'backward_completed',
                        'raw_optimizer_step_attempted', 'raw_optimizer_step_returned', 'update_completed'):
            require(audit[counter] == steps, f'Ledger counter {counter} differs: {label}')
        require(audit['actual_consumed_training_examples'] == steps * BATCH and audit['intended_batches'] == expected,
                'Ledger intended batches differ from independent recomputation: ' + label)
        events = audit['events']
        require(len(events) == 1 + 9 * steps and [e['kind'] for e in events] == ['training_initialized'] + list(PHASES) * steps,
                'Ledger phase sequence differs: ' + label)
        times = [utc(e['utc'], label) for e in events]
        require(all(a <= b for a, b in zip(times, times[1:])), 'Ledger chronology differs: ' + label)
        if identity is not None:
            for event in events:
                require(all(event.get(k) == v for k, v in identity.items()), 'Ledger event identity differs: ' + label)
        ids = []
        for i in range(steps):
            phase = events[1 + 9 * i:1 + 9 * (i + 1)]
            require(all(e['schedule_index'] == i for e in phase), f'Ledger schedule index differs at step {i}: {label}')
            wanted = expected[i]
            require(phase[0]['fragment_ids'] == wanted['fragment_ids'] and phase[0]['not_yet_counted_as_training_exposure'] is True,
                    f'Drawn fragments differ at step {i}: {label}')
            forward = phase[2]
            require(forward['device'] == 'cuda' and forward['not_yet_optimizer_committed'] is True
                    and forward['actual_batch_hashes'] == {k: wanted[k] for k in HASH_KEYS},
                    f'Actual model input fingerprints differ from independent recomputation at step {i}: {label}')
            commit = phase[8]
            require(commit['optimizer_step'] == i + 1 and commit['fragment_ids'] == wanted['fragment_ids'],
                    f'Committed update batch differs at step {i}: {label}')
            ids.extend(commit['fragment_ids'])
            self.counters['actual_input_batches_verified'] += 1
            self.counters['actual_input_fingerprints_verified'] += len(HASH_KEYS)
        return ids

    def verify_ledger_chain(self, audit, steps, identity, label):
        events = audit['events']
        first = events[0]
        require(first['initial_state_sha256'] == BASE_SHA and first['fresh_optimizer_state'] is True
                and first['optimizer_class'] == 'AdamW', 'Training did not start fresh from the frozen base: ' + label)
        excluded = {'kind', 'utc', 'schedule_index'} | set(identity or ())
        chain = BASE_SHA
        for i in range(steps):
            phase = events[1 + 9 * i:1 + 9 * (i + 1)]
            require(is_number(phase[3]['value']) and type(phase[3]['value']) is not bool, f'Nonfinite native loss at step {i}: {label}')
            gradient = phase[5]
            norm = gradient['l2_norm_after_native_clipping']
            require(gradient['finite'] is True and gradient['gradient_tensors'] == TENSORS and gradient['gradient_device'] == 'cuda'
                    and is_number(norm) and 0 < norm <= 1.00001 and gradient['checked_at'] == 'on_pre_optimizer_step_before_zero_grad',
                    f'Gradient evidence invalid at step {i}: {label}')
            require(phase[7]['cuda_synchronized'] is True, f'Optimizer return not synchronized at step {i}: {label}')
            commit = phase[8]
            require(commit['state_before'] == chain and is_hex64(commit['state_after']) and commit['state_after'] != chain
                    and commit['all_state_finite'] is True and is_int(commit['changed_parameter_tensor_count'])
                    and 0 < commit['changed_parameter_tensor_count'] <= TENSORS,
                    f'Committed state chain broken at step {i}: {label}')
            require(commit['gradient_evidence'] == {k: v for k, v in gradient.items() if k not in excluded},
                    f'Committed gradient evidence differs at step {i}: {label}')
            chain = commit['state_after']
            self.counters['state_chain_links_verified'] += 1
        return chain

    def check_evaluation(self, key, prefix, model):
        row = self.cells[key]
        directory = self.sci / key / 'evaluation' / model
        result = self.load(directory / 'result.json')
        require(result['status'] == 'passed' and result['arm'] == result['policy_id'] == model and 'error_type' not in result,
                'Evaluation not passed')
        self.check_identity(result, key, 'evaluate ' + model)
        require(result['model_predictions_saved'] is True and result['effect_metrics_computed'] is False
                and result['actual_forward_calls'] == FORWARDS and result['independent_univariate_inputs'] == 3 * UNITS
                and result['prediction_shape'] == [3, UNITS, HORIZON] and result['native_prediction_dtype'] == 'float32'
                and result['model_state_unchanged'] is True and result['hard_timeout_seconds'] == 300,
                'Evaluation completion/boundary differs')
        self.runtime(result, 'evaluate ' + model)
        if model == 'F':
            require(result['model_origin'] == 'frozen_base' and result['training_result'] is None
                    and not (self.sci / key / 'arms' / 'F').exists(), 'F is not the freshly evaluated frozen base')
            expected_sha, expected_tensors = BASE_SHA, self.base_tensors
            require(expected_tensors is not None, 'Frozen base state manifest unavailable')
        else:
            train_path = self.sci / key / 'arms' / model / 'result.json'
            require(result['model_origin'] == 'fresh_trained_policy' and result['training_result'] == self.rec(train_path),
                    'Evaluation is not bound to this cell\'s fresh training receipt')
            trained = self.load(train_path)
            expected_sha = trained['clone_final_state_sha256']
            cached = self.clone_states.get((key, model))
            expected_tensors = (cached['tensors'] if cached is not None and cached['sha256'] == expected_sha else
                                self.verify_state(self.sci / key / 'arms' / model / 'clone_final_state.json', expected_sha)['tensors'])
        require(set(result['artifacts']) == set(EVAL_ARTIFACTS), 'Evaluation artifact roster differs')
        for name, item in result['artifacts'].items():
            require(self.rec(directory / name) == item, 'Evaluation artifact bytes differ: ' + name)
        ident = self.identity[key]
        state = self.load(directory / 'evaluation_state.json')
        quantiles = state['native_quantiles']
        require(state['status'] == 'passed' and state['policy_id'] == model and not mismatched(state, ident)
                and state['sha256'] == result['evaluation_model_state_sha256'] == expected_sha and state['state_unchanged'] is True
                and state['forward_calls'] == FORWARDS and state['independent_univariate_inputs'] == 3 * UNITS
                and state['prediction_shape'] == [3, UNITS, HORIZON] and state['native_prediction_dtype'] == 'float32'
                and state['cross_learning'] is False and len(quantiles) == 13 and quantiles.count(0.5) == 1
                and all(is_number(q) and 0 < q < 1 for q in quantiles) and quantiles == sorted(quantiles),
                'Evaluation reload state/median record differs')
        reloaded = self.verify_state(directory / 'evaluation_model_state.json', expected_sha)
        require(reloaded['tensors'] == expected_tensors,
                'Reloaded evaluation model tensors differ from the trained/serialized state' if model != 'F'
                else 'Reloaded F tensors differ from the frozen base')
        self.reloads_verified.add((key, model))
        header = npy_header(directory / 'predictions.npz')
        audit = self.load(directory / 'prediction_audit.json')
        require(audit['status'] == 'passed' and audit['policy_id'] == model and not mismatched(audit, ident)
                and audit['forward_calls'] == FORWARDS == len(audit['events']) and audit['independent_inputs'] == 3 * UNITS
                and audit['cross_learning'] is False, 'Prediction ledger counters/identity differ')
        inputs = self.inputs.get(row['dataset_dir'])
        require(inputs is not None, 'Independently recomputed evaluation contexts unavailable')
        created, finished = utc(result['created_utc'], 'evaluate'), utc(result['finished_utc'], 'evaluate')
        event_identity = dict(arm=model, policy_id=model, world_id=row['world_id'], worker_id=self.worker, seed_id=row['seed_id'],
                              source_world_key=row['source_world_key'], diagnostic_cell_key=key, repeat_id=f'R{self.worker}',
                              source_world_id=row['source_world_id'], execution_config_sha256=CONFIG_SHA[self.worker],
                              source_training_seed=SOURCE_TRAINING_SEED, training_data_seed=SOURCE_TRAINING_SEED,
                              training_rng_seed=row['training_seed'], data_sampler_seed=SOURCE_TRAINING_SEED)
        nan_hash = array_hash(np.full((BATCH, HORIZON), np.nan, dtype=np.float32))
        for k, event in enumerate(audit['events']):
            groups = event['group_ids']
            require(isinstance(groups, list) and len(groups) == BATCH == len(set(groups)) and all(is_int(g) for g in groups),
                    f'Forward {k} group isolation differs')
            require(not mismatched(event, event_identity) and event['input_start'] == 8 * k and event['input_end_exclusive'] == 8 * k + 8
                    and event['input_count'] == BATCH and event['device'] == 'cuda' and event['num_output_patches'] == 1
                    and event['group_ids_dtype'] == 'int64', f'Forward {k} identity/order differs')
            require(event['context_hash'] == inputs['evaluation_context_hashes'][k]
                    and event['group_ids_hash'] == array_hash(np.asarray(groups, dtype=np.int64))
                    and event['future_covariates_hash'] == nan_hash,
                    f'Forward {k} actual input fingerprints differ from independent recomputation')
            require(created <= utc(event['utc'], 'forward') <= finished, f'Forward {k} lies outside the evaluation stage')
            self.counters['evaluation_forwards_verified'] += 1
        self.chronology(key, 'evaluate_' + model, created, finished, prefix + '_evaluate_' + model)
        self.evaluation_passed[(key, model)] = FORWARDS
        self.counters['prediction_headers_verified'] += 1
        return dict(result=result, header=header)

    def check_completion(self, key, prefix):
        cell, row = self.sci / key, self.cells[key]
        completion = self.load(cell / 'completion.json')
        require(completion == self.load(cell / 'result.json'), 'Cell result.json differs from its unscored completion')
        require(completion['status'] == 'passed', 'Completion not passed')
        self.check_identity(completion, key, 'completion')
        pre = self.load(cell / 'preflight.json')
        evaluations = {m: self.load(cell / 'evaluation' / m / 'result.json') for m in MODELS}
        constant = dict(batch_run_id=self.run_id, batch_gpu_name=GPU, independent_validation_design=False, development_only=True,
                        statistical_confirmation_claimed=False, new_generated_world=False, reused_source_inputs=True,
                        independent_base_worlds=1, new_independent_base_worlds=0,
                        cell_not_independent_of_other_seeds_repeats_or_G=True, new_policy_count=8, evaluation_model_count=9,
                        arm_order=row['arm_order'], training_seed=row['training_seed'], started_utc=pre['created_utc'],
                        finished_utc=evaluations[row['arm_order'][-1]]['finished_utc'],
                        actual_optimizer_updates_per_policy={p: STEPS for p in POLICIES},
                        actual_evaluation_forwards_per_model={m: FORWARDS for m in MODELS},
                        actual_canonical_windows_per_policy={p: 128 for p in POLICIES},
                        actual_canonical_labels_per_policy={p: 2048 for p in POLICIES},
                        final_model_weights_saved=True, model_predictions_saved=True, effect_metrics_computed=False,
                        comparison_metrics_computed=False, diagnostic_metrics_computed=False,
                        scoring_deferred_until_both_workers_locally_validated=True, awaiting_peer_and_local_audit=True,
                        parallel_pair_binding=self.load(self.sci / 'parallel_pair_binding.json'),
                        parallel_pair_binding_file=self.rec(self.sci / 'parallel_pair_binding.json'),
                        package_receipt_file=self.rec(self.sci / 'package_receipt.json'), aggregator_sha256=self.aggregator_sha,
                        prediction_provenance={m: dict(path=f'evaluation/{m}/predictions.npz',
                            source='fresh_frozen_base_evaluation' if m == 'F' else 'fresh_audited_policy_training_and_evaluation',
                            **self.rec(cell / 'evaluation' / m / 'predictions.npz')) for m in MODELS},
                        evaluation_model_state_sha256_per_model={m: evaluations[m]['evaluation_model_state_sha256'] for m in MODELS},
                        runtime_environment_per_model={m: {k: evaluations[m][k] for k in ('versions', 'platform', 'precision',
                            'cuda_device_probe', 'historical_environment_contract')} for m in MODELS},
                        arm_result_files={p: self.rec(cell / 'arms' / p / 'result.json') for p in POLICIES},
                        evaluation_result_files={m: self.rec(cell / 'evaluation' / m / 'result.json') for m in MODELS})
        wrong = mismatched(completion, constant)
        require(not wrong, 'Unscored completion differs: ' + ', '.join(wrong))
        require(not any(k in completion for k in FORBIDDEN_RESULT_KEYS), 'Completion carries score/diagnostic rows')
        start, _ = self.interval(prefix + '_completion')
        require(self.stage_times[key] and self.stage_times[key][-1][2] <= start, 'Completion precedes the last evaluation')
        require([label for label, _, _ in self.stage_times[key]] == ['preflight', 'evaluate_F'] + [
            s + p for p in row['arm_order'] for s in ('train_', 'evaluate_')], 'Cell stage sequence incomplete or out of order')
        self.completions[key] = completion

    # --------------------------------------------------------------- final
    def check_batch(self):
        batch = self.load(self.sci / 'batch_result.json')
        self.batch_record = self.rec(self.sci / 'batch_result.json')
        require(all(k in self.completions for k in self.order), 'Not every cell completion verified')
        constant = dict(status='passed', execution_id=self.config['execution_id'], experiment_id='correction_b_v01',
                        worker_id=self.worker, repeat_id=f'R{self.worker}', batch_run_id=self.run_id, batch_gpu_name=GPU,
                        world_count=CELLS, completed_worlds=CELLS, training_cells=CELLS, new_policy_count=TRAINED,
                        evaluation_model_count=EVALUATED, actual_total_optimizer_updates=TRAINED * STEPS,
                        actual_total_evaluation_forwards=EVALUATED * FORWARDS, actual_total_canonical_windows=TRAINED * 128,
                        actual_total_canonical_labels=TRAINED * 2048, actual_total_fragment_presentations=TRAINED * STEPS * BATCH,
                        final_weight_files=TRAINED, weight_bytes=TRAINED * WEIGHT_BYTES, independent_base_worlds=1,
                        new_independent_base_worlds=0, new_generated_world=False, reused_source_inputs=True,
                        independent_validation_design=False, development_only=True, statistical_confirmation_claimed=False,
                        world_order=self.order, worlds=[self.completions[k] for k in self.order],
                        parallel_pair_binding=self.load(self.sci / 'parallel_pair_binding.json'),
                        parallel_pair_binding_file=self.rec(self.sci / 'parallel_pair_binding.json'),
                        package_receipt_file=self.rec(self.sci / 'package_receipt.json'), effect_metrics_computed=False,
                        comparison_metrics_computed=False, diagnostic_metrics_computed=False,
                        all_worker_cells_validated_unscored=True, scoring_deferred_until_both_workers_locally_validated=True,
                        awaiting_peer_and_local_audit=True, final_correction_analysis=False, automatic_next_experiment=False,
                        execution_config_sha256=CONFIG_SHA[self.worker], runner_sha256=self.runner_sha,
                        aggregator_sha256=self.aggregator_sha, new_model_execution_by_aggregator=False)
        wrong = mismatched(batch, constant)
        require(not wrong, 'Unscored worker batch differs: ' + ', '.join(wrong))
        require(not any(k in batch for k in FORBIDDEN_RESULT_KEYS), 'Worker batch carries score/diagnostic rows')
        start, end = self.interval('aggregate_all_six_worker_cells')
        require(start <= utc(batch['created_utc'], 'batch') <= end, 'Batch aggregation lies outside its supervised process')
        require(all(self.interval(f'world_{i:02d}_{k}_completion')[1] <= start for i, k in enumerate(self.order, 1)),
                'Batch aggregation precedes a cell completion')
        require(utc(self.backup['copied_utc'], 'backup') >= end, 'Final backup precedes the worker aggregation')

    def check_progress(self):
        require(self.binding is not None, 'Parallel binding unavailable')
        progress = self.load(self.results / 'b_progress.json')
        wrong = mismatched(progress, dict(status='passed', run_id=self.run_id, world_count=CELLS, world_order=self.order,
                                          completed_worlds=self.order, resume_supported=False, current_stage='final_readback',
                                          execution_config_sha256=CONFIG_SHA[self.worker], independent_validation_design=False,
                                          development_only=True, statistical_confirmation_claimed=False, batch_gpu_name=GPU,
                                          worker_id=self.worker, repeat_id=f'R{self.worker}',
                                          parallel_pair_id=self.binding['pair_id'], peer_run_id=self.peer_run_id))
        require(not wrong and 'error_type' not in progress, 'Final progress record differs: ' + ', '.join(wrong))
        self.observed_gpus[progress['batch_gpu_name']] += 1

    def check_remote_weights(self):
        files, entry, backup = self.backup['files'], self.export_entry, self.backup
        require(backup['final_full_readback_passed'] is True and backup['copy_readback_passed'] is True,
                'Final full readback not recorded')
        total, shas = 0, []
        for key in self.order:
            require(key in backup['world_full_readback_passed'], 'World full readback missing: ' + key)
            for policy in POLICIES:
                rel = weight_path(key, policy)
                item = files[rel]
                require(item['bytes'] == WEIGHT_BYTES and item['source_stable_during_copy'] is True and is_hex64(item['sha256'])
                        and item['sha256'] != BASE_WEIGHT_SHA, 'Remote weight record differs or equals the frozen base: ' + rel)
                require(entry['current_inventory'].get(rel) == WEIGHT_BYTES and entry['weights'].get(rel) == dict(
                    manifest_bytes=WEIGHT_BYTES, current_bytes=WEIGHT_BYTES, manifest_sha256=item['sha256']),
                    'Current Drive inventory does not confirm weight: ' + rel)
                artifacts = self.load(self.sci / key / 'arms' / policy / 'result.json')['artifacts']
                require(artifacts.get('final_model/model.safetensors') == pin(item),
                        'Training receipt weight record differs from the final backup record: ' + rel)
                require(not (self.results / rel).exists(), 'Unexpected local weight payload: ' + rel)
                total += item['bytes']
                shas.append(item['sha256'])
        require(len(shas) == TRAINED and total == TRAINED * WEIGHT_BYTES, 'Remote weight denominator differs')
        self.weight_summary = dict(files=len(shas), bytes=total, unique_sha256=len(set(shas)))

    def check_hardware_summary(self):
        require(set(self.observed_gpus) == {GPU} and set(self.observed_drivers) == {DRIVER},
                'Observed GPU/driver records are not exclusively A100-SXM4-80GB / 580.82.07: '
                + repr(dict(gpus=dict(self.observed_gpus), drivers=dict(self.observed_drivers))))

    def check_stability(self):
        for path, wanted in ((self.results / 'backup_manifest.json', self.backup_record),
                             (self.sci / 'batch_result.json', self.batch_record),
                             (self.export_path, self.export_record)):
            require(file_record(path) == wanted, 'Payload changed during the audit: ' + self.show(path))

    def check_independence(self):
        loaded = sorted(name for name in FORBIDDEN_MODULES if name in sys.modules)
        require(not loaded, 'Production/model modules were imported: ' + ', '.join(loaded))

    # ------------------------------------------------------------------ main
    def run(self):
        started = datetime.now(timezone.utc).isoformat()
        self.section('arguments', self.check_arguments)
        self.section('configuration', self.check_configuration, needs=('arguments',))
        self.section('contract', self.check_contract, needs=('configuration',))
        self.section('release', self.check_release, needs=('configuration',))
        self.section('frozen_inputs', self.check_frozen_inputs, needs=('configuration',))
        self.section('backup_manifest', self.check_backup, needs=('configuration',))
        self.section('backup_flags', self.check_backup_flags, needs=('backup_manifest',))
        self.section('local_payloads', self.check_local_payloads, needs=('backup_manifest',))
        self.section('payload_roster', self.check_roster, needs=('backup_manifest',))
        self.section('export_index', self.check_export_index, needs=('backup_manifest',))
        self.section('package_receipt', self.check_package, needs=('release',))
        self.section('admission_binding', self.check_admission, needs=('release',))
        self.section('environment_records', self.check_environment, needs=('configuration',))
        self.section('process_records', self.check_processes, needs=('configuration',))
        self.section('engineering_gate', self.check_gate, needs=('release', 'process_records'))
        self.section('parallel_binding', self.check_binding, needs=('release', 'process_records'))
        self.section('peer_cross_check', self.check_peer, needs=('parallel_binding', 'export_index'))
        if self.sections.get('configuration') == 'passed':
            for position, key in enumerate(self.order, 1):
                self.check_cell(position, key)
        cells = tuple(f'{k}/completion' for k in self.order) or ('configuration',)
        self.section('batch_result', self.check_batch, needs=('backup_manifest', 'release', 'process_records') + cells)
        self.section('progress_record', self.check_progress, needs=('arguments', 'configuration'))
        self.section('remote_weights', self.check_remote_weights, needs=('backup_manifest', 'backup_flags', 'export_index'))
        self.section('hardware_summary', self.check_hardware_summary)
        self.section('stability', self.check_stability, needs=('backup_manifest', 'export_index', 'batch_result'))
        self.section('independence', self.check_independence)
        return self.compose(started)

    def compose(self, started):
        ok = lambda *names: all(self.sections.get(n) == 'passed' for n in names)
        cells_ok = len(self.order) == CELLS and all(ok(f'{k}/completion') for k in self.order)
        trained, evaluated = len(self.training_passed), len(self.evaluation_passed)
        completed = (ok('backup_manifest', 'backup_flags', 'local_payloads', 'payload_roster', 'process_records',
                        'batch_result', 'progress_record') and cells_ok and trained == TRAINED and evaluated == EVALUATED)
        inputs_ok = ok('frozen_inputs') and len(self.inputs_verified) == TRAINED and len(self.preflights_verified) == CELLS
        chains_ok = ok('engineering_gate') and len(self.chains_verified) == TRAINED and len(self.reloads_verified) == EVALUATED
        remote_ok = ok('remote_weights', 'export_index', 'backup_manifest', 'backup_flags') and self.weight_summary['files'] == TRAINED
        identity = dict(worker_id=self.worker, run_id=self.backup['run_id'] if self.backup else RUN_IDS.get(self.worker),
                        execution_config_sha256=self.local_sources.get('execution_config_sha256'),
                        runner_sha256=self.local_sources.get('runner_sha256'),
                        worker_aggregator_sha256=self.local_sources.get('worker_aggregator_sha256'),
                        bundle_sha256=self.rec(ROOT / 'dist' / BUNDLE_FILE)['sha256'] if (ROOT / 'dist' / BUNDLE_FILE).is_file() else None)
        backup_record = self._records.get(str(self.results / 'backup_manifest.json')) if self.results else None
        batch_record = self._records.get(str(self.sci / 'batch_result.json')) if self.sci else None
        proof = dict(schema=SCHEMA, audit_passed=False, completed_worker=completed,
                     all_actual_input_batches_verified=inputs_ok, all_serialization_reload_chains_verified=chains_ok,
                     remote_weight_current_inventory_verified=remote_ok, **identity,
                     trained_models=trained, optimizer_updates=sum(self.training_passed.values()),
                     evaluated_models=evaluated, evaluation_forwards=sum(self.evaluation_passed.values()),
                     remote_weight_files=self.weight_summary['files'], remote_weight_bytes=self.weight_summary['bytes'],
                     actual_local_weight_tensors_read=0, weight_verification_boundary=WEIGHT_BOUNDARY,
                     backup_manifest=backup_record, scientific_batch_result=batch_record)
        passed = not self.failures and completed and inputs_ok and chains_ok and remote_ok
        if passed:
            problems = self.contract_self_check(proof)
            for problem in problems:
                self.failures.append(dict(section='contract_self_check', reason=problem))
            passed = not problems
        proof['audit_passed'] = passed
        proof.update(
            status='passed_independent_local_worker_integrity' if passed else 'failed_independent_local_worker_integrity',
            created_utc=datetime.now(timezone.utc).isoformat(), audit_started_utc=started,
            failure_count=len(self.failures), failures=self.failures, sections=self.sections,
            peer_results_cross_checked=self.peer_scope == 'peer_delivery_cross_checked', peer_check_scope=self.peer_scope,
            peer_run_id=RUN_IDS.get(self.peer), peer_backup_manifest=self.peer_manifest_record,
            backup_world_lists_in_configured_world_order=self.backup_world_lists_in_world_order,
            parallel_pair_id=getattr(self, 'pair_id', None),
            inputs=dict(results=project_path(self.results or self.args['results']),
                        export_index=dict(path=project_path(self.export_path or self.args['export_index']),
                                          **(self._records.get(str(self.export_path)) or {})),
                        peer_results=project_path(self.peer_results or self.args['peer_results']),
                        ignored_local_files=getattr(self, 'ignored_local_files', [])),
            audit_script=file_record(__file__), contract=dict(path=CONTRACT, **(self._records.get(str(ROOT / CONTRACT)) or {})),
            verification_counts=dict(sorted(self.counters.items())), weights=dict(self.weight_summary, local_files_present=0,
                                                                                  local_tensors_read=0, local_bytes_read=0),
            cells=self.cell_summaries, observed_gpu_records=dict(self.observed_gpus),
            observed_driver_records=dict(self.observed_drivers),
            execution_scope=('All 96 ordered actual input fingerprints per trained model recomputed from frozen local data; '
                             'fresh models from the frozen base; gradient/state chains; serialization/reload state equality; '
                             'six unscored cells; actual GPU/driver/build records; source/package pins; mutual peer proofs; '
                             'whole non-weight payload readback; current Drive inventory. No production scorer import and '
                             'no effect- or metric-based pass criterion.'),
            evidence_boundary=EVIDENCE_BOUNDARY, prediction_values_decoded=False, metrics_computed=False,
            models_loaded=False, production_modules_imported=sorted(n for n in FORBIDDEN_MODULES if n in sys.modules),
            not_a_cryptographic_signature=True, separate_arithmetic_audit_required_after_global_analysis=True)
        return proof

    def contract_self_check(self, proof):
        problems = []
        contract = self.contract or {}
        for field in contract.get('required_true_fields', []):
            if field != 'audit_passed' and proof.get(field) is not True:
                problems.append('Required true field is not true: ' + field)
        for field in contract.get('required_identity_fields', []):
            value = proof.get(field)
            if field == 'worker_id':
                ok = value == self.worker
            elif field == 'run_id':
                ok = value == self.run_id
            else:
                ok = is_hex64(value)
            if not ok:
                problems.append('Identity field malformed: ' + field)
        for field in contract.get('required_payload_records', []):
            value = proof.get(field)
            if not (isinstance(value, dict) and is_int(value.get('bytes')) and is_hex64(value.get('sha256'))):
                problems.append('Payload record malformed: ' + field)
        for field, wanted in contract.get('required_per_worker_counts', {}).items():
            if proof.get(field) != wanted or not is_int(proof.get(field)):
                problems.append(f'Count differs: {field}={proof.get(field)!r} expected {wanted!r}')
        if proof['actual_local_weight_tensors_read'] != 0 or not proof['weight_verification_boundary'].strip():
            problems.append('Weight reporting differs')
        if proof['execution_config_sha256'] != CONFIG_SHA[self.worker] or proof['runner_sha256'] != getattr(self, 'runner_sha', None) \
                or proof['worker_aggregator_sha256'] != getattr(self, 'aggregator_sha', None) \
                or proof['bundle_sha256'] != getattr(self, 'bundle_sha', None):
            problems.append('Identity fields differ from the frozen release pins')
        return problems


def run_audit(worker, results, export_index, peer_results=None):
    """Return the proof dictionary; never raises for evidence problems."""
    audit = WorkerAudit(worker, results, export_index, peer_results)
    try:
        return audit.run()
    except Exception as exc:  # defensive: an auditor bug must still produce a failed proof
        audit.failures.append(dict(section='audit_internal_error', reason=f'{type(exc).__name__}: {exc}',
                                   traceback=traceback.format_exc()[-2000:]))
        return dict(schema=SCHEMA, audit_passed=False, completed_worker=False, all_actual_input_batches_verified=False,
                    all_serialization_reload_chains_verified=False, remote_weight_current_inventory_verified=False,
                    worker_id=worker, run_id=RUN_IDS.get(worker), actual_local_weight_tensors_read=0,
                    weight_verification_boundary=WEIGHT_BOUNDARY, status='failed_independent_local_worker_integrity',
                    failures=audit.failures, sections=audit.sections, created_utc=datetime.now(timezone.utc).isoformat())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--worker', type=int, choices=(1, 2), required=True)
    parser.add_argument('--results', type=Path, required=True, help='Local non-weight copy of this worker run folder')
    parser.add_argument('--export-index', type=Path, required=True, help='Drive export index JSON')
    parser.add_argument('--output', type=Path, required=True, help='New proof JSON path (never overwritten)')
    parser.add_argument('--peer-results', type=Path, help='Local copy of the peer worker run folder (reciprocity check)')
    args = parser.parse_args(argv)
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        print('Refusing to overwrite existing proof: ' + str(output), file=sys.stderr)
        return 2
    if not output.parent.is_dir() or output.parent.resolve() != output.parent:
        print('Output directory missing or redirected: ' + str(output.parent), file=sys.stderr)
        return 2
    for folder in (args.results, args.peer_results):
        if folder is not None and output.is_relative_to(folder.absolute()):
            print('Refusing to write the proof inside a delivery folder: ' + str(output), file=sys.stderr)
            return 2
    proof = run_audit(args.worker, args.results, args.export_index, args.peer_results)
    text = json.dumps(proof, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with open(output, 'x', encoding='utf-8') as stream:
        stream.write(text)
    print(json.dumps(dict(output=str(output), audit_passed=proof['audit_passed'], worker_id=proof['worker_id'],
                          run_id=proof.get('run_id'), failure_count=len(proof.get('failures', [])),
                          first_failures=[f"{f['section']}: {f['reason']}" for f in proof.get('failures', [])[:8]]),
                     indent=2, ensure_ascii=False))
    return 0 if proof['audit_passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
