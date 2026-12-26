#!/usr/bin/env python3
"""Independent local integrity proof for one completed block-1 worker (real_exposure_v01).

Block 1: controlled exposure of real Wikipedia en/de page-pair windows to the full Chronos-2 base
(autogluon/chronos-2 @ 60088152...). Per worker: four worlds; per world the frozen base F is
evaluated and five policies (C, Z, Z_complement, R, L) are trained fresh from the frozen base
(96 audited AdamW updates, batch 8) and evaluated (24 forwards of 8 contexts). This proof is meant
to pass for both workers before any saved prediction value is decoded or any block-1 scoring runs.
There is no protocol audit-contract file for block 1; the field contract is built into this script
(FIELD_CONTRACT) and self-checked.

Independence and scope
* Standard library + NumPy only. No import of run_real_exposure_v01, aggregate_real_exposure_worker_v01,
  real_exposure_scoring_v01, analyze_real_exposure_v01 (or their legacy/runtime helpers), Torch or
  safetensors; no model loading, training or inference.
* No effect, contrast or metric computation and no effect- or metric-based pass criterion. Saved
  prediction values are never decoded: only the .npy header inside each predictions.npz is parsed.
* All 96 ordered input-batch fingerprints of every trained model are recomputed here from the frozen
  local training arrays and frozen schedules, and the 24 evaluation context fingerprints of every
  evaluated model from the frozen evaluation arrays. The array fingerprint *definition* (SHA-256 over
  dtype name + JSON shape + C-order bytes) necessarily matches the runtime's; the implementation is local.
* Frozen assignments, schedules and training seeds are also recomputed from the design master-seed rules.
* The 20 final weight payloads are remote-only: zero local weight tensors are read.
* Every failed check is written into the proof (audit_passed false plus reasons); evidence is never
  repaired. The output is created once and never overwritten.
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
import re
import sys
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'real_exposure_worker_independent_integrity_v01'
EXPERIMENT_ID = 'real_exposure_v01'
CONFIGS = {1: 'protocol/real_exposure_execution_v01_worker1.json',
           2: 'protocol/real_exposure_execution_v01_worker2.json'}
CONFIG_SHA = {1: 'd418f58c19a7e197b5fd9737cb7bcfcd7f958e8b6392b5d926e201fb2d7277cb',
              2: 'eaedf5c8e55bc14b8a532efaf20bb7e4fe73e9ebd511380f1d018eda1497fbe2'}
DESIGN = 'protocol/real_exposure_design_v01.json'
DESIGN_SHA = '415442d72b1fe651e0b6aaec57c76dc3d97f93f3fe51857a66c654800c23fd0e'
AMENDMENT = 'protocol/real_exposure_design_v01_amendment_a.json'
AMENDMENT_SHA = '6ce89929ddc9b9b3ca3783438f5a735febedd239056fbc80ba18ca73d031a338'
DATA_DIR = 'data/controlled/real_exposure_v01'
DATA_MANIFEST = DATA_DIR + '/manifest.json'
DATA_SHA = '543e7286203f2b9e4a1049cc42086c9a33d044950b383e2aedfc0130df575fc3'
DATA_BUILDER_SHA = 'a0b7220c7eb692e38dc1e30159c610a24c003f1445d19491f507537baee6aa3a'
INPUT_VERIFICATION = 'evidence/REAL_EXPOSURE_INPUT_VERIFICATION_v01.json'
BASE_FINGERPRINT = 'evidence/REAL_EXPOSURE_BASE_FINGERPRINT_v01.json'
BUNDLE_MANIFEST = 'dist/real_exposure_bundle_manifest_v01.json'
BUNDLE_FILE = 'pretraining_exposure_real_exposure_v01.zip'
BUNDLE_SHA = '9f1902343e1ef843c219b5ac349776276c37e4e1da4e134ee141c11003703a06'
DRIVE_READBACK_DIR = 'evidence/real_exposure_drive_readback_v01'
DELIVERY_RECORD = 'evidence/REAL_EXPOSURE_RESULT_DOWNLOAD_v01.json'
RUNNER = 'scripts/run_real_exposure_v01.py'
AGGREGATOR = 'scripts/aggregate_real_exposure_worker_v01.py'
SCORER = 'scripts/real_exposure_scoring_v01.py'
ANALYZER = 'scripts/analyze_real_exposure_v01.py'
GATE_SCRIPT = 'scripts/smoke_real_exposure_cuda_v01.py'
RUNTIME_SCRIPT = 'scripts/controlled_training_cuda_runtime.py'
LEGACY_RUNNER = 'scripts/run_controlled_replication_world_v01.py'
RUN_IDS = {1: 'real_exposure_v01_worker1_20261106T140034_436867Z',
           2: 'real_exposure_v01_worker2_20261106T140142_998241Z'}
EXPORT_SCHEMA = 'real_exposure_nonweight_export_v01'
POLICIES = ('C', 'Z', 'Z_complement', 'R', 'L')
MODELS = ('F',) + POLICIES
PERIODS = ('pre', 'post_near', 'post_far')
WORKER_WORLDS = {1: (1, 2, 3, 4), 2: (5, 6, 7, 8)}
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
MIN_DRIVER_MAJOR = 580
HISTORICAL_DRIVER = '580.82.07'
MODEL_ID = 'autogluon/chronos-2'
REVISION = '60088152a34e242427b44c3100014473a0157d53'
BASE_SHA = 'f0bbb6385210732175906dc4b13db750cb061fef068b60f388f43241d0ec762e'
BASE_WEIGHT_SHA = 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
BASE_CONFIG_SHA = 'ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031'
WEIGHT_BYTES = 477930472
BASE_ARTIFACTS = {'config.json': {'bytes': 1067, 'sha256': BASE_CONFIG_SHA},
                  'model.safetensors': {'bytes': WEIGHT_BYTES, 'sha256': BASE_WEIGHT_SHA}}
MODEL_PIN = dict(id=MODEL_ID, revision=REVISION, expected_initial_state_sha256=BASE_SHA, artifacts=BASE_ARTIFACTS,
                 native_quantiles=21, prediction='native 0.5 quantile')
WEIGHT_MIN_BYTES = 50_000_000
TENSORS = 170
NATIVE_QUANTILES = 21
STEPS, BATCH, CONTEXT, HORIZON, FRAGMENTS, UNITS, FORWARDS, ROUNDS = 96, 8, 128, 16, 256, 64, 24, 3
STRATA, PROBE_OFFSET = 4, 192
WORLDS, TRAINED, EVALUATED = 4, 20, 24
EXPOSED_UNITS = {'C': 0, 'Z': 32, 'Z_complement': 32, 'R': 32, 'L': 8}
SATURATION = {'C': 0.0, 'Z': 0.5, 'Z_complement': 0.5, 'R': 0.5, 'L': 0.125}
CANONICAL_DOSE = {p: ROUNDS * n for p, n in EXPOSED_UNITS.items()}
WORKER_CANONICAL = WORLDS * sum(CANONICAL_DOSE.values())
FRAGMENT_KINDS = ['background'] * 64 + ['early_history'] * 64 + ['internal_pre_context'] * 64 + ['probe_slot'] * 64
SCHEDULE_KEYS = {'policy', 'world', 'fragments', 'batches', 'rounds', 'batch_size', 'fragment_kinds', 'probe_slot_exposed'}
EVALUATION_KEYS = ('pre_context', 'pre_target', 'post_near_context', 'post_near_target', 'post_far_context',
                   'post_far_target', 'scale_lag7_fixed_pre_context')
METADATA_KEYS = {'world', 'world_key', 'units', 'reserve_pages', 'training_seed', 'periods', 'windows', 'policies',
                 'evaluation_sha256', 'assignments_sha256'}
POLICY_ORDER_RULE = ('canonical order (C, Z, Z_complement, R, L) rotated left by (world - 1) mod 5; '
                     'fixed before any result')
COHORT_ROLE = 'prospective_real_data_controlled_exposure_block1'
GATE_SEED = 73190421
GATE_PURPOSE = 'Engineering-only CUDA training gate for block 1; full Chronos-2; independent synthetic background data'
GATE_FILES_IN_RECEIPT = ('result.json', 'audit.json', 'intended_schedule.json', 'engineering_background.npz')
TORCH_PIN = 'torch==2.15.0+cu132'
TORCH_WHEEL_SHA = '84936484ed0a2e55fc89f29c7e580be2eff4fb4c9c2c46c88849cf8062281f96'
REQUIRED_PACKAGES = {'torch': '2.15.0+cu132', 'chronos-forecasting': '2.3.2', 'transformers': '5.22.1',
                     'accelerate': '1.15.0', 'numpy': '2.5.4'}
GATE_VERSIONS = {'chronos-forecasting': '2.3.2', 'transformers': '5.22.1', 'accelerate': '1.15.0',
                 'torch': '2.15.0+cu132'}
INSTALL_PACKAGES = ['chronos-forecasting==2.3.2', 'transformers==5.22.1', 'accelerate==1.15.0', 'numpy==2.5.4',
                    'pandas==3.1.0', 'einops==0.8.2', 'huggingface-hub==2.4.0', 'safetensors==0.8.0']
MANAGED_PYTHON = 'cpython-3.12.11-linux-x86_64-gnu'
PHASES = ('drawn', 'training_step_entered', 'forward_attempted', 'finite_native_training_loss',
          'backward_completed', 'finite_gradients_before_optimizer', 'raw_optimizer_step_attempted',
          'raw_optimizer_step_returned', 'update_completed')
HASH_KEYS = ('context_hash', 'target_hash', 'full_window_hash', 'context_mask_hash', 'target_mask_hash',
             'future_covariates_hash', 'group_ids_hash')
LEDGER_COUNTERS = ('drawn_batches', 'training_steps_entered', 'forward_attempted', 'backward_completed',
                   'raw_optimizer_step_attempted', 'raw_optimizer_step_returned', 'update_completed')
LEDGER_KEYS = {'status', 'created_utc', 'metadata', 'intended_batches', 'events', 'actual_consumed_training_examples',
               'resume_supported', 'scientific_effect_experiment', 'updated_utc',
               'elapsed_seconds_including_audit'} | set(LEDGER_COUNTERS)
EVENT_IDENTITY_KEYS = ('arm', 'world_id', 'policy_id', 'world_key', 'worker_id', 'execution_config_sha256')
IDENTITY_KEYS = ('config_sha256', 'execution_config_sha256', 'runner_sha256', 'design_sha256', 'amendment_sha256',
                 'data_manifest_sha256', 'experiment_id', 'execution_id', 'worker_id', 'part_id', 'world', 'world_key',
                 'world_id', 'new_generated_world', 'real_data_world', 'cohort_role', 'prospective_frozen_design',
                 'development_only', 'statistical_confirmation_claimed', 'base_model_id', 'base_revision',
                 'base_initial_state_sha256', 'training_seed')
RUNTIME_KEYS = ('versions', 'platform', 'precision', 'cuda_device_probe', 'historical_environment_contract')
TRAIN_RESULT_KEYS = set(IDENTITY_KEYS) | set(RUNTIME_KEYS) | {
    'status', 'created_utc', 'arm', 'policy_id', 'evaluation_arrays_loaded', 'effect_metrics_computed',
    'actual_verified_optimizer_updates', 'actual_forward_calls', 'actual_consumed_training_examples', 'configuration',
    'resume_supported', 'optimizer_checkpoint_saved', 'hard_timeout_seconds', 'parameter_count',
    'trainable_parameter_count', 'training_elapsed_seconds_including_audit', 'actual_dose', 'base_final_state_sha256',
    'base_all_state_unchanged', 'clone_final_state_sha256', 'artifacts', 'final_weights_serialization_verified',
    'peak_cuda_allocated_bytes', 'peak_cuda_reserved_bytes', 'finished_utc', 'elapsed_seconds'}
EVAL_RESULT_KEYS = set(IDENTITY_KEYS) | set(RUNTIME_KEYS) | {
    'status', 'created_utc', 'arm', 'policy_id', 'effect_metrics_computed', 'model_predictions_saved',
    'actual_forward_calls', 'independent_univariate_inputs', 'model_origin', 'training_result', 'hard_timeout_seconds',
    'prediction_shape', 'native_prediction_dtype', 'evaluation_model_state_sha256', 'model_state_unchanged',
    'peak_cuda_allocated_bytes', 'peak_cuda_reserved_bytes', 'artifacts', 'finished_utc', 'elapsed_seconds'}
EVAL_STATE_KEYS = set(IDENTITY_KEYS) | {'status', 'policy_id', 'sha256', 'state_unchanged', 'native_quantiles',
                                        'prediction_shape', 'native_prediction_dtype', 'forward_calls',
                                        'independent_univariate_inputs', 'cross_learning', 'period_order'}
PREDICTION_AUDIT_KEYS = set(IDENTITY_KEYS) | {'status', 'policy_id', 'events', 'forward_calls', 'independent_inputs',
                                              'cross_learning', 'period_order'}
FORWARD_EVENT_KEYS = set(EVENT_IDENTITY_KEYS) | {'utc', 'input_start', 'input_end_exclusive', 'device', 'group_ids',
                                                 'group_ids_dtype', 'num_output_patches', 'context_hash',
                                                 'group_ids_hash', 'future_covariates_hash', 'input_count'}
PREFLIGHT_KEYS = set(IDENTITY_KEYS) | {
    'status', 'created_utc', 'batch_run_id', 'batch_gpu_name', 'gate_batch_run_id', 'gate_result_relative_path',
    'gate_receipt', 'arm_order', 'policy_order_rule', 'policies', 'intended_batches',
    'intended_evaluation_context_hashes', 'evaluation_period_order', 'world_metadata_file', 'evaluation_arrays_loaded',
    'evaluation_load_scope', 'actual_training_updates', 'model_predictions_generated', 'scientific_effects_computed',
    'effect_metrics_computed'}
COMPLETION_KEYS = set(IDENTITY_KEYS) | {
    'status', 'batch_run_id', 'batch_gpu_name', 'independent_unit', 'new_policy_count', 'evaluation_model_count',
    'arm_order', 'policy_order_rule', 'started_utc', 'finished_utc', 'actual_optimizer_updates_per_policy',
    'actual_evaluation_forwards_per_model', 'actual_canonical_windows_per_policy', 'actual_canonical_labels_per_policy',
    'final_weight_files', 'final_model_weights_saved', 'model_predictions_saved', 'effect_metrics_computed',
    'comparison_metrics_computed', 'scoring_deferred_until_both_workers_locally_validated',
    'awaiting_peer_and_local_audit', 'preflight_file', 'aggregator_sha256', 'prediction_provenance',
    'evaluation_model_state_sha256_per_model', 'runtime_environment_per_model', 'arm_result_files',
    'evaluation_result_files'}
BATCH_KEYS = {
    'status', 'execution_id', 'experiment_id', 'worker_id', 'batch_run_id', 'batch_gpu_name', 'created_utc',
    'world_count', 'completed_worlds', 'world_order', 'new_policy_count', 'evaluation_model_count',
    'actual_total_optimizer_updates', 'actual_total_evaluation_forwards', 'actual_total_canonical_windows',
    'actual_total_canonical_labels', 'actual_total_fragment_presentations', 'final_weight_files', 'weight_bytes',
    'worlds', 'independent_unit', 'prospective_frozen_design', 'statistical_confirmation_claimed',
    'effect_metrics_computed', 'comparison_metrics_computed', 'all_worker_worlds_validated_unscored',
    'scoring_deferred_until_both_workers_locally_validated', 'awaiting_peer_and_local_audit',
    'automatic_next_experiment', 'execution_config_sha256', 'runner_sha256', 'aggregator_sha256',
    'new_model_execution_by_aggregator'}
PROGRESS_KEYS = {'status', 'run_id', 'worker_id', 'world_count', 'world_order', 'completed_worlds', 'resume_supported',
                 'execution_config_sha256', 'prospective_frozen_design', 'statistical_confirmation_claimed',
                 'batch_gpu_name', 'pairing_handshake', 'budget_semantics', 'current_world', 'current_stage',
                 'elapsed_seconds'}
BACKUP_KEYS = {'run_id', 'copied_utc', 'files', 'scientific_stage_attempted', 'scientific_training_started',
               'actual_scientific_counts', 'planned_world_count', 'planned_trained_models', 'completed_worlds',
               'world_full_readback_passed', 'scientific_result_passed', 'copy_readback_passed', 'execution_complete',
               'worker_id', 'effect_metrics_computed', 'awaiting_peer_and_local_audit', 'final_full_readback_passed',
               'source_snapshot_scope', 'resume_supported'}
RECEIPT_KEYS = {'zip', 'source_files', 'run_id', 'scope', 'scientific_C_E_experiment', 'cuda_execution_verified'}
SETUP_PROCESS_KEYS = {'label', 'command', 'timeout_seconds', 'status', 'started_utc', 'scientific_C_E_experiment', 'pid',
                      'elapsed_seconds', 'returncode', 'independent_deadline_fired', 'finished_utc'}
SCIENCE_PROCESS_KEYS = SETUP_PROCESS_KEYS | {'effective_timeout_seconds', 'batch_absolute_deadline_monotonic'}
PLATFORM_KEYS = {'python', 'platform', 'cuda_device_name', 'capability', 'compiled_cuda', 'system', 'machine'}
CONTRACT_KEYS = {'cuda_device_name', 'batch_gpu_name', 'capability', 'driver_version', 'device_count',
                 'historical_driver', 'driver_matches_historical', 'accepted', 'driver_compatibility_gate_passed',
                 'bitwise_common_random_numbers_verified'}
FAILURE_KEYS = ('error_type', 'error_message', 'traceback', 'partial_training_may_exist',
                'partial_training_state_may_exist', 'incomplete_batch_not_scientific_success')
FORBIDDEN_RESULT_KEYS = ('scaled_mae', 'mae', 'tau', 'sigma_X', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near',
                         'sigma_XT_far', 'DE', 'records', 'pairs', 'summary', 'estimands', 'lambdas', 'captured_shares',
                         'identity_checks', 'losses', 'metrics', 'scores', 'score', 'comparison_rows', 'diagnostic_rows')
DOSE_SCOPE = ('Only committed optimizer updates counted; canonical = an evaluation pre target in its probe slot '
              'under this policy')
EVAL_LOAD_SCOPE = 'Frozen real-data provenance, exact exposure/leak and fixed-scale checks only; no scoring'
ROOT_FILES = ('package_receipt.json', 'preinstall_environment.json', 'training_python.json', 'torch_install_report.json',
              'torch_constraint.txt', 'packages_install_report.json', 'engineering_gate_summary.json',
              'real_exposure_progress.json')
GATE_FILES = ('result.json', 'audit.json', 'intended_schedule.json', 'engineering_background.npz',
              'base_initial_state.json', 'base_final_state.json', 'clone_final_state.json')
CELL_FILES = ('preflight.json', 'gate_receipt.json', 'completion.json', 'result.json')
ARM_FILES = ('result.json', 'audit.json', 'intended_schedule.json', 'base_initial_state.json',
             'base_final_state.json', 'clone_final_state.json', 'final_model/config.json',
             'final_model/model.safetensors')
EVAL_ARTIFACTS = ('predictions.npz', 'prediction_audit.json', 'evaluation_state.json', 'evaluation_model_state.json')
SETUP_STAGES = (('00a_bootstrap_uv', 300), ('00b_install_python312', 600), ('01_create_venv', 180),
                ('02_install_torch', 1800), ('03_install_packages', 1800), ('04_pip_check', 120),
                ('05_pip_freeze', 120), ('06_cuda_environment_check', 120), ('07_download_pinned_model', 900),
                ('08_engineering_b8_gate', 300))
FINAL_AGGREGATE = 'aggregate_worker_unscored'
NOTEBOOK_LITERALS = ('ZIP_NAME', 'MANIFEST_NAME', 'WORKER_ID', 'EXPECTED_WORLD_KEYS', 'ARMS', 'ALLOWED_GPUS',
                     'CANONICAL_WINDOWS', 'EXEC_CONFIG_RELATIVE', 'RUNNER_RELATIVE', 'AGGREGATOR_RELATIVE', 'RUN_PREFIX',
                     'UV_BOOTSTRAP_CODE', 'CREATE_TRAINING_ENV_CODE', 'TORCH_PIN', 'TORCH_SHA', 'PACKAGES',
                     'CUDA_CHECK', 'DOWNLOAD_CODE', 'EXPECTED_CONFIG_SHA256', 'EXPECTED_BASE_SHA256')
FORBIDDEN_MODULES = ('run_real_exposure_v01', 'aggregate_real_exposure_worker_v01', 'real_exposure_scoring_v01',
                     'analyze_real_exposure_v01', 'run_controlled_replication_world_v01',
                     'controlled_training_cuda_runtime', 'smoke_real_exposure_cuda_v01', 'torch', 'safetensors',
                     'transformers', 'chronos')
PRECISION = dict(dtype='float32', matmul_tf32=False, cudnn_tf32=False, cudnn_benchmark=False,
                 exact_bitwise_reproducibility_claimed=False)
CUDA_SETTINGS = dict(matmul_tf32=False, cudnn_tf32=False, cudnn_benchmark=False,
                     float32_matmul_precision='highest', exact_bitwise_reproducibility_claimed=False)
IGNORED_LOCAL_NAMES = ('.DS_Store',)
FIELD_CONTRACT = dict(
    source='built into scripts/audit_real_exposure_worker_v01.py (no protocol audit-contract file exists for block 1)',
    required_true_fields=['audit_passed', 'completed_worker', 'all_actual_input_batches_verified',
                          'all_serialization_reload_chains_verified', 'remote_weight_current_inventory_verified'],
    required_identity_fields=['worker_id', 'run_id', 'execution_config_sha256', 'runner_sha256',
                              'worker_aggregator_sha256', 'bundle_sha256'],
    required_payload_records=['backup_manifest', 'scientific_batch_result'],
    required_per_worker_counts=dict(trained_models=TRAINED, optimizer_updates=TRAINED * STEPS,
                                    evaluated_models=EVALUATED, evaluation_forwards=EVALUATED * FORWARDS,
                                    remote_weight_files=TRAINED, remote_weight_bytes=TRAINED * WEIGHT_BYTES),
    required_weight_reporting=['actual_local_weight_tensors_read', 'weight_verification_boundary'])
WEIGHT_BOUNDARY = (
    'All 20 final model.safetensors payloads of this worker are remote-only and absent locally; this audit read '
    'and decoded 0 local weight tensors and 0 weight bytes. Their existence and exact size (477930472 bytes each, '
    '9558609440 bytes in total) rest on the export index current Drive inventory, measured in Colab without reading '
    'weight bytes; their byte identity rests on the backup-manifest SHA-256 (required here to equal each training '
    'receipt artifact record, the unscored world completion record and the export index manifest_sha256, to be '
    'distinct across the 20 models, and to differ from the frozen base model file SHA-256 ddcda3c7...) together '
    'with the recorded Colab final full-byte readback flag. Tensor content is established only through '
    'runtime-recorded evidence that this audit checked for continuity and equality: '
    'final_weights_serialization_verified per training receipt, the committed update-state chain from the frozen '
    'base fingerprint f0bbb638... to each clone_final_state manifest, and the evaluation reload state manifest whose '
    '170 per-tensor records equal the trained clone_final_state records. None of these per-tensor hashes was '
    'recomputed from weight bytes.')
EVIDENCE_BOUNDARY = (
    'Timestamps, process records, GPU/driver/package records, gradients, losses and state hashes are records written '
    'by this worker\'s Colab session; this audit verifies their completeness, pins, ordering and mutual consistency '
    'and recomputes every input fingerprint it can from frozen local data, but it is not an independent live '
    'observation of the remote execution. Physical GPU identity is not controlled. Prediction values were not '
    'decoded and no effect, contrast or metric was computed.')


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


def driver_major(value):
    require(isinstance(value, str) and value, 'Malformed NVIDIA driver version: ' + repr(value))
    try:
        return int(value.split('.')[0])
    except ValueError:
        raise AuditFailure('Malformed NVIDIA driver version: ' + repr(value)) from None


def safe_join(root, relative):
    require(isinstance(relative, str) and relative and not relative.startswith('/') and '\\' not in relative,
            'Unsafe payload path: ' + repr(relative))
    parts = PurePosixPath(relative).parts
    require(all(part not in ('', '.', '..') for part in parts), 'Unsafe payload path: ' + relative)
    path = Path(root).joinpath(*parts)
    require(path.resolve() == path, 'Redirected payload path: ' + relative)
    return path


def load_npz(path, fields):
    require(Path(path).is_file() and not Path(path).is_symlink(), 'Missing frozen array archive: ' + str(path))
    with np.load(path, allow_pickle=False) as archive:
        require(sorted(archive.files) == sorted(fields), 'Unexpected array fields in ' + str(path))
        return {name: archive[name].copy() for name in archive.files}


def policy_order(world):
    shift = (int(world) - 1) % len(POLICIES)
    return list(POLICIES[shift:] + POLICIES[:shift])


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


def exact_hits(fragments, targets):
    """Every (fragment, start, period, unit) where a 16-value window equals a target row byte-for-byte."""
    index = {}
    for period, rows in targets.items():
        for unit, row in enumerate(np.ascontiguousarray(rows, dtype=np.float32)):
            index.setdefault(row.tobytes(), []).append((period, unit))
    hits = []
    for fragment_id, row in enumerate(np.ascontiguousarray(fragments, dtype=np.float32)):
        for start in range(row.shape[0] - HORIZON + 1):
            for period, unit in index.get(row[start:start + HORIZON].tobytes(), ()):
                hits.append((fragment_id, start, period, unit))
    return hits


def seed_rng(*key):
    return np.random.default_rng(np.random.SeedSequence(list(key)))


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


def notebook_literals(payload, label):
    """Pinned top-level literal assignments of the released notebook, parsed (never executed)."""
    notebook = parse_json(payload, label)
    cells = notebook.get('cells') if isinstance(notebook, dict) else None
    require(isinstance(cells, list) and cells, 'Notebook has no cells: ' + label)
    found = {}
    for cell in cells:
        if not isinstance(cell, dict) or cell.get('cell_type') != 'code':
            continue
        source = cell.get('source', '')
        source = ''.join(source) if isinstance(source, list) else source
        require(isinstance(source, str), 'Notebook cell source malformed: ' + label)
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise AuditFailure(f'Notebook code cell does not parse ({label}): {exc}') from None
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in NOTEBOOK_LITERALS):
                name = node.targets[0].id
                require(name not in found, 'Notebook assigns a pinned literal twice: ' + name)
                try:
                    found[name] = ast.literal_eval(node.value)
                except (ValueError, TypeError, SyntaxError):
                    raise AuditFailure('Notebook pinned value is not a literal: ' + name) from None
    missing = sorted(set(NOTEBOOK_LITERALS) - set(found))
    require(not missing, 'Notebook lacks pinned literal(s): ' + ', '.join(missing))
    return found


def last_json_line(text, label):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    require(lines, 'Empty stage log: ' + label)
    return parse_json(lines[-1].encode(), 'last line of ' + label)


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


def mismatched(actual, expected):
    return sorted(k for k, v in expected.items() if not isinstance(actual, dict) or actual.get(k) != v)


def key_problems(actual, expected, label):
    require(isinstance(actual, dict), 'Record is not an object: ' + label)
    extra, missing = sorted(set(actual) - set(expected)), sorted(set(expected) - set(actual))
    require(not extra and not missing, f'Record fields differ ({label}): extra {extra[:6]}; missing {missing[:6]}')


class WorkerAudit:
    def __init__(self, worker, results, export_index, peer_results=None):
        self.worker = worker
        self.peer = 3 - worker if worker in (1, 2) else None
        self.args = dict(results=results, export_index=export_index, peer_results=peer_results)
        self.results = self.sci = self.export_path = self.peer_results = None
        self.run_id, self.peer_run_id = RUN_IDS.get(worker), RUN_IDS.get(self.peer)
        self.failures, self.sections, self._records = [], {}, {}
        self.config = self.peer_config = self.design = self.data_manifest = self.notebook = None
        self.order, self.worlds, self.identity, self.training = [], {}, {}, {}
        self.inputs, self.intervals, self.stage_times, self.completions = {}, {}, {}, {}
        self.training_passed, self.evaluation_passed = {}, {}
        self.inputs_verified, self.chains_verified, self.reloads_verified = set(), set(), set()
        self.preflights_verified = set()
        self.world_summaries, self.clone_states, self.model_configs = {}, {}, {}
        self.weight_paths = set()
        self.backup = self.backup_record = self.batch_record = self.export_record = None
        self.export = self.export_entry = None
        self.observed_gpus, self.observed_drivers = Counter(), Counter()
        self.weight_summary = dict(files=0, bytes=0, unique_sha256=0)
        self.counters = Counter()
        self.base_tensors = self.base_elements = self.gate_result = self.native_quantiles = None
        self.bound_gpu = self.bound_driver = self.host_python = None
        self.peer_scope, self.peer_manifest_record, self.peer_gpu = 'not_checked', None, None
        self.delivery_scope = 'not_checked'
        self.bundle_manifest = self.bundle_sha = self.runner_sha = self.aggregator_sha = None
        self.local_sources, self.ignored_local_files, self.seed_rule_summary = {}, [], {}
        self.process_labels = []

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

    def no_failure_fields(self, record, label):
        present = [k for k in FAILURE_KEYS if isinstance(record, dict) and k in record]
        require(not present, f'Record carries failure fields ({label}): ' + ', '.join(present))

    def runtime(self, result, label):
        environment = self.config['environment']
        require(result.get('versions') == REQUIRED_PACKAGES == environment['required_packages'],
                'Recorded package versions differ: ' + label)
        platform, contract, probe = result['platform'], result['historical_environment_contract'], result['cuda_device_probe']
        gpu, driver = platform.get('cuda_device_name'), contract.get('driver_version')
        self.observed_gpus[gpu] += 1
        self.observed_drivers[driver] += 1
        require(set(platform) == PLATFORM_KEYS and platform['python'] == '3.12.11' and platform['system'] == 'Linux'
                and platform['machine'] == 'x86_64' and gpu in ALLOWED_GPUS
                and platform['compiled_cuda'] == environment['torch_cuda'] == '13.2'
                and platform['capability'] == [8, 0], 'Recorded platform/GPU differs: ' + label)
        require(set(contract) == CONTRACT_KEYS and contract['cuda_device_name'] == contract['batch_gpu_name'] == gpu
                and contract['capability'] == [8, 0] and driver_major(driver) >= MIN_DRIVER_MAJOR
                and contract['device_count'] == environment['device_count'] == 1
                and contract['historical_driver'] == environment['historical_driver'] == HISTORICAL_DRIVER
                and contract['driver_matches_historical'] is (driver == HISTORICAL_DRIVER)
                and contract['accepted'] is True and contract['driver_compatibility_gate_passed'] is True
                and contract['bitwise_common_random_numbers_verified'] is False,
                'Recorded GPU/driver contract differs: ' + label)
        require(probe.get('arithmetic_probe_passed') is True and probe.get('driver_versions') == [driver],
                'Recorded CUDA probe/driver differs: ' + label)
        require(result['precision'] == PRECISION, 'Recorded precision settings differ: ' + label)

    def verify_state(self, path, expected_sha=None):
        state = self.load(path)
        require(isinstance(state, dict) and set(state) == {'sha256', 'tensor_count', 'tensors'},
                'State manifest fields differ: ' + self.show(path))
        tensors = state['tensors']
        require(isinstance(tensors, dict) and state['tensor_count'] == len(tensors) == TENSORS,
                'State manifest tensor count differs: ' + self.show(path))
        require(state_digest(tensors) == state['sha256'] and (expected_sha is None or state['sha256'] == expected_sha),
                'State manifest aggregate fingerprint differs: ' + self.show(path))
        for item in tensors.values():
            require(isinstance(item, dict) and set(item) == {'shape', 'dtype', 'sha256'} and item['dtype'] == 'float32'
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
        pattern = r'^real_exposure_v01_worker%d_\d{8}T\d{6}_\d{6}Z$'
        require(re.match(pattern % self.worker, self.run_id) and re.match(pattern % self.peer, self.peer_run_id),
                'Pinned run identities are malformed')

    def check_configuration(self):
        w, peer = self.worker, self.peer
        for i in (1, 2):
            require(self.rec(ROOT / CONFIGS[i])['sha256'] == CONFIG_SHA[i], 'Frozen execution config changed: ' + CONFIGS[i])
        for path, digest in ((DESIGN, DESIGN_SHA), (AMENDMENT, AMENDMENT_SHA), (DATA_MANIFEST, DATA_SHA)):
            require(self.rec(ROOT / path)['sha256'] == digest, 'Frozen design input changed: ' + path)
        cfg, peer_cfg = self.load(ROOT / CONFIGS[w]), self.load(ROOT / CONFIGS[peer])
        design, amendment, data = self.load(ROOT / DESIGN), self.load(ROOT / AMENDMENT), self.load(ROOT / DATA_MANIFEST)
        self.config, self.peer_config, self.design, self.data_manifest = cfg, peer_cfg, design, data
        keys = [f'world_{n:02d}' for n in WORKER_WORLDS[w]]
        peer_keys = [f'world_{n:02d}' for n in WORKER_WORLDS[peer]]
        require(cfg['experiment_id'] == EXPERIMENT_ID and cfg['worker_id'] == w and cfg['part_id'] == w
                and cfg['execution_id'] == f'real_exposure_execution_v01_worker{w}'
                and cfg['run_prefix'] == f'real_exposure_v01_worker{w}_' and self.run_id.startswith(cfg['run_prefix'])
                and cfg['pairing_handshake'] is False and cfg['peer_config'] == CONFIGS[peer]
                and cfg['output_root'] == 'evidence/controlled_scientific' and cfg['cohort_role'] == COHORT_ROLE
                and cfg['prospective_frozen_design'] is True and cfg['development_only'] is False
                and cfg['statistical_confirmation_claimed'] is False
                and peer_cfg['worker_id'] == peer and peer_cfg['world_order'] == peer_keys
                and peer_cfg['run_prefix'] == f'real_exposure_v01_worker{peer}_',
                'Worker configuration identity differs')
        for spec, path in ((cfg['design'], DESIGN), (cfg['amendment'], AMENDMENT), (cfg['data_manifest'], DATA_MANIFEST)):
            require(spec['path'] == path and pin(spec) == self.rec(ROOT / path), 'Configuration pin differs: ' + path)
        provenance = cfg['provenance_not_runtime_verified']
        for name, path in (('input_verification', INPUT_VERIFICATION), ('base_fingerprint', BASE_FINGERPRINT)):
            require(provenance[name]['path'] == path and pin(provenance[name]) == self.rec(ROOT / path),
                    'Provenance evidence pin differs: ' + path)
        require(provenance['data_builder_sha256'] == DATA_BUILDER_SHA == data['builder_sha256'], 'Data builder pin differs')
        verification = self.load(ROOT / INPUT_VERIFICATION)
        require(verification['status'] == 'passed_independent_real_exposure_input_verification'
                and verification['problems'] == [] and verification['inputs_manifest_sha256'] == DATA_SHA
                and verification['design_sha256'] == DESIGN_SHA and verification['amendment_sha256'] == AMENDMENT_SHA
                and verification['builder_sha256'] == DATA_BUILDER_SHA and verification['model_execution'] is False,
                'Recorded independent input verification differs')
        full = self.load(ROOT / BASE_FINGERPRINT)['full_model']
        require(full['repo'] == MODEL_ID and full['revision'] == REVISION and full['state_sha256'] == BASE_SHA
                and full['tensors'] == TENSORS and full['native_quantiles'] == NATIVE_QUANTILES
                and full['artifacts'] == BASE_ARTIFACTS, 'Recorded frozen base fingerprint differs')
        require(design['design_id'] == EXPERIMENT_ID and amendment['amends'] == DESIGN
                and amendment['amends_sha256'] == DESIGN_SHA, 'Design/amendment identity differs')
        workers = design['workers']
        require(workers['count'] == 2 and workers['pairing_handshake'] is False
                and workers[f'worker{w}_worlds'] == [n - 1 for n in WORKER_WORLDS[w]]
                and workers[f'worker{peer}_worlds'] == [n - 1 for n in WORKER_WORLDS[peer]],
                'Design worker allocation differs')
        require(design['base_model']['repo'] == MODEL_ID and design['base_model']['revision'] == REVISION
                and design['base_model']['cross_learning'] is False and design['worlds']['count'] == 8,
                'Design base model/world count differs')
        require(data['status'] == 'prepared_real_exposure_inputs_no_model_results' and data['design_sha256'] == DESIGN_SHA
                and data['amendment_sha256'] == AMENDMENT_SHA and data['model_predictions_exist'] is False
                and data['planned_trained_models'] == 2 * TRAINED and data['planned_updates'] == 2 * TRAINED * STEPS
                and isinstance(data['worlds'], list) and sorted(r['world'] for r in data['worlds']) == list(range(1, 9)),
                'Prepared data manifest role differs')
        seeds = {r['world']: r['training_seed'] for r in data['worlds']}
        require(cfg['world_order'] == keys and cfg['world_count'] == WORLDS
                and [r.get('world_key') for r in cfg['worlds']] == keys, 'Worker world roster differs')
        require(cfg['model'] == MODEL_PIN, 'Configured base model pin differs from full Chronos-2')
        environment = cfg['environment']
        require(environment['required_packages'] == REQUIRED_PACKAGES
                and tuple(environment['gpu_names_allowed_exact']) == ALLOWED_GPUS
                and environment['historical_driver'] == HISTORICAL_DRIVER and environment['torch_cuda'] == '13.2'
                and environment['device_count'] == 1 and environment['training_python'] == '3.12.11'
                and environment['platform'] == 'Linux' and environment['architecture'] == 'x86_64'
                and environment['cross_worker_gpu_equality_required'] is False
                and environment['exact_bitwise_reproducibility_claimed'] is False, 'Environment contract differs')
        t, d = cfg['training'], design['training']
        require(t['steps'] == d['steps'] == STEPS and t['batch_size'] == d['batch_size'] == BATCH
                and t['learning_rate'] == d['learning_rate'] == 1e-06 and d['rounds'] == ROUNDS
                and d['presentations_per_fragment'] == ROUNDS and d['precision'] == 'fp32' and t['dtype'] == 'float32'
                and t['optim'] == 'adamw_torch' and t['fused'] is False and t['gradient_accumulation_steps'] == 1
                and t['context_length'] == CONTEXT and t['prediction_length'] == HORIZON and t['finetune_mode'] == 'full'
                and t['max_grad_norm'] == 1.0 and t['weight_decay'] == 0.0 and t['warmup_steps'] == 0
                and t['lr_scheduler_type'] == 'linear' and t['resume_supported'] is False
                and not any(t[k] for k in ('bf16', 'fp16', 'tf32', 'gradient_checkpointing', 'automatic_retry',
                                           'automatic_fallback')), 'Training recipe differs from the frozen design')
        require(cfg['policies'] == list(POLICIES) and cfg['models'] == list(MODELS) and cfg['canonical_dose'] == CANONICAL_DOSE
                and cfg['exposed_units'] == EXPOSED_UNITS and cfg['saturation'] == SATURATION
                and cfg['policy_order_rule'] == POLICY_ORDER_RULE, 'Policy roster, dose or order rule differs')
        limits = cfg['limits']
        require(limits['engineering_seconds'] == 300 and limits['preflight_seconds'] == 120
                and limits['train_seconds'] == 1200 and limits['evaluation_seconds'] == 300
                and limits['aggregate_seconds'] == 300 and limits['batch_aggregate_seconds'] == 600
                and limits['scientific_launch_budget_seconds'] == 21600, 'Stage limits differ')
        completion = cfg['completion']
        require(completion['training_arms'] == TRAINED and completion['optimizer_updates'] == TRAINED * STEPS
                and completion['evaluation_models'] == EVALUATED and completion['evaluation_forwards'] == EVALUATED * FORWARDS
                and completion['final_weight_files'] == TRAINED and completion['canonical_windows'] == WORKER_CANONICAL
                and completion['canonical_labels'] == WORKER_CANONICAL * HORIZON
                and completion['fragment_presentations'] == TRAINED * STEPS * BATCH
                and completion['effect_metrics_computed'] is False and completion['automatic_next_experiment'] is False,
                'Configured worker denominators differ')
        evaluation = cfg['evaluation']
        require(evaluation['context_length'] == CONTEXT and evaluation['prediction_length'] == HORIZON
                and evaluation['batch_size'] == BATCH and evaluation['cross_learning'] is False
                and evaluation['quantile'] == 0.5 and evaluation['period_order'] == list(PERIODS)
                and evaluation['models'] == list(MODELS) and evaluation['per_model_forward_calls'] == FORWARDS
                and evaluation['independent_inputs_per_model'] == 3 * UNITS
                and evaluation['expected_prediction_shape'] == [3, UNITS, HORIZON]
                and evaluation['saved_prediction_fields'] == ['median'] and evaluation['native_dtype'] == 'float32'
                and evaluation['old_predictions_allowed'] is False
                and evaluation['scoring_deferred_until_both_workers_locally_validated'] is True,
                'Evaluation contract differs')
        schedule = cfg['schedule']
        require(schedule['fragments'] == FRAGMENTS and schedule['rounds'] == ROUNDS and schedule['batches'] == STEPS
                and schedule['presentations_per_fragment'] == ROUNDS and schedule['batch_size'] == BATCH
                and schedule['same_batches_for_all_policies_in_a_world'] is True
                and schedule['fresh_model_per_policy'] is True, 'Schedule contract differs')
        gate = cfg['engineering_gate']
        require(gate['script'] == GATE_SCRIPT and gate['steps'] == 2 and gate['batch_size'] == BATCH
                and gate['seed'] == GATE_SEED and gate['timeout_seconds'] == 300
                and gate['expected_base_initial_state_sha256'] == BASE_SHA, 'Engineering gate contract differs')
        failure = cfg['failure_policy']
        require(failure['stop_first_failed_stage'] is True and not any(failure[k] for k in (
            'automatic_retry', 'resume', 'seed_replacement', 'partial_batch_estimate', 'effect_based_stopping',
            'relabel_old_prediction_as_new_policy')), 'Failure policy differs')
        runner = self.rec(ROOT / RUNNER)['sha256']
        for row, number in zip(cfg['worlds'], WORKER_WORLDS[w]):
            key = f'world_{number:02d}'
            expected = dict(world_key=key, world=number, world_id=f'{EXPERIMENT_ID}_{key}', worker_id=w,
                            training_seed=seeds[number], dataset_dir=f'{DATA_DIR}/{key}', arm_order=policy_order(number))
            require(row == expected and is_int(row['training_seed']) and 0 <= row['training_seed'] < 2 ** 32,
                    'Frozen world row, seed or counterbalanced policy order differs: ' + key)
            self.worlds[key] = row
            self.training[key] = dict(t, seed=row['training_seed'], data_seed=row['training_seed'])
            self.identity[key] = dict(
                config_sha256=CONFIG_SHA[w], execution_config_sha256=CONFIG_SHA[w], runner_sha256=runner,
                design_sha256=DESIGN_SHA, amendment_sha256=AMENDMENT_SHA, data_manifest_sha256=DATA_SHA,
                experiment_id=EXPERIMENT_ID, execution_id=cfg['execution_id'], worker_id=w, part_id=w, world=number,
                world_key=key, world_id=row['world_id'], new_generated_world=True, real_data_world=True,
                cohort_role=COHORT_ROLE, prospective_frozen_design=True, development_only=False,
                statistical_confirmation_claimed=False, base_model_id=MODEL_ID, base_revision=REVISION,
                base_initial_state_sha256=BASE_SHA, training_seed=row['training_seed'])
        self.order = list(keys)
        self.local_sources = dict(runner_sha256=runner, worker_aggregator_sha256=self.rec(ROOT / AGGREGATOR)['sha256'],
                                  execution_config_sha256=self.rec(ROOT / CONFIGS[w])['sha256'])

    def check_release(self):
        manifest = self.load(ROOT / BUNDLE_MANIFEST)
        bundle = manifest['bundle']
        require(bundle['file'] == BUNDLE_FILE and bundle['sha256'] == BUNDLE_SHA,
                'Release manifest bundle differs from the frozen ZIP pin')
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
                        and '\\' not in info.filename and ((info.external_attr >> 16) & 0o170000) != 0o120000,
                        'Unsafe ZIP entry ' + info.filename)
                require(record_bytes(archive.read(info)) == pin(manifest['zip_entries'][info.filename]),
                        'ZIP entry bytes differ: ' + info.filename)
            require(parse_json(archive.read(prefix + 'SOURCE_CHECKSUMS.json'), 'SOURCE_CHECKSUMS.json') == sources,
                    'ZIP internal source checksums differ from release manifest')
        changed = [rel for rel, item in sources.items() if self.rec(safe_join(ROOT, rel)) != pin(item)]
        require(not changed, 'Local release sources differ from the frozen bundle: ' + ', '.join(changed[:10]))
        for name in (RUNNER, AGGREGATOR, SCORER, ANALYZER, GATE_SCRIPT, RUNTIME_SCRIPT, LEGACY_RUNNER, DESIGN, AMENDMENT,
                     DATA_MANIFEST, CONFIGS[1], CONFIGS[2]):
            require(name in sources, 'Frozen release omits ' + name)
        for i in (1, 2):
            require(sources[CONFIGS[i]]['sha256'] == CONFIG_SHA[i], 'Bundle config pin differs: worker' + str(i))
            entry = manifest['workers'][str(i)]
            require(entry['execution_config'] == CONFIGS[i] and entry['execution_config_sha256'] == CONFIG_SHA[i]
                    and entry['worlds'] == [f'world_{n:02d}' for n in WORKER_WORLDS[i]]
                    and entry['training_models'] == TRAINED and entry['scientific_updates'] == TRAINED * STEPS
                    and entry['evaluation_models'] == EVALUATED and entry['evaluation_forwards'] == EVALUATED * FORWARDS,
                    'Release worker contract differs: worker' + str(i))
            notebook, instructions = entry['notebook'], entry['instructions']
            require(notebook['file'] == f'13_colab_real_exposure_v01_worker{i}.ipynb'
                    and self.rec(ROOT / 'notebooks' / notebook['file']) == pin(notebook),
                    'Released worker notebook differs locally: worker' + str(i))
            require(self.rec(ROOT / 'dist' / instructions['file']) == pin(instructions),
                    'Released worker instructions differ locally: worker' + str(i))
        require(manifest['experiment_id'] == EXPERIMENT_ID and manifest['effect_metrics_computed'] is False
                and manifest['local_audit_required_before_scoring'] is True and manifest['worker_count'] == 2
                and manifest['pairing_handshake'] is False and manifest['scientific_training_executed'] is False
                and manifest['colab_executed'] is False and manifest['training_models'] == 2 * TRAINED
                and manifest['scientific_updates'] == 2 * TRAINED * STEPS
                and manifest['evaluation_models'] == 2 * EVALUATED
                and manifest['evaluation_forwards'] == 2 * EVALUATED * FORWARDS and manifest['scorer'] == ANALYZER
                and manifest['base_model'] == dict(id=MODEL_ID, revision=REVISION, expected_initial_state_sha256=BASE_SHA),
                'Release manifest role differs')
        for cfg in (self.config, self.peer_config):
            wrong = [rel for rel, item in cfg['frozen_files'].items() if rel not in sources or pin(sources[rel]) != pin(item)]
            require(not wrong, 'Config frozen pins are not shipped identically: ' + ', '.join(wrong[:5]))
        readback = ROOT / DRIVE_READBACK_DIR
        if readback.is_dir():
            copies = {BUNDLE_FILE: local_zip, PurePosixPath(BUNDLE_MANIFEST).name: ROOT / BUNDLE_MANIFEST}
            for i in (1, 2):
                entry = manifest['workers'][str(i)]
                copies[entry['notebook']['file']] = ROOT / 'notebooks' / entry['notebook']['file']
                copies[entry['instructions']['file']] = ROOT / 'dist' / entry['instructions']['file']
            for name, original in copies.items():
                require(self.rec(readback / name) == self.rec(original), 'Drive readback copy differs: ' + name)
            self.counters['release_drive_readback_copies_verified'] = len(copies)
        self.bundle_manifest = manifest
        self.bundle_sha = bundle['sha256']
        self.runner_sha = sources[RUNNER]['sha256']
        self.aggregator_sha = sources[AGGREGATOR]['sha256']
        self.counters['release_source_files_verified'] = len(sources)
        self.counters['release_zip_entries_verified'] = len(expected_entries)

    def check_notebook(self):
        w = self.worker
        name = self.bundle_manifest['workers'][str(w)]['notebook']['file']
        literals = notebook_literals(self.read(ROOT / 'notebooks' / name), name)
        expected = dict(ZIP_NAME=BUNDLE_FILE, MANIFEST_NAME=PurePosixPath(BUNDLE_MANIFEST).name, WORKER_ID=w,
                        EXPECTED_WORLD_KEYS=list(self.order), ARMS=list(POLICIES), ALLOWED_GPUS=ALLOWED_GPUS,
                        CANONICAL_WINDOWS=CANONICAL_DOSE, EXEC_CONFIG_RELATIVE=CONFIGS[w], RUNNER_RELATIVE=RUNNER,
                        AGGREGATOR_RELATIVE=AGGREGATOR, RUN_PREFIX=self.config['run_prefix'], TORCH_PIN=TORCH_PIN,
                        TORCH_SHA=TORCH_WHEEL_SHA, PACKAGES=INSTALL_PACKAGES, EXPECTED_CONFIG_SHA256=CONFIG_SHA[w],
                        EXPECTED_BASE_SHA256=BASE_SHA)
        wrong = sorted(k for k, v in expected.items() if literals[k] != v or type(literals[k]) is not type(v))
        require(not wrong, 'Released notebook pins differ: ' + ', '.join(wrong))
        require(all(isinstance(literals[k], str) and literals[k] for k in
                    ('UV_BOOTSTRAP_CODE', 'CREATE_TRAINING_ENV_CODE', 'CUDA_CHECK', 'DOWNLOAD_CODE')),
                'Released notebook inline stage code missing')
        require(all(n in literals['DOWNLOAD_CODE'] for n in (MODEL_ID, REVISION, BASE_WEIGHT_SHA, str(WEIGHT_BYTES),
                                                             BASE_CONFIG_SHA)),
                'Released notebook model-download pins differ')
        require("torch.version.cuda == '13.2'" in literals['CUDA_CHECK'] and 'verify_source_pins' in literals['CUDA_CHECK'],
                'Released notebook CUDA check differs')
        require(MANAGED_PYTHON in literals['CREATE_TRAINING_ENV_CODE'], 'Released notebook managed Python pin differs')
        self.notebook = literals

    def check_frozen_inputs(self):
        cfg = self.config
        changed = [rel for rel, item in cfg['frozen_files'].items() if self.rec(safe_join(ROOT, rel)) != pin(item)]
        require(not changed, 'Frozen execution inputs changed: ' + ', '.join(changed[:10]))
        data_files = {DESIGN, AMENDMENT, DATA_MANIFEST}
        for key in self.order:
            data_files |= {f'{DATA_DIR}/{key}/{n}' for n in ('evaluation.npz', 'assignments.npz', 'world_metadata.json')}
            data_files |= {f'{DATA_DIR}/{key}/{p}/{n}' for p in POLICIES for n in ('train.npz', 'schedule.json')}
        frozen = set(cfg['frozen_files'])
        require({rel for rel in frozen if not rel.startswith('scripts/')} == data_files,
                'Frozen execution data roster differs from this worker\'s four worlds')
        require({GATE_SCRIPT, RUNTIME_SCRIPT, LEGACY_RUNNER, AGGREGATOR, SCORER, ANALYZER} <= frozen,
                'Frozen execution script roster incomplete')
        self.counters['frozen_execution_files_verified'] = len(frozen)
        files = self.data_manifest['files']
        require(isinstance(files, dict) and len(files) == 8 * 13, 'Prepared data manifest file roster differs')
        base = ROOT / DATA_DIR
        actual = {p.relative_to(base).as_posix() for p in base.rglob('*')
                  if p.is_file() and p.name not in IGNORED_LOCAL_NAMES and not p.name.startswith('._')}
        require(actual - {'manifest.json'} == set(files), 'Prepared data directory differs from its manifest roster')
        for relative, digest in files.items():
            require(self.rec(safe_join(ROOT, DATA_DIR + '/' + relative))['sha256'] == digest,
                    'Prepared data file differs from its manifest: ' + relative)
        for row in self.data_manifest['worlds']:
            key = f"world_{row['world']:02d}"
            require(row['evaluation_sha256'] == files[f'{key}/evaluation.npz']
                    and row['assignments_sha256'] == files[f'{key}/assignments.npz'] and set(row['policies']) == set(POLICIES)
                    and all(row['policies'][p][n] == dict(sha256=files[f'{key}/{p}/{n}'])
                            for p in POLICIES for n in ('train.npz', 'schedule.json')),
                    'Prepared data manifest world record differs: ' + key)
        self.counters['data_manifest_files_verified'] = len(files)
        for key in self.order:
            self.inputs[key] = self.verify_dataset(self.worlds[key])

    def verify_dataset(self, row):
        key, number = row['world_key'], row['world']
        directory = safe_join(ROOT, row['dataset_dir'])
        ev = load_npz(directory / 'evaluation.npz', EVALUATION_KEYS)
        for period in PERIODS:
            for suffix, shape in (('context', (UNITS, CONTEXT)), ('target', (UNITS, HORIZON))):
                array = ev[f'{period}_{suffix}']
                require(array.dtype == np.float32 and array.shape == shape and np.isfinite(array).all()
                        and (array >= 0).all(), f'Frozen evaluation array malformed: {key}/{period}_{suffix}')
        scale = ev['scale_lag7_fixed_pre_context']
        require(scale.dtype == np.float32 and scale.shape == (UNITS,) and np.isfinite(scale).all() and (scale > 0).all(),
                'Frozen fixed scale malformed: ' + key)
        pre = ev['pre_context'].astype(np.float64)
        require(np.array_equal(scale, np.mean(np.abs(pre[:, 7:] - pre[:, :-7]), axis=1).astype(np.float32)),
                'Frozen lag-7 scale differs from its recomputation: ' + key)
        require(np.array_equal(ev['post_near_context'],
                               np.concatenate([ev['pre_context'][:, HORIZON:], ev['pre_target']], axis=1)),
                'post_near context does not immediately follow the pre target window: ' + key)
        masks = load_npz(directory / 'assignments.npz', POLICIES)
        for name, mask in masks.items():
            require(mask.dtype == np.int8 and mask.shape == (UNITS,) and np.isin(mask, [0, 1]).all(),
                    f'Assignment malformed: {key}/{name}')
        per_pair = lambda m: m.reshape(UNITS // 2, 2).sum(axis=1)  # noqa: E731
        require(not masks['C'].any() and np.all(per_pair(masks['Z']) == 1) and np.all(per_pair(masks['R']) == 1)
                and np.array_equal(masks['Z_complement'], (1 - masks['Z']).astype(np.int8))
                and np.all(per_pair(masks['L']) <= 1), 'Assignment pair structure differs: ' + key)
        size = UNITS // STRATA
        for name in POLICIES:
            require(int(masks[name].sum()) == EXPOSED_UNITS[name] and all(
                int(masks[name][size * s:size * s + size].sum()) == EXPOSED_UNITS[name] // STRATA for s in range(STRATA)),
                f'Policy saturation differs across similarity strata: {key}/{name}')
        meta = self.load(directory / 'world_metadata.json')
        require(isinstance(meta, dict) and set(meta) == METADATA_KEYS and meta['world'] == number
                and meta['world_key'] == key and meta['training_seed'] == row['training_seed']
                and meta['periods'] == list(PERIODS) and meta['windows'] == self.design['windows'],
                'World metadata identity/windows differ: ' + key)
        units, reserve = meta['units'], meta['reserve_pages']
        require(isinstance(units, list) and len(units) == UNITS and isinstance(reserve, list) and len(reserve) == UNITS,
                'World metadata unit/reserve roster differs: ' + key)
        for i, unit in enumerate(units):
            require(unit['unit_id'] == i and unit['pair_id'] == i // 2 and unit['stratum'] == i // size
                    and unit['language'] == ('en', 'de')[i % 2], 'Unit/pair/stratum layout differs: ' + key)
            if i % 2:
                require(unit['similarity'] == units[i - 1]['similarity']
                        and unit['fetch_order'] == units[i - 1]['fetch_order'], 'Pair members disagree: ' + key)
        for i, page in enumerate(reserve):
            require(page['slot'] == i and page['language'] == ('en', 'de')[i % 2], 'Reserve layout differs: ' + key)
        unit_pages = {(u['language'], u['title']) for u in units}
        reserve_pages = {(p['language'], p['title']) for p in reserve}
        require(len(unit_pages) == UNITS and len(reserve_pages) == UNITS and not unit_pages & reserve_pages,
                'Evaluation/reserve page reused within the world: ' + key)
        require(meta['evaluation_sha256'] == self.rec(directory / 'evaluation.npz')['sha256']
                and meta['assignments_sha256'] == self.rec(directory / 'assignments.npz')['sha256']
                and set(meta['policies']) == set(POLICIES), 'World metadata file binding differs: ' + key)
        control = load_npz(directory / 'C/train.npz', ('fragments',))['fragments']
        require(control.dtype == np.float32 and control.shape == (FRAGMENTS, CONTEXT + HORIZON)
                and np.isfinite(control).all(), 'Common control fragments malformed: ' + key)
        require(np.array_equal(control[128:PROBE_OFFSET, HORIZON:], ev['pre_context']),
                'Internal pre-context fragments do not end with the evaluation pre context: ' + key)
        targets = {period: ev[period + '_target'] for period in PERIODS}
        require(exact_hits(control, targets) == [], 'Common control contains an evaluation target window: ' + key)
        control_meta = self.load(directory / 'C/schedule.json')
        control_slots = self.validate_schedule(control_meta, 'C', number, masks['C'])
        probe_true = np.concatenate([ev['pre_context'], ev['pre_target']], axis=1)
        out = dict(batches={}, reports={}, meta={}, masks=masks, slots=control_slots)
        for policy in POLICIES:
            pdir = directory / policy
            fragments = control if policy == 'C' else load_npz(pdir / 'train.npz', ('fragments',))['fragments']
            require(fragments.dtype == np.float32 and fragments.shape == control.shape and np.isfinite(fragments).all(),
                    f'Policy training array malformed: {key}/{policy}')
            mask = masks[policy]
            exposed = np.flatnonzero(mask)
            expected = control.copy()
            expected[PROBE_OFFSET + exposed] = probe_true[exposed]
            require(np.array_equal(fragments, expected),
                    f'Policy data differ from C beyond its assigned probe slots: {key}/{policy}')
            hits = exact_hits(fragments, targets)
            require(hits == [(PROBE_OFFSET + int(i), CONTEXT, 'pre', int(i)) for i in exposed],
                    f'Unexpected exact evaluation-target exposure pattern: {key}/{policy}')
            meta_policy = control_meta if policy == 'C' else self.load(pdir / 'schedule.json')
            slots = control_slots if policy == 'C' else self.validate_schedule(meta_policy, policy, number, mask)
            require(slots == control_slots, f'Policy batches differ from the common world schedule: {key}/{policy}')
            changed = int(np.count_nonzero(fragments != control))
            audit = meta['policies'][policy]
            require(audit['exposed_units'] == exposed.tolist() and audit['saturation'] == SATURATION[policy]
                    and audit['canonical_pre_windows'] == EXPOSED_UNITS[policy]
                    and audit['canonical_presentations_planned'] == CANONICAL_DOSE[policy]
                    and audit['changed_scalars_vs_C'] == changed and audit['post_target_exact_hits'] == 0
                    and audit['files'] == {n: dict(sha256=self.rec(pdir / n)['sha256']) for n in ('train.npz', 'schedule.json')},
                    f'World metadata policy audit differs: {key}/{policy}')
            out['batches'][policy] = expected_batches(fragments, slots)
            out['meta'][policy] = meta_policy
            out['reports'][policy] = dict(
                policy_exposed_units=int(mask.sum()), exposed_unit_ids=exposed.tolist(), saturation=SATURATION[policy],
                planned_canonical_window_presentations=CANONICAL_DOSE[policy], exact_pre_target_hits=len(hits),
                post_target_exact_hits=0, changed_fragment_rows_vs_C=int(np.any(fragments != control, axis=1).sum()),
                changed_scalars_vs_C=changed, training_file=self.rec(pdir / 'train.npz'),
                schedule_file=self.rec(pdir / 'schedule.json'))
            self.counters['frozen_policy_inputs_verified'] += 1
        contexts = np.concatenate([ev[period + '_context'] for period in PERIODS], axis=0)
        out['evaluation_context_hashes'] = [array_hash(contexts[i:i + BATCH]) for i in range(0, 3 * UNITS, BATCH)]
        out['metadata_file'] = self.rec(directory / 'world_metadata.json')
        return out

    def validate_schedule(self, meta, policy, world, mask):
        require(isinstance(meta, dict) and set(meta) == SCHEDULE_KEYS and meta['policy'] == policy
                and meta['world'] == world, 'Frozen schedule identity differs: ' + policy)
        require(meta['fragments'] == FRAGMENTS and meta['rounds'] == ROUNDS and meta['batch_size'] == BATCH
                and meta['fragment_kinds'] == FRAGMENT_KINDS, 'Frozen fragment layout differs: ' + policy)
        exposed = meta['probe_slot_exposed']
        require(isinstance(exposed, list) and all(is_int(v) for v in exposed) and exposed == mask.tolist(),
                'Schedule exposure list differs from the frozen assignment: ' + policy)
        batches = meta['batches']
        require(isinstance(batches, list) and len(batches) == STEPS, 'Frozen schedule length differs: ' + policy)
        per_round = STEPS // ROUNDS
        slots = []
        for i, batch in enumerate(batches):
            require(isinstance(batch, dict) and set(batch) == {'optimizer_step', 'round', 'fragment_ids'}
                    and is_int(batch['optimizer_step']) and batch['optimizer_step'] == i
                    and is_int(batch['round']) and batch['round'] == i // per_round,
                    'Frozen batch step/round differs: ' + policy)
            ids = batch['fragment_ids']
            require(isinstance(ids, list) and len(ids) == BATCH and len(set(ids)) == BATCH
                    and all(is_int(j) and 0 <= j < FRAGMENTS for j in ids), 'Frozen batch fragment ids differ: ' + policy)
            slots.append(list(ids))
        for r in range(ROUNDS):
            require(sorted(j for ids in slots[r * per_round:(r + 1) * per_round] for j in ids) == list(range(FRAGMENTS)),
                    'A schedule round does not present every fragment exactly once: ' + policy)
        return slots

    def check_seed_rules(self):
        master = self.design['master_seed']
        require(is_int(master), 'Design master seed malformed')
        pairs = np.arange(UNITS // 2)
        for key in self.order:
            row, inputs = self.worlds[key], self.inputs[key]
            world = row['world'] - 1
            seed = int(np.random.SeedSequence([master, 10, world]).generate_state(1)[0])
            require(seed == row['training_seed'], 'Training seed differs from the design seed rule: ' + key)
            orders = [seed_rng(master, 11, world, r).permutation(FRAGMENTS).tolist() for r in range(ROUNDS)]
            slots = [order[s:s + BATCH] for order in orders for s in range(0, FRAGMENTS, BATCH)]
            require(slots == inputs['slots'], 'Frozen schedule differs from the design seed rule: ' + key)
            z = np.zeros(UNITS, dtype=np.int8)
            z[2 * pairs + seed_rng(master, 20, world).integers(0, 2, UNITS // 2)] = 1
            r_mask = np.zeros(UNITS, dtype=np.int8)
            r_mask[2 * pairs + seed_rng(master, 21, world).integers(0, 2, UNITS // 2)] = 1
            bits = seed_rng(master, 23, world).integers(0, 2, UNITS // 2)
            low = np.zeros(UNITS, dtype=np.int8)
            for stratum in range(STRATA):
                for k in seed_rng(master, 22, world, stratum).permutation(8)[:2]:
                    pair = 8 * stratum + int(k)
                    low[2 * pair + int(bits[pair])] = 1
            expected = dict(C=np.zeros(UNITS, dtype=np.int8), Z=z, Z_complement=(1 - z).astype(np.int8), R=r_mask, L=low)
            wrong = [p for p in POLICIES if not np.array_equal(inputs['masks'][p], expected[p])]
            require(not wrong, 'Frozen assignments differ from the design seed rule: ' + key + ' ' + ', '.join(wrong))
            self.counters['design_seed_rule_worlds_verified'] += 1
        self.seed_rule_summary = dict(numpy_version=np.__version__, design_numpy_version=self.design.get('numpy_version'),
                                      worlds=list(self.order), recomputed=['training_seed', 'schedule', 'assignments'])

    def check_backup(self):
        path = self.results / 'backup_manifest.json'
        backup = self.load(path)
        self.backup, self.backup_record = backup, self.rec(path)
        require(backup['run_id'] == self.run_id and backup['worker_id'] == self.worker,
                'Backup run/worker identity differs')
        key_problems(backup, BACKUP_KEYS, 'backup manifest')
        utc(backup['copied_utc'], 'backup copied_utc')
        files = backup['files']
        require(isinstance(files, dict) and files, 'Backup file inventory missing')
        for relative, item in files.items():
            parts = PurePosixPath(relative).parts
            require(isinstance(relative, str) and relative and not relative.startswith('/') and '..' not in parts
                    and '\\' not in relative and not any(part.endswith('.tmp') for part in parts)
                    and relative != 'backup_manifest.json', 'Unsafe backup path: ' + repr(relative))
            require(isinstance(item, dict) and set(item) == {'sha256', 'bytes', 'source_stable_during_copy'}
                    and is_int(item['bytes']) and item['bytes'] >= 0 and is_hex64(item['sha256']),
                    'Malformed backup record: ' + relative)
            require(item['source_stable_during_copy'] is True, 'Source not stable during copy: ' + relative)
        weights = {weight_path(k, p) for k in self.order for p in POLICIES}
        self.weight_paths = weights
        named = {rel for rel in files if rel.endswith('.safetensors')}
        require(named == weights, 'Backup weight roster differs from the 20 configured policies')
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
        require(backup['effect_metrics_computed'] is False and backup['resume_supported'] is False
                and backup['planned_world_count'] == WORLDS and backup['planned_trained_models'] == TRAINED
                and isinstance(backup['source_snapshot_scope'], str), 'Backup scope/denominator differs')
        require(backup['completed_worlds'] == self.order and backup['world_full_readback_passed'] == self.order,
                'completed_worlds / world_full_readback_passed differ from the configured world order')
        require(backup['actual_scientific_counts'] == {key: {p: {'forward_attempted': STEPS, 'verified_optimizer_updates': STEPS}
                for p in POLICIES} for key in self.order}, 'Backup per-policy update counts differ from 96')

    def check_local_payloads(self):
        files = self.backup['files']
        mismatch, missing = [], []
        for relative, item in files.items():
            path = safe_join(self.results, relative)
            if relative in self.weight_paths:
                require(not path.exists() and not path.is_symlink(),
                        'Weight payload present locally; this audit scope reads no local weights: ' + relative)
                continue
            if not path.is_file() or path.is_symlink():
                missing.append(relative)
            elif self.rec(path) != pin(item):
                mismatch.append(relative)
        require(not missing, 'Non-weight payloads missing locally: ' + ', '.join(sorted(missing)[:10]))
        require(not mismatch, 'Local payload bytes/SHA-256 differ from backup manifest: ' + ', '.join(sorted(mismatch)[:10]))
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
        """Ordered supervised stages of the frozen notebook: (label, timeout, command, scientific, log tail)."""
        w, run, limits, lit = self.worker, self.run_id, self.config['limits'], self.notebook
        work = '/content/pea_controlled_runs/' + run
        src = work + '/source/Pretraining_Exposure_Audit'
        python, evidence = work + '/venv/bin/python', work + '/evidence'
        sci = src + '/evidence/controlled_scientific/' + run
        startup = src + '/evidence/controlled_startup/' + run + '_b8_gate'
        config_path, runner, aggregator = src + '/' + CONFIGS[w], src + '/' + RUNNER, src + '/' + AGGREGATOR
        host = None  # host interpreter path: free but identical for 00a and 01
        commands = {
            '00a_bootstrap_uv': [host, '-I', '-c', lit['UV_BOOTSTRAP_CODE'], work + '/bootstrap_tools'],
            '00b_install_python312': [work + '/bootstrap_tools/uv', '--no-config', 'python', 'install', '--no-bin',
                                      '--no-registry', MANAGED_PYTHON],
            '01_create_venv': [host, '-I', '-c', lit['CREATE_TRAINING_ENV_CODE'], work + '/bootstrap_tools/uv',
                               work + '/managed_python', work + '/venv', evidence],
            '02_install_torch': [python, '-m', 'pip', '--isolated', 'install', '--only-binary=:all:', '--index-url',
                                 'https://download.pytorch.org/whl/cu132', '--report',
                                 evidence + '/torch_install_report.json', lit['TORCH_PIN']],
            '03_install_packages': [python, '-m', 'pip', '--isolated', 'install', '--only-binary=:all:', '--index-url',
                                    'https://pypi.org/simple', '--constraint', evidence + '/torch_constraint.txt',
                                    '--report', evidence + '/packages_install_report.json'] + list(lit['PACKAGES']),
            '04_pip_check': [python, '-m', 'pip', 'check'],
            '05_pip_freeze': [python, '-m', 'pip', 'freeze', '--all'],
            '06_cuda_environment_check': [python, '-c', lit['CUDA_CHECK']],
            '07_download_pinned_model': [python, '-c', lit['DOWNLOAD_CODE']],
            '08_engineering_b8_gate': [python, src + '/' + GATE_SCRIPT, '--device', 'cuda', '--steps', '2',
                                       '--batch-size', '8', '--output', startup]}
        gate_tail = dict(status='passed', actual_verified_optimizer_updates=2, actual_consumed_training_examples=16,
                         scientific_C_E_experiment=False)
        plan = [(label, timeout, commands[label], False, gate_tail if label == '08_engineering_b8_gate' else None)
                for label, timeout in SETUP_STAGES]
        aggregate_tail = dict(status='passed', effect_metrics_computed=False, awaiting_peer_and_local_audit=True,
                              worker_id=w, automatic_next_experiment=False)
        for position, key in enumerate(self.order, 1):
            prefix, out = f'world_{position:02d}_{key}', sci + '/' + key
            common = [python, runner, '--config', config_path, '--world', key, '--output', out]
            plan.append((prefix + '_preflight', limits['preflight_seconds'],
                         common + ['--stage', 'preflight', '--gate-result', startup + '/result.json'], True, None))
            for model in ['F'] + self.worlds[key]['arm_order']:
                if model != 'F':
                    plan.append((prefix + '_train_' + model, limits['train_seconds'],
                                 common + ['--stage', 'train', '--policy', model], True,
                                 dict(status='passed', arm=model, actual_verified_optimizer_updates=STEPS)))
                plan.append((prefix + '_evaluate_' + model, limits['evaluation_seconds'],
                             common + ['--stage', 'evaluate', '--policy', model], True,
                             dict(status='passed', policy_id=model, actual_forward_calls=FORWARDS,
                                  effect_metrics_computed=False)))
            plan.append((prefix + '_completion', limits['aggregate_seconds'],
                         [python, aggregator, '--config', config_path, '--results-dir', sci, '--world', key, '--output',
                          out + '/completion.json'], True, aggregate_tail))
        plan.append((FINAL_AGGREGATE, limits['batch_aggregate_seconds'],
                     [python, aggregator, '--config', config_path, '--results-dir', sci, '--output', sci + '/batch_result.json'],
                     True, aggregate_tail))
        return plan

    def check_processes(self):
        plan = self.process_plan()
        self.process_labels = [entry[0] for entry in plan]
        wanted = {label + '_process.json' for label in self.process_labels}
        present = {p.name for p in self.results.glob('*_process.json')}
        require(present == wanted, 'Supervised process roster differs (extra: ' + ', '.join(sorted(present - wanted)[:5])
                + '; missing: ' + ', '.join(sorted(wanted - present)[:5]) + ')')
        previous, deadlines = None, set()
        for label, timeout, command, scientific, tail in plan:
            record = self.load(self.results / (label + '_process.json'))
            key_problems(record, SCIENCE_PROCESS_KEYS if scientific else SETUP_PROCESS_KEYS, label + '_process.json')
            require(record['label'] == label and record['status'] == 'process_completed' and record['returncode'] == 0
                    and is_int(record['returncode']) and record['independent_deadline_fired'] is False
                    and record['timeout_seconds'] == timeout and record['scientific_C_E_experiment'] is scientific
                    and is_int(record['pid']), 'Supervised stage did not complete cleanly or has wrong limit: ' + label)
            start, end = utc(record['started_utc'], label), utc(record['finished_utc'], label)
            limit = record.get('effective_timeout_seconds', timeout)
            require(start <= end and is_number(record['elapsed_seconds']) and is_number(limit)
                    and 0 <= record['elapsed_seconds'] < limit + 2, 'Supervised stage interval/deadline differs: ' + label)
            if scientific:
                require(0 < record['effective_timeout_seconds'] <= timeout,
                        'Scientific stage lacks the batch launch deadline: ' + label)
                deadlines.add(record['batch_absolute_deadline_monotonic'])
            cmd = record['command']
            require(isinstance(cmd, list) and all(isinstance(x, str) for x in cmd) and len(cmd) == len(command),
                    'Malformed or differing command: ' + label)
            if command[0] is None:
                require(cmd[0].startswith('/') and (self.host_python is None or cmd[0] == self.host_python),
                        'Host interpreter differs: ' + label)
                self.host_python = cmd[0]
                require(cmd[1:] == command[1:], 'Supervised command differs from the frozen notebook: ' + label)
            else:
                require(cmd == command, 'Supervised command differs from the frozen notebook: ' + label)
            if tail is not None:
                text = self.read(self.results / (label + '.log')).decode('utf-8', errors='replace')
                require(last_json_line(text, label + '.log') == tail, 'Stage log does not end with its pass record: ' + label)
                self.counters['stage_log_tails_verified'] += 1
            require(previous is None or previous <= start, 'Supervised stage order differs at ' + label)
            previous = end
            self.intervals[label] = (start, end)
            self.counters['process_records_verified'] += 1
        require(len(deadlines) == 1 and is_number(next(iter(deadlines))), 'Scientific stages do not share one launch deadline')

    def check_roster(self):
        expected = set(ROOT_FILES) | {'scientific/batch_result.json'} | {'engineering_gate/' + n for n in GATE_FILES}
        for label in self.process_plan():
            expected |= {label[0] + '.log', label[0] + '_process.json'}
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
            entry = index['workers'][f'worker{i}']
            require(entry['run_id'] == RUN_IDS[i] and entry['missing_from_drive'] == [] and entry['extra_on_drive'] == []
                    and entry['extra_exported'] == [] and entry['nonweight_mismatched'] == []
                    and entry['weight_size_mismatch'] == [] and entry['weights_present'] == TRAINED,
                    'Export index entry not clean: worker' + str(i))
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
                and entry['nonweight_exported'] == len(nonweight)
                and entry['nonweight_bytes'] == sum(files[rel]['bytes'] for rel in nonweight),
                'Export index denominators differ')
        require(entry['weight_bytes_current'] == TRAINED * WEIGHT_BYTES and set(entry['weights']) == self.weight_paths,
                'Export index weight roster differs')
        for rel in self.weight_paths:
            require(entry['weights'][rel] == dict(manifest_bytes=WEIGHT_BYTES, current_bytes=WEIGHT_BYTES,
                                                  manifest_sha256=files[rel]['sha256']),
                    'Export index weight record differs: ' + rel)
        self.export, self.export_entry = index, entry
        self.check_delivery_record()

    def check_delivery_record(self):
        """Cross-check the local delivery record when it describes this exact export index."""
        path = ROOT / DELIVERY_RECORD
        if not path.is_file():
            self.delivery_scope = 'not_applicable_delivery_record_absent'
            return
        record = self.load(path)
        if pin(record['export_index']) != self.export_record:
            self.delivery_scope = 'not_applicable_delivery_record_describes_another_export_index'
            return
        entry, files = record['workers'][f'worker{self.worker}'], self.backup['files']
        require(record['status'] == 'passed_raw_delivery_and_current_remote_inventory'
                and record['actual_local_weight_tensors_verified'] == 0 and record['export_archive']['sha256'] == self.export['archive_sha256']
                and entry['run_id'] == self.run_id and entry['backup_manifest'] == self.backup_record
                and entry['manifest_payloads'] == len(files) and entry['nonweight_payloads_raw_sha256_verified'] == len(files) - TRAINED
                and entry['missing'] == [] and entry['mismatched'] == [] and entry['remote_weight_files'] == TRAINED
                and entry['remote_weight_bytes'] == TRAINED * WEIGHT_BYTES and entry['remote_weight_current_sizes_match'] is True
                and entry['extra_files_on_drive'] == [] and entry['execution_complete'] is True
                and entry['final_full_readback_passed'] is True and entry['source_stable_during_copy_all'] is True
                and project_path(self.results) == entry['local_dir'],
                'Local delivery record differs from this delivery')
        require(set(entry['remote_weights']) == self.weight_paths and all(
            entry['remote_weights'][rel] == dict(manifest_bytes=WEIGHT_BYTES, manifest_sha256=files[rel]['sha256'],
                                                 current_drive_bytes=WEIGHT_BYTES) for rel in self.weight_paths),
            'Local delivery record weight inventory differs')
        self.delivery_scope = 'cross_checked'

    def check_package(self):
        receipt = self.load(self.results / 'package_receipt.json')
        manifest = self.bundle_manifest
        key_problems(receipt, RECEIPT_KEYS, 'package receipt')
        require(receipt['run_id'] == self.run_id and receipt['zip'] == manifest['bundle']
                and receipt['source_files'] == manifest['source_files'] and receipt['scientific_C_E_experiment'] is False
                and receipt['cuda_execution_verified'] is False and isinstance(receipt['scope'], str),
                'Package receipt differs from the frozen release')

    def check_environment(self):
        run = self.run_id
        work = '/content/pea_controlled_runs/' + run
        pre = self.load(self.results / 'preinstall_environment.json')
        self.no_failure_fields(pre, 'preinstall_environment.json')
        rows = [r.strip() for r in pre['nvidia_smi'].splitlines() if r.strip()]
        require(len(rows) == 1, 'nvidia-smi record does not show exactly one GPU')
        gpu, driver, capability = [x.strip() for x in rows[0].split(',')]
        require(gpu in ALLOWED_GPUS and driver_major(driver) >= MIN_DRIVER_MAJOR and capability == '8.0',
                'nvidia-smi GPU/driver outside the block-1 contract: ' + rows[0])
        require(pre['status'] == 'passed_static_gate' and pre['gpu'] == gpu and pre['driver'] == driver
                and pre['compute_capability'] == '8.0' and pre['historical_driver'] == HISTORICAL_DRIVER
                and pre['driver_differs_from_historical'] is (driver != HISTORICAL_DRIVER)
                and pre['cuda_runtime_executed'] is False and pre['training_started'] is False
                and pre['host_python_is_not_training_python'] is True and pre['training_python_expected'] == '3.12.11'
                and pre['runtime_compatibility_gate_still_required'] is True
                and pre['exact_bitwise_reproducibility_claimed'] is False, 'Pre-install GPU/driver gate record differs')
        self.bound_gpu, self.bound_driver = gpu, driver
        self.observed_gpus[gpu] += 1
        self.observed_drivers[driver] += 1
        log = self.read(self.results / '06_cuda_environment_check.log').decode('utf-8')
        require('{' in log, 'CUDA environment check log lacks its record')
        cuda = parse_json(log[log.index('{'):].encode(), '06_cuda_environment_check.log')
        require(cuda['device'] == gpu and cuda['cuda_build'] == '13.2' and cuda['capability'] == [8, 0]
                and cuda['versions'] == GATE_VERSIONS and cuda['fp32_matmul_finite'] is True
                and cuda['training_started'] is False and 'sm_80' in cuda['arch_list'], 'CUDA environment check record differs')
        self.observed_gpus[cuda['device']] += 1
        python = self.load(self.results / 'training_python.json')
        for which in ('base_interpreter', 'venv_interpreter'):
            require(python[which]['implementation'] == 'CPython' and python[which]['version'] == [3, 12, 11],
                    'Training interpreter differs: ' + which)
        require(python['venv_interpreter']['prefix'] == work + '/venv'
                and python['venv_interpreter']['executable'] == work + '/venv/bin/python'
                and python['base_interpreter']['prefix'].startswith(work + '/managed_python/')
                and python['managed_python_request'] == MANAGED_PYTHON and python['training_started'] is False,
                'Training venv record differs')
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
        freeze = {line.strip().lower().replace('_', '-') for line in
                  self.read(self.results / '05_pip_freeze.log').decode('utf-8').splitlines() if line.strip()}
        for pinned in [TORCH_PIN] + INSTALL_PACKAGES:
            require(pinned.lower() in freeze, 'pip freeze lacks pinned ' + pinned)
        require('No broken requirements found.' in self.read(self.results / '04_pip_check.log').decode('utf-8'),
                'pip check did not report a clean environment')
        text = self.read(self.results / '07_download_pinned_model.log').decode('utf-8')
        require('{' in text, 'Model download log lacks its record')
        download = parse_json(text[text.index('{'):].encode(), '07_download_pinned_model.log')
        require(download == dict(model=MODEL_ID, revision=REVISION, files=BASE_ARTIFACTS, training_started=False),
                'Pinned base model download record differs')

    def check_gate(self):
        gate_dir = self.results / 'engineering_gate'
        result = self.load(gate_dir / 'result.json')
        self.no_failure_fields(result, 'engineering gate')
        initial = self.verify_state(gate_dir / 'base_initial_state.json', BASE_SHA)
        require(initial == self.verify_state(gate_dir / 'base_final_state.json', BASE_SHA), 'Engineering gate base changed')
        elements = sum(math.prod(t['shape']) for t in initial['tensors'].values())
        self.base_tensors, self.base_elements = initial['tensors'], elements
        require(result['status'] == 'passed' and result['device'] == 'cuda' and result['dtype'] == 'float32'
                and result['finetune_mode'] == 'full' and result['planned_steps'] == 2 and result['batch_size'] == BATCH
                and result['gradient_accumulation_steps'] == 1 and result['context_length'] == CONTEXT
                and result['prediction_length'] == HORIZON and result['model'] == MODEL_ID and result['revision'] == REVISION
                and result['expected_base_initial_state_sha256'] == BASE_SHA and result['purpose'] == GATE_PURPOSE,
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
        require(result['script_hashes'] == {PurePosixPath(n).name: sources[n]['sha256'] for n in (GATE_SCRIPT, RUNTIME_SCRIPT)}
                and all(result['script_hashes'][PurePosixPath(n).name] == self.config['frozen_files'][n]['sha256']
                        for n in (GATE_SCRIPT, RUNTIME_SCRIPT)), 'Engineering gate source hashes differ from the frozen release')
        require(result['artifact_hashes'] == {n: v['sha256'] for n, v in BASE_ARTIFACTS.items()},
                'Engineering gate base artifacts differ from the full Chronos-2 pin')
        quantiles = result['native_quantiles']
        require(isinstance(quantiles, list) and len(quantiles) == NATIVE_QUANTILES and quantiles.count(0.5) == 1
                and all(is_number(q) and 0 < q < 1 for q in quantiles) and quantiles == sorted(quantiles)
                and len(set(quantiles)) == NATIVE_QUANTILES, 'Engineering gate native quantile head differs')
        self.native_quantiles = quantiles
        require(result['versions'] == GATE_VERSIONS and result['cuda_execution_settings'] == CUDA_SETTINGS,
                'Engineering gate versions/precision differ')
        platform, probe = result['platform'], result['cuda_device_probe']
        require(platform['cuda_device_name'] in ALLOWED_GPUS and platform['cuda_capability'] == [8, 0]
                and platform['visible_gpu_count'] == 1 and platform['cuda_available'] is True
                and platform['python'] == '3.12.11' and platform['compiled_cuda'] == '13.2'
                and platform['torch_runtime_version'] == '2.15.0+cu132', 'Engineering gate GPU/build differs')
        drivers = probe['driver_versions']
        require(probe['arithmetic_probe_passed'] is True and isinstance(drivers, list) and len(drivers) == 1
                and driver_major(drivers[0]) >= MIN_DRIVER_MAJOR, 'Engineering gate driver/probe differs')
        self.observed_gpus[platform['cuda_device_name']] += 1
        self.observed_drivers[drivers[0]] += 1
        require(result['parameter_count'] == result['trainable_parameter_count'] == elements,
                'Engineering gate parameter count differs from the frozen base element count')
        background = load_npz(gate_dir / 'engineering_background.npz', ('fragments',))['fragments']
        require(background.dtype == np.float32 and background.shape == (BATCH, CONTEXT + HORIZON)
                and np.isfinite(background).all()
                and result['engineering_data_sha256'] == self.rec(gate_dir / 'engineering_background.npz')['sha256'],
                'Engineering gate fragments differ')
        expected = expected_batches(background, [list(range(BATCH))] * 2)
        intended = self.load(gate_dir / 'intended_schedule.json')
        require(set(intended) == {'seed', 'batches', 'scope'} and intended['seed'] == GATE_SEED
                and intended['batches'] == expected, 'Engineering gate intended inputs differ')
        audit = self.load(gate_dir / 'audit.json')
        require(audit['metadata'] == dict(base_initial_state_sha256=BASE_SHA, seed=GATE_SEED, model_revision=REVISION,
                                          model_id=MODEL_ID, purpose=GATE_PURPOSE)
                and audit['scientific_effect_experiment'] is False, 'Engineering gate ledger metadata differs')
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

    def check_peer(self):
        entry = self.export['workers'][f'worker{self.peer}']
        if self.peer_results is None:
            self.peer_scope = 'export_index_peer_entry_only_peer_results_not_provided'
            return
        peer = self.peer_results
        payload = self.read(peer / 'backup_manifest.json')
        manifest = parse_json(payload, 'peer backup_manifest.json')
        self.peer_manifest_record = record_bytes(payload)
        require(self.peer_manifest_record == dict(bytes=entry['manifest_bytes'], sha256=entry['manifest_sha256']),
                'Peer backup manifest differs from the exported peer manifest record')
        peer_order = self.peer_config['world_order']
        require(manifest['run_id'] == self.peer_run_id and manifest['worker_id'] == self.peer
                and all(manifest.get(k) is True for k in ('execution_complete', 'scientific_result_passed',
                                                           'copy_readback_passed', 'final_full_readback_passed'))
                and manifest['completed_worlds'] == peer_order and manifest['effect_metrics_computed'] is False,
                'Peer delivery is not the completed, unscored final peer run')
        require(not set(self.order) & set(peer_order) and sorted(self.order + peer_order) == [f'world_{n:02d}' for n in range(1, 9)],
                'Worker world rosters overlap or do not cover the eight worlds')
        files = manifest['files']
        require(not any(PurePosixPath(rel).name.startswith('parallel_') for rel in files)
                and not any(PurePosixPath(rel).name.startswith('parallel_') for rel in self.backup['files']),
                'Pairing artifacts present although block 1 has no pairing handshake')
        inventory = entry['current_inventory']
        used = ('package_receipt.json', 'engineering_gate_summary.json', 'scientific/batch_result.json',
                'real_exposure_progress.json')
        for name in used:
            item = files[name]
            require(item['source_stable_during_copy'] is True and self.rec(safe_join(peer, name)) == pin(item)
                    and inventory.get(name) == item['bytes'], 'Peer payload differs from peer manifest/inventory: ' + name)
        receipt = self.load(peer / 'package_receipt.json')
        require(receipt['run_id'] == self.peer_run_id and receipt['zip'] == self.bundle_manifest['bundle']
                and receipt['source_files'] == self.bundle_manifest['source_files'],
                'Peer ran a different source package')
        gate = self.load(peer / 'engineering_gate_summary.json')
        require(gate['status'] == 'passed' and gate['scientific_C_E_experiment'] is False and gate['model'] == MODEL_ID
                and gate['revision'] == REVISION and gate['base_initial_state_sha256'] == gate['base_final_state_sha256'] == BASE_SHA
                and gate['platform']['cuda_device_name'] in ALLOWED_GPUS
                and len(gate['cuda_device_probe']['driver_versions']) == 1
                and driver_major(gate['cuda_device_probe']['driver_versions'][0]) >= MIN_DRIVER_MAJOR,
                'Peer engineering gate differs from the block-1 contract')
        batch = self.load(peer / 'scientific/batch_result.json')
        require(batch['status'] == 'passed' and batch['worker_id'] == self.peer and batch['batch_run_id'] == self.peer_run_id
                and batch['world_order'] == peer_order and batch['effect_metrics_computed'] is False
                and batch['comparison_metrics_computed'] is False and batch['execution_config_sha256'] == CONFIG_SHA[self.peer]
                and batch['runner_sha256'] == self.runner_sha and batch['aggregator_sha256'] == self.aggregator_sha
                and batch['batch_gpu_name'] in ALLOWED_GPUS and batch['batch_gpu_name'] == gate['platform']['cuda_device_name']
                and batch['new_policy_count'] == TRAINED and batch['actual_total_optimizer_updates'] == TRAINED * STEPS
                and batch['evaluation_model_count'] == EVALUATED and batch['actual_total_evaluation_forwards'] == EVALUATED * FORWARDS
                and batch['final_weight_files'] == TRAINED, 'Peer unscored worker batch differs')
        progress = self.load(peer / 'real_exposure_progress.json')
        require(progress['status'] == 'passed' and progress['run_id'] == self.peer_run_id
                and progress['current_stage'] == 'final_readback' and progress['completed_worlds'] == peer_order
                and progress['pairing_handshake'] is False, 'Peer progress record differs')
        self.peer_gpu = batch['batch_gpu_name']
        self.peer_scope = 'peer_delivery_cross_checked'

    # ------------------------------------------------------------------ worlds
    def check_world(self, position, key):
        prefix = f'world_{position:02d}_{key}'
        self.stage_times[key] = []
        self.section(f'{key}/preflight', self.check_preflight, key, prefix)
        self.section(f'{key}/evaluate_F', self.check_evaluation, key, prefix, 'F')
        for policy in self.worlds[key]['arm_order']:
            self.section(f'{key}/train_{policy}', self.check_training, key, prefix, policy)
            self.section(f'{key}/evaluate_{policy}', self.check_evaluation, key, prefix, policy)
        self.section(f'{key}/completion', self.check_completion, key, prefix)

    def check_identity(self, value, key, label):
        wrong = mismatched(value, self.identity[key])
        require(not wrong, 'Stage identity differs (' + label + '): ' + ', '.join(wrong))

    def check_preflight(self, key, prefix):
        cell, row = self.sci / key, self.worlds[key]
        require(cell.is_dir() and (cell / 'arms').is_dir() and (cell / 'evaluation').is_dir()
                and {p.name for p in (cell / 'arms').iterdir() if p.is_dir()} == set(POLICIES)
                and {p.name for p in (cell / 'evaluation').iterdir() if p.is_dir()} == set(MODELS),
                'World arm/evaluation directories differ')
        pre = self.load(cell / 'preflight.json')
        key_problems(pre, PREFLIGHT_KEYS, 'preflight')
        require(pre['status'] == 'passed', 'Preflight not passed')
        self.check_identity(pre, key, 'preflight')
        gate_rel = 'evidence/controlled_startup/' + self.run_id + '_b8_gate/result.json'
        require(pre['batch_run_id'] == self.run_id and pre['batch_gpu_name'] in ALLOWED_GPUS
                and pre['gate_batch_run_id'] == self.run_id + '_b8_gate' and pre['gate_result_relative_path'] == gate_rel
                and pre['gate_receipt'] == self.rec(cell / 'gate_receipt.json'), 'Preflight run/GPU/gate binding differs')
        self.observed_gpus[pre['batch_gpu_name']] += 1
        require(pre['arm_order'] == row['arm_order'] == policy_order(row['world'])
                and pre['policy_order_rule'] == POLICY_ORDER_RULE, 'Preflight policy order differs')
        inputs = self.inputs.get(key)
        require(inputs is not None, 'Independently recomputed inputs unavailable for ' + key)
        require(set(pre['policies']) == set(POLICIES) and all(pre['policies'][p] == inputs['reports'][p] for p in POLICIES),
                'Preflight policy exposure reports differ from the frozen inputs')
        require(set(pre['intended_batches']) == set(POLICIES)
                and all(pre['intended_batches'][p] == inputs['batches'][p] for p in POLICIES),
                'Preflight intended input batches differ from independent recomputation')
        require(pre['intended_evaluation_context_hashes'] == inputs['evaluation_context_hashes'],
                'Preflight evaluation context fingerprints differ from independent recomputation')
        require(pre['evaluation_period_order'] == list(PERIODS) and pre['world_metadata_file'] == inputs['metadata_file'],
                'Preflight period order / world metadata binding differs')
        require(pre['evaluation_arrays_loaded'] is True and pre['evaluation_load_scope'] == EVAL_LOAD_SCOPE
                and pre['actual_training_updates'] == 0 and pre['model_predictions_generated'] is False
                and pre['scientific_effects_computed'] is False and pre['effect_metrics_computed'] is False,
                'Preflight crossed the training/scoring boundary')
        receipt = self.load(cell / 'gate_receipt.json')
        require(self.gate_result is not None, 'Verified engineering gate unavailable')
        require(isinstance(receipt, dict) and set(receipt) == {'status', 'result', 'files', 'batch_run_id', 'gate_result_relative_path'}
                and receipt['status'] == 'passed' and receipt['batch_run_id'] == self.run_id
                and receipt['gate_result_relative_path'] == gate_rel and receipt['result'] == self.gate_result
                and receipt['files'] == {n: self.rec(self.results / 'engineering_gate' / n) for n in GATE_FILES_IN_RECEIPT},
                'World gate receipt differs from this run\'s engineering gate')
        require(pre['batch_gpu_name'] == self.gate_result['platform']['cuda_device_name'],
                'Preflight GPU differs from this worker\'s engineering gate')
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
        row = self.worlds[key]
        directory = self.sci / key / 'arms' / policy
        result = self.load(directory / 'result.json')
        key_problems(result, TRAIN_RESULT_KEYS, 'train ' + policy)
        require(result['status'] == 'passed' and result['arm'] == result['policy_id'] == policy, 'Training not passed')
        self.check_identity(result, key, 'train ' + policy)
        require(result['configuration'] == self.training[key], 'Training configuration differs')
        require(result['final_weights_serialization_verified'] is True and result['evaluation_arrays_loaded'] is False
                and result['effect_metrics_computed'] is False and result['resume_supported'] is False
                and result['optimizer_checkpoint_saved'] is False
                and result['hard_timeout_seconds'] == self.config['limits']['train_seconds'],
                'Training boundary/serialization flags differ')
        require(self.base_elements is not None, 'Frozen base element count unavailable')
        require(result['actual_verified_optimizer_updates'] == STEPS and result['actual_forward_calls'] == STEPS
                and result['actual_consumed_training_examples'] == STEPS * BATCH and result['base_all_state_unchanged'] is True
                and result['base_initial_state_sha256'] == result['base_final_state_sha256'] == BASE_SHA
                and result['parameter_count'] == result['trainable_parameter_count'] == self.base_elements,
                'Training counts/base state differ')
        self.runtime(result, 'train ' + policy)
        artifacts = result['artifacts']
        require(self.backup is not None, 'Backup manifest unavailable')
        files = self.backup['files']
        base_rel = f'scientific/{key}/arms/{policy}/'
        listed = {rel[len(base_rel):] for rel in files if rel.startswith(base_rel)} - {'result.json'}
        require(isinstance(artifacts, dict) and set(artifacts) == set(ARM_FILES) - {'result.json'} == listed,
                'Training artifact roster differs')
        for name, item in artifacts.items():
            require(item == pin(files[base_rel + name]), 'Training artifact differs from final backup record: ' + name)
            if name != 'final_model/model.safetensors':
                require(self.rec(directory / name) == item, 'Training artifact local bytes differ: ' + name)
        inputs = self.inputs.get(key)
        require(inputs is not None, 'Independently recomputed inputs unavailable')
        expected = inputs['batches'][policy]
        require(self.load(directory / 'intended_schedule.json') == dict(arm=policy, world_id=row['world_id'], batches=expected),
                'Saved intended schedule differs from independent recomputation')
        audit = self.load(directory / 'audit.json')
        identity = dict(arm=policy, world_id=row['world_id'], policy_id=policy, world_key=key, worker_id=self.worker,
                        execution_config_sha256=CONFIG_SHA[self.worker])
        require(audit['metadata'] == dict(identity, base_initial_state_sha256=BASE_SHA, seed=row['training_seed'],
                                          model_revision=REVISION, model_id=MODEL_ID)
                and audit['scientific_effect_experiment'] is True, 'Training ledger metadata differs')
        ids = self.verify_ledger_inputs(audit, expected, STEPS, identity, f'{key}/{policy}')
        self.inputs_verified.add((key, policy))
        final = self.verify_ledger_chain(audit, STEPS, identity, f'{key}/{policy}')
        require(final == result['clone_final_state_sha256'], 'Committed update chain differs from the saved final state')
        mask = inputs['masks'][policy]
        counts = Counter(ids)
        canonical = sum(1 for i in ids if i >= PROBE_OFFSET and mask[i - PROBE_OFFSET] == 1)
        require(counts == Counter({i: ROUNDS for i in range(FRAGMENTS)}) and canonical == CANONICAL_DOSE[policy],
                'Committed dose differs')
        require(result['actual_dose'] == dict(
            policy_id=policy, fragment_presentations=len(ids), unique_fragments=len(counts),
            per_fragment_presentations={str(i): counts[i] for i in sorted(counts)}, label_scalar_presentations=len(ids) * HORIZON,
            exposed_evaluation_units=EXPOSED_UNITS[policy], canonical_target_pre_window_presentations=canonical,
            canonical_target_pre_label_presentations=canonical * HORIZON, scope=DOSE_SCOPE),
            'Recorded actual dose differs from independent recount')
        initial = self.verify_state(directory / 'base_initial_state.json', BASE_SHA)
        require(initial == self.verify_state(directory / 'base_final_state.json', BASE_SHA)
                and initial['tensors'] == self.base_tensors, 'Frozen base state changed during training')
        clone = self.verify_state(directory / 'clone_final_state.json', final)
        require(clone['sha256'] != BASE_SHA, 'Trained state equals the frozen base')
        self.same_architecture(clone['tensors'], f'{key}/{policy}')
        self.clone_states[(key, policy)] = clone
        self.chains_verified.add((key, policy))
        config = self.load(directory / 'final_model/config.json')
        require(config.get('architectures') == ['Chronos2Model']
                and config.get('chronos_config', {}).get('quantiles') == self.native_quantiles
                and config['chronos_config'].get('input_patch_size') == 16
                and config['chronos_config'].get('output_patch_size') == 16, 'Saved model architecture config differs')
        self.model_configs.setdefault('reference', config)
        require(config == self.model_configs['reference'], 'Saved model architecture config differs between models')
        weight = files[base_rel + 'final_model/model.safetensors']
        require(weight['sha256'] != BASE_WEIGHT_SHA, 'Trained weight file equals the frozen base model file')
        created, finished = utc(result['created_utc'], 'train'), utc(result['finished_utc'], 'train')
        events = audit['events']
        require(created <= utc(events[0]['utc'], 'ledger') and utc(events[-1]['utc'], 'ledger') <= finished,
                'Training ledger lies outside its training stage')
        self.chronology(key, 'train_' + policy, created, finished, prefix + '_train_' + policy)
        self.training_passed[(key, policy)] = STEPS
        summary = self.world_summaries.setdefault(key, dict(world=row['world'], world_id=row['world_id'],
                                                            training_seed=row['training_seed'],
                                                            arm_order=row['arm_order'], policies={}))
        summary['policies'][policy] = dict(final_state_sha256=final, weight_sha256=weight['sha256'],
                                           verified_updates=STEPS, ordered_input_batches_verified=STEPS,
                                           canonical_window_presentations=canonical)
        return result

    def verify_ledger_inputs(self, audit, expected, steps, identity, label):
        key_problems(audit, LEDGER_KEYS, 'ledger ' + label)
        require(audit['status'] == 'passed' and audit['resume_supported'] is False, 'Ledger not passed: ' + label)
        for counter in LEDGER_COUNTERS:
            require(audit[counter] == steps, f'Ledger counter {counter} differs: {label}')
        require(audit['actual_consumed_training_examples'] == steps * BATCH and audit['intended_batches'] == expected,
                'Ledger intended batches differ from independent recomputation: ' + label)
        events = audit['events']
        require(isinstance(events, list) and len(events) == 1 + 9 * steps
                and [e.get('kind') for e in events] == ['training_initialized'] + list(PHASES) * steps,
                'Ledger phase sequence differs: ' + label)
        times = [utc(e['utc'], label) for e in events]
        require(all(a <= b for a, b in zip(times, times[1:])), 'Ledger chronology differs: ' + label)
        if identity is not None:
            for event in events:
                require(all(event.get(k) == v for k, v in identity.items()), 'Ledger event identity differs: ' + label)
        else:
            require(not any(k in event for event in events for k in EVENT_IDENTITY_KEYS),
                    'Engineering ledger carries scientific identity: ' + label)
        ids = []
        for i in range(steps):
            phase = events[1 + 9 * i:1 + 9 * (i + 1)]
            require(all(e.get('schedule_index') == i for e in phase), f'Ledger schedule index differs at step {i}: {label}')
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
            require(is_number(phase[3]['value']), f'Nonfinite native loss at step {i}: {label}')
            gradient = phase[5]
            norm = gradient['l2_norm_after_native_clipping']
            require(gradient['finite'] is True and gradient['gradient_tensors'] == TENSORS and gradient['gradient_device'] == 'cuda'
                    and is_number(norm) and 0 < norm <= 1.00001 and gradient['checked_at'] == 'on_pre_optimizer_step_before_zero_grad',
                    f'Gradient evidence invalid at step {i}: {label}')
            require(phase[6].get('schedule_index') == i and phase[7]['cuda_synchronized'] is True,
                    f'Optimizer return not synchronized at step {i}: {label}')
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
        row = self.worlds[key]
        directory = self.sci / key / 'evaluation' / model
        result = self.load(directory / 'result.json')
        key_problems(result, EVAL_RESULT_KEYS, 'evaluate ' + model)
        require(result['status'] == 'passed' and result['arm'] == result['policy_id'] == model, 'Evaluation not passed')
        self.check_identity(result, key, 'evaluate ' + model)
        require(result['model_predictions_saved'] is True and result['effect_metrics_computed'] is False
                and result['actual_forward_calls'] == FORWARDS and result['independent_univariate_inputs'] == 3 * UNITS
                and result['prediction_shape'] == [3, UNITS, HORIZON] and result['native_prediction_dtype'] == 'float32'
                and result['model_state_unchanged'] is True
                and result['hard_timeout_seconds'] == self.config['limits']['evaluation_seconds'],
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
                    'Evaluation is not bound to this world\'s fresh training receipt')
            trained = self.load(train_path)
            expected_sha = trained['clone_final_state_sha256']
            cached = self.clone_states.get((key, model))
            expected_tensors = (cached['tensors'] if cached is not None and cached['sha256'] == expected_sha else
                                self.verify_state(self.sci / key / 'arms' / model / 'clone_final_state.json', expected_sha)['tensors'])
        require(isinstance(result['artifacts'], dict) and set(result['artifacts']) == set(EVAL_ARTIFACTS),
                'Evaluation artifact roster differs')
        for name, item in result['artifacts'].items():
            require(self.rec(directory / name) == item, 'Evaluation artifact bytes differ: ' + name)
        ident = self.identity[key]
        state = self.load(directory / 'evaluation_state.json')
        key_problems(state, EVAL_STATE_KEYS, 'evaluation_state ' + model)
        require(state['status'] == 'passed' and state['policy_id'] == model and not mismatched(state, ident)
                and state['sha256'] == result['evaluation_model_state_sha256'] == expected_sha and state['state_unchanged'] is True
                and state['forward_calls'] == FORWARDS and state['independent_univariate_inputs'] == 3 * UNITS
                and state['prediction_shape'] == [3, UNITS, HORIZON] and state['native_prediction_dtype'] == 'float32'
                and state['cross_learning'] is False and state['period_order'] == list(PERIODS)
                and self.native_quantiles is not None and state['native_quantiles'] == self.native_quantiles,
                'Evaluation reload state/median record differs')
        reloaded = self.verify_state(directory / 'evaluation_model_state.json', expected_sha)
        require(reloaded['tensors'] == expected_tensors,
                'Reloaded evaluation model tensors differ from the trained/serialized state' if model != 'F'
                else 'Reloaded F tensors differ from the frozen base')
        self.reloads_verified.add((key, model))
        header = npy_header(directory / 'predictions.npz')
        audit = self.load(directory / 'prediction_audit.json')
        key_problems(audit, PREDICTION_AUDIT_KEYS, 'prediction_audit ' + model)
        require(audit['status'] == 'passed' and audit['policy_id'] == model and not mismatched(audit, ident)
                and audit['forward_calls'] == FORWARDS == len(audit['events']) and audit['independent_inputs'] == 3 * UNITS
                and audit['cross_learning'] is False and audit['period_order'] == list(PERIODS),
                'Prediction ledger counters/identity differ')
        inputs = self.inputs.get(key)
        require(inputs is not None, 'Independently recomputed evaluation contexts unavailable')
        created, finished = utc(result['created_utc'], 'evaluate'), utc(result['finished_utc'], 'evaluate')
        event_identity = dict(arm=model, world_id=row['world_id'], policy_id=model, world_key=key, worker_id=self.worker,
                              execution_config_sha256=CONFIG_SHA[self.worker])
        nan_hash = array_hash(np.full((BATCH, HORIZON), np.nan, dtype=np.float32))
        previous = None
        for k, event in enumerate(audit['events']):
            key_problems(event, FORWARD_EVENT_KEYS, f'forward {k} of {key}/{model}')
            groups = event['group_ids']
            require(isinstance(groups, list) and len(groups) == BATCH == len(set(groups)) and all(is_int(g) for g in groups),
                    f'Forward {k} group isolation differs')
            require(not mismatched(event, event_identity) and event['input_start'] == BATCH * k
                    and event['input_end_exclusive'] == BATCH * k + BATCH and event['input_count'] == BATCH
                    and event['device'] == 'cuda' and event['num_output_patches'] == 1 and event['group_ids_dtype'] == 'int64',
                    f'Forward {k} identity/order differs')
            require(event['context_hash'] == inputs['evaluation_context_hashes'][k]
                    and event['group_ids_hash'] == array_hash(np.asarray(groups, dtype=np.int64))
                    and event['future_covariates_hash'] == nan_hash,
                    f'Forward {k} actual input fingerprints differ from independent recomputation')
            moment = utc(event['utc'], 'forward')
            require(created <= moment <= finished and (previous is None or previous <= moment),
                    f'Forward {k} lies outside the evaluation stage or out of order')
            previous = moment
            self.counters['evaluation_forwards_verified'] += 1
        self.chronology(key, 'evaluate_' + model, created, finished, prefix + '_evaluate_' + model)
        self.evaluation_passed[(key, model)] = FORWARDS
        self.counters['prediction_headers_verified'] += 1
        return dict(result=result, header=header)

    def check_completion(self, key, prefix):
        cell, row = self.sci / key, self.worlds[key]
        completion = self.load(cell / 'completion.json')
        require(completion == self.load(cell / 'result.json'), 'World result.json differs from its unscored completion')
        key_problems(completion, COMPLETION_KEYS, 'completion ' + key)
        require(completion['status'] == 'passed', 'Completion not passed')
        self.check_identity(completion, key, 'completion')
        require(self.backup is not None and self.aggregator_sha is not None, 'Backup manifest or release unavailable')
        pre = self.load(cell / 'preflight.json')
        evaluations = {m: self.load(cell / 'evaluation' / m / 'result.json') for m in MODELS}
        files = self.backup['files']
        constant = dict(
            batch_run_id=self.run_id, batch_gpu_name=pre['batch_gpu_name'], independent_unit='world',
            new_policy_count=len(POLICIES), evaluation_model_count=len(MODELS), arm_order=row['arm_order'],
            policy_order_rule=POLICY_ORDER_RULE, training_seed=row['training_seed'], started_utc=pre['created_utc'],
            finished_utc=evaluations[row['arm_order'][-1]]['finished_utc'],
            actual_optimizer_updates_per_policy={p: STEPS for p in POLICIES},
            actual_evaluation_forwards_per_model={m: FORWARDS for m in MODELS},
            actual_canonical_windows_per_policy=dict(CANONICAL_DOSE),
            actual_canonical_labels_per_policy={p: n * HORIZON for p, n in CANONICAL_DOSE.items()},
            final_weight_files={p: pin(files[weight_path(key, p)]) for p in POLICIES},
            final_model_weights_saved=True, model_predictions_saved=True, effect_metrics_computed=False,
            comparison_metrics_computed=False, scoring_deferred_until_both_workers_locally_validated=True,
            awaiting_peer_and_local_audit=True, preflight_file=self.rec(cell / 'preflight.json'),
            aggregator_sha256=self.aggregator_sha,
            prediction_provenance={m: dict(path=f'evaluation/{m}/predictions.npz',
                source='fresh_frozen_base_evaluation' if m == 'F' else 'fresh_audited_policy_training_and_evaluation',
                **self.rec(cell / 'evaluation' / m / 'predictions.npz')) for m in MODELS},
            evaluation_model_state_sha256_per_model={m: evaluations[m]['evaluation_model_state_sha256'] for m in MODELS},
            runtime_environment_per_model={m: {k: evaluations[m][k] for k in RUNTIME_KEYS} for m in MODELS},
            arm_result_files={p: self.rec(cell / 'arms' / p / 'result.json') for p in POLICIES},
            evaluation_result_files={m: self.rec(cell / 'evaluation' / m / 'result.json') for m in MODELS})
        wrong = mismatched(completion, constant)
        require(not wrong, 'Unscored completion differs: ' + ', '.join(wrong))
        require(not any(k in completion for k in FORBIDDEN_RESULT_KEYS), 'Completion carries score/effect fields')
        start, _ = self.interval(prefix + '_completion')
        require(self.stage_times[key] and self.stage_times[key][-1][2] <= start, 'Completion precedes the last evaluation')
        require([label for label, _, _ in self.stage_times[key]] == ['preflight', 'evaluate_F'] + [
            s + p for p in row['arm_order'] for s in ('train_', 'evaluate_')], 'World stage sequence incomplete or out of order')
        self.completions[key] = completion
        self.world_summaries.setdefault(key, {})['batch_gpu_name'] = completion['batch_gpu_name']

    # --------------------------------------------------------------- final
    def check_batch(self):
        batch = self.load(self.sci / 'batch_result.json')
        self.batch_record = self.rec(self.sci / 'batch_result.json')
        require(all(k in self.completions for k in self.order), 'Not every world completion verified')
        key_problems(batch, BATCH_KEYS, 'batch_result')
        gpu = self.completions[self.order[0]]['batch_gpu_name']
        constant = dict(
            status='passed', execution_id=self.config['execution_id'], experiment_id=EXPERIMENT_ID, worker_id=self.worker,
            batch_run_id=self.run_id, batch_gpu_name=gpu, world_count=WORLDS, completed_worlds=WORLDS,
            world_order=self.order, new_policy_count=TRAINED, evaluation_model_count=EVALUATED,
            actual_total_optimizer_updates=TRAINED * STEPS, actual_total_evaluation_forwards=EVALUATED * FORWARDS,
            actual_total_canonical_windows=WORKER_CANONICAL, actual_total_canonical_labels=WORKER_CANONICAL * HORIZON,
            actual_total_fragment_presentations=TRAINED * STEPS * BATCH, final_weight_files=TRAINED,
            weight_bytes=TRAINED * WEIGHT_BYTES, worlds=[self.completions[k] for k in self.order], independent_unit='world',
            prospective_frozen_design=True, statistical_confirmation_claimed=False, effect_metrics_computed=False,
            comparison_metrics_computed=False, all_worker_worlds_validated_unscored=True,
            scoring_deferred_until_both_workers_locally_validated=True, awaiting_peer_and_local_audit=True,
            automatic_next_experiment=False, execution_config_sha256=CONFIG_SHA[self.worker], runner_sha256=self.runner_sha,
            aggregator_sha256=self.aggregator_sha, new_model_execution_by_aggregator=False)
        wrong = mismatched(batch, constant)
        require(not wrong, 'Unscored worker batch differs: ' + ', '.join(wrong))
        require(not any(k in batch for k in FORBIDDEN_RESULT_KEYS), 'Worker batch carries score/effect fields')
        require(all(c['batch_gpu_name'] == gpu for c in self.completions.values()), 'Worlds of this worker used different GPUs')
        for left, right in zip(self.order, self.order[1:]):
            require(utc(self.completions[left]['finished_utc'], left) <= utc(self.completions[right]['started_utc'], right),
                    'Worker world execution order differs')
        start, end = self.interval(FINAL_AGGREGATE)
        require(start <= utc(batch['created_utc'], 'batch') <= end, 'Batch aggregation lies outside its supervised process')
        require(all(self.interval(f'world_{i:02d}_{k}_completion')[1] <= start for i, k in enumerate(self.order, 1)),
                'Batch aggregation precedes a world completion')
        require(utc(self.backup['copied_utc'], 'backup') >= end, 'Final backup precedes the worker aggregation')

    def check_progress(self):
        progress = self.load(self.results / 'real_exposure_progress.json')
        key_problems(progress, PROGRESS_KEYS, 'real_exposure_progress.json')
        wrong = mismatched(progress, dict(
            status='passed', run_id=self.run_id, worker_id=self.worker, world_count=WORLDS, world_order=self.order,
            completed_worlds=self.order, resume_supported=False, execution_config_sha256=CONFIG_SHA[self.worker],
            prospective_frozen_design=True, statistical_confirmation_claimed=False, pairing_handshake=False,
            current_world=self.order[-1], current_stage='final_readback'))
        require(not wrong and progress['batch_gpu_name'] in ALLOWED_GPUS and is_number(progress['elapsed_seconds'])
                and isinstance(progress['budget_semantics'], str), 'Final progress record differs: ' + ', '.join(wrong))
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
                completion = self.load(self.sci / key / 'completion.json')
                require(completion['final_weight_files'].get(policy) == pin(item),
                        'World completion weight record differs from the final backup record: ' + rel)
                require(not (self.results / rel).exists(), 'Unexpected local weight payload: ' + rel)
                total += item['bytes']
                shas.append(item['sha256'])
        require(len(shas) == TRAINED and total == TRAINED * WEIGHT_BYTES, 'Remote weight denominator differs')
        require(len(set(shas)) == TRAINED, 'Two trained models share one weight file SHA-256')
        self.weight_summary = dict(files=len(shas), bytes=total, unique_sha256=len(set(shas)))

    def check_hardware_summary(self):
        gpus, drivers = set(self.observed_gpus), set(self.observed_drivers)
        require(len(gpus) == 1 and gpus <= set(ALLOWED_GPUS) and (self.bound_gpu is None or gpus == {self.bound_gpu}),
                'Observed GPU records are not one allowed A100 model bound by the static and engineering gates: '
                + repr(dict(self.observed_gpus)))
        require(len(drivers) == 1 and all(driver_major(d) >= MIN_DRIVER_MAJOR for d in drivers)
                and (self.bound_driver is None or drivers == {self.bound_driver}),
                'Observed driver records are not one driver >= 580: ' + repr(dict(self.observed_drivers)))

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
        self.section('release', self.check_release, needs=('configuration',))
        self.section('notebook_pins', self.check_notebook, needs=('release',))
        self.section('frozen_inputs', self.check_frozen_inputs, needs=('configuration',))
        self.section('design_seed_rules', self.check_seed_rules, needs=('frozen_inputs',))
        self.section('backup_manifest', self.check_backup, needs=('configuration',))
        self.section('backup_flags', self.check_backup_flags, needs=('backup_manifest',))
        self.section('local_payloads', self.check_local_payloads, needs=('backup_manifest',))
        self.section('payload_roster', self.check_roster, needs=('backup_manifest', 'notebook_pins'))
        self.section('export_index', self.check_export_index, needs=('backup_manifest',))
        self.section('package_receipt', self.check_package, needs=('release',))
        self.section('environment_records', self.check_environment, needs=('configuration',))
        self.section('process_records', self.check_processes, needs=('notebook_pins',))
        self.section('engineering_gate', self.check_gate, needs=('release', 'process_records'))
        self.section('peer_cross_check', self.check_peer, needs=('export_index', 'release', 'backup_manifest'))
        if self.sections.get('configuration') == 'passed':
            for position, key in enumerate(self.order, 1):
                self.check_world(position, key)
        worlds = tuple(f'{k}/completion' for k in self.order) or ('configuration',)
        self.section('batch_result', self.check_batch, needs=('backup_manifest', 'release', 'process_records') + worlds)
        self.section('progress_record', self.check_progress, needs=('configuration',))
        self.section('remote_weights', self.check_remote_weights, needs=('backup_manifest', 'backup_flags', 'export_index'))
        self.section('hardware_summary', self.check_hardware_summary)
        self.section('stability', self.check_stability, needs=('backup_manifest', 'export_index', 'batch_result'))
        self.section('independence', self.check_independence)
        return self.compose(started)

    def compose(self, started):
        ok = lambda *names: all(self.sections.get(n) == 'passed' for n in names)  # noqa: E731
        worlds_ok = len(self.order) == WORLDS and all(ok(f'{k}/completion') for k in self.order)
        trained, evaluated = len(self.training_passed), len(self.evaluation_passed)
        completed = (ok('backup_manifest', 'backup_flags', 'local_payloads', 'payload_roster', 'process_records',
                        'batch_result', 'progress_record') and worlds_ok and trained == TRAINED and evaluated == EVALUATED)
        inputs_ok = (ok('frozen_inputs', 'design_seed_rules') and len(self.inputs_verified) == TRAINED
                     and len(self.preflights_verified) == WORLDS)
        chains_ok = ok('engineering_gate') and len(self.chains_verified) == TRAINED and len(self.reloads_verified) == EVALUATED
        remote_ok = (ok('remote_weights', 'export_index', 'backup_manifest', 'backup_flags')
                     and self.weight_summary['files'] == TRAINED)
        bundle_path = ROOT / 'dist' / BUNDLE_FILE
        identity = dict(worker_id=self.worker, run_id=self.backup['run_id'] if self.backup else RUN_IDS.get(self.worker),
                        execution_config_sha256=self.local_sources.get('execution_config_sha256'),
                        runner_sha256=self.local_sources.get('runner_sha256'),
                        worker_aggregator_sha256=self.local_sources.get('worker_aggregator_sha256'),
                        bundle_sha256=self.rec(bundle_path)['sha256'] if bundle_path.is_file() else None)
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
        states = Counter(self.sections.values())
        proof.update(
            status='passed_independent_local_worker_integrity' if passed else 'failed_independent_local_worker_integrity',
            created_utc=datetime.now(timezone.utc).isoformat(), audit_started_utc=started,
            failure_count=len(self.failures), failures=self.failures,
            section_summary=dict(total=len(self.sections), passed=states.get('passed', 0), failed=states.get('failed', 0),
                                 not_verified=states.get('not_verified', 0)),
            sections=self.sections,
            peer_results_cross_checked=self.peer_scope == 'peer_delivery_cross_checked', peer_check_scope=self.peer_scope,
            peer_run_id=RUN_IDS.get(self.peer), peer_backup_manifest=self.peer_manifest_record,
            peer_batch_gpu_name=self.peer_gpu, pairing_handshake=False, delivery_record_scope=self.delivery_scope,
            bound_gpu_name=self.bound_gpu, bound_driver_version=self.bound_driver,
            inputs=dict(results=project_path(self.results or self.args['results']),
                        export_index=dict(path=project_path(self.export_path or self.args['export_index']),
                                          **(self._records.get(str(self.export_path)) or {})),
                        peer_results=project_path(self.peer_results or self.args['peer_results']),
                        ignored_local_files=self.ignored_local_files),
            audit_script=file_record(__file__), field_contract=FIELD_CONTRACT,
            design_seed_rule_recomputation=self.seed_rule_summary,
            verification_counts=dict(sorted(self.counters.items())),
            weights=dict(self.weight_summary, local_files_present=0, local_tensors_read=0, local_bytes_read=0),
            worlds=self.world_summaries, observed_gpu_records=dict(self.observed_gpus),
            observed_driver_records=dict(self.observed_drivers),
            execution_scope=('Release ZIP, sources, configs and notebook pins; frozen inputs and design seed rules; all 96 '
                             'ordered actual input fingerprints per trained model and all 24 evaluation context '
                             'fingerprints per evaluated model recomputed from frozen local data; fresh models from the '
                             'frozen base; gradient/state chains; serialization/reload state equality; four unscored '
                             'worlds; GPU/driver/build/package records; supervised process records and commands; whole '
                             'non-weight payload readback; current Drive inventory. No production module import and no '
                             'effect- or metric-based pass criterion.'),
            evidence_boundary=EVIDENCE_BOUNDARY, prediction_values_decoded=False, metrics_computed=False,
            models_loaded=False, production_modules_imported=sorted(n for n in FORBIDDEN_MODULES if n in sys.modules),
            not_a_cryptographic_signature=True)
        return proof

    def contract_self_check(self, proof):
        problems = []
        for field in FIELD_CONTRACT['required_true_fields']:
            if field != 'audit_passed' and proof.get(field) is not True:
                problems.append('Required true field is not true: ' + field)
        for field in FIELD_CONTRACT['required_identity_fields']:
            value = proof.get(field)
            if field == 'worker_id':
                good = value == self.worker
            elif field == 'run_id':
                good = value == self.run_id
            else:
                good = is_hex64(value)
            if not good:
                problems.append('Identity field malformed: ' + field)
        for field in FIELD_CONTRACT['required_payload_records']:
            value = proof.get(field)
            if not (isinstance(value, dict) and is_int(value.get('bytes')) and is_hex64(value.get('sha256'))):
                problems.append('Payload record malformed: ' + field)
        for field, wanted in FIELD_CONTRACT['required_per_worker_counts'].items():
            if proof.get(field) != wanted or not is_int(proof.get(field)):
                problems.append(f'Count differs: {field}={proof.get(field)!r} expected {wanted!r}')
        if proof['actual_local_weight_tensors_read'] != 0 or not proof['weight_verification_boundary'].strip():
            problems.append('Weight reporting differs')
        if (proof['execution_config_sha256'] != CONFIG_SHA[self.worker] or proof['runner_sha256'] != self.runner_sha
                or proof['worker_aggregator_sha256'] != self.aggregator_sha or proof['bundle_sha256'] != self.bundle_sha
                or self.bundle_sha != BUNDLE_SHA):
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
    parser.add_argument('--peer-results', type=Path, help='Local copy of the peer worker run folder (cross-check)')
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
    try:
        with open(output, 'x', encoding='utf-8') as stream:
            stream.write(text)
    except FileExistsError:
        print('Refusing to overwrite existing proof: ' + str(output), file=sys.stderr)
        return 2
    print(json.dumps(dict(output=str(output), audit_passed=proof['audit_passed'], worker_id=proof['worker_id'],
                          run_id=proof.get('run_id'), section_summary=proof.get('section_summary'),
                          failure_count=len(proof.get('failures', [])),
                          first_failures=[f"{f['section']}: {f['reason']}" for f in proof.get('failures', [])[:8]]),
                     indent=2, ensure_ascii=False))
    return 0 if proof['audit_passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
