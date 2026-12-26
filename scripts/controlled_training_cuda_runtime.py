"""Audited, deterministic Chronos-2 batching and training; model/loss unchanged.

This module alone does not load weights or train. Its first supported execution
target is the separate bounded, synthetic-only CUDA startup script.
"""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import subprocess
from pathlib import Path
from packaging.version import Version
import time

import numpy as np
import torch
from transformers import TrainerCallback
from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
from chronos.chronos2.trainer import Chronos2Trainer
import chronos.chronos2.dataset as dataset_module

SOURCE_PINS = {
    'pipeline.py': '9fad1e4fb7251471463a40408a32d25d31b23b7afb88069911f095071b9b0599',
    'dataset.py': '90b34b05af99069972a33aa780019ab2fca7514e907b68921a2d5c9205584e0a',
    'trainer.py': '3868aaefd2477eb0d6a68b2b0c7309ad0f00d1d3b02fb8deb4f8f211afecbd88',
    'model.py': '2aaab2f90cc9bb486d69483cb1f0d11b593643ce54c97f4902958a7776905782',
    'preprocess.py': 'a6da6192bc3e51a24d7adee4398c7436ce56f532fbdcf8dcef4c0c366ee02246',
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode()+json.dumps(a.shape).encode()+a.tobytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def verify_torch_build(installed, reported, cuda_version):
    """Require the exact official CUDA 13.2 build selected for this startup.

    The public release alone is insufficient: a CPU or another CUDA build is
    an unreviewed environment. This checks provenance, not driver compatibility
    or successful execution on the currently allocated GPU.
    """
    parsed = Version(installed)
    runtime = Version(reported)
    expected = Version('2.15.0+cu132')
    if parsed != expected or runtime != expected or cuda_version != '13.2':
        raise RuntimeError('Unreviewed CUDA torch build: '+repr(
            dict(distribution=installed,runtime=reported,compiled_cuda=cuda_version)))
    return dict(distribution_version=installed, runtime_version=reported,
                compiled_cuda=cuda_version, cuda_build_execution_verified=False)


def require_cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA device is unavailable; no fallback')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Startup requires exactly one visible CUDA GPU')
    driver_query = subprocess.run(['nvidia-smi','--query-gpu=driver_version',
        '--format=csv,noheader'],check=True,capture_output=True,text=True,timeout=10)
    drivers = [line.strip() for line in driver_query.stdout.splitlines() if line.strip()]
    if not drivers or any(int(value.split('.')[0]) < 580 for value in drivers):
        raise RuntimeError('CUDA 13.2 startup requires NVIDIA driver major >=580')
    torch.cuda.set_device(0)
    if tuple(torch.cuda.get_device_capability(0)) < (7,5):
        raise RuntimeError('Torch 2.15 CUDA startup requires Turing sm75 or newer')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    probe = torch.ones((4,4),device='cuda:0',dtype=torch.float32)
    value = probe @ probe
    torch.cuda.synchronize(0)
    if not bool(torch.all(value == 4).item()):
        raise RuntimeError('CUDA FP32 startup arithmetic probe failed')
    return dict(driver_versions=drivers,arithmetic_probe_passed=True,
                probe_scope='4x4 float32 matrix product, no model or scientific data')


def verify_source_pins():
    wanted = {'chronos-forecasting':'2.3.2','transformers':'5.22.1','accelerate':'1.15.0'}
    actual = {p: version(p) for p in wanted}
    if actual != wanted:
        raise RuntimeError(f'Unreviewed training runtime versions: {actual}')
    actual['torch'] = version('torch')
    verify_torch_build(actual['torch'], torch.__version__, torch.version.cuda)
    root = Path(dataset_module.__file__).parent
    for name, expected in SOURCE_PINS.items():
        if file_hash(root/name) != expected:
            raise RuntimeError('Pinned Chronos source changed: '+name)
    return actual


def synchronize():
    torch.cuda.synchronize(0)


def state_snapshot(model):
    """Hash every parameter/buffer, checking finite floating values on audit CPU copies."""
    synchronize()
    records = {}
    for name, tensor in sorted(model.state_dict().items()):
        a = tensor.detach().to('cpu').contiguous().numpy()
        if np.issubdtype(a.dtype, np.floating) and not np.isfinite(a).all():
            raise RuntimeError('Nonfinite model state: '+name)
        records[name] = dict(shape=list(a.shape), dtype=str(a.dtype), sha256=array_hash(a))
    aggregate = hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(sha256=aggregate, tensor_count=len(records), tensors=records)


def gradient_evidence(model):
    synchronize()
    n = 0
    squares = 0.0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if parameter.grad.device.type != 'cuda':
            raise RuntimeError('Gradient left requested CUDA device: '+name)
        a = parameter.grad.detach().to('cpu').numpy()
        if not np.isfinite(a).all():
            raise RuntimeError('Nonfinite gradient before optimizer: '+name)
        squares += float(np.square(a,dtype=np.float64).sum())
        n += 1
    norm = math.sqrt(squares)
    if n == 0 or not math.isfinite(norm) or norm <= 0:
        raise RuntimeError('No finite nonzero gradient before optimizer')
    return dict(gradient_tensors=n, finite=True, l2_norm_after_native_clipping=norm,
                checked_at='on_pre_optimizer_step_before_zero_grad', gradient_device='cuda')


class AuditLedger:
    def __init__(self, path, expected, metadata, deadline_seconds=300):
        self.path = Path(path)
        self.expected = expected
        self.started = time.monotonic()
        self.deadline_seconds = deadline_seconds
        self.data = dict(status='initialized', created_utc=utc_now(), metadata=metadata,
                         intended_batches=expected, events=[], drawn_batches=0,
                         training_steps_entered=0, forward_attempted=0, backward_completed=0,
                         raw_optimizer_step_attempted=0, raw_optimizer_step_returned=0,
                         update_completed=0, actual_consumed_training_examples=0,
                         resume_supported=False, scientific_effect_experiment=False)
        self.persist()

    def deadline(self):
        if time.monotonic()-self.started > self.deadline_seconds:
            raise TimeoutError('Cooperative startup deadline exceeded; hard cap must be enforced by supervisor')

    def persist(self):
        self.data['updated_utc'] = utc_now()
        self.data['elapsed_seconds_including_audit'] = time.monotonic()-self.started
        atomic_json(self.path,self.data)

    def event(self, kind, **fields):
        self.data['events'].append(dict(kind=kind, utc=utc_now(), **fields))
        self.persist()


class ScheduledChronos2Dataset(Chronos2Dataset):
    """Finite schedule; no automatic replay/resume and no random record sampler."""
    def __init__(self, fragments, schedule, ledger, context_length=128, prediction_length=16):
        self.fragments = np.asarray(fragments,dtype=np.float32).copy()
        self.schedule = [list(ids) for ids in schedule]
        self.ledger = ledger
        self.iterations_started = 0
        if not self.schedule or not self.schedule[0]:
            raise ValueError('Schedule and every batch must be nonempty')
        b = len(self.schedule[0])
        if any(len(ids)!=b or len(set(ids))!=b for ids in self.schedule):
            raise ValueError('Each scheduled batch must have fixed size and distinct records')
        if self.fragments.ndim!=2 or self.fragments.shape[1]!=context_length+prediction_length:
            raise ValueError('Every record must contain exactly C+H values')
        if any(any(not isinstance(i, int) or i < 0 or i >= len(self.fragments) for i in ids) for ids in self.schedule):
            raise ValueError('Scheduled fragment id is out of range')
        if not np.isfinite(self.fragments).all():
            raise ValueError('Startup fragments must be fully observed and finite')
        super().__init__([torch.from_numpy(row.copy()) for row in self.fragments],
                         context_length=context_length,prediction_length=prediction_length,
                         batch_size=b,output_patch_size=16,min_past=context_length,mode=DatasetMode.TRAIN)

    def __iter__(self):
        self.iterations_started += 1
        if self.iterations_started != 1:
            raise RuntimeError('Schedule replay/resume is not implemented for this startup')
        for index, ids in enumerate(self.schedule):
            self.ledger.deadline()
            batch = self._build_batch(ids)
            batch.pop('target_idx_ranges')
            batch['_audit'] = dict(schedule_index=index,fragment_ids=ids)
            self.ledger.data['drawn_batches'] += 1
            self.ledger.event('drawn',schedule_index=index,fragment_ids=ids,
                              not_yet_counted_as_training_exposure=True)
            yield batch


def expected_batches(fragments, schedule, c=128, h=16):
    answer = []
    for index, ids in enumerate(schedule):
        a = fragments[ids]
        answer.append(dict(schedule_index=index,fragment_ids=list(ids),context_hash=array_hash(a[:,:c]),
                           target_hash=array_hash(a[:,c:]),full_window_hash=array_hash(a),
                           context_mask_hash=array_hash(np.ones((len(ids),c),dtype=bool)),
                           target_mask_hash=array_hash(np.ones((len(ids),h),dtype=bool)),
                           future_covariates_hash=array_hash(np.full((len(ids),h),np.nan,dtype=np.float32)),
                           group_ids=list(range(len(ids))),group_ids_hash=array_hash(np.arange(len(ids),dtype=np.int64)),
                           context_length=c,prediction_length=h,num_output_patches=1))
    return answer


class AuditedChronos2Trainer(Chronos2Trainer):
    def __init__(self, *args, audit_ledger, **kwargs):
        self.audit = audit_ledger
        self.pending = None
        self.last_state = None
        self.forward_handle = None
        self.optimizer_handles = []
        super().__init__(*args, **kwargs)
        if self.args.device.type!='cuda' or self.args.gradient_accumulation_steps!=1 or self.args.dataloader_num_workers!=0:
            raise RuntimeError('Startup requires CUDA, G=1, and main-process data loading')
        if self.args.world_size != 1 or self.args.n_gpu != 1:
            raise RuntimeError('Startup requires one process and one visible GPU')
        if self.args.bf16 or self.args.fp16 or self.args.tf32:
            raise RuntimeError('Mixed precision/TF32 not allowed in this startup')
        if self.args.gradient_checkpointing:
            raise RuntimeError('Startup requires one forward per batch, no gradient checkpointing')
        if self.eval_dataset is not None:
            raise RuntimeError('Startup must not evaluate or select a checkpoint')
        self.add_callback(UpdateAuditCallback(self))
        self.forward_handle = self.model.register_forward_pre_hook(self._forward_pre_hook,with_kwargs=True)

    def _validate_batch(self, inputs, index, require_cuda=False):
        e = self.audit.expected[index]
        allowed = {'context','future_target','future_covariates','group_ids','num_output_patches'}
        if set(inputs)!=allowed:
            raise RuntimeError('Unexpected model fields or leaked audit metadata: '+str(set(inputs)))
        arrays = {}
        for k in ['context','future_target','future_covariates','group_ids']:
            tensor = inputs[k]
            if require_cuda and tensor.device.type!='cuda':
                raise RuntimeError('Training model input is not on CUDA: '+k)
            arrays[k] = tensor.detach().to('cpu').contiguous().numpy()
        if arrays['context'].dtype!=np.float32 or arrays['future_target'].dtype!=np.float32:
            raise RuntimeError('Startup model input dtype is not float32')
        actual = dict(context_hash=array_hash(arrays['context']),target_hash=array_hash(arrays['future_target']),
                      full_window_hash=array_hash(np.concatenate([arrays['context'],arrays['future_target']],axis=1)),
                      context_mask_hash=array_hash(np.isfinite(arrays['context'])),
                      target_mask_hash=array_hash(np.isfinite(arrays['future_target'])),
                      future_covariates_hash=array_hash(arrays['future_covariates']),
                      group_ids_hash=array_hash(arrays['group_ids']))
        for key, value in actual.items():
            if value!=e[key]:
                raise RuntimeError(f'Consumed batch disagrees with schedule at {index}: {key}')
        if arrays['group_ids'].tolist()!=e['group_ids'] or inputs['num_output_patches']!=1:
            raise RuntimeError('Group or patch isolation mismatch')
        return actual

    def _forward_pre_hook(self, model, positional, inputs):
        if self.pending is None or positional or not model.training:
            raise RuntimeError('Unscheduled or non-training model forward')
        if self.pending.get('forward_attempted'):
            raise RuntimeError('Repeated model forward for one startup microbatch')
        self.audit.deadline()
        synchronize()
        actual = self._validate_batch(inputs,self.pending['schedule_index'],True)
        self.pending['forward_attempted'] = True
        self.audit.data['forward_attempted'] += 1
        self.audit.event('forward_attempted',schedule_index=self.pending['schedule_index'],
                         actual_batch_hashes=actual,device='cuda',not_yet_optimizer_committed=True)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(model,inputs,return_outputs=return_outputs,num_items_in_batch=num_items_in_batch)
        loss = result[0] if return_outputs else result
        synchronize()
        value = float(loss.detach().to('cpu').item())
        if not math.isfinite(value):
            raise RuntimeError('Nonfinite native Chronos loss before backward')
        self.pending['native_loss'] = value
        self.audit.event('finite_native_training_loss',schedule_index=self.pending['schedule_index'],value=value,
                         scope='Engineering finite-value check, not a scientific effect or evaluation score')
        return result

    def training_step(self, model, inputs, num_items_in_batch=None):
        if self.pending is not None:
            raise RuntimeError('Previous microbatch has not been optimizer-committed')
        metadata = inputs.pop('_audit',None)
        if metadata is None:
            raise RuntimeError('Missing planned schedule identity')
        index = metadata['schedule_index']
        expected_index = self.audit.data['training_steps_entered']
        if index!=expected_index or metadata['fragment_ids']!=self.audit.expected[index]['fragment_ids']:
            raise RuntimeError('Skipped/reordered/replayed consumption')
        self._validate_batch(inputs,index)
        self.pending = dict(schedule_index=index,fragment_ids=metadata['fragment_ids'],
                            started_monotonic=time.monotonic(),forward_attempted=False,backward_completed=False)
        self.audit.data['training_steps_entered'] += 1
        self.audit.event('training_step_entered',schedule_index=index)
        loss = super().training_step(model,inputs,num_items_in_batch=num_items_in_batch)
        synchronize()
        if not self.pending['forward_attempted'] or not math.isfinite(float(loss.to('cpu').item())):
            raise RuntimeError('Backward returned without a finite audited forward')
        self.pending['backward_completed'] = True
        self.audit.data['backward_completed'] += 1
        self.audit.event('backward_completed',schedule_index=index,not_yet_optimizer_committed=True)
        return loss

    def close_audit_hooks(self):
        if self.forward_handle is not None:
            self.forward_handle.remove()
        for handle in self.optimizer_handles:
            handle.remove()


class UpdateAuditCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self,args,state,control,model=None,optimizer=None,**kwargs):
        t = self.trainer
        t.audit.deadline()
        if state.global_step!=0:
            raise RuntimeError('This startup does not support resume')
        for name,p in model.named_parameters():
            if p.device.type!='cuda' or p.dtype!=torch.float32:
                raise RuntimeError('Non-CUDA/non-float32 training parameter: '+name)
        underlying = getattr(optimizer,'optimizer',optimizer)
        if not isinstance(underlying,torch.optim.AdamW):
            raise RuntimeError('Expected native torch.optim.AdamW')
        if underlying.defaults.get('fused') or any(g.get('fused') for g in underlying.param_groups):
            raise RuntimeError('Fused optimizer forbidden in CUDA startup')
        if underlying.state:
            raise RuntimeError('Fresh optimizer unexpectedly has prior state')
        t.last_state = state_snapshot(model)
        if t.last_state['sha256']!=t.audit.data['metadata']['base_initial_state_sha256']:
            raise RuntimeError('Clone initialization differs from base before training')

        def pre_hook(optimizer,args,kwargs):
            if t.pending is None or not t.pending.get('gradient_evidence'):
                raise RuntimeError('Optimizer attempted without finite audited gradients')
            t.audit.data['raw_optimizer_step_attempted'] += 1
            t.audit.event('raw_optimizer_step_attempted',schedule_index=t.pending['schedule_index'])

        def post_hook(optimizer,args,kwargs):
            synchronize()
            t.audit.data['raw_optimizer_step_returned'] += 1
            t.pending['optimizer_step_returned'] = True
            t.audit.event('raw_optimizer_step_returned',schedule_index=t.pending['schedule_index'],
                          cuda_synchronized=True,not_yet_full_update_audited=True)

        t.optimizer_handles = [underlying.register_step_pre_hook(pre_hook),underlying.register_step_post_hook(post_hook)]
        t.audit.event('training_initialized',initial_state_sha256=t.last_state['sha256'],
                      optimizer_class=type(underlying).__name__,fresh_optimizer_state=True)

    def on_pre_optimizer_step(self,args,state,control,model=None,**kwargs):
        t = self.trainer
        t.audit.deadline()
        if t.pending is None or not t.pending['backward_completed']:
            raise RuntimeError('Optimizer event without completed backward')
        evidence = gradient_evidence(model)
        t.pending['gradient_evidence'] = evidence
        t.audit.event('finite_gradients_before_optimizer',schedule_index=t.pending['schedule_index'],**evidence)

    def on_step_end(self,args,state,control,model=None,**kwargs):
        t = self.trainer
        synchronize()
        pending = t.pending
        if pending is None or not pending.get('optimizer_step_returned') or not pending.get('gradient_evidence'):
            raise RuntimeError('Global step advanced without audited underlying optimizer completion')
        if t.accelerator.optimizer_step_was_skipped:
            raise RuntimeError('Optimizer step was skipped; no successful-update claim')
        if state.global_step != t.audit.data['raw_optimizer_step_returned'] or state.global_step != t.audit.data['update_completed']+1:
            raise RuntimeError('Optimizer hook/global-step/commit counters disagree')
        new_state = state_snapshot(model)
        before = t.last_state
        if new_state['sha256']==before['sha256']:
            raise RuntimeError('Optimizer returned but no parameter/buffer value changed')
        changed = [k for k,v in new_state['tensors'].items() if v!=before['tensors'][k]]
        parameter_names = set(dict(model.named_parameters()))
        changed_parameters = [name for name in changed if name in parameter_names]
        if not changed_parameters:
            raise RuntimeError('Only buffers changed; no trainable parameter update verified')
        t.audit.data['update_completed'] += 1
        t.audit.data['actual_consumed_training_examples'] += len(pending['fragment_ids'])
        t.audit.event('update_completed',optimizer_step=state.global_step,schedule_index=pending['schedule_index'],
                      fragment_ids=pending['fragment_ids'],state_before=before['sha256'],state_after=new_state['sha256'],
                      changed_state_tensor_count=len(changed),all_state_finite=True,
                      changed_parameter_tensor_count=len(changed_parameters),
                      gradient_evidence=pending['gradient_evidence'],
                      elapsed_seconds_including_audit=time.monotonic()-pending['started_monotonic'],
                      current_cuda_allocated_bytes=torch.cuda.memory_allocated(0),
                      current_cuda_reserved_bytes=torch.cuda.memory_reserved(0),
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0))
        t.last_state = new_state
        t.pending = None
        t.audit.deadline()
