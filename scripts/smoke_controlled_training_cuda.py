"""Bounded engineering-only CUDA training startup on newly generated background data.

Run under an external 300-second process supervisor. The internal deadline is
cooperative and cannot interrupt a stuck accelerator kernel. No study data,
evaluation file, scientific C/E model, or effect metric is accessed.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'autogluon/chronos-2-synth'
REVISION = '3607918a9fd027d5c465d8213e46b98e2c041cea'
ARTIFACTS = {
    'config.json': (971,'01fd2b164b1ea49588624d369c37fcd67acfc12735c1082d79f5ec14a4d7cf37'),
    'model.safetensors': (475963368,'920a3344726a8026c9335d38ae1a2bfa9b7d659c1b8fe0b0af8d5f775863422e'),
}


def prepare_output_path(requested):
    """Create a new output only inside the real project startup directory."""
    root = ROOT.resolve()
    allowed = root/'evidence/controlled_startup'
    if allowed.resolve() != allowed:
        raise RuntimeError('Startup directory must not redirect outside its literal project path')
    output = Path(requested).resolve()
    if not output.is_relative_to(allowed) or output == allowed:
        raise RuntimeError('Output must be a new child directory of evidence/controlled_startup')
    output.mkdir(parents=True,exist_ok=False)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cuda'],default='cuda')
    parser.add_argument('--steps',type=int,choices=[2,3,4],default=2)
    parser.add_argument('--batch-size',type=int,choices=[1,2,4,8],default=2)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    output = prepare_output_path(args.output)
    report = dict(status='initializing',created_utc=datetime.now(timezone.utc).isoformat(),
                  purpose='Engineering-only CUDA training startup; independent synthetic background data',
                  device='cuda',dtype='float32',finetune_mode='full',planned_steps=args.steps,
                  batch_size=args.batch_size,gradient_accumulation_steps=1,
                  context_length=128,prediction_length=16,model=MODEL,revision=REVISION,
                  training_data_source='New engineering background fragments generated within this script',
                  study_dataset_opened=False,evaluation_data_opened=False,scientific_C_E_experiment=False,
                  model_predictions_saved=False,effect_metrics_computed=False,resume_supported=False,
                  hard_timeout_requirement='Execute under external 300-second process supervisor',
                  actual_verified_optimizer_updates=0,actual_consumed_training_examples=0)
    result_path = output/'result.json'
    def write_report():
        temp=result_path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        temp.replace(result_path)
    write_report()
    ledger = None
    trainer = None
    base = None
    initial = None
    started = time.monotonic()
    try:
        if int(os.environ.get('WORLD_SIZE','1'))!=1 or int(os.environ.get('LOCAL_RANK','-1')) not in (-1,0):
            raise RuntimeError('Single-process startup required')
        # Local cached files only; no credentials or network downloads are used.
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
        os.environ['TOKENIZERS_PARALLELISM']='false'
        import numpy as np
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import TrainingArguments
        from chronos import Chronos2Pipeline
        from chronos.chronos2.model import Chronos2Model
        from controlled_training_cuda_runtime import (AuditLedger,AuditedChronos2Trainer,ScheduledChronos2Dataset,
             array_hash,atomic_json,expected_batches,file_hash,state_snapshot,synchronize,verify_source_pins,require_cuda_device)
        if not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA device is unavailable; no fallback')
        report['versions']=verify_source_pins()
        report['cuda_device_probe']=require_cuda_device()
        report['platform']=dict(python=platform.python_version(),platform=platform.platform(),
                                cuda_available=torch.cuda.is_available(),compiled_cuda=torch.version.cuda,
                                torch_runtime_version=torch.__version__,visible_gpu_count=torch.cuda.device_count(),
                                cuda_device_name=torch.cuda.get_device_name(0),
                                cuda_capability=list(torch.cuda.get_device_capability(0)))
        report['script_hashes']={p.name:file_hash(p) for p in [Path(__file__),ROOT/'scripts/controlled_training_cuda_runtime.py']}
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.set_float32_matmul_precision('highest')
        torch.cuda.reset_peak_memory_stats(0)
        report['cuda_execution_settings'] = dict(matmul_tf32=False,cudnn_tf32=False,
            cudnn_benchmark=False,float32_matmul_precision='highest',
            exact_bitwise_reproducibility_claimed=False)
        report['artifact_hashes']={}
        snapshot=None
        for name,(size,expected_sha) in ARTIFACTS.items():
            cached=Path(hf_hub_download(MODEL,name,revision=REVISION,local_files_only=True,token=False)).absolute()
            candidate=cached.parent
            if candidate.name!=REVISION or candidate.parent.name!='snapshots' or candidate.parent.parent.name!='models--autogluon--chronos-2-synth':
                raise RuntimeError('Unexpected cached model repository/revision path')
            if snapshot is not None and snapshot!=candidate:
                raise RuntimeError('Config and weight snapshots differ')
            snapshot=candidate
            if cached.stat().st_size!=size or file_hash(cached)!=expected_sha:
                raise RuntimeError('Pinned cached model artifact mismatch: '+name)
            report['artifact_hashes'][name]=expected_sha
        config=json.loads((snapshot/'config.json').read_text())
        if config['chronos_config']['output_patch_size']!=16 or config['chronos_config']['input_patch_size']!=16:
            raise RuntimeError('Unexpected patch configuration')
        seed=73190421
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        r=np.random.default_rng(seed)
        t=np.arange(144,dtype=np.float32)
        fragments=np.stack([(20+2*np.sin(2*np.pi*t/7+float(r.uniform(-1,1)))+
                             r.normal(0,.3,144)).astype(np.float32) for _ in range(args.batch_size)])
        schedule=[list(range(args.batch_size)) for _ in range(args.steps)]
        intended=expected_batches(fragments,schedule)
        np.savez(output/'engineering_background.npz',fragments=fragments)
        atomic_json(output/'intended_schedule.json',dict(seed=seed,batches=intended,
                     scope='Repeated independent engineering fragments, no study/evaluation windows'))
        report['engineering_data_sha256']=file_hash(output/'engineering_background.npz')
        report['status']='loading_pinned_base';write_report()
        base=Chronos2Pipeline.from_pretrained(str(snapshot),device_map='cuda:0',dtype=torch.float32,local_files_only=True).model
        base.eval()
        for p in base.parameters():p.requires_grad_(False)
        initial=state_snapshot(base)
        atomic_json(output/'base_initial_state.json',initial)
        report['base_initial_state_sha256']=initial['sha256']
        report['status']='cloning_for_startup';write_report()
        clone=Chronos2Model(deepcopy(base.config)).to(device='cuda:0',dtype=torch.float32)
        clone.load_state_dict(base.state_dict())
        for p in clone.parameters():p.requires_grad_(True)
        clone_initial=state_snapshot(clone)
        if clone_initial['sha256']!=initial['sha256']:
            raise RuntimeError('New training clone differs from frozen base')
        base_params=dict(base.named_parameters())
        if any(p.data_ptr()==base_params[n].data_ptr() for n,p in clone.named_parameters()):
            raise RuntimeError('Training clone shares parameter storage with frozen base')
        report['parameter_count']=sum(p.numel() for p in clone.parameters())
        report['trainable_parameter_count']=sum(p.numel() for p in clone.parameters() if p.requires_grad)
        report['clone_initial_equals_base']=True
        ledger=AuditLedger(output/'audit.json',intended,
                           dict(base_initial_state_sha256=initial['sha256'],seed=seed,
                                model_revision=REVISION,purpose=report['purpose']),
                           deadline_seconds=max(1,300-(time.monotonic()-started)))
        dataset=ScheduledChronos2Dataset(fragments,schedule,ledger)
        training_args=TrainingArguments(output_dir=str(output/'trainer'),
             per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=args.batch_size,
             learning_rate=1e-6,lr_scheduler_type='linear',warmup_steps=0,optim='adamw_torch',
             max_steps=args.steps,gradient_accumulation_steps=1,dataloader_num_workers=0,
             dataloader_pin_memory=False,dataloader_persistent_workers=False,
             bf16=False,fp16=False,tf32=False,use_cpu=False,report_to='none',
             logging_strategy='no',logging_nan_inf_filter=False,disable_tqdm=True,
             save_strategy='no',eval_strategy='no',load_best_model_at_end=False,
             seed=seed,data_seed=seed,remove_unused_columns=False,max_grad_norm=1.0)
        if training_args.device.type!='cuda':
            raise RuntimeError('TrainingArguments selected a device other than CUDA')
        trainer=AuditedChronos2Trainer(model=clone,args=training_args,train_dataset=dataset,audit_ledger=ledger)
        report['status']='training_startup';write_report()
        train_started=time.monotonic()
        trainer.train()
        synchronize()
        report['training_elapsed_seconds_including_audit']=time.monotonic()-train_started
        final=state_snapshot(clone)
        base_final=state_snapshot(base)
        atomic_json(output/'clone_final_state.json',final)
        atomic_json(output/'base_final_state.json',base_final)
        counters=ledger.data
        if not (counters['update_completed']==counters['raw_optimizer_step_returned']==trainer.state.global_step==args.steps):
            raise RuntimeError('Final verified optimizer update count differs from schedule')
        if counters['actual_consumed_training_examples']!=args.steps*args.batch_size or counters['forward_attempted']!=args.steps:
            raise RuntimeError('Final consumed data/forward count differs from schedule')
        if counters['drawn_batches']!=args.steps or trainer.pending is not None:
            raise RuntimeError('Unused prefetched batch or uncommitted microbatch remains')
        if base_final['sha256']!=initial['sha256'] or final['sha256']==initial['sha256']:
            raise RuntimeError('Base changed or clone did not change')
        report.update(status='passed',base_final_state_sha256=base_final['sha256'],
                      base_all_state_unchanged=True,clone_final_state_sha256=final['sha256'],
                      clone_parameters_changed=True,actual_verified_optimizer_updates=counters['update_completed'],
                      actual_consumed_training_examples=counters['actual_consumed_training_examples'],
                      actual_forward_calls=counters['forward_attempted'],
                      final_cuda_allocated_bytes=torch.cuda.memory_allocated(0),
                      final_cuda_reserved_bytes=torch.cuda.memory_reserved(0),
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0),
                      timing_caveat='Includes full-state/gradient CPU audit copies, synchronization and logging; not pure-training throughput or a scientific runtime forecast.')
        ledger.data['status']='passed';ledger.persist()
    except BaseException as exc:
        report.update(status='failed',error_type=type(exc).__name__,error_message=str(exc),traceback=traceback.format_exc(),
                      partial_training_state_may_exist=True)
        if ledger is not None:
            report['actual_verified_optimizer_updates']=ledger.data['update_completed']
            report['actual_consumed_training_examples']=ledger.data['actual_consumed_training_examples']
            report['raw_optimizer_step_attempted']=ledger.data['raw_optimizer_step_attempted']
            report['raw_optimizer_step_returned']=ledger.data['raw_optimizer_step_returned']
            report['actual_forward_calls']=ledger.data['forward_attempted']
            ledger.data.update(status='failed',failure_stage='See events; uncommitted optimizer work must not be treated as zero exposure',
                               error_type=type(exc).__name__,error_message=str(exc))
            ledger.persist()
        if base is not None and initial is not None:
            try:
                base_final=state_snapshot(base)
                report['base_all_state_unchanged']=base_final['sha256']==initial['sha256']
                report['base_final_state_sha256']=base_final['sha256']
            except BaseException as state_exc:
                report['base_final_verification']='unresolved_after_failure: '+type(state_exc).__name__
        raise
    finally:
        if trainer is not None:trainer.close_audit_hooks()
        report['elapsed_seconds_including_loading_and_audit']=time.monotonic()-started
        report['finished_utc']=datetime.now(timezone.utc).isoformat()
        write_report()
        print(json.dumps({k:report[k] for k in ['status','actual_verified_optimizer_updates','actual_consumed_training_examples','scientific_C_E_experiment']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
