"""TPAMI learning-rate pilot runner (protocol/tpami_lr_pilot_design_v01.json with amendments A and B).

One job per invocation:  python3 run_tpami_lr_pilot_v01.py --job JOB_ID --out RUN_DIR
Results go to RUN_DIR/jobs/JOB_ID/ (result.json, predictions.npz; Chronos-2 also audit.json).
Families: chronos2 runs the native Block-1 path (controlled_training_cuda_runtime.py, Chronos2Trainer) in the
'chronos' environment; timesfm25, moirai2 and tirex run scripts/tpami_model_adapters_v01.py in the 'newfam'
environment. job_list() is the frozen order; the notebook stops at the first failed job. Amendment A
(protocol/tpami_lr_pilot_design_v01_amendment_a.json): a non-finite loss, gradient norm or prediction in a new-family
training job ends that job with status 'nonfinite' and exit code 0, and the run continues; every job must run on an
NVIDIA A100-SXM4-40GB (the Block-1 GPU model). Amendment B (protocol/tpami_lr_pilot_design_v01_amendment_b.json):
the Chronos-2 snapshot directory and evaluation loading follow the Block-1 runner exactly. No scores are computed
here; selection happens once, locally, in scripts/analyze_tpami_lr_pilot_v01.py.
"""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import argparse, gc, hashlib, json, os, platform, random, shutil, subprocess, sys, time, traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
DESIGN = ROOT / 'protocol/tpami_lr_pilot_design_v01.json'
DESIGN_SHA = 'c23c978994e9c87eaebc97bf8c107dbf5484468e42754ab41d3dd015181fe798'
AMENDMENT = ROOT / 'protocol/tpami_lr_pilot_design_v01_amendment_a.json'
AMENDMENT_SHA = '423a926ae2a84f2efff1d52270d601131a2d554128570a8974c1aba18db489b0'
REQUIRED_GPU = 'NVIDIA A100-SXM4-40GB'
AMENDMENT_B = ROOT / 'protocol/tpami_lr_pilot_design_v01_amendment_b.json'
AMENDMENT_B_SHA = 'e709e5f971b5952ee688528aa39302aa73814ebe9ac3a564c9fbf8e50ab9137c'
CHRONOS_CACHE_DIR = 'models--autogluon--chronos-2'
PILOT = ROOT / 'data/controlled/tpami_lr_pilot_v01'
B1 = ROOT / 'data/controlled/real_exposure_v01'
FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
NEW = ('timesfm25', 'moirai2', 'tirex')
LRS = {'chronos2': (1e-06,), 'timesfm25': (1e-06, 3e-06, 1e-05), 'moirai2': (1e-06, 3e-06, 1e-05), 'tirex': (1e-06, 3e-06, 1e-05)}
WORLDS = ('pilot_01', 'pilot_02')
STEPS, BATCH, C_LEN, H_LEN = 96, 8, 128, 16
PERIODS = ('pre', 'post_near', 'post_far')
CHRONOS = dict(id='autogluon/chronos-2', revision='60088152a34e242427b44c3100014473a0157d53',
               base_sha='f0bbb6385210732175906dc4b13db750cb061fef068b60f388f43241d0ec762e',
               artifacts={'config.json': (1067, 'ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031'),
                          'model.safetensors': (477930472, 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42')})
CHRONOS_TRAINING = dict(weight_decay=0.0, adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-08, max_grad_norm=1.0,
                        lr_scheduler_type='linear', warmup_steps=0, optim='adamw_torch', gradient_accumulation_steps=1,
                        dataloader_num_workers=0, dataloader_pin_memory=False, dataloader_persistent_workers=False,
                        bf16=False, fp16=False, tf32=False, gradient_checkpointing=False, remove_unused_columns=False,
                        eval_strategy='no', save_strategy='no', load_best_model_at_end=False)
GATE_REL_TOL = 1e-05
# Local CPU test mode for the adapter path only; the notebook never sets these variables.
TEST_MODE = os.environ.get('TPAMI_PILOT_TEST') == '1'
DEVICE = os.environ.get('TPAMI_PILOT_DEVICE', 'cuda:0') if TEST_MODE else 'cuda:0'
TEST_STEPS = int(os.environ.get('TPAMI_PILOT_TEST_STEPS', '2')) if TEST_MODE else None
TEST_BATCH = int(os.environ.get('TPAMI_PILOT_TEST_BATCH', '8')) if TEST_MODE else None
TEST_FORCE_NONFINITE_STEP = int(os.environ.get('TPAMI_PILOT_TEST_FORCE_NONFINITE_STEP', '-1')) if TEST_MODE else -1


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def now():
    return datetime.now(timezone.utc).isoformat()


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''):
            h.update(block)
    return h.hexdigest()


def array_hash(a):
    """Identical to controlled_training_cuda_runtime.array_hash."""
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + json.dumps(a.shape).encode() + a.tobytes()).hexdigest()


def write_json(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n'); tmp.replace(path)


def job_list():
    jobs = [dict(id=f'gate_{f}', kind='gate', family=f) for f in NEW]
    jobs.append(dict(id='block1_repro_chronos2_world_01_C', kind='train', family='chronos2', world='block1_world_01', policy='C', lr=1e-06))
    for f in FAMILIES:
        for w in WORLDS:
            jobs.append(dict(id=f'F_{f}_{w}', kind='f_eval', family=f, world=w))
    for w in WORLDS:
        for f in FAMILIES:
            for lr in LRS[f]:
                for pol in ('C', 'Z'):
                    jobs.append(dict(id=f'train_{f}_{w}_{pol}_lr{lr:.0e}', kind='train', family=f, world=w, policy=pol, lr=lr))
    for f in FAMILIES:
        jobs.append(dict(id=f'repeat_{f}_pilot_01_Z_lr1e-06', kind='train', family=f, world='pilot_01', policy='Z', lr=1e-06, repeat_of=f'train_{f}_pilot_01_Z_lr1e-06'))
    ids = [j['id'] for j in jobs]
    require(len(ids) == len(set(ids)), 'Duplicate job id')
    return jobs


def world_dir(world):
    return B1 / 'world_01' if world == 'block1_world_01' else PILOT / world


def load_world(world):
    d = world_dir(world)
    meta = json.loads((d / 'world_metadata.json').read_text())
    require(file_sha(d / 'evaluation.npz') == meta['evaluation_sha256'], 'Evaluation arrays changed')
    with np.load(d / 'evaluation.npz', allow_pickle=False) as z:
        ev = {k: z[k] for k in z.files}
    contexts = np.concatenate([ev[p + '_context'] for p in PERIODS]).astype(np.float32)
    require(contexts.shape == (192, C_LEN) and np.isfinite(contexts).all(), 'Evaluation contexts malformed')
    return meta, contexts


def load_policy(world, meta, policy):
    d = world_dir(world) / policy
    for name, rec in meta['policies'][policy]['files'].items():
        require(file_sha(d / name) == rec['sha256'], f'{world}/{policy}/{name} changed')
    with np.load(d / 'train.npz', allow_pickle=False) as z:
        frag = z['fragments'].astype(np.float32)
    sched = json.loads((d / 'schedule.json').read_text())
    batches = [list(map(int, b['fragment_ids'])) for b in sched['batches']]
    require(frag.shape == (256, C_LEN + H_LEN) and np.isfinite(frag).all(), 'Fragments malformed')
    require(len(batches) == STEPS and all(len(b) == BATCH and len(set(b)) == BATCH for b in batches), 'Schedule malformed')
    return frag, batches


def intended_batches(frag, batches):
    return [dict(step=i, fragment_ids=ids, context_hash=array_hash(frag[ids, :C_LEN]), target_hash=array_hash(frag[ids, C_LEN:]))
            for i, ids in enumerate(batches)]


def environment(torch):
    from importlib.metadata import version, PackageNotFoundError
    pk = {}
    for p in ('torch', 'numpy', 'chronos-forecasting', 'transformers', 'accelerate', 'timesfm', 'tirex-ts', 'uni2ts',
              'gluonts', 'lightning', 'huggingface-hub', 'safetensors', 'einops', 'jaxtyping', 'pandas'):
        try:
            pk[p] = version(p)
        except PackageNotFoundError:
            pass
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,name', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except FileNotFoundError:
        smi = None
    return dict(python=platform.python_version(), platform=platform.platform(), packages=pk, torch_cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                capability=list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
                nvidia_smi=smi, cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))


def save_predictions(out, median, extra=None):
    require(median.shape == (3, 64, H_LEN) and median.dtype == np.float32 and np.isfinite(median).all(), 'Prediction shape/dtype/finite')
    arrays = dict(median=median, **(extra or {}))
    tmp = out / 'predictions.npz.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    tmp.replace(out / 'predictions.npz')
    return dict(file_sha256=file_sha(out / 'predictions.npz'), median_array_hash=array_hash(median),
                **{k + '_array_hash': array_hash(v) for k, v in (extra or {}).items()})


# ---------------------------------------------------------------- new families (adapters)

class NonFinite(Exception):
    """Amendment A: non-finite loss, gradient norm or prediction in a new-family training job (recorded, run continues)."""


def train_steps_guarded(A, adapter, batches, lr, total_steps):
    """tpami_model_adapters_v01.train_steps with the same operations in the same order, except that a non-finite loss
    or gradient norm ends training before that step's update and is returned instead of raised (amendment A).
    For finite runs the two loops are identical: clip_grad_norm_ with error_if_nonfinite=False differs from
    error_if_nonfinite=True only when the norm is non-finite. Returns (log, None) or (log, record)."""
    torch = A.torch
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                            foreach=False, fused=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total_steps - s) / total_steps))
    adapter.module.train()
    log, bad = [], None
    for step, (ctx, lab) in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        loss = adapter.loss(ctx, lab)
        if step == TEST_FORCE_NONFINITE_STEP:  # CPU test mode only
            loss = loss * float('nan')
        if not torch.isfinite(loss):
            bad = dict(stage='loss', step=step, value=repr(float(loss.detach())))
            break
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=False)
        if not torch.isfinite(norm):
            bad = dict(stage='gradient', step=step, value=repr(float(norm)), loss=float(loss.detach()))
            break
        log.append((float(loss.detach()), float(norm), sched.get_last_lr()[0]))
        opt.step(); sched.step()
    adapter.module.eval()
    return log, bad


def run_adapter_job(job, out, report):
    import torch
    import tpami_model_adapters_v01 as A
    A.set_determinism()
    if not TEST_MODE:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
        require(torch.cuda.get_device_name(0) == REQUIRED_GPU, 'Amendment A requires ' + REQUIRED_GPU)
        torch.cuda.reset_peak_memory_stats(0)
    report['environment'] = environment(torch)
    report['pins'] = A.PINS[job['family']]
    report['test_mode'] = TEST_MODE
    if job['kind'] == 'gate':
        res = A.selftest(job['family'], device=DEVICE, batch=8, steps=6, lr=1e-05)
        ok = (res['equivalence']['max_rel'] <= GATE_REL_TOL and res['bitwise_repeat']
              and all(np.isfinite(res['losses'])) and (job['family'] != 'tirex' or res['gate_patch']['bit_identical']))
        report.update(selftest=res, gate_passed=bool(ok), gate_rule=f'equivalence max_rel <= {GATE_REL_TOL}, finite losses, bitwise repeat'
                      + (', TiRex gate patch bit-identical' if job['family'] == 'tirex' else ''))
        require(ok, 'Engineering gate failed for ' + job['family'])
        return
    meta, contexts = load_world(job['world'])
    seed = int(meta['training_seed'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if not TEST_MODE:
        torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    adapter = A.build(job['family'], device=DEVICE, eval_batch=BATCH)
    report.update(training_seed=seed, load_seconds=time.monotonic() - t0, initial_state_sha256=adapter.state_sha256(),
                  parameter_count=sum(p.numel() for p in adapter.parameters()))
    extra = {}
    if job['kind'] == 'train':
        frag, batches = load_policy(job['world'], meta, job['policy'])
        report['intended_batches'] = intended_batches(frag, batches)
        ft = torch.tensor(frag, device=DEVICE)
        data = [(ft[ids, :C_LEN], ft[ids, C_LEN:]) for ids in (batches if not TEST_MODE else [b[:TEST_BATCH] for b in batches])]
        steps = STEPS if not TEST_MODE else TEST_STEPS
        data = data[:steps]
        t1 = time.monotonic()
        log, bad = train_steps_guarded(A, adapter, data, job['lr'], STEPS)
        if not TEST_MODE:
            torch.cuda.synchronize()
        report.update(train_seconds=time.monotonic() - t1, steps_completed=len(log),
                      losses=[x[0] for x in log], grad_norms_before_clipping=[x[1] for x in log], learning_rates=[x[2] for x in log],
                      final_state_sha256=adapter.state_sha256())
        if bad is not None:
            report['nonfinite'] = bad
            raise NonFinite(f"non-finite {bad['stage']} at step {bad['step']}")
        require(len(log) == steps and all(np.isfinite(x[0]) and np.isfinite(x[1]) for x in log), 'Training incomplete or non-finite')
    t2 = time.monotonic()
    median = adapter.predict_median(contexts).reshape(3, 64, H_LEN).astype(np.float32)
    if job['kind'] == 'train' and not np.isfinite(median).all():
        report['nonfinite'] = dict(stage='prediction', step=None, nonfinite_values=int((~np.isfinite(median)).sum()))
        raise NonFinite('non-finite predictions of the trained model')
    if job['kind'] == 'f_eval' and job['family'] == 'timesfm25':
        import timesfm
        readme = dict(max_context=128, max_horizon=128, normalize_inputs=True, use_continuous_quantile_head=True,
                      force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True, per_core_batch_size=BATCH)
        adapter.model.compile(timesfm.ForecastConfig(**readme))
        extra['median_readme'] = adapter.predict_median(contexts).reshape(3, 64, H_LEN).astype(np.float32)
        adapter.model.compile(timesfm.ForecastConfig(per_core_batch_size=BATCH, **A.TIMESFM_CONFIG))
        require(np.array_equal(adapter.predict_median(contexts).reshape(3, 64, H_LEN), median), 'Frozen-config forecast not restored')
        report['readme_config'] = readme
    report.update(eval_seconds=time.monotonic() - t2, predictions=save_predictions(out, median, extra),
                  peak_cuda_allocated_bytes=None if TEST_MODE else torch.cuda.max_memory_allocated(0))
    if job['kind'] == 'train':
        require(adapter.state_sha256() == report['final_state_sha256'], 'Evaluation changed the trained state')


# ---------------------------------------------------------------- Chronos-2 (native Block-1 path)

def chronos_snapshot():
    """Snapshot directory of the pinned Chronos-2 revision in the local Hugging Face cache, as Block-1
    run_real_exposure_v01.cached_base: the path returned by hf_hub_download is used as is (not resolved through its
    symlink), its cache structure is checked, and size and SHA-256 are read through the link (amendment B)."""
    from huggingface_hub import hf_hub_download
    snap = None
    for name, (size, digest) in CHRONOS['artifacts'].items():
        cached = Path(hf_hub_download(CHRONOS['id'], name, revision=CHRONOS['revision'], local_files_only=True, token=False)).absolute()
        require(cached.name == name and cached.parent.name == CHRONOS['revision'] and cached.parent.parent.name == 'snapshots'
                and cached.parent.parent.parent.name == CHRONOS_CACHE_DIR, 'Wrong local Chronos-2 cache repository/revision: ' + str(cached))
        require(cached.stat().st_size == size and file_sha(cached) == digest, 'Chronos-2 artifact differs: ' + name)
        require(snap is None or snap == cached.parent, 'Chronos-2 files from different snapshots')
        snap = cached.parent
    return snap


def extract_native_median(outputs, quantiles, n):
    quantiles = [float(q) for q in quantiles]
    require(quantiles.count(0.5) == 1 and len(outputs) == n, 'Native median or output count differs')
    rows = []
    for out in outputs:
        a = out.detach().cpu().numpy() if hasattr(out, 'detach') else np.asarray(out)
        require(a.shape == (1, len(quantiles), H_LEN) and np.isfinite(a).all(), 'Prediction shape/nonfinite')
        rows.append(a[0, quantiles.index(0.5), :])
    return np.stack(rows).astype(np.float32)


def run_chronos_job(job, out, report):
    require(not TEST_MODE, 'Chronos-2 jobs have no CPU test mode')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false')
    import torch
    import controlled_training_cuda_runtime as rt
    from chronos import Chronos2Pipeline
    from chronos.chronos2.model import Chronos2Model
    from transformers import TrainingArguments
    report['versions'] = rt.verify_source_pins()
    report['cuda_device_probe'] = rt.require_cuda_device()
    require(torch.cuda.get_device_name(0) == REQUIRED_GPU, 'Amendment A requires ' + REQUIRED_GPU)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats(0)
    report['environment'] = environment(torch)
    meta, contexts = load_world(job['world'])
    seed = int(meta['training_seed'])
    snap = chronos_snapshot()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    base = Chronos2Pipeline.from_pretrained(str(snap), device_map='cuda:0', dtype=torch.float32, local_files_only=True).model
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    initial = rt.state_snapshot(base)
    require(initial['sha256'] == CHRONOS['base_sha'], 'Chronos-2 base state differs')
    report.update(training_seed=seed, initial_state_sha256=initial['sha256'])
    model_dir = snap
    tmp_model = None
    if job['kind'] == 'train':
        frag, batches = load_policy(job['world'], meta, job['policy'])
        intended = rt.expected_batches(frag, batches)
        report['intended_batches'] = intended_batches(frag, batches)
        clone = Chronos2Model(deepcopy(base.config)).to(device='cuda:0', dtype=torch.float32)
        clone.load_state_dict(base.state_dict())
        for p in clone.parameters():
            p.requires_grad_(True)
        require(rt.state_snapshot(clone)['sha256'] == CHRONOS['base_sha'], 'Fresh clone differs')
        ledger = rt.AuditLedger(out / 'audit.json', intended, dict(job=job['id'], base_initial_state_sha256=CHRONOS['base_sha'], seed=seed),
                                deadline_seconds=1800)
        dataset = rt.ScheduledChronos2Dataset(frag, batches, ledger)
        args = TrainingArguments(output_dir=str(out / 'trainer'), per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH,
                                 max_steps=STEPS, use_cpu=False, report_to='none', logging_strategy='no', logging_nan_inf_filter=False,
                                 disable_tqdm=True, learning_rate=job['lr'], seed=seed, data_seed=seed, **CHRONOS_TRAINING)
        require(args.device.type == 'cuda', 'Training device fallback is forbidden')
        trainer = rt.AuditedChronos2Trainer(model=clone, args=args, train_dataset=dataset, audit_ledger=ledger)
        t1 = time.monotonic()
        trainer.train()
        rt.synchronize()
        require(trainer.state.global_step == STEPS and trainer.pending is None, 'Uncommitted or short training')
        trainer.close_audit_hooks()
        final = rt.state_snapshot(clone)
        require(rt.state_snapshot(base) == initial, 'Frozen base changed')
        ledger.data['status'] = 'passed'; ledger.persist()
        losses = [e['value'] for e in ledger.data['events'] if e['kind'] == 'finite_native_training_loss']
        norms = [e['l2_norm_after_native_clipping'] for e in ledger.data['events'] if e['kind'] == 'finite_gradients_before_optimizer']
        require(len(losses) == STEPS and ledger.data['update_completed'] == STEPS, 'Ledger incomplete')
        report.update(train_seconds=time.monotonic() - t1, steps_completed=STEPS, losses=losses,
                      grad_norms_after_native_clipping=norms, final_state_sha256=final['sha256'])
        tmp_model = out / 'tmp_final_model'
        clone.save_pretrained(str(tmp_model), safe_serialization=True)
        model_dir = tmp_model
        del trainer, clone
        gc.collect(); torch.cuda.empty_cache()
    t2 = time.monotonic()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)  # as Block-1 do_evaluate
    pipe = Chronos2Pipeline.from_pretrained(str(model_dir), device_map='cuda:0', dtype=torch.float32, local_files_only=True)
    pipe.model.eval()
    for p in pipe.model.parameters():
        p.requires_grad_(False)
    expected_state = report['final_state_sha256'] if job['kind'] == 'train' else CHRONOS['base_sha']
    before = rt.state_snapshot(pipe.model)
    require(before['sha256'] == expected_state, 'Reloaded model differs from the trained (or base) state')
    outputs = pipe.predict([row.copy() for row in contexts], prediction_length=H_LEN, batch_size=BATCH, context_length=C_LEN,
                           cross_learning=False, limit_prediction_length=True)
    median = extract_native_median(outputs, pipe.quantiles, 192).reshape(3, 64, H_LEN)
    require(rt.state_snapshot(pipe.model) == before, 'Prediction changed the model state')
    report.update(eval_seconds=time.monotonic() - t2, predictions=save_predictions(out, median), native_quantiles=[float(q) for q in pipe.quantiles],
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    if tmp_model is not None:
        shutil.rmtree(tmp_model)  # weights are not kept in the pilot (design: weights_saved false)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true', help='print the frozen job list as JSON and exit')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    require(file_sha(DESIGN) == DESIGN_SHA, 'Frozen pilot design changed')
    require(file_sha(AMENDMENT) == AMENDMENT_SHA, 'Frozen pilot amendment changed')
    require(file_sha(AMENDMENT_B) == AMENDMENT_B_SHA, 'Frozen pilot amendment B changed')
    if a.list:
        print(json.dumps(job_list()))
        return
    require(a.job is not None and a.out is not None, '--job and --out are required')
    jobs = {j['id']: j for j in job_list()}
    require(a.job in jobs, 'Unknown job')
    job = jobs[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, status='running', started_utc=now(), runner_sha256=file_sha(__file__), design_sha256=DESIGN_SHA,
                  amendment_sha256=AMENDMENT_SHA, amendment_b_sha256=AMENDMENT_B_SHA,
                  adapters_sha256=file_sha(ROOT / 'scripts/tpami_model_adapters_v01.py'))
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        (run_chronos_job if job['family'] == 'chronos2' else run_adapter_job)(job, out, report)
        report['status'] = 'passed'
    except NonFinite as exc:
        report.update(status='nonfinite', nonfinite_message=str(exc))
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=now(), elapsed_seconds=time.monotonic() - t0)
        write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
