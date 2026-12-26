"""Runner of the pilot of the language-model module (protocol/llm_module_pilot_design_v01.json). One process per job.

Session <family>_pilot, jobs in this order (W = number of worlds of the worlds manifest):
  gate_<family>                             engineering gate on pilot_01 (see run_gate)
  f_eval_<family>_<world>                   the released weights on the 64 units of every world
  train_<family>_<world>_<policy>_lr<i>     stage A: pilot_01 then pilot_02; learning rates ascending; C then Z
  select_<family>                           the learning-rate rule on the stage-A results (no model)
  train_<family>_<world>_<policy>_sel       stage B: every world in order; C then Q at the selected learning rate;
                                            C of pilot_01 and pilot_02 must reproduce the stage-A model bit for bit
Every job loads the released weights again (FP32), so no training starts from a used model. The token ids of every
fragment come from the world files; nothing is tokenized here. A training step: the 8 fragments of the schedule in 4
passes of 2; each pass back-propagates its summed token loss divided by the number of predicted tokens of the 8 fragments;
one clipping (1.0) and one AdamW update; learning rate lr * (96 - step) / 96. A non-finite loss or gradient norm ends a
training job with the status nonfinite before that update; the session continues.
Evaluation: units in order in batches of 8, right-padded; saved per unit: the negative log-likelihood of every predicted
token; primary loss = mean over the target tokens.

LLM_PILOT_TEST=1 (CPU test mode, not evidence): a small random model in the place of the released weights (token ids taken
modulo its vocabulary), few steps, worlds from --worlds, no GPU and no pins required.
LLM_PILOT_REHEARSAL=1 (GPU rehearsal, not evidence): the gate job of a session only, with the released weights on the
required GPU, before the design is frozen. The gate reads background and reserve fragments only, no evaluation unit.
Usage: python3 run_llm_module_pilot_v01.py --session S --list | --job ID --out DIR [--worlds DIR]
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, math, os, platform, subprocess, time, traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / 'protocol/llm_module_pilot_design_v01.json'
DESIGN_SHA = 'e2c59d5e6546bd80c8589abd940ad319b6b5813b74481089143e751bff80bcc3'      # frozen pilot design (protocol/llm_module_pilot_freeze_record_v01.json)
ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
STEPS, BATCH, MICRO, EVAL_BATCH, UNITS, FRAGMENTS = 96, 8, 2, 8, 64, 256
STAGE_A_WORLDS, STAGE_A_POLICIES, STAGE_B_POLICIES = ('pilot_01', 'pilot_02'), ('C', 'Z'), ('C', 'Q')
GATE_STEPS, GATE_LR = 3, 1e-06
GATE_LOSS_TOL, GATE_TOKEN_TOL = 1e-05, 1e-03      # relative difference of a batch loss; absolute difference of a token loss (nats)
PAD_ID = 0
TEST_VOCAB = 4096            # test mode: token ids are taken modulo this number, the vocabulary of the small model
TEST_MODE = os.environ.get('LLM_PILOT_TEST') == '1'
REHEARSAL = os.environ.get('LLM_PILOT_REHEARSAL') == '1' and not TEST_MODE      # gate jobs only, before the design is frozen
DEVICE = 'cpu' if TEST_MODE else 'cuda:0'
TEST_STEPS = int(os.environ.get('LLM_PILOT_TEST_STEPS', '3')) if TEST_MODE else None
TEST_FORCE_NONFINITE = os.environ.get('LLM_PILOT_TEST_FORCE_NONFINITE', '') if TEST_MODE else ''     # a job id
STATE = dict(worlds_dir=None, manifest=None)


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
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + json.dumps(a.shape).encode() + a.tobytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + '\n')
    tmp.replace(path)


def design():
    require(DESIGN_SHA is None or file_sha(DESIGN) == DESIGN_SHA, 'The pilot design differs from the frozen one')
    require(DESIGN_SHA is not None or TEST_MODE or REHEARSAL, 'The pilot design is not frozen; only the test mode and the rehearsal run')
    return json.loads(DESIGN.read_text())


# ---- worlds -----------------------------------------------------------------------------------------------------------

def open_worlds(d, worlds_dir=None):
    """The worlds manifest; outside the test mode it must be the pinned manifest of pilot worlds."""
    require(worlds_dir is None or TEST_MODE, '--worlds is accepted only in the test mode')
    wdir = Path(worlds_dir) if worlds_dir is not None else ROOT / d['worlds']['folder']
    man = json.loads((wdir / 'manifest.json').read_text())
    if not TEST_MODE:
        require(REHEARSAL or file_sha(wdir / 'manifest.json') == d['input_pins']['worlds_manifest_sha256'], 'The worlds manifest differs from the pin of the design')
        require(man['mode'] == 'pilot' and man['status'] == 'built' and man['design_frozen'], 'The worlds are not built pilot worlds of a frozen design')
    require(man['master_seed'] == d['master_seed'] and set(man['families']) == set(d['families']), 'The worlds belong to another design')
    STATE.update(worlds_dir=wdir, manifest=man)
    return man


def sessions(d):
    return [f'{family}_pilot' for family in d['families']]


def job_list(session, d, man):
    require(session in sessions(d), 'Unknown session')
    family, worlds, grid = session[:-len('_pilot')], man['world_keys'], d['learning_rate_rule']['grid']
    require(all(w in worlds for w in STAGE_A_WORLDS), 'The stage-A worlds are not among the worlds')
    jobs = [dict(id=f'gate_{family}', kind='gate', family=family, world=STAGE_A_WORLDS[0])]
    if REHEARSAL:
        return jobs
    jobs += [dict(id=f'f_eval_{family}_{w}', kind='f_eval', family=family, world=w) for w in worlds]
    for w in STAGE_A_WORLDS:
        for i, lr in enumerate(grid):
            jobs += [dict(id=f'train_{family}_{w}_{p}_lr{i}', kind='train', stage='A', family=family, world=w, policy=p, lr_index=i, lr=lr)
                     for p in STAGE_A_POLICIES]
    jobs.append(dict(id=f'select_{family}', kind='select', family=family))
    for w in worlds:
        for p in STAGE_B_POLICIES:
            job = dict(id=f'train_{family}_{w}_{p}_sel', kind='train', stage='B', family=family, world=w, policy=p, lr='selected')
            if p == 'C' and w in STAGE_A_WORLDS:
                job['repeat_of'] = f'train_{family}_{w}_C_lr<selected index>'
            jobs.append(job)
    return jobs


def load_world(world):
    wdir, man = STATE['worlds_dir'], STATE['manifest']
    require(world in man['world_keys'], 'Unknown world')
    for name in ('world_metadata.json', 'arrays.npz'):
        require(file_sha(wdir / world / name) == man['files'][f'{world}/{name}'], f'{world}/{name} differs from the worlds manifest')
    meta = json.loads((wdir / world / 'world_metadata.json').read_text())
    with np.load(wdir / world / 'arrays.npz', allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def sequences(arrays, family, kind):
    flat, off = arrays[f'{family}__{kind}_ids'], arrays[f'{family}__{kind}_offsets']
    if TEST_MODE:
        flat = flat % TEST_VOCAB
    return [flat[off[i]:off[i + 1]].astype(np.int64) for i in range(len(off) - 1)]


def policy_fragments(arrays, family, policy):
    """The 256 fragments of a policy: 192 background; slot i holds the unit when it is exposed, else its reserve page."""
    mask, unit, reserve = arrays[f'mask_{policy}'], sequences(arrays, family, 'unit'), sequences(arrays, family, 'reserve')
    frag = sequences(arrays, family, 'background') + [unit[i] if mask[i] else reserve[i] for i in range(UNITS)]
    require(len(frag) == FRAGMENTS and mask.shape == (UNITS,), 'A policy does not hold 256 fragments')
    return frag


def intended_batches(frag, schedule):
    return [dict(step=s, fragment_ids=[int(i) for i in ids], tokens_hash=array_hash(np.concatenate([frag[int(i)] for i in ids])),
                 predicted_tokens=int(sum(len(frag[int(i)]) - 1 for i in ids))) for s, ids in enumerate(schedule)]


# ---- model ------------------------------------------------------------------------------------------------------------

def set_determinism(torch):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')


def load_model(family, d):
    """The released weights in FP32 on the device. Test mode: a small random model (the same for every job of a family)."""
    import torch
    if TEST_MODE:
        from transformers import GPT2Config, GPT2LMHeadModel
        torch.manual_seed(1000 + sorted(d['families']).index(family))
        model = GPT2LMHeadModel(GPT2Config(vocab_size=TEST_VOCAB, n_positions=512, n_embd=32, n_layer=2, n_head=2, resid_pdrop=0.0, embd_pdrop=0.0,
                                           attn_pdrop=0.0))
        info = dict(test_model='GPT2LMHeadModel 2 layers, width 32, random weights')
    else:
        from transformers import AutoModelForCausalLM
        spec = d['families'][family]
        model = AutoModelForCausalLM.from_pretrained(spec['repo'], revision=spec['revision'], dtype=torch.float32, local_files_only=True)
        info = dict(repo=spec['repo'], revision=spec['revision'])
    require(all(p.dtype == torch.float32 for p in model.parameters()), 'The model is not in FP32')
    return model.to(DEVICE).eval(), info


def state_sha(model):
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().to('cpu').contiguous().numpy().tobytes())
    return h.hexdigest()


def weight_files(family, d):
    """SHA-256 of the weight files in the local files, which must be the pinned ones."""
    from huggingface_hub import hf_hub_download
    spec, out = d['families'][family], {}
    for name, pinned in spec['weights'].items():
        out[name] = file_sha(hf_hub_download(spec['repo'], name, revision=spec['revision'], local_files_only=True))
        require(out[name] == pinned, f'{name} of {family} differs from the pin of the design')
    return out


def token_nll(torch, model, seqs):
    """Negative log-likelihood of every predicted token of a list of sequences (right-padded): tensor [n, longest - 1], mask."""
    longest = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), longest), PAD_ID, dtype=torch.long, device=DEVICE)
    mask = torch.zeros((len(seqs), longest), dtype=torch.long, device=DEVICE)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.as_tensor(s, device=DEVICE)
        mask[i, :len(s)] = 1
    logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction='none').reshape(len(seqs), longest - 1)
    return nll, mask[:, 1:].bool()


def batch_loss(torch, model, seqs, micro=MICRO, backward=True):
    """The loss of a batch (mean over its predicted tokens), accumulated over passes of `micro` fragments."""
    total, value = sum(len(s) - 1 for s in seqs), 0.0
    for k in range(0, len(seqs), micro):
        nll, valid = token_nll(torch, model, seqs[k:k + micro])
        part = (nll * valid).sum() / total
        if backward:
            part.backward()
        value += float(part.detach())
    return value


class NonFinite(Exception):
    """A non-finite loss or gradient norm in a training job (recorded; the session continues)."""


def train(torch, model, batches, lr, total_steps, force_nonfinite=False):
    """(log, None) or (log, record of the non-finite value). batches = lists of 8 token sequences in schedule order."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False, fused=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total_steps - s) / total_steps))
    model.train()
    log, bad = [], None
    for step, seqs in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        loss = batch_loss(torch, model, seqs)
        if force_nonfinite and step == 1:
            loss = float('nan')
        if not math.isfinite(loss):
            bad = dict(stage='loss', step=step, value=repr(loss))
            break
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False))
        if not math.isfinite(norm):
            bad = dict(stage='gradient', step=step, value=repr(norm), loss=loss)
            break
        log.append((loss, norm, sched.get_last_lr()[0]))
        opt.step()
        sched.step()
    model.eval()
    return log, bad


def evaluate(torch, model, unit_seqs, target_start, target_chars):
    """Token-level losses of the 64 units and the three unit losses of the design."""
    flat, offsets = [], [0]
    with torch.no_grad():
        for k in range(0, UNITS, EVAL_BATCH):
            seqs = unit_seqs[k:k + EVAL_BATCH]
            nll, _ = token_nll(torch, model, seqs)
            nll = nll.to('cpu').numpy().astype(np.float32)
            for i, s in enumerate(seqs):
                flat.append(nll[i, :len(s) - 1])
                offsets.append(offsets[-1] + len(s) - 1)
    flat, offsets = np.concatenate(flat), np.asarray(offsets, dtype=np.int64)
    target = [flat[offsets[i] + int(target_start[i]) - 1:offsets[i + 1]].astype(np.float64) for i in range(UNITS)]     # token t is predicted at t - 1
    require(all(len(t) >= 1 for t in target), 'A unit has no target token')
    return dict(token_nll=flat, token_offsets=offsets, target_start=np.asarray(target_start, dtype=np.int32),
                loss_target=np.array([t.mean() for t in target]), loss_all=np.array([flat[offsets[i]:offsets[i + 1]].astype(np.float64).mean() for i in range(UNITS)]),
                loss_target_per_char=np.array([t.sum() / c for t, c in zip(target, target_chars)]))


def save_evaluation(out, ev):
    np.savez(out / 'evaluation.npz', **ev)
    return dict(file='evaluation.npz', sha256=file_sha(out / 'evaluation.npz'), arrays={k: array_hash(v) for k, v in ev.items()},
                mean_loss_target=float(ev['loss_target'].mean()), finite=bool(all(np.isfinite(v).all() for v in ev.values())))


def environment(torch):
    from importlib.metadata import version, PackageNotFoundError
    pk = {}
    for p in ('torch', 'numpy', 'transformers', 'tokenizers', 'accelerate', 'huggingface-hub', 'safetensors', 'sentencepiece'):
        try:
            pk[p] = version(p)
        except PackageNotFoundError:
            pass
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,name', '--format=csv,noheader'], capture_output=True, text=True, timeout=20).stdout.strip()
    except FileNotFoundError:
        smi = None
    cuda = torch.cuda.is_available()
    return dict(python=platform.python_version(), platform=platform.platform(), packages=pk, torch_cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if cuda else None, nvidia_smi=smi, cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))


# ---- learning-rate rule (also used by the analysis) -----------------------------------------------------------------------

def tau_rel(loss_c, loss_z, mask_z):
    """Sum over the worlds and the units exposed under Z of (s_Z - s_C), divided by the sum of s_C over the same units."""
    num = sum(float((z[m] - c[m]).sum()) for c, z, m in zip(loss_c, loss_z, mask_z))
    den = sum(float(c[m].sum()) for c, m in zip(loss_c, mask_z))
    return num / den


def select_learning_rate(rows, rule):
    """rows: one per learning rate of the grid with complete (all trainings passed), tau_rel, control_ratio (mean s_C / mean s_F
    over all units of the stage-A worlds). Returns the decision of the rule of the design."""
    ref = float(rule['tau_ref'])
    table = []
    for r in rows:
        admissible = bool(r['complete'] and r['control_ratio'] is not None and r['control_ratio'] <= rule['control_ratio_max'])
        distance = abs(math.log(r['tau_rel'] / ref)) if admissible and r['tau_rel'] is not None and r['tau_rel'] < 0 else None
        table.append(dict(r, admissible=admissible, distance=distance))
    usable = [r for r in table if r['distance'] is not None]
    if usable:
        best = min(usable, key=lambda r: (r['distance'], r['lr']))
        return dict(table=table, selected_lr=best['lr'], selected_index=best['lr_index'], flag=None)
    admissible = [r for r in table if r['admissible']]
    if admissible:
        best = max(admissible, key=lambda r: r['lr'])
        return dict(table=table, selected_lr=best['lr'], selected_index=best['lr_index'], flag='no_detectable_effect')
    return dict(table=table, selected_lr=None, selected_index=None, flag='no_admissible_learning_rate')


def read_result(out_root, job_id):
    path = Path(out_root) / 'jobs' / job_id / 'result.json'
    return json.loads(path.read_text()) if path.is_file() else None


def read_losses(out_root, job_id, report):
    path = Path(out_root) / 'jobs' / job_id / 'evaluation.npz'
    require(file_sha(path) == report['evaluation']['sha256'], 'Evaluation file changed: ' + job_id)
    with np.load(path, allow_pickle=False) as z:
        return z['loss_target'].copy()


def stage_a_rows(out_root, family, d):
    """The rows of the rule from the job results of stage A."""
    f_loss, masks = [], []
    for w in STAGE_A_WORLDS:
        rep = read_result(out_root, f'f_eval_{family}_{w}')
        require(rep is not None and rep['status'] == 'passed', 'F evaluation missing for ' + w)
        f_loss.append(read_losses(out_root, f'f_eval_{family}_{w}', rep))
        masks.append(load_world(w)[1]['mask_Z'].astype(bool))
    rows = []
    for i, lr in enumerate(d['learning_rate_rule']['grid']):
        reports = {(w, p): read_result(out_root, f'train_{family}_{w}_{p}_lr{i}') for w in STAGE_A_WORLDS for p in STAGE_A_POLICIES}
        require(all(r is not None and r['status'] in ('passed', 'nonfinite') for r in reports.values()), f'Stage A is not finished for learning rate {lr}')
        complete = all(r['status'] == 'passed' for r in reports.values())
        row = dict(lr_index=i, lr=lr, complete=complete, statuses={f'{w}_{p}': r['status'] for (w, p), r in reports.items()}, tau_rel=None, control_ratio=None)
        if complete:
            c = [read_losses(out_root, f'train_{family}_{w}_C_lr{i}', reports[(w, 'C')]) for w in STAGE_A_WORLDS]
            z = [read_losses(out_root, f'train_{family}_{w}_Z_lr{i}', reports[(w, 'Z')]) for w in STAGE_A_WORLDS]
            row.update(tau_rel=tau_rel(c, z, masks), control_ratio=float(np.mean(np.concatenate(c)) / np.mean(np.concatenate(f_loss))))
        rows.append(row)
    return rows


# ---- jobs ---------------------------------------------------------------------------------------------------------------

def rule_of(d):
    r = d['learning_rate_rule']
    return dict(tau_ref=r['tau_ref'], control_ratio_max=r['control_ratio_max'])


def run_select(job, out, out_root, report, d):
    decision = select_learning_rate(stage_a_rows(out_root, job['family'], d), rule_of(d))
    report.update(selection=decision, rule=rule_of(d), grid=d['learning_rate_rule']['grid'])


def run_model_job(job, out, out_root, report, d):
    import torch
    set_determinism(torch)
    if not TEST_MODE:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
        require(torch.cuda.get_device_name(0) in ALLOWED_GPUS, 'The GPU is not one of ' + ', '.join(ALLOWED_GPUS))
        torch.cuda.reset_peak_memory_stats(0)
    family = job['family']
    report.update(environment=environment(torch), test_mode=TEST_MODE, rehearsal=REHEARSAL, device=DEVICE)
    meta, arrays = load_world(job['world'])
    units = sequences(arrays, family, 'unit')
    starts = arrays[f'{family}__unit_target_start']
    chars = [u['bounds'][1] - u['bounds'][0] for u in meta['units']]
    t0 = time.monotonic()
    model, info = load_model(family, d)
    report.update(model=info, load_seconds=time.monotonic() - t0, initial_state_sha256=state_sha(model),
                  parameter_count=int(sum(p.numel() for p in model.parameters())), world_arrays_sha256=meta['arrays_sha256'])
    schedule = arrays['schedule']
    steps = STEPS if not TEST_MODE else TEST_STEPS
    if job['kind'] == 'gate':
        run_gate(torch, job, report, d, model, arrays, schedule)
        return
    if job['kind'] == 'train':
        lr = job['lr']
        if job['stage'] == 'B':
            sel = read_result(out_root, f'select_{family}')
            require(sel is not None and sel['status'] == 'passed', 'The selection of the learning rate is missing')
            require(sel['selection']['selected_lr'] is not None, 'No admissible learning rate: the family does not enter stage B')
            lr = sel['selection']['selected_lr']
            report.update(lr=lr, lr_index=sel['selection']['selected_index'], selection_flag=sel['selection']['flag'],
                          selection_result_sha256=file_sha(Path(out_root) / 'jobs' / f'select_{family}' / 'result.json'))
        frag = policy_fragments(arrays, family, job['policy'])
        report['intended_batches'] = intended_batches(frag, schedule)
        batches = [[frag[int(i)] for i in ids] for ids in schedule][:steps]
        seed = int(meta['training_seed'])
        torch.manual_seed(seed)
        if not TEST_MODE:
            torch.cuda.manual_seed_all(seed)
        t1 = time.monotonic()
        log, bad = train(torch, model, batches, lr, STEPS, force_nonfinite=TEST_FORCE_NONFINITE == job['id'])
        if not TEST_MODE:
            torch.cuda.synchronize()
        report.update(training_seed=seed, train_seconds=time.monotonic() - t1, steps_completed=len(log), losses=[x[0] for x in log],
                      grad_norms_before_clipping=[x[1] for x in log], learning_rates=[x[2] for x in log], final_state_sha256=state_sha(model))
        if bad is not None:
            report['nonfinite'] = bad
            raise NonFinite(f"non-finite {bad['stage']} at step {bad['step']}")
        require(len(log) == steps, 'Training incomplete')
    t2 = time.monotonic()
    ev = evaluate(torch, model, units, starts, chars)
    report.update(eval_seconds=time.monotonic() - t2, evaluation=save_evaluation(out, ev),
                  peak_cuda_allocated_bytes=None if TEST_MODE else torch.cuda.max_memory_allocated(0))
    if job['kind'] == 'train' and not report['evaluation']['finite']:
        report['nonfinite'] = dict(stage='evaluation', step=None)
        raise NonFinite('non-finite losses of the trained model')
    require(report['evaluation']['finite'], 'Non-finite losses of the released weights')
    if job['kind'] == 'train':
        require(state_sha(model) == report['final_state_sha256'], 'Evaluation changed the trained state')
        if 'repeat_of' in job:
            first_id = f"train_{family}_{job['world']}_C_lr{report['lr_index']}"
            first = read_result(out_root, first_id)
            require(first is not None and first['status'] == 'passed', 'The stage-A job of the repeat is missing')
            same = (first['final_state_sha256'] == report['final_state_sha256'] and first['losses'] == report['losses']
                    and first['evaluation']['arrays'] == report['evaluation']['arrays'])
            report['repeat'] = dict(of=first_id, identical=bool(same))
            require(same, 'The repeat of the stage-A control differs: ' + first_id)


def run_gate(torch, job, report, d, model, arrays, schedule):
    """Engineering gate. It reads the fragments of policy C (background and reserve pages) and no evaluation unit.
    1 the weight files are the pinned ones; 2 the loss of a batch in passes of 2 equals the loss in one pass of 8 (relative
    tolerance), and the token losses of 8 fragments do not depend on the batch they are padded in (absolute tolerance);
    3 a short training run twice from the released weights gives the same state, losses and token losses bit for bit, and
    changes the parameters; reloading the stored state restores the released weights; 4 the token losses are finite."""
    family = job['family']
    weights = None if TEST_MODE else weight_files(family, d)
    base = {k: v.detach().clone().to('cpu') for k, v in model.state_dict().items()}
    frag = policy_fragments(arrays, family, 'C')
    probe, ones = frag[:UNITS], [1] * UNITS                     # 64 background fragments, every predicted token
    batches = [[frag[int(i)] for i in ids] for ids in schedule][:GATE_STEPS]
    with torch.no_grad():
        micro, whole = batch_loss(torch, model, batches[0], backward=False), batch_loss(torch, model, batches[0], micro=BATCH, backward=False)
        alone = np.concatenate([token_nll(torch, model, [s])[0].to('cpu').numpy()[0] for s in probe[:EVAL_BATCH]])
    ev0 = evaluate(torch, model, probe, ones, ones)
    padded = ev0['token_nll'][:ev0['token_offsets'][EVAL_BATCH]]
    diff = dict(batch_loss_relative=abs(micro - whole) / abs(whole), token_absolute=float(np.max(np.abs(padded - alone))))
    runs, seconds = [], []
    for _ in range(2):
        model.load_state_dict(base)
        torch.manual_seed(12345)
        t0 = time.monotonic()
        log, bad = train(torch, model, batches, GATE_LR, STEPS)
        seconds.append(time.monotonic() - t0)
        require(bad is None and len(log) == GATE_STEPS, 'Non-finite value in the gate training')
        runs.append(dict(final_state_sha256=state_sha(model), losses=[x[0] for x in log], grad_norms=[x[1] for x in log],
                         token_losses=array_hash(evaluate(torch, model, probe, ones, ones)['token_nll'])))
    model.load_state_dict(base)
    restored = state_sha(model)
    ok = (diff['batch_loss_relative'] <= GATE_LOSS_TOL and diff['token_absolute'] <= GATE_TOKEN_TOL and runs[0] == runs[1]
          and runs[0]['final_state_sha256'] != report['initial_state_sha256'] and restored == report['initial_state_sha256']
          and bool(np.isfinite(ev0['token_nll']).all()))
    report.update(gate=dict(weight_files_sha256=weights, differences=diff, tolerances=dict(batch_loss_relative=GATE_LOSS_TOL, token_absolute=GATE_TOKEN_TOL),
                            steps=GATE_STEPS, lr=GATE_LR, runs=runs, train_seconds=seconds, bitwise_repeat=runs[0] == runs[1],
                            parameters_changed=runs[0]['final_state_sha256'] != report['initial_state_sha256'], restored_state_sha256=restored,
                            mean_token_loss_background=float(ev0['loss_all'].mean()), fragments='policy C: background and reserve pages'),
                  gate_passed=bool(ok), peak_cuda_allocated_bytes=None if TEST_MODE else torch.cuda.max_memory_allocated(0))
    require(ok, 'Engineering gate failed for ' + family)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true', help='print the job list of the session as JSON and exit')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds')
    a = ap.parse_args(argv)
    d = design()
    man = open_worlds(d, a.worlds)
    jobs = job_list(a.session, d, man)
    if a.list:
        print(json.dumps(jobs))
        return
    require(a.job is not None and a.out is not None, '--job and --out are required')
    by_id = {j['id']: j for j in jobs}
    require(a.job in by_id, 'Unknown job')
    job = by_id[a.job]
    out = a.out / 'jobs' / a.job
    out.mkdir(parents=True, exist_ok=False)
    report = dict(job=job, session=a.session, status='running', started_utc=now(), runner_sha256=file_sha(__file__), design_sha256=file_sha(DESIGN),
                  design_frozen=DESIGN_SHA is not None, rehearsal=REHEARSAL, worlds_manifest_sha256=file_sha(STATE['worlds_dir'] / 'manifest.json'))
    write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if job['kind'] == 'select':
            run_select(job, out, a.out, report, d)
        else:
            run_model_job(job, out, a.out, report, d)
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
