"""Runner of the pilot with training of the language-model variants study (E9; protocol/llm_variants_pilot_design_v01.json).
One process per job. Draft; frozen with that design. Exploratory: the pilot fixes the strong learning rate of the
confirmatory experiment and decides which cells enter it.

Session <family>_variants_pilot_<cell> (cell a: the target is the worked solution and the answer; cell b: the answer), on the
three pinned worlds of the cell. Jobs in this order:
  gate_<family>                               the engineering gate of the pilot runner of the module on the first world
  f_eval_<family>_<world>                     the released weights on the 64 units of every world
  train_<family>_<world>_<policy>_lr<i>       training; worlds in order; the five learning rates of the family ascending;
                                              policies C, Z, Q
  train_<family>_<first world>_C_lr0_again    the first training job once more: identical bit for bit (required)
The gate is handed unchanged to run_model_job of the frozen pilot runner of the module. A training job follows the training
branch of that function call by call (the released weights in FP32, the fragments of the policy, the batches and the seed of
the world, train() of the pilot runner with the learning rate of the job); the tests require the same final state as
run_model_job. Every model (the released weights and every trained model) is then evaluated in three ways:
  evaluation.npz       the token losses of the 64 units, evaluate() of the pilot runner unchanged (primary loss: mean over
                       the target tokens)
  teacher_forced.npz   the token with the largest logit at every predicted position of the units, from a second pass with
                       the batches and the padding of evaluate(); the token losses of the second pass must equal those of
                       evaluation.npz bit for bit
  generation.npz       greedy continuation of the context of every unit (its tokens before the target), one unit at a time
                       and without a cache: at every step the whole sequence is passed through the model and the token with
                       the largest logit at the last position is appended. The stop rule (end-of-sequence token; answer
                       complete; limit of new tokens) is the one of scripts/llm_variants_answers_v01.py on the token-piece
                       table of the family; no tokenizer is loaded. Saved: the new token ids and the stop reason per unit
The job record also counts, over the positions where the generation still follows the reference target, how often the
generated token differs from the token of teacher_forced.npz (two computations of the same prediction, one in a padded
batch and one alone; reported). A training job with a non-finite loss or gradient norm, or with non-finite losses of the
trained model, ends with the status nonfinite and the session goes on. No weights are saved.

LLM_PILOT_TEST=1: the CPU test mode of the pilot runner (small random model, few steps, worlds from --worlds, token-piece
tables from --pieces or a built-in table, at most LLM_VARIANTS_TEST_LIMIT new tokens; not evidence).
Usage: python3 run_llm_variants_pilot_v01.py --session S --list | --job ID --out DIR [--worlds DIR] [--pieces DIR]
"""
from pathlib import Path
import argparse, json, os, sys, time, traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_variants_answers_v01 as A
import run_llm_module_pilot_v01 as R

ROOT = R.ROOT
DESIGN = ROOT / 'protocol/llm_variants_pilot_design_v01.json'
DESIGN_SHA = '6656597d057157c69c8dd216d0473a9ff5967e63a4b78bae6953e66ff59a23a0'      # frozen design (protocol/llm_variants_pilot_freeze_record_v01.json)
MARK = '_variants_pilot_'
POLICIES, RATES = ('C', 'Z', 'Q'), 5
FILES = dict(teacher_forced='teacher_forced.npz', generation='generation.npz')
TEST_LIMIT = int(os.environ.get('LLM_VARIANTS_TEST_LIMIT', '24')) if R.TEST_MODE else None
require = R.require


def design():
    require(not R.REHEARSAL, 'The rehearsal mode of the pilot runner is not used by this runner')
    require(DESIGN_SHA is None or R.file_sha(DESIGN) == DESIGN_SHA, 'The design differs from the frozen one')
    require(DESIGN_SHA is not None or R.TEST_MODE, 'The design is not frozen; only the test mode runs')
    d = json.loads(DESIGN.read_text())
    if not R.TEST_MODE:
        b = d['base']
        require(R.file_sha(R.__file__) == b['pilot_runner_sha256'] and R.file_sha(A.__file__) == b['answers_sha256'], 'The pilot runner of the module or the answers module is not the pinned file')
    rates = d['learning_rates']
    require(d['training']['steps'] == R.STEPS and d['training']['batch_size'] == R.BATCH and tuple(d['policies']) == POLICIES and tuple(d['cells']) == A.CELLS
            and set(rates) == set(d['families']) and all(len(v) == RATES and v == sorted(set(v)) and v[0] == d['families'][f]['learning_rate'] for f, v in rates.items())
            and set(d['generation']['limits']) == set(A.CELLS), 'The recipe of the design is not the recipe of this runner')
    return d


def open_worlds(d, worlds_dir=None):
    """The worlds manifest; outside the test mode it must be the manifest that the design pins."""
    require(worlds_dir is None or R.TEST_MODE, '--worlds is accepted only in the test mode')
    wdir = Path(worlds_dir) if worlds_dir is not None else ROOT / d['worlds']['folder']
    man = json.loads((wdir / 'manifest.json').read_text())
    if not R.TEST_MODE:
        require(R.file_sha(wdir / 'manifest.json') == d['worlds']['manifest_sha256'], 'The worlds manifest is not the one that the design pins')
        require(man['mode'] == 'precheck' and man['status'] == 'built' and man['design_frozen'], 'The worlds are not the built worlds of the calculation without training')
    require(man['master_seed'] == d['worlds']['master_seed'] and set(man['families']) == set(d['families']) and set(d['policies']) <= set(man['policies'])
            and all(k in man['world_keys'] for keys in d['worlds']['cells'].values() for k in keys), 'The worlds belong to another design')
    R.STATE.update(worlds_dir=wdir, manifest=man)
    return man


def open_pieces(d, family, pieces_dir=None):
    """(token-piece table, end-of-sequence ids, SHA-256 of the table file) of a family."""
    require(pieces_dir is None or R.TEST_MODE, '--pieces is accepted only in the test mode')
    if R.TEST_MODE:
        if pieces_dir is None:
            return A.test_pieces(), {A.TEST_EOS}, None
        path = Path(pieces_dir) / f'{family}.json'
        return A.load_pieces(path), {A.TEST_EOS}, R.file_sha(path)
    g = d['generation']
    spec = g['pieces']['files'][family]
    return A.load_pieces(ROOT / g['pieces']['folder'] / spec['file'], spec['sha256']), set(int(t) for t in g['eos_token_ids'][family]), spec['sha256']


def sessions(d):
    return [f'{family}{MARK}{cell}' for family in d['families'] for cell in d['cells']]


def parts(session):
    family, cell = session.rsplit(MARK, 1)
    return family, cell


def job_list(session, d, man=None):
    require(session in sessions(d), 'Unknown session')
    family, cell = parts(session)
    worlds, rates = d['worlds']['cells'][cell], d['learning_rates'][family]
    work = lambda w, i, p: dict(id=f'train_{family}_{w}_{p}_lr{i}', kind='train', stage='A', family=family, cell=cell, world=w, policy=p, lr_index=i, lr=rates[i])
    jobs = [dict(id=f'gate_{family}', kind='gate', family=family, world=worlds[0])]
    jobs += [dict(id=f'f_eval_{family}_{w}', kind='f_eval', family=family, cell=cell, world=w) for w in worlds]
    jobs += [work(w, i, p) for w in worlds for i in range(RATES) for p in POLICIES]
    first = work(worlds[0], 0, POLICIES[0])
    jobs.append(dict(first, id=first['id'] + '_again', same_as=first['id']))
    return jobs


def limit_of(d, cell):
    limit = int(d['generation']['limits'][cell])
    return min(limit, TEST_LIMIT) if R.TEST_MODE else limit


def save_named(out, arrays, name):
    np.savez(out / name, **arrays)
    return dict(file=name, sha256=R.file_sha(out / name), arrays={k: R.array_hash(v) for k, v in arrays.items()})


def teacher_forced(torch, model, unit_seqs):
    """(token with the largest logit, token loss) at every predicted position of the units: the batches, the padding and the
    arithmetic of token_nll() and evaluate() of the pilot runner."""
    top, losses = [], []
    with torch.no_grad():
        for k in range(0, R.UNITS, R.EVAL_BATCH):
            seqs = unit_seqs[k:k + R.EVAL_BATCH]
            longest = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), longest), R.PAD_ID, dtype=torch.long, device=R.DEVICE)
            mask = torch.zeros((len(seqs), longest), dtype=torch.long, device=R.DEVICE)
            for i, s in enumerate(seqs):
                ids[i, :len(s)] = torch.as_tensor(s, device=R.DEVICE)
                mask[i, :len(s)] = 1
            logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction='none').reshape(len(seqs), longest - 1)
            nll, arg = nll.to('cpu').numpy().astype(np.float32), logits.argmax(dim=-1).to('cpu').numpy().astype(np.int32)
            for i, s in enumerate(seqs):
                top.append(arg[i, :len(s) - 1])
                losses.append(nll[i, :len(s) - 1])
    return np.concatenate(top), np.concatenate(losses)


def generate(torch, model, contexts, pieces, cell, limit, eos):
    """Greedy continuation of every context, one at a time and without a cache. Returns the arrays of generation.npz and the
    number of steps with a non-finite logit at the last position."""
    flat, offsets, reasons, known, bad = [], [0], [], len(pieces), 0
    with torch.no_grad():
        for context in contexts:
            seq, text, reason, new = [int(t) for t in context], '', None, 0
            while reason is None:
                ids = torch.as_tensor([seq], dtype=torch.long, device=R.DEVICE)
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, -1].float()
                bad += int(not bool(torch.isfinite(logits).all()))
                token = int(torch.argmax(logits))
                seq.append(token)
                new += 1
                text += pieces[token] if token < known else ''
                reason = A.stop_reason(cell, token in eos, text, new, limit)
            flat += seq[len(context):]
            offsets.append(len(flat))
            reasons.append(A.REASONS.index(reason))
    return dict(gen_ids=np.asarray(flat, dtype=np.int32), gen_offsets=np.asarray(offsets, dtype=np.int64), stop_reason=np.asarray(reasons, dtype=np.int8),
                context_tokens=np.asarray([len(c) for c in contexts], dtype=np.int32)), bad


def agreement(unit_seqs, starts, top, token_offsets, gen):
    """Positions where the generation still follows the reference target (all generated tokens before the position equal the
    reference): how many there are and at how many the generated token differs from the token of the teacher-forced pass."""
    compared = different = 0
    for i, seq in enumerate(unit_seqs):
        s = int(starts[i])
        reference, forced = seq[s:], top[token_offsets[i] + s - 1:token_offsets[i + 1]]         # token t is predicted at t - 1
        new = gen['gen_ids'][gen['gen_offsets'][i]:gen['gen_offsets'][i + 1]]
        for j in range(min(len(new), len(reference))):
            compared += 1
            different += int(new[j] != forced[j])
            if new[j] != reference[j]:
                break
    return dict(positions=compared, different=different)


def run_job(job, out, out_root, report, d, pieces_dir=None):
    """A job f_eval or train: the released weights, or a training as in run_model_job of the pilot runner, then the three evaluations."""
    import torch
    R.set_determinism(torch)
    gpu = not R.TEST_MODE
    if gpu:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Exactly one CUDA device required')
        require(torch.cuda.get_device_name(0) in R.ALLOWED_GPUS, 'The GPU is not one of ' + ', '.join(R.ALLOWED_GPUS))
        torch.cuda.reset_peak_memory_stats(0)
    family, cell, train = job['family'], job['cell'], job['kind'] == 'train'
    pieces, eos, pieces_sha = open_pieces(d, family, pieces_dir)
    report.update(environment=R.environment(torch), test_mode=R.TEST_MODE, rehearsal=False, device=R.DEVICE, pieces_sha256=pieces_sha, eos_token_ids=sorted(eos))
    meta, arrays = R.load_world(job['world'])
    require(meta['cell'] == cell, 'The world is not a world of the cell of the session')
    units = R.sequences(arrays, family, 'unit')
    starts = arrays[f'{family}__unit_target_start']
    chars = [u['bounds'][1] - u['bounds'][0] for u in meta['units']]
    t0 = time.monotonic()
    model, info = R.load_model(family, d)
    report.update(model=info, load_seconds=time.monotonic() - t0, initial_state_sha256=R.state_sha(model), parameter_count=int(sum(p.numel() for p in model.parameters())),
                  world_arrays_sha256=meta['arrays_sha256'], model_eos_token_id=getattr(model.config, 'eos_token_id', None))
    report['final_state_sha256'] = report['initial_state_sha256']
    if train:
        steps = R.STEPS if gpu else R.TEST_STEPS
        frag = R.policy_fragments(arrays, family, job['policy'])
        report['intended_batches'] = R.intended_batches(frag, arrays['schedule'])
        batches = [[frag[int(i)] for i in ids] for ids in arrays['schedule']][:steps]
        seed = int(meta['training_seed'])
        torch.manual_seed(seed)
        if gpu:
            torch.cuda.manual_seed_all(seed)
        t1 = time.monotonic()
        log, bad = R.train(torch, model, batches, job['lr'], R.STEPS, force_nonfinite=R.TEST_FORCE_NONFINITE == job['id'])
        if gpu:
            torch.cuda.synchronize()
        report.update(training_seed=seed, train_seconds=time.monotonic() - t1, steps_completed=len(log), losses=[x[0] for x in log],
                      grad_norms_before_clipping=[x[1] for x in log], learning_rates=[x[2] for x in log], final_state_sha256=R.state_sha(model))
        if bad is not None:
            report['nonfinite'] = bad
            raise R.NonFinite(f"non-finite {bad['stage']} at step {bad['step']}")
        require(len(log) == steps, 'Training incomplete')
    t2 = time.monotonic()
    ev = R.evaluate(torch, model, units, starts, chars)
    report.update(eval_seconds=time.monotonic() - t2, evaluation=R.save_evaluation(out, ev))
    if train and not report['evaluation']['finite']:
        report['nonfinite'] = dict(stage='evaluation', step=None)
        raise R.NonFinite('non-finite losses of the trained model')
    require(report['evaluation']['finite'], 'Non-finite losses of the released weights')
    t3 = time.monotonic()
    top, again = teacher_forced(torch, model, units)
    require(np.array_equal(again, ev['token_nll']), 'The second pass over the units does not reproduce the token losses bit for bit')
    report.update(teacher_forced=save_named(out, dict(token_argmax=top, token_offsets=ev['token_offsets'], target_start=ev['target_start']), FILES['teacher_forced']),
                  teacher_forced_seconds=time.monotonic() - t3)
    t4 = time.monotonic()
    limit = limit_of(d, cell)
    gen, bad_steps = generate(torch, model, [u[:int(s)] for u, s in zip(units, starts)], pieces, cell, limit, eos)
    new = np.diff(gen['gen_offsets'])
    report.update(generation=dict(save_named(out, gen, FILES['generation']), limit=limit, new_tokens=int(new.sum()), new_tokens_max=int(new.max()),
                                  stop_reasons={r: int((gen['stop_reason'] == k).sum()) for k, r in enumerate(A.REASONS)}, nonfinite_steps=bad_steps,
                                  agreement_with_teacher_forced=agreement(units, starts, top, ev['token_offsets'], gen)),
                  generation_seconds=time.monotonic() - t4, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0) if gpu else None)
    require(R.state_sha(model) == report['final_state_sha256'], 'The evaluations changed the state of the model')


def same_run(first, report):
    """The records of a job and of its repeat hold the same training, the same state and the same three evaluations."""
    keys = ('final_state_sha256', 'losses', 'grad_norms_before_clipping')
    return bool(all(first[k] == report[k] for k in keys) and all(first[k]['arrays'] == report[k]['arrays'] for k in ('evaluation', 'teacher_forced', 'generation')))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--job')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--worlds')
    ap.add_argument('--pieces')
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
    report = dict(job=job, session=a.session, status='running', started_utc=R.now(), runner_sha256=R.file_sha(__file__), design_sha256=R.file_sha(DESIGN),
                  design_frozen=DESIGN_SHA is not None, pilot_runner_sha256=R.file_sha(R.__file__), answers_sha256=R.file_sha(A.__file__), rehearsal=False,
                  worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'))
    R.write_json(out / 'result.json', report)
    t0 = time.monotonic()
    try:
        if job['kind'] == 'gate':
            R.run_model_job(job, out, a.out, report, d)
        else:
            run_job(job, out, a.out, report, d, a.pieces)
        if job.get('same_as') is not None:
            first = R.read_result(a.out, job['same_as'])
            require(first is not None and first['status'] == 'passed', 'The first run of the repeated job is missing or did not pass')
            same = same_run(first, report)
            report['repeat'] = dict(of=job['same_as'], identical=same)
            require(same, 'The repeat within the session differs: ' + job['same_as'])
        report['status'] = 'passed'
    except R.NonFinite as exc:
        report.update(status='nonfinite', nonfinite_message=str(exc))
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error_message=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_utc=R.now(), elapsed_seconds=time.monotonic() - t0)
        R.write_json(out / 'result.json', report)
        print(json.dumps(dict(job=a.job, status=report['status'], seconds=round(report['elapsed_seconds'], 1))), flush=True)


if __name__ == '__main__':
    main()
