"""Analysis of the pilot with training of the language-model variants study (E9; protocol/llm_variants_pilot_design_v01.json).
Draft; frozen with that design. Exploratory: no interval and no reading of the paper. It reports the quantities below and
applies the four rules of the design.

Inputs: the verified runs of the six sessions <family>_variants_pilot_<cell> (verification records of
scripts/verify_llm_variants_pilot_session_v01.py), the pinned worlds with their texts, the token-piece tables and the
verified runs of the calculation without training.

Unit values of a model (the released weights F, or the model trained under a policy), per world:
  losses      primary: mean negative log-likelihood of the target tokens. Cell a also by token class (results, answer,
              other; results_and_answer = the tokens of the first two), each the mean over the target tokens of the class
  accuracies  generated: the answer read from the generated text equals the answer of the unit; generated_prefix: its
              digits begin with the digits of the answer (the second reading of the answers module); forced_answer: every
              token of the class answer is the token with the largest logit given the reference text before it; cell a
              also forced_results for the class results
Per family, cell, learning rate and value, from the records of the frozen scorer (scripts/score_tpami_wiki_v01.py, policy
against the control of the same world and learning rate):
  half saturation Z of the three worlds as ratios of sums: lambda_X = sum sigma_X / sum tau, Ghat/tau, DE/tau, mean tau
  quarter saturation Q: lambda_sib, lambda_far, (sigma_sib - sigma_far)/tau, lambda_X, mean tau
  tau_rel (the statistic of the learning-rate rule of the module), the mean control loss, its ratio to the loss of the
  released weights, and the control ratio of rule 1
  accuracies: the differences tau, sigma_X, sigma_sib, sigma_far as means over the worlds, and the accuracy of the exposed
  units, of their siblings and of the far units under the policy, under the control and under the released weights
A learning rate is complete in a cell when its nine training jobs passed; only complete learning rates are pooled.

Rules (parameters in the design):
  1 strong learning rate, per family and cell: select_learning_rate of the pilot runner of the module, unchanged, on the
    learning rates r1-r4 with tau_ref and control_ratio_max of the design; tau_rel on the primary loss of the three worlds;
    control ratio of a learning rate = mean control loss over all units of the three worlds divided by the smallest such
    mean among the learning rates up to it (those whose three control jobs passed)
  2 a family supports a cell at a learning rate when the learning rate is complete, tau < 0 in the six records (three
    worlds; Z, Q), |lambda_X| of Z is at least 0.20 and |(sigma_sib - sigma_far)/tau| of Q is at least 0.15 (primary loss)
  3 a cell enters the confirmatory experiment when at least two families support it at r0, or at least two support it at
    their strong learning rate of the cell
  4 predictions of the emulation are registered when, in cell a at r0, the predicted lambda_X (calculation without
    training, Z of the three worlds, displacement times 1) divided by the measured one lies in [0.5, 2] for at least two
    families
Predicted against measured (reported): the records of the calculation without training on the same worlds, displacement
times 1 against r0 and times 10 against r1.

Usage: python3 scripts/analyze_llm_variants_pilot_v01.py --out FILE
FILE is written once. In the CPU test mode of the runner (tests and the rehearsal of this chain; not evidence) the run
folders are given instead: --run SESSION=DIR for the six sessions (DIR holding jobs/<job>/result.json), --worlds DIR,
--pieces DIR and, when predictions are compared, --precheck FAMILY=DIR for every family.
"""
from pathlib import Path
import argparse, json, math, sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_llm_variants_pilot_v01 as X
import score_tpami_wiki_v01 as S
import verify_llm_variants_pilot_session_v01 as Y

R, A = X.R, X.A
PRIMARY = 'primary'
LOSSES = dict(a=(PRIMARY, 'results', 'answer', 'other', 'results_and_answer'), b=(PRIMARY,))
ACCURACIES = dict(a=('generated', 'generated_prefix', 'forced_answer', 'forced_results'), b=('generated', 'generated_prefix', 'forced_answer'))
TREATED = ('Z', 'Q')
TAU_REF, CONTROL_MAX, CANDIDATES = -0.30, 1.10, (1, 2, 3, 4)
LAMBDA_X_MIN, CONTRAST_MIN, FAMILIES_MIN = 0.20, 0.15, 2
PREDICTION = dict(cell='a', rate_index=0, scale=1, ratio_min=0.5, ratio_max=2.0, families_min=2)
SCALE_OF_RATE = {0: 1, 1: 10}                      # learning rate index -> displacement scale of the calculation without training
require = R.require


def arrays_of(run, job_id):
    """(the arrays of the three evaluations of a job, its record); the arrays are None when the job ended non-finite."""
    rec = R.read_result(run, job_id)
    require(rec is not None and rec['status'] in ('passed', 'nonfinite'), 'Job missing or not finished: ' + job_id)
    if rec['status'] != 'passed':
        return None, rec
    out = {}
    for key, name in (('evaluation', 'evaluation.npz'), *X.FILES.items()):
        path = Path(run) / 'jobs' / job_id / name
        require(R.file_sha(path) == rec[key]['sha256'], f'File of {key} differs from its record: {job_id}')
        with np.load(path, allow_pickle=False) as z:
            out[key] = {k: z[k].copy() for k in z.files}
    return out, rec


def world_context(world, family, cell, pieces):
    """What the unit values of a world need: token ids, target starts, token classes, answers, masks."""
    meta, arrays = R.load_world(world)
    path = R.STATE['worlds_dir'] / world / 'texts.json'
    require(R.file_sha(path) == R.STATE['manifest']['files'][f'{world}/texts.json'], 'The texts of a world differ from the worlds manifest: ' + world)
    texts = json.loads(path.read_text())['units']
    units, starts = R.sequences(arrays, family, 'unit'), arrays[f'{family}__unit_target_start']
    classes = [np.asarray(A.token_classes(cell, texts[i][u['bounds'][0]:], [pieces[int(t)] for t in units[i][int(starts[i]):]])) for i, u in enumerate(meta['units'])]
    masks = S.validate_masks({p: arrays[f'mask_{p}'].astype(np.int8) for p in X.POLICIES}, meta['local_index'])
    return dict(world=world, w=meta['local_index'], units=units, starts=starts, classes=classes, answers=[u['answer'] for u in meta['units']], masks=masks)


def unit_values(arr, ctx, cell, pieces):
    """{value name: 64 numbers} of one model on one world."""
    ev, top, gen = arr['evaluation'], arr['teacher_forced']['token_argmax'], arr['generation']
    flat, off = ev['token_nll'].astype(np.float64), ev['token_offsets']
    out = {k: np.empty(R.UNITS) for k in LOSSES[cell] + ACCURACIES[cell]}
    out[PRIMARY] = ev['loss_target'].astype(np.float64)
    results, answer, other = (A.CLASSES.index(k) for k in ('results', 'answer', 'other'))
    for i in range(R.UNITS):
        s = int(ctx['starts'][i])
        nll, hit, cls = flat[off[i] + s - 1:off[i + 1]], top[off[i] + s - 1:off[i + 1]] == ctx['units'][i][s:], ctx['classes'][i]      # token t is predicted at t - 1
        require(len(nll) == len(cls) and math.isclose(nll.mean(), out[PRIMARY][i], rel_tol=1e-12, abs_tol=1e-12), 'Token losses and target of a unit do not match')
        if cell == 'a':
            out['results'][i], out['answer'][i], out['other'][i] = nll[cls == results].mean(), nll[cls == answer].mean(), nll[cls == other].mean()
            out['results_and_answer'][i] = nll[cls != other].mean()
            out['forced_results'][i] = float(hit[cls == results].all())
        out['forced_answer'][i] = float(hit[cls == answer].all())
        text = A.text_of(pieces, gen['gen_ids'][gen['gen_offsets'][i]:gen['gen_offsets'][i + 1]])
        out['generated'][i], out['generated_prefix'][i] = float(A.correct(cell, text, ctx['answers'][i])), float(A.begins_with_answer(cell, text, ctx['answers'][i]))
    return out


def record(F, C, P, policy, ctx):
    three = lambda v: np.stack([v, v, v])
    return S.record({'F': three(F), 'C': three(C), policy: three(P)}, policy, 'C', np.asarray(ctx['masks'][policy], dtype=np.int64), ctx['w'], 'overall')


def ratio(rows, numer, denom='tau'):
    d = math.fsum(r[denom] for r in rows)
    return None if d == 0 else math.fsum(r[numer] for r in rows) / d


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def pooled(records):
    """records: {world: {policy: record of the scorer}} of one value, every world with Z and Q."""
    z, q = [records[w]['Z'] for w in records], [dict(records[w]['Q']) for w in records]
    for r in q:
        r['sib_minus_far'] = r['sigma_sib'] - r['sigma_far']
    short = lambda r, keys: {k: r[k] for k in keys}
    return dict(half=dict(tau=mean(r['tau'] for r in z), sigma_X=mean(r['sigma_X'] for r in z), lambda_X=ratio(z, 'sigma_X'), recovery_G=ratio(z, 'Ghat'), direct_share=ratio(z, 'DE'),
                          bG_over_tau=ratio(z, 'bG')),
                quarter=dict(tau=mean(r['tau'] for r in q), sigma_X=mean(r['sigma_X'] for r in q), sigma_sib=mean(r['sigma_sib'] for r in q), sigma_far=mean(r['sigma_far'] for r in q),
                             lambda_X=ratio(q, 'sigma_X'), lambda_sib=ratio(q, 'sigma_sib'), lambda_far=ratio(q, 'sigma_far'), sib_minus_far_over_tau=ratio(q, 'sib_minus_far')),
                tau_negative_in_every_record=bool(all(r['tau'] < 0 for r in z + q)),
                by_world={w: dict(Z=short(records[w]['Z'], ('tau', 'sigma_X', 'lambda_X', 'Ghat', 'bG')),
                                  Q=short(records[w]['Q'], ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'lambda_X', 'lambda_sib', 'lambda_far'))) for w in records})


def group_accuracy(values, ctxs):
    """Accuracy of the exposed units, their siblings and the far units of each policy under the policy, the control and the
    released weights; units of the three worlds together. values: {model: {world: 64 numbers}}."""
    out = {}
    for policy in TREATED:
        rows = dict(exposed=[], sibling=[], far=[])
        for ctx in ctxs:
            m = np.asarray(ctx['masks'][policy])
            groups = dict(exposed=m == 1, sibling=(m == 0) & (m[S.TWIN] == 1), far=(m == 0) & (m[S.TWIN] == 0))
            for g, sel in groups.items():
                rows[g].append({k: values[k][ctx['world']][sel] for k in (policy, 'C', 'F')})
        out[policy] = {g: dict(units=int(sum(len(r['C']) for r in parts)), policy=float(np.concatenate([r[policy] for r in parts]).mean()),
                               control=float(np.concatenate([r['C'] for r in parts]).mean()), released=float(np.concatenate([r['F'] for r in parts]).mean()))
                       for g, parts in rows.items() if sum(len(r['C']) for r in parts) > 0}
    return out


def support(rate):
    """Rule 2 for one family, cell and learning rate (primary loss)."""
    if not rate['complete']:
        return dict(not_evaluated='a training job of the learning rate has no finite losses', supports=False)
    p = rate['loss'][PRIMARY]
    lam, contrast = p['half']['lambda_X'], p['quarter']['sib_minus_far_over_tau']
    checks = dict(tau_negative_in_every_record=p['tau_negative_in_every_record'], lambda_X_half_large=bool(lam is not None and abs(lam) >= LAMBDA_X_MIN),
                  sibling_contrast_large=bool(contrast is not None and abs(contrast) >= CONTRAST_MIN))
    return dict(checks, supports=bool(all(checks.values())))


def analyze_session(run, family, cell, d, pieces):
    """Everything of one session: the released weights, every learning rate, rule 1 and rule 2."""
    worlds, rates = d['worlds']['cells'][cell], d['learning_rates'][family]
    ctxs = [world_context(w, family, cell, pieces) for w in worlds]
    names = LOSSES[cell] + ACCURACIES[cell]
    F, residual = {}, 0.0
    for ctx in ctxs:
        arr, _ = arrays_of(run, f'f_eval_{family}_{ctx["world"]}')
        require(arr is not None, 'The released weights have no evaluation: ' + ctx['world'])
        F[ctx['world']] = unit_values(arr, ctx, cell, pieces)
    released = {k: dict(mean=float(np.concatenate([F[w][k] for w in worlds]).mean()), by_world={w: float(F[w][k].mean()) for w in worlds}) for k in names}
    out_rates, control_mean, rows = [], {}, []
    for i, lr in enumerate(rates):
        models, statuses, gens = {}, {}, {}
        for policy in X.POLICIES:
            models[policy], gens[policy] = {}, []
            for ctx in ctxs:
                job_id = f'train_{family}_{ctx["world"]}_{policy}_lr{i}'
                arr, rec = arrays_of(run, job_id)
                statuses[job_id] = rec['status']
                if arr is not None:
                    models[policy][ctx['world']] = unit_values(arr, ctx, cell, pieces)
                    gens[policy].append(rec['generation'])
        complete = all(s == 'passed' for s in statuses.values())
        rate = dict(lr_index=i, lr=lr, complete=complete, statuses=statuses)
        if len(models['C']) == len(worlds):
            control_mean[i] = float(np.concatenate([models['C'][w][PRIMARY] for w in worlds]).mean())
            rate.update(mean_control_loss=control_mean[i], control_over_released=control_mean[i] / released[PRIMARY]['mean'], control_ratio=control_mean[i] / min(control_mean.values()))
        if complete:
            loss, accuracy = {}, {}
            for k in names:
                records = {ctx['world']: {p: record(F[ctx['world']][k], models['C'][ctx['world']][k], models[p][ctx['world']][k], p, ctx) for p in TREATED} for ctx in ctxs}
                residual = max([residual] + [r['max_identity_residual'] for by in records.values() for r in by.values()])
                if k in LOSSES[cell]:
                    c, z = [models['C'][w][k] for w in worlds], [models['Z'][w][k] for w in worlds]
                    loss[k] = dict(pooled(records), tau_rel=R.tau_rel(c, z, [np.asarray(ctx['masks']['Z']).astype(bool) for ctx in ctxs]),
                                   mean_control_loss=float(np.concatenate(c).mean()), mean_released_loss=released[k]['mean'])
                else:
                    z, q = [records[w]['Z'] for w in worlds], [records[w]['Q'] for w in worlds]
                    values = dict({p: {w: models[p][w][k] for w in worlds} for p in X.POLICIES}, F={w: F[w][k] for w in worlds})
                    accuracy[k] = dict(control=float(np.concatenate([models['C'][w][k] for w in worlds]).mean()), released=released[k]['mean'],
                                       half=dict(tau=mean(r['tau'] for r in z), sigma_X=mean(r['sigma_X'] for r in z)),
                                       quarter=dict(tau=mean(r['tau'] for r in q), sigma_X=mean(r['sigma_X'] for r in q), sigma_sib=mean(r['sigma_sib'] for r in q), sigma_far=mean(r['sigma_far'] for r in q)),
                                       groups=group_accuracy(values, ctxs))
            rate.update(loss=loss, accuracy=accuracy,
                        generation={p: dict(new_tokens=sum(g['new_tokens'] for g in gens[p]), stop_reasons={r: sum(g['stop_reasons'][r] for g in gens[p]) for r in A.REASONS},
                                            nonfinite_steps=sum(g['nonfinite_steps'] for g in gens[p]),
                                            agreement_with_teacher_forced={k: sum(g['agreement_with_teacher_forced'][k] for g in gens[p]) for k in ('positions', 'different')}) for p in X.POLICIES})
        rate['support'] = support(rate)
        out_rates.append(rate)
        if i in CANDIDATES:
            rows.append(dict(lr_index=i, lr=lr, complete=complete, tau_rel=rate['loss'][PRIMARY]['tau_rel'] if complete else None, control_ratio=rate.get('control_ratio') if complete else None))
    strong = R.select_learning_rate(rows, dict(tau_ref=TAU_REF, control_ratio_max=CONTROL_MAX))
    return dict(worlds=worlds, released_weights=released, rates=out_rates, strong_learning_rate=strong,
                supports_at_r0=out_rates[0]['support']['supports'],
                supports_at_strong=bool(strong['selected_index'] is not None and out_rates[strong['selected_index']]['support']['supports'])), residual, ctxs


def predicted(run, family, ctxs):
    """Per displacement scale of the calculation without training: the pooled records Z and Q of the worlds (primary loss), or
    None when a job has no finite losses at the scale."""
    import analyze_llm_variants_precheck_v01 as PA
    out = {}
    for scale, (key, name) in {1: ('evaluation', 'evaluation.npz'), PA.X.SCALE: ('evaluation_scaled', PA.X.SCALED_FILE)}.items():
        records = {}
        for ctx in ctxs:
            w = ctx['world']
            F = PA.unit_losses(run, f'f_eval_{family}_{w}', 'evaluation', 'evaluation.npz')
            losses = {p: PA.unit_losses(run, f'emu_{family}_{w}_{p}', key, name) for p in X.POLICIES}
            if F is None or any(v is None for v in losses.values()):
                records = None
                break
            records[w] = {p: record(F, losses['C'], losses[p], p, ctx) for p in TREATED}
        out[scale] = None if records is None else pooled(records)
    return out


def compare(pred, session):
    """Predicted against measured for the two learning rates that have a displacement scale."""
    out = {}
    for i, scale in SCALE_OF_RATE.items():
        rate, p = session['rates'][i], pred[scale]
        m = rate['loss'][PRIMARY] if rate['complete'] else None
        pair = lambda part, key: dict(predicted=None if p is None else p[part][key], measured=None if m is None else m[part][key])
        row = dict(lr_index=i, displacement_scale=scale, half={k: pair('half', k) for k in ('tau', 'lambda_X')},
                   quarter={k: pair('quarter', k) for k in ('tau', 'lambda_sib', 'lambda_far', 'sib_minus_far_over_tau')},
                   by_world=None if p is None or m is None else {w: dict(predicted=p['by_world'][w], measured=m['by_world'][w]) for w in m['by_world']})
        lam = row['half']['lambda_X']
        row['lambda_X_predicted_over_measured'] = None if lam['predicted'] is None or not lam['measured'] else lam['predicted'] / lam['measured']
        out[f'r{i}'] = row
    return out


def analyze(runs=None, worlds_dir=None, pieces_dir=None, precheck=None):
    d = X.design()
    X.open_worlds(d, worlds_dir)
    require(runs is None or R.TEST_MODE, 'Run folders are given in the test mode only; otherwise the verified runs are read')
    verified = before = None
    if runs is None:
        import run_llm_variants_precheck_v01 as PX
        import verify_llm_variants_precheck_session_v01 as PY
        runs = Y.verified_runs(d)
        verified = {s: R.file_sha(Y.record_path(s)) for s in runs}
        precheck = PY.verified_runs(PX.design())
        before = {f: R.file_sha(PY.record_path(f + PX.SUFFIX)) for f in precheck}
    rules = d['rules']
    require((rules['strong_learning_rate']['tau_ref'], rules['strong_learning_rate']['control_ratio_max'], tuple(rules['strong_learning_rate']['candidates'])) == (TAU_REF, CONTROL_MAX, CANDIDATES)
            and (rules['support']['lambda_X_min_abs'], rules['support']['sibling_contrast_min_abs'], rules['stage_2']['families_min']) == (LAMBDA_X_MIN, CONTRAST_MIN, FAMILIES_MIN)
            and {k: rules['predictions'][k] for k in PREDICTION} == PREDICTION, 'The rules of this script differ from the design')
    require(set(runs) == set(X.sessions(d)) and (precheck is None or set(precheck) == set(d['families'])), 'One run folder per session is required')
    families, residual, pieces_sha = {}, 0.0, {}
    for family in d['families']:
        pieces, _, pieces_sha[family] = X.open_pieces(d, family, pieces_dir)
        cells = {}
        for cell in d['cells']:
            cells[cell], res, ctxs = analyze_session(runs[f'{family}{X.MARK}{cell}'], family, cell, d, pieces)
            residual = max(residual, res)
            cells[cell]['predicted_against_measured'] = None if precheck is None else compare(predicted(precheck[family], family, ctxs), cells[cell])
        families[family] = dict(learning_rates=d['learning_rates'][family], cells=cells)
    decision = {}
    for cell in d['cells']:
        r0 = [f for f in families if families[f]['cells'][cell]['supports_at_r0']]
        strong = [f for f in families if families[f]['cells'][cell]['supports_at_strong']]
        decision[cell] = dict(families_supporting_at_r0=r0, families_supporting_at_strong=strong,
                              strong_learning_rates={f: families[f]['cells'][cell]['strong_learning_rate']['selected_lr'] for f in families},
                              enters_the_confirmatory_experiment=bool(len(r0) >= FAMILIES_MIN or len(strong) >= FAMILIES_MIN))
    ratios, within = {}, []
    if precheck is not None:
        for f in families:
            ratios[f] = families[f]['cells'][PREDICTION['cell']]['predicted_against_measured'][f"r{PREDICTION['rate_index']}"]['lambda_X_predicted_over_measured']
            if ratios[f] is not None and PREDICTION['ratio_min'] <= ratios[f] <= PREDICTION['ratio_max']:
                within.append(f)
    predictions = dict(evaluated=precheck is not None, lambda_X_predicted_over_measured=ratios, families_within_the_range=within,
                       predictions_are_registered=bool(precheck is not None and len(within) >= PREDICTION['families_min']))
    return dict(result_id='llm_variants_pilot_result_v01', created_utc=R.now(), role='exploratory pilot with training; no interval; no reading of the paper',
                design_sha256=R.file_sha(X.DESIGN), design_frozen=X.DESIGN_SHA is not None, worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'), test_mode=R.TEST_MODE,
                verification_records_sha256=verified, verification_records_of_the_calculation_without_training_sha256=before, verifier_sha256=R.file_sha(Y.__file__),
                analysis_sha256=R.file_sha(__file__), scorer_sha256=R.file_sha(S.__file__), answers_sha256=R.file_sha(A.__file__), pieces_sha256=pieces_sha,
                rules=dict(strong_learning_rate=dict(tau_ref=TAU_REF, control_ratio_max=CONTROL_MAX, candidates=list(CANDIDATES)),
                           support=dict(lambda_X_min_abs=LAMBDA_X_MIN, sibling_contrast_min_abs=CONTRAST_MIN), stage_2=dict(families_min=FAMILIES_MIN), predictions=PREDICTION),
                decision=decision, any_cell_enters_the_confirmatory_experiment=bool(any(v['enters_the_confirmatory_experiment'] for v in decision.values())),
                predictions=predictions, max_identity_residual=residual, families=families)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', help='SESSION=DIR (test mode only)')
    ap.add_argument('--precheck', action='append', help='FAMILY=DIR (test mode only)')
    ap.add_argument('--worlds')
    ap.add_argument('--pieces')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args(argv)
    require(not a.out.exists(), 'Output exists: ' + str(a.out))
    split = lambda items: None if items is None else {k: Path(p) for k, p in (x.split('=', 1) for x in items)}
    result = analyze(split(a.run), a.worlds, a.pieces, split(a.precheck))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(dict(decision=result['decision'], predictions=result['predictions']), indent=1))


if __name__ == '__main__':
    main()
