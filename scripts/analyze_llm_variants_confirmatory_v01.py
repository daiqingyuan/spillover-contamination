"""Analysis of the confirmatory experiment of the language-model variants study (E9;
protocol/llm_variants_confirmatory_design_v01.json). Draft; frozen with that design. It applies the readings of the design.

Inputs: the verified runs of the twelve sessions (verification records of
scripts/verify_llm_variants_confirmatory_session_v01.py), the pinned worlds with their texts, the token-piece tables, and
for the predictions the verified runs of the calculation without training on the worlds of cell a.

Unit values of a model on a world are those of the analysis of the pilot (scripts/analyze_llm_variants_pilot_v01.py, whose
functions arrays_of, unit_values, record and group_accuracy are used unchanged): the primary loss (mean negative
log-likelihood of the target tokens), in cell a the loss by token class, and the accuracies (generated answer in its two
readings; teacher-forced answer tokens, in cell a also teacher-forced result tokens).
Per family, cell, learning rate (r0, H) and value, from the records of the frozen scorer (a policy against the control C of
the same world and learning rate), with one number per world:
  half saturation     tau_half = (tau(Z) + tau(Z_complement)) / 2, sigma_X_half and Ghat_half likewise
  quarter saturation  tau_Q, sigma_sib, sigma_far, sigma_X of Q
A world enters a learning rate when its four training jobs of that rate passed; a stratum with fewer than MIN_WORLDS worlds is
not evaluable. Tests: the exact sign-flip test over the worlds (all sign patterns, statistic the mean, two-sided), level
LEVEL. A benefit is negative for a loss and positive for an accuracy.
  E  exposure effect (premise): the mean of tau_half, and of tau_Q, on the side of a benefit with p < level
  B  audit bias (main reading): undetermined unless E holds at half saturation; then the mean of sigma_X_half differs from 0
     with p < level; the direction is reported
  S  sibling spillover: undetermined unless E holds at quarter saturation; then the mean of sigma_sib - sigma_far differs
     from 0 with p < level; the direction is reported
Reported without a test of their size: lambda_X = sum sigma_X_half / sum tau_half, Ghat/tau, lambda_sib, lambda_far and
(sigma_sib - sigma_far)/tau, with 95% percentile intervals over the world bootstrap (descriptive).
The primary loss carries the main readings; the loss of the result tokens (cell a) and the accuracy of the generated answer
carry the secondary readings; the other values are reported. Summary per cell, learning rate and value: each reading as the
families in which it holds; it is stated when it holds in at least FAMILIES_MIN families with the same direction.
GSM-Symbolic (descriptive): the same quantities per world and pooled over the worlds at H, without a test; the class of
result tokens does not exist there.
Predictions (cell a, registered before training): lambda_X at half saturation of the calculation without training, with the
displacement times 1 against r0 and times 10 against H, over the worlds that enter the measured value; confirmed for a
family when predicted and measured have the same sign and their ratio lies in [ratio_min, ratio_max]. The world-level
numbers of the predictions are recomputed from the verified runs of the calculation without training and must equal those
of the registered prediction record (scripts/predict_llm_variants_confirmatory_v01.py). Order: the prediction record is
older than the registration, and the registration is older than the first training run (registration record; required).

Usage: python3 scripts/analyze_llm_variants_confirmatory_v01.py --out FILE
FILE is written once. In the CPU test mode of the runner (tests and the rehearsal of this chain; not evidence) the run
folders are given instead: --run SESSION=DIR for the twelve sessions (DIR holding jobs/<job>/result.json), --worlds DIR,
--symbolic-worlds DIR, --pieces DIR and, when predictions are compared, --emulation FAMILY=DIR for every family and
--predictions FILE (a prediction record of the test mode).
"""
from datetime import datetime
from pathlib import Path
import argparse, itertools, json, math, sys, warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_llm_variants_confirmatory_v01 as K
import verify_llm_variants_confirmatory_session_v01 as CV
import analyze_llm_variants_pilot_v01 as P            # arrays_of, unit_values, record, group_accuracy (unchanged)
import score_tpami_wiki_v01 as S

X, R, A = K.X, K.R, K.A
ROOT = R.ROOT
PRIMARY = 'primary'
LOSSES = dict(a=(PRIMARY, 'results', 'answer', 'other', 'results_and_answer'), b=(PRIMARY,))
ACCURACIES = dict(a=('generated', 'generated_prefix', 'forced_answer', 'forced_results'), b=('generated', 'generated_prefix', 'forced_answer'))
SYMBOLIC_VALUES = dict(a=(PRIMARY, 'answer', 'other', 'generated', 'generated_prefix', 'forced_answer'), b=(PRIMARY, 'generated', 'generated_prefix', 'forced_answer'))
ROLE = {PRIMARY: 'main', 'results': 'secondary', 'generated': 'secondary'}
TREATED = ('Z', 'Z_complement', 'Q')
LEVEL, WORLDS, MIN_WORLDS, FAMILIES_MIN = 0.05, 8, 6, 2
INTERVALS = dict(key=[20261128, 9], draws=10000)
PREDICTION = dict(cell='a', scales=dict(r0=1, H=10), ratio_min=0.5, ratio_max=2.0, same_sign=True)
REGISTRATION = 'protocol/llm_variants_confirmatory_registration_record_v01.json'
require = R.require


def benefit_of(name):
    return -1 if name in LOSSES['a'] else 1


def sign_flip(values):
    """Exact sign-flip test of the mean of world-level values: the mean and the share of the 2^n sign patterns whose
    absolute mean is at least the observed one."""
    v = np.asarray(values, dtype=np.float64)
    require(v.ndim == 1 and 2 <= len(v) <= 16 and np.isfinite(v).all(), 'The sign-flip test needs 2 to 16 finite values')
    means = np.array([math.fsum(s * x for s, x in zip(signs, v)) / len(v) for signs in itertools.product((1.0, -1.0), repeat=len(v))])
    m = float(v.mean())
    return dict(mean=m, p=float((np.abs(means) >= abs(m) * (1 - 1e-12)).mean()), worlds=int(len(v)), below_0=int((v < 0).sum()), above_0=int((v > 0).sum()), patterns=int(len(means)))


def side(test, benefit):
    """'benefit', 'harm' or None: the side of a mean that differs from 0 at the level."""
    if test['p'] >= LEVEL or test['mean'] == 0:
        return None
    return 'benefit' if (test['mean'] > 0) == (benefit > 0) else 'harm'


def ratio(num, den):
    n, d = math.fsum(num), math.fsum(den)
    return None if d == 0 else n / d


def interval(num, den, rows):
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    d = den[rows].sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        values = np.where(d != 0, num[rows].sum(axis=1) / d, np.nan)
    used = values[np.isfinite(values)]
    return None if used.size == 0 else [float(x) for x in np.quantile(used, [0.025, 0.975])]


def bootstrap_rows(n):
    return np.random.default_rng(np.random.SeedSequence(list(INTERVALS['key']) + [n])).integers(0, n, size=(INTERVALS['draws'], n))


def context(world, family, cell, pieces):
    """What the unit values of a world need (world_context of the analysis of the pilot, with the masks of the four policies)."""
    meta, arrays = R.load_world(world)
    path = R.STATE['worlds_dir'] / world / 'texts.json'
    require(R.file_sha(path) == R.STATE['manifest']['files'][f'{world}/texts.json'] and meta['cell'] == cell, 'The texts or the cell of a world differ from the worlds manifest: ' + world)
    texts = json.loads(path.read_text())['units']
    units, starts = R.sequences(arrays, family, 'unit'), arrays[f'{family}__unit_target_start']
    classes = [np.asarray(A.token_classes(cell, texts[i][u['bounds'][0]:], [pieces[int(t)] for t in units[i][int(starts[i]):]])) for i, u in enumerate(meta['units'])]
    masks = S.validate_masks({p: arrays[f'mask_{p}'].astype(np.int8) for p in K.POLICIES}, meta['local_index'])
    return dict(world=world, w=meta['local_index'], units=units, starts=starts, classes=classes, answers=[u['answer'] for u in meta['units']], masks=masks)


def values_of(run, job_id, ctx, cell, pieces):
    """{value name: 64 numbers} of the model of a job, or None when the job ended non-finite."""
    arr, rec = P.arrays_of(run, job_id)
    if arr is None:
        return None
    with warnings.catch_warnings(), np.errstate(invalid='ignore', divide='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)                     # an empty token class (GSM-Symbolic has no result tokens) gives a mean of nothing
        return P.unit_values(arr, ctx, cell, pieces)


def world_row(F, models, ctx, name):
    """The world-level numbers of one value: models = {policy: unit values} with C, Z, Z_complement, Q."""
    rec = {p: P.record(F[name], models['C'][name], models[p][name], p, ctx) for p in TREATED}
    z, zc, q = rec['Z'], rec['Z_complement'], rec['Q']
    half = lambda k: (z[k] + zc[k]) / 2
    row = dict(tau_half=half('tau'), sigma_X_half=half('sigma_X'), Ghat_half=half('Ghat'), tau_Z=z['tau'], tau_Z_complement=zc['tau'], sigma_X_Z=z['sigma_X'], sigma_X_Z_complement=zc['sigma_X'],
               tau_Q=q['tau'], sigma_sib=q['sigma_sib'], sigma_far=q['sigma_far'], sigma_X_Q=q['sigma_X'], sib_minus_far=q['sigma_sib'] - q['sigma_far'])
    scale = max(1.0, abs(row['tau_half']), abs(row['sigma_X_half']))
    require(abs(row['Ghat_half'] - (row['tau_half'] - row['sigma_X_half'])) <= 1e-9 * scale, 'With Z and Z_complement merged, Ghat must equal tau - sigma_X')
    return row, max(r['max_identity_residual'] for r in rec.values())


def stratum(rows, benefit, test=True):
    """The readings and the pooled values of one value in one family, cell and learning rate; rows = {world: world_row}."""
    worlds = sorted(rows)
    col = lambda k: [rows[w][k] for w in worlds]
    pooled = dict(tau_half=float(np.mean(col('tau_half'))), sigma_X_half=float(np.mean(col('sigma_X_half'))), lambda_X=ratio(col('sigma_X_half'), col('tau_half')),
                  G_over_tau=ratio(col('Ghat_half'), col('tau_half')), tau_Q=float(np.mean(col('tau_Q'))), sigma_sib=float(np.mean(col('sigma_sib'))), sigma_far=float(np.mean(col('sigma_far'))),
                  lambda_sib=ratio(col('sigma_sib'), col('tau_Q')), lambda_far=ratio(col('sigma_far'), col('tau_Q')), sib_minus_far_over_tau=ratio(col('sib_minus_far'), col('tau_Q')),
                  lambda_X_Q=ratio(col('sigma_X_Q'), col('tau_Q')))
    out = dict(worlds=worlds, pooled=pooled, by_world={w: rows[w] for w in worlds})
    if not test:
        return out
    if len(worlds) < MIN_WORLDS:
        return dict(out, evaluable=False, readings=dict(E_half='not evaluable', E_quarter='not evaluable', B='not evaluable', S='not evaluable'))
    tests = {k: sign_flip(col(k)) for k in ('tau_half', 'tau_Q', 'sigma_X_half', 'sib_minus_far', 'sigma_sib', 'sigma_far')}
    name = lambda s: 'established' if s == 'benefit' else 'opposite' if s == 'harm' else 'not established'
    e_half, e_quarter = name(side(tests['tau_half'], benefit)), name(side(tests['tau_Q'], benefit))
    b_side, s_side = side(tests['sigma_X_half'], benefit), side(tests['sib_minus_far'], benefit)
    b = 'undetermined' if e_half != 'established' else 'established' if b_side else 'not established'
    s = 'undetermined' if e_quarter != 'established' else 'established' if s_side else 'not established'
    readings = dict(E_half=e_half, E_quarter=e_quarter, B=b, S=s,
                    B_direction=None if b != 'established' else ('the unexposed variants improve too: the audit underestimates the exposure effect' if b_side == 'benefit'
                                                                 else 'the unexposed variants get worse: the audit overestimates the exposure effect'),
                    S_direction=None if s != 'established' else ('siblings favoured over far units' if s_side == 'benefit' else 'far units favoured over siblings'))
    boot = bootstrap_rows(len(worlds))
    intervals = dict(lambda_X=interval(col('sigma_X_half'), col('tau_half'), boot), G_over_tau=interval(col('Ghat_half'), col('tau_half'), boot),
                     lambda_sib=interval(col('sigma_sib'), col('tau_Q'), boot), lambda_far=interval(col('sigma_far'), col('tau_Q'), boot),
                     sib_minus_far_over_tau=interval(col('sib_minus_far'), col('tau_Q'), boot))
    return dict(out, evaluable=True, tests=tests, readings=readings, intervals=intervals)


def analyze_worlds(run_of, family, cell, worlds, rates, names, d, pieces, test=True):
    """Everything of one family and cell on the given worlds: {rate: {value: stratum}}, the job statuses, the accuracies by
    group, and the contexts of the worlds."""
    ctxs = {w: context(w, family, cell, pieces) for w in worlds}
    F, residual, out, statuses = {}, 0.0, {}, {}
    for w in worlds:
        F[w] = values_of(run_of(w), f'f_eval_{family}_{w}', ctxs[w], cell, pieces)
        require(F[w] is not None, 'The released weights have no evaluation: ' + w)
    for rate in rates:
        models, complete = {}, []
        for w in worlds:
            models[w] = {p: values_of(run_of(w), f'train_{family}_{w}_{p}_{rate}', ctxs[w], cell, pieces) for p in K.POLICIES}
            statuses.update({f'train_{family}_{w}_{p}_{rate}': 'passed' if v is not None else 'nonfinite' for p, v in models[w].items()})
            if all(v is not None for v in models[w].values()):
                complete.append(w)
        per_value = {}
        for name in names:
            rows = {}
            for w in complete:
                rows[w], res = world_row(F[w], models[w], ctxs[w], name)
                residual = max(residual, res)
            entry = stratum(rows, benefit_of(name), test) if rows else dict(worlds=[], evaluable=False)
            entry.update(role=ROLE.get(name, 'reported'), left_out=[w for w in worlds if w not in complete])
            if name in ACCURACIES['a'] and complete:
                values = dict({p: {w: models[w][p][name] for w in complete} for p in ('C', 'Z', 'Q')}, F={w: F[w][name] for w in complete})
                entry['accuracy_by_group'] = P.group_accuracy(values, [ctxs[w] for w in complete])
            if name == PRIMARY and complete:
                entry.update(mean_control_loss=float(np.concatenate([models[w]['C'][name] for w in complete]).mean()), mean_released_loss=float(np.concatenate([F[w][name] for w in complete]).mean()))
            per_value[name] = entry
        out[rate] = per_value
    return out, statuses, residual, ctxs


def predicted(run, family, ctxs, worlds):
    """Per displacement scale of the calculation without training: {world: world_row} of the primary loss over the given
    worlds, or None when a job has no finite losses at the scale."""
    import analyze_llm_variants_precheck_v01 as PA
    out = {}
    for scale, (key, name) in {1: ('evaluation', 'evaluation.npz'), PA.X.SCALE: ('evaluation_scaled', PA.X.SCALED_FILE)}.items():
        rows = {}
        for w in worlds:
            F = PA.unit_losses(run, f'f_eval_{family}_{w}', 'evaluation', 'evaluation.npz')
            losses = {p: PA.unit_losses(run, f'emu_{family}_{w}_{p}', key, name) for p in K.POLICIES}
            if F is None or any(v is None for v in losses.values()):
                rows = None
                break
            rows[w], _ = world_row({PRIMARY: F}, {p: {PRIMARY: v} for p, v in losses.items()}, ctxs[w], PRIMARY)
        out[scale] = rows
    return out


def check_registered(pred, record, family):
    """The recomputed world-level numbers of the predictions of a family must be those of the prediction record."""
    for rate, scale in PREDICTION['scales'].items():
        e, rows = record['families'][family][rate], pred[scale]
        require(e['displacement_scale'] == scale and e['available'] == (rows is not None) and (rows is None or e['by_world'] == rows),
                f'The predictions differ from the prediction record: {family}, {rate}')


def check_order(prediction, prediction_sha, registration, design_sha, started):
    """The registration record carries this design and this prediction record; the prediction record is older than the
    registration, and the registration is older than every training run (started = {session: start of its run})."""
    when = datetime.fromisoformat
    require(registration['design_sha256'] == design_sha and registration['prediction_record']['sha256'] == prediction_sha,
            'The registration record does not carry this design and this prediction record')
    first = min(started, key=lambda s: when(started[s]))
    require(when(prediction['created_utc']) < when(registration['registered_utc']) < when(started[first]), 'The order prediction record, registration, training does not hold')
    return dict(prediction_record_created_utc=prediction['created_utc'], registered_utc=registration['registered_utc'], first_training_run=first,
                first_training_run_started_utc=started[first], registration_url=registration['registration_url'])


def compare(pred, measured):
    """The two registered predictions of a family in cell a; measured = {rate: stratum of the primary loss}."""
    out = {}
    for rate, scale in PREDICTION['scales'].items():
        m = measured[rate]
        rows = None if pred is None or pred.get(scale) is None or not m.get('worlds') else {w: pred[scale][w] for w in m['worlds']}
        p = None if rows is None else stratum(rows, -1, test=False)['pooled']
        lam_p, lam_m = (None if p is None else p['lambda_X']), (m['pooled']['lambda_X'] if m.get('worlds') else None)
        r = None if lam_p is None or not lam_m else lam_p / lam_m
        out[rate] = dict(displacement_scale=scale, worlds=m.get('worlds', []), lambda_X=dict(predicted=lam_p, measured=lam_m), predicted_over_measured=r,
                         confirmed=bool(r is not None and r > 0 and PREDICTION['ratio_min'] <= r <= PREDICTION['ratio_max']),
                         sib_minus_far_over_tau=dict(predicted=None if p is None else p['sib_minus_far_over_tau'], measured=m['pooled']['sib_minus_far_over_tau'] if m.get('worlds') else None),
                         tau_half=dict(predicted=None if p is None else p['tau_half'], measured=m['pooled']['tau_half'] if m.get('worlds') else None))
    return out


def summarize(families, d):
    """Per cell, learning rate and value with a role: the families in which each reading holds, and whether it is stated."""
    out = {}
    for cell in d['cells']:
        out[cell] = {}
        for rate in K.RATES:
            per = {}
            for name in LOSSES[cell] + ACCURACIES[cell]:
                if name not in ROLE:
                    continue
                got = {f: families[f]['cells'][cell][rate][name].get('readings') for f in families}
                entry = {}
                for key in ('E_half', 'E_quarter'):
                    hold = [f for f, r in got.items() if r and r[key] == 'established']
                    entry[key] = dict(families=hold, k=len(hold), stated=len(hold) >= FAMILIES_MIN)
                for key in ('B', 'S'):
                    by = {}
                    for f, r in got.items():
                        if r and r[key] == 'established':
                            by.setdefault(r[key + '_direction'], []).append(f)
                    hold = [f for v in by.values() for f in v]
                    entry[key] = dict(families=hold, k=len(hold), by_direction=by, stated=any(len(v) >= FAMILIES_MIN for v in by.values()),
                                      direction=next((k for k, v in by.items() if len(v) >= FAMILIES_MIN), None))
                entry['p_values'] = {f: None if not families[f]['cells'][cell][rate][name].get('tests') else {k: t['p'] for k, t in families[f]['cells'][cell][rate][name]['tests'].items()} for f in families}
                per[name] = dict(entry, role=ROLE[name])
            out[cell][rate] = per
    return out


def analyze(runs=None, worlds_dir=None, symbolic_dir=None, pieces_dir=None, emulation=None, predictions_file=None):
    d = K.design()
    require(runs is None or R.TEST_MODE, 'Run folders are given in the test mode only; otherwise the verified runs are read')
    verified = before = registered = started = order = None
    if runs is None:
        import verify_llm_variants_emulation_session_v01 as EV
        runs = CV.verified_runs(d)
        verified = {s: R.file_sha(CV.record_path(s)) for s in runs}
        started = {s: json.loads(CV.record_path(s).read_text())['started_utc'] for s in runs}
        emulation = EV.verified_runs(d)
        before = {f: R.file_sha(EV.record_path(f + EV.G.SUFFIX)) for f in emulation}
        predictions_file = ROOT / d['emulation']['prediction_record']['path']
    if predictions_file is not None:
        require(emulation is not None, 'A prediction record is compared with the runs of the calculation without training')
        registered = json.loads(Path(predictions_file).read_text())
        require(registered['design_sha256'] == R.file_sha(K.DESIGN) and registered['test_mode'] is R.TEST_MODE and registered['rule'] == PREDICTION
                and (before is None or registered['verification_records_sha256'] == before), 'The prediction record is not the one of this design and of these runs')
    if started is not None:
        order = check_order(registered, R.file_sha(predictions_file), json.loads((ROOT / REGISTRATION).read_text()), R.file_sha(K.DESIGN), started)
    read = d['readings']
    require((read['level'], read['worlds'], read['min_worlds'], read['families_min']) == (LEVEL, WORLDS, MIN_WORLDS, FAMILIES_MIN) and {k: read['intervals'][k] for k in INTERVALS} == INTERVALS
            and {k: d['predictions'][k] for k in PREDICTION} == PREDICTION, 'The rules of this script differ from the design')
    require(set(runs) == set(K.sessions(d)) and (emulation is None or set(emulation) == set(d['families'])), 'One run folder per session is required')
    families, residual, pieces_sha, statuses, symbolic, predictions, manifests = {}, 0.0, {}, {}, {}, {}, {}
    for family in d['families']:
        pieces, _, pieces_sha[family] = X.open_pieces(d, family, pieces_dir)
        K.open_worlds(d, 'confirm_b', worlds_dir)
        manifests['worlds'] = R.file_sha(R.STATE['worlds_dir'] / 'manifest.json')
        cells, ctx_a = {}, None
        for cell in d['cells']:
            keys = d['worlds']['cells'][cell]
            run_of = (lambda w, keys=keys: runs[f'{family}{K.MARK}confirm_a1' if keys.index(w) < 4 else f'{family}{K.MARK}confirm_a2']) if cell == 'a' else (lambda w: runs[f'{family}{K.MARK}confirm_b'])
            cells[cell], st, res, ctxs = analyze_worlds(run_of, family, cell, keys, K.RATES, LOSSES[cell] + ACCURACIES[cell], d, pieces)
            statuses.update(st)
            residual = max(residual, res)
            if cell == PREDICTION['cell']:
                ctx_a = ctxs
        pred = None if emulation is None else predicted(emulation[family], family, ctx_a, d['worlds']['cells'][PREDICTION['cell']])
        if registered is not None:
            check_registered(pred, registered, family)
        predictions[family] = compare(pred, {rate: cells[PREDICTION['cell']][rate][PRIMARY] for rate in K.RATES}) if emulation is not None else None
        families[family] = dict(learning_rates=d['learning_rates'][family], cells=cells)
        K.open_worlds(d, 'symbolic', symbolic_dir)
        manifests['symbolic'] = R.file_sha(R.STATE['worlds_dir'] / 'manifest.json')
        sym = {}
        for cell in d['cells']:
            out, st, res, _ = analyze_worlds(lambda w: runs[f'{family}{K.MARK}symbolic'], family, cell, d['symbolic']['cells'][cell], ('H',), SYMBOLIC_VALUES[cell], d, pieces, test=False)
            statuses.update(st)
            residual = max(residual, res)
            sym[cell] = out['H']
        symbolic[family] = sym
    confirmed = None if emulation is None else {rate: [f for f in families if predictions[f][rate]['confirmed']] for rate in PREDICTION['scales']}
    return dict(result_id='llm_variants_confirmatory_result_v01', created_utc=R.now(), role='confirmatory experiment of the language-model variants study; the readings of the frozen design',
                design_sha256=R.file_sha(K.DESIGN), design_frozen=K.DESIGN_SHA is not None, test_mode=R.TEST_MODE, worlds_manifest_sha256=manifests,
                verification_records_sha256=verified, verification_records_of_the_calculation_without_training_sha256=before,
                prediction_record_sha256=None if predictions_file is None else R.file_sha(predictions_file),
                registration_record_sha256=None if order is None else R.file_sha(ROOT / REGISTRATION), order=order, verifier_sha256=R.file_sha(CV.__file__),
                analysis_sha256=R.file_sha(__file__), pilot_analysis_sha256=R.file_sha(P.__file__), scorer_sha256=R.file_sha(S.__file__), answers_sha256=R.file_sha(A.__file__), pieces_sha256=pieces_sha,
                rules=dict(level=LEVEL, worlds=WORLDS, min_worlds=MIN_WORLDS, families_min=FAMILIES_MIN, intervals=INTERVALS, predictions=PREDICTION, roles=ROLE),
                nonfinite_jobs=sorted(k for k, v in statuses.items() if v != 'passed'), max_identity_residual=residual,
                summary=summarize(families, d),
                predictions=dict(evaluated=emulation is not None, families=predictions, confirmed=confirmed,
                                 k_of_3=None if confirmed is None else {rate: len(v) for rate, v in confirmed.items()}),
                families=families, symbolic=symbolic)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', help='SESSION=DIR (test mode only)')
    ap.add_argument('--emulation', action='append', help='FAMILY=DIR (test mode only)')
    ap.add_argument('--predictions', help='prediction record (test mode only)')
    ap.add_argument('--worlds')
    ap.add_argument('--symbolic-worlds')
    ap.add_argument('--pieces')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args(argv)
    require(not a.out.exists(), 'Output exists: ' + str(a.out))
    split = lambda items: None if items is None else {k: Path(p) for k, p in (x.split('=', 1) for x in items)}
    require(a.predictions is None or R.TEST_MODE, '--predictions is accepted only in the test mode')
    result = analyze(split(a.run), a.worlds, a.symbolic_worlds, a.pieces, split(a.emulation), a.predictions)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(dict(summary={c: {r: {n: {k: (v[k]['k'], v[k].get('direction')) for k in ('E_half', 'E_quarter', 'B', 'S')} for n, v in per.items()} for r, per in rates.items()}
                                   for c, rates in result['summary'].items()}, predictions=result['predictions']['k_of_3'], nonfinite_jobs=result['nonfinite_jobs']), indent=1))


if __name__ == '__main__':
    main()
