"""Analysis of the persistence study, Wikipedia domain; one model family per invocation. It implements the item 'analysis'
of the frozen design (protocol/persistence_wiki_design_v01.json) and nothing else.

Usage: python3 scripts/analyze_persistence_wiki_v01.py --family FAMILY
Runs once per family, after every session of the family is verified by the frozen session verifier
(scripts/verify_persistence_wiki_session_v01.py); its records are the inputs and the run folders are taken from them. Output,
written once: evidence/persistence_wiki_v01/analysis/<family>/RESULT.json and RECORDS.csv.

Scoring and pooling are those of the main grid, called unchanged: the inputs of a world and the three losses
(analyze_tpami_main_wiki_v01.world_inputs, losses_of: scaled MAE with the frozen lag-7 scale (primary), raw MAE, scaled
MAE with the lag-1 scale), the per-world record (score_tpami_wiki_v01.record) and the pooling and bootstrap functions
(analyze_tpami_main_wiki_v01.pooled_point, pooled_draws, ratio_point, ratio_values, summarize_draws, bootstrap_index).
The functions of this file are those of the analysis script of the exposure-strength study
(scripts/analyze_intensity_wiki_v01.py) with the checkpoints of a training job in the place of its conditions.

Per checkpoint (k000, k128, k256, k384): a record for each world, each of the policies Z and Z_complement and each scope
(all units; one similarity stratum), from the model of the policy at the checkpoint, the control at the checkpoint and the
base model F. A checkpoint without its control and its policy models in a world (a non-finite job) is undefined in that
world. Pooled quantities are ratios of means over every defined record of the two policies in the 16 worlds (the rule of
half_pooled): tau, sigma_X, Ghat and the other means; lambda_X = sigma_X / tau, recovery_G = Ghat / tau and the temporal
and combined recoveries. Intervals: the world bootstrap of the analysis plan (10,000 draws, both batches of worlds
resampled, quantiles 2.5% and 97.5%); a draw in which a quantity is undefined is dropped and counted.

Each of k128, k256 and k384 against k000, on the worlds where both are defined, with the pooled quantities of both
recomputed in every draw from the same resampled worlds: the ratio tau(k) / tau(k000) and the difference k - k000 of every
ratio.

Readings (primary loss, all units; difference of lambda_X with margin 0.10, difference of recovery_G with margin 0.15).
The two criteria of the design are applied as they are written, each on its own:
  changed   the interval of the difference excludes 0
  stable    the interval of the difference lies inside [-margin, margin]
An interval can meet both (a difference that is detected and lies inside the margin); it is then reported as
'changed_within_stable_margin'. 'undetermined': neither criterion is met, or a draw was dropped for the difference.
'not_read_no_detectable_exposure_effect': the interval of tau at the checkpoint includes 0, or is missing. The readings at
k384 are the primary readings; those at k128 and k256 are reported as the course. For the two policies pooled together the
baseline term of the between-group comparison cancels, so recovery_G equals 1 - lambda_X and the two differences are equal
with opposite sign; the largest deviation from this identity is reported. Everything else (the ratio of tau, the highest
stratum, the temporal and combined comparisons, the two other losses) is reported without readings. The predictions at k000
and those of F are compared with those of the main grid for the same family, world and policy; that comparison is reported
and is not a condition for the analysis.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, csv, hashlib, io, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_main_wiki_v01 as MA          # frozen main analysis: world inputs, losses, pooling, bootstrap
import run_persistence_wiki_v01 as R
import score_tpami_wiki_v01 as S
import verify_persistence_wiki_session_v01 as V

M, X = MA.M, MA.X
SELF = 'scripts/analyze_persistence_wiki_v01.py'
OUT_ROOT = V.EVIDENCE / 'analysis'
MAIN_SESSIONS = ROOT / 'evidence/tpami_main_wiki_v01/sessions'
METRICS, PRIMARY = MA.METRICS, MA.PRIMARY
CHECKPOINTS, BASELINE, PRIMARY_CHECKPOINT = R.CHECKPOINTS, 'k000', 'k384'
BACKGROUND_STEPS = dict(k000=0, k128=128, k256=256, k384=384)
POLICIES = ('Z', 'Z_complement')
SCOPES = MA.SCOPES
MEANS = ('tau', 'sigma_X', 'DE', 'I', 'Ghat', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far',
         'That_near', 'That_far', 'Theta_near', 'Theta_far')
RATIOS = dict(lambda_X=('sigma_X', 'tau'), recovery_G=('Ghat', 'tau'), direct_share=('DE', 'tau'),
              lambda_T_near=('sigma_T_near', 'tau'), lambda_T_far=('sigma_T_far', 'tau'),
              lambda_XT_near=('sigma_XT_near', 'tau'), lambda_XT_far=('sigma_XT_far', 'tau'),
              recovery_T_near=('That_near', 'tau'), recovery_T_far=('That_far', 'tau'),
              recovery_Theta_near=('Theta_near', 'tau'), recovery_Theta_far=('Theta_far', 'tau'))
MARGINS = dict(lambda_X=0.10, recovery_G=0.15)
POSITIONS = list(range(16))
CHECK_TOL = 1e-9
require, file_sha = R.require, R.file_sha


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_frozen():
    """Both freeze records of the study, the frozen files of the main grid, and the readings of the design."""
    first, second = V.frozen()
    require(SELF in second['files'], 'The analysis script is not in the second freeze record')
    MA.verify_frozen()
    d = R.design()
    require(tuple(MA.WORLDS) == R.WORLDS and d['base']['analysis_plan']['sha256'] == MA.PLAN_SHA, 'Worlds or analysis plan differ from the design')
    readings = d['analysis']['readings']
    require('[-0.10, 0.10] for lambda_X' in readings['stable'] and '[-0.15, 0.15] for recovery_G' in readings['stable'], 'Margins differ from the design')
    require(readings['primary'].startswith('the readings at k384') and tuple(d['checkpoints']) == CHECKPOINTS, 'Checkpoints differ from the design')
    return first, second, d


def session_records(family, second):
    """The verification records of the sessions of the family and their run folders."""
    out = {}
    for session, (fam, _) in R.sessions().items():
        if fam != family:
            continue
        path = V.record_path(session)
        require(path.is_file(), 'Session not verified: ' + session)
        rec = json.loads(path.read_text())
        require(rec['status'] == 'passed_session_export_verification' and rec['session'] == session
                and rec['verifier_sha256'] == second['files'][V.SELF] and rec['design_sha256'] == R.DESIGN_SHA,
                'Verification record missing, failed or from another verifier: ' + session)
        p = Path(rec['run_copy'])
        run = p if p.is_absolute() else ROOT / p
        require(run.name == rec['run_id'] and (run / 'out/jobs').is_dir(), 'Verified run folder not found: ' + session)
        out[session] = (rec, run, file_sha(path))
    return out


def load_family(d, records):
    """Job records and native medians of the family: (F job, None) and (training job, checkpoint); None for a checkpoint that
    a non-finite job did not reach."""
    recs, preds = {}, {}
    for session, (_, run, _) in records.items():
        for j in R.job_list(session, d):
            r = json.loads((run / 'out/jobs' / j['id'] / 'result.json').read_text())
            require(r['job'] == j and r['session'] == session and r['design_sha256'] == R.DESIGN_SHA and r['status'] in ('passed', 'nonfinite'),
                    'Job record differs from the verified run: ' + j['id'])
            if j['kind'] == 'gate':
                continue
            require(j['id'] not in recs, 'Job in two sessions: ' + j['id'])
            recs[j['id']] = r
            if j['kind'] == 'base_eval':
                require(r['status'] == 'passed', 'F job not passed: ' + j['id'])
                preds[(j['id'], None)] = V.load_predictions(run, j['id'], r)
                continue
            done = r.get('checkpoints') or {}
            for k in CHECKPOINTS:
                preds[(j['id'], k)] = V.load_predictions(run, j['id'], r, k) if k in done else None
    return recs, preds


def checkpoint_jobs(family, world):
    """The four jobs of a world: F, the control and the Z and Z_complement models (each evaluated at every checkpoint)."""
    return dict(F=f'F_{family}_{world}', C=f'train_{family}_{world}_C', **{p: f'train_{family}_{world}_{p}' for p in POLICIES})


def world_records(family, world, wi, preds):
    """Records of one world for every checkpoint, loss, policy and scope."""
    losses, rows = {}, []

    def loss(key):
        if key not in losses:
            losses[key] = MA.losses_of(preds[key], wi)
        return losses[key]

    ids = checkpoint_jobs(family, world)
    for k in CHECKPOINTS:
        keys = dict(F=(ids['F'], None), **{p: (ids[p], k) for p in ('C',) + POLICIES})
        require(all(key in preds for key in keys.values()), 'Job missing from the verified sessions: ' + world + ' ' + k)
        missing = [name for name, key in keys.items() if preds[key] is None]
        for metric in METRICS:
            for pol in POLICIES:
                for scope in SCOPES:
                    base = dict(family=family, world=world, batch=wi['batch'], checkpoint=k, background_steps=BACKGROUND_STEPS[k], metric=metric)
                    if missing:
                        rows.append(dict(base, policy=pol, scope=scope, defined=False, missing_models=missing))
                        continue
                    rec = S.record({'F': loss(keys['F'])[metric], 'C': loss(keys['C'])[metric], pol: loss(keys[pol])[metric]},
                                   pol, 'C', wi['masks'][pol], wi['w'], scope)
                    require(rec['n_far'] == 0 and rec['sigma_sib'] is not None and rec['saturation_in_scope'] == 0.5,
                            'Not a half-saturation policy with one exposed member per pair: ' + world + ' ' + pol)
                    rows.append(dict(base, defined=True, **rec))
    return rows


def arrays(by_key, checkpoint, metric, scope):
    """Per-world sums (16, 1, Q) and counts (16, 1) of the defined records of the two policies; the excluded worlds."""
    sums, absolute, counts, excluded = np.zeros((16, 1, len(MEANS))), np.zeros((16, 1, len(MEANS))), np.zeros((16, 1)), []
    for i, world in enumerate(R.WORLDS):
        recs = [by_key[(world, checkpoint, metric, pol, scope)] for pol in POLICIES]
        require(len({r['defined'] for r in recs}) == 1, 'A checkpoint is defined for one policy only: ' + world + ' ' + checkpoint)
        if not recs[0]['defined']:
            excluded.append(world)
            continue
        for r in recs:
            vals = np.array([r[q] for q in MEANS], dtype=np.float64)
            require(np.isfinite(vals).all(), 'Undefined quantity in a defined record: ' + world + ' ' + checkpoint)
            sums[i, 0] += vals
            absolute[i, 0] += np.abs(vals)
            counts[i, 0] += 1
    return sums, absolute, counts, excluded


def pooled_values(sums, absolute, counts, index):
    """Point values (fsum arithmetic, each world once) and draws of the means and of the ratios."""
    point = dict(zip(MEANS, MA.pooled_point(sums, counts, POSITIONS)))
    ident = MA.pooled_draws(sums, counts, np.array([POSITIONS]))[0]
    n = max(float(counts.sum()), 1.0)
    for qi, q in enumerate(MEANS):          # the vectorized draw of the identity equals the point estimate
        if point[q] is None:
            require(not np.isfinite(ident[qi]), 'Pooling arithmetic differs')
        else:
            require(abs(ident[qi] - point[q]) <= CHECK_TOL * max(1.0, float(absolute[:, :, qi].sum()) / n), 'Pooling arithmetic differs')
    draws = MA.pooled_draws(sums, counts, index)
    values = {q: draws[:, qi] for qi, q in enumerate(MEANS)}
    for name, (a, b) in RATIOS.items():
        point[name] = MA.ratio_point(point[a], point[b])
        values[name] = MA.ratio_values(values[a], values[b])
    return point, values


def pooled(by_key, checkpoint, metric, scope, index):
    sums, absolute, counts, excluded = arrays(by_key, checkpoint, metric, scope)
    point, values = pooled_values(sums, absolute, counts, index)
    return dict(n_worlds=16 - len(excluded), worlds_excluded_nonfinite=excluded, records=int(counts.sum()),
                quantities={q: MA.summarize_draws(point[q], values[q]) for q in MEANS + tuple(RATIOS)})


def difference(a, b):
    return None if a is None or b is None else a - b


def comparison(by_key, checkpoint, metric, scope, index):
    """A checkpoint against k000 on the worlds where both are defined, from the same resampled worlds in every draw."""
    sc, ac, cc, ec = arrays(by_key, checkpoint, metric, scope)
    sb, ab, cb, eb = arrays(by_key, BASELINE, metric, scope)
    common = (cc[:, 0] > 0) & (cb[:, 0] > 0)
    for arr in (sc, ac, cc, sb, ab, cb):
        arr[~common] = 0
    pc, vc = pooled_values(sc, ac, cc, index)
    pb, vb = pooled_values(sb, ab, cb, index)
    return dict(n_worlds=int(common.sum()), worlds_excluded_nonfinite=sorted(set(ec) | set(eb)),
                tau_ratio=MA.summarize_draws(MA.ratio_point(pc['tau'], pb['tau']), MA.ratio_values(vc['tau'], vb['tau'])),
                differences={name: MA.summarize_draws(difference(pc[name], pb[name]), vc[name] - vb[name]) for name in RATIOS})


def reading(quantity, diff, tau):
    """The reading of one difference (see the module text); tau is the pooled tau at the checkpoint."""
    margin = MARGINS[quantity]
    out = dict(quantity=quantity, margin=margin, difference=diff, tau_at_checkpoint=tau, excludes_0=None, inside_margin=None)
    if tau['interval'] is None or tau['interval'][0] <= 0 <= tau['interval'][1]:
        return dict(out, reading='not_read_no_detectable_exposure_effect')
    if diff['interval'] is None or diff['draws_dropped'] > 0:
        return dict(out, reading='undetermined')
    lo, hi = diff['interval']
    changed, stable = bool(lo > 0 or hi < 0), bool(-margin <= lo and hi <= margin)
    name = ('changed_within_stable_margin' if changed and stable else 'changed' if changed else 'stable' if stable else 'undetermined')
    return dict(out, excludes_0=changed, inside_margin=stable, reading=name)


def summary(readings):
    """Per quantity the reading at k384 (primary) and the readings at k128 and k256 (the course)."""
    return {q: dict(primary_checkpoint=PRIMARY_CHECKPOINT, primary=readings[PRIMARY_CHECKPOINT][q]['reading'],
                    course={k: readings[k][q]['reading'] for k in CHECKPOINTS if k not in (BASELINE, PRIMARY_CHECKPOINT)})
            for q in MARGINS}


def baseline_reproduction(family, recs, preds):
    """F and the models at k000 against the main grid for the same family, world and policy. Reported only."""
    rows, note = [], None
    for name in ('old', 'new'):
        path = MAIN_SESSIONS / f'{family}_{name}_verification.json'
        if not path.is_file():
            note = 'verification records of the main grid not found'
            continue
        p = Path(json.loads(path.read_text()).get('run_copy', 'missing'))
        run = p if p.is_absolute() else ROOT / p
        for world in (M.OLD if name == 'old' else M.NEW):
            for pol in (None, 'C') + POLICIES:
                job = f'F_{family}_{world}' if pol is None else f'train_{family}_{world}_{pol}'
                key = (job, None if pol is None else BASELINE)
                row = dict(world=world, policy=pol or 'F', job=job, checkpoint=key[1], available=False)
                rp = run / 'out/jobs' / job / 'result.json'
                if rp.is_file() and (rp.parent / 'predictions.npz').is_file() and preds.get(key) is not None:
                    q = json.loads(rp.read_text())
                    with np.load(rp.parent / 'predictions.npz', allow_pickle=False) as z:
                        other = z['median'].astype(np.float32) if 'median' in z.files else None
                    a, mine = preds[key], recs[job]
                    if q.get('status') == 'passed' and other is not None and other.shape == a.shape:
                        row.update(available=True, same_gpu_model=(q.get('environment') or {}).get('gpu') == (mine.get('environment') or {}).get('gpu'),
                                   identical_predictions=bool(np.array_equal(a, other)),
                                   identical_final_state=None if pol is None else q.get('final_state_sha256') == mine['exposure']['final_state_sha256'],
                                   identical_losses=None if pol is None else q.get('losses') == mine['exposure']['losses'],
                                   max_abs_difference=float(np.max(np.abs(a.astype(np.float64) - other.astype(np.float64)))),
                                   max_abs_prediction=float(np.max(np.abs(other))))
                rows.append(row)
    ok = [r for r in rows if r['available']]
    return dict(note=note, jobs=len(rows), compared=len(ok), identical_predictions=sum(r['identical_predictions'] for r in ok),
                same_gpu_model=sum(r['same_gpu_model'] for r in ok), max_abs_difference=max([r['max_abs_difference'] for r in ok], default=None),
                not_identical=[r for r in ok if not r['identical_predictions']], not_available=[r['job'] for r in rows if not r['available']])


def csv_text(rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    return buf.getvalue()


def analyze(family):
    first, second, d = verify_frozen()
    require(family in R.FAMILIES, 'Unknown family')
    records = session_records(family, second)
    recs, preds = load_family(d, records)
    main_design = M.design()
    rows = []
    for world in R.WORLDS:
        rows += world_records(family, world, MA.world_inputs(world, main_design), preds)
    by_key = {(r['world'], r['checkpoint'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows), 'Duplicate record')
    index = MA.bootstrap_index()['all16']
    later = [k for k in CHECKPOINTS if k != BASELINE]
    pooled_out = {m: {k: {s: pooled(by_key, k, m, s, index) for s in SCOPES} for k in CHECKPOINTS} for m in METRICS}
    compared = {m: {k: {s: comparison(by_key, k, m, s, index) for s in SCOPES} for k in later} for m in METRICS}
    readings = {k: {q: reading(q, compared[PRIMARY][k]['overall']['differences'][q], pooled_out[PRIMARY][k]['overall']['quantities']['tau'])
                    for q in MARGINS} for k in later}
    defined = [r for r in rows if r['defined']]
    text = csv_text(rows)
    result = dict(
        result_id='persistence_wiki_family_result_v01', family=family, created_utc=now(),
        design_sha256=R.DESIGN_SHA, inputs_manifest_sha256=R.INPUTS_SHA, first_freeze_record_sha256=file_sha(V.FREEZE_RECORD),
        second_freeze_record_sha256=file_sha(V.ANALYSIS_FREEZE_RECORD), analysis_sha256=file_sha(Path(__file__)),
        verifier_sha256=second['files'][V.SELF], scorer_sha256=MA.SCORER_SHA, main_analysis_sha256=file_sha(Path(MA.__file__)), plan_sha256=MA.PLAN_SHA,
        sessions={s: dict(run_id=rec['run_id'], gpu=rec['gpu'], verification_record_sha256=sha, nonfinite_jobs=rec['nonfinite_jobs'],
                          checkpoints_of_nonfinite_jobs=rec['checkpoints_of_nonfinite_jobs'], repeat=rec['repeat'],
                          registered_utc=rec['registered_utc'], run_started_utc=rec['run_started_utc'])
                  for s, (rec, _, sha) in records.items()},
        checkpoints={k: dict(label=d['checkpoints'][k], background_steps=BACKGROUND_STEPS[k]) for k in CHECKPOINTS},
        learning_rate=d['learning_rate'][family], primary_loss=PRIMARY, policies=list(POLICIES), worlds=list(R.WORLDS),
        bootstrap=dict(seed_sequence=list(MA.BOOT_KEY), draws=MA.DRAWS, unit='world, both batches resampled', interval='numpy.quantile [0.025, 0.975], linear'),
        nonfinite_jobs=sorted({j for (j, k), p in preds.items() if p is None}),
        missing_checkpoints=sorted(f'{j}/{k}' for (j, k), p in preds.items() if p is None),
        pooled=pooled_out, comparisons_with_k000=compared,
        reading_rule=dict(margins=MARGINS, applies_to='primary loss, all units', primary_checkpoint=PRIMARY_CHECKPOINT,
                          criteria='changed: the interval excludes 0; stable: the interval lies inside [-margin, margin]; each criterion applied '
                                   'on its own, an interval that meets both is reported as changed_within_stable_margin'),
        readings=readings, summary=summary(readings),
        baseline_reproduction=baseline_reproduction(family, recs, preds),
        max_identity_residual=max((r['max_identity_residual'] for r in defined), default=None),
        max_abs_recovery_G_plus_lambda_X_minus_1=max((abs(q['recovery_G']['point'] + q['lambda_X']['point'] - 1) for m in METRICS for k in CHECKPOINTS
                                                      for s in SCOPES for q in [pooled_out[m][k][s]['quantities']]
                                                      if q['recovery_G']['point'] is not None), default=None),
        records=len(rows), records_defined=len(defined), records_sha256=hashlib.sha256(text.encode()).hexdigest())
    return result, text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', required=True, choices=R.FAMILIES)
    a = ap.parse_args(argv)
    out = OUT_ROOT / a.family
    require(not out.exists(), 'Result folder exists: ' + str(out))
    result, text = analyze(a.family)
    out.mkdir(parents=True)
    (out / 'RECORDS.csv').write_text(text)
    (out / 'RESULT.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(dict(family=a.family, folder=str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
                          summary=result['summary'], nonfinite_jobs=result['nonfinite_jobs']), indent=1))


if __name__ == '__main__':
    main()
