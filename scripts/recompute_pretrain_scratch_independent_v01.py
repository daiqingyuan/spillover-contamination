"""Independent recomputation of the from-scratch pretraining control: the three pilot decisions and the choice of the number of
repeats, the confirmatory result, and the exploratory results of the pilot worlds. Not frozen and not part of the registered
analysis; written after the results were known, as a check of the arithmetic.

Only numpy and the standard library are used; no script of the project is imported. The definitions are those of the registered
design (protocol/pretrain_scratch_design_v01.json; design text v07, sections 4 and 5):
  inputs       the evaluation arrays, the exposure mask of policy Q and the unit metadata (stratum, pair) are read from the files of
               the main-grid worlds themselves, not from the world pack of the sessions; each file must have the SHA-256 pinned in
               its world metadata; the lag-7 scale is rebuilt from the pre context and must equal the stored scale (float32); the
               world pack that the sessions read must hold the same arrays. Forecasts are read from the run copies, and every file
               must have the SHA-256 recorded by its session verification.
  unit loss    scaled MAE: mean absolute error of the median forecast over the 16 steps divided by the lag-7 scale of the unit;
               the seasonal-naive forecast repeats the last 7 values of the context.
  per world    policy loss minus control loss (C); exposed units, their siblings (the other member of the pair) and far units
               (unexposed units whose pair partner is unexposed); means within each similarity stratum, strata weighted equally;
               the pre period, and the two post periods for exposed and for unexposed units.
  confirmatory means over the 8 worlds, ratios of the means; 10,000 world bootstrap draws from the registered generator; 95%
               percentile intervals (linear interpolation); readings R1 to R3, the competence check and the exact sign-flip test
               as worded in the design text; the post-period means; the continued-training comparison re-averaged from the
               main-grid records of policy Q on the same worlds.
  pilot        per pilot world the plain mean of Q - C and of C2 - C over the 16 exposed units; their two-world means; 10,000 draws
               resampling the exposed units within each world from the registered generator (one generator, the worlds in the
               order of the design, the same draws for the effect and the placebo); the five conditions; the order of the
               sessions; the choice of the number of repeats.
  exploratory  the per-world quantities above in the pilot worlds at each number of repeats, and their two-world means.
Every value is compared with the frozen outputs (pilot/PILOT_r*.json, the choice record, analysis/RESULT.json) and with the
exploratory record (exploratory/PILOT_WORLDS_v01.json).

Usage: python3 scripts/recompute_pretrain_scratch_independent_v01.py [--dry-run]
       (writes evidence/pretrain_scratch_v01/independent_recomputation_v01.json once; --dry-run compares and writes nothing)
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'evidence/pretrain_scratch_v01'
OUT = E / 'independent_recomputation_v01.json'
DESIGN = ROOT / 'protocol/pretrain_scratch_design_v01.json'
FREEZE = ROOT / 'protocol/pretrain_scratch_freeze_record_v01.json'
CHOICE = ROOT / 'protocol/pretrain_scratch_pilot_choice_v01.json'
RESULT = E / 'analysis/RESULT.json'
EXPLORATORY = E / 'exploratory/PILOT_WORLDS_v01.json'
PACK = ROOT / 'data/controlled/pretrain_scratch_v01'
MAIN_GRID = {f: ROOT / f'evidence/tpami_main_wiki_v01/{f}/RECORDS.csv' for f in ('chronos2', 'timesfm25', 'moirai2', 'tirex')}
ARMS = ('C', 'Q', 'C2')
PERIODS = ('pre', 'post_near', 'post_far')
UNITS, STRATA, HORIZON, SEASON = 64, 4, 16, 7
KEYS = ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far')
TOL = 1e-9
CHECKS = []
INPUTS = dict(world_files=0, forecast_files=0)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def compare(label, mine, theirs, tol=TOL):
    a, b = np.asarray(mine, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    assert a.shape == b.shape, label
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    CHECKS.append((label, diff, bool(diff <= tol)))


def same(label, mine, theirs):
    ok = mine == theirs
    CHECKS.append((label, 0.0 if ok else float('inf'), bool(ok)))


# ---------------------------------------------------------------- inputs

def world(name, pack_meta, pack):
    """Evaluation arrays, mask of Q, strata and pairs of one world, from the main-grid world files."""
    n = int(name.split('_')[1])
    if n <= 8:
        folder = ROOT / 'data/controlled/real_exposure_v01' / name
        meta = read(folder / 'world_metadata.json')
        extension = ROOT / 'data/controlled/wiki_block1_extension_v01' / name
        ext = read(extension / 'world_metadata.json')
        assert ext['evaluation']['sha256'] == meta['evaluation_sha256'], name
        masks, masks_sha = extension / 'assignments_tpami.npz', ext['assignments_tpami_sha256']
    else:
        folder = ROOT / 'data/controlled/wiki_batch2_v01' / name
        meta = read(folder / 'world_metadata.json')
        masks, masks_sha = folder / 'assignments.npz', meta['assignments_sha256']
    assert sha(folder / 'evaluation.npz') == meta['evaluation_sha256'] == pack_meta[name]['evaluation_sha256'], name
    assert sha(masks) == masks_sha, name
    INPUTS['world_files'] += 2
    with np.load(folder / 'evaluation.npz', allow_pickle=False) as z:
        contexts = np.stack([z[p + '_context'] for p in PERIODS])               # float32 (3, 64, 128)
        targets = np.stack([z[p + '_target'] for p in PERIODS])                 # float32 (3, 64, 16)
        scale = z['scale_lag7_fixed_pre_context']                               # float32 (64,)
    with np.load(masks, allow_pickle=False) as z:
        exposed = z['Q'] == 1
    units = meta['units']
    assert [u['unit_id'] for u in units] == list(range(UNITS)), name
    stratum = np.array([u['stratum'] for u in units])
    pair = np.array([u['pair_id'] for u in units])
    twin = np.array([[j for j in range(UNITS) if pair[j] == pair[i] and j != i][0] for i in range(UNITS)])
    assert all((pair == p).sum() == 2 for p in set(pair.tolist())) and (stratum[twin] == stratum).all() and sorted(set(stratum.tolist())) == list(range(STRATA)), name
    assert not (exposed & exposed[twin]).any() and [int(exposed[stratum == k].sum()) for k in range(STRATA)] == [4] * STRATA, name
    if 'Q' in meta.get('policies', {}):
        assert np.flatnonzero(exposed).tolist() == meta['policies']['Q']['exposed_units'], name
    pre = contexts[0].astype(np.float64)
    rebuilt = np.abs(pre[:, SEASON:] - pre[:, :-SEASON]).mean(axis=1)
    assert (scale > 0).all() and (np.abs(rebuilt - scale) <= 1e-6 * scale).all(), name
    assert np.array_equal(pack[name + '/mask'] == 1, exposed) and np.array_equal(pack[name + '/contexts'], contexts), name
    assert np.array_equal(pack[name + '/targets'], targets.astype(np.float64)) and np.array_equal(pack[name + '/scale'], scale.astype(np.float64)), name
    return dict(contexts=contexts.astype(np.float64), targets=targets.astype(np.float64), scale=scale.astype(np.float64), exposed=exposed,
                stratum=stratum, twin=twin, scale_rebuilt_max_relative=float(np.max(np.abs(rebuilt - scale) / scale)))


def session(name, stage, design_sha):
    path = E / 'sessions' / f'{name}_verification.json'
    v = read(path)
    assert v['status'] == 'passed_session_export_verification' and v['session'] == name and v['stage'] == stage, name
    assert v['evidence'] is True and v['design_sha256'] == design_sha, name
    return v, ROOT / v['run_copy'], sha(path)


def forecast(v, run, job):
    path = run / 'out/jobs' / job / 'forecasts.npy'
    assert sha(path) == v['training_jobs'][job]['forecasts_sha256'], job
    INPUTS['forecast_files'] += 1
    return np.load(path, allow_pickle=False)


def started(run):
    return datetime.datetime.fromisoformat(read(run / 'evidence/run.json')['started_utc'])


# ---------------------------------------------------------------- arithmetic

def losses(forecasts, w):
    """Scaled MAE of every unit in the three periods, shape (3, 64)."""
    f = np.asarray(forecasts, dtype=np.float64)
    assert f.shape == (3, UNITS, HORIZON) and np.isfinite(f).all()
    return np.abs(f - w['targets']).mean(axis=2) / w['scale']


def naive(w):
    """Seasonal naive: step h takes the value h mod 7 places into the last week of the context."""
    c = w['contexts']
    return c[:, :, c.shape[2] - SEASON + np.arange(HORIZON) % SEASON]


def smean(values, select, w):
    parts = []
    for k in range(STRATA):
        chosen = values[select & (w['stratum'] == k)]
        assert chosen.size > 0
        parts.append(chosen.mean())
    return float(np.mean(parts))


def record(policy, control, w):
    d = policy - control
    e = w['exposed']
    u = ~e
    sib, far = u & e[w['twin']], u & ~e[w['twin']]
    return dict(tau=smean(d[0], e, w), sigma_X=smean(d[0], u, w), sigma_sib=smean(d[0], sib, w), sigma_far=smean(d[0], far, w),
                sigma_T_near=smean(d[1], e, w), sigma_T_far=smean(d[2], e, w), sigma_XT_near=smean(d[1], u, w), sigma_XT_far=smean(d[2], u, w),
                n=(int(e.sum()), int(sib.sum()), int(far.sum())))


def summary(point, draws):
    draws = np.asarray(draws, dtype=np.float64)
    keep = np.isfinite(draws)
    lo, hi = np.quantile(draws[keep], [0.025, 0.975])
    return dict(point=float(point), interval=[float(lo), float(hi)], draws_used=int(keep.sum()), draws=int(draws.size))


def sign_flip(values):
    v = np.asarray(values, dtype=np.float64)
    observed = abs(v.mean())
    hits = sum(abs((np.array(s) * v).mean()) >= observed * (1 - 1e-12) for s in itertools.product((1.0, -1.0), repeat=len(v)))
    return hits / 2 ** len(v)


def means(recs):
    m = {k: float(np.mean([r[k] for r in recs])) for k in ('tau', 'sigma_X', 'sigma_sib', 'sigma_far')}
    return dict(**m, sib_minus_far=m['sigma_sib'] - m['sigma_far'], lambda_sib=m['sigma_sib'] / m['tau'], lambda_far=m['sigma_far'] / m['tau'],
                sib_minus_far_over_tau=(m['sigma_sib'] - m['sigma_far']) / m['tau'])


# ---------------------------------------------------------------- stages

def pilot(design, design_sha, worlds, choice):
    order = list(design['pilot']['repeats'])
    key, draws = list(design['pilot']['bootstrap']['key']), int(design['pilot']['bootstrap']['draws'])
    margin, factor = float(design['readings']['competence_margin']), float(design['pilot']['strength_factor'])
    decided, explo, summary_out = [], {}, {}
    for r in order:
        path = E / 'pilot' / f'PILOT_r{r}.json'
        dec = read(path)
        v, run, vsha = session(f'pilot_r{r}', 'pilot', design_sha)
        assert dec['run_id'] == v['run_id'] and dec['verification_sha256'] == vsha and dec['design_sha256'] == design_sha and dec['repeats'] == r, r
        t0 = started(run)
        same(f'pilot/r{r}/session_started_utc', t0.isoformat(), dec['session_started_utc'])
        for earlier_r, earlier in decided:
            same(f'pilot/r{r}/after_failed_r{earlier_r}', (earlier['rule']['passes'] is False, t0 > datetime.datetime.fromisoformat(earlier['created_utc'])), (True, True))
        rng = np.random.default_rng(np.random.SeedSequence(key))
        eff, plc, cm, nm, explo[r] = [], [], [], [], {}
        for name in design['worlds']['pilot']:
            w = worlds[name]
            L = {a: losses(forecast(v, run, f'{name}_{a}_r{r}'), w) for a in ARMS}
            N = losses(naive(w), w)
            e = w['exposed']
            eff.append((L['Q'][0] - L['C'][0])[e])
            plc.append((L['C2'][0] - L['C'][0])[e])
            cm.append(float(L['C'][0].mean()))
            nm.append(float(N[0].mean()))
            theirs = dec['per_world'][name]
            mine = dict(control_mean=cm[-1], naive_mean=nm[-1], control_median=np.median(L['C'][0]), naive_median=np.median(N[0]),
                        exposure_effect=eff[-1].mean(), placebo_effect=plc[-1].mean())
            for k, x in mine.items():
                compare(f'pilot/r{r}/{name}/{k}', x, theirs[k])
            same(f'pilot/r{r}/{name}/units_better', int((L['C'][0] < N[0]).sum()), theirs['units_better'])
            explo[r][name] = dict(Q=record(L['Q'], L['C'], w), placebo=record(L['C2'], L['C'], w))
        index = [rng.integers(0, len(x), size=(draws, len(x))) for x in eff]
        boot = lambda parts: np.mean([x[i].mean(axis=1) for x, i in zip(parts, index)], axis=0)
        tau, tau_p = float(np.mean([x.mean() for x in eff])), float(np.mean([x.mean() for x in plc]))
        ci, ci_p = np.quantile(boot(eff), [0.025, 0.975]), np.quantile(boot(plc), [0.025, 0.975])
        half = float((ci_p[1] - ci_p[0]) / 2)
        capable = [bool(c <= (1 + margin) * n) for c, n in zip(cm, nm)]
        cond = dict(competent=bool(all(capable) and np.mean(cm) < np.mean(nm)), exposure=bool(ci[1] < 0), consistent=bool(all(x.mean() < 0 for x in eff)),
                    placebo=bool(abs(tau) > abs(tau_p)), strength=bool(abs(tau) >= factor * half))
        rule = dec['rule']
        compare(f'pilot/r{r}/tau', tau, rule['tau'])
        compare(f'pilot/r{r}/tau_interval', ci, rule['tau_interval'])
        compare(f'pilot/r{r}/placebo', tau_p, rule['placebo'])
        compare(f'pilot/r{r}/placebo_interval', ci_p, rule['placebo_interval'])
        compare(f'pilot/r{r}/placebo_half_width', half, rule['placebo_half_width'])
        compare(f'pilot/r{r}/control_means', cm, rule['control_means'])
        compare(f'pilot/r{r}/naive_means', nm, rule['naive_means'])
        compare(f'pilot/r{r}/world_effects', [x.mean() for x in eff], rule['world_effects'])
        same(f'pilot/r{r}/competent_worlds', capable, rule['competent_worlds'])
        for k, x in cond.items():
            same(f'pilot/r{r}/conditions/{k}', x, rule['conditions'][k])
        same(f'pilot/r{r}/passes', all(cond.values()), rule['passes'])
        summary_out[str(r)] = dict(tau=tau, tau_interval=[float(x) for x in ci], placebo=tau_p, placebo_half_width=half, conditions=cond, passes=all(cond.values()))
        decided.append((r, dec))
    passing = [r for r in order if summary_out[str(r)]['passes']]
    chosen = passing[0] if passing else None
    same('choice/repeats', chosen, choice['repeats'])
    same('choice/size', design['sessions'][f'pilot_r{chosen}']['size'], choice['size'])
    same('choice/pilot_result_sha256', sha(E / 'pilot' / f'PILOT_r{chosen}.json'), choice['pilot_result_sha256'])
    same('choice/design_sha256', design_sha, choice['design_sha256'])
    return explo, dict(levels=summary_out, chosen_repeats=chosen)


def confirmatory(design, design_sha, worlds, choice):
    result = read(RESULT)
    r = choice['repeats']
    names = list(design['worlds']['confirmatory'])
    same('confirmatory/worlds', result['worlds'], names)
    same('confirmatory/repeats_size_design', (result['repeats'], result['size'], result['design_sha256']), (r, choice['size'], design_sha))
    session_of = {w: s for s, spec in design['sessions'].items() if spec['kind'] == 'confirmatory' for w in spec['worlds']}
    assert sorted(session_of) == sorted(names)
    runs = {s: session(s, 'confirmatory', design_sha) for s in sorted(set(session_of.values()))}
    t_choice = datetime.datetime.fromisoformat(choice['created_utc'])
    for s, (v, run, vsha) in runs.items():
        same(f'confirmatory/{s}/run_and_verification', (result['sessions'][s]['run_id'], result['sessions'][s]['verification_sha256']), (v['run_id'], vsha))
        same(f'confirmatory/{s}/started_after_choice', started(run) > t_choice, True)
    Q, P, cm, nm = [], [], [], []
    for name in names:
        v, run, _ = runs[session_of[name]]
        w = worlds[name]
        L = {a: losses(forecast(v, run, f'{name}_{a}_r{r}'), w) for a in ARMS}
        N = losses(naive(w), w)
        q, p = record(L['Q'], L['C'], w), record(L['C2'], L['C'], w)
        theirs = result['per_world'][name]
        for k in KEYS:
            compare(f'confirmatory/{name}/Q/{k}', q[k], theirs['Q'][k])
            compare(f'confirmatory/{name}/placebo/{k}', p[k], theirs['placebo'][k])
        c, nv = L['C'][0], N[0]
        for k, x in dict(control_mean=c.mean(), naive_mean=nv.mean(), control_median=np.median(c), naive_median=np.median(nv)).items():
            compare(f'confirmatory/{name}/{k}', x, theirs[k])
        same(f'confirmatory/{name}/units_better', int((c < nv).sum()), theirs['units_better'])
        same(f'confirmatory/{name}/units', q['n'], (16, 16, 32))
        Q.append(q)
        P.append(p)
        cm.append(float(c.mean()))
        nm.append(float(nv.mean()))
    col = lambda recs, k: np.array([x[k] for x in recs], dtype=np.float64)
    tq, sq, fq, xq = (col(Q, k) for k in ('tau', 'sigma_sib', 'sigma_far', 'sigma_X'))
    tp, sp, fp = (col(P, k) for k in ('tau', 'sigma_sib', 'sigma_far'))
    bs = design['readings']['bootstrap']
    rows = np.random.default_rng(np.random.SeedSequence(list(bs['key']))).integers(0, len(names), size=(int(bs['draws']), len(names)))
    M = lambda x: x[rows].mean(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = lambda a, b: np.where(b != 0, a / b, np.nan)
        pooled = dict(tau=summary(tq.mean(), M(tq)),
                      tau_minus_placebo=summary(tq.mean() - tp.mean(), M(tq) - M(tp)),
                      sib_minus_far=summary((sq - fq).mean(), M(sq - fq)),
                      sib_minus_far_minus_placebo=summary((sq - fq).mean() - (sp - fp).mean(), M(sq - fq) - M(sp - fp)),
                      lambda_sib=summary(sq.mean() / tq.mean(), ratio(M(sq), M(tq))),
                      lambda_far=summary(fq.mean() / tq.mean(), ratio(M(fq), M(tq))),
                      sib_minus_far_over_tau=summary((sq - fq).mean() / tq.mean(), ratio(M(sq - fq), M(tq))),
                      one_minus_lambda_X=summary(1 - xq.mean() / tq.mean(), 1 - ratio(M(xq), M(tq))),
                      sigma_far=summary(fq.mean(), M(fq)),
                      sigma_sib=summary(sq.mean(), M(sq)))
    same('confirmatory/pooled/quantities', sorted(pooled), sorted(result['pooled']))
    for k, x in pooled.items():
        t = result['pooled'][k]
        compare(f'confirmatory/pooled/{k}/point', x['point'], t['point'])
        compare(f'confirmatory/pooled/{k}/interval', x['interval'], t['interval'])
        same(f'confirmatory/pooled/{k}/draws', (x['draws_used'], x['draws']), (t['draws_used'], t['draws']))
    # readings, as worded in the design text (section 5)
    side = lambda s: 'established' if s['interval'][1] < 0 else 'opposite' if s['interval'][0] > 0 else 'not established'
    tau_s, diff_s = pooled['tau'], pooled['tau_minus_placebo']
    r1 = ('established' if tau_s['point'] < 0 and diff_s['point'] < 0 and tau_s['interval'][1] < 0 and diff_s['interval'][1] < 0
          else 'opposite' if tau_s['interval'][0] > 0 else 'not established')
    direction = side(pooled['sib_minus_far'])
    r2 = direction if r1 == 'established' else 'undetermined'
    not_negative = int((~(M(tq) < 0)).sum())
    far_margin = float(design['readings']['far_margin'])
    if r1 != 'established':
        r3, why = 'undetermined', 'R1 not established'
    elif not_negative:
        r3, why = 'undetermined', 'weak denominator'
    else:
        lo, hi = pooled['lambda_far']['interval']
        r3 = 'equivalent' if -far_margin <= lo and hi <= far_margin else 'not equivalent' if hi < -far_margin or lo > far_margin else 'undetermined'
        why = None if r3 != 'undetermined' else 'interval of lambda_far across the margin'
    readings = dict(R1_exposure=r1, R2_siblings=r2, R3_far_units=r3)
    same('confirmatory/readings', readings, result['readings'])
    same('confirmatory/R2', (direction, None if r1 == 'established' else 'R1 not established'), (result['R2']['direction_of_the_difference'], result['R2']['reason']))
    theirs_why = result['R3']['reason']
    same('confirmatory/R3', (why, not_negative, pooled['lambda_far']['draws_used'], int(bs['draws'])),
         ('weak denominator' if theirs_why and theirs_why.startswith('weak denominator') else theirs_why, result['R3']['tau_draws_not_negative'],
          result['R3']['lambda_far_draws_used'], result['R3']['draws']))
    m, nv = np.array(cm), np.array(nm)
    c_margin, c_min = float(design['readings']['competence_margin']), int(design['readings']['competence_min_worlds'])
    within = int((m <= (1 + c_margin) * nv).sum())
    competent = bool(m.mean() < nv.mean() and within >= c_min)
    ct = result['competence']
    compare('confirmatory/competence/means', [m.mean(), nv.mean()], [ct['model_mean'], ct['naive_mean']])
    same('confirmatory/competence/counts', (int((m < nv).sum()), within, c_margin, len(m), competent),
         (ct['worlds_better'], ct['worlds_within_margin'], ct['margin'], ct['worlds'], ct['competent']))
    same('confirmatory/interpretable', (competent, None if competent else 'note'), (result['interpretable'], None if result['note'] is None else 'note'))
    sens = dict(tau=sign_flip(tq), tau_minus_placebo=sign_flip(tq - tp), sib_minus_far=sign_flip(sq - fq))
    for k, x in sens.items():
        compare(f'confirmatory/sensitivity/{k}', x, result['sensitivity'][k], tol=1e-15)
    for k in ('sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far'):
        compare(f'confirmatory/post/{k}/Q', col(Q, k).mean(), result['post_periods'][k]['Q'])
        compare(f'confirmatory/post/{k}/placebo', col(P, k).mean(), result['post_periods'][k]['placebo'])
    for family, path in MAIN_GRID.items():
        rows_ = [x for x in csv.DictReader(open(path, newline='', encoding='utf-8')) if x['policy'] == 'Q' and x['control'] == 'C' and x['scope'] == 'overall'
                 and x['metric'] == 'scaled_mae' and x['world'] in names]
        assert sorted(x['world'] for x in rows_) == sorted(names), family
        mm = {k: float(np.mean([float(x[k]) for x in rows_])) for k in ('tau', 'sigma_sib', 'sigma_far', 'sigma_X')}
        mine = dict(**mm, lambda_sib=mm['sigma_sib'] / mm['tau'], lambda_far=mm['sigma_far'] / mm['tau'], one_minus_lambda_X=1 - mm['sigma_X'] / mm['tau'])
        t = result['continued_training'][family]
        same(f'confirmatory/continued_training/{family}/source', (str(path.relative_to(ROOT)), sha(path)), (t['source'], t['sha256']))
        for k, x in mine.items():
            compare(f'confirmatory/continued_training/{family}/{k}', x, t[k])
    return dict(readings=readings, competence=dict(model_mean=float(m.mean()), naive_mean=float(nv.mean()), worlds_within_margin=within, competent=competent),
                pooled={k: pooled[k] for k in ('tau', 'tau_minus_placebo', 'sib_minus_far', 'sib_minus_far_minus_placebo', 'lambda_sib', 'lambda_far', 'sigma_sib', 'sigma_far')},
                sensitivity=sens, worlds_with_tau_below_0=int((tq < 0).sum()), worlds_with_sib_minus_far_below_0=int((sq - fq < 0).sum()))


def exploratory(explo):
    x = read(EXPLORATORY)
    out = {}
    for r, per in explo.items():
        level = x['levels'][str(r)]
        for name, recs in per.items():
            for arm in ('Q', 'placebo'):
                for k in KEYS:
                    compare(f'exploratory/r{r}/{name}/{arm}/{k}', recs[arm][k], level['per_world'][name][arm][k])
            same(f'exploratory/r{r}/{name}/units', recs['Q']['n'], (level['per_world'][name]['units']['exposed'], level['per_world'][name]['units']['siblings'],
                                                               level['per_world'][name]['units']['far']))
        two = {arm: means([per[n][arm] for n in per]) for arm in ('Q', 'placebo')}
        for arm in ('Q', 'placebo'):
            for k, v in two[arm].items():
                compare(f'exploratory/r{r}/two_worlds/{arm}/{k}', v, level['two_worlds'][arm][k])
        compare(f'exploratory/r{r}/two_worlds/sib_minus_far_minus_placebo', two['Q']['sib_minus_far'] - two['placebo']['sib_minus_far'],
                level['two_worlds']['sib_minus_far_minus_placebo'])
        out[str(r)] = dict(tau=two['Q']['tau'], sib_minus_far=two['Q']['sib_minus_far'], placebo_sib_minus_far=two['placebo']['sib_minus_far'],
                           lambda_sib=two['Q']['lambda_sib'])
    return out


def main(argv):
    dry = '--dry-run' in argv
    assert dry or not OUT.exists(), OUT.name + ' exists'
    design, design_sha = read(DESIGN), sha(DESIGN)
    assert design['status'] == 'frozen_before_any_formal_session' and read(FREEZE)['design']['sha256'] == design_sha
    pack_meta = read(PACK / 'manifest.json')
    assert sha(PACK / 'worlds_v01.npz') == pack_meta['worlds_sha256'] == design['worlds']['pack_sha256']
    with np.load(PACK / 'worlds_v01.npz', allow_pickle=False) as z:
        pack = {k: z[k] for k in z.files}
    names = list(design['worlds']['pilot']) + list(design['worlds']['confirmatory'])
    worlds = {n: world(n, pack_meta['worlds'], pack) for n in names}
    choice = read(CHOICE)
    explo, pilot_out = pilot(design, design_sha, worlds, choice)
    conf_out = confirmatory(design, design_sha, worlds, choice)
    explo_out = exploratory(explo)
    worst = sorted(CHECKS, key=lambda c: -c[1])[:5]
    failed = [c for c in CHECKS if not c[2]]
    groups = {}
    for label, _, _ in CHECKS:
        g = label.split('/')[0]
        groups[g] = groups.get(g, 0) + 1
    compared = [E / 'pilot' / f'PILOT_r{r}.json' for r in design['pilot']['repeats']] + [CHOICE, RESULT, EXPLORATORY] + list(MAIN_GRID.values())
    out = dict(record='independent recomputation of the from-scratch pretraining control (pilot decisions, choice, confirmatory result, exploratory results '
                      'of the pilot worlds); not frozen, not part of the registered analysis',
               script_sha256=sha(__file__), tolerance=TOL, values_compared=len(CHECKS), values_by_part=groups, values_outside_tolerance=len(failed),
               largest_differences=[dict(value=c[0], abs_difference=c[1]) for c in worst], outside_tolerance=[dict(value=c[0], abs_difference=c[1]) for c in failed],
               all_agree=not failed,
               inputs=dict(worlds=len(worlds), world_files_checked=INPUTS['world_files'], forecast_files_checked=INPUTS['forecast_files'],
                           evaluation_and_masks='read from the main-grid world files; SHA-256 equal to the pins of the world metadata and of the world pack manifest',
                           scale_rebuilt_from_pre_context_max_relative_difference=max(w['scale_rebuilt_max_relative'] for w in worlds.values()),
                           world_pack_equal_to_world_files=True),
               compared_with={str(p.relative_to(ROOT)): sha(p) for p in compared},
               recomputed=dict(pilot=pilot_out, confirmatory=conf_out, exploratory=explo_out),
               environment=dict(python=sys.version.split()[0], numpy=np.__version__),
               created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    print('values compared', len(CHECKS), groups, '| outside tolerance', len(failed), '| largest', [(c[0], c[1]) for c in worst[:3]])
    for c in failed[:20]:
        print('OUTSIDE', c)
    if not dry:
        OUT.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
        print('written', OUT.relative_to(ROOT), sha(OUT))


if __name__ == '__main__':
    main(sys.argv[1:])
