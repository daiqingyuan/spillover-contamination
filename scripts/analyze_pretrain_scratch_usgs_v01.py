"""Stage records and analysis of the control pretrained from scratch in the streamflow domain (E8). Reads verified run copies
only; every forecast file is compared with the SHA-256 that the session verification recorded before it is used.

  pilot          from the verified pilot session: the conditions of the pilot rule (pretrain_scratch_usgs_v01.pilot_rule). Writes
                 the result and the decision record that the confirmatory stage needs (passes: true or false).
  confirmatory   from the five verified confirmatory sessions, once, and only after a pilot that passed and sessions that
                 started after its decision: per-world records of the frozen scorer (F = C) for Q and for the placebo C2,
                 the readings R1 to R3 by the exact sign-flip test, the competence check and the descriptive results of the
                 design (per world, by similarity stratum, far units by distance, flagged target days masked, post periods,
                 continued training under the same-date control on the same worlds).
  pilot_worlds   exploratory, only after the confirmatory result is written: the quantities of the sibling and far units in
                 the two pilot worlds (two worlds give no test).
Usage: python3 scripts/analyze_pretrain_scratch_usgs_v01.py pilot | confirmatory | pilot_worlds
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_usgs_v01 as U
import pretrain_scratch_v01 as S
import run_pretrain_scratch_usgs_v01 as R

ROOT = D.ROOT
EVIDENCE = ROOT / 'evidence/pretrain_scratch_usgs_v01'
SOURCES = ('analyze_pretrain_scratch_usgs_v01.py', 'pretrain_scratch_usgs_v01.py', 'pretrain_scratch_data_v01.py', 'pretrain_scratch_v01.py', 'score_tpami_wiki_v01.py',
           'real_exposure_scoring_v01.py', 'tpami_policies_v01.py', 'analyze_tpami_domain_v01.py')
VERIFIER = 'scripts/verify_pretrain_scratch_usgs_session_v01.py'
PILOT_SESSION = 'usgs_pilot'
KEYS = ('tau', 'sigma_sib', 'sigma_far', 'sigma_X', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far')
require = S.require
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, value):
    path = Path(path)
    require(not path.exists(), 'Exists already: ' + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + '\n', encoding='utf-8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    return {n: D.file_sha(ROOT / 'scripts' / n) for n in SOURCES}


def repeats_of(d):
    return int(d['test_scale']['repeats']) if R.TEST else int(d['exposure']['repeats'])


def verified(session, stage, evidence=EVIDENCE, verifier_sha=None):
    path = Path(evidence) / 'sessions' / f'{session}_verification.json'
    require(path.exists(), 'No verification record of session ' + session)
    v = read(path)
    require(v['status'] == 'passed_session_export_verification' and v['session'] == session and v.get('evidence') is True, 'Not a verified evidence session: ' + session)
    require(v.get('stage') == stage and v.get('design_sha256') == R.DESIGN_SHA, 'The verification record is of another stage or design: ' + session)
    require(verifier_sha is None or v.get('verifier_sha256') == verifier_sha, 'The session was verified by another verifier: ' + session)
    run = Path(v['run_copy'])
    return v, (run if run.is_absolute() else ROOT / run), hashlib.sha256(path.read_bytes()).hexdigest()


def started(run):
    return datetime.datetime.fromisoformat(read(Path(run) / 'evidence/run.json')['started_utc'])


def world_losses(run, world, repeats, v, pack=None):
    """Unit losses [3, 64] of the arms, of the seasonal-naive and of the last-value forecast, the losses with the flagged target
    days masked (the function of the registered analysis of the station domains) and the arrays of the world, for one world
    of a run copy. Every forecast file must have the SHA-256 that the session verification `v` recorded."""
    import analyze_tpami_domain_v01 as DA
    w = U.load_pack(pack or R.PACK, world)
    out = dict(mask=w['mask'], km=w['km_to_exposed'], keep=~w['flags'].all(axis=2), pack=w)
    for arm in S.ARMS:
        job = f'{world}_{arm}_r{repeats}'
        path = Path(run) / 'out/jobs' / job / 'forecasts.npy'
        require(D.file_sha(path) == v['training_jobs'][job]['forecasts_sha256'], 'Forecasts differ from the verified session: ' + job)
        f = np.load(path, allow_pickle=False)
        out[arm] = D.unit_losses(f, w)
        out[arm + '_masked'] = DA.flag_masked_loss(f, dict(targets=w['targets'], flags=w['flags'], scale7=w['scale']))
    out['seasonal'] = D.unit_losses(np.stack([S.seasonal_naive(w['contexts'][t]) for t in range(3)]), w)
    out['last'] = D.unit_losses(np.stack([U.last_value(w['contexts'][t]) for t in range(3)]), w)
    return out


def public_losses(d, world, w):
    """Pre-period unit losses [64] of the base forecasts of the public models on a pilot world, from the files pinned by the design."""
    out = {}
    for family, files in d['pilot']['public_models']['forecasts'].items():
        path = ROOT / files[world]['path']
        require(D.file_sha(path) == files[world]['sha256'], f'A base forecast of a public model differs from the design: {family} {world}')
        with np.load(path, allow_pickle=False) as z:
            out[family] = D.unit_losses(z['median'].astype(np.float64), w)[0]
    return out


def pilot_result(d, evidence=EVIDENCE, pack=None, verifier_sha=None):
    v, run, vsha = verified(PILOT_SESSION, 'pilot', evidence, verifier_sha)
    repeats = repeats_of(d)
    worlds = {w: world_losses(run, w, repeats, v, pack) for w in d['worlds']['pilot']}
    rule = U.pilot_rule([dict(mask=x['mask'], C=x['C'][0], Q=x['Q'][0], C2=x['C2'][0], seasonal=x['seasonal'][0], last=x['last'][0], public=public_losses(d, w, x['pack']))
                         for w, x in worlds.items()], draws=d['pilot']['bootstrap']['draws'], key=tuple(d['pilot']['bootstrap']['key']))
    per_world = {w: dict(control_mean=float(x['C'][0].mean()), seasonal_naive_mean=float(x['seasonal'][0].mean()), last_value_mean=float(x['last'][0].mean()),
                         control_median=float(np.median(x['C'][0])), seasonal_naive_median=float(np.median(x['seasonal'][0])), last_value_median=float(np.median(x['last'][0])),
                         units_better_than_seasonal_naive=int((x['C'][0] < x['seasonal'][0]).sum()), units_better_than_last_value=int((x['C'][0] < x['last'][0]).sum()),
                         exposure_effect=float((x['Q'][0] - x['C'][0])[x['mask'] == 1].mean()), placebo_effect=float((x['C2'][0] - x['C'][0])[x['mask'] == 1].mean()))
                 for w, x in worlds.items()}
    return dict(record_id='pretrain_scratch_usgs_pilot', design_sha256=R.DESIGN_SHA, repeats=repeats, rule=rule, passes=rule['passes'], per_world=per_world,
                looked_at='exposed units and the control model only', run_id=v['run_id'], session_started_utc=started(run).isoformat(), verification_sha256=vsha,
                sources=sources(), created_utc=now())


def reference(d, worlds):
    """Pooled Q_sd quantities of continued training under the same-date control (the four public models) on the same worlds."""
    out = {}
    for family, pin in d['readings']['continued_training_reference'].items():
        path = ROOT / pin['path']
        require(D.file_sha(path) == pin['sha256'], 'A record of continued training differs from the design: ' + family)
        rows = [r for r in csv.DictReader(open(path)) if r['policy'] == 'Q_sd' and r['control'] == 'C_sd' and r['scope'] == 'overall' and r['metric'] == 'scaled_mae' and r['world'] in worlds]
        require(sorted(r['world'] for r in rows) == sorted(worlds), 'Records of the same-date control are incomplete: ' + family)
        m = {k: float(np.mean([float(r[k]) for r in rows])) for k in ('tau', 'sigma_sib', 'sigma_far', 'sigma_X')}
        out[family] = dict(source=pin['path'], **m, lambda_sib=m['sigma_sib'] / m['tau'], lambda_far=m['sigma_far'] / m['tau'],
                           sib_minus_far_over_tau=(m['sigma_sib'] - m['sigma_far']) / m['tau'], one_minus_lambda_X=1 - m['sigma_X'] / m['tau'])
    return out


def by_stratum(losses, G):
    """Per similarity stratum: means over worlds of tau, sigma_sib and sigma_far of Q and of the placebo, and the worlds below 0."""
    out = {}
    for k in range(4):
        rows = {name: [G.record(dict(Q=x[arm], C=x['C'], F=x['C']), 'Q', 'C', x['mask'], 0, scope=f'stratum_{k}') for x in losses] for name, arm in (('Q', 'Q'), ('placebo', 'C2'))}
        out[f'stratum_{k}'] = {name: {key: dict(mean=float(np.mean([r[key] for r in recs])), worlds_below_0=int(sum(r[key] < 0 for r in recs)))
                                      for key in ('tau', 'sigma_sib', 'sigma_far')} for name, recs in rows.items()}
        for name, recs in rows.items():
            diff = [r['sigma_sib'] - r['sigma_far'] for r in recs]
            out[f'stratum_{k}'][name]['sib_minus_far'] = dict(mean=float(np.mean(diff)), worlds_below_0=int(sum(x < 0 for x in diff)))
    return out


def by_distance(losses, tau, tau_placebo):
    """Far units of all worlds by distance to the nearest exposed station other than the sibling: number of units, mean of
    loss(arm) - loss(C) over them (pre period, every unit weighted equally) and that mean over the pooled tau."""
    twin = np.arange(64) ^ 1
    bins = {b: dict(Q=[], placebo=[]) for b in U.DISTANCE_BINS}
    for x in losses:
        far = (x['mask'] == 0) & (x['mask'][twin] == 0)
        for u in np.flatnonzero(far):
            b = U.DISTANCE_BINS[U.distance_bin(float(x['km'][u]))]
            bins[b]['Q'].append(float(x['Q'][0][u] - x['C'][0][u]))
            bins[b]['placebo'].append(float(x['C2'][0][u] - x['C'][0][u]))
    mean = lambda v: float(np.mean(v)) if v else None
    return {b: dict(n_far=len(v['Q']), sigma_far=mean(v['Q']), sigma_far_over_tau=None if not v['Q'] or tau == 0 else mean(v['Q']) / tau,
                    placebo_sigma_far=mean(v['placebo']), placebo_sigma_far_over_tau=None if not v['placebo'] or tau_placebo == 0 else mean(v['placebo']) / tau_placebo)
            for b, v in bins.items()}


def flag_masked(losses):
    """The pooled quantities with the flagged target days masked: records of the registered analysis of the station domains
    over the units that keep a loss (record_subset); a world where a quantity is undefined leaves the mean of that quantity."""
    import analyze_tpami_domain_v01 as DA
    out = {}
    for name, arm in (('Q', 'Q'), ('placebo', 'C2')):
        recs = [DA.record_subset(dict(Q=x[arm + '_masked'], C=x['C_masked'], F=x['C_masked']), 'Q', 'C', x['mask'], 0, 'overall', x['keep']) for x in losses]
        out[name] = {}
        for key in ('tau', 'sigma_sib', 'sigma_far'):
            vals = [r[key] for r in recs if r[key] is not None]
            out[name][key] = dict(mean=float(np.mean(vals)) if vals else None, worlds=len(vals), worlds_below_0=int(sum(v < 0 for v in vals)))
        diff = [r['sigma_sib'] - r['sigma_far'] for r in recs if r['sigma_sib'] is not None and r['sigma_far'] is not None]
        out[name]['sib_minus_far'] = dict(mean=float(np.mean(diff)) if diff else None, worlds=len(diff), worlds_below_0=int(sum(v < 0 for v in diff)),
                                          sign_flip=U.sign_flip(diff) if len(diff) >= 2 else None)
    out['unit_periods_without_loss'] = int(sum((~x['keep']).sum() for x in losses))
    return out


def records_of(losses, G):
    q = [G.record(dict(Q=x['Q'], C=x['C'], F=x['C']), 'Q', 'C', x['mask'], 0) for x in losses]
    placebo = [G.record(dict(Q=x['C2'], C=x['C'], F=x['C']), 'Q', 'C', x['mask'], 0) for x in losses]
    require(max(r['max_identity_residual'] for r in q + placebo) < 1e-9, 'Identity residual of the scorer')
    return q, placebo


def confirmatory_result(d, decision, evidence=EVIDENCE, pack=None, with_reference=True, verifier_sha=None):
    import score_tpami_wiki_v01 as G
    require(decision.get('design_sha256') == R.DESIGN_SHA and decision.get('passes') is True, 'The pilot did not pass or its decision belongs to another design')
    repeats, names = repeats_of(d), list(d['worlds']['confirmatory'])
    session_of = {w: s for s, spec in d['sessions'].items() if spec['kind'] == 'confirmatory' for w in spec['worlds']}
    require(sorted(session_of) == sorted(names), 'The confirmatory sessions do not cover the confirmatory worlds')
    runs = {s: verified(s, 'confirmatory', evidence, verifier_sha) for s in sorted(set(session_of.values()))}
    decided = datetime.datetime.fromisoformat(decision['created_utc'])
    require(all(started(v[1]) > decided for v in runs.values()), 'A confirmatory session started before the pilot was decided')
    losses = [world_losses(runs[session_of[w]][1], w, repeats, runs[session_of[w]][0], pack) for w in names]
    q, placebo = records_of(losses, G)
    read_out = U.readings(q, placebo, alpha=d['readings']['level'], margin=d['readings']['far_margin'])
    control, seasonal, last = ([float(x[k][0].mean()) for x in losses] for k in ('C', 'seasonal', 'last'))
    competence = U.competence(control, seasonal, last, margin=d['readings']['competence_margin'], share=d['readings']['competence_share'])
    require(competence['worlds_needed'] == d['readings']['competence_min_worlds'] or len(names) != len(U.CONFIRMATORY_WORLDS), 'The competence threshold differs from the design')
    table = {w: dict(Q={k: rq[k] for k in KEYS}, placebo={k: rp[k] for k in KEYS}, control_mean=c, seasonal_naive_mean=s, last_value_mean=l,
                     control_median=float(np.median(x['C'][0])), units_better_than_seasonal_naive=int((x['C'][0] < x['seasonal'][0]).sum()),
                     units_better_than_last_value=int((x['C'][0] < x['last'][0]).sum()))
             for w, x, rq, rp, c, s, l in zip(names, losses, q, placebo, control, seasonal, last)}
    pooled = lambda recs, k: float(np.mean([r[k] for r in recs]))
    post = {k: dict(Q=pooled(q, k), placebo=pooled(placebo, k)) for k in ('sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far')}
    return dict(record_id='pretrain_scratch_usgs_result_v01', design_sha256=R.DESIGN_SHA, repeats=repeats, worlds=names,
                readings=read_out['readings'], R2=read_out['R2'], R3=read_out['R3'], siblings_themselves_improved=read_out['siblings_themselves_improved'],
                competence=competence, interpretable=competence['competent'],
                note=None if competence['competent'] else 'the control models do not pass the competence check against the simple forecasts; R1 to R3 are reported and not interpreted',
                tests=read_out['tests'], level=read_out['level'], pooled=read_out['pooled'], intervals=read_out['intervals'], per_world=table,
                descriptive=dict(by_stratum=by_stratum(losses, G), far_units_by_distance=by_distance(losses, pooled(q, 'tau'), pooled(placebo, 'tau')),
                                 flagged_target_days_masked=flag_masked(losses), post_periods=post,
                                 continued_training_same_date=reference(d, names) if with_reference else None),
                pilot_decision_sha256=D.file_sha(R.PILOT_DECISION) if R.PILOT_DECISION.exists() else None,
                sessions={s: dict(run_id=v[0]['run_id'], verification_sha256=v[2], started_utc=started(v[1]).isoformat()) for s, v in runs.items()}, sources=sources(), created_utc=now())


def pilot_worlds_result(d, evidence=EVIDENCE, pack=None, verifier_sha=None):
    import score_tpami_wiki_v01 as G
    v, run, vsha = verified(PILOT_SESSION, 'pilot', evidence, verifier_sha)
    names = list(d['worlds']['pilot'])
    losses = [world_losses(run, w, repeats_of(d), v, pack) for w in names]
    q, placebo = records_of(losses, G)
    table = {w: dict(Q={k: rq[k] for k in KEYS}, placebo={k: rp[k] for k in KEYS}, sib_minus_far=rq['sigma_sib'] - rq['sigma_far'],
                     placebo_sib_minus_far=rp['sigma_sib'] - rp['sigma_far']) for w, rq, rp in zip(names, q, placebo)}
    mean = lambda recs, k: float(np.mean([r[k] for r in recs]))
    return dict(record_id='pretrain_scratch_usgs_pilot_worlds_v01', design_sha256=R.DESIGN_SHA, status='exploratory: two worlds, no test and no interval; not part of the readings',
                worlds=names, per_world=table, means=dict(Q={k: mean(q, k) for k in ('tau', 'sigma_sib', 'sigma_far')}, placebo={k: mean(placebo, k) for k in ('tau', 'sigma_sib', 'sigma_far')}),
                verification_sha256=vsha, sources=sources(), created_utc=now())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    d = R.design()                                                             # refuses a design that differs from the frozen one
    require(R.frozen(d) and not R.TEST, 'The design is not frozen, or test mode')
    verifier_sha = R.require_frozen_files()['scripts'][VERIFIER]
    if argv == ['pilot']:
        require(not R.PILOT_DECISION.exists(), 'The pilot is decided already')
        res = pilot_result(d, verifier_sha=verifier_sha)
        digest = dump(EVIDENCE / 'pilot' / 'PILOT.json', res)
        dump(R.PILOT_DECISION, dict(record_id='pretrain_scratch_usgs_pilot_decision_v01', design_sha256=R.DESIGN_SHA, repeats=res['repeats'], passes=res['passes'],
                                    conditions=res['rule']['conditions'], pilot_result_sha256=digest,
                                    next='the confirmatory sessions' if res['passes'] else 'the study stops and reports the pilot', created_utc=now()))
        print(json.dumps(dict(passes=res['passes'], conditions=res['rule']['conditions'])))
    elif argv == ['confirmatory']:
        res = confirmatory_result(d, read(R.PILOT_DECISION), verifier_sha=verifier_sha)
        dump(EVIDENCE / 'analysis' / 'RESULT.json', res)
        print(json.dumps(dict(readings=res['readings'], interpretable=res['interpretable'])))
    elif argv == ['pilot_worlds']:
        require((EVIDENCE / 'analysis' / 'RESULT.json').exists() or read(R.PILOT_DECISION).get('passes') is False, 'The exploratory record follows the confirmatory result (or a pilot that did not pass)')
        dump(EVIDENCE / 'exploratory' / 'PILOT_WORLDS.json', pilot_worlds_result(d, verifier_sha=verifier_sha))
        print('written')
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
