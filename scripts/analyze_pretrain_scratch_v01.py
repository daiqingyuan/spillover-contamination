"""Stage records and analysis of the from-scratch pretraining control. Reads verified run copies only; every forecast file is
compared with the SHA-256 that the session verification recorded before it is used.

  pilot R        from the verified pilot session with R repeats: the conditions of the pilot rule; the sessions are read in
                 ascending order of R, a later one only after the earlier one failed and only when its session started after that
                 decision was written; the first R that passes is recorded as the choice for the confirmatory run
  confirmatory   from the three verified confirmatory sessions, once: per-world records of the frozen main-grid scorer (F = C)
                 for Q and for the placebo C2, the readings R1 to R3, the competence check, the sensitivity analysis and the
                 secondary quantities
Usage: python3 scripts/analyze_pretrain_scratch_v01.py pilot R | confirmatory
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
import pretrain_scratch_v01 as S
import run_pretrain_scratch_v01 as R

ROOT = D.ROOT
EVIDENCE = ROOT / 'evidence/pretrain_scratch_v01'
MAIN_GRID = {f: ROOT / f'evidence/tpami_main_wiki_v01/{f}/RECORDS.csv' for f in ('chronos2', 'timesfm25', 'moirai2', 'tirex')}
SOURCES = ('analyze_pretrain_scratch_v01.py', 'pretrain_scratch_data_v01.py', 'pretrain_scratch_v01.py', 'score_tpami_wiki_v01.py', 'real_exposure_scoring_v01.py', 'tpami_policies_v01.py')
VERIFIER = 'scripts/verify_pretrain_scratch_session_v01.py'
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


def verified(session, stage, evidence=EVIDENCE, verifier_sha=None):
    path = Path(evidence) / 'sessions' / f'{session}_verification.json'
    require(path.exists(), 'No verification record of session ' + session)
    v = read(path)
    require(v['status'] == 'passed_session_export_verification' and v['session'] == session and v.get('evidence') is True, 'Not a verified evidence session: ' + session)
    require(v.get('stage') == stage and v.get('design_sha256') == R.DESIGN_SHA, 'The verification record is of another stage or design: ' + session)
    require(verifier_sha is None or v.get('verifier_sha256') == verifier_sha, 'The session was verified by another verifier: ' + session)
    run = Path(v['run_copy'])
    return v, (run if run.is_absolute() else ROOT / run), hashlib.sha256(path.read_bytes()).hexdigest()


def world_losses(run, world, repeats, v, pack=None):
    """Unit losses [3, 64] of the arms and of the seasonal-naive forecast, and the mask, for one world of a run copy. Every
    forecast file must have the SHA-256 that the session verification `v` recorded."""
    w = D.load_pack(pack or R.PACK, world)
    out = {}
    for arm in S.ARMS:
        job = f'{world}_{arm}_r{repeats}'
        path = Path(run) / 'out/jobs' / job / 'forecasts.npy'
        require(D.file_sha(path) == v['training_jobs'][job]['forecasts_sha256'], 'Forecasts differ from the verified session: ' + job)
        out[arm] = D.unit_losses(np.load(path, allow_pickle=False), w)
    out['naive'] = D.unit_losses(np.stack([S.seasonal_naive(w['contexts'][t]) for t in range(3)]), w)
    out['mask'] = w['mask']
    return out


def pilot_result(d, repeats, evidence=EVIDENCE, pack=None, verifier_sha=None):
    order = list(d['pilot']['repeats'])
    require(repeats in order, 'Not a number of repeats of the pilot')
    v, run, vsha = verified(f'pilot_r{repeats}', 'pilot', evidence, verifier_sha)
    started = datetime.datetime.fromisoformat(read(run / 'evidence/run.json')['started_utc'])
    for earlier in order[:order.index(repeats)]:
        prev = Path(evidence) / 'pilot' / f'PILOT_r{earlier}.json'
        require(prev.exists() and read(prev)['rule']['passes'] is False, f'The pilot with {earlier} repeats comes first and must have failed')
        require(started > datetime.datetime.fromisoformat(read(prev)['created_utc']), f'The session started before the pilot with {earlier} repeats was decided')
    worlds = {w: world_losses(run, w, repeats, v, pack) for w in d['worlds']['pilot']}
    rule = D.pilot_choice([dict(mask=x['mask'], C=x['C'][0], Q=x['Q'][0], C2=x['C2'][0], naive=x['naive'][0]) for x in worlds.values()],
                          draws=d['pilot']['bootstrap']['draws'], key=tuple(d['pilot']['bootstrap']['key']))
    per_world = {w: dict(control_mean=float(x['C'][0].mean()), naive_mean=float(x['naive'][0].mean()), control_median=float(np.median(x['C'][0])),
                         naive_median=float(np.median(x['naive'][0])), units_better=int((x['C'][0] < x['naive'][0]).sum()),
                         exposure_effect=float((x['Q'][0] - x['C'][0])[x['mask'] == 1].mean()), placebo_effect=float((x['C2'][0] - x['C'][0])[x['mask'] == 1].mean()))
                 for w, x in worlds.items()}
    return dict(record_id=f'pretrain_scratch_pilot_r{repeats}', design_sha256=R.DESIGN_SHA, repeats=repeats, size=d['sessions'][f'pilot_r{repeats}']['size'], rule=rule,
                per_world=per_world, looked_at='exposed units and the control model only', run_id=v['run_id'], session_started_utc=started.isoformat(),
                verification_sha256=vsha, sources=sources(), created_utc=now())


def main_grid_reference(worlds):
    """Pooled Q quantities of the continued-training main grid (its four model families) on the same worlds, for the side-by-side table."""
    out = {}
    for family, path in MAIN_GRID.items():
        rows = [r for r in csv.DictReader(open(path)) if r['policy'] == 'Q' and r['control'] == 'C' and r['scope'] == 'overall' and r['metric'] == 'scaled_mae' and r['world'] in worlds]
        require(sorted(r['world'] for r in rows) == sorted(worlds), 'Main-grid records of the worlds are incomplete: ' + family)
        m = {k: float(np.mean([float(r[k]) for r in rows])) for k in ('tau', 'sigma_sib', 'sigma_far', 'sigma_X')}
        out[family] = dict(source=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **m, lambda_sib=m['sigma_sib'] / m['tau'],
                           lambda_far=m['sigma_far'] / m['tau'], one_minus_lambda_X=1 - m['sigma_X'] / m['tau'])
    return out


def confirmatory_result(d, choice, evidence=EVIDENCE, pack=None, reference=True, verifier_sha=None):
    import score_tpami_wiki_v01 as G
    repeats = choice['repeats']
    session_of = {w: s for s, spec in d['sessions'].items() if spec['kind'] == 'confirmatory' for w in spec['worlds']}
    require(sorted(session_of) == sorted(d['worlds']['confirmatory']), 'The confirmatory sessions do not cover the confirmatory worlds')
    runs = {s: verified(s, 'confirmatory', evidence, verifier_sha) for s in sorted(set(session_of.values()))}
    q, placebo, table, comp_model, comp_naive = [], [], {}, [], []
    for w in d['worlds']['confirmatory']:
        x = world_losses(runs[session_of[w]][1], w, repeats, runs[session_of[w]][0], pack)
        number = int(w.split('_')[1])
        rq = G.record(dict(Q=x['Q'], C=x['C'], F=x['C']), 'Q', 'C', x['mask'], number)
        rp = G.record(dict(Q=x['C2'], C=x['C'], F=x['C']), 'Q', 'C', x['mask'], number)
        require(max(rq['max_identity_residual'], rp['max_identity_residual']) < 1e-9, 'Identity residual of the scorer: ' + w)
        q.append(rq)
        placebo.append(rp)
        comp_model.append(float(x['C'][0].mean()))
        comp_naive.append(float(x['naive'][0].mean()))
        keys = ('tau', 'sigma_sib', 'sigma_far', 'sigma_X', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far')
        table[w] = dict(Q={k: rq[k] for k in keys}, placebo={k: rp[k] for k in keys}, control_mean=comp_model[-1], naive_mean=comp_naive[-1],
                        control_median=float(np.median(x['C'][0])), naive_median=float(np.median(x['naive'][0])), units_better=int((x['C'][0] < x['naive'][0]).sum()))
    read_out = S.readings(q, placebo)
    competence = S.competence(comp_model, comp_naive, min_worlds=d['readings']['competence_min_worlds'], margin=d['readings']['competence_margin'])
    pooled = lambda recs, k: float(np.mean([r[k] for r in recs]))
    post = {k: dict(Q=pooled(q, k), placebo=pooled(placebo, k)) for k in ('sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far')}
    return dict(record_id='pretrain_scratch_result_v01', design_sha256=R.DESIGN_SHA, repeats=repeats, size=choice['size'], worlds=list(d['worlds']['confirmatory']),
                readings=read_out['readings'], R2=read_out['R2'], R3=read_out['R3'], competence=competence, interpretable=competence['competent'],
                sensitivity=read_out['sensitivity'],
                note=None if competence['competent'] else 'the control models do not pass the competence check against the seasonal-naive forecast; R1 to R3 are reported and not interpreted',
                pooled={k: v for k, v in read_out.items() if k not in ('readings', 'R2', 'R3', 'sensitivity')}, post_periods=post, per_world=table,
                continued_training=main_grid_reference(list(d['worlds']['confirmatory'])) if reference else None,
                sessions={s: dict(run_id=v[0]['run_id'], verification_sha256=v[2]) for s, v in runs.items()}, sources=sources(), created_utc=now())


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    d = R.design()                                                             # refuses a design that differs from the frozen one
    require(R.frozen(d), 'The design is not frozen')
    verifier_sha = R.require_frozen_files()['scripts'][VERIFIER]
    if argv[:1] == ['pilot'] and len(argv) == 2:
        repeats = int(argv[1])
        res = pilot_result(d, repeats, verifier_sha=verifier_sha)
        digest = dump(EVIDENCE / 'pilot' / f'PILOT_r{repeats}.json', res)
        if res['rule']['passes']:
            dump(R.CHOICE_RECORD, dict(record_id='pretrain_scratch_pilot_choice_v01', design_sha256=R.DESIGN_SHA, repeats=repeats, size=res['size'],
                                       pilot_result_sha256=digest, created_utc=now()))
        elif repeats == d['pilot']['repeats'][-1]:
            dump(EVIDENCE / 'pilot' / 'PILOT_OUTCOME.json', dict(choice=None, next='the fallback size of the design, by its own addendum; without it the study stops and reports the pilot',
                                                                 created_utc=now()))
        print(json.dumps(dict(repeats=repeats, passes=res['rule']['passes'], conditions=res['rule']['conditions'])))
    elif argv[:1] == ['confirmatory']:
        choice = read(R.CHOICE_RECORD)
        require(choice['design_sha256'] == R.DESIGN_SHA, 'The pilot choice belongs to another design')
        res = confirmatory_result(d, choice, verifier_sha=verifier_sha)
        dump(EVIDENCE / 'analysis' / 'RESULT.json', res)
        print(json.dumps(dict(readings=res['readings'], interpretable=res['interpretable'])))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
