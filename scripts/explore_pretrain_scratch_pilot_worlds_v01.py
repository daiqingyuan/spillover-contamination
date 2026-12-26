"""Exploratory results of the from-scratch pretraining control in the two pilot worlds (design text v07, section 4, item 5):
the quantities of siblings and far units in world_01 and world_02, for each number of repeats of the pilot. They are not part
of the confirmatory readings and are computed only after the confirmatory analysis was written (its RESULT.json must exist).

For each pilot session (10, 100 and 1000 repeats) and pilot world, the frozen scorer (scripts/score_tpami_wiki_v01.record with
F = C; policy Q against C, and the placebo C2 against C with the mask of Q) gives tau, sigma_X, sigma_sib, sigma_far and the
post-period quantities. The unit losses come from the verified run copies through the loading of the frozen analysis
(analyze_pretrain_scratch_v01.world_losses: every forecast file is checked against the SHA-256 of its session verification).
tau of Q and of the placebo must equal the exposure and placebo effects of the pilot decision of the same session (Q exposes
four units in every stratum, so the stratum-weighted mean is the plain mean over the 16 exposed units).

Two-world summaries are means over the two worlds (ratios: ratios of the means). No interval is given: two worlds give no world
bootstrap, and resampling units within a world would leave out the randomness of training.

Usage: python3 scripts/explore_pretrain_scratch_pilot_worlds_v01.py [--dry-run]
       (writes evidence/pretrain_scratch_v01/exploratory/PILOT_WORLDS_v01.json once; --dry-run prints and writes nothing)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pretrain_scratch_v01 as A
import run_pretrain_scratch_v01 as R
import score_tpami_wiki_v01 as G

OUT = A.EVIDENCE / 'exploratory' / 'PILOT_WORLDS_v01.json'
RESULT = A.EVIDENCE / 'analysis' / 'RESULT.json'
KEYS = ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def two_worlds(records):
    m = {k: float(np.mean([r[k] for r in records])) for k in ('tau', 'sigma_X', 'sigma_sib', 'sigma_far')}
    return dict(**m, sib_minus_far=m['sigma_sib'] - m['sigma_far'], lambda_sib=m['sigma_sib'] / m['tau'], lambda_far=m['sigma_far'] / m['tau'],
                sib_minus_far_over_tau=(m['sigma_sib'] - m['sigma_far']) / m['tau'])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dry = '--dry-run' in argv
    A.require(dry or not OUT.exists(), 'Exists already: ' + OUT.name)
    A.require(RESULT.exists(), 'The confirmatory analysis is written first')
    d = R.design()                                                             # refuses a design that differs from the frozen one
    verifier_sha = R.require_frozen_files()['scripts'][A.VERIFIER]
    result = A.read(RESULT)
    levels = {}
    for r in d['pilot']['repeats']:
        v, run, vsha = A.verified(f'pilot_r{r}', 'pilot', verifier_sha=verifier_sha)
        decision = A.read(A.EVIDENCE / 'pilot' / f'PILOT_r{r}.json')
        A.require(decision['run_id'] == v['run_id'] and decision['verification_sha256'] == vsha, f'The decision on {r} repeats belongs to another session')
        per_world, q, p = {}, [], []
        for w in d['worlds']['pilot']:
            x = A.world_losses(run, w, r, v)
            number = int(w.split('_')[1])
            rq = G.record(dict(Q=x['Q'], C=x['C'], F=x['C']), 'Q', 'C', x['mask'], number)
            rp = G.record(dict(Q=x['C2'], C=x['C'], F=x['C']), 'Q', 'C', x['mask'], number)
            A.require(max(rq['max_identity_residual'], rp['max_identity_residual']) < 1e-9, 'Identity residual of the scorer: ' + w)
            pw = decision['per_world'][w]
            A.require(abs(rq['tau'] - pw['exposure_effect']) < 1e-12 and abs(rp['tau'] - pw['placebo_effect']) < 1e-12,
                      f'tau differs from the pilot decision: {w}, {r} repeats')
            per_world[w] = dict(Q={k: rq[k] for k in KEYS}, placebo={k: rp[k] for k in KEYS},
                                units=dict(exposed=rq['n_exposed'], siblings=rq['n_sib'], far=rq['n_far']))
            q.append(rq)
            p.append(rp)
        sq, sp = two_worlds(q), two_worlds(p)
        levels[str(r)] = dict(session=f'pilot_r{r}', run_id=v['run_id'], verification_sha256=vsha, pilot_passed=decision['rule']['passes'],
                              per_world=per_world, two_worlds=dict(Q=sq, placebo=sp, sib_minus_far_minus_placebo=sq['sib_minus_far'] - sp['sib_minus_far']))
    out = dict(record_id='pretrain_scratch_pilot_worlds_exploratory_v01', kind='exploratory; not part of the confirmatory readings', design_sha256=R.DESIGN_SHA,
               worlds=list(d['worlds']['pilot']), repeats=list(d['pilot']['repeats']),
               scorer='scripts/score_tpami_wiki_v01.record with F = C, as in the confirmatory analysis (scaled MAE, lag-7 scale, overall scope; policy loss minus control loss)',
               summaries='means over the two pilot worlds; ratios are ratios of the means; no interval',
               after_confirmatory_analysis=dict(record=str(RESULT.relative_to(A.ROOT)), sha256=sha(RESULT), created_utc=result['created_utc']),
               levels=levels, script_sha256=sha(__file__), sources=A.sources(), created_utc=A.now())
    if dry:
        print(json.dumps({r: dict(Q=x['two_worlds']['Q'], placebo_sib_minus_far=x['two_worlds']['placebo']['sib_minus_far']) for r, x in levels.items()}, indent=1))
        return
    digest = A.dump(OUT, out)
    print(json.dumps(dict(record=str(OUT.relative_to(A.ROOT)), sha256=digest, two_worlds={r: x['two_worlds'] for r, x in levels.items()}), indent=1))


if __name__ == '__main__':
    main()
