"""CPU rehearsal of the from-scratch pretraining control (draft): the whole chain at toy scale on real files.

A micro model (not the study's architecture) is trained for a few hundred steps on a reduced corpus (five small configurations
and the first synthetic file of the corpus plan) with the real material of main-grid worlds. It exercises corpus loading, the
plan, the three arms, the per-step batch records, forecasts, unit losses, the pilot rule, the frozen main-grid scorer and the
readings. Its numbers have no scientific meaning and are not results of the study.

Usage: python3 scripts/rehearse_pretrain_scratch_v01.py [seconds]
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_job_v01 as J
import pretrain_scratch_v01 as S

OUT = D.ROOT / 'evidence/pretrain_scratch_v01/rehearsal_cpu_v02'
MICRO = dict(S.TINY, d_model=32, d_ff=64, d_kv=8, num_layers=1, num_decoder_layers=1, num_heads=2)
CONFIGS = ('exchange_rate', 'monash_covid_deaths', 'monash_electricity_weekly', 'monash_fred_md', 'monash_tourism_monthly')
REPEATS, STEPS, BATCH, LR, WARMUP = 3, 300, 16, 1e-3, 20
PILOT, CONFIRM = D.PILOT_WORLDS, D.CONFIRMATORY_WORLDS[:3]


def rehearsal_plan():
    plan = json.loads(D.PLAN.read_text(encoding='utf-8'))
    plan['real'] = [r for r in plan['real'] if r['config'] in CONFIGS]
    plan['synthetic'] = dict(plan['synthetic'], files=plan['synthetic']['files'][:1])
    assert len(plan['real']) == len(CONFIGS)
    path = OUT / 'rehearsal_plan.json'
    path.write_text(json.dumps(plan, indent=1) + '\n', encoding='utf-8')
    return path


def main(seconds):
    deadline = time.monotonic() + seconds
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(w, a) for w in PILOT + CONFIRM for a in S.ARMS]
    todo = [(w, a) for w, a in jobs if not (OUT / f'{w}_{a}.npz').exists()]
    if todo:
        corpus = D.load_corpus(rehearsal_plan(), D.RAW)
        print('corpus', corpus['real'], corpus['synthetic'], corpus['digest'][:12])
        control = {}
        for w, a in todo:
            if time.monotonic() >= deadline:
                print('stopped before', w, a)
                return False
            world = D.world_material(w)
            if a != 'C' and w not in control:
                control[w] = np.load(OUT / f'{w}_C.npz')['digests']
            rec, arr = J.run_job(world, corpus, arm=a, repeats=REPEATS, steps=STEPS, batch=BATCH, arch=MICRO, lr=LR, warmup=WARMUP,
                                 control_digests=control.get(w))
            if a == 'C':
                control[w] = arr['digests']
            np.savez(OUT / f'{w}_{a}.npz', forecasts=arr['forecasts'], losses=arr['losses'], digests=arr['digests'], record=json.dumps(rec))
            print('job', w, a, round(rec['first_loss'], 3), '->', round(rec['mean_loss_last_tenth'], 3))
    import score_tpami_wiki_v01 as G
    per, records = {}, {}
    for w in PILOT + CONFIRM:
        world = D.world_material(w)
        loss = {a: D.unit_losses(np.load(OUT / f'{w}_{a}.npz')['forecasts'], world) for a in S.ARMS}
        naive = D.unit_losses(np.stack([S.seasonal_naive(world['contexts'][t]) for t in range(3)]), world)
        per[w] = dict(mask=world['mask'], C=loss['C'][0], Q=loss['Q'][0], C2=loss['C2'][0], naive=naive[0])
        number = int(w.split('_')[1])
        records[w] = dict(q=G.record(dict(Q=loss['Q'], C=loss['C'], F=loss['C']), 'Q', 'C', world['mask'], number),
                          placebo=G.record(dict(Q=loss['C2'], C=loss['C'], F=loss['C']), 'Q', 'C', world['mask'], number))
    pilot = D.pilot_choice([per[w] for w in PILOT])
    read = S.readings([records[w]['q'] for w in CONFIRM], [records[w]['placebo'] for w in CONFIRM])
    comp = S.competence([per[w]['C'].mean() for w in CONFIRM], [per[w]['naive'].mean() for w in CONFIRM], min_worlds=2)
    recs = {f'{w}_{a}': json.loads(str(np.load(OUT / f'{w}_{a}.npz')['record'])) for w, a in jobs}
    checks = dict(arms_share_initial_state=all(len({recs[f'{w}_{a}']['initial_state_sha256'] for a in S.ARMS}) == 1 for w in PILOT + CONFIRM),
                  arms_end_in_different_states=all(len({recs[f'{w}_{a}']['final_state_sha256'] for a in S.ARMS}) == 3 for w in PILOT + CONFIRM),
                  treated_arms_differ_only_at_exposed_steps=all(recs[f'{w}_{a}']['equal_to_control_outside_exposed_steps']
                                                                 and recs[f'{w}_{a}']['steps_differing_from_control'] == recs[f'{w}_{a}']['exposed_steps']
                                                                 for w in PILOT + CONFIRM for a in ('Q', 'C2')),
                  identity_residuals_small=max(records[w][k]['max_identity_residual'] for w in CONFIRM for k in ('q', 'placebo')) < 1e-9)
    result = dict(note='CPU rehearsal with a micro model and a reduced corpus; no scientific meaning', scale=dict(repeats=REPEATS, steps=STEPS, batch=BATCH, arch=MICRO),
                  jobs=len(jobs), checks=checks, pilot_rule=pilot, readings=read['readings'], R3=read['R3'], competence=comp,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT / 'RESULT.json').write_text(json.dumps(result, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n', encoding='utf-8')
    print(json.dumps(dict(checks=checks, pilot_conditions=pilot['conditions'], readings=read['readings'], competent=comp['competent'])))
    return all(checks.values())


if __name__ == '__main__':
    sys.exit(0 if main(float(sys.argv[1]) if len(sys.argv) > 1 else 130.0) else 3)
