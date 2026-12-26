"""Independent recomputation of the pilot of the control pretrained from scratch in the streamflow domain (E8), written after
the frozen pilot analysis ran; not part of the frozen analysis and no input of any decision.

Plain numpy on the forecast files of the verified pilot session, the world pack and the pinned base forecasts of the public
models; no script of the project is imported. As the pilot rule, it looks at the exposed units of the two pilot worlds and at
the control model only: the forecasts of the arms Q and C2 are read on the exposed units, those of C on all 64 units; nothing
is computed for sibling or far units. Recomputed: the pre-period unit losses (mean absolute error over the horizon divided by
the scale of the unit), the exposure effect and the placebo effect per world and pooled, the means of the control, of the
seasonal-naive forecast (period 7) and of the last-value forecast, the means of the public models, and the five conditions.
The intervals of the frozen rule use its own random draws; here a bootstrap with other draws (exposed units resampled within
each world) is reported beside them.
Usage (project root): python3 scripts/recompute_pretrain_scratch_usgs_pilot_independent_v01.py     (the record is written once)
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence/pretrain_scratch_usgs_v01'
OUT = EVIDENCE / 'pilot/independent_recomputation_v01.json'
PACK = ROOT / 'data/controlled/pretrain_scratch_usgs_v01/worlds_v01.npz'
DESIGN = ROOT / 'protocol/pretrain_scratch_usgs_design_v01.json'
WORLDS, REPEATS, SEASON, MARGIN, FACTOR, DRAWS = ('world_01', 'world_02'), 1000, 7, 0.10, 1.20, 10000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loss(forecast, target, scale):
    return np.abs(np.asarray(forecast, dtype=np.float64) - target).mean(axis=1) / scale


def main():
    assert not OUT.exists(), 'The record exists'
    design, frozen = json.loads(DESIGN.read_text()), json.loads((EVIDENCE / 'pilot/PILOT.json').read_text())
    record = json.loads((EVIDENCE / 'sessions/usgs_pilot_verification.json').read_text())
    run = ROOT / record['run_copy']
    assert (design['pilot']['repeats'], design['pilot']['season'], design['pilot']['competence_margin'], design['pilot']['public_factor']) == (REPEATS, SEASON, MARGIN, FACTOR)
    rows = []
    with np.load(PACK, allow_pickle=False) as z:
        for world in WORLDS:
            mask, target, scale, context = z[f'{world}/mask'].astype(bool), z[f'{world}/targets'][0], z[f'{world}/scale'], z[f'{world}/contexts'][0].astype(np.float64)
            assert mask.sum() == 16 and target.shape == (64, 16)
            f = {}
            for arm in ('C', 'Q', 'C2'):
                path = run / 'out/jobs' / f'{world}_{arm}_r{REPEATS}' / 'forecasts.npy'
                assert sha(path) == record['training_jobs'][f'{world}_{arm}_r{REPEATS}']['forecasts_sha256']
                f[arm] = np.load(path, allow_pickle=False)[0]                                    # the pre period
            control = loss(f['C'], target, scale)
            exposed = {arm: loss(f[arm][mask], target[mask], scale[mask]) for arm in ('Q', 'C2')}
            horizon = target.shape[1]
            seasonal = loss(context[:, context.shape[1] - SEASON + (np.arange(horizon) % SEASON)], target, scale)
            last = loss(np.repeat(context[:, -1:], horizon, axis=1), target, scale)
            public = {}
            for family, files in design['pilot']['public_models']['forecasts'].items():
                assert sha(ROOT / files[world]['path']) == files[world]['sha256']
                with np.load(ROOT / files[world]['path'], allow_pickle=False) as p:
                    public[family] = float(loss(p['median'][0], target, scale).mean())
            rows.append(dict(world=world, effect=exposed['Q'] - control[mask], placebo=exposed['C2'] - control[mask], control=float(control.mean()), seasonal=float(seasonal.mean()),
                             last=float(last.mean()), public=public))
    tau, placebo = float(np.mean([r['effect'].mean() for r in rows])), float(np.mean([r['placebo'].mean() for r in rows]))
    rng = np.random.default_rng([20261127, 13, 20])                                              # other draws than those of the frozen rule
    boot = np.zeros((DRAWS, 2))
    for r in rows:
        pick = rng.integers(0, 16, size=(DRAWS, 16))
        boot[:, 0] += r['effect'][pick].mean(axis=1) / len(rows)
        boot[:, 1] += r['placebo'][pick].mean(axis=1) / len(rows)
    interval = lambda k: [float(x) for x in np.percentile(boot[:, k], [2.5, 97.5])]
    control, seasonal, last = (float(np.mean([r[k] for r in rows])) for k in ('control', 'seasonal', 'last'))
    public_mean = float(np.mean([np.mean([r['public'][f] for r in rows]) for f in rows[0]['public']]))
    conditions = dict(competent_simple=bool(control < seasonal and control < last and all(r['control'] <= (1 + MARGIN) * min(r['seasonal'], r['last']) for r in rows)),
                      competent_public=bool(control <= FACTOR * public_mean), exposure=bool(interval(0)[1] < 0), consistent=bool(all(r['effect'].mean() < 0 for r in rows)),
                      placebo=bool(abs(tau) > abs(placebo)))
    rule = frozen['rule']
    pairs = [(tau, rule['tau']), (placebo, rule['placebo']), (control, rule['control_mean']), (seasonal, rule['seasonal_naive_mean']), (last, rule['last_value_mean']),
             (public_mean, rule['public_mean'])]
    pairs += [(float(r['effect'].mean()), rule['world_effects'][i]) for i, r in enumerate(rows)] + [(r['control'], rule['control_means'][i]) for i, r in enumerate(rows)]
    pairs += [(r['seasonal'], rule['seasonal_naive_means'][i]) for i, r in enumerate(rows)] + [(r['last'], rule['last_value_means'][i]) for i, r in enumerate(rows)]
    pairs += [(r['public'][f], rule['public_means'][f][i]) for i, r in enumerate(rows) for f in r['public']]
    worst = max(abs(a - b) / max(1.0, abs(b)) for a, b in pairs)
    out = dict(record_id='pretrain_scratch_usgs_pilot_independent_recomputation_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               role='independent recomputation of the pilot rule with plain numpy; written after the frozen analysis; no input of any decision',
               looked_at='exposed units and the control model only', script_sha256=sha(__file__), pilot_result_sha256=sha(EVIDENCE / 'pilot/PILOT.json'),
               verification_sha256=sha(EVIDENCE / 'sessions/usgs_pilot_verification.json'), design_sha256=sha(DESIGN), world_pack_sha256=sha(PACK),
               values_compared=len(pairs), largest_relative_difference=worst, tau=tau, placebo=placebo, world_effects=[float(r['effect'].mean()) for r in rows],
               exposed_units_with_a_lower_loss=[int((r['effect'] < 0).sum()) for r in rows], control_mean=control, seasonal_naive_mean=seasonal, last_value_mean=last,
               public_mean=public_mean, control_over_public=control / public_mean,
               intervals_with_other_draws=dict(tau=interval(0), placebo=interval(1), draws=DRAWS), intervals_of_the_frozen_rule=dict(tau=rule['tau_interval'], placebo=rule['placebo_interval']),
               conditions=conditions, conditions_of_the_frozen_rule=rule['conditions'], decision_reproduced=bool(conditions == rule['conditions'] and all(conditions.values()) == frozen['passes']))
    assert worst < 1e-9 and out['decision_reproduced'], out
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('values_compared', 'largest_relative_difference', 'tau', 'placebo', 'world_effects', 'exposed_units_with_a_lower_loss', 'control_over_public',
                                          'intervals_with_other_draws', 'intervals_of_the_frozen_rule', 'conditions', 'decision_reproduced')}, indent=1))


if __name__ == '__main__':
    main()
