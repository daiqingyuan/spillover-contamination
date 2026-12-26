"""Independent recomputation of the confirmatory readings of the control pretrained from scratch in the streamflow domain (E8),
written after the frozen confirmatory analysis ran; not part of the frozen analysis and no input of any reading.

Plain numpy and the standard library on the forecast files of the five verified confirmatory sessions and on the world pack;
no script of the project is imported. Recomputed for the 13 confirmatory worlds: the pre-period unit losses (mean absolute
error over the horizon divided by the scale of the unit) of the arms C, Q and C2; per world the exposure effect (Q against C
on the 16 exposed units), the effect on the 16 siblings (the unexposed member of a pair whose other member is exposed), on
the 32 far units (both members of the pair unexposed) and on all unexposed units, each as the mean over the four strata of
the within-stratum mean, and the same for the placebo (C2 against C); the exact sign-flip tests over the worlds with every
sign pattern enumerated by itertools; the readings R1 to R3 from the registered rule; the competence check against the
seasonal-naive forecast (period 7) and the last-value forecast. Every value is compared with the frozen result.
Reported beside it and descriptive: the number of units with a lower loss, the pooled values with one world left out, and
world-bootstrap intervals with other random draws than those of the frozen analysis.
Usage (project root): python3 scripts/recompute_pretrain_scratch_usgs_confirmatory_independent_v01.py     (the record is written once)
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, itertools, json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence/pretrain_scratch_usgs_v01'
OUT = EVIDENCE / 'analysis/independent_recomputation_v01.json'
RESULT = EVIDENCE / 'analysis/RESULT.json'
PACK = ROOT / 'data/controlled/pretrain_scratch_usgs_v01/worlds_v01.npz'
DESIGN = ROOT / 'protocol/pretrain_scratch_usgs_design_v01.json'
SEASON, DRAWS = 7, 10000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loss(forecast, target, scale):
    return np.abs(np.asarray(forecast, dtype=np.float64) - target).mean(axis=1) / scale


def groups(mask):
    """Index arrays of the exposed units, of the siblings, of the far units and of all unexposed units, per stratum of 16."""
    out = dict(exposed=[], sib=[], far=[], unexposed=[])
    for k in range(4):
        cell = dict(exposed=[], sib=[], far=[], unexposed=[])
        for a in range(16 * k, 16 * k + 16, 2):
            b = a + 1
            assert mask[a] + mask[b] <= 1
            for unit, other in ((a, b), (b, a)):
                if mask[unit]:
                    cell['exposed'].append(unit)
                else:
                    cell['unexposed'].append(unit)
                    cell['sib' if mask[other] else 'far'].append(unit)
        assert [len(cell[g]) for g in ('exposed', 'sib', 'far', 'unexposed')] == [4, 4, 8, 12]
        for g in out:
            out[g].append(np.array(cell[g]))
    return out


def stratum_mean(values, cells):
    return float(np.mean([values[c].mean() for c in cells]))


def sign_flip(values):
    v = np.asarray(values, dtype=np.float64)
    observed = float(v.mean())
    means = np.array([float(np.dot(signs, v)) / len(v) for signs in itertools.product((1.0, -1.0), repeat=len(v))])
    tol = abs(observed) * 1e-12
    return dict(mean=observed, p_two_sided=float((np.abs(means) >= abs(observed) - tol).mean()), p_lower=float((means <= observed + tol).mean()),
                p_upper=float((means >= observed - tol).mean()), worlds_below_0=int((v < 0).sum()), patterns=int(len(means)))


def direction(test, level):
    return 'established' if test['mean'] < 0 and test['p_two_sided'] < level else 'opposite' if test['mean'] > 0 and test['p_two_sided'] < level else 'not established'


def main():
    assert not OUT.exists(), 'The record exists'
    design, frozen = json.loads(DESIGN.read_text()), json.loads(RESULT.read_text())
    read, repeats, names = design['readings'], int(design['exposure']['repeats']), list(design['worlds']['confirmatory'])
    assert (read['season'], len(names)) == (SEASON, 13) and frozen['worlds'] == names
    session_of = {w: s for s, spec in design['sessions'].items() if spec['kind'] == 'confirmatory' for w in spec['worlds']}
    records = {s: json.loads((EVIDENCE / 'sessions' / f'{s}_verification.json').read_text()) for s in sorted(set(session_of.values()))}
    assert all(r['status'] == 'passed_session_export_verification' and r['stage'] == 'confirmatory' for r in records.values())
    rows = []
    with np.load(PACK, allow_pickle=False) as z:
        for world in names:
            record = records[session_of[world]]
            mask, target, scale, context = z[f'{world}/mask'].astype(int), z[f'{world}/targets'][0], z[f'{world}/scale'], z[f'{world}/contexts'][0].astype(np.float64)
            assert mask.sum() == 16 and target.shape == (64, 16) and (scale > 0).all()
            arm = {}
            for name in ('C', 'Q', 'C2'):
                job = f'{world}_{name}_r{repeats}'
                path = ROOT / record['run_copy'] / 'out/jobs' / job / 'forecasts.npy'
                assert sha(path) == record['training_jobs'][job]['forecasts_sha256']
                arm[name] = loss(np.load(path, allow_pickle=False)[0], target, scale)            # the pre period
            assert all(np.isfinite(a).all() for a in arm.values())
            g, horizon = groups(mask), target.shape[1]
            effect, placebo = arm['Q'] - arm['C'], arm['C2'] - arm['C']
            seasonal = loss(context[:, context.shape[1] - SEASON + (np.arange(horizon) % SEASON)], target, scale)
            last = loss(np.repeat(context[:, -1:], horizon, axis=1), target, scale)
            row = dict(world=world, control=float(arm['C'].mean()), seasonal=float(seasonal.mean()), last=float(last.mean()))
            for label, delta in (('Q', effect), ('placebo', placebo)):
                row[label] = dict(tau=stratum_mean(delta, g['exposed']), sigma_sib=stratum_mean(delta, g['sib']), sigma_far=stratum_mean(delta, g['far']),
                                  sigma_X=stratum_mean(delta, g['unexposed']))
                flat = {k: np.concatenate(g[k]) for k in ('exposed', 'sib', 'far')}              # equal counts per stratum: the plain mean is the same value
                assert all(abs(float(delta[flat[k]].mean()) - row[label][v]) < 1e-12 for k, v in (('exposed', 'tau'), ('sib', 'sigma_sib'), ('far', 'sigma_far')))
            row['lower'] = {k: int((effect[np.concatenate(g[k])] < 0).sum()) for k in ('exposed', 'sib', 'far')}
            rows.append(row)
    col = lambda label, key: np.array([r[label][key] for r in rows])
    tq, sq, fq, xq, tp, sp, fp = col('Q', 'tau'), col('Q', 'sigma_sib'), col('Q', 'sigma_far'), col('Q', 'sigma_X'), col('placebo', 'tau'), col('placebo', 'sigma_sib'), col('placebo', 'sigma_far')
    level, margin = read['level'], read['far_margin']
    tests = dict(tau=sign_flip(tq), tau_minus_placebo=sign_flip(tq - tp), sib_minus_far=sign_flip(sq - fq), sigma_sib=sign_flip(sq), sigma_far=sign_flip(fq),
                 sib_minus_far_minus_placebo=sign_flip((sq - fq) - (sp - fp)), far_gain_within_margin=sign_flip(fq - margin * tq), far_loss_within_margin=sign_flip(fq + margin * tq))
    r1 = 'established' if direction(tests['tau'], level) == 'established' and direction(tests['tau_minus_placebo'], level) == 'established' else \
        'opposite' if direction(tests['tau'], level) == 'opposite' else 'not established'
    r2 = direction(tests['sib_minus_far'], level) if r1 == 'established' else 'undetermined'
    gain, lose = tests['far_gain_within_margin'], tests['far_loss_within_margin']
    r3 = 'undetermined' if r1 != 'established' else 'equivalent' if gain['mean'] > 0 and gain['p_upper'] < level / 2 and lose['mean'] < 0 and lose['p_lower'] < level / 2 else \
        'not equivalent' if (gain['mean'] < 0 and gain['p_lower'] < level / 2) or (lose['mean'] > 0 and lose['p_upper'] < level / 2) else 'undetermined'
    readings = dict(R1_exposure=r1, R2_siblings=r2, R3_far_units=r3)
    control, seasonal, last = (np.array([r[k] for r in rows]) for k in ('control', 'seasonal', 'last'))
    within, need = int((control <= (1 + read['competence_margin']) * np.minimum(seasonal, last)).sum()), int(read['competence_min_worlds'])
    competent = bool(control.mean() < seasonal.mean() and control.mean() < last.mean() and within >= need)
    pairs = []
    for r in rows:
        f = frozen['per_world'][r['world']]
        pairs += [(r['Q'][k], f['Q'][k]) for k in ('tau', 'sigma_sib', 'sigma_far', 'sigma_X')] + [(r['placebo'][k], f['placebo'][k]) for k in ('tau', 'sigma_sib', 'sigma_far', 'sigma_X')]
        pairs += [(r['control'], f['control_mean']), (r['seasonal'], f['seasonal_naive_mean']), (r['last'], f['last_value_mean'])]
    for name, t in tests.items():
        pairs += [(t[k], frozen['tests'][name][k]) for k in ('mean', 'p_two_sided', 'p_lower', 'p_upper')]
        assert (t['worlds_below_0'], t['patterns']) == (frozen['tests'][name]['worlds_below_0'], frozen['tests'][name]['patterns'])
    c = frozen['competence']
    pairs += [(float(control.mean()), c['model_mean']), (float(seasonal.mean()), c['seasonal_naive_mean']), (float(last.mean()), c['last_value_mean'])]
    points = dict(tau=tq.mean(), sib_minus_far=(sq - fq).mean(), sigma_sib=sq.mean(), sigma_far=fq.mean(), lambda_sib=sq.mean() / tq.mean(), lambda_far=fq.mean() / tq.mean(),
                  sib_minus_far_over_tau=(sq - fq).mean() / tq.mean(), one_minus_lambda_X=1 - xq.mean() / tq.mean(), placebo_tau=tp.mean(), placebo_sib_minus_far=(sp - fp).mean())
    pairs += [(float(v), frozen['pooled'][k]['point']) for k, v in points.items()]
    worst = max(abs(a - b) / max(1.0, abs(b)) for a, b in pairs)
    rng = np.random.default_rng([20261128, 3, 3])                                                # other draws than those of the frozen analysis
    pick = rng.integers(0, len(rows), size=(DRAWS, len(rows)))
    interval = lambda values: [float(x) for x in np.percentile(values, [2.5, 97.5])]
    other = dict(tau=interval(tq[pick].mean(axis=1)), sib_minus_far=interval((sq - fq)[pick].mean(axis=1)), sigma_sib=interval(sq[pick].mean(axis=1)), sigma_far=interval(fq[pick].mean(axis=1)),
                 sib_minus_far_over_tau=interval((sq - fq)[pick].mean(axis=1) / tq[pick].mean(axis=1)), draws=DRAWS)
    left_out = lambda v: [float(x) for x in (min((v.sum() - v) / (len(v) - 1)), max((v.sum() - v) / (len(v) - 1)))]
    same = bool(readings == frozen['readings'] and competent == c['competent'] and (within, need) == (c['worlds_within_margin'], c['worlds_needed'])
                and int(((control < seasonal) & (control < last)).sum()) == c['worlds_below_both'])
    out = dict(record_id='pretrain_scratch_usgs_confirmatory_independent_recomputation_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               role='independent recomputation of the confirmatory readings with plain numpy; written after the frozen analysis; no input of any reading',
               script_sha256=sha(__file__), result_sha256=sha(RESULT), design_sha256=sha(DESIGN), world_pack_sha256=sha(PACK),
               verification_sha256={s: sha(EVIDENCE / 'sessions' / f'{s}_verification.json') for s in records},
               values_compared=len(pairs), largest_relative_difference=worst, readings=readings, readings_of_the_frozen_result=frozen['readings'], competent=competent,
               readings_and_competence_reproduced=same, tests=tests, pooled={k: float(v) for k, v in points.items()},
               per_world={r['world']: dict(tau=r['Q']['tau'], sigma_sib=r['Q']['sigma_sib'], sigma_far=r['Q']['sigma_far'], sib_minus_far=r['Q']['sigma_sib'] - r['Q']['sigma_far'],
                                           placebo_tau=r['placebo']['tau'], control_mean=r['control'], seasonal_naive_mean=r['seasonal'], last_value_mean=r['last'],
                                           units_with_a_lower_loss=dict(exposed_of_16=r['lower']['exposed'], siblings_of_16=r['lower']['sib'], far_of_32=r['lower']['far'])) for r in rows},
               units_with_a_lower_loss=dict(exposed=[int(sum(r['lower']['exposed'] for r in rows)), 16 * len(rows)], siblings=[int(sum(r['lower']['sib'] for r in rows)), 16 * len(rows)],
                                            far=[int(sum(r['lower']['far'] for r in rows)), 32 * len(rows)]),
               descriptive=dict(one_world_left_out=dict(tau=left_out(tq), sib_minus_far=left_out(sq - fq), sigma_sib=left_out(sq), sigma_far=left_out(fq)),
                                intervals_with_other_draws=other,
                                intervals_of_the_frozen_result={k: frozen['pooled'][k]['interval'] for k in ('tau', 'sib_minus_far', 'sigma_sib', 'sigma_far', 'sib_minus_far_over_tau')}))
    assert worst < 1e-9 and same, (worst, readings, competent)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('values_compared', 'largest_relative_difference', 'readings', 'competent', 'readings_and_competence_reproduced', 'pooled',
                                          'units_with_a_lower_loss', 'descriptive')}, indent=1))


if __name__ == '__main__':
    main()
