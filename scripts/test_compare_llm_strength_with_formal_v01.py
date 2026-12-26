"""Tests of scripts/compare_llm_strength_with_formal_v01.py: synthetic runs with a known answer, every difference recomputed with
plain loops over the same draws, and the formal side read from the verified formal sessions, whose pooled values must equal the
formal results."""
import json, os

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest

import compare_llm_strength_with_formal_v01 as W
import test_analyze_llm_module_strength_v01 as T

A0, A4, MA = W.A0, W.A4, W.MA
MASTER = T.MASTER


def run(lam, tau, seed):
    keys, masks, losses, coverage, strata = T.synthetic(lam=lam, tau=tau, seed=seed)
    return keys, masks, losses


def plain(inputs, group, quantity):
    """Point and draws of a ratio (or mean) at Q or half saturation, overall, with plain loops over the worlds."""
    keys, masks, losses = inputs
    rows = [r for i, w in enumerate(keys) for r in A4.world_records('fam', w, i, masks[w], losses[w])]
    policies = ('Z', 'Z_complement', 'R') if group == 'half_pooled' else (group,)
    per = {q: np.array([np.mean([r[q] for r in rows if r['world'] == w and r['metric'] == 'loss_target' and r['policy'] in policies and r['scope'] == 'overall'])
                        for w in keys]) for q in ('tau', 'sigma_sib', 'Ghat')}
    index = A4.bootstrap_index(MASTER, len(keys))
    if quantity == 'tau':
        return per['tau'].mean(), per['tau'][index].mean(axis=1)
    numer = per['sigma_sib' if quantity == 'lambda_sib' else 'Ghat']
    return numer.mean() / per['tau'].mean(), numer[index].mean(axis=1) / per['tau'][index].mean(axis=1)


def test_values_and_paired_differences():
    e4, formal = run((0.03, 0.05, 0.08, 0.15), -0.3, 11), run((0.02, 0.04, 0.06, 0.12), -0.03, 12)
    out = W.compare_family('fam', e4, formal, MASTER)
    assert set(out) == {q[0] for q in W.QUANTITIES} | {W.R3}
    res4, _ = A4.result_from_losses('fam', *e4, *[T.synthetic(lam=(0.03, 0.05, 0.08, 0.15), tau=-0.3, seed=11)[k] for k in (3, 4)], MASTER)
    res0, _ = A0.result_from_losses('fam', *formal, *[T.synthetic(lam=(0.02, 0.04, 0.06, 0.12), tau=-0.03, seed=12)[k] for k in (3, 4)], MASTER)
    for name, group, scope, q in W.QUANTITIES:                        # the values of each run are those of its analysis
        assert out[name]['e4'] == res4['pooled']['loss_target'][group][scope]['quantities'][q] and out[name]['formal'] == res0['pooled']['loss_target'][group][scope]['quantities'][q]
    assert out[W.R3]['e4'] == res4['reading_rules']['loss_target']['R3']['value'] and out[W.R3]['formal'] == res0['reading_rules']['loss_target']['R3']['value']
    assert out['R2_recovery_G_half_pooled']['e4'] == res4['reading_rules']['loss_target']['R2']['value']
    for name, group, quantity in (('tau_Q', 'Q', 'tau'), ('lambda_sib_Q', 'Q', 'lambda_sib'), ('tau_half_pooled', 'half_pooled', 'tau'), ('R2_recovery_G_half_pooled', 'half_pooled', 'recovery_G')):
        (p4, d4), (p0, d0) = plain(e4, group, quantity), plain(formal, group, quantity)
        diff = out[name]['difference']
        assert abs(diff['point'] - (p4 - p0)) < 1e-12 and np.allclose(diff['interval'], np.quantile(d4 - d0, [0.025, 0.975]), rtol=0, atol=1e-12) and diff['draws_dropped'] == 0
    assert out['tau_Q']['difference']['interval'][1] < 0                                  # the exposure effect of E4 is ten times larger
    assert abs(out['lambda_sib_Q']['difference']['point'] - np.mean([0.01, 0.01, 0.02, 0.03])) < 0.005          # strata weighted equally at Q


def test_identical_runs_and_refusals():
    a = run((0.02, 0.04, 0.06, 0.12), -0.03, 7)
    out = W.compare_family('fam', a, a, MASTER)
    assert all(v['difference']['point'] == 0 and v['difference']['interval'] == [0.0, 0.0] for v in out.values() if v['e4']['point'] is not None)
    b = (list(reversed(a[0])),) + a[1:]
    with pytest.raises(RuntimeError, match='same worlds in the same order'):
        W.compare_family('fam', a, b, MASTER)
    res, _ = A4.result_from_losses('fam', *a, *[T.synthetic(seed=7)[k] for k in (3, 4)], MASTER)
    W.check_against_result(W.pooled(A4, 'fam', *a, MASTER), res)
    bad = json.loads(json.dumps(res))
    bad['pooled']['loss_target']['Q']['overall']['quantities']['lambda_sib']['point'] += 1e-9
    with pytest.raises(RuntimeError, match='differs from the result of its run'):
        W.check_against_result(W.pooled(A4, 'fam', *a, MASTER), bad)


def test_the_formal_side_equals_the_formal_results():
    if not (A0.Y.EVIDENCE / 'sessions').is_dir():
        pytest.skip('the verified formal sessions are not here')
    d0 = A0.X.design()
    man = A0.X.open_worlds(d0)
    for f in d0['families']:
        result = json.loads((A0.OUT_ROOT / 'train' / f / 'RESULT.json').read_text())
        masks, losses = A0.family_inputs(f, 'train', d0, man)[:2]
        W.check_against_result(W.pooled(A0, f, man['world_keys'], masks, losses, d0['master_seed']), result)
