# E4 copy of scripts/test_analyze_llm_module_formal_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/test_analyze_llm_module_formal_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Tests of scripts/analyze_llm_module_strength_v01.py: synthetic losses with a known answer, every pooled quantity that enters
a reading rule recomputed with plain loops, and one family analysed from sessions of the CPU test mode."""
import json, os

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest

import analyze_llm_module_strength_v01 as A
import tpami_policies_v01 as TP

S, MA = A.S, A.MA
MASTER = 719953049
STRATA = np.repeat(np.arange(4), 16)
TWIN = np.arange(64) ^ 1


def synthetic(W=16, tau=-0.03, lam=(0.02, 0.04, 0.06, 0.12), far=0.01, baseline=0.002, noise=0.0005, seed=7):
    """Losses with exposure effect tau, sibling spillover lam[stratum] * tau and far spillover far * tau, plus noise."""
    rng = np.random.default_rng(seed)
    keys = [f'world_{k + 1:02d}' for k in range(W)]
    masks, losses, coverage, strata = {}, {}, {}, {}
    for w, world in enumerate(keys):
        masks[world] = TP.masks(MASTER, w)
        pair_cov = np.sort(rng.uniform(0.3, 0.95, 32))                      # the strata are quartiles of the coverage
        coverage[world], strata[world] = np.repeat(pair_cov, 2), STRATA.copy()
        F = rng.uniform(2.0, 3.0, 64)
        C = F - 0.01 + rng.normal(0, baseline, 64)
        L = dict(F=F, C=C)
        for p in A.TREATED:
            m = np.asarray(masks[world][p])
            sib, farm = (m == 0) & (m[TWIN] == 1), (m == 0) & (m[TWIN] == 0)
            L[p] = C + tau * (m == 1) + tau * np.array(lam)[STRATA] * sib + tau * far * farm + rng.normal(0, noise, 64)
        losses[world] = {k: {loss: v * (1.0 if loss == 'loss_target' else 1.1 if loss == 'loss_all' else 0.25) for loss in A.LOSSES} for k, v in L.items()}
    return keys, masks, losses, coverage, strata


@pytest.fixture(scope='module')
def syn():
    keys, masks, losses, coverage, strata = synthetic()
    result, rows = A.result_from_losses('fam', keys, masks, losses, coverage, strata, MASTER)
    return dict(keys=keys, masks=masks, losses=losses, coverage=coverage, strata=strata, result=result, rows=rows, index=A.bootstrap_index(MASTER, 16))


def strat_mean(v, sel, strata=range(4)):
    return float(np.mean([v[(STRATA == k) & sel].mean() for k in strata]))


def world_values(syn, policy, metric='loss_target'):
    """tau, sigma_sib, sigma_far, sigma_X, Ghat of every world with plain means (not T)."""
    out = []
    for world in syn['keys']:
        L, m = syn['losses'][world], np.asarray(syn['masks'][world][policy])
        delta, D = L[policy][metric] - L['C'][metric], L[policy][metric] - L['F'][metric]
        e, u = m == 1, m == 0
        sib, far = u & (m[TWIN] == 1), u & (m[TWIN] == 0)
        out.append(dict(tau=strat_mean(delta, e), sigma_X=strat_mean(delta, u), sigma_sib=strat_mean(delta, sib), sigma_far=strat_mean(delta, far) if far.any() else None,
                        Ghat=strat_mean(D, e) - strat_mean(D, u)))
    return out


def test_the_known_answer_and_the_three_rules(syn):
    res = syn['result']
    q = res['pooled']['loss_target']['Q']
    assert abs(q['overall']['quantities']['tau']['point'] + 0.03) < 2e-4 and abs(q['overall']['quantities']['lambda_far']['point'] - 0.01) < 0.01
    assert all(abs(q[f'stratum_{k}']['quantities']['lambda_sib']['point'] - lam) < 0.012 for k, lam in enumerate((0.02, 0.04, 0.06, 0.12)))
    half = res['pooled']['loss_target']['half_pooled']['overall']['quantities']
    assert abs(half['lambda_sib']['point'] - 0.06) < 0.006 and 'sigma_far' not in half and abs(half['direct_share']['point'] - 0.94) < 0.006 and abs(half['recovery_G']['point'] - 0.94) < 0.02
    rules = res['reading_rules']['loss_target']
    assert rules['R1']['passed'] and rules['R2']['passed'] and rules['R3']['passed'] and abs(rules['R3']['value']['point'] - 0.10) < 0.02
    assert abs(rules['R1']['value']['point'] - 0.05) < 0.012 and rules['R2']['value']['interval'][1] < 1 and res['max_identity_residual'] < 1e-12
    assert res['reading_rules']['loss_all']['R1']['passed'] and res['bootstrap'] == dict(draws=10000, key=[MASTER, 40], unit='world') and len(res['worlds']) == 16
    keys, masks, losses, coverage, strata = synthetic(lam=(0, 0, 0, 0), far=0.0, baseline=0.02)          # no spillover, large baseline differences
    null, _ = A.result_from_losses('fam', keys, masks, losses, coverage, strata, MASTER)
    r = null['reading_rules']['loss_target']
    assert not r['R1']['passed'] and not r['R2']['passed'] and not r['R3']['passed'] and r['R2']['value']['interval'][0] < 1 < r['R2']['value']['interval'][1]
    assert (MA.WORLDS, MA.BATCH_SETS) != (tuple(keys), ('formal',)) and 'sigma_T_near' in MA.MEANS and 'recovery_T_near' in MA.RATIOS      # the main analysis is put back


def test_pooled_quantities_against_plain_loops(syn):
    res, index = syn['result'], syn['index']
    v = world_values(syn, 'Q')
    arr = lambda k: np.array([x[k] for x in v])
    q = res['pooled']['loss_target']['Q']['overall']['quantities']
    for name, numer in (('lambda_sib', arr('sigma_sib')), ('lambda_far', arr('sigma_far')), ('recovery_G', arr('Ghat')), ('sib_minus_far_over_tau', arr('sigma_sib') - arr('sigma_far')),
                        ('direct_share', arr('tau') - arr('sigma_X'))):
        point = numer.mean() / arr('tau').mean()
        draws = numer[index].mean(axis=1) / arr('tau')[index].mean(axis=1)
        assert abs(q[name]['point'] - point) < 1e-12 and np.allclose(q[name]['interval'], np.quantile(draws, [0.025, 0.975]), rtol=0, atol=1e-12) and q[name]['draws_dropped'] == 0
    h = [world_values(syn, p) for p in A.HALF]                                  # half saturation: every record of the three policies
    G, T = np.array([[x['Ghat'] for x in pol] for pol in h]).sum(axis=0), np.array([[x['tau'] for x in pol] for pol in h]).sum(axis=0)
    half = res['pooled']['loss_target']['half_pooled']['overall']['quantities']['recovery_G']
    assert abs(half['point'] - G.sum() / T.sum()) < 1e-12 and np.allclose(half['interval'], np.quantile(G[index].sum(axis=1) / T[index].sum(axis=1), [0.025, 0.975]), atol=1e-12)
    for k in range(4):                                                          # a stratum of Q
        sib = np.array([(syn['losses'][w]['Q']['loss_target'] - syn['losses'][w]['C']['loss_target'])[(STRATA == k) & (np.asarray(syn['masks'][w]['Q']) == 0)
                        & (np.asarray(syn['masks'][w]['Q'])[TWIN] == 1)].mean() for w in syn['keys']])
        tau = np.array([(syn['losses'][w]['Q']['loss_target'] - syn['losses'][w]['C']['loss_target'])[(STRATA == k) & (np.asarray(syn['masks'][w]['Q']) == 1)].mean() for w in syn['keys']])
        assert abs(res['pooled']['loss_target']['Q'][f'stratum_{k}']['quantities']['lambda_sib']['point'] - sib.mean() / tau.mean()) < 1e-12
        if k in (0, 3):
            syn.setdefault('strata_draws', {})[k] = sib[index].mean(axis=1) / tau[index].mean(axis=1)
    r3 = res['reading_rules']['loss_target']['R3']['value']
    assert np.allclose(r3['interval'], np.quantile(syn['strata_draws'][3] - syn['strata_draws'][0], [0.025, 0.975]), atol=1e-12)
    cols = {k: ([], []) for k in range(4)}                                      # T: per stratum over the worlds that use it, the four strata weighted equally
    for w, world in enumerate(syn['keys']):
        m = np.asarray(syn['masks'][world]['T'])
        delta = syn['losses'][world]['T']['loss_target'] - syn['losses'][world]['C']['loss_target']
        for k in TP.t_strata(w):
            cols[k][0].append(delta[(STRATA == k) & (m == 1)].mean())
            cols[k][1].append(delta[(STRATA == k) & (m == 0) & (m[TWIN] == 1)].mean())
    tau_T, sib_T = np.mean([np.mean(cols[k][0]) for k in range(4)]), np.mean([np.mean(cols[k][1]) for k in range(4)])
    t = res['pooled']['loss_target']['T']['overall']['quantities']
    assert abs(t['tau']['point'] - tau_T) < 1e-12 and abs(t['lambda_sib']['point'] - sib_T / tau_T) < 1e-12 and res['pooled']['loss_target']['T']['overall']['n_worlds'] == 16


def test_bins_against_plain_loops(syn):
    bins = syn['result']['similarity_bins']
    assert bins['edges'] == [0.5, 0.6, 0.7, 0.8] and list(bins['groups']['Q']['bins']) == list(A.BINS)
    for group, pols in (('Q', ('Q',)), ('half_pooled', A.HALF)):
        for b, (lo, hi) in enumerate(((0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 2))):
            tau, sib, far = [], [], []
            for world in syn['keys']:
                inbin = (syn['coverage'][world] >= lo) & (syn['coverage'][world] < hi)
                for p in pols:
                    m = np.asarray(syn['masks'][world][p])
                    delta = syn['losses'][world][p]['loss_target'] - syn['losses'][world]['C']['loss_target']
                    tau += list(delta[inbin & (m == 1)]); sib += list(delta[inbin & (m == 0) & (m[TWIN] == 1)]); far += list(delta[inbin & (m == 0) & (m[TWIN] == 0)])
            got = bins['groups'][group]['bins'][A.BINS[b]]
            assert got['units'] == dict(tau=len(tau), sigma_sib=len(sib), sigma_far=len(far)) and abs(got['tau']['point'] - np.mean(tau)) < 1e-12
            assert abs(got['lambda_sib']['point'] - np.mean(sib) / np.mean(tau)) < 1e-12 and (not far or abs(got['lambda_far']['point'] - np.mean(far) / np.mean(tau)) < 1e-12)
    lam = [syn['result']['similarity_bins']['groups']['Q']['bins'][b]['lambda_sib']['point'] for b in A.BINS]
    assert lam[0] < lam[-1] and syn['result']['similarity_bins']['groups']['half_pooled']['bins']['<0.5']['units']['sigma_far'] == 0


def test_nonfinite_jobs_and_fewer_worlds():
    keys, masks, losses, coverage, strata = synthetic()
    losses['world_05']['Q'] = None
    losses['world_03']['R'] = None
    res, rows = A.result_from_losses('fam', keys, masks, losses, coverage, strata, MASTER)
    p = res['pooled']['loss_target']
    assert p['Q']['overall']['records_excluded_nonfinite'] == ['world_05'] and p['half_pooled']['overall']['records_excluded_nonfinite'] == ['world_03:R'] and p['L']['overall']['records_excluded_nonfinite'] == []
    assert res['similarity_bins']['groups']['Q']['records_excluded_nonfinite'] == ['world_05'] and res['similarity_bins']['groups']['half_pooled']['records_excluded_nonfinite'] == ['world_03:R']
    assert sum(1 for r in rows if not r['defined']) == 3 * 5 * 2 and p['Q']['overall']['quantities']['lambda_sib']['draws_dropped'] == 0
    losses['world_02']['C'] = None                              # a control job: every policy of the world is undefined
    res2, _ = A.result_from_losses('fam', keys, masks, losses, coverage, strata, MASTER)
    assert all('world_02' in ' '.join(res2['pooled']['loss_target'][g]['overall']['records_excluded_nonfinite']) for g in A.GROUPS)
    keys, masks, losses, coverage, strata = synthetic(W=9)
    small, _ = A.result_from_losses('fam', keys, masks, losses, coverage, strata, MASTER)
    assert small['pooled']['loss_target']['Q']['overall']['n_worlds'] == 9 and small['reading_rules']['loss_target']['R1']['passed'] and small['bootstrap']['key'] == [MASTER, 40]


def test_summary_counts_the_families(tmp_path, monkeypatch, syn):
    d = dict(families=dict(a={}, b={}, c={}))
    monkeypatch.setattr(A.X, 'DESIGN', tmp_path / 'design.json')
    (tmp_path / 'design.json').write_text('{}')
    sha = A.R.file_sha(tmp_path / 'design.json')
    keys, masks, losses, coverage, strata = synthetic(lam=(0, 0, 0, 0), far=0.0, baseline=0.02)
    null, rows0 = A.result_from_losses('b', keys, masks, losses, coverage, strata, MASTER)
    for family, parts, rows in (('a', syn['result'], syn['rows']), ('b', null, rows0)):
        folder = A.write_family(dict(parts, result_id='x', family=family, kind='train', design_sha256=sha), rows, tmp_path)
        assert (folder / 'RECORDS.csv').read_text().count('\n') == len(rows) + 1 and json.loads((folder / 'RESULT.json').read_text())['records_sha256'] == A.R.file_sha(folder / 'RECORDS.csv')
    with pytest.raises(RuntimeError, match='exists'):
        A.write_family(dict(syn['result'], family='a', kind='train'), syn['rows'], tmp_path)
    res = A.summary(d, tmp_path)
    assert res['families_passing'] == dict(R1=1, R2=1, R3=1) and res['undetermined'] == ['c'] and res['families']['c'] == dict(status='undetermined', R1=None, R2=None, R3=None)
    assert res['conclusion']['R1'] == '1 of 3 families reproduce' and res['families']['a']['R3']['passed'] is True and res['families']['b']['R1']['passed'] is False
