"""Tests of scripts/evaluate_auditor_methods_v03.py: synthetic units with known bin effects (no model, no data), the
refusal boundaries, the folds, information isolation, and the extraction from verified station exports on the GHCN 2020
rehearsal worlds with the synthetic sessions of scripts/test_analyze_tpami_domain_v01.py. Run from the project root."""
import csv, io, json, math, os, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import evaluate_auditor_methods_v03 as EV
import analyze_tpami_domain_v01 as AD
import score_tpami_wiki_v01 as S
import tpami_policies_v01 as TP
from test_analyze_tpami_domain_v01 import (env, dom, W, analysis, write_sessions, synth,   # noqa: F401 (fixtures)
                                           DOMAIN, FAMILY, REHEARSAL)

MASTER = dict(wikipedia=11, usgs=22, ghcn=33)
TAU_B = (-0.02, -0.01, -0.05)
LAM_B = (0.1, 0.0, 0.7)
R_CYCLE = (0.1, 0.45, 0.8)
PAIRS = np.arange(32)


def corr_matrix(r_pairs, base=0.05):
    c = np.full((64, 64), base)
    np.fill_diagonal(c, 1.0)
    for p, r in enumerate(r_pairs):
        c[2 * p, 2 * p + 1] = c[2 * p + 1, 2 * p] = r
    return c


def make_unit(family='chronos2', domain='usgs', W=8, tau_b=TAU_B, lam_b=LAM_B, lam_far=0.05, phi=None, noise=0.0, seed=0,
              shift=0):
    """Units with bin-dependent effects: delta = tau_b on exposed units of bin b, lam_b * tau_b on their siblings, lam_far *
    (-0.02) on far units; C = F + phi (phi = 0: no background term)."""
    rng = np.random.default_rng(seed)
    local = np.arange(W)
    masks = {p: np.stack([TP.masks(MASTER[domain], int(w))[p] for w in local]).astype(np.int8) for p in EV.POLICIES}
    corr = np.stack([corr_matrix([R_CYCLE[(p + w + shift) % 3] for p in range(32)]) for w in local])
    sim_bin = corr[:, 2 * PAIRS, 2 * PAIRS + 1].copy()
    F = 1.0 + rng.random((W, 64))
    C = F + (np.tile(phi, (W, 1)) if phi is not None else 0.0)
    loss = {'F': F, 'C': C}
    for p in EV.POLICIES:
        Y = np.empty((W, 64))
        for i in range(W):
            bins = EV.unit_bins(sim_bin[i])
            E, _, sib, far = EV.split(masks[p][i])
            d = np.where(far, lam_far * -0.02, 0.0)
            for b in range(3):
                d = np.where(E & (bins == b), tau_b[b], d)
                d = np.where(sib & (bins == b), lam_b[b] * tau_b[b], d)
            Y[i] = C[i] + d + noise * rng.standard_normal(64)
        loss[p] = Y
    return EV.validate_unit(dict(family=family, domain=domain, worlds=[f'world_{w + 1:02d}' for w in local], local=local,
                                 strata=np.tile(S.STRATA_LAYOUT, (W, 1)), masks=masks, corr=corr, sim_bin=sim_bin, loss=loss))


def truth_lambda(u, group):
    inc = EV.inclusion(u)
    t = EV.pooled_truth(u, inc, group, EV.world_index(u['domain'], len(u['worlds']))[:50])
    return t['point']['lambda_X'], t


@pytest.fixture
def small_draws(monkeypatch):
    monkeypatch.setattr(EV, 'DRAWS', 400)


def record_case(name, payload):
    """The outputs of the four boundary cases, written to the file named by AUDITOR_BOUNDARY_OUT when it is set."""
    path = os.environ.get('AUDITOR_BOUNDARY_OUT')
    if not path:
        return
    p = Path(path)
    data = json.loads(p.read_text()) if p.exists() else {}
    data[name] = EV.clean(payload)
    p.write_text(json.dumps(data, indent=1, sort_keys=True) + '\n')


def zero_effect_unit(family='chronos2', domain='usgs', W=8, seed=40):
    """tau = 0 exactly: exposed units unchanged, siblings 0.01 lower (Ghat about +0.01, no background term)."""
    u = make_unit(family=family, domain=domain, W=W, seed=seed)
    for p in EV.POLICIES:
        for i in range(W):
            _, _, sib, _ = EV.split(u['masks'][p][i])
            u['loss'][p][i] = u['loss']['C'][i] + np.where(sib, -0.01, 0.0)
    return u


# ---------------------------------------------------------------- definitions against the frozen scorer

def test_record_values_and_ghat_equal_the_frozen_scorer():
    u = make_unit(noise=0.01, phi=0.003 * (np.arange(64) % 3), seed=3)
    vu = EV.visible(u)
    for i in range(len(u['worlds'])):
        for p in EV.POLICIES:
            tile = lambda v: np.tile(v, (3, 1))
            rec = S.record({p: tile(u['loss'][p][i]), 'C': tile(u['loss']['C'][i]), 'F': tile(u['loss']['F'][i])}, p, 'C',
                           u['masks'][p][i], int(u['local'][i]))
            mine = EV.record_values(u, i, p)
            for q in EV.CHECKED:
                assert (mine[q] is None) == (rec[q] is None)
                assert mine[q] is None or mine[q] == rec[q]
            assert EV.ghat(vu, i, p) == rec['Ghat']


def test_visible_unit_has_no_control_losses():
    u = make_unit()
    vu = EV.visible(u)
    assert 'C' not in vu['loss'] and set(vu['loss']) == set(EV.MODELS) - {'C'}
    assert 'C' in u['loss']


# ---------------------------------------------------------------- C and D: transfer of numerators and denominators

def test_transfer_recovers_the_pooled_ratio_with_unequal_bin_effects():
    """Equal bin means in calibration and held-out units: the separately weighted numerator and denominator give the
    held-out lambda_X; the count-weighted mean of the per-bin ratios (draft v01) does not."""
    held = make_unit(seed=1, shift=1)
    cal = EV.calibration(make_unit(family='timesfm25', seed=2), 'Z')
    lam_true, t = truth_lambda(held, 'Z')
    comp = sum(EV.composition(held['masks']['Z'][i], EV.unit_bins(held['sim_bin'][i])) for i in range(8))
    need = (comp[0:3] > 0) | (comp[3:6] > 0)
    lam = float(EV.transfer(cal, comp, need))
    assert abs(lam - lam_true) <= 1e-12
    n = comp[3:6]
    v01 = float(sum(n[b] * LAM_B[b] for b in range(3)) / n.sum())
    assert abs(v01 - lam_true) > 0.1
    assert comp[6] == 0                               # Z: no far term


def test_q_weights_the_far_mean_by_the_far_count():
    held = make_unit(seed=4, lam_far=0.3)
    cal = EV.calibration(make_unit(family='moirai2', seed=5, lam_far=0.3, shift=2), 'Q')
    lam_true, _ = truth_lambda(held, 'Q')
    comp = sum(EV.composition(held['masks']['Q'][i], EV.unit_bins(held['sim_bin'][i])) for i in range(8))
    assert comp[6] == 32 * 8 and comp[0:3].sum() == comp[3:6].sum() == 16 * 8
    need = comp[0:3] > 0
    assert abs(float(EV.transfer(cal, comp, need)) - lam_true) <= 1e-12
    no_far = dict(cal, far=0.0)
    assert abs(float(EV.transfer(no_far, comp, need)) - lam_true) > 0.01


def test_D_recovers_tau_without_background_and_C_covers(small_draws):
    held = make_unit(seed=6)
    cals = [(f'c{k}', EV.calibration(make_unit(family=f, domain='wikipedia', seed=10 + k, shift=k), 'Z'))
            for k, f in enumerate(EV.FAMILIES)]
    inc = EV.inclusion(held)
    index = EV.world_index('usgs', 8)
    c = EV.method_C(EV.visible(held), inc, 'Z', cals, index)
    d = EV.method_D(c)
    t = EV.pooled_truth(held, inc, 'Z', index)
    assert not c['refused'] and not d['refused']
    assert abs(d['tau_hat'] - t['point']['tau']) <= 1e-12 * abs(t['point']['tau']) * 10
    assert abs(t['point']['bG']) == 0.0
    sc = EV.score_C(c, t)
    assert sc['covered'] is True
    sd, draws = EV.score_D(d, c, t)
    assert abs(sd['error']) < 1e-10 and abs(sd['error_from_lambda_transfer']) < 1e-10 and sd['error_from_background'] == 0.0
    assert np.nanmax(np.abs(draws['D'])) < 1e-9          # exact in every draw: the transfer follows the drawn composition


def test_D_error_is_the_background_term_when_beta_is_not_zero(small_draws):
    phi = 0.004 * (np.arange(64) % 2) + 0.001 * (np.arange(64) % 5)
    held = make_unit(seed=7, phi=phi)
    cals = [(f'c{k}', EV.calibration(make_unit(family=f, domain='wikipedia', seed=20 + k), 'Z')) for k, f in enumerate(EV.FAMILIES)]
    inc = EV.inclusion(held)
    index = EV.world_index('usgs', 8)
    c = EV.method_C(EV.visible(held), inc, 'Z', cals, index)
    d = EV.method_D(c)
    t = EV.pooled_truth(held, inc, 'Z', index)
    sd, _ = EV.score_D(d, c, t)
    beta, lam, tau = t['point']['bG'], d['lambda_bar'], t['point']['tau']
    assert abs(beta) > 1e-5
    assert abs(sd['error'] - beta / (1 - lam) / abs(tau)) < 1e-10
    assert abs(sd['error_from_background'] - beta / (1 - lam) / abs(tau)) < 1e-12 and abs(sd['error_from_lambda_transfer']) < 1e-10


def test_calibration_support_needs_sixteen_units_per_bin():
    u = make_unit(W=1)
    z = u['masks']['Z'][0]
    for k, expected in ((16, True), (15, False)):
        r = np.array([0.1] * k + [0.8] * (32 - k))
        u['corr'][0] = corr_matrix(r)
        u['sim_bin'][0] = r
        cal = EV.calibration(u, 'Z')
        assert cal['n_exposed'][0] == cal['n_sib'][0] == k and bool(cal['support'][0]) is expected
    assert z.sum() == 32


def cal_dict(tau, sib, support=(True, True, True), far=None, lam_x=0.2):
    return dict(tau=list(tau), sib=list(sib), far=far, support=np.array(support), lambda_X=lam_x)


def test_C_refusals_and_interval_corners():
    comp = np.array([256, 0, 0, 256, 0, 0, 0])          # every pair in bin r < 0.3, powers of two: exact ratios
    gi = [-0.03, -0.01]
    one = [('a', cal_dict((-0.04, 0, 0), (-0.04, 0, 0))), ('b', cal_dict((-0.04, 0, 0), (-0.02, 0, 0)))]
    c = EV.cd_core(-0.02, gi, comp, one)
    assert c['lambda_hi'] == 1.0 and c['refused'] and 'lambda_hi >= 1' in c['reasons'] and c['interval'] is None
    ok = [('a', cal_dict((-0.04, 0, 0), (-0.01, 0, 0))), ('b', cal_dict((-0.04, 0, 0), (-0.02, 0, 0)))]
    c = EV.cd_core(-0.02, gi, comp, ok)
    assert not c['refused'] and c['lambda_lo'] == 0.25 and c['lambda_hi'] == 0.5
    assert c['interval'] == [min(-0.03 / 0.75, -0.03 / 0.5), max(-0.01 / 0.75, -0.01 / 0.5)] == [-0.06, -0.01 / 0.75]
    weak = [('a', cal_dict((-0.04, 0, 0), (-0.01, 0, 0))), ('b', cal_dict((-0.04, 0, 0), (-0.02, 0, 0), support=(False, True, True)))]
    c = EV.cd_core(-0.02, gi, comp, weak)
    assert c['refused'] and c['support'] == {'r<0.3': 1} and c['lambda_c']['b'] is None
    assert 'bin r<0.3: 1 supporting calibration units' in c['reasons'] and '1 calibration units with a transferred ratio' in c['reasons']
    unneeded = [('a', cal_dict((-0.04, 0, 0), (-0.01, 0, 0), support=(True, False, False))), ('b', cal_dict((-0.04, 0, 0), (-0.02, 0, 0)))]
    assert not EV.cd_core(-0.02, gi, comp, unneeded)['refused']        # only the needed bins must be supported
    q = np.array([256, 0, 0, 256, 0, 0, 512])
    no_far = [('a', cal_dict((-0.04, 0, 0), (-0.01, 0, 0))), ('b', cal_dict((-0.04, 0, 0), (-0.02, 0, 0)))]
    assert EV.cd_core(-0.02, gi, q, no_far)['refused']                 # a far term needs the far mean


def fake_c(lams, gi=(-0.03, -0.01), g=-0.02, refused=False, lam_x=(0.1, 0.2)):
    return dict(refused=refused, lambda_c={f'c{k}': v for k, v in enumerate(lams)}, lambda_hi=max(lams), Ghat=g,
                Ghat_interval=list(gi), _lambda_X=list(lam_x))


def test_D_refusal_boundaries():
    refused = EV.d_core(fake_c([0.2, 0.5]), True)
    assert 'lambda_hi >= 0.5' in refused['reasons'] and refused['tau_hat'] is None        # no estimate when D refuses
    assert refused['baseline_a'] == -0.02 and refused['lambda_bar'] == 0.35
    assert not EV.d_core(fake_c([0.2, 0.4999999]), True)['refused']
    assert 'Ghat interval contains 0' in EV.d_core(fake_c([0.2, 0.3], gi=(-0.01, 0.0)), True)['reasons']
    assert not EV.d_core(fake_c([0.2, 0.3], gi=(-0.01, 0.0)), False)['refused']     # per world: first two rules only
    assert EV.d_core(fake_c([0.2, 0.3], refused=True), False)['reasons'] == ['C refused']
    d = EV.d_core(fake_c([0.2, 0.3]), True)
    assert abs(d['lambda_bar'] - 0.25) < 1e-15 and abs(d['tau_hat'] + 0.02 / 0.75) < 1e-15
    assert abs(d['baseline_b'] + 0.02 / (1 - 0.15)) < 1e-15 and d['baseline_a'] == -0.02


# ---------------------------------------------------------------- B

def b_unit(W=1):
    u = make_unit(W=W, seed=8)
    return u, EV.visible(u)


def test_B_controls_strata_and_counts():
    u, vu = b_unit()
    z = u['masks']['Q'][0]
    E, _, _, far = EV.split(z)
    exposed = np.flatnonzero(E)
    res = EV.method_B(vu, np.array([True]), 'Q')
    r = res['worlds'][0]
    assert r['answered'] and r['controls'] == 32 and r['controls_per_stratum'] == [8, 8, 8, 8]
    corr = u['corr'][0]
    for v in np.flatnonzero(far & (S.STRATA_LAYOUT == 0)):           # stratum 0: every far unit close to an exposed unit
        corr[v, exposed[-1]] = corr[exposed[-1], v] = 0.5
    r = EV.method_B(EV.visible(u), np.array([True]), 'Q')['worlds'][0]
    assert r['controls'] == 24 and r['controls_per_stratum'][0] == 0 and not r['answered'] and r['Ghat_B'] is None
    u, vu = b_unit()
    corr = u['corr'][0]
    for s in range(4):                                               # keep two controls per stratum: 8 controls, answers
        fs = np.flatnonzero(far & (S.STRATA_LAYOUT == s))
        for v in fs[2:]:
            corr[v, exposed[0]] = corr[exposed[0], v] = 0.3          # 0.3 is not below 0.3
    r = EV.method_B(EV.visible(u), np.array([True]), 'Q')['worlds'][0]
    assert r['controls'] == 8 and r['answered']
    D = u['loss']['Q'][0] - u['loss']['F'][0]
    K = EV.controls(z, u['corr'][0])
    assert r['Ghat_B'] == EV.gm(D, E) - EV.gm(D, K)
    v = np.flatnonzero(far & (S.STRATA_LAYOUT == 3))[1]
    corr[v, exposed[0]] = corr[exposed[0], v] = 0.31
    r = EV.method_B(EV.visible(u), np.array([True]), 'Q')['worlds'][0]
    assert r['controls'] == 7 and not r['answered']


def test_B_same_strata_weights_and_unit_refusal():
    u, _ = b_unit()
    z = u['masks']['Q'][0]
    E, _, _, far = EV.split(z)
    corr = u['corr'][0]
    fs0 = np.flatnonzero(far & (S.STRATA_LAYOUT == 0))
    for v in fs0[1:]:                                                # stratum 0 keeps one control, the others eight
        corr[v, np.flatnonzero(E)[0]] = corr[np.flatnonzero(E)[0], v] = 0.9
    u['loss']['Q'][0, fs0[0]] += 0.5                                 # the lone control of stratum 0 carries a large change
    r = EV.method_B(EV.visible(u), np.array([True]), 'Q')['worlds'][0]
    K = EV.controls(z, corr)
    D = u['loss']['Q'][0] - u['loss']['F'][0]
    strat = np.mean([D[K & (S.STRATA_LAYOUT == s)].mean() for s in range(4)])
    assert abs(r['Ghat_B'] - (EV.gm(D, E) - strat)) < 1e-15 and abs(strat - D[K].mean()) > 0.01
    with pytest.raises(EV.EvaluationError):
        EV.method_B(EV.visible(u), np.array([True]), 'Z')
    u4 = make_unit(W=4, seed=9)
    for i in (2, 3):                                                 # two of four worlds without controls
        E, _, _, far = EV.split(u4['masks']['Q'][i])
        for v in np.flatnonzero(far):
            u4['corr'][i][v, np.flatnonzero(E)[0]] = u4['corr'][i][np.flatnonzero(E)[0], v] = 0.9
    b = EV.method_B(EV.visible(u4), np.ones(4, bool), 'Q')
    assert b['worlds_answering'] == 2 and not b['refused']           # half answer: the unit answers
    b = EV.method_B(EV.visible(u4), np.array([True, False, True, True]), 'Q')
    assert b['worlds_included'] == 3 and b['worlds_answering'] == 1 and b['refused']


# ---------------------------------------------------------------- A

def test_A_needs_no_reference_model_and_meets_the_identity(small_draws):
    u = make_unit(noise=0.02, phi=0.002 * (np.arange(64) % 4), seed=12)
    inc = EV.inclusion(u)
    a = EV.method_A(EV.visible(u), inc['Z'] & inc['Z_complement'])
    u2 = dict(u, loss=dict(u['loss'], F=u['loss']['F'] + np.random.default_rng(0).random((8, 64))))
    a2 = EV.method_A(EV.visible(u2), inc['Z'] & inc['Z_complement'])
    assert [r['Ghat_pair'] for r in a['worlds']] == [r['Ghat_pair'] for r in a2['worlds']]
    assert [r['Ghat_Z'] for r in a['worlds']] != [r['Ghat_Z'] for r in a2['worlds']]
    res, pw = EV.score_A(a, u, EV.world_index('usgs', 8))           # checks Ghat_pair - tau_pair = -sigma_X_pair per world
    assert res['worlds'] == 8 and len(pw) == 8 and res['recovery_interval'] is not None


# ---------------------------------------------------------------- per-world audits

def test_pair_bootstrap_identity_layouts_and_sharing(small_draws):
    u = make_unit(noise=0.01, seed=13)
    vu = EV.visible(u)
    for p, sizes in (('Z', (8, 0)), ('Q', (4, 4))):
        z = u['masks'][p][0]
        lay = EV.pair_layout(z)
        assert all((len(e), len(q)) == sizes for e, _, q in lay)
        ident = [(np.arange(len(e))[None, :], np.arange(len(q))[None, :] if len(q) else None) for e, _, q in lay]
        D = u['loss'][p][0] - u['loss']['F'][0]
        assert abs(EV.ghat_pair_draws(D, lay, ident)[0] - EV.ghat(vu, 0, p)) < 1e-15
    lays = [EV.pair_layout(u['masks'][p][0]) for p in EV.GROUPS['half_pooled']]
    a = EV.pair_positions('usgs', 0, 'half_pooled', lays)
    b = EV.pair_positions('usgs', 0, 'half_pooled', lays)
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b))
    with pytest.raises(EV.EvaluationError):
        EV.pair_positions('usgs', 0, 'half_pooled', [EV.pair_layout(u['masks']['Z'][0]), EV.pair_layout(u['masks']['Q'][0])])
    wg = EV.world_ghat(vu, EV.inclusion(u), 'half_pooled', 'usgs')
    assert set(wg) == set(range(8)) and all(g['interval'][0] <= g['Ghat'] <= g['interval'][1] for g in wg.values())
    assert all(g['comp'][0:3].sum() == 96 for g in wg.values())     # three trainings x 32 exposed units
    other = EV.pair_positions('usgs', 1, 'half_pooled', lays)        # seeded by the world's position in the domain
    assert not np.array_equal(a[0][0], other[0][0])


# ---------------------------------------------------------------- folds and resampling

def test_folds_for_three_and_for_two_domains():
    f3 = EV.fold_list(EV.DOMAINS)
    dom = {f['name']: f for f in f3 if f['kind'] == 'domain'}
    assert dom['usgs']['role'] == dom['ghcn']['role'] == 'confirmatory' and dom['wikipedia']['role'] == 'exploratory'
    assert sorted(dom['usgs']['cal']) == sorted((f, d) for f in EV.FAMILIES for d in ('wikipedia', 'ghcn'))
    assert sum(f['kind'] == 'unit' for f in f3) == 12 and all(len(f['cal']) == 11 for f in f3 if f['kind'] == 'unit')
    fam = [f for f in f3 if f['kind'] == 'family']
    assert len(fam) == 4 and all(len(f['held']) == 3 and len(f['cal']) == 9 and all(c[0] != f['name'] for c in f['cal']) for f in fam)
    same = [f for f in f3 if f['kind'] == 'same_family']
    assert len(same) == 12 and all(len(f['cal']) == 2 and all(c[0] == f['held'][0][0] for c in f['cal']) for f in same)
    f2 = EV.fold_list(('wikipedia', 'usgs'))
    d2 = {f['name']: f for f in f2 if f['kind'] == 'domain'}
    assert set(d2) == {'wikipedia', 'usgs'} and sorted(d2['usgs']['cal']) == sorted((f, 'wikipedia') for f in EV.FAMILIES)
    assert all(len(f['cal']) == 1 for f in f2 if f['kind'] == 'same_family')


def test_joint_world_resampling_and_eight_worlds(small_draws):
    i8 = EV.world_index('usgs', 8)
    assert i8.shape == (400, 8) and i8.max() <= 7
    assert np.array_equal(i8, EV.world_index('usgs', 8)) and not np.array_equal(i8, EV.world_index('ghcn', 8))
    a, b = make_unit(family='chronos2', seed=14, noise=0.01), make_unit(family='tirex', seed=14, noise=0.01)
    ta = EV.pooled_truth(a, EV.inclusion(a), 'Z', i8)
    tb = EV.pooled_truth(b, EV.inclusion(b), 'Z', i8)
    assert np.array_equal(ta['draws']['tau'], tb['draws']['tau'])


# ---------------------------------------------------------------- information isolation

def outputs(u, cals, index):
    vu, inc = EV.visible(u), EV.inclusion(u)
    c = EV.method_C(vu, inc, 'Z', cals, index)
    d = EV.method_D(c)
    b = EV.method_B(vu, inc['Q'], 'Q')
    a = EV.method_A(vu, inc['Z'] & inc['Z_complement'])
    wg = EV.world_ghat(vu, inc, 'Q', 'usgs')
    pw = EV.per_world_cd(wg, cals)
    return json.dumps(EV.clean(dict(c=c, d=d, b=b, a=a, wg=wg, pw={k: v for k, v in pw.items()})), sort_keys=True)


def test_methods_do_not_depend_on_the_held_out_control_losses(small_draws):
    u = make_unit(noise=0.01, phi=0.002 * (np.arange(64) % 3), seed=15)
    cals = [(f'c{k}', EV.calibration(make_unit(family=f, domain='wikipedia', seed=30 + k, noise=0.01), 'Z')) for k, f in enumerate(EV.FAMILIES)]
    index = EV.world_index('usgs', 8)
    before = outputs(u, cals, index)
    t0 = EV.pooled_truth(u, EV.inclusion(u), 'Z', index)['point']['tau']
    u2 = dict(u, loss=dict(u['loss'], C=np.random.default_rng(1).random((8, 64)) + 3.0))
    assert outputs(u2, cals, index) == before
    assert EV.pooled_truth(u2, EV.inclusion(u2), 'Z', index)['point']['tau'] != t0


# ---------------------------------------------------------------- end to end on synthetic unit tables

def write_units(root, domains, W=8, lam_b=LAM_B, zero=()):
    import hashlib
    for d in domains:
        for k, f in enumerate(EV.FAMILIES):
            if (f, d) in zero:
                u = zero_effect_unit(family=f, domain=d, W=W, seed=100 * EV.DOMAIN_CODE[d] + k)
            else:
                u = make_unit(family=f, domain=d, W=W, seed=100 * EV.DOMAIN_CODE[d] + k, noise=0.004, lam_b=lam_b,
                              phi=0.001 * (np.arange(64) % 2), shift=k)
            buf = io.BytesIO()
            np.savez(buf, **EV.unit_arrays(u))
            npz, side = EV.unit_paths(root, d, f)
            npz.parent.mkdir(parents=True, exist_ok=True)
            npz.write_bytes(buf.getvalue())
            side.write_text(json.dumps(dict(status=EV.UNIT_STATUS, domain=d, family=f, worlds=u['worlds'],
                                            unit_sha256=hashlib.sha256(buf.getvalue()).hexdigest())))


def test_evaluate_end_to_end_three_domains_writes_once(tmp_path, monkeypatch, small_draws):
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    monkeypatch.setattr(EV, 'DOMAINS_OVERRIDE', EV.DOMAINS)
    write_units(tmp_path / 'units', EV.DOMAINS)
    out = tmp_path / 'out'
    EV.main(['--evaluate', '--units-root', str(tmp_path / 'units'), '--out-dir', str(out)])
    res = json.loads((out / 'RESULT.json').read_text())
    assert res['status'].endswith('_test_mode') and res['domains'] == list(EV.DOMAINS)
    assert set(res['readings']) == {'usgs', 'ghcn'}
    r = res['readings']['usgs']
    assert set(r) == {'domain', 'A', 'B', 'C', 'D'} and isinstance(r['D']['established'], bool)
    assert res['CD']['domain']['usgs']['role'] == 'confirmatory' and res['CD']['domain']['wikipedia']['role'] == 'exploratory'
    assert set(res['CD']) == {'domain', 'unit', 'family', 'same_family'}
    g = res['CD']['domain']['usgs']['groups']
    assert set(g) == set(EV.CD_GROUPS) and set(g['Z']) == {f'{f}:usgs' for f in EV.FAMILIES}
    sm = res['CD']['domain']['usgs']['summary']['Z']
    assert sm['units'] == 4 and sm['C_refused'] + sm['not_evaluable'] + sm['C_covered'] <= 4
    one = g['Z']['chronos2:usgs']
    assert one['C_method']['composition'][6] == 0 and one['per_world']['worlds'] == 8
    assert all(not k.startswith('_') for k in one['C_method'])
    rows = (out / 'PER_WORLD.csv').read_text().splitlines()
    assert len(rows) > 100
    with pytest.raises(EV.EvaluationError):
        EV.evaluate(tmp_path / 'units', out)


def test_evaluate_single_station_domain(tmp_path, monkeypatch, small_draws):
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    monkeypatch.setattr(EV, 'DOMAINS_OVERRIDE', ('wikipedia', 'ghcn'))
    write_units(tmp_path / 'units', ('wikipedia', 'ghcn'))
    res = EV.evaluate(tmp_path / 'units', tmp_path / 'out')
    assert set(res['readings']) == {'ghcn'}
    assert sorted(res['CD']['domain']['ghcn']['calibration']) == sorted(f'{f}:wikipedia' for f in EV.FAMILIES)


def test_one_world_gives_no_interval_judgment(small_draws):
    """Boundary case 1: a single answering (or included) world. B reports its point values but no interval and cannot count
    as reducing the bias; C and D refuse; A gives no recovery interval."""
    u = make_unit(seed=41, noise=0.002)
    index = EV.world_index('usgs', 8)
    one = np.zeros(8, dtype=bool)
    one[3] = True
    b = EV.method_B(EV.visible(u), one, 'Q')
    rb, _ = EV.score_B(b, u, one, index)
    assert not b['refused'] and rb['worlds_answering'] == 1 and abs(rb['error_B']) < abs(rb['error_baseline'])
    assert rb['abs_error_difference'] is None and rb['reduces_bias'] is False and rb['interval_reading'].startswith('not evaluable')
    two = one.copy()
    two[5] = True
    rb2, _ = EV.score_B(EV.method_B(EV.visible(u), two, 'Q'), u, two, index)
    assert rb2['abs_error_difference']['interval'] is not None and rb2['abs_error_difference']['draws_valid'] > 0
    inc = {p: v & one for p, v in EV.inclusion(u).items()}
    cals = [(f'c{k}', EV.calibration(make_unit(family=f, domain='wikipedia', seed=50 + k), 'Z')) for k, f in enumerate(EV.FAMILIES)]
    c = EV.method_C(EV.visible(u), inc, 'Z', cals, index)
    d = EV.method_D(c)
    assert c['worlds'] == 1 and c['refused'] and '1 world(s) for the world bootstrap (at least 2)' in c['reasons'] and c['interval'] is None
    assert d['refused'] and d['tau_hat'] is None
    ra, _ = EV.score_A(EV.method_A(EV.visible(u), one), u, index)
    assert ra['worlds'] == 1 and ra['recovery_interval'] is None and ra['interval_reading'].startswith('not evaluable')
    record_case('1_one_effective_world', dict(B=rb, B_two_worlds=dict(reduces_bias=rb2['reduces_bias'], abs_error_difference=rb2['abs_error_difference']),
                                              C=dict(refused=c['refused'], reasons=c['reasons'], interval=c['interval']),
                                              D=dict(refused=d['refused'], reasons=d['reasons'], tau_hat=d['tau_hat']), A=ra))


def test_refused_D_leaves_no_estimate_in_the_outputs(tmp_path, monkeypatch, small_draws):
    """Boundary case 2: lambda_sib = 0.6 in every bin of every unit, so lambda_X = 0.6 for Z and the three pooled policies
    (no far units; under Q the far units dilute it). C answers (lambda_hi < 1); D refuses, and RESULT.json and PER_WORLD.csv
    carry no D estimate and no D error for these groups; the baselines stay."""
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    monkeypatch.setattr(EV, 'DOMAINS_OVERRIDE', ('wikipedia', 'usgs'))
    write_units(tmp_path / 'units', ('wikipedia', 'usgs'), lam_b=(0.6, 0.6, 0.6))
    EV.evaluate(tmp_path / 'units', tmp_path / 'out')
    res = json.loads((tmp_path / 'out' / 'RESULT.json').read_text())
    for kind in res['CD'].values():
        for fold in kind.values():
            for g in ('Z', 'half_pooled'):
                for r in fold['groups'][g].values():
                    if 'C_method' not in r:
                        continue
                    assert r['D_method']['refused'] and r['D_method']['tau_hat'] is None
                    assert r['D']['answered'] is False and r['D']['error'] is None and r['D']['error_abs'] is None
                    assert 'error_interval' not in r['D'] and 'error_from_background' not in r['D'] and 'degradation' not in r['D']
                    assert r['per_world']['D_answering'] == 0
    one = res['CD']['domain']['usgs']['groups']['Z']['chronos2:usgs']
    assert not one['C_method']['refused'] and one['D']['error_baseline_a'] is not None and one['D_method']['baseline_a'] is not None
    assert res['readings']['usgs']['D']['answering'] == [] and res['readings']['usgs']['D']['established'] is False
    rows = list(csv.DictReader(io.StringIO((tmp_path / 'out' / 'PER_WORLD.csv').read_text())))
    cd = [r for r in rows if r['section'] == 'C/D' and r['group'] in ('Z', 'half_pooled')]
    assert cd and all(r['D_refused'] == 'True' and r['tau_hat'] == '' and r['error_D'] == '' and r['error_abs_D'] == '' for r in cd)
    assert all(r['error_baseline_a'] != '' for r in cd)
    record_case('2_refused_D', dict(D_method=one['D_method'], D=one['D'], C_lambda=dict(lo=one['C_method']['lambda_lo'], hi=one['C_method']['lambda_hi']),
                                    per_world_row={k: cd[0][k] for k in ('fold', 'group', 'family', 'world', 'D_refused', 'D_reasons', 'tau_hat',
                                                                        'error_abs_D', 'error_D', 'error_baseline_a')}))


def test_zero_true_effect_keeps_the_evaluation_going(tmp_path, monkeypatch, small_draws):
    """Boundary case 3: tau = 0 exactly in one unit. The evaluation writes every result; for that unit relative errors,
    ratios and relative widths are undefined, coverage and absolute errors stay; D counts it as answering with an undefined
    relative error, apart from refusals."""
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    monkeypatch.setattr(EV, 'DOMAINS_OVERRIDE', ('wikipedia', 'usgs'))
    write_units(tmp_path / 'units', ('wikipedia', 'usgs'), zero={('chronos2', 'usgs')})
    res = EV.evaluate(tmp_path / 'units', tmp_path / 'out')
    res = json.loads((tmp_path / 'out' / 'RESULT.json').read_text())
    r = res['CD']['domain']['usgs']['groups']['Z']['chronos2:usgs']
    assert r['D']['tau'] == 0.0 and r['D']['answered'] and r['D']['error'] is None and r['D']['relative_error_defined'] is False
    assert r['D']['error_signed'] == r['D']['error_abs'] > 0 and r['D']['error_from_background'] is None
    assert r['D']['error_signed_from_background'] == 0.0 and r['D']['error_signed_from_lambda_transfer'] == r['D']['error_signed']
    assert r['D']['error_interval'] is None and r['D']['error_interval_baseline_a'] is None
    assert r['C']['covered'] is False and r['C']['relative_width'] is None
    sm = res['CD']['domain']['usgs']['summary']['Z']
    assert sm['D_relative_error_undefined'] == 1 and sm['D_answering'] == 4 and sm['D_refused'] == 0
    rd = res['readings']['usgs']['D']
    assert rd['answering_relative_error_undefined'] == ['chronos2'] and 'chronos2' not in rd['answering'] and 'chronos2' not in rd['refusing']
    a, b = res['A']['usgs']['chronos2'], res['B']['Q']['usgs']['chronos2']
    assert a['recovery'] is None and a['all_signs_agree'] is False and a['mean_abs_error_pair'] is None and a['error_abs_pair'] > 0
    assert b['error_B'] is None and b['relative_error_defined'] is False and b['reduces_bias'] is False and b['error_abs_B'] == 0.0
    pw = r['per_world']
    assert pw['D_relative_error_undefined'] == 8 and pw['D_mean_abs_error'] is None and pw['C_mean_relative_width'] is None
    rows = [x for x in csv.DictReader(io.StringIO((tmp_path / 'out' / 'PER_WORLD.csv').read_text()))
            if x['section'] == 'C/D' and x['family'] == 'chronos2' and x['domain'] == 'usgs' and x['fold'] == 'domain:usgs' and x['group'] == 'Z']
    assert len(rows) == 8 and all(x['error_D'] == '' and float(x['error_abs_D']) >= 0 and x['error_signed_D'] != ''
                                  and x['C_covered'] in ('True', 'False') for x in rows)
    record_case('3_zero_true_effect', dict(D=r['D'], C=r['C'], per_world=pw, fold_summary=sm, reading_D=rd, A=a,
                                           B={k: b[k] for k in ('Ghat_B', 'Ghat', 'tau', 'error_abs_B', 'error_B', 'relative_error_defined',
                                                                'reduces_bias')}))


def cancelling_unit():
    """Two worlds whose true effects cancel: exposed units +0.25 in world 1 and -0.25 in world 2, siblings 0 and +0.125;
    C = F; losses on a 2^-10 grid, so every difference is exact and the pooled tau is exactly 0."""
    u = make_unit(W=2, seed=60)
    F = np.round(u['loss']['F'] * 1024) / 1024
    u['loss']['F'], u['loss']['C'] = F, F.copy()
    for p in EV.POLICIES:
        for i, (e, s) in enumerate(((0.25, 0.0), (-0.25, 0.125))):
            E, _, sib, _ = EV.split(u['masks'][p][i])
            u['loss'][p][i] = F[i] + np.where(E, e, np.where(sib, s, 0.0))
    return u


def test_cancelling_worlds_leave_relative_quantities_and_their_intervals_undefined(small_draws):
    """Boundary case 5: world effects +0.25 and -0.25, pooled tau = 0. Ratios, relative errors and every interval of them
    are empty; errors are reported signed and as absolute values (non-negative)."""
    u = cancelling_unit()
    index = EV.world_index('usgs', 2)
    inc = EV.inclusion(u)
    ra, _ = EV.score_A(EV.method_A(EV.visible(u), inc['Z'] & inc['Z_complement']), u, index)
    assert ra['tau_pair'] == 0.0 and ra['recovery'] is None and ra['recovery_interval'] is None
    assert ra['error_signed_pair'] == -0.0625 and ra['error_abs_pair'] == 0.0625 and ra['mean_abs_error_pair'] is None
    assert ra['abs_error_difference'] is None and ra['all_signs_agree'] is True
    rb, _ = EV.score_B(EV.method_B(EV.visible(u), inc['Q'], 'Q'), u, inc['Q'], index)
    assert rb['tau'] == 0.0 and rb['error_B'] is None and rb['error_baseline'] is None and rb['abs_error_difference'] is None
    assert rb['reduces_bias'] is False and rb['error_abs_B'] >= 0 and rb['error_abs_baseline'] == abs(rb['error_signed_baseline']) > 0
    cals = [(f'c{k}', EV.calibration(make_unit(family=f, domain='wikipedia', seed=70 + k), 'Z')) for k, f in enumerate(EV.FAMILIES)]
    c = EV.method_C(EV.visible(u), inc, 'Z', cals, index)
    d = EV.method_D(c)
    t = EV.pooled_truth(u, inc, 'Z', index)
    sc, (sd, _) = EV.score_C(c, t), EV.score_D(d, c, t)
    assert t['point']['tau'] == 0.0 and sc['relative_width'] is None and sc['covered'] in (True, False)
    assert sd['error_baseline_a'] is None and sd['error_interval_baseline_a'] is None
    assert sd['error_signed_baseline_a'] == -0.0625 and sd['error_abs_baseline_a'] == 0.0625
    assert d['refused'] and sd['error'] is None and sd['error_abs'] is None      # Ghat interval [-0.375, 0.25] contains 0
    record_case('5_cancelling_worlds', dict(A=ra, B={k: rb[k] for k in ('tau', 'Ghat_B', 'Ghat', 'error_signed_B', 'error_abs_B', 'error_B',
                                                                     'error_signed_baseline', 'error_abs_baseline', 'error_baseline',
                                                                     'abs_error_difference', 'reduces_bias')},
                                            C=dict(score=sc, Ghat_interval=c['Ghat_interval']), D=dict(method=d, score=sd)))


def test_sidecar_sessions_must_match_the_analysis_result(tmp_path, monkeypatch):
    """The sidecar lists exactly the sessions of its RESULT.json: one session (8 worlds) is accepted as listed; a missing or
    an additional session is refused."""
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    write_units(tmp_path / 'units', ('usgs',))
    npz, side = EV.unit_paths(tmp_path / 'units', 'usgs', 'tirex')
    ver = tmp_path / 'tirex_usgs_a_verification.json'
    ver.write_text('{"session": "tirex_usgs_a"}')
    res = tmp_path / 'RESULT.json'
    res.write_text(json.dumps(dict(engineering={'tirex_usgs_a': dict(verification_record=dict(path=str(ver), sha256=EV.file_sha(ver)))})))
    rec = tmp_path / 'RECORDS.csv'
    rec.write_text('world\n')
    meta = json.loads(side.read_text())
    meta.update(analysis_result=dict(path=str(res), sha256=EV.file_sha(res)), records_csv=dict(path=str(rec), sha256=EV.file_sha(rec)),
                verification_records=[dict(session='tirex_usgs_a', path=str(ver), sha256=EV.file_sha(ver))])
    side.write_text(json.dumps(meta))
    EV.load_unit(tmp_path / 'units', 'usgs', 'tirex')
    extra = dict(meta, verification_records=meta['verification_records'] + [dict(session='tirex_usgs_b', path=str(ver), sha256=EV.file_sha(ver))])
    side.write_text(json.dumps(extra))
    with pytest.raises(EV.EvaluationError, match='exactly the sessions'):
        EV.load_unit(tmp_path / 'units', 'usgs', 'tirex')
    side.write_text(json.dumps(dict(meta, verification_records=[])))
    with pytest.raises(EV.EvaluationError, match='exactly the sessions'):
        EV.load_unit(tmp_path / 'units', 'usgs', 'tirex')


def test_evaluate_without_a_station_domain_is_descriptive(tmp_path, monkeypatch, small_draws):
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    monkeypatch.setattr(EV, 'DOMAINS_OVERRIDE', ('wikipedia',))
    write_units(tmp_path / 'units', ('wikipedia',))
    res = EV.evaluate(tmp_path / 'units', tmp_path / 'out')
    assert res['readings'] == {} and res['CD']['domain']['wikipedia']['calibration'] == []
    one = res['CD']['domain']['wikipedia']['groups']['Z']['chronos2:wikipedia']
    assert one['C_method']['refused'] and '0 calibration units with a transferred ratio' in one['C_method']['reasons']
    assert all(len(f['calibration']) == 3 for f in res['CD']['unit'].values())


def test_station_rule_decides_the_domains(monkeypatch):
    """Until the second attempt has started: the single-domain rule, as in v02."""
    import station_domain_set_v01 as SD
    import station_domains_v02 as DS
    monkeypatch.setattr(DS, 'started', lambda root=None: False)
    for in_force, case, cont, expected in ((False, None, ('usgs', 'ghcn'), EV.DOMAINS), (True, 'A', ('usgs', 'ghcn'), EV.DOMAINS),
                                           (True, 'B', ('ghcn',), ('wikipedia', 'ghcn')), (True, 'C', None, ('wikipedia',)),
                                           (True, 'both_stopped', None, ('wikipedia',))):
        monkeypatch.setattr(SD, 'in_force', lambda root=None, v=in_force: v)
        monkeypatch.setattr(SD, 'gate_record', lambda root=None, c=case: dict(case=c))
        def cont_fn(root=None, c=cont):
            if c is None:
                raise RuntimeError('The gate decided case C')
            return c
        monkeypatch.setattr(SD, 'continuing_domains', cont_fn)
        domains, rule = EV.domains_in_force()
        assert domains == expected and rule['continuing'] == [d for d in expected if d != 'wikipedia']
        assert rule['in_force'] is in_force and rule.get('case') == case


def test_second_attempt_decides_the_domains(monkeypatch):
    """Once the second attempt has started: every station domain decided, the admitted ones enter."""
    import station_domains_v02 as DS
    monkeypatch.setattr(DS, 'started', lambda root=None: True)
    for decided, expected in ((dict(usgs='admitted', ghcn='admitted'), EV.DOMAINS), (dict(usgs='admitted', ghcn='stopped'), ('wikipedia', 'usgs')),
                              (dict(usgs='stopped', ghcn='admitted'), ('wikipedia', 'ghcn')), (dict(usgs='stopped', ghcn='stopped'), ('wikipedia',))):
        monkeypatch.setattr(DS.SA, 'decisions', lambda root=None, d=decided: dict(d))
        domains, rule = EV.domains_in_force()
        assert domains == expected and rule == dict(second_attempt=True, decisions=decided, continuing=[d for d in expected if d != 'wikipedia'])
    for decided, missing in ((dict(usgs='admitted', ghcn=None), 'ghcn'), (dict(usgs=None, ghcn=None), 'usgs, ghcn')):
        monkeypatch.setattr(DS.SA, 'decisions', lambda root=None, d=decided: dict(d))
        with pytest.raises(RuntimeError, match='without an admission or a stop record: ' + missing):
            EV.domains_in_force()


def test_v03_is_v02_with_the_station_domain_set_of_the_second_attempt():
    """The two evaluation scripts differ in their names, in DEPENDENCIES, in domains_in_force and in the head of the
    docstring only: every method, formula, threshold, holdout, reading and seed is unchanged."""
    import ast
    old, new = (ROOT / 'scripts/evaluate_auditor_methods_v02.py').read_text(), (ROOT / 'scripts/evaluate_auditor_methods_v03.py').read_text()
    for a, b in (('evaluate_auditor_methods_v02', 'evaluate_auditor_methods_v03'), ('auditor_methods_evaluation_freeze_record_v02', 'auditor_methods_evaluation_freeze_record_v03'),
                 ('auditor_methods_evaluation_v02', 'auditor_methods_evaluation_v03'), ('auditor_units_v02', 'auditor_units_v03'),
                 ('evidence/auditor_methods_v02', 'evidence/auditor_methods_v03')):
        old = old.replace(a, b)

    def parts(text):
        tree = ast.parse(text)
        out = {}
        for node in tree.body[1:]:                                         # the module docstring apart
            names = [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else [getattr(t, 'id', None) for t in getattr(node, 'targets', [])]
            key = names[0] if names and names[0] else f'line_{len(out)}'
            out[key] = ast.get_source_segment(text, node)
        return out
    a, b = parts(old), parts(new)
    assert list(a) == list(b)
    assert sorted(k for k in a if a[k] != b[k]) == ['DEPENDENCIES', 'domains_in_force']
    assert set(EV.DEPENDENCIES) - {'scripts/station_domains_v02.py', 'scripts/station_second_attempt_v01.py'} == {
        'scripts/analyze_tpami_main_wiki_v01.py', 'scripts/score_tpami_wiki_v01.py', 'scripts/tpami_policies_v01.py',
        'scripts/analyze_tpami_domain_v01.py', 'scripts/station_domain_set_v01.py'}
    v02, v03 = (json.loads((ROOT / f'protocol/auditor_methods_evaluation_{v}.json').read_text()) for v in ('v02', 'v03'))
    same = [k for k in v02 if k not in ('protocol_id', 'status', 'date', 'lock', 'domain_set', 'data', 'outputs', 'implementation', 'frozen_utc')]
    assert all(v02[k] == v03[k] for k in same) and {'decisions_2026_11_18', 'units', 'holdouts', 'metric', 'visibility', 'notation', 'pooling', 'similarity_bins',
                                                    'methods', 'per_world_audit', 'minimum_worlds', 'zero_truth', 'readings', 'bootstrap', 'isolation', 'errors'} <= set(same)
    assert v03['lock']['rule'] == v02['lock']['rule'] and v03['lock']['station_run_freeze'] == v02['lock']['station_run_freeze']


def test_unit_tables_are_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    write_units(tmp_path / 'units', ('usgs',))
    u, prov = EV.load_unit(tmp_path / 'units', 'usgs', 'tirex')
    assert prov['sha256'] and len(u['worlds']) == 8
    npz, _ = EV.unit_paths(tmp_path / 'units', 'usgs', 'tirex')
    npz.write_bytes(npz.read_bytes() + b'x')
    with pytest.raises(EV.EvaluationError):
        EV.load_unit(tmp_path / 'units', 'usgs', 'tirex')
    bad = make_unit()
    bad['loss']['Q'][0, :5] = np.nan
    with pytest.raises(EV.EvaluationError):
        EV.validate_unit(bad)


def test_outside_the_test_mode_the_freeze_and_default_folders_are_required(tmp_path):
    assert not EV.TEST_MODE
    with pytest.raises(EV.EvaluationError):
        EV.evaluate(tmp_path / 'units', tmp_path / 'out')
    with pytest.raises(EV.EvaluationError):
        EV.extract('usgs', 'tirex', tmp_path / 'units')
    if not EV.FREEZE_RECORD.exists():
        with pytest.raises(EV.EvaluationError):
            EV.verify_frozen()


# ---------------------------------------------------------------- extraction from verified station exports

pytestmark_extract = pytest.mark.skipif(not (REHEARSAL / 'manifest.json').exists(), reason='GHCN rehearsal worlds not present')


def analysis_outputs(root, result, rows, b1, keep):
    out = root / DOMAIN / FAMILY
    AD.write_outputs(out, json.loads(json.dumps(result)), rows, b1, keep)
    return out


@pytestmark_extract
def test_extract_station_unit_matches_the_records(env, dom, W, analysis, tmp_path, monkeypatch):
    result, rows, keep, sess, b1 = analysis
    analysis_outputs(tmp_path / 'ev', result, rows, b1, keep)
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    monkeypatch.setitem(EV.EVIDENCE, DOMAIN, tmp_path / 'ev' / DOMAIN)
    meta = EV.extract(DOMAIN, FAMILY, tmp_path / 'units')
    assert meta['check_against_records']['values_checked'] == len(W) * (3 * 8 + 3 * 9)   # sigma_far only with far units
    assert meta['check_against_records']['max_relative_difference'] == 0.0
    u, _ = EV.load_unit(tmp_path / 'units', DOMAIN, FAMILY)
    for i, w in enumerate(u['worlds']):
        for m in ('F', 'C', 'Q'):
            assert np.array_equal(u['loss'][m][i], AD.losses_of(synth(w, m, W[w]), W[w])['scaled_mae'][0])
        assert np.array_equal(u['corr'][i], W[w]['corr']) and np.array_equal(u['masks']['Z'][i], W[w]['masks']['Z'])
    with pytest.raises(EV.EvaluationError):
        EV.extract(DOMAIN, FAMILY, tmp_path / 'units')                 # written once


@pytestmark_extract
def test_extract_refuses_records_that_differ(env, dom, W, analysis, tmp_path, monkeypatch):
    result, rows, keep, sess, b1 = analysis
    out = analysis_outputs(tmp_path / 'ev', result, rows, b1, keep)
    table = list(csv.reader(io.StringIO((out / 'RECORDS.csv').read_text())))
    head = table[0]
    k = next(j for j, row in enumerate(table[1:], 1)
             if row[head.index('metric')] == 'scaled_mae' and row[head.index('policy')] == 'Z' and row[head.index('scope')] == 'overall')
    t = head.index('tau')
    table[k][t] = repr(float(table[k][t]) * (1 + 1e-9))
    buf = io.StringIO()
    csv.writer(buf, lineterminator='\n').writerows(table)
    (out / 'RECORDS.csv').write_text(buf.getvalue())
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    monkeypatch.setitem(EV.EVIDENCE, DOMAIN, tmp_path / 'ev' / DOMAIN)
    with pytest.raises(EV.EvaluationError, match='Record quantity differs'):
        EV.extract(DOMAIN, FAMILY, tmp_path / 'units')


@pytestmark_extract
def test_extract_keeps_nonfinite_jobs_out(env, dom, W, tmp_path, monkeypatch):
    bad = (f'train_{FAMILY}_{DOMAIN}_world_10_Q',)
    sess = write_sessions(tmp_path / 'runs', FAMILY, W, env['design'], dom, nonfinite=bad)
    result, rows, b1, keep = AD.analyze(DOMAIN, FAMILY, sess[0][0], sess[1][0])
    analysis_outputs(tmp_path / 'ev', result, rows, b1, keep)
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    monkeypatch.setitem(EV.EVIDENCE, DOMAIN, tmp_path / 'ev' / DOMAIN)
    EV.extract(DOMAIN, FAMILY, tmp_path / 'units')
    u, _ = EV.load_unit(tmp_path / 'units', DOMAIN, FAMILY)
    i = u['worlds'].index('world_10')
    assert np.isnan(u['loss']['Q'][i]).all() and np.isfinite(u['loss']['L'][i]).all()
    inc = EV.inclusion(u)
    assert not inc['Q'][i] and inc['Q'].sum() == len(W) - 1 and inc['L'].all()


# ---------------------------------------------------------------- calibration against the frozen Wikipedia bins report

WIKI = ROOT / 'evidence/tpami_main_wiki_v01'


@pytest.mark.skipif(not (WIKI / 'chronos2' / 'RESULT.json').exists(), reason='Wikipedia evidence not present')
def test_calibration_equals_the_frozen_wikipedia_bins_report(tmp_path, monkeypatch):
    """Extraction from the verified Wikipedia exports (checked against RECORDS.csv), then the calibration summaries of Z
    and Q against the frozen analysis' bins report (all16): counts per bin exact, means and the pooled lambda_X within
    1e-12 relative."""
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    meta = EV.extract('wikipedia', 'chronos2', tmp_path / 'units')
    assert meta['check_against_records'] == dict(values_checked=16 * 51, max_relative_difference=0.0)
    u, _ = EV.load_unit(tmp_path / 'units', 'wikipedia', 'chronos2')
    res = json.loads((WIKI / 'chronos2' / 'RESULT.json').read_text())
    for g in ('Z', 'Q'):
        cal = EV.calibration(u, g)
        rows = res['bins']['scaled_mae'][g]['all16']['bins']
        for b, lab in enumerate(EV.BINS):
            assert rows[lab]['n_exposed'] == cal['n_exposed'][b] and rows[lab]['n_sib'] == cal['n_sib'][b]
            assert abs(cal['tau'][b] - rows[lab]['tau']['point']) <= 1e-12 * abs(rows[lab]['tau']['point'])
            assert abs(cal['sib'][b] - rows[lab]['sigma_sib']['point']) <= 1e-12 * abs(rows[lab]['sigma_sib']['point'])
        pooled = res['pooled']['scaled_mae'][g]['overall']['all16']['quantities']['lambda_X']['point']
        assert abs(cal['lambda_X'] - pooled) <= 1e-12 * abs(pooled)
    far = res['bins']['scaled_mae']['Q']['all16']['bins']
    nf = sum(far[l]['n_far'] for l in EV.BINS)
    fm = math.fsum(far[l]['n_far'] * far[l]['sigma_far']['point'] for l in EV.BINS) / nf
    cal = EV.calibration(u, 'Q')
    assert cal['n_far'] == nf and abs(cal['far'] - fm) <= 1e-12 * abs(fm)


@pytestmark_extract
def test_formal_load_rechecks_every_source_and_the_script(env, dom, W, tmp_path, monkeypatch):
    """Boundary case 4: a formal load (outside the test mode) recomputes the SHA-256 of the analysis result, the records and
    each session verification record named by the sidecar, and requires the extraction by this script; a changed
    verification record (a private copy written for this test) or another script hash is refused."""
    sess = write_sessions(tmp_path / 'runs', FAMILY, W, env['design'], dom)
    result, rows, b1, keep = AD.analyze(DOMAIN, FAMILY, sess[0][0], sess[1][0])
    analysis_outputs(tmp_path / 'ev', result, rows, b1, keep)
    monkeypatch.setattr(EV, 'TEST_MODE', True)
    monkeypatch.setitem(EV.EVIDENCE, DOMAIN, tmp_path / 'ev' / DOMAIN)
    EV.extract(DOMAIN, FAMILY, tmp_path / 'units')
    monkeypatch.setattr(EV, 'TEST_MODE', False)
    u, prov = EV.load_unit(tmp_path / 'units', DOMAIN, FAMILY)
    _, side = EV.unit_paths(tmp_path / 'units', DOMAIN, FAMILY)
    meta = json.loads(side.read_text())
    assert len(meta['verification_records']) == 2 and meta['script_sha256'] == EV.file_sha(EV.__file__)
    ver = Path(meta['verification_records'][1]['path'])
    original = ver.read_bytes()
    ver.write_bytes(original + b' ')
    with pytest.raises(EV.EvaluationError, match='verification record') as e1:
        EV.load_unit(tmp_path / 'units', DOMAIN, FAMILY)
    ver.write_bytes(original)
    EV.load_unit(tmp_path / 'units', DOMAIN, FAMILY)
    side.write_text(json.dumps(dict(meta, script_sha256='0' * 64)))
    with pytest.raises(EV.EvaluationError, match='another version of this script') as e2:
        EV.load_unit(tmp_path / 'units', DOMAIN, FAMILY)
    side.write_text(json.dumps({k: v for k, v in meta.items() if k != 'verification_records'}))
    with pytest.raises(EV.EvaluationError, match='without its sources') as e3:
        EV.load_unit(tmp_path / 'units', DOMAIN, FAMILY)
    record_case('4_formal_reload', dict(changed_verification_record=str(e1.value), other_script=str(e2.value),
                                        sources_missing=str(e3.value)))
    one = dict(meta, verification_records=meta['verification_records'][:1])     # two sessions in RESULT.json, one listed
    side.write_text(json.dumps(one))
    with pytest.raises(EV.EvaluationError, match='exactly the sessions') as e4:
        EV.load_unit(tmp_path / 'units', DOMAIN, FAMILY)
    side.write_text(json.dumps(meta))
    EV.load_unit(tmp_path / 'units', DOMAIN, FAMILY)
    record_case('6_sidecar_missing_session', dict(sessions_in_result=sorted(result['engineering']),
                                                  sessions_listed=[v['session'] for v in one['verification_records']], refused=str(e4.value)))
