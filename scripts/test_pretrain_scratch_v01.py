"""Tests of scripts/pretrain_scratch_v01.py (draft) on CPU with a small architecture and synthetic series: the plan and the
arms at the level of single slots (unique synthetic windows), zero-exposure replay, finite checks, strict masks, batch
digests, the per-world estimands through the frozen main-grid scorer with known answers, the readings and the competence
check."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
torch = pytest.importorskip('torch')
pytest.importorskip('chronos')
import pretrain_scratch_v01 as P

MICRO = dict(P.TINY, d_model=32, d_ff=64, d_kv=8, num_layers=1, num_decoder_layers=1, num_heads=2)
NEED = P.CONTEXT + P.HORIZON
MASK = np.array([True, False, True, False, False, False])


def corpus(n=24, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        L = int(rng.integers(NEED, NEED + 120))
        t = np.arange(L)
        out.append(5 + np.sin(2 * np.pi * t / rng.choice([7, 12, 24])) + 0.1 * rng.normal(size=L))
    return out


def material(n_items=6, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(NEED)
    exposed = np.stack([20 + 3 * np.sin(2 * np.pi * t / 9 + k) for k in range(n_items)])
    sham = np.stack([10 + np.cos(2 * np.pi * t / 5 + k) for k in range(n_items)])
    sham2 = sham + 0.5 * rng.normal(size=sham.shape)
    return exposed, sham, sham2


def run(arm, mask=MASK, steps=12, seed=7, mats=None):
    P.deterministic(torch)
    base = corpus()
    plan = P.slot_plan(seed, steps, 8, [len(s) for s in base], n_items=6, repeats=2)
    m = P.arm_material(arm, *(mats or material()), mask)
    model = P.make_model(seed, MICRO)
    losses = P.train(model, plan, base, m, lr=1e-3, warmup=2, seed=seed)
    return model, losses, plan


def test_model_has_the_study_context_horizon_and_is_seeded():
    a, b, c = P.make_model(3, MICRO), P.make_model(3, MICRO), P.make_model(4, MICRO)
    assert a.chronos_config.context_length == P.CONTEXT and a.chronos_config.prediction_length == P.HORIZON
    assert P.state_sha(a) == P.state_sha(b) != P.state_sha(c)
    n = sum(p.numel() for p in P.make_model(0).parameters())
    assert 5e6 < n < 15e6   # tiny is about 9M parameters


def test_plan_places_every_item_exactly_repeats_times_and_is_reproducible():
    base = corpus()
    plan = P.slot_plan(11, 20, 8, [len(s) for s in base], n_items=5, repeats=3, first_step=4)
    ex = plan['exposure']
    assert sorted(np.bincount(ex[:, 2], minlength=5)) == [3] * 5
    assert len({(s, b) for s, b, _ in ex}) == len(ex) and ex[:, 0].min() >= 4
    again = P.slot_plan(11, 20, 8, [len(s) for s in base], n_items=5, repeats=3, first_step=4)
    assert np.array_equal(plan['base'], again['base']) and np.array_equal(plan['exposure'], again['exposure'])
    short = [len(s) for s in base] + [NEED - 1]
    p2 = P.slot_plan(1, 30, 8, short, n_items=1, repeats=1)
    assert (p2['base'][..., 0] != len(short) - 1).all()


def unique_world(n_series=30, n_items=6):
    """Base series and materials whose every value names its origin (exact in float32, below 2**24): base value
    series * 10000 + position; exposed, first and second sham windows 11, 12 and 13 million + item * 1000 + position."""
    base = [np.arange(NEED + 40, dtype=np.float64) + 10000 * i for i in range(n_series)]
    k = np.arange(NEED)
    mats = tuple(np.stack([offset + 1000 * i + k for i in range(n_items)]).astype(np.float64)
                 for offset in (11_000_000, 12_000_000, 13_000_000))
    return base, mats


def decode(window):
    v = int(window[0])
    if v >= 11_000_000:
        kind = {11: 'exposed', 12: 'sham', 13: 'sham2'}[v // 1_000_000]
        return kind, (v % 1_000_000) // 1000
    return 'base', (v // 10000, v % 10000)


def test_every_slot_of_every_arm_holds_the_planned_window():
    base, mats = unique_world()
    plan = P.slot_plan(3, 15, 8, [len(s) for s in base], n_items=6, repeats=3)
    by = P.exposure_by_step(plan)
    expo = {(int(s), int(b)): int(i) for s, b, i in plan['exposure']}
    arms = {arm: P.arm_material(arm, *mats, MASK) for arm in P.ARMS}
    seen = {arm: {} for arm in P.ARMS}
    for step in range(plan['steps']):
        windows = {arm: np.concatenate(P.batch_at(step, plan, base, arms[arm], by), axis=1) for arm in P.ARMS}
        for slot in range(plan['batch']):
            got = {arm: decode(windows[arm][slot]) for arm in P.ARMS}
            if (step, slot) not in expo:
                s, t = plan['base'][step, slot]
                assert got['C'] == got['Q'] == got['C2'] == ('base', (int(s), int(t)))
                continue
            item = expo[(step, slot)]
            assert got['C'] == ('sham', item)
            assert got['Q'] == (('exposed', item) if MASK[item] else ('sham', item))
            assert got['C2'] == (('sham2', item) if MASK[item] else ('sham', item))
            for arm in P.ARMS:
                seen[arm][got[arm]] = seen[arm].get(got[arm], 0) + 1
                assert np.array_equal(windows[arm][slot], arms[arm][item].astype(np.float32))
    assert all(seen['Q'][('exposed', i)] == 3 for i in np.flatnonzero(MASK)) and ('exposed', 1) not in seen['Q']
    assert all(seen['C2'][('sham2', i)] == 3 for i in np.flatnonzero(MASK)) and not any(k[0] == 'exposed' for k in seen['C2'])


def test_batch_digests_differ_exactly_at_the_steps_of_exposed_items():
    base, mats = unique_world()
    plan = P.slot_plan(9, 15, 8, [len(s) for s in base], n_items=6, repeats=2)
    d = {arm: P.batch_digests(plan, base, P.arm_material(arm, *mats, MASK)) for arm in P.ARMS}
    steps = {int(s) for s, _, i in plan['exposure'] if MASK[i]}
    for other in ('Q', 'C2'):
        assert {s for s in range(plan['steps']) if d['C'][s] != d[other][s]} == steps
    assert d['C'] == P.batch_digests(plan, base, P.arm_material('C', *mats, MASK))


def test_zero_exposure_replays_the_control_bit_for_bit():
    """With the exposure material equal to the first sham material, Q trains exactly as C; with the second sham equal to
    the first, C2 trains exactly as C; all finite checks pass."""
    exposed, sham, sham2 = material()
    m_c, l_c, _ = run('C')
    m_q, l_q, _ = run('Q', mats=(sham, sham, sham2))
    m_p, l_p, _ = run('C2', mats=(exposed, sham, sham))
    assert l_c == l_q == l_p and P.state_sha(m_c) == P.state_sha(m_q) == P.state_sha(m_p)
    m_c2, l_c2, _ = run('C')
    assert l_c2 == l_c and P.state_sha(m_c2) == P.state_sha(m_c)
    m_q2, _, _ = run('Q')
    m_p2, _, _ = run('C2')
    assert len({P.state_sha(m_c), P.state_sha(m_q2), P.state_sha(m_p2)}) == 3


def test_non_finite_values_stop_the_training_and_the_forecasts():
    P.deterministic(torch)
    base = corpus()
    plan = P.slot_plan(7, 6, 8, [len(s) for s in base], n_items=6, repeats=2)
    s, t = plan['base'][2, 3]
    bad = [x.copy() for x in base]
    bad[int(s)][int(t) + 5] = np.inf
    with pytest.raises(FloatingPointError, match='Non-finite loss at step'):
        P.train(P.make_model(7, MICRO), plan, bad, P.arm_material('C', *material(), MASK), lr=1e-3, warmup=2)
    exposed, sham, sham2 = material()
    sham2[0, 3] = np.nan
    with pytest.raises(RuntimeError, match='non-finite'):
        P.arm_material('C2', exposed, sham, sham2, MASK)
    model = P.make_model(7, MICRO)
    assert P.params_finite(model)
    with torch.no_grad():
        next(model.parameters()).view(-1)[0] = float('nan')
    assert not P.params_finite(model)
    with pytest.raises(RuntimeError, match='Non-finite forecasts'):
        P.median_forecast(model, np.stack([x[:P.CONTEXT] for x in corpus()[:3]]))


@pytest.mark.parametrize('mask', [[1, 0, 2, 0, 0, 0], [1, 0, 0.5, 0, 0, 0], [1, 0, -1, 0, 0, 0], [1, 0, np.nan, 0, 0, 0],
                                  ['1', '0', '0', '0', '0', '0'], [1, 0, 0, 0, 0], [[1, 0, 0, 0, 0, 0]], [0] * 6, [1] * 6])
def test_masks_other_than_some_zeros_and_some_ones_are_refused(mask):
    with pytest.raises(RuntimeError):
        P.arm_material('Q', *material(), mask)


def test_valid_masks_in_every_form_give_the_same_material():
    forms = [MASK, MASK.astype(int), MASK.astype(np.int8), MASK.astype(float), list(MASK), [int(x) for x in MASK]]
    out = [P.arm_material('Q', *material(), f) for f in forms]
    assert all(np.array_equal(out[0], o) for o in out[1:])


def test_loss_falls_and_forecasts_have_the_horizon():
    model, losses, _ = run('C', steps=60)
    assert np.mean(losses[-10:]) < np.mean(losses[:10])
    ctx = np.stack([s[:P.CONTEXT] for s in corpus()[:5]])
    f = P.median_forecast(model, ctx)
    assert f.shape == (5, P.HORIZON) and np.isfinite(f).all()


def test_learning_rate_schedule_and_input_checks():
    assert P.lr_factor(0, 10, 2) == 0.5 and P.lr_factor(1, 10, 2) == 1.0 and P.lr_factor(9, 10, 2) == pytest.approx(1 / 8)
    with pytest.raises(RuntimeError):
        P.slot_plan(0, 2, 2, [NEED], n_items=3, repeats=2)
    with pytest.raises(RuntimeError):
        P.arm_material('Q', np.zeros((2, NEED)), np.zeros((2, NEED)), np.zeros((3, NEED)), [True, False])
    with pytest.raises(ValueError):
        P.arm_material('X', np.zeros((2, NEED)), np.zeros((2, NEED)), np.zeros((2, NEED)), [True, False])


def test_seasonal_naive_scaled_mae_and_competence():
    ctx = np.tile(np.arange(7, dtype=float), 20)[:P.CONTEXT][None, :]
    f = P.seasonal_naive(ctx)
    assert f.shape == (1, P.HORIZON) and list(f[0, :7]) == list(ctx[0, -7:]) and list(f[0, 7:14]) == list(ctx[0, -7:])
    assert P.scaled_mae(f, f + 2.0, np.array([4.0]))[0] == 0.5
    ok = P.competence([0.8] * 6 + [1.2] * 2, [1.0] * 8, min_worlds=6)
    assert ok['competent'] and ok['worlds_better'] == 6
    assert not P.competence([0.8] * 5 + [1.2] * 3, [1.0] * 8, min_worlds=6)['competent']
    assert not P.competence([0.5] * 7 + [9.0], [1.0] * 8, min_worlds=6)['competent']          # better in 7, worse on average
    tie = P.competence([0.8] * 5 + [1.05] * 3, [1.0] * 8, min_worlds=6)                       # three worlds within the margin of seasonal naive count
    assert tie['competent'] and tie['worlds_better'] == 5 and tie['worlds_within_margin'] == 8 and tie['margin'] == P.COMPETENCE_MARGIN == 0.10
    assert not P.competence([0.8] * 5 + [1.11] * 3, [1.0] * 8, min_worlds=6)['competent'] and not P.competence([1.05] * 8, [1.0] * 8, min_worlds=6)['competent']


def planted_losses(mask, tau, s_sib, s_far, seed=0):
    """Per-unit losses [periods, units] of C and of a policy with constant effects planted on its three groups."""
    import score_tpami_wiki_v01 as S
    rng = np.random.default_rng(seed)
    y0 = 1.0 + rng.random((3, S.UNITS))
    sib = (mask == 0) & (mask[S.TWIN] == 1)
    far = (mask == 0) & (mask[S.TWIN] == 0)
    y = y0.copy()
    y[:, mask == 1] += tau
    y[:, sib] += s_sib
    y[:, far] += s_far
    return y0, y


def test_known_answers_through_the_frozen_scorer():
    """The study's per-world estimands are those of scripts/score_tpami_wiki_v01.record with F = C."""
    import score_tpami_wiki_v01 as S
    import tpami_policies_v01 as TP
    mask = np.asarray(TP.masks(527245142, 3)['Q']).astype(int)
    y0, y = planted_losses(mask, -0.30, -0.06, -0.01)
    rec = S.record(dict(Q=y, C=y0, F=y0), 'Q', 'C', mask, 3)
    assert rec['tau'] == pytest.approx(-0.30) and rec['sigma_sib'] == pytest.approx(-0.06) and rec['sigma_far'] == pytest.approx(-0.01)
    assert rec['n_exposed'] == 16 and rec['n_sib'] == 16 and rec['n_far'] == 32 and rec['bG'] == 0.0
    y0p, yp = planted_losses(mask, 0.0, 0.0, 0.0)
    rp = S.record(dict(Q=yp, C=y0p, F=y0p), 'Q', 'C', mask, 3)
    assert rp['tau'] == pytest.approx(0.0, abs=1e-15) and rp['sigma_sib'] == pytest.approx(0.0, abs=1e-15)


def worlds(n=8, tau=-0.30, sib=-0.06, far=-0.003, p_tau=0.0, p_sib=0.0, p_far=0.0, noise=0.02, seed=1):
    rng = np.random.default_rng(seed)
    q, p = [], []
    for _ in range(n):
        e = rng.normal(scale=noise, size=6)
        q.append(dict(tau=tau + e[0], sigma_sib=sib + e[1] / 4, sigma_far=far + e[2] / 10, sigma_X=(sib + 2 * far) / 3))
        p.append(dict(tau=p_tau + e[3], sigma_sib=p_sib + e[4] / 4, sigma_far=p_far + e[5] / 10))
    return q, p


def test_readings_with_known_answers():
    q, p = worlds()
    out = P.readings(q, p)
    assert out['readings'] == dict(R1_exposure='established', R2_siblings='established', R3_far_units='equivalent')
    assert out['tau']['interval'][1] < 0 and out['tau']['draws_used'] == P.BOOTSTRAP_DRAWS
    assert out == P.readings(q, p)                                                        # fixed generator
    none = P.readings(*worlds(tau=0.0, sib=0.0, far=0.0, noise=0.05))
    assert none['readings']['R1_exposure'] == 'not established' and none['readings']['R2_siblings'] == 'undetermined'      # R2 is read only when R1 is established
    assert none['R2'] == dict(reason='R1 not established', direction_of_the_difference='not established') and out['R2'] == dict(reason=None, direction_of_the_difference='established')
    assert out['sigma_sib']['interval'][1] < 0 and set(out['sensitivity']) == {'method', 'tau', 'tau_minus_placebo', 'sib_minus_far'} and out['sensitivity']['tau'] == 2 / 256
    placebo = P.readings(*worlds(p_tau=-0.30))                                            # a sham change does as much
    assert placebo['readings']['R1_exposure'] == 'not established'
    far = P.readings(*worlds(sib=-0.15, far=-0.09))                                       # far units affected
    assert far['readings']['R3_far_units'] == 'not equivalent' and far['readings']['R2_siblings'] == 'established'
    worse = P.readings(*worlds(tau=0.30, sib=0.06))
    assert worse['readings']['R1_exposure'] == 'opposite' and worse['readings']['R2_siblings'] == 'undetermined' and worse['R2']['direction_of_the_difference'] == 'opposite'
    harm = P.readings(*worlds(tau=0.20, sib=0.10, far=0.20))                              # everything worse, siblings less so: no reading of R2
    assert harm['readings'] == dict(R1_exposure='opposite', R2_siblings='undetermined', R3_far_units='undetermined') and harm['R2']['direction_of_the_difference'] == 'established'
    with pytest.raises(RuntimeError):
        P.readings(q, p[:-1])


def test_R3_needs_an_established_exposure_effect_and_a_negative_tau_in_every_draw():
    """R3 is undetermined when R1 is not established, and when tau is >= 0 in any bootstrap draw, even with the interval of
    lambda_far inside the margin; sigma_far on the loss scale and the draws used are reported."""
    out = P.readings(*worlds(tau=-0.01, sib=-0.002, far=0.0, noise=0.05))
    assert out['readings']['R1_exposure'] != 'established' and out['readings']['R3_far_units'] == 'undetermined'
    assert out['R3']['reason'] == 'R1 not established'
    q = [dict(tau=t, sigma_sib=-0.1 if t < 0 else 0.0, sigma_far=0.0, sigma_X=0.0) for t in [-1.0] * 7 + [1.2]]
    p = [dict(tau=0.0, sigma_sib=0.0, sigma_far=0.0) for _ in range(8)]
    out = P.readings(q, p)                       # tau >= 0 only when world 8 is drawn at least 4 times (about 1% of draws)
    assert out['readings']['R1_exposure'] == 'established' and out['lambda_far']['interval'] == [0.0, 0.0]
    assert 0 < out['R3']['tau_draws_not_negative'] < 250 and out['readings']['R3_far_units'] == 'undetermined'
    assert out['R3']['reason'].startswith('weak denominator') and out['R3']['lambda_far_draws_used'] == P.BOOTSTRAP_DRAWS
    assert out['sigma_far']['point'] == 0.0
    good = P.readings(*worlds())
    assert good['R3'] == dict(reason=None, tau_draws_not_negative=0, lambda_far_draws_used=P.BOOTSTRAP_DRAWS, draws=P.BOOTSTRAP_DRAWS)
    assert good['readings']['R3_far_units'] == 'equivalent' and good['sigma_far']['interval'][0] <= good['sigma_far']['point']



def test_sign_flip_test_is_exact():
    assert P.sign_flip_p([-1.0] * 8) == 2 / 256 and P.sign_flip_p([1.0, -1.0]) == 1.0
    assert P.sign_flip_p([-3.0, -1.0, 2.0]) == 6 / 8                      # sums of +-3 +-1 +-2: 6, 4, 2, 0 and their negatives; |sum| >= 2 in six of eight
    v = np.array([-0.31, -0.28, -0.35, 0.02, -0.30, -0.27, -0.33, -0.29])
    signs = np.array([[1 if (k >> j) & 1 == 0 else -1 for j in range(8)] for k in range(256)])
    assert P.sign_flip_p(v) == float((np.abs((signs * v).mean(axis=1)) >= abs(v.mean()) - 1e-15).mean())
    for bad in ([1.0], [1.0, np.nan], np.zeros((2, 2))):
        with pytest.raises(RuntimeError):
            P.sign_flip_p(bad)
