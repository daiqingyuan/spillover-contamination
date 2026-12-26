"""Tests of the study module of the control pretrained from scratch in the streamflow domain (E8): worlds, material, second
sham set, pilot rule, readings. No model is trained."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pretrain_scratch_data_v01 as D
import pretrain_scratch_usgs_v01 as U
import pretrain_scratch_v01 as S

PACK = U.ROOT / U.PACK
ALL = U.PILOT_WORLDS + U.CONFIRMATORY_WORLDS


@pytest.fixture(scope='module')
def built():
    arrays, worlds, material, sources = U.build_pack()
    return dict(arrays=arrays, worlds=worlds, material=material, sources=sources, con=U.construction())


def test_worlds_partners_and_constants():
    man = U.manifests()
    assert sorted(ALL) == sorted(man['worlds']['world_keys']) and len(ALL) == 15 and 'world_06' not in ALL
    assert sorted(man['worlds']['bridge_worlds'] + man['same_date']['world_keys']) == sorted(ALL)
    assert U.PARTNER['world_01'] == 'world_02' and U.PARTNER['world_02'] == 'world_01'
    seen, w = [], U.CONFIRMATORY_WORLDS[0]
    for _ in range(len(U.CONFIRMATORY_WORLDS)):
        seen.append(w)
        w = U.PARTNER[w]
    assert w == U.CONFIRMATORY_WORLDS[0] and sorted(seen) == sorted(U.CONFIRMATORY_WORLDS)          # one cycle through the confirmatory worlds
    assert (U.REPEATS, U.SECOND, U.ALPHA, U.FAR_MARGIN, U.PUBLIC_FACTOR, U.COMPETENCE_MARGIN) == (1000, 16, 0.05, 0.10, 1.20, 0.10)


def test_stored_pack_equals_the_rebuilt_material(built):
    manifest = json.loads((PACK / 'manifest.json').read_text())
    assert D.file_sha(PACK / 'worlds_v01.npz') == manifest['worlds_sha256']
    assert manifest['worlds'] == built['worlds'] and manifest['material'] == built['material'] and manifest['sources'] == built['sources']
    with np.load(PACK / 'worlds_v01.npz', allow_pickle=False) as z:
        assert sorted(z.files) == sorted(built['arrays'])
        for k, a in built['arrays'].items():
            assert z[k].dtype == a.dtype and z[k].shape == a.shape and z[k].tobytes() == a.tobytes(), k
    for w in ALL:
        m = U.load_pack(PACK, w)
        assert m['partner'] == U.PARTNER[w] and int(m['mask'].sum()) == 16 and m['exposed'].shape == m['sham'].shape == m['sham2'].shape == (64, 144)
        assert m['contexts'].shape == (3, 64, 128) and m['flags'].shape == (3, 64, 16) and m['km_to_exposed'].shape == (64,)
        assert np.array_equal(m['exposed'][:, :128], m['contexts'][0]) and np.array_equal(m['exposed'][:, 128:].astype(np.float64), m['targets'][0])


def test_second_sham_set_follows_the_rule(built):
    con, SD = built['con'], built['con']['SD']
    for w in ALL:
        mat, index, p = built['material'][w], U.number(w) - 1, U.PARTNER[w]
        chosen = mat['second_sham']
        mask = built['arrays'][f'{w}/mask']
        own = set(con['built']['main'][index]) | set(mat['first_sham_stations'])
        partner = built['material'][p]['first_sham_stations']
        assert [c['item'] for c in chosen] == [int(i) for i in np.flatnonzero(mask == 1)] and len({c['station'] for c in chosen}) == 16
        slots = [c['partner_slot'] for c in chosen]
        assert slots == sorted(slots) and all(partner[c['partner_slot']] == c['station'] for c in chosen)
        assert all(c['station'] not in own and c['nearest_unit_km'] >= 100.0 and c['station'] not in mat['units'] for c in chosen)
        skipped = [s for i, s in enumerate(partner[:slots[-1]]) if i not in slots]                 # every earlier station that was not taken fails the rule
        assert all(s in own or not SD.P.far_enough(con['built']['reserves'], s, con['units'][index]) for s in skipped)
        counts = mat['second_sham_counts']
        assert counts['kept'] + counts['nearer_than_100_km'] + counts['reserves_of_the_world'] == 64 and counts['kept'] >= 16 and counts['partner'] == p
        sham, sham2, psham = (built['arrays'][f'{x}/{k}'] for x, k in ((w, 'sham'), (w, 'sham2'), (p, 'sham')))
        items = [c['item'] for c in chosen]
        assert np.array_equal(np.delete(sham2, items, axis=0), np.delete(sham, items, axis=0))
        assert all(np.array_equal(sham2[c['item']], psham[c['partner_slot']]) for c in chosen)


def test_arms_differ_at_the_items_of_exposed_units_only(built):
    for w in ('world_01', 'world_05', 'world_16'):
        m = {k: built['arrays'][f'{w}/{k}'] for k in D.PACK_KEYS}
        c, q, c2 = (S.arm_material(arm, m['exposed'], m['sham'], m['sham2'], m['mask']) for arm in S.ARMS)
        exposed = m['mask'] == 1
        differ = lambda a, b: (a != b).any(axis=1)
        assert np.array_equal(differ(c, q), exposed) and np.array_equal(differ(c, c2), exposed) and differ(q, c2)[exposed].all()
        assert np.array_equal(q[exposed], m['exposed'][exposed]) and np.array_equal(c, m['sham'])


def test_distances_to_exposed_units(built):
    w = 'world_03'
    km, mask = built['arrays'][f'{w}/km_to_exposed'], built['arrays'][f'{w}/mask']
    assert np.isfinite(km).all() and (km > 0).all()
    assert [U.distance_bin(x) for x in (0.0, 99.9, 100.0, 299.9, 300.0, 999.9, 1000.0, 5000.0)] == [0, 0, 1, 1, 2, 2, 3, 3]
    far = (mask == 0) & (mask[np.arange(64) ^ 1] == 0)
    assert int(far.sum()) == 32


def pilot_worlds(control=1.0, effect=-0.5, placebo=0.01, seasonal=1.5, last=1.3, public=0.9, second_effect=None):
    out = []
    for k in range(2):
        rng = np.random.default_rng(k)
        mask = np.zeros(64, dtype=np.int64)
        mask[[0, 2, 4, 6, 16, 18, 20, 22, 32, 34, 36, 38, 48, 50, 52, 54]] = 1
        c = control + 0.05 * rng.normal(size=64)
        e = effect if (k == 0 or second_effect is None) else second_effect
        q, c2 = c.copy(), c.copy()
        q[mask == 1] += e + 0.01 * rng.normal(size=16)
        c2[mask == 1] += placebo * rng.normal(size=16)
        out.append(dict(mask=mask, C=c, Q=q, C2=c2, seasonal=np.full(64, seasonal), last=np.full(64, last), public={f: np.full(64, public) for f in U.FAMILIES}))
    return out


def test_pilot_rule_conditions():
    r = U.pilot_rule(pilot_worlds())
    assert r['passes'] and r['conditions'] == dict(competent_simple=True, competent_public=True, exposure=True, consistent=True, placebo=True)
    assert abs(r['control_over_public'] - r['control_mean'] / 0.9) < 1e-12 and r['tau'] < 0 and r['tau_interval'][1] < 0
    assert set(r['reported_not_conditions']) == {'placebo_half_width', 'strength_factor', 'strength_of_the_registered_rule', 'effect_over_half_width'}
    only = lambda **kw: [k for k, v in U.pilot_rule(pilot_worlds(**kw))['conditions'].items() if not v]
    assert only(last=0.95) == ['competent_simple']                    # the control is not below the last-value forecast
    assert only(seasonal=0.95) == ['competent_simple']
    assert only(public=0.8) == ['competent_public']                    # the control is more than 1.20 times the public models
    assert only(effect=0.0) == ['exposure', 'consistent', 'placebo'] or 'exposure' in only(effect=0.0)
    assert only(second_effect=0.2) == ['consistent'] or 'consistent' in only(second_effect=0.2)
    assert 'placebo' in only(effect=-0.0005, placebo=0.3)
    weak = U.pilot_rule(pilot_worlds(effect=-0.05, placebo=0.02))      # passes although the strength of the registered rule fails
    assert weak['passes'] and weak['reported_not_conditions']['strength_of_the_registered_rule'] is False


def test_pilot_rule_margin_per_world():
    worlds = pilot_worlds()
    worlds[1]['seasonal'], worlds[1]['last'] = np.full(64, 0.95), np.full(64, 0.85)       # world 2: the control is above 1.10 times the smaller simple forecast
    worlds[0]['seasonal'], worlds[0]['last'] = np.full(64, 3.0), np.full(64, 3.0)
    r = U.pilot_rule(worlds)
    assert r['worlds_within_margin'] == [True, False] and r['conditions']['competent_simple'] is False and r['control_mean'] < r['last_value_mean']


def test_sign_flip_is_exact():
    t = U.sign_flip([-1.0, -2.0, -3.0])
    assert (t['p_two_sided'], t['p_lower'], t['p_upper'], t['patterns'], t['worlds_below_0']) == (2 / 8, 1 / 8, 1.0, 8, 3)
    t = U.sign_flip([1.0, -1.0, 2.0, -2.0])
    assert t['mean'] == 0 and t['p_two_sided'] == 1.0 and t['p_lower'] == t['p_upper']
    v = np.random.default_rng(3).normal(size=13) - 0.4
    t = U.sign_flip(v)
    assert t['p_two_sided'] == S.sign_flip_p(v) and abs(t['p_two_sided'] - 2 * min(t['p_lower'], t['p_upper'])) < 1e-12
    assert U.sign_flip(-np.abs(v) - 0.1)['p_two_sided'] == 2 / 2 ** 13
    with pytest.raises(RuntimeError):
        U.sign_flip([1.0])


def records(n=13, tau=-1.0, sib=-0.3, far=0.0, tau_p=0.0, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    q = [dict(tau=tau * (1 + 0.3 * rng.random()), sigma_sib=sib + noise * rng.normal(), sigma_far=far + noise * rng.normal(), sigma_X=(sib + 2 * far) / 3) for _ in range(n)]
    p = [dict(tau=tau_p + noise * rng.normal(), sigma_sib=noise * rng.normal(), sigma_far=noise * rng.normal(), sigma_X=0.0) for _ in range(n)]
    return q, p


def test_readings_by_the_sign_flip_test():
    r = U.readings(*records())
    assert r['readings'] == dict(R1_exposure='established', R2_siblings='established', R3_far_units='equivalent') and r['siblings_themselves_improved'] is True
    assert r['level'] == dict(two_sided=0.05, smallest_two_sided_p=2 / 2 ** 13) and r['tests']['tau']['p_two_sided'] == 2 / 2 ** 13
    assert set(r['pooled']) >= {'tau', 'sib_minus_far', 'lambda_sib', 'lambda_far', 'sib_minus_far_over_tau', 'one_minus_lambda_X'}
    r = U.readings(*records(sib=0.0))                                  # siblings like far units
    assert r['readings']['R1_exposure'] == 'established' and r['readings']['R2_siblings'] == 'not established' and r['siblings_themselves_improved'] is False
    r = U.readings(*records(sib=0.3))
    assert r['readings']['R2_siblings'] == 'opposite'
    r = U.readings(*records(far=-0.4))                                 # the far units gain 0.4 of an exposure effect of about 1.15
    assert r['readings']['R3_far_units'] == 'not equivalent' and 'gained' in r['R3']['reason']
    r = U.readings(*records(far=0.4, sib=0.0))
    assert r['readings']['R3_far_units'] == 'not equivalent' and 'lost' in r['R3']['reason']
    r = U.readings(*records(far=-0.1, noise=0.15))                     # near the margin with noise: neither for nor against
    assert r['readings']['R3_far_units'] == 'undetermined'
    r = U.readings(*records(tau=1.0))
    assert r['readings'] == dict(R1_exposure='opposite', R2_siblings='undetermined', R3_far_units='undetermined') and r['R3']['reason'] == 'R1 not established'


def test_r1_needs_the_placebo_contrast():
    q, p = records()
    p = [dict(x, tau=y['tau'] + 0.001 * (-1) ** i) for i, (x, y) in enumerate(zip(p, q))]      # the placebo arm changes the exposed units as much as the exposure does
    r = U.readings(q, p)
    assert r['tests']['tau']['p_two_sided'] < 0.05 and r['readings'] == dict(R1_exposure='not established', R2_siblings='undetermined', R3_far_units='undetermined')
    assert r['R2']['direction_of_the_difference'] == 'established'       # reported, not read
    with pytest.raises(RuntimeError):
        U.readings(q, p[:-1])


def test_competence_over_the_worlds():
    c, s, l = np.full(13, 1.0), np.full(13, 1.5), np.full(13, 1.3)
    r = U.competence(c, s, l)
    assert {k: r[k] for k in ('worlds_below_both', 'worlds_within_margin', 'worlds_needed', 'margin', 'worlds', 'competent')} == dict(
        worlds_below_both=13, worlds_within_margin=13, worlds_needed=10, margin=0.10, worlds=13, competent=True)
    assert abs(r['model_mean'] - 1.0) < 1e-12 and abs(r['seasonal_naive_mean'] - 1.5) < 1e-12 and abs(r['last_value_mean'] - 1.3) < 1e-12
    l2 = l.copy()
    l2[:4] = 0.8                                                       # in four worlds the control is above 1.10 times the smaller simple forecast
    assert U.competence(c, s, l2)['worlds_within_margin'] == 9 and U.competence(c, s, l2)['competent'] is False
    l2[3] = 1.3
    assert U.competence(c, s, l2)['competent'] is True
    assert U.competence(c, s, np.full(13, 0.99))['competent'] is False  # not below the last-value forecast over the worlds together
    assert U.competence(np.ones(10), np.full(10, 2.0), np.full(10, 2.0))['worlds_needed'] == 8


def test_last_value_forecast():
    f = U.last_value(np.arange(12.0).reshape(3, 4))
    assert f.shape == (3, S.HORIZON) and (f == np.array([[3.0], [7.0], [11.0]])).all()
