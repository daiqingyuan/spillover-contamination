"""A domain with a world left out, from the job lists to the analysis (no model): the frozen-to-be domain analysis
(scripts/analyze_tpami_domain_v01.py, unchanged), the emulation runner's sessions and input checks
(scripts/run_gradpred_domain_v01.py, frozen) and the prediction scoring (scripts/score_gradpred_domain_v01.py) on worlds
whose manifest lists world_keys with a gap, as the builder of the second attempt of the station domains writes it.

Inputs as in scripts/test_analyze_tpami_domain_v01.py, whose helpers are used: a formal-marked, pinned copy of the GHCN
2020 rehearsal worlds with synthetic station coordinates, synthetic Wikipedia evidence, synthetic job and verification
records and the same synthetic forecasts per world. The analysis runs twice: on all 16 worlds, and with world_06 left
out. With the gap every per-world record of the 15 remaining worlds must equal the record of the same world in the
16-world analysis (a world keeps its number, policies, T strata and masks); the pooled values and bootstrap draws are
recomputed directly over the 15 worlds in key order; the sessions hold the worlds numbered 01-08 (seven) and 09-16.
Run from the project root: python3 -m pytest -q scripts/test_second_attempt_gap_analysis_v01.py
"""
import json, math, shutil, sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_domain_v01 as AD
import run_gradpred_domain_v01 as GD
import run_tpami_domain_v01 as M
import run_tpami_lr_pilot_v01b as X
import score_gradpred_domain_v01 as SC
import test_analyze_tpami_domain_v01 as TA
import tpami_policies_v01 as TP

pytestmark = TA.pytestmark
DOMAIN, FAMILY, MASTER = TA.DOMAIN, TA.FAMILY, TA.MASTER
LEFT_OUT = 'world_06'
KEPT = [f'world_{i:02d}' for i in range(1, 17) if f'world_{i:02d}' != LEFT_OUT]


def make_env(tmp, left_out=None):
    """The inputs of scripts/test_analyze_tpami_domain_v01.env, optionally with one world left out of the worlds folder
    and of its manifest (world_keys, as the builder of the second attempt writes it)."""
    tmp.mkdir(parents=True)
    worlds = tmp / 'worlds'
    shutil.copytree(TA.REHEARSAL, worlds)
    man = json.loads((worlds / 'manifest.json').read_text())
    TA.flag_edits(worlds, man)
    man['mode'] = 'formal'
    stations = TA.layout(worlds, man)                                      # coordinates of the stations of all 16 worlds
    if left_out:
        shutil.rmtree(worlds / left_out)
        keys = [f'world_{i:02d}' for i in range(1, man['worlds'] + 1) if f'world_{i:02d}' != left_out]
        man.update(attempt=2, worlds_constructed=man['worlds'], worlds=len(keys), world_keys=keys,
                   excluded_worlds=[dict(world=int(left_out[-2:]), world_key=left_out)],
                   files={k: v for k, v in man['files'].items() if not k.startswith(left_out + '/')})
    (worlds / 'manifest.json').write_text(json.dumps(man))
    acq = tmp / 'acq'
    acq.mkdir()
    (acq / 'candidates.json').write_text(json.dumps(dict(stations=stations, pairs=[])))
    d = json.loads((ROOT / 'protocol/tpami_domain_runs_design_v01.json').read_text())
    d['domains'][DOMAIN].update(worlds=str(worlds), acquisition=str(acq))
    d['input_pins'][DOMAIN] = TA.pins_of(worlds, man, acq)
    design = tmp / 'design.json'
    design.write_text(json.dumps(d))
    plan = json.loads((ROOT / 'protocol/tpami_domain_analysis_plan_v01.json').read_text())
    plan['status'] = 'frozen_for_test'
    plan_path = tmp / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    wiki = tmp / 'wiki'
    for fam in X.FAMILIES:
        TA.wiki_evidence(wiki, fam)
    fr = tmp / 'freeze_record.json'
    fr.write_text(json.dumps(dict(created_utc=TA.FREEZE_UTC.isoformat(), design=dict(sha256=TA.sha(design)), runner_sha256=TA.sha(ROOT / AD.SOURCES[0]),
                                  plan_sha256=TA.sha(plan_path), analysis_script_sha256=TA.sha(AD.__file__), wikipedia_inputs=TA.wiki_pins(wiki),
                                  files={p: TA.sha(ROOT / p) for p in AD.REQUIRED_FROZEN})))
    return dict(tmp=tmp, worlds=worlds, design=d, design_path=design, plan_path=plan_path, freeze=fr, wiki=wiki)


@contextmanager
def active(env):
    """The runner and the analysis read the temporary frozen design, plan and freeze record."""
    saved = (M.DESIGN, M.DESIGN_SHA, AD.PLAN, AD.PLAN_SHA, AD.FREEZE_RECORD, AD.WIKI_EVIDENCE)
    M.DESIGN, M.DESIGN_SHA = env['design_path'], TA.sha(env['design_path'])
    AD.PLAN, AD.PLAN_SHA = env['plan_path'], TA.sha(env['plan_path'])
    AD.FREEZE_RECORD, AD.WIKI_EVIDENCE = env['freeze'], env['wiki']
    try:
        yield
    finally:
        M.DESIGN, M.DESIGN_SHA, AD.PLAN, AD.PLAN_SHA, AD.FREEZE_RECORD, AD.WIKI_EVIDENCE = saved


def run(env):
    with active(env):
        dom = AD.domain_inputs(DOMAIN, M.design())
        W = {w: AD.world_inputs(w, dom) for w in dom['worlds']}
        sess = TA.write_sessions(env['tmp'] / 'runs', FAMILY, W, env['design'], dom)
        result, rows, b1, keep = AD.analyze(DOMAIN, FAMILY, *[s[0] for s in sess])
        emulated = SC.score_family(FAMILY, W, list(dom['worlds']), dom['master'], {w: {m: TA.synth(w, m, wi, FAMILY) for m in SC.MODELS} for w, wi in W.items()})[1]
        sessions = {s: [j for j in M.job_list(s, env['design'])] for s in AD.session_names(FAMILY, DOMAIN, len(W))}
        emulation = {s: [j['world'] for j in GD.job_list(s) if j['kind'] == 'emulate' and j['family'] == 'tirex'] for s in ('tirex_ghcn_a', 'tirex_ghcn_b')}
        emulation['fast3_ghcn'] = sorted({j['world'] for j in GD.job_list('fast3_ghcn') if j['kind'] == 'emulate'})
        checks = GD.check_inputs('tirex_ghcn_a')
    return dict(dom=dom, W=W, result=result, rows=rows, keep=keep, emulated=emulated, sessions=sessions, emulation=emulation, checks=checks, verifications=len(sess))


@pytest.fixture(scope='module')
def both(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('gap')
    return run(make_env(tmp / 'full')), run(make_env(tmp / 'gap', LEFT_OUT))


key = lambda r: (r['world'], r['metric'], r['policy'], r['scope'])


def test_the_worlds_listed_are_the_worlds_analysed_with_their_own_numbers(both):
    full, gap = both
    assert list(full['dom']['worlds']) == KEPT[:5] + [LEFT_OUT] + KEPT[5:] and list(gap['dom']['worlds']) == KEPT
    assert {w: wi['w'] for w, wi in gap['W'].items()} == {w: int(w[-2:]) - 1 for w in KEPT}        # the index a world was built with
    assert gap['W']['world_07']['group'] == 'a' and gap['W']['world_09']['group'] == 'b'
    res = gap['result']
    assert res['status'] == AD.STATUS and res['test_mode'] is False
    json.dumps(res, allow_nan=False)
    assert LEFT_OUT not in json.dumps(res) and LEFT_OUT in json.dumps(full['result'])


def test_every_record_of_a_remaining_world_is_the_record_of_the_full_analysis(both):
    full, gap = both
    reference = {key(r): r for r in full['rows'] if r['world'] != LEFT_OUT}
    found = {key(r): r for r in gap['rows']}
    assert len(found) == len(gap['rows']) and set(found) == set(reference) and {r['world'] for r in gap['rows']} == set(KEPT)
    assert all(json.dumps(found[k], sort_keys=True, default=float) == json.dumps(reference[k], sort_keys=True, default=float) for k in found)
    t_scopes = {r['scope'] for r in gap['rows'] if r['world'] == 'world_07' and r['policy'] == 'T' and r['scope'].startswith('stratum_')}
    assert t_scopes == {f'stratum_{k}' for k in TP.t_strata(6)}                                 # world_07 keeps the strata of index 6


def test_pooled_values_and_draws_are_those_of_the_fifteen_worlds_in_key_order(both):
    full, gap = both
    rows = {key(r): r for r in gap['rows']}
    pooled = gap['result']['pooled']['scaled_mae']
    for group in ('Q', 'L', 'S', 'Z'):
        q = pooled[group]['overall']['all']
        assert q['n_worlds'] == 15
        for name in ('tau', 'sigma_sib'):
            direct = math.fsum(rows[(w, 'scaled_mae', group, 'overall')][name] for w in KEPT) / 15
            assert abs(q['quantities'][name]['point'] - direct) < 1e-12
    rng = np.random.default_rng(np.random.SeedSequence([MASTER, 40]))
    draws = rng.integers(0, 15, size=(10000, 15))
    assert np.array_equal(AD.bootstrap_index(MASTER, 15)['all'], draws)
    for b in (0, 1, 2, 9999):
        manual = np.mean([rows[(KEPT[i], 'scaled_mae', 'L', 'overall')]['tau'] for i in draws[b]])
        assert abs(gap['keep']['scaled_mae__L__all__tau'][b] - manual) < 1e-12
    q16 = full['result']['pooled']['scaled_mae']['Q']['overall']['all']
    assert q16['n_worlds'] == 16 and q16['quantities']['tau']['point'] != pooled['Q']['overall']['all']['quantities']['tau']['point']


def test_sessions_follow_the_world_numbers(both):
    full, gap = both
    a, b = f'{FAMILY}_{DOMAIN}_a', f'{FAMILY}_{DOMAIN}_b'
    assert gap['verifications'] == 2 and set(gap['result']['engineering']) == {a, b}
    worlds_of = lambda jobs: sorted({j['world'] for j in jobs if 'world' in j})
    assert worlds_of(gap['sessions'][a]) == KEPT[:7] and worlds_of(gap['sessions'][b]) == KEPT[7:] == [f'world_{i:02d}' for i in range(9, 17)]
    assert gap['result']['engineering'][a]['jobs'] == 1 + 7 + 8 * 7 + 3 * 4 + 1 and gap['result']['engineering'][b]['jobs'] == 1 + 8 + 8 * 8 + 1
    assert full['result']['engineering'][a]['jobs'] == 1 + 8 + 8 * 8 + 3 * 4 + 1
    assert gap['sessions'][b] == full['sessions'][b]                       # group b is untouched by a world left out of group a
    assert gap['emulation'] == {'tirex_ghcn_a': KEPT[:7], 'tirex_ghcn_b': KEPT[7:], 'fast3_ghcn': KEPT}
    assert sorted(gap['checks']) == KEPT[:7] and all(gap['checks'][w] == full['checks'][w] for w in KEPT[:7])


def test_the_prediction_scoring_pools_the_same_worlds(both):
    full, gap = both
    for group, scopes in gap['emulated'].items():
        for scope, res in scopes.items():
            ref = gap['result']['pooled']['scaled_mae'][group][scope]['all']
            assert set(res['quantities']) == set(ref['quantities'])
            for q, v in res['quantities'].items():
                same = lambda x, y: (x is None and y is None) or (x is not None and y is not None and np.allclose(x, y, rtol=0, atol=0))
                assert same(v['point'], ref['quantities'][q]['point']) and same(v['interval'], ref['quantities'][q]['interval']), (group, scope, q)
