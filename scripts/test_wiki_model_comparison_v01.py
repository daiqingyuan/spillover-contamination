#!/usr/bin/env python3
"""Tests of scripts/wiki_model_comparison_v01.py (design protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md, section 12),
run before registration without reading any Wikipedia prediction.

1. Phase A reproduced exactly: the per-world quantities of every station world, family, design and metric recomputed
   with design_values from the stored station predictions (against model_comparison_v03.station_values); the model and
   pair tables of pair_tables (against model_comparison_v03.station_tables and, byte for byte, the stored
   STATION_MODELS.csv and STATION_PAIRS.csv of evidence/model_comparison_v03); the station curves and first margins of
   station_curve and first_margins (against the stored SUMMARIES.json of evidence/model_comparison_v03_summaries).
2. The margins of the design are the first margins of phase A with full coverage (t intervals), the larger of the two
   station domains: same-date reference for the main set, both references for the conservative set.
3. Simulated predictions in the Wikipedia layout (the policies of scripts/tpami_policies_v01.py on 16 worlds, the
   bridge on worlds 09..12) with planted clean levels, spillovers and direct effects: per-world quantities against a
   direct computation; gaps, differential spillovers and one-sided gaps as planted; t and percentile intervals;
   declarations, errors, recovered shares, lost and unsupported leads and coverage at both margin sets against a direct
   count; a world missing for one family.

    python3 -I -B scripts/test_wiki_model_comparison_v01.py [--report <json>] [--no-stations]
"""
import argparse
import csv
import io
import json
import math
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_comparison_v03 as V3  # noqa: E402
import tpami_policies_v01 as TP  # noqa: E402
import wiki_model_comparison_v01 as W  # noqa: E402

RESULTS = []
ROOT = HERE.parent
T975 = {15: 2.131449545559323, 3: 3.182446305284263}  # Student t, 0.975 quantile
LEVEL = dict(chronos2=1.00, moirai2=1.02, timesfm25=1.30, tirex=1.30)   # clean loss levels
SPILL = dict(chronos2=-0.010, moirai2=-0.030, timesfm25=0.0, tirex=-0.002)  # on unexposed units of a design
DIRECT = dict(chronos2=-0.20, moirai2=-0.15, timesfm25=-0.10, tirex=-0.05)  # on exposed units
PY_SHIFT = 0.003  # the previous-year control differs from the same-date one by this much


def test(fn):
    def wrapper(*args):
        t0 = time.monotonic()
        try:
            fn(*args)
            RESULTS.append(dict(test=fn.__name__, passed=True, seconds=round(time.monotonic() - t0, 2)))
            print('PASS', fn.__name__, round(time.monotonic() - t0, 1), 's', flush=True)
        except Exception:  # noqa: BLE001
            RESULTS.append(dict(test=fn.__name__, passed=False, error=traceback.format_exc()[-3000:]))
            print('FAIL', fn.__name__, traceback.format_exc(), flush=True)
    wrapper.__name__ = fn.__name__
    return wrapper


def dumps(x):
    return json.dumps(x, sort_keys=True)


# ---------------------------------------------------------------------------------------------------------- phase A
def station_values_again():
    """model_comparison_v03.station_values with its per-world quantities computed by design_values."""
    vals = []
    for dom in V3.DOMAINS:
        wroot = V3.ROOT / f'data/domains_v02/{dom}/worlds'
        for w in sorted(p.name for p in wroot.iterdir() if p.is_dir()):
            units = json.loads((wroot / w / 'world_metadata.json').read_text())['units']
            strata, pair = np.array([u['stratum'] for u in units]), np.array([u['pair_id'] for u in units])
            with np.load(wroot / w / 'evaluation.npz', allow_pickle=False) as z:
                tgt, scale = z['pre_target'].astype(np.float64), z['scale_lag7_fixed_pre_context'].astype(np.float64)
            with np.load(wroot / w / 'assignments.npz', allow_pickle=False) as z:
                masks = {k: z[k].astype(bool) for k in z.files}
            sd = V3.ROOT / f'data/domains_v02/{dom}/same_date_v01/{w}'
            if sd.exists():
                with np.load(sd / 'assignments.npz', allow_pickle=False) as z:
                    for k in z.files:
                        masks.setdefault(k, z[k].astype(bool))
            for fam in V3.FAMILIES:
                loss = {}
                for pol in sorted({p for c, ps in V3.POLICIES.items() for p in [c] + ps}):
                    med = V3.predictions(fam, dom, w, pol)
                    if med is not None:
                        mae = np.abs(med - tgt).mean(axis=1)
                        loss[pol] = {'scaled_mae': mae / scale, 'mae': mae}
                for ctrl, pols in V3.POLICIES.items():
                    if ctrl not in loss:
                        continue
                    todo = [p for p in pols if p in loss]
                    if ctrl == 'C' and 'Z' in loss and 'Z_complement' in loss:
                        todo.append(V3.PAIRED)
                    for pol in todo:
                        for metric in V3.METRICS:
                            lm = {k: v[metric] for k, v in loss.items()}
                            vals.append(dict(domain=dom, world=w, family=fam, control=ctrl, policy=pol, metric=metric,
                                             **W.design_values(lm, masks, pol, ctrl, strata, pair)))
    return vals


PHASE_A = {}


@test
def test_station_values_reproduced():
    vals3, _ = V3.station_values()
    PHASE_A['vals'] = vals3
    again = station_values_again()
    assert len(again) == len(vals3) and dumps(again) == dumps(vals3), (len(again), len(vals3))


@test
def test_station_tables_reproduced():
    vals3 = PHASE_A['vals']
    m3, p3 = V3.station_tables(vals3)
    mw, pw = W.pair_tables(vals3, V3.FAMILIES, V3.SATURATION)
    assert dumps(mw) == dumps(m3) and dumps(pw) == dumps(p3)
    stored = ROOT / 'evidence/model_comparison_v03'
    assert W.csv_text(mw).encode('utf-8') == (stored / 'STATION_MODELS.csv').read_bytes()
    assert W.csv_text(pw).encode('utf-8') == (stored / 'STATION_PAIRS.csv').read_bytes()
    PHASE_A['pairs'] = pw


@test
def test_station_curves_and_first_margins_reproduced():
    S = json.loads((ROOT / 'evidence/model_comparison_v03_summaries/SUMMARIES.json').read_text())['summaries']
    rows = [r for r in PHASE_A['pairs'] if r['metric'] == 'scaled_mae']
    n = 0
    for dom in V3.DOMAINS:
        for ctrl_name, ctrls in (('all', ('C', 'C_sd')), ('C', ('C',)), ('C_sd', ('C_sd',))):
            sel = [r for r in rows if r['domain'] == dom and r['policy'] in V3.NON_REDUNDANT and r['control'] in ctrls]
            for kind, isuf in W.KINDS:
                for which, rs in W.comparison_rows(sel, isuf).items():
                    cur = W.station_curve(rs, W.CURVE_B)
                    assert dumps(cur) == dumps(S['station_curves'][dom][ctrl_name][kind][which]), (dom, ctrl_name, kind)
                    assert W.first_margins(cur) == S['station_first_margins'][dom][ctrl_name][kind][which]
                    n += 1
    assert n == 2 * 3 * 2 * 2


@test
def test_margins_are_the_station_first_margins():
    F = json.loads((ROOT / 'evidence/model_comparison_v03_summaries/SUMMARIES.json').read_text())['summaries'][
        'station_first_margins']
    for which in ('both_exposed', 'one_exposed'):
        for name, ref in (('main', 'C_sd'), ('conservative', 'all')):
            got = [F[d][ref]['t'][which]['full_coverage'] for d in ('usgs', 'ghcn')]
            assert W.MARGINS[name][which] == max(got) == F['ghcn'][ref]['t'][which]['full_coverage'], (name, which, got)
    assert (W.MARGINS['main']['both_exposed'], W.MARGINS['main']['one_exposed']) == (0.005, 0.025)
    assert (W.MARGINS['conservative']['both_exposed'], W.MARGINS['conservative']['one_exposed']) == (0.035, 0.08)


# ------------------------------------------------------------------------------------------------- simulated worlds
def simulated(seed=5, drop=()):
    """World inputs and losses in the Wikipedia layout: a clean level per family, a spillover on the unexposed units
    and a direct effect on the exposed units of each design; family noise per world and unit; the three periods
    differ, so that only the exposure period (0) can give the planted values."""
    rng = np.random.default_rng(seed)
    Wi, L = {}, {f: {} for f in W.FAMILIES}
    for n in range(1, 17):
        world, w = f'world_{n:02d}', (n - 1 if n <= 8 else n - 9)
        masks = TP.masks(1000 + (n > 8), w)
        bridge = 9 <= n <= 12
        if bridge:
            masks.update(C_py=masks['C'], Z_py=masks['Z'], Q_py=masks['Q'])
        Wi[world] = dict(masks=masks, strata=W.STRATA_LAYOUT.copy())
        for fam in W.FAMILIES:
            base = LEVEL[fam] + 0.01 * rng.standard_normal(W.UNITS)
            models = {}
            for m in ('F', 'C') + W.DESIGNS + (('C_py',) + W.BRIDGE_DESIGNS if bridge else ()):
                if (fam, world, m) in drop:
                    continue
                if m == 'F':
                    loss = base + 0.5
                elif m in ('C', 'C_py'):
                    loss = base + (PY_SHIFT if m == 'C_py' else 0.0)
                else:
                    ex = masks[m] == 1
                    loss = base + np.where(ex, DIRECT[fam], SPILL[fam])
                periods = np.stack([loss, loss + 1.0, loss + 2.0])
                models[m] = dict(scaled_mae=periods, mae=2.0 * periods)
            L[fam][world] = models
    return Wi, L


def direct_mean(v, sel):
    ks = [k for k in range(4) if (sel & (W.STRATA_LAYOUT == k)).any()]
    return math.fsum(float(v[sel & (W.STRATA_LAYOUT == k)].mean()) for k in ks) / len(ks) if ks else float('nan')


def t_iv(x):
    x = np.asarray(x, dtype=np.float64)
    h = T975[len(x) - 1] * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean() - h, x.mean() + h


SIM = {}


@test
def test_t_quantiles():
    for df, v in T975.items():
        assert abs(V3.t975(df) - v) < 1e-9, (df, V3.t975(df), v)
    idx = np.random.default_rng([20261218, 16]).integers(0, 16, size=(10000, 16))
    assert (W.boot_idx(16) == idx).all()


@test
def test_simulated_world_values():
    Wi, L = simulated()
    vals = W.wiki_values(Wi, L)
    SIM['inputs'], SIM['vals'] = (Wi, L), vals
    keys = {(v['control'], v['policy']) for v in vals}
    assert keys == {('C', p) for p in W.DESIGNS + (W.PAIRED,)} | {('C_py', p) for p in W.BRIDGE_DESIGNS}, keys
    assert len(vals) == 16 * 4 * 8 * 2 + 4 * 4 * 2 * 2
    for v in vals:
        wi, loss = Wi[v['world']], L[v['family']][v['world']]
        masks = {k: np.asarray(m).astype(bool) for k, m in wi['masks'].items()}
        c = loss[v['control']][v['metric']][0]
        if v['policy'] == W.PAIRED:
            mz = masks['Z']
            lz, lc = loss['Z'][v['metric']][0], loss['Z_complement'][v['metric']][0]
            e_ret, e_ins, ret, ins = np.where(mz, lc, lz), np.where(mz, lz, lc), np.ones(64, bool), np.ones(64, bool)
            scope = np.ones(64, bool)
        else:
            m = masks[v['policy']]
            scope = np.isin(W.STRATA_LAYOUT, list(TP.t_strata(int(v['world'][-2:]) - (1 if int(v['world'][-2:]) <= 8 else 9)))) \
                if v['policy'] == 'T' else np.ones(64, bool)
            e_ret = e_ins = loss[v['policy']][v['metric']][0]
            ret, ins = ~m & scope, m
        scale = 2.0 if v['metric'] == 'mae' else 1.0
        for k, want in (('clean_retained', direct_mean(c, ret)), ('exposed_retained', direct_mean(e_ret, ret)),
                        ('clean_exposed_units', direct_mean(c, ins)), ('exposed_exposed_units', direct_mean(e_ins, ins)),
                        ('clean_all', direct_mean(c, scope))):
            assert abs(v[k] - want) < 1e-12, (v['policy'], k, v[k], want)
        fam = v['family']
        assert abs(v['exposed_retained'] - v['clean_retained'] - scale * SPILL[fam]
                   + (scale * PY_SHIFT if v['control'] == 'C_py' else 0.0)) < 1e-12, v
        assert abs(v['exposed_exposed_units'] - v['clean_exposed_units'] - scale * DIRECT[fam]
                   + (scale * PY_SHIFT if v['control'] == 'C_py' else 0.0)) < 1e-12, v
        far_expected = 0 if v['policy'] in ('Z', 'Z_complement', 'R', W.PAIRED, 'Z_py') else None
        if far_expected is not None:
            assert v['n_far'] == 0 and math.isnan(v['clean_far']), v
        else:
            assert v['n_far'] > 0 and not math.isnan(v['clean_far']), v


@test
def test_simulated_pairs_as_planted():
    models, pairs = W.pair_tables(SIM['vals'])
    SIM['pairs'] = pairs
    main = [r for r in pairs if r['control'] == 'C']
    bridge = [r for r in pairs if r['control'] == 'C_py']
    assert len(main) == 8 * 6 * 2 and len(bridge) == 2 * 6 * 2
    assert all(r['worlds'] == 16 and r['world_range'] == 'world_01..world_16' for r in main)
    assert all(r['worlds'] == 4 and r['world_range'] == 'world_09..world_12' for r in bridge)
    by_world = {}
    for v in SIM['vals']:
        by_world[(v['control'], v['policy'], v['metric'], v['family'], v['world'])] = v
    for r in pairs:
        worlds = [f'world_{n:02d}' for n in (range(1, 17) if r['control'] == 'C' else range(9, 13))]
        key = (r['control'], r['policy'], r['metric'])
        a = [by_world[key + (r['A'], w)] for w in worlds]
        b = [by_world[key + (r['B'], w)] for w in worlds]
        d0 = np.array([x['clean_retained'] - y['clean_retained'] for x, y in zip(a, b)])
        dd = np.array([x['exposed_retained'] - y['exposed_retained'] for x, y in zip(a, b)])
        ax = np.array([x['exposed_retained'] - y['clean_retained'] for x, y in zip(a, b)])
        scale = 2.0 if r['metric'] == 'mae' else 1.0
        assert abs(r['clean_gap'] - d0.mean()) < 1e-12 and abs(r['gap_after_deletion'] - dd.mean()) < 1e-12
        assert abs(r['differential_spillover'] - scale * (SPILL[r['A']] - SPILL[r['B']])) < 1e-12, r
        assert abs(r['A_exposed_B_clean'] - ax.mean()) < 1e-12
        for name, x in (('clean_gap', d0), ('gap_after_deletion', dd), ('A_exposed_B_clean', ax)):
            lo, hi = t_iv(x)
            assert abs(r[name + '_t_interval'][0] - lo) < 1e-12 and abs(r[name + '_t_interval'][1] - hi) < 1e-12
        idx = W.boot_idx(len(worlds))
        m = d0[idx].mean(axis=1)
        assert r['clean_gap_interval'] == [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]
    for row in models:
        if row['control'] == 'C':
            scale = 2.0 if row['metric'] == 'mae' else 1.0
            assert abs(row['spillover'] - scale * SPILL[row['family']]) < 1e-12
            assert abs(row['tau'] - scale * DIRECT[row['family']]) < 1e-12


def direct_count(pairs, control, policies, metric, which, B):
    sel = [r for r in pairs if r['control'] == control and r['policy'] in policies and r['metric'] == metric]
    out = dict(declared=0, opposite=0, clear_clean=0, clear_clean_recovered=0, covered=0, lost=0, unsupported=0, n=0)
    for r in sel:
        names = ('gap_after_deletion',) if which == 'both_exposed' else ('A_exposed_B_clean', 'A_clean_B_exposed')
        for nm in names:
            d0, (c_lo, c_hi) = r['clean_gap'], r['clean_gap_t_interval']
            g, (lo, hi) = r[nm], r[nm + '_t_interval']
            dec = lo - B > 0 or hi + B < 0
            clear = c_lo > 0 or c_hi < 0
            out['n'] += 1
            out['declared'] += dec
            out['opposite'] += dec and d0 * g < 0
            out['clear_clean'] += clear
            out['clear_clean_recovered'] += dec and clear and d0 * g > 0
            out['covered'] += lo - B <= d0 <= hi + B
            out['lost'] += clear and not dec
            out['unsupported'] += dec and not clear
    return out


@test
def test_simulated_margin_rules():
    Wi, L = SIM['inputs']
    vals, models, pairs, report = W.analyse(Wi, L)
    assert dumps(pairs) == dumps(SIM['pairs'])
    json.dumps(report, allow_nan=False)
    for metric in W.METRICS:
        for part, control, policies, n_pairs in (('main_grid', 'C', W.COMPARED, 36),
                                                 ('control_bridge_descriptive', 'C_py', W.BRIDGE_DESIGNS, 12)):
            rep = report[part][metric]
            assert rep['pairs'] == n_pairs, (part, rep['pairs'])
            for which, n in (('both_exposed', n_pairs), ('one_exposed', 2 * n_pairs)):
                got = rep['t'][which]
                assert got['comparisons'] == n and [c['B'] for c in got['curve']] == W.CURVE_B
                for name, m in W.MARGINS.items():
                    want = direct_count(pairs, control, policies, metric, which, m[which])
                    at = got['margins'][name]
                    assert want['n'] == n and at['B'] == m[which]
                    assert (at['declared'], at['opposite'], at['clear_clean'], at['clear_clean_recovered'],
                            at['lost_leads'], at['unsupported_leads']) == (
                        want['declared'], want['opposite'], want['clear_clean'], want['clear_clean_recovered'],
                        want['lost'], want['unsupported']), (part, metric, which, name, at, want)
                    assert abs(at['coverage_evaluator'] - want['covered'] / n) < 1e-12
                    assert at['recovered_share'] == (want['clear_clean_recovered'] / want['clear_clean']
                                                     if want['clear_clean'] else None)
    # planted: chronos2 leads moirai2 by 0.02 when clean; the differential spillover of 0.02 removes the lead after
    # deletion, so the lead is lost at the main margin in every design and the clean gap is covered only by the
    # conservative margin
    rows = [r for r in pairs if r['control'] == 'C' and r['policy'] in W.COMPARED and r['metric'] == W.PRIMARY
            and (r['A'], r['B']) == ('chronos2', 'moirai2')]
    assert len(rows) == 6
    for r in rows:
        lo, hi = r['gap_after_deletion_t_interval']
        assert r['clean_gap_t_interval'][1] < 0 and not (lo - 0.005 > 0 or hi + 0.005 < 0), r
        assert not (lo - 0.005 <= r['clean_gap'] <= hi + 0.005) and lo - 0.035 <= r['clean_gap'] <= hi + 0.035
    main = report['main_grid'][W.PRIMARY]['t']['both_exposed']['margins']['main']
    assert main['lost_leads'] >= 6 and main['opposite'] == 0, main


@test
def test_missing_world_left_out():
    Wi, L = simulated(drop={('tirex', 'world_05', 'Q')})
    vals = W.wiki_values(Wi, L)
    models, pairs = W.pair_tables(vals)
    for r in pairs + models:
        if r['control'] == 'C' and r['policy'] == 'Q':
            assert r['worlds'] == 15 and r['worlds_missing'] == {'tirex': ['world_05']}, r
        elif r['control'] == 'C':
            assert r['worlds'] == 16 and 'worlds_missing' not in r, r


@test
def test_family_without_worlds_listed():
    Wi, L = simulated(drop={('tirex', f'world_{n:02d}', 'Q') for n in range(1, 17)})
    vals = W.wiki_values(Wi, L)
    models, pairs = W.pair_tables(vals)
    assert not [r for r in pairs + models if r['control'] == 'C' and r['policy'] == 'Q']
    gone = W.keys_without_worlds(vals)
    assert sorted((k['control'], k['policy'], k['metric']) for k in gone) == [('C', 'Q', m) for m in sorted(W.METRICS)]
    assert all(k['worlds'] == 0 and k['worlds_by_family']['tirex'] == [] for k in gone), gone
    assert W.analyse(Wi, L)[3]['keys_without_worlds'] == gone


@test
def test_frozen_reading_with_stand_ins():
    """read_losses with the functions of the frozen reading replaced by stand-ins serving the simulated worlds: the
    losses reach the analysis unchanged; sessions of one family with different initial states stop the reading."""
    import shutil
    import tempfile
    import analyze_tpami_main_wiki_v01 as A
    Wi, L = simulated()
    names = ('verify_frozen', 'utc', 'rel', 'world_inputs', 'session_run', 'verify_session', 'engineering',
             'world_models', 'losses_of')
    real = {k: getattr(A, k) for k in names}
    real_m = (A.M.design, A.M.world_policies)
    tmp = Path(tempfile.mkdtemp(prefix='wiki_stand_ins_'))
    states = {}
    try:
        for fam in W.FAMILIES:
            for part in ('old', 'new'):
                (tmp / f'{fam}_{part}_verification.json').write_text('{}')
        A.verify_frozen = lambda: ({}, dict(created_utc='2026-12-01T00:00:00Z'))
        A.utc = lambda x: x
        A.rel = lambda p: Path(p).name
        A.M.design = lambda: {}
        A.M.world_policies = lambda w: sorted(L[W.FAMILIES[0]][w])
        A.world_inputs = lambda w, d: Wi[w]
        A.session_run = lambda session, ver, fr: (session, dict(jobs_completed_utc='2026-12-02T00:00:00Z'))
        A.verify_session = lambda session, run, d, Wd, f_utc, c_utc: ([], {}, {})
        A.engineering = lambda session, jobs, recs, pr, vrec: dict(initial_state_sha256=states.get(session, 'one'))
        A.world_models = lambda fam, w, preds: {m: (fam, w, m) for m in L[fam][w]}
        A.losses_of = lambda p, wi: L[p[0]][p[1]][p[2]]
        W2, L2, inputs = W.read_losses(tmp)
        assert sorted(W2) == sorted(Wi) and inputs['models_missing'] == {}
        assert sorted(inputs['session_records']) == sorted(f'{f}_{p}' for f in W.FAMILIES for p in ('old', 'new'))
        assert dumps(W.analyse(W2, L2)[1:]) == dumps(W.analyse(Wi, L)[1:])
        states['tirex_new'] = 'another'
        try:
            W.read_losses(tmp)
            raise AssertionError('read sessions that started from different initial states')
        except RuntimeError as exc:
            assert 'initial states' in str(exc), exc
    finally:
        for k, v in real.items():
            setattr(A, k, v)
        A.M.design, A.M.world_policies = real_m
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report')
    ap.add_argument('--no-stations', action='store_true', help='skip the reproduction of phase A (station data absent)')
    a = ap.parse_args()
    tests = [] if a.no_stations else [test_station_values_reproduced, test_station_tables_reproduced,
                                      test_station_curves_and_first_margins_reproduced]
    tests += [test_margins_are_the_station_first_margins, test_t_quantiles, test_simulated_world_values,
              test_simulated_pairs_as_planted, test_simulated_margin_rules, test_missing_world_left_out,
              test_family_without_worlds_listed, test_frozen_reading_with_stand_ins]
    for fn in tests:
        fn()
    n_fail = sum(not r['passed'] for r in RESULTS)
    summary = dict(suite='wiki_model_comparison', tests=len(RESULTS), failed=n_fail, stations=not a.no_stations,
                   written_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                   python=platform.python_version(), numpy=np.__version__, script_sha256=W.sha(W.__file__),
                   test_sha256=W.sha(__file__), phase_a_script_sha256=W.sha(V3.__file__), results=RESULTS)
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=1) + '\n')
    print(f'wiki model comparison tests: {len(RESULTS) - n_fail} passed, {n_fail} failed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
