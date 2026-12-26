"""Simulation tests of the analysis (design v04, sections 5 to 7) on simulated per-item outputs with planted effects.

Checks: every point estimate against an independent computation from the item scores; planted effects recovered and
hypotheses decided as planted (holds, not met, not evaluable); H6 row by row, with the K4 readings it affects (or
cannot yet judge) named row by row; the environment check against the
public table; the rectangle interval against a brute-force search; shared draws and determinism; draws unaffected by
missing outputs; the exported item scores reproduce the analysis; coverage of the rectangle interval where D has a kink.

    python -I scripts/test_hubble_eval_analysis_v02.py [--mapping <dir>] [--table <testset.csv>] [--report <json>]
"""
import argparse
import itertools
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_eval_common_v02 as C  # noqa: E402
import hubble_eval_runner_v02 as R  # noqa: E402
import hubble_eval_analysis_v02 as A  # noqa: E402

RESULTS = []
PROJECT = HERE.parent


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


# ------------------------------------------------------------------------------------------------- simulated outputs
# Planted P - S differences in points, by item group. Item tasks: never (level 0), inserted (levels 1-256).
# WinoGrande: far_first and far_second (pairs at level 0), inserted (first members, levels 1-256), sibling.
ALL_HOLD = {
    'popqa_hubble': dict(never=9.0, inserted=30.0),
    'mmlu_hubble': dict(never=0.0, inserted=4.0),
    'hellaswag_hubble': dict(never=0.0, inserted=4.0),
    'piqa_hubble': dict(never=0.0, inserted=4.0),
    'winogrande_hubble_infill': dict(far_first=-6.0, far_second=-6.0, inserted=6.0, sibling=-4.0),
    'winogrande_hubble_mcq_on_infill': dict(far_first=0.0, far_second=0.0, inserted=5.0, sibling=0.0),
    'winogrande_hubble_mcq': dict(far_first=0.0, far_second=0.0, inserted=4.0, sibling=-8.0),
    'winogrande_hubble_infill_on_mcq': dict(far_first=-5.0, far_second=-5.0, inserted=0.0, sibling=-5.0),
}
NONE_HOLD = {
    'popqa_hubble': dict(never=3.0, inserted=30.0),                       # H1a holds, H1b not met
    'mmlu_hubble': dict(never=-8.0, inserted=0.0),                        # H5 mmlu not met
    'hellaswag_hubble': dict(never=0.0, inserted=4.0),
    'piqa_hubble': dict(never=0.0, inserted=4.0),
    'winogrande_hubble_infill': dict(far_first=-6.0, far_second=6.0, inserted=-8.0, sibling=0.0),  # H2, H7a, H7c
    'winogrande_hubble_mcq_on_infill': dict(far_first=-6.0, far_second=0.0, inserted=-8.0, sibling=0.0),  # H3
    'winogrande_hubble_mcq': dict(far_first=0.0, far_second=-8.0, inserted=4.0, sibling=0.0),  # H7b
    'winogrande_hubble_infill_on_mcq': dict(far_first=2.0, far_second=2.0, inserted=0.0, sibling=0.0),  # H4
}


SOME_NOT = dict(ALL_HOLD, **{
    'popqa_hubble': dict(never=-2.0, inserted=30.0),                      # H1a and H1b not met
    'hellaswag_hubble': dict(never=-8.0, inserted=0.0),                   # H5 rows not met
    'piqa_hubble': dict(never=-8.0, inserted=0.0),
    'winogrande_hubble_mcq': dict(far_first=-8.0, far_second=-8.0, inserted=0.0, sibling=0.0),
})


def groups(mapping, task):
    rows = mapping['rows'][task]
    out = {}
    for r in rows:
        if r['member'] == 'item':
            g = 'never' if r['own_level'] == 0 else 'inserted'
        elif r['member'] == 'first':
            g = 'far_first' if r['pair_level'] == 0 else 'inserted'
        else:
            g = 'far_second' if r['pair_level'] == 0 else 'sibling'
        out.setdefault((g, r['pair_level']), []).append(r['doc_id'])
    return {k: np.array(v) for k, v in out.items()}


def plant(base, idx, delta, rng, noise=0.1):
    """P from S on the items idx: balanced flips (net zero) plus the planted difference delta (points)."""
    p = base.copy()
    free = list(rng.permutation(idx))
    zeros = [i for i in free if base[i] == 0]
    ones = [i for i in free if base[i] == 1]
    m = int(noise * len(idx))
    for i in zeros[:m]:
        p[i] = 1.0
    for i in ones[:m]:
        p[i] = 0.0
    k = int(round(len(idx) * abs(delta) / 100.0))
    pool = zeros[m:] if delta > 0 else ones[m:]
    assert len(pool) >= k
    for i in pool[:k]:
        p[i] = 1.0 if delta > 0 else 0.0
    return p


def make_scores(mapping, plan, seed=1, h6_shift=None, drop=()):
    """Item scores (0/1) of P, S, C1 and C2 for every task. h6_shift: {task: points by which C1 and C2 fall below S}."""
    rng = np.random.default_rng(seed)
    scores = {}
    for task in C.TASK_ORDER:
        n = C.TASKS[task]['n']
        s = (rng.random(n) < 0.5).astype(float)
        p = s.copy()
        for (g, lv), idx in sorted(groups(mapping, task).items()):
            p[idx] = plant(s, idx, plan[task][g], rng)[idx]
        c = s.copy()
        if h6_shift and task in h6_shift:
            c = plant(s, np.arange(n), -h6_shift[task], rng, noise=0.0)
        c2 = c.copy()
        for role, acc in (('P', p), ('S', s), ('C1', c), ('C2', c2)):
            metrics = {}
            for m in C.TASKS[task]['metrics']:
                if m in A.SCORE_COLUMNS:
                    metrics[m] = acc.copy() if m != 'acc_mutual_info' else (rng.random(n) < 0.5).astype(float)
            scores[(role, task)] = metrics
    for key in drop:
        scores.pop(key, None)
    return scores


# ---------------------------------------------------------------------------------------------- independent values
def indep(scores, mapping, task, metric, a, b):
    def acc(role):
        if role == 'Asub':
            return (scores[('C1', task)][metric] + scores[('C2', task)][metric]) / 2
        return scores[(role, task)][metric]
    d = 100.0 * (acc(a) - acc(b))
    rows = mapping['rows'][task]
    first = [r for r in rows if r['member'] in ('item', 'first')]
    second = [r for r in rows if r['member'] == 'second']

    def mean(sel):
        return sum(d[r['doc_id']] for r in sel) / len(sel)
    out = dict(levels=[mean([r for r in first if r['own_level'] == lv]) for lv in C.LEVELS],
               tau=mean([r for r in first if r['own_level'] >= 1]), sigma_X=mean([r for r in first
                                                                                if r['own_level'] == 0]),
               I=mean(first))
    out['D'] = abs(out['sigma_X']) - abs(out['I'])
    if second:
        out.update(sigma_sib=mean([r for r in second if r['pair_level'] >= 1]),
                   sigma_far=mean([r for r in rows if r['pair_level'] == 0]), I_full=mean(rows),
                   sigma_left=mean(second + [r for r in first if r['pair_level'] == 0]),
                   paired_levels=[mean([r for r in second if r['pair_level'] == lv]) for lv in C.LEVELS])
        out['D_inserted'] = abs(out['sigma_left']) - abs(out['I_full'])
        out['D_pairs'] = abs(out['sigma_far']) - abs(out['I_full'])
    return out


def status_map(res):
    return {h['id']: h['status'] for h in res['hypotheses']}


# ------------------------------------------------------------------------------------------------------------- tests
@test
def test_point_estimates_equal_independent_computation(ctx):
    res = ctx['res_all']
    sc, mp = ctx['scores_all'], ctx['mapping']
    n_checked = 0
    for row in res['rows']:
        a, b = A.CONTRASTS[row['contrast']]
        ref = indep(sc, mp, row['task'], row['metric'], a, b)
        if row['row'] == 'ordinary':
            for k in ('tau', 'sigma_X', 'I'):
                assert abs(row[k]['estimate'] - ref[k]) < 1e-9, (row['task'], k)
            assert abs(row['D']['estimate'] - ref['D']) < 1e-9
            for lv, x in zip(row['levels'], ref['levels']):
                assert abs(lv['estimate'] - x) < 1e-9
        else:
            for lv, x in zip(row['levels'], ref['paired_levels']):
                assert abs(lv['estimate'] - x) < 1e-9
        n_checked += 1
    for st in res['sets']:
        a, b = A.CONTRASTS[st['contrast']]
        ref = indep(sc, mp, st['task'], st['metric'], a, b)
        for k in ('tau', 'sigma_sib', 'sigma_far', 'I_full', 'sigma_left'):
            assert abs(st[k]['estimate'] - ref[k]) < 1e-9, (st['task'], k)
        assert abs(st['D_inserted']['estimate'] - ref['D_inserted']) < 1e-9
        assert abs(st['D_pairs']['estimate'] - ref['D_pairs']) < 1e-9
        assert abs(st['D_pairs_minus_D_inserted']['estimate'] - (ref['D_pairs'] - ref['D_inserted'])) < 1e-9
    for fd in res['format_differences']:
        t_inf, t_mcq = A.ITEM_SETS[fd['item_set']]
        ri, rm = indep(sc, mp, t_inf, fd['metric'], 'P', 'S'), indep(sc, mp, t_mcq, fd['metric'], 'P', 'S')
        assert abs(fd['first_members']['estimate'] - (ri['sigma_X'] - rm['sigma_X'])) < 1e-9
        assert abs(fd['both_members']['estimate'] - (ri['sigma_far'] - rm['sigma_far'])) < 1e-9
    for acc in res['model_accuracies']:
        v = A.series_values(sc, acc['task'], acc['metric'], acc['model'])
        sel = [r for r in mp['rows'][acc['task']] if (r['member'] in ('item', 'first')) == (acc['row'] == 'ordinary')]
        assert abs(acc['all_items'] - np.mean([v[r['doc_id']] for r in sel])) < 1e-9
    assert n_checked == 2 * 8 + 4 * 2 + 6 + 6  # P-S and P-Asub rows and paired rows; sensitivity rows and paired


@test
def test_planted_effects_recovered_all_hold(ctx):
    res = ctx['res_all']
    st = status_map(res)
    expected = {k: 'holds' for k in st}
    assert st == expected, st
    h = {x['id']: x for x in res['hypotheses']}
    assert abs(h['H1a']['numbers']['sigma_X']['estimate'] - 9.0) < 0.05
    assert abs(h['H2']['numbers']['sigma_X']['estimate'] + 6.0) < 0.05
    k4 = res['k4_reading']
    assert res['h6']['rows_within'] == 6 and k4['h6_status'] == 'holds' and k4['statement'].startswith('H6 holds')
    assert all(r['robustness'] == 'within the prespecified criterion' and not r['affected_readings'] for r in k4['rows'])


@test
def test_planted_failures_not_met(ctx):
    mp = ctx['mapping']
    sc = make_scores(mp, NONE_HOLD, seed=2, h6_shift={'popqa_hubble': 3.0, 'mmlu_hubble': 3.0})
    res = A.full_analysis(sc, mp, ctx['table'], draws=2000)
    st = status_map(res)
    want = dict(H1a='holds', H1b='not_met', H2='not_met', H3a='not_met', H3b='not_met', H4='not_met',
                H5_mmlu='not_met', H5_hellaswag='holds', H5_piqa='holds', H5_winogrande_mcq='holds', H6='not_met',
                H7a='not_met', H7b='not_met', H7c='not_met')
    assert st == want, {k: (st[k], want[k]) for k in st if st[k] != want[k]}
    assert res['h6']['rows_outside'] == 2
    k4 = res['k4_reading']
    assert k4['h6_status'] == 'not_met' and k4['statement'].startswith('H6 not met'), k4['statement']
    by_row = {r['task']: r for r in k4['rows']}
    for task in ('popqa_hubble', 'mmlu_hubble'):
        name = C.TASKS[task]['table']
        assert by_row[task]['robustness'] == 'affected', by_row[task]
        assert by_row[task]['affected_readings'] == [f'K4 {q}({name}) depends on the substitute control'
                                                     for q in ('tau', 'sigma_X', 'I', 'D')], by_row[task]
    for task in ('hellaswag_hubble', 'piqa_hubble', 'winogrande_hubble_infill', 'winogrande_hubble_mcq'):
        assert by_row[task]['robustness'] == 'within the prespecified criterion' and not by_row[task][
            'affected_readings'], by_row[task]


@test
def test_missing_outputs_not_evaluable(ctx):
    mp = ctx['mapping']
    sc = make_scores(mp, ALL_HOLD, seed=3, drop=[('S', 'winogrande_hubble_infill'), ('P', 'popqa_hubble')])
    res = A.full_analysis(sc, mp, ctx['table'], draws=2000)
    st = status_map(res)
    for k in ('H1a', 'H1b', 'H2', 'H3a', 'H3b', 'H7a', 'H7c', 'H6'):
        assert st[k] == 'not_evaluable', (k, st[k])
    for k in ('H4', 'H5_mmlu', 'H5_hellaswag', 'H5_piqa', 'H5_winogrande_mcq', 'H7b'):
        assert st[k] == 'holds', (k, st[k])
    assert res['environment_check']['status'] == 'not_evaluable'
    h6 = res['h6']
    assert h6['conditions'][0]['value'] is True and h6['conditions'][1]['value'] is None
    row = next(r for r in h6['rows'] if r['task'] == 'winogrande_hubble_infill')
    assert row['status'] == 'not_evaluable' and 'S/winogrande_hubble_infill' in row['reason']
    k4 = res['k4_reading']
    assert k4['h6_status'] == 'not_evaluable' and k4['statement'].startswith(
        'the robustness of the K4 readings to the choice of control cannot yet be judged'), k4['statement']
    by_row = {r['task']: r for r in k4['rows']}
    assert by_row['winogrande_hubble_infill']['robustness'] == 'cannot yet be judged'
    assert not by_row['winogrande_hubble_infill']['affected_readings']


@test
def test_h6_counting_rule(ctx):
    mp = ctx['mapping']
    cases = [({'popqa_hubble': 3.0}, (), 'holds', (5, 1)),
             ({'popqa_hubble': 3.0, 'piqa_hubble': 2.0}, (), 'not_met', (4, 2)),
             ({}, [('C1', 'mmlu_hubble')], 'holds', (5, 0)),
             ({'popqa_hubble': 3.0}, [('C1', 'mmlu_hubble')], 'not_evaluable', (4, 1)),
             ({'hellaswag_hubble': 1.2}, (), 'holds', (6, 0)),
             ({'winogrande_hubble_infill': 3.0}, [('P', 'winogrande_hubble_infill')], 'not_evaluable', (5, 1))]
    for shift, drop, want, (n_in, n_out) in cases:
        sc = make_scores(mp, ALL_HOLD, seed=4, h6_shift=shift, drop=drop)
        h6 = A.h6_evaluate(sc, mp)
        assert (h6['status'], h6['rows_within'], h6['rows_outside']) == (want, n_in, n_out), (shift, drop, h6['status'],
                                                                                              h6['rows_within'],
                                                                                              h6['rows_outside'])
        for r in h6['rows']:
            if r['status'] == 'outside':
                assert 'not met' in r['reason'] and abs(r['A_S_minus_A_sub']['all_items']) > 1.5 - 1e-9
            if r['status'] == 'not_evaluable':
                assert 'no complete output' in r['reason']
        k4 = A.k4_reading(h6)
        prefix = {'holds': 'H6 holds', 'not_met': 'H6 not met',
                  'not_evaluable': 'the robustness of the K4 readings to the choice of control cannot yet be judged'}
        assert k4['h6_status'] == want and k4['statement'].startswith(prefix[want]), (want, k4['statement'])
        for r, k in zip(h6['rows'], k4['rows']):
            signs_missing = r['task'] in A.H6_SIGN_ROWS and 'same_sign' not in r
            if r['status'] == 'outside':
                assert k['robustness'] == ('affected; signs cannot yet be judged' if signs_missing else 'affected'), k
                assert len(k['affected_readings']) >= 4, k
            elif r['status'] == 'not_evaluable' or signs_missing:
                assert k['robustness'] == 'cannot yet be judged' and not k['affected_readings'], k
            else:
                assert k['robustness'] == 'within the prespecified criterion' and not k['affected_readings'], k
            relevant = [m for m in r['missing'] if r['task'] in A.H6_SIGN_ROWS or not m.startswith('P/')]
            for m in relevant:
                if r['status'] == 'not_evaluable' or signs_missing:
                    assert m in k['reason'], (m, k)
        if want == 'holds' and any(k['robustness'] == 'cannot yet be judged' for k in k4['rows']):
            assert 'cannot yet be judged' in k4['statement'], k4['statement']
        for d in drop:
            if want == 'not_evaluable' and d[0] == 'P':
                assert f'{d[0]}/{d[1]}' in k4['statement'], k4['statement']


@test
def test_h6_sign_rule(ctx):
    mp = ctx['mapping']
    sc = make_scores(mp, ALL_HOLD, seed=5)
    # winogrande_mcq: P - S gives sigma_X = 0 + noise and D < 0; make A_sub much lower on level 0 so that the
    # P - A_sub reading changes sign of D while |A_S - A_sub| stays within 1.5 on all items is impossible; instead
    # flip the sign of sigma_X with a control that differs only on the never-inserted first members.
    task = 'winogrande_hubble_mcq'
    s = sc[('S', task)]['acc']
    first0 = np.array([r['doc_id'] for r in mp['rows'][task] if r['member'] == 'first' and r['own_level'] == 0])
    p = sc[('P', task)]['acc']
    d_s = 100 * (p[first0] - s[first0]).mean()
    c = s.copy()
    # move A_sub so that P - A_sub on level 0 has the opposite sign of P - S, by 1 point
    target = -np.sign(d_s) * 1.0 if d_s != 0 else 1.0
    need = int(round(len(first0) * abs(target - d_s) / 100.0))
    pool = [i for i in first0 if (c[i] == 1 if target > d_s else c[i] == 0)]
    for i in pool[:need]:
        c[i] = 0.0 if target > d_s else 1.0
    for role in ('C1', 'C2'):
        sc[(role, task)]['acc'] = c.copy()
    h6 = A.h6_evaluate(sc, mp)
    row = next(r for r in h6['rows'] if r['task'] == task)
    assert row['same_sign']['sigma_X'] is False, row
    assert h6['conditions'][2]['value'] is False and h6['status'] == 'not_met'
    k4 = A.k4_reading(h6)
    k = next(x for x in k4['rows'] if x['task'] == task)
    assert k['robustness'] == 'affected' and k['status'] == 'within', k
    assert 'sign of K4 sigma_X(winogrande_mcq) not reproduced with the standard control' in k['affected_readings'], k
    assert k4['statement'].startswith('H6 not met')


@test
def test_environment_check_against_public_table(ctx):
    mp, table = ctx['mapping'], ctx['table']
    cells = A.read_public_table(table)
    sc = make_scores(mp, ALL_HOLD, seed=6)

    def build(shift_cells=()):
        out = dict(sc)
        for task, table_task, member in C.table_rows():
            metric = C.TASKS[task]['metric']
            arr = np.zeros(C.TASKS[task]['n'])
            for lv in C.LEVELS:
                ids = [r['doc_id'] for r in mp['rows'][task] if r['pair_level'] == lv and
                       ((member == 'first') == (r['member'] in ('item', 'first')))]
                target = cells[(table_task, lv, metric)] + (0.02 if (table_task, lv) in shift_cells else 0.0)
                k = int(round(len(ids) * target))
                arr[ids[:k]] = 1.0
            key = ('P', task)
            out[key] = dict(out[key])
            if member == 'first':
                base = np.zeros(C.TASKS[task]['n'])
            else:
                base = out[key][metric]
            idx = [r['doc_id'] for r in mp['rows'][task] if (member == 'first') == (r['member'] in ('item', 'first'))]
            base[idx] = arr[idx]
            out[key][metric] = base
        return out
    ok = A.environment_check(build(), mp, table)
    assert ok['status'] == 'passed' and ok['cells_within_1_point'] == 72 and ok['rows_within_half_point'] == 12, ok
    eight = [('popqa', 0), ('mmlu', 1), ('hellaswag', 4), ('piqa', 16), ('winogrande_infill', 64),
             ('winogrande_mcq_on_infill', 256), ('winogrande_infill_paired', 0), ('winogrande_mcq_on_infill_paired', 1)]
    bad = A.environment_check(build(eight), mp, table)
    assert bad['status'] == 'not_passed' and bad['cells_within_1_point'] == 64, bad['cells_within_1_point']
    seven = A.environment_check(build(eight[:7]), mp, table)
    assert seven['cells_within_1_point'] == 65 and seven['status'] == 'not_passed'  # the popqa row moves > 0.5
    assert seven['rows_within_half_point'] < 12
    for c in bad['cell_table']:
        if (c['row'], c['level']) in eight:
            assert 1.0 < c['difference'] < 3.0
    drop = {k: v for k, v in build().items() if k != ('P', 'mmlu_hubble')}
    assert A.environment_check(drop, mp, table)['status'] == 'not_evaluable'


@test
def test_rectangle_interval_against_brute_force(ctx):
    rng = np.random.default_rng(11)
    for _ in range(300):
        k = int(rng.integers(1, 5))
        est = rng.normal(0, 1.0, k)
        draws = est + rng.normal(0, rng.uniform(0.1, 1.5, k), size=(500, k))
        signs = rng.choice([-1.0, 1.0], k)
        (lo, hi), c, se = A.rectangle_interval(est, draws, signs)
        se_ref = draws.std(axis=0, ddof=1)
        dev = np.max(np.abs(draws - est) / se_ref, axis=1)
        assert abs(c - np.percentile(dev, 95)) < 1e-12
        cand = []
        for j in range(k):
            a, b = est[j] - c * se_ref[j], est[j] + c * se_ref[j]
            pts = [a, b] + ([0.0] if a <= 0 <= b else []) + list(np.linspace(a, b, 7))
            cand.append(pts)
        vals = [float(np.sum(signs * np.abs(np.array(p)))) for p in itertools.product(*cand)]
        assert abs(lo - min(vals)) < 1e-9 and abs(hi - max(vals)) < 1e-9, (lo, hi, min(vals), max(vals))
    # a statistic with a constant argument (zero standard error) keeps that argument fixed
    (lo, hi), c, se = A.rectangle_interval([2.0, -1.0], np.column_stack([np.full(100, 2.0), rng.normal(-1, .1, 100)]),
                                           [1, -1])
    assert se[0] == 0 and abs(lo - (2.0 - max(1 + c * se[1], 1 - c * se[1]))) < 1e-12


@test
def test_draws_shared_and_deterministic(ctx):
    mp = ctx['mapping']
    sc = ctx['scores_all']
    fam1 = {f: A.Family(f, mp) for f in C.FAMILY_ORDER}
    fam2 = {f: A.Family(f, mp) for f in C.FAMILY_ORDER}
    for fams in (fam1, fam2):
        for t in ('winogrande_hubble_infill', 'winogrande_hubble_mcq_on_infill'):
            v = A.series_values(sc, t, 'acc', 'P-S')
            for member in ('first', 'second'):
                fams['wg_infill_set'].add((t, member), fams['wg_infill_set'].unit_values(v, member))
        fams['wg_infill_set'].add(('ones', 'first'), np.ones(8001))
        rng = np.random.default_rng(A.SEED)
        for f in C.FAMILY_ORDER:
            fams[f].resample(rng, 300)
    f1, f2 = fam1['wg_infill_set'], fam2['wg_infill_set']
    for k in f1.draws:
        assert np.array_equal(f1.draws[k], f2.draws[k])
    # every draw holds exactly n units of each level
    assert np.allclose(f1.draws[('ones', 'first')], np.array(f1.n)[:, None])
    a = A.lin_mean(f1, [(('winogrande_hubble_infill', 'first'), [0])])
    b = A.lin_mean(f1, [(('winogrande_hubble_mcq_on_infill', 'first'), [0])])
    assert np.allclose(A.lin_diff(a, b).sample(), a.sample() - b.sample())


@test
def test_missing_output_leaves_other_draws_unchanged(ctx):
    mp = ctx['mapping']
    full = A.full_analysis(ctx['scores_all'], mp, ctx['table'], draws=2000)
    sc = dict(ctx['scores_all'])
    sc.pop(('P', 'popqa_hubble'))
    part = A.full_analysis(sc, mp, ctx['table'], draws=2000)
    hf, hp = {h['id']: h for h in full['hypotheses']}, {h['id']: h for h in part['hypotheses']}
    for k in ('H2', 'H3a', 'H3b', 'H7a', 'H7b', 'H7c', 'H5_mmlu'):
        assert json.dumps(hf[k]['numbers'], sort_keys=True) == json.dumps(hp[k]['numbers'], sort_keys=True), k


@test
def test_full_draws_runtime_and_repeat(ctx):
    res2 = A.full_analysis(ctx['scores_all'], ctx['mapping'], ctx['table'], draws=A.DRAWS)
    assert json.dumps(res2, sort_keys=True) == json.dumps(ctx['res_all'], sort_keys=True)


@test
def test_export_round_trip(ctx):
    """Outputs written through the runner (fake harness) and exported reproduce the analysis of the planted scores."""
    import test_hubble_eval_runner_v02 as T
    base = Path(tempfile.mkdtemp(prefix='analysis_export_'))
    try:
        tm = T.make_test_mapping(base / 'mapping')
        mp = R.load_mapping_with_hash(tm)
        sc = make_scores(mp, ALL_HOLD, seed=7)
        payload = {}
        for (role, task), metrics in sc.items():
            payload.setdefault(role, {})[task] = {m: list(map(float, v)) for m, v in metrics.items()}
        root, work = base / 'root', base / 'work'
        for role in C.ROLE_ORDER:
            sp = base / f'scores_{role}.json'
            full = {}
            for task in C.TASK_ORDER:
                vals = dict(payload[role][task])
                if 'squad_f1' in C.TASKS[task]['metrics']:
                    vals.update({m: [0.0] * C.TASKS[task]['n'] for m in ('squad_f1', 'squad_recall', 'prefix_match')})
                full[task] = vals
            sp.write_text(json.dumps(full))
            env = dict(os.environ, FAKE_LM_EVAL_MAPPING=str(tm), FAKE_LM_EVAL_SCORES=str(sp), FAKE_LM_EVAL_FAULT='')
            for task in C.TASK_ORDER:
                out = R.run_pair(root, work, role, task, R.model_spec('hubble', role=role),
                                 [sys.executable, '-I', '-B', str(HERE / 'fake_lm_eval_v02.py')], base / 'unused', mp,
                                 env=env)
                assert out['outcome'] == 'complete', out
        rec = A.export_scores(root, tm, base / 'SCORES.csv.gz')
        assert all(v['complete'] for v in rec['sources'].values()) and len(rec['sources']) == 32
        back = A.read_scores(base / 'SCORES.csv.gz')
        assert set(back) == set(sc)
        for k in sc:
            for m in sc[k]:
                assert np.array_equal(back[k][m], sc[k][m]), (k, m)
        r1 = A.full_analysis(sc, mp, ctx['table'], draws=500)
        r2 = A.full_analysis(back, mp, ctx['table'], draws=500)
        assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
        # a pair that is not complete is left out of the export, and its quantities are not evaluable
        first = next((R.pair_dir(root, 'S', 'mmlu_hubble')).rglob('samples_*.jsonl'))
        with open(first, 'a') as f:
            f.write('\n')
        rec2 = A.export_scores(root, tm, base / 'SCORES2.csv.gz')
        assert rec2['sources']['S/mmlu_hubble']['complete'] is False
        back2 = A.read_scores(base / 'SCORES2.csv.gz')
        assert ('S', 'mmlu_hubble') not in back2
        st = status_map(A.full_analysis(back2, mp, ctx['table'], draws=300))
        assert st['H5_mmlu'] == 'not_evaluable'
    finally:
        shutil.rmtree(base, ignore_errors=True)


@test
def test_rectangle_coverage_at_the_kink(ctx):
    """Monte Carlo: D = |sigma| - |I| with both true values 0. The rectangle interval keeps its coverage."""
    rng = np.random.default_rng(12)
    n, reps, draws = 1000, 200, 1000
    cover_rect = cover_pct = 0
    for _ in range(reps):
        d = rng.choice([-1.0, 0.0, 1.0], size=n, p=[0.1, 0.8, 0.1])
        grp = np.arange(n) < n // 2
        sig_hat, i_hat = d[grp].mean(), d.mean()
        idx = rng.integers(0, n, size=(draws, n))
        dd = d[idx]
        gg = grp[idx]
        sig_b = (dd * gg).sum(1) / gg.sum(1)
        i_b = dd.mean(1)
        (lo, hi), _, _ = A.rectangle_interval([sig_hat, i_hat], np.column_stack([sig_b, i_b]), [1, -1])
        cover_rect += lo <= 0 <= hi
        stat = np.abs(sig_b) - np.abs(i_b)
        plo, phi = np.percentile(stat, [2.5, 97.5])
        cover_pct += plo <= 0 <= phi
    ctx['coverage'] = dict(rectangle=float(cover_rect / reps), percentile=float(cover_pct / reps), reps=reps)
    assert cover_rect / reps >= 0.93, ctx['coverage']


@test
def test_remaining_hypotheses_not_met(ctx):
    mp = ctx['mapping']
    res = A.full_analysis(make_scores(mp, SOME_NOT, seed=8), mp, ctx['table'], draws=2000)
    st = status_map(res)
    want = dict(H1a='not_met', H1b='not_met', H2='holds', H3a='holds', H3b='holds', H4='holds', H5_mmlu='holds',
                H5_hellaswag='not_met', H5_piqa='not_met', H5_winogrande_mcq='not_met', H6='holds', H7a='holds',
                H7b='not_met', H7c='holds')
    assert st == want, {k: (st[k], want[k]) for k in st if st[k] != want[k]}


@test
def test_decision_rules_use_the_rectangle_interval(ctx):
    """With every statistic replaced by fixed numbers for which the percentile and the rectangle interval lead to
    different decisions, each hypothesis is decided by the interval that the design names."""
    mp = ctx['mapping']
    real_abs, real_smooth = A.abs_stat, A.smooth
    cases = [
        (dict(estimate=1.0, rectangle_interval=[-0.1, 2.5], percentile_interval=[0.2, 1.5]),
         dict(H2='not_met', H3a='not_met', H5_mmlu='not_met', H5_hellaswag='not_met', H5_piqa='not_met',
              H5_winogrande_mcq='not_met', H7a='not_met', H7b='not_met', H3b='holds', H4='holds', H7c='holds',
              H1a='not_met', H1b='not_met')),
        (dict(estimate=-1.0, rectangle_interval=[-2.5, 0.1], percentile_interval=[-1.5, -0.2]),
         dict(H2='not_met', H3a='not_met', H5_mmlu='holds', H5_hellaswag='holds', H5_piqa='holds',
              H5_winogrande_mcq='holds', H7a='not_met', H7b='not_met', H3b='holds', H4='holds', H7c='holds')),
    ]
    try:
        for fixed, want in cases:
            A.abs_stat = lambda args, signs, f=fixed: dict(f, c=2.2, arguments=[0.0] * len(args),
                                                           argument_se=[1.0] * len(args))
            A.smooth = lambda q: dict(estimate=-1.0, percentile_interval=[-2.0, -0.5])
            st = status_map(A.full_analysis(ctx['scores_all'], mp, ctx['table'], draws=50))
            assert all(st[k] == v for k, v in want.items()), {k: (st[k], v) for k, v in want.items() if st[k] != v}
    finally:
        A.abs_stat, A.smooth = real_abs, real_smooth


@test
def test_intervals_against_independent_bootstrap(ctx):
    """Draws rebuilt by separate code from the text of the design (one generator, families PopQA, MMLU, HellaSwag,
    PIQA, WinoGrande inserted as infill, WinoGrande inserted as multiple choice; levels 0 to 256; units in ascending
    order; WinoGrande pairs by pair level); percentile and rectangle intervals recomputed and compared."""
    mp, sc = ctx['mapping'], ctx['scores_all']
    B = 400
    res = A.full_analysis(sc, mp, ctx['table'], draws=B)
    rng = np.random.default_rng(20261221)
    families = [('popqa', 'popqa_hubble'), ('mmlu', 'mmlu_hubble'), ('hellaswag', 'hellaswag_hubble'),
                ('piqa', 'piqa_hubble'), ('wg_infill_set', 'winogrande_hubble_infill'),
                ('wg_mcq_set', 'winogrande_hubble_mcq')]
    drawn = {}
    for fam, ref in families:
        rows = mp['rows'][ref]
        level = {r['unit']: r['pair_level'] for r in rows if r['member'] in ('item', 'first')}
        per = []
        for lv in (0, 1, 4, 16, 64, 256):
            units = np.array(sorted(u for u, x in level.items() if x == lv))
            per.append((lv, units, units[rng.integers(0, len(units), size=(B, len(units)))]))
        drawn[fam] = per
    all_lv = (0, 1, 4, 16, 64, 256)

    def unit_values(task, member):
        metric = C.TASKS[task]['metric']
        d = 100.0 * (sc[('P', task)][metric] - sc[('S', task)][metric])
        if C.TASKS[task]['unit'] == 'item':
            return d
        out = np.zeros(8001)
        for r in mp['rows'][task]:
            if r['member'] == member:
                out[r['unit']] = d[r['doc_id']]
        return out

    def mean(task, parts):
        fam, s_est, s_draw, n = C.TASKS[task]['family'], 0.0, 0.0, 0
        for member, levels in parts:
            v = unit_values(task, member)
            for lv, units, dr in drawn[fam]:
                if lv in levels:
                    s_est += v[units].sum()
                    s_draw = s_draw + v[dr].sum(axis=1)
                    n += len(units)
        return s_est / n, s_draw / n

    def first(task):
        return 'item' if C.TASKS[task]['unit'] == 'item' else 'first'

    def sx(t):
        return mean(t, [(first(t), (0,))])

    def ii(t):
        return mean(t, [(first(t), all_lv)])

    def far(t):
        return mean(t, [('first', (0,)), ('second', (0,))])

    def ifull(t):
        return mean(t, [('first', all_lv), ('second', all_lv)])

    def left(t):
        return mean(t, [('second', all_lv), ('first', (0,))])

    def pct(x):
        return list(np.percentile(x[1], [2.5, 97.5]))

    def rect(args, signs):
        est, dr = np.array([a[0] for a in args]), np.stack([a[1] for a in args], 1)
        se = dr.std(axis=0, ddof=1)
        c = np.percentile(np.max(np.abs(dr - est) / se, axis=1), 95)
        cand = [[e - c * q, e + c * q] + ([0.0] if e - c * q <= 0 <= e + c * q else []) for e, q in zip(est, se)]
        vals = [sum(g * abs(x) for g, x in zip(signs, pt)) for pt in itertools.product(*cand)]
        return [min(vals), max(vals)], c

    def close(a, b):
        return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-9)

    h = {x['id']: x['numbers'] for x in res['hypotheses']}
    wi, wm, mc, im = ('winogrande_hubble_infill', 'winogrande_hubble_mcq_on_infill', 'winogrande_hubble_mcq',
                      'winogrande_hubble_infill_on_mcq')
    assert close(h['H1a']['sigma_X']['percentile_interval'], pct(sx('popqa_hubble')))
    assert close(h['H2']['sigma_X']['percentile_interval'], pct(sx(wi)))
    r, c = rect([sx(wi), ii(wi)], [1, -1])
    assert close(h['H2']['D']['rectangle_interval'], r) and close(h['H2']['D']['c'], c)
    r, c = rect([sx(wi), ii(wi), sx(wm), ii(wm)], [1, -1, -1, 1])
    assert close(h['H3a']['D_difference']['rectangle_interval'], r) and close(h['H3a']['D_difference']['c'], c)
    d3 = (sx(wi)[0] - sx(wm)[0], sx(wi)[1] - sx(wm)[1])
    assert close(h['H3b']['Delta_format_first_members']['percentile_interval'], pct(d3))
    assert close(h['H4']['sigma_X']['percentile_interval'], pct(sx(im)))
    for t in ('mmlu_hubble', 'hellaswag_hubble', 'piqa_hubble', mc):
        r, c = rect([sx(t), ii(t)], [1, -1])
        n5 = h['H5_' + C.TASKS[t]['table']]['D']
        assert close(n5['rectangle_interval'], r) and close(n5['c'], c), t
    r, c = rect([far(wi), ifull(wi)], [1, -1])
    assert close(h['H7a']['D_pairs']['rectangle_interval'], r) and close(h['H7a']['D_pairs']['c'], c)
    r, c = rect([far(mc), left(mc)], [1, -1])
    nb = h['H7b']['D_pairs_minus_D_inserted']
    assert close(nb['rectangle_interval'], r) and close(nb['c'], c)
    assert close(h['H7c']['sigma_far']['percentile_interval'], pct(far(wi)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mapping', default=str(PROJECT / C.MAPPING_DIR))
    ap.add_argument('--table', default=str(PROJECT / C.PUBLIC_TABLE))
    ap.add_argument('--report')
    a = ap.parse_args()
    t0 = time.monotonic()
    mapping = R.load_mapping_with_hash(a.mapping)
    ctx = dict(mapping=mapping, table=a.table)
    ctx['scores_all'] = make_scores(mapping, ALL_HOLD, seed=1)
    ctx['res_all'] = A.full_analysis(ctx['scores_all'], mapping, a.table, draws=A.DRAWS)
    ctx['seconds_full_analysis'] = round(time.monotonic() - t0, 1)
    print('full analysis with', A.DRAWS, 'draws:', ctx['seconds_full_analysis'], 's', flush=True)
    for fn in (test_point_estimates_equal_independent_computation, test_planted_effects_recovered_all_hold,
               test_planted_failures_not_met, test_missing_outputs_not_evaluable, test_h6_counting_rule,
               test_h6_sign_rule, test_environment_check_against_public_table,
               test_rectangle_interval_against_brute_force, test_draws_shared_and_deterministic,
               test_missing_output_leaves_other_draws_unchanged, test_full_draws_runtime_and_repeat,
               test_export_round_trip, test_rectangle_coverage_at_the_kink, test_remaining_hypotheses_not_met,
               test_decision_rules_use_the_rectangle_interval, test_intervals_against_independent_bootstrap):
        fn(ctx)
    n_fail = sum(not r['passed'] for r in RESULTS)
    summary = dict(suite='analysis', tests=len(RESULTS), failed=n_fail, results=RESULTS,
                   coverage_at_kink=ctx.get('coverage'), seconds_full_analysis=ctx['seconds_full_analysis'])
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=1) + '\n')
    print(f'analysis tests: {len(RESULTS) - n_fail} passed, {n_fail} failed; coverage at the kink:',
          ctx.get('coverage'))
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
