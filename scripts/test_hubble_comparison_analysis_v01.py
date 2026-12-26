"""Simulation tests of the comparison analysis (design protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md, sections 5
to 13) on simulated item scores with planted effects; no Hubble model is used.

Checks: point estimates against an independent computation; draws shared by every stage and model and unchanged by a
missing output; a percentile interval against an independent bootstrap of the registered scheme; declarations,
coverage, errors and recovered comparisons counted by hand; B*, the task margin, the calibration range and the margin
for unknown exposure; the leave-two-out margins; the replication checks holding, not met and not evaluable as
planted; the calibration stage reading no held-out score; the held-out stage refusing a calibration file whose SHA-256
differs or whose spillovers it cannot reproduce; the sizes of the test sets; the classes of the judgement on planted
scenarios and the limits of the zero-gap sets; C1 and its proportional threshold; the timing contrasts; lambda and
its change by the rule of section 11; the held-out tests with acc_mutual_info; the results without the models whose
environment check was not passed, with every result naming the models it uses; the environment check by its rule,
with the rows of other models never converted to numbers; the export of item scores; the code check on the stored
results of the registered evaluation; a full-size run.

    python -I scripts/test_hubble_comparison_analysis_v01.py [--mapping <dir>] [--table <testset.csv>] \
        [--registered-scores <SCORES.csv.gz>] [--registered-result <RESULT.json>] [--report <json>]
"""
import argparse
import copy
import csv
import gzip
import io
import json
import math
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_comparison_common_v01 as C  # noqa: E402
import hubble_comparison_runner_v01 as R  # noqa: E402
import hubble_comparison_analysis_v01 as A  # noqa: E402

REG = A.REG
RESULTS = []
PROJECT = HERE.parent
FEW = 200   # draws for the quick tests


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


# ------------------------------------------------------------------------------------------------- simulated scores
CALIB = [r for pair in C.CONFIGURATIONS.values() for r in pair]
ALL_ROLES = CALIB + list(C.HELD_OUT)


def base_plan():
    """{config or held-out model: {task: (clean accuracy, spillover points, direct effect points)}}: R1 to R5 hold,
    differential spillovers stay within 1 point except where R1 to R5 need them, clean gaps are large."""
    clean = {'1B/100B': 0.40, '1B/500B': 0.46, '8B/100B': 0.56, '8B/500B': 0.64, '1B/100B half depth': 0.34,
             '1B/100B double depth': 0.43}
    plan = {}
    for config, base in clean.items():
        plan[config] = {t: (base, 2.0, 20.0) for t in C.TASK_ORDER}
    for t in ('piqa_hubble', 'hellaswag_hubble'):
        plan['1B/500B'][t] = (0.50, 1.0, 20.0)
        plan['8B/100B'][t] = (0.55, -9.0, 20.0)
    plan['1B/500B']['winogrande_hubble_infill'] = (0.50, 1.0, 20.0)
    plan['8B/100B']['winogrande_hubble_infill'] = (0.55, -9.0, 9.0)
    plan['8B/500B']['winogrande_hubble_infill'] = (0.64, -6.0, 6.0)
    for config in clean:
        plan[config]['winogrande_hubble_mcq'] = (0.50, 0.0, 20.0)
    plan['8B/100B']['winogrande_hubble_mcq'] = (0.50, 6.0, 20.0)
    for m in C.HELD_OUT:
        plan[m] = {t: (plan['1B/100B'][t][0], plan['1B/100B'][t][1], 15.0) for t in C.TASK_ORDER}
    return plan


def role_plan(plan, role):
    """(clean accuracy, spillover, direct effect) of a model on every task; a clean model has no effect."""
    for config, (e, c) in C.CONFIGURATIONS.items():
        if role == e:
            return plan[config]
        if role == c:
            return {t: (v[0], 0.0, 0.0) for t, v in plan[config].items()}
    return plan[role]


def make_scores(mapping, plan, seed=1, drop=()):
    """Item scores of every model from one latent uniform per item and task, so that models are paired over items."""
    rng = np.random.default_rng(seed)
    latent = {t: rng.random(C.TASKS[t]['n']) for t in C.TASK_ORDER}
    latent_mi = {t: rng.random(C.TASKS[t]['n']) for t in C.TASK_ORDER}
    scores = {}
    for role in ALL_ROLES:
        rp = role_plan(plan, role)
        for task in C.TASK_ORDER:
            if (role, task) in drop:
                continue
            rows = mapping['rows'][task]
            own = np.array([r['own_level'] for r in rows])
            first = np.array([r['member'] in ('item', 'first') for r in rows])
            base, sigma, tau = rp[task]
            p = np.full(len(rows), base)
            p = p + np.where(first & (own == 0), sigma / 100.0, 0.0) + np.where(first & (own > 0), tau / 100.0, 0.0)
            p = np.clip(p, 0.0, 1.0)
            arrays = {C.TASKS[task]['metric']: (latent[task] < p).astype(float)}
            if 'acc_mutual_info' in C.TASKS[task]['metrics']:
                arrays['acc_mutual_info'] = (latent_mi[task] < p).astype(float)
            if 'acc_norm' in C.TASKS[task]['metrics']:
                arrays['acc_norm'] = arrays['acc'].copy()
            scores[(role, task)] = arrays
    return scores


def write_scores(path, scores, roles):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(('role', 'task', 'doc_id') + A.SCORE_COLUMNS)
    for role in roles:
        for task in C.TASK_ORDER:
            arrays = scores.get((role, task))
            if arrays is None:
                continue
            for i in range(C.TASKS[task]['n']):
                w.writerow((role, task, i) + tuple(repr(float(arrays[m][i])) if m in arrays else ''
                                                   for m in A.SCORE_COLUMNS))
    Path(path).write_bytes(gzip.compress(buf.getvalue().encode('utf-8'), mtime=0))


def materialize(ctx, scores, name, env=None):
    """A directory with SCORES_<model>.csv.gz for the new models, the registered-style file of P and S, and an
    environment check of every model of section 2: passed, or the status in env (None: no record)."""
    d = ctx['tmp'] / name
    if d.exists():
        shutil.rmtree(d)
    (d / 'scores').mkdir(parents=True)
    write_scores(d / 'REG.csv.gz', scores, ['P', 'S'])
    for role in ALL_ROLES:
        if role in ('P', 'S'):
            continue
        if any(k[0] == role for k in scores):
            write_scores(d / 'scores' / f'SCORES_{role}.csv.gz', scores, [role])
        status = (env or {}).get(role, 'passed')
        if status is not None:
            (d / 'env' / role).mkdir(parents=True)
            (d / 'env' / role / 'ENV_CHECK.json').write_text(json.dumps(dict(environment_check=dict(status=status))))
    return d


def retained_mean(mapping, arrays, task):
    rows = [r for r in mapping['rows'][task] if r['member'] in ('item', 'first') and r['own_level'] == 0]
    return float(np.mean([arrays[C.TASKS[task]['metric']][r['doc_id']] for r in rows]) * 100.0)


def level_mean(mapping, arrays, task, inserted):
    rows = [r for r in mapping['rows'][task] if r['member'] in ('item', 'first') and
            ((r['own_level'] > 0) if inserted else True)]
    return float(np.mean([arrays[C.TASKS[task]['metric']][r['doc_id']] for r in rows]) * 100.0)


def calibrate(ctx, scores, name, draws=FEW, env=None):
    d = materialize(ctx, scores, name, env=env)
    cal = A.run_calibration(d / 'scores', d / 'REG.csv.gz', ctx['mapping'], ctx['table'], d / 'env', draws=draws,
                            with_secondary=False, check_pin=False)
    path = d / 'CALIBRATION.json'
    C.write_json_atomic(path, cal)
    return d, cal, path


def held_out(ctx, d, path, draws=FEW, sha=None):
    return A.held_out(d / 'scores', d / 'REG.csv.gz', ctx['mapping'], path, sha or C.sha256_file(path),
                      d / 'env', draws=draws, check_pin=False)


# ------------------------------------------------------------------------------------------------------------ tests
@test
def test_quantities_equal_independent_computation(ctx):
    cal, scores, mp = ctx['cal'], ctx['scores'], ctx['mapping']
    worst = 0.0
    for config, (e, c) in C.CONFIGURATIONS.items():
        for task in C.ROWS:
            got = cal['primary']['configurations'][config][task]
            clean = retained_mean(mp, scores[(c, task)], task)
            exposed = retained_mean(mp, scores[(e, task)], task)
            tau = level_mean(mp, scores[(e, task)], task, True) - level_mean(mp, scores[(c, task)], task, True)
            all_i = level_mean(mp, scores[(e, task)], task, False) - level_mean(mp, scores[(c, task)], task, False)
            for k, v in (('clean', clean), ('exposed', exposed), ('sigma_X', exposed - clean), ('tau', tau),
                         ('I', all_i)):
                worst = max(worst, abs(got[k]['estimate'] - v))
            assert abs(got['D']['estimate'] - (abs(exposed - clean) - abs(all_i))) < 1e-9
    for rec in cal['primary']['both_exposed'][:30]:
        (ea, ca), (eb, cb), t = C.CONFIGURATIONS[rec['A']], C.CONFIGURATIONS[rec['B']], rec['task']
        d0 = retained_mean(mp, scores[(ca, t)], t) - retained_mean(mp, scores[(cb, t)], t)
        dd = retained_mean(mp, scores[(ea, t)], t) - retained_mean(mp, scores[(eb, t)], t)
        worst = max(worst, abs(rec['clean_gap']['estimate'] - d0), abs(rec['gap']['estimate'] - dd),
                    abs(rec['bias']['estimate'] - (dd - d0)))
    assert worst < 1e-9, worst
    assert len(cal['primary']['both_exposed']) == 90 and len(cal['primary']['one_exposed']) == 180


@test
def test_margins_from_spillovers(ctx):
    cal = ctx['cal']
    for task in C.ROWS:
        sig = [cal['primary']['configurations'][c][task]['sigma_X']['estimate'] for c in C.CONFIGURATIONS]
        m = cal['primary']['margins'][task]
        lo, hi = min([0.0] + sig), max([0.0] + sig)
        assert abs(m['range'][0] - lo) < 1e-12 and abs(m['range'][1] - hi) < 1e-12
        assert abs(m['unknown'] - (hi - lo)) < 1e-12
        assert abs(m['task_margin'] - max(abs(s) for s in sig)) < 1e-12
        assert m['task_margin'] <= m['unknown'] + 1e-12 <= 2 * m['task_margin'] + 2e-12


@test
def test_draws_shared_between_stages_and_models(ctx):
    s1 = A.Series(ctx['scores'], ctx['mapping'], CALIB, draws=FEW)
    s2 = A.Series(ctx['scores'], ctx['mapping'], ALL_ROLES, draws=FEW)
    for role, task in (('8b100b_p', 'piqa_hubble'), ('S', 'winogrande_hubble_infill'), ('half_s', 'mmlu_hubble')):
        m = C.TASKS[task]['metric']
        a = s1.mean(role, task, m, A.RETAINED).sample()
        b = s2.mean(role, task, m, A.RETAINED).sample()
        assert np.max(np.abs(a - b)) < 1e-9


@test
def test_draws_unchanged_by_missing_output(ctx):
    partial = {k: v for k, v in ctx['scores'].items() if k != ('half_p', 'piqa_hubble')}
    s1 = A.Series(ctx['scores'], ctx['mapping'], CALIB, draws=FEW)
    s2 = A.Series(partial, ctx['mapping'], CALIB, draws=FEW)
    assert not s2.has('half_p', 'piqa_hubble', 'acc')
    for role, task in (('half_s', 'piqa_hubble'), ('1b500b_p', 'piqa_hubble'), ('P', 'popqa_hubble')):
        m = C.TASKS[task]['metric']
        assert np.max(np.abs(s1.mean(role, task, m, A.RETAINED).sample()
                             - s2.mean(role, task, m, A.RETAINED).sample())) < 1e-9


@test
def test_interval_against_independent_bootstrap(ctx):
    """The gap of 1B/500B and 8B/100B on piqa after deletion, by an independent implementation of the scheme."""
    mp, scores = ctx['mapping'], ctx['scores']
    rng = np.random.default_rng(A.SEED)
    idx = {}
    for fam in C.FAMILY_ORDER:
        ref = next(t for t in C.TASK_ORDER if C.TASKS[t]['family'] == fam)
        rows = mp['rows'][ref]
        if C.TASKS[ref]['unit'] == 'item':
            level = np.array([r['own_level'] for r in rows])
        else:
            level = np.array([r['pair_level'] for r in rows if r['member'] == 'first'])
        for d in C.LEVELS:
            units = np.flatnonzero(level == d)
            idx[(fam, d)] = units[rng.integers(0, len(units), size=(FEW, len(units)))]
    t = 'piqa_hubble'
    x = scores[('1b500b_p', t)]['acc'] * 100.0 - scores[('8b100b_p', t)]['acc'] * 100.0
    draws = x[idx[('piqa', 0)]].mean(axis=1)
    want = np.percentile(draws, [2.5, 97.5])
    rec = next(r for r in A.run_calibration(ctx['dir'] / 'scores', ctx['dir'] / 'REG.csv.gz', mp, ctx['table'],
                                            ctx['dir'] / 'env', draws=FEW, with_secondary=False,
                                            check_pin=False)['primary']['both_exposed']
               if (r['task'], r['A'], r['B']) == (t, '1B/500B', '8B/100B'))
    assert np.max(np.abs(np.array(rec['gap']['interval']) - want)) < 1e-9, (rec['gap']['interval'], want)


def record(gap, lo, hi, clean, clean_clear, blo=-1.0, bhi=1.0, zero=False, task='popqa_hubble'):
    return dict(task=task, gap=dict(estimate=gap, interval=[lo, hi]), clean_gap=dict(estimate=clean, interval=[0, 0]),
                clean_clear=clean_clear, bias=dict(estimate=0.0, interval=[blo, bhi]), zero_by_construction=zero)


@test
def test_judge_counts_by_hand(ctx):
    items = [record(5.0, 3.0, 7.0, 4.0, True),          # declared at B < 3, covered, recovered
             record(-2.0, -3.0, -1.0, 1.5, True),        # declared at B < 1, opposite; covered only for B >= 2.5
             record(0.5, -1.0, 2.0, 0.0, False),         # never declared, covered
             record(8.0, 6.0, 10.0, 2.0, False, 1.0, 5.0)]   # declared below 6, not covered below B = 4
    j = A.judge(items, lambda it: 0.0)
    assert (j['declared'], j['opposite'], j['same_sign'], j['recovered'], j['clean_order_clear']) == (3, 1, 2, 1, 2)
    assert j['coverage_evaluator'] == 2 and j['error_rate'] == 1 / 3 and j['declaration_rate'] == 0.75
    j = A.judge(items, lambda it: 2.5)
    assert (j['declared'], j['opposite'], j['coverage_evaluator']) == (2, 0, 3)
    assert j['coverage_of_bias'] == 4 and j['recovered'] == 1
    j = A.judge(items, lambda it: 12.0)
    assert j['declared'] == 0 and j['error_rate'] is None and j['coverage_evaluator'] == 4
    z = A.judge([record(3.0, 1.0, 5.0, 0.0, False, zero=True)], lambda it: 0.0)
    assert z['declared'] == 1 and z['opposite'] == 0 and z['coverage_evaluator_rate'] is None
    c = {r['margin']: r for r in A.curve(items)}       # correct declarations: every one in the clean direction
    assert (c[0.0]['correct_given_up_vs_0'], c[2.5]['correct_given_up_vs_0'], c[6.0]['correct_given_up_vs_0']) == (0, 0, 2)
    assert (c[2.5]['errors_removed_vs_0'], c[12.0]['errors_removed_vs_0']) == (1, 1)


@test
def test_b_star_on_grid(ctx):
    items = [record(5.0, 3.0, 7.0, 4.0, True) for _ in range(8)] + [
        record(-2.0, -3.0, -1.0, 1.5, True), record(8.0, 6.0, 10.0, 2.0, False)]
    star = A.b_star(items)
    assert star['found_on_grid'] and star['value'] == 2.5, star['value']      # 9 of 10 covered, no opposite
    bad = [record(30.0, 29.0, 31.0, 0.5, False) for _ in range(10)]
    star = A.b_star(bad)
    assert not star['found_on_grid'] and star['value'] == 12.0


@test
def test_leave_two_out_margins(ctx):
    cal = ctx['cal']
    conf = cal['primary']['configurations']
    rec = next(r for r in cal['primary']['one_exposed'] if r['task'] == 'piqa_hubble')
    others = [conf[c]['piqa_hubble']['sigma_X']['estimate'] for c in C.CONFIGURATIONS if c not in (rec['A'], rec['B'])]
    m = A.margins_from(others)
    j = A.judge([rec], lambda it: m['task_margin'])
    one = [r for r in cal['primary']['one_exposed']]

    def margin(it):
        sig = [conf[c][it['task']]['sigma_X']['estimate'] for c in C.CONFIGURATIONS if c not in (it['A'], it['B'])]
        return A.margins_from(sig)['task_margin']
    assert dict(A.judge(one, margin), not_evaluable=0) == cal['primary']['leave_two_out']['one_exposed_task']
    assert j['n'] == 1


@test
def test_replication_checks_as_planted(ctx):
    got = {c['id']: c['status'] for c in ctx['cal']['replication_checks']}
    assert all(v == 'holds' for v in got.values()), got
    plan = base_plan()
    for t in ('piqa_hubble', 'hellaswag_hubble', 'winogrande_hubble_infill'):
        plan['8B/100B'][t] = (0.55, 2.0, 2.0)
    plan['8B/100B']['winogrande_hubble_mcq'] = (0.50, -6.0, 20.0)
    plan['8B/500B']['winogrande_hubble_infill'] = (0.64, 0.0, 6.0)
    _, cal, _ = calibrate(ctx, make_scores(ctx['mapping'], plan, seed=3), 'flipped')
    got = {c['id']: c['status'] for c in cal['replication_checks']}
    assert all(v == 'not_met' for v in got.values()), got
    drop = {(r, t) for r in ('8b100b_p', '8b100b_s') for t in C.TASK_ORDER}
    _, cal, _ = calibrate(ctx, make_scores(ctx['mapping'], base_plan(), seed=1, drop=drop), 'no8b')
    got = {c['id']: c['status'] for c in cal['replication_checks']}
    assert all(v == 'not_evaluable' for v in got.values()), got
    assert len(cal['primary']['both_exposed']) == 60       # 10 pairs of the five configurations left, 6 rows
    plan = base_plan()  # equal clean models on the rows of R4: the retained share is undefined, the check not met
    for t in ('hellaswag_hubble', 'winogrande_hubble_infill'):
        plan['8B/100B'][t] = (plan['1B/500B'][t][0],) + tuple(plan['8B/100B'][t][1:])
    _, cal, _ = calibrate(ctx, make_scores(ctx['mapping'], plan, seed=1), 'equal_clean')
    r4 = next(c for c in cal['replication_checks'] if c['id'] == 'R4')
    for t in ('hellaswag_hubble', 'winogrande_hubble_infill'):
        sh = r4['retained_share_of_clean_lead'][t]
        assert sh['estimate'] is None and sh['interval'] is None and sh['draws_undefined'] == FEW, sh
    assert r4['status'] == 'not_met', r4


@test
def test_calibration_reads_no_held_out_score(ctx):
    d = materialize(ctx, ctx['scores'], 'garbled')
    for m in C.HELD_OUT:
        (d / 'scores' / f'SCORES_{m}.csv.gz').write_bytes(b'not a score file')
        (d / 'env' / m / 'ENV_CHECK.json').write_bytes(b'not a record')
    cal = A.run_calibration(d / 'scores', d / 'REG.csv.gz', ctx['mapping'], ctx['table'], d / 'env', draws=FEW,
                            with_secondary=False, check_pin=False)
    assert not any(p.split('/')[0] in C.HELD_OUT for p in cal['pairs_read'])
    assert sorted(cal['environment_checks']) == sorted(A.SECTION2_CALIBRATION)
    assert numbers(cal['primary']['margins']) == numbers(ctx['cal']['primary']['margins'])


def numbers(x):
    return json.loads(json.dumps(x))


@test
def test_held_out_refuses_other_calibration(ctx):
    d, path = ctx['dir'], ctx['cal_path']
    try:
        held_out(ctx, d, path, sha='0' * 64)
        raise AssertionError('accepted a calibration file with another SHA-256')
    except SystemExit as exc:
        assert 'SHA-256' in str(exc)
    try:
        held_out(ctx, d, d / 'NO_CALIBRATION.json', sha='0' * 64)
        raise AssertionError('ran without a calibration file')
    except FileNotFoundError:
        pass
    bad = copy.deepcopy(ctx['cal'])
    bad['primary']['configurations']['1B/500B']['piqa_hubble']['sigma_X']['estimate'] += 0.5
    p2 = d / 'CALIBRATION_changed.json'
    C.write_json_atomic(p2, bad)
    try:
        held_out(ctx, d, p2)
        raise AssertionError('accepted spillovers that it cannot reproduce')
    except SystemExit as exc:
        assert 'differ' in str(exc)


@test
def test_test_set_sizes(ctx):
    sizes = {k: v['n'] for k, v in ctx['held']['test_sets'].items()}
    assert sizes == dict(P1=180, P2=126, P3=180, P4=36, K5_both=30, K5_sharing=42, K5_one=30, K5_against_S=6), sizes
    ts = ctx['held']['test_sets']
    others = sorted(c for c in C.CONFIGURATIONS if c != '1B/100B')
    for name, partners in (('K5_both', others), ('K5_one', others), ('K5_sharing', sorted(('P',) + C.TIMING)),
                           ('K5_against_S', ['S'])):
        assert {it['A'] for it in ts[name]['comparisons']} == {'k5'}, name
        assert sorted({it['B'] for it in ts[name]['comparisons']}) == partners, name
    rules = {k: sorted(v['rules']) for k, v in ctx['held']['test_sets'].items()}
    assert rules['P1'] == ['B=3', 'B_unknown'] and rules['P3'] == ['B_t', 'B_unknown']
    assert rules['P2'] == ['B=3', 'B_unknown'] and rules['P4'] == ['B_t', 'B_unknown']
    assert ctx['held']['c1']['n'] == 36


def harmonious_plan(timing_shift=0.0):
    """Every configuration with a spillover of 2 points on every row; large clean gaps; timing models shifted."""
    plan = base_plan()
    for config in C.CONFIGURATIONS:
        plan[config] = {t: (v[0], 2.0, 20.0) for t, v in plan[config].items()}
        plan[config]['winogrande_hubble_mcq'] = (plan[config]['popqa_hubble'][0], 2.0, 20.0)
    for m in C.HELD_OUT:
        shift = timing_shift if m in C.TIMING else 0.0
        plan[m] = {t: (plan['1B/100B'][t][0], 2.0 + shift, 15.0) for t in C.TASK_ORDER}
    return plan


@test
def test_classes_on_planted_scenarios(ctx):
    d, cal, path = calibrate(ctx, make_scores(ctx['mapping'], harmonious_plan(), seed=5), 'harmonious')
    ts = held_out(ctx, d, path)['test_sets']
    assert ts['P1']['rules']['B=3']['classification']['class_'] == 'reliable_and_usable', ts['P1']['rules']['B=3']
    assert ts['P3']['rules']['B_t']['classification']['class_'] == 'reliable_and_usable'
    assert ts['P2']['rules']['B=3']['classification']['class_'] == 'holds'
    assert ts['P4']['rules']['B_t']['classification']['class_'] == 'holds'
    d, cal, path = calibrate(ctx, make_scores(ctx['mapping'], harmonious_plan(9.0), seed=5), 'shifted')
    h = held_out(ctx, d, path)
    ts = h['test_sets']
    assert ts['P1']['rules']['B=3']['classification']['class_'] == 'unreliable'
    assert ts['P2']['rules']['B=3']['classification']['class_'] == 'not_met'
    assert ts['P4']['rules']['B_t']['classification']['class_'] == 'not_met'
    for name, rule in (('P1', 'B_unknown'), ('P3', 'B_t'), ('P3', 'B_unknown')):
        assert ts[name]['rules'][rule]['classification']['class_'] == 'unreliable', (name, rule)
    assert h['c1']['holds'] is False and h['c1']['meeting'] < 31


@test
def test_zero_gap_limits_and_error_limits(ctx):
    def jz(n, k):
        return dict(n=n, declared=k)
    for n, ok, bad in ((126, 6, 7), (36, 1, 2), (42, 2, 3), (6, 0, 1)):
        assert A.classify(jz(n, ok), 'zero')['class_'] == 'holds'
        assert A.classify(jz(n, bad), 'zero')['class_'] == 'not_met'

    def jg(n, declared, opposite, cov):
        return dict(n=n, declared=declared, opposite=opposite, coverage_evaluator_rate=cov,
                    declaration_rate=declared / n)
    assert A.classify(jg(180, 40, 2, 0.9), 'gap')['class_'] == 'reliable_and_usable'        # 2 <= floor(2.0)
    assert A.classify(jg(180, 39, 2, 0.9), 'gap')['class_'] == 'unreliable'                 # 2 > floor(1.95)
    assert A.classify(jg(180, 35, 0, 0.9), 'gap')['class_'] == 'reliable_but_too_conservative'
    assert A.classify(jg(180, 0, 0, 0.9), 'gap')['class_'] == 'reliable_but_too_conservative'
    assert A.classify(jg(180, 60, 0, 0.84), 'gap')['class_'] == 'unreliable'


@test
def test_c1_proportional_threshold(ctx):
    drop = {('ir_0_25', 'piqa_hubble')}
    d, cal, path = calibrate(ctx, make_scores(ctx['mapping'], base_plan(), seed=1, drop=drop), 'missing_cell')
    h = held_out(ctx, d, path)
    assert h['c1']['n'] == 35 and h['c1']['threshold'] == math.ceil(31 * 35 / 36)
    assert h['test_sets']['P1']['n'] == 175 and h['test_sets']['P4']['n'] == 35


@test
def test_timing_contrasts(ctx):
    plan = base_plan()
    plan['ir_75_100'] = {t: (v[0], v[1] + 4.0, 30.0) for t, v in plan['ir_75_100'].items()}
    d, cal, path = calibrate(ctx, make_scores(ctx['mapping'], plan, seed=7), 'timing')
    h = held_out(ctx, d, path)
    sc = make_scores(ctx['mapping'], plan, seed=7)
    mp = ctx['mapping']
    for task in C.ROWS:
        row = h['timing']['latest_minus_earliest_quarter']['rows'][task]
        s = [retained_mean(mp, sc[(m, task)], task) - retained_mean(mp, sc[('S', task)], task)
             for m in ('ir_75_100', 'ir_0_25')]
        assert abs(row['sigma_X']['estimate'] - (s[0] - s[1])) < 1e-9
        assert row['sigma_X']['estimate'] > 2.0 and row['tau']['estimate'] > 10.0, (task, row['tau'])
        late, early, change = row['lambda_late'], row['lambda_early'], row['lambda_change']
        q = h['models']['ir_75_100'][task]
        assert abs(late['estimate'] - q['sigma_X']['estimate'] / q['tau']['estimate']) < 1e-12
        assert abs(change['estimate'] - (late['estimate'] - early['estimate'])) < 1e-12
        for lam in (late, early, change):     # tau of 30 and 15 points: intervals of tau exclude 0
            assert not lam['tau_interval_contains_0'] and lam['interval'] is not None and lam['draws_undefined'] == 0


class FakeLin:
    """A quantity with a given point estimate and given draws, for the rule of section 11."""

    def __init__(self, est, draws):
        self.est, self.draws = float(est), np.asarray(draws, float)

    def estimate(self):
        return self.est

    def sample(self):
        return self.draws


@test
def test_lambda_rule(ctx):
    rng = np.random.default_rng(11)
    sig = FakeLin(2.0, rng.normal(2.0, 0.5, FEW))
    tau = FakeLin(10.0, rng.normal(10.0, 1.0, FEW))
    lam = A.lambda_of(sig, tau)
    want = np.percentile(sig.draws / tau.draws, [2.5, 97.5])
    assert abs(lam['estimate'] - 0.2) < 1e-12 and np.max(np.abs(np.array(lam['interval']) - want)) < 1e-12
    assert not lam['tau_interval_contains_0'] and lam['draws_undefined'] == 0
    wide = FakeLin(0.5, rng.normal(0.5, 1.0, FEW))           # the interval of tau contains 0: the point alone
    lam = A.lambda_of(sig, wide)
    assert abs(lam['estimate'] - 4.0) < 1e-12 and lam['interval'] is None and lam['tau_interval_contains_0']
    zero = FakeLin(0.0, rng.normal(0.0, 1.0, FEW))           # tau = 0: undefined
    lam = A.lambda_of(sig, zero)
    assert lam['estimate'] is None and lam['interval'] is None
    some = tau.draws.copy()
    some[:3] = 0.0                                            # 3 of 200 draws with tau = 0; the interval of tau above 0
    lam = A.lambda_of(sig, FakeLin(10.0, some))
    keep = np.arange(FEW) >= 3
    want = np.percentile(sig.draws[keep] / some[keep], [2.5, 97.5])
    assert lam['draws_undefined'] == 3 and np.max(np.abs(np.array(lam['interval']) - want)) < 1e-12
    e_sig, e_tau = FakeLin(1.0, rng.normal(1.0, 0.5, FEW)), FakeLin(5.0, rng.normal(5.0, 0.5, FEW))
    ch = A.lambda_change(sig, tau, e_sig, e_tau)
    want = np.percentile(sig.draws / tau.draws - e_sig.draws / e_tau.draws, [2.5, 97.5])
    assert abs(ch['estimate']) < 1e-12 and np.max(np.abs(np.array(ch['interval']) - want)) < 1e-12
    ch = A.lambda_change(sig, tau, e_sig, wide)
    assert ch['interval'] is None and ch['tau_interval_contains_0'] and abs(ch['estimate'] - (0.2 - 2.0)) < 1e-12
    ch = A.lambda_change(sig, tau, e_sig, zero)
    assert ch['estimate'] is None and ch['interval'] is None
    for m, rows in ctx['held']['models'].items():             # direct effect of 15 points: intervals of tau exclude 0
        for task, q in rows.items():
            lam = q['lambda']
            assert abs(lam['estimate'] - q['sigma_X']['estimate'] / q['tau']['estimate']) < 1e-12, (m, task)
            assert lam['interval'] is not None and not lam['tau_interval_contains_0'], (m, task, lam)
    plan = base_plan()                                        # no direct effect: tau = 0 on every draw
    plan['ir_0_25'] = {t: (v[0], v[1], 0.0) for t, v in plan['ir_0_25'].items()}
    d, cal, path = calibrate(ctx, make_scores(ctx['mapping'], plan, seed=1), 'no_direct_effect')
    h = held_out(ctx, d, path)
    for task in C.ROWS:
        lam = h['models']['ir_0_25'][task]['lambda']
        assert lam['estimate'] is None and lam['interval'] is None and lam['draws_undefined'] == FEW, (task, lam)
        ch = h['timing']['latest_minus_earliest_quarter']['rows'][task]['lambda_change']
        assert ch['estimate'] is None and ch['interval'] is None and ch['draws_undefined'] == FEW


@test
def test_mutual_info_held_out(ctx):
    h, cal, mp, sc = ctx['held'], ctx['cal'], ctx['mapping'], ctx['scores']
    mi = h['acc_mutual_info']
    sizes = {k: v['n'] for k, v in mi['test_sets'].items()}
    assert sizes == dict(P1=120, P2=84, P3=120, P4=24, K5_both=20, K5_sharing=28, K5_one=20, K5_against_S=4), sizes
    assert mi['c1']['n'] == 24 and mi['c1']['threshold'] == 21
    assert all(it['task'] in C.MUTUAL_INFO_ROWS for e in mi['test_sets'].values() for it in e['comparisons'])
    margins = cal['acc_mutual_info']['margins']
    assert sorted(margins) == sorted(C.MUTUAL_INFO_ROWS)
    assert numbers(margins) != numbers({t: cal['primary']['margins'][t] for t in C.MUTUAL_INFO_ROWS})
    for name, entry in mi['test_sets'].items():
        for rule, v in entry['rules'].items():
            if rule == 'B_unknown':
                want = A.judge(entry['comparisons'], lambda it: margins[it['task']]['unknown'])
            elif rule == 'B_t':
                want = A.judge(entry['comparisons'], lambda it: margins[it['task']]['task_margin'])
            else:
                want = A.judge(entry['comparisons'], lambda it: A.B_MAIN)
            assert v['judgement'] == want, (name, rule)
        assert entry['reported']['B_star'] == A.judge(entry['comparisons'],
                                                      lambda it: cal['acc_mutual_info']['b_star']['value'])
    task = 'piqa_hubble'
    rec = next(it for it in mi['test_sets']['P3']['comparisons']
               if (it['A'], it['B'], it['task']) == ('ir_25_50', '8B/500B', task))
    rows = [r for r in mp['rows'][task] if r['member'] in ('item', 'first') and r['own_level'] == 0]
    want = (np.mean([sc[('ir_25_50', task)]['acc_mutual_info'][r['doc_id']] for r in rows]) -
            np.mean([sc[('8b500b_s', task)]['acc_mutual_info'][r['doc_id']] for r in rows])) * 100.0
    assert abs(rec['gap']['estimate'] - want) < 1e-9
    got = {c['id']: c['status'] for c in cal['replication_checks_acc_mutual_info']}
    assert got == {c['id']: 'holds' for c in cal['replication_checks']}, got


@test
def test_results_without_models_not_passed(ctx):
    h, cal = ctx['held'], ctx['cal']
    assert cal['models_not_passed'] == [] and h['models_not_passed'] == []
    assert cal['without_models_not_passed'] == h['without_models_not_passed'] == dict(excluded=[],
                                                                                        identical_to_main=True)
    assert all(e['uses_models_not_passed'] == [] for e in h['test_sets'].values())
    env = {'8b500b_s': 'not_passed', 'ir_0_25': None}     # one calibration model not met, one held-out model without record
    d, cal, path = calibrate(ctx, ctx['scores'], 'not_passed', env=env)
    h = held_out(ctx, d, path)
    assert cal['models_not_passed'] == ['8b500b_s'] and h['models_not_passed'] == ['8b500b_s', 'ir_0_25']
    assert h['environment_checks']['ir_0_25']['status'] == 'not_evaluable'
    for key in ('margins', 'b_star', 'both_exposed'):        # the main results stay, and name the models they use
        assert numbers(cal['primary'][key]) == numbers(ctx['cal']['primary'][key]), key
    assert numbers(h['test_sets']['P1']['rules']) == numbers(ctx['held']['test_sets']['P1']['rules'])
    uses = {k: e['uses_models_not_passed'] for k, e in h['test_sets'].items()}
    assert uses['P1'] == ['8b500b_s', 'ir_0_25'] and uses['K5_against_S'] == ['8b500b_s'], uses
    checks = {c['id']: c for c in cal['replication_checks']}
    assert checks['R3']['uses_models_not_passed'] == ['8b500b_s'] and checks['R1']['uses_models_not_passed'] == []
    assert h['timing']['latest_minus_earliest_quarter']['uses_models_not_passed'] == ['ir_0_25']
    assert h['c1']['uses_models_not_passed'] == ['8b500b_s', 'ir_0_25']
    w = cal['without_models_not_passed']                    # the calibration again, without 8B/500B
    assert w['excluded'] == ['8b500b_s'] and not w['identical_to_main']
    conf = cal['primary']['configurations']
    for task in C.ROWS:
        m = A.margins_from([conf[c][task]['sigma_X']['estimate'] for c in C.CONFIGURATIONS if c != '8B/500B'])
        got = w['primary']['margins'][task]
        assert (got['task_margin'], got['unknown'], got['range']) == (m['task_margin'], m['unknown'], m['range'])
    assert len(w['primary']['both_exposed']) == 60 and '8B/500B' not in w['primary']['configurations']
    assert {c['id']: c['status'] for c in w['replication_checks']}['R3'] == 'not_evaluable'
    hw = h['without_models_not_passed']                     # the held-out results again, without both
    assert hw['excluded'] == ['8b500b_s', 'ir_0_25'] and not hw['identical_to_main']
    sizes = {k: v['n'] for k, v in hw['test_sets'].items()}
    assert sizes == dict(P1=120, P2=90, P3=120, P4=30, K5_both=24, K5_sharing=36, K5_one=24, K5_against_S=6), sizes
    assert hw['c1']['n'] == 30 and hw['c1']['threshold'] == math.ceil(31 * 30 / 36)
    margins = w['primary']['margins']
    p3 = hw['test_sets']['P3']
    assert p3['rules']['B_t']['judgement'] == A.judge(p3['comparisons'], lambda it: margins[it['task']]['task_margin'])
    assert hw['timing']['latest_minus_earliest_quarter']['rows'] == {}
    rep = A.report(dict(status='passed'), cal, h)
    assert rep['without_models_not_passed']['excluded'] == ['8b500b_s', 'ir_0_25']
    assert rep['without_models_not_passed']['replication_checks']['R3'] == 'not_evaluable'
    assert rep['uses_models_not_passed']['calibration'] == ['8b500b_s'] and len(rep['environment_checks']) == 17
    four = {m: 'not_passed' for m in ('1b500b_s', 'half_s', 'double_s', '8b100b_s')}   # two configurations left
    d, cal, path = calibrate(ctx, ctx['scores'], 'two_left', env=four)
    lto = cal['without_models_not_passed']['primary']['leave_two_out']
    assert (lto['both_exposed_unknown']['not_evaluable'], lto['both_exposed_unknown']['n']) == (6, 0), lto
    assert (lto['one_exposed_task']['not_evaluable'], lto['one_exposed_task']['n']) == (12, 0), lto
    assert held_out(ctx, d, path)['without_models_not_passed']['test_sets']['P1']['n'] == 36
    everyone = {m: 'not_passed' for m in A.SECTION2_CALIBRATION + tuple(C.HELD_OUT)}
    d, cal, path = calibrate(ctx, ctx['scores'], 'none_passed', env=everyone)
    h = held_out(ctx, d, path)
    hw = h['without_models_not_passed']                     # nothing left: every set empty and not evaluable
    assert all(e['n'] == 0 and all(v['classification']['class_'] == 'not_evaluable' for v in e['rules'].values())
               for e in hw['test_sets'].values())
    assert hw['c1']['n'] == 0 and hw['c1']['holds'] is None
    assert not cal['without_models_not_passed']['primary']['b_star']['found_on_grid']
    assert A.report(dict(status='passed'), cal, h)['without_models_not_passed']['c1']['n'] == 0


@test
def test_environment_check_rule(ctx):
    mp, sc = ctx['mapping'], ctx['scores']
    role = '1b500b_p'
    table = ctx['tmp'] / 'table.csv'

    def write_table(shift):
        with open(table, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['task', 'model', 'duplicates', 'metric', 'mean', 'sem'])
            w.writerow(['popqa', C.MODELS['k5']['table'], 0, 'exact_match', 'not a number', ''])
            for task, table_task, member in C.table_rows():
                metric = C.TASKS[task]['metric']
                sel = [r for r in mp['rows'][task] if (member == 'first' and r['member'] in ('item', 'first')) or
                       (member == 'second' and r['member'] == 'second')]
                for d in C.LEVELS:
                    v = np.mean([sc[(role, task)][metric][r['doc_id']] for r in sel if r['pair_level'] == d])
                    w.writerow([table_task, C.MODELS[role]['table'], d, metric, repr(float(v) + shift / 100.0), '0'])
    write_table(0.0)
    ec = A.environment_check({k: v for k, v in sc.items() if k[0] == role}, role, mp, table, check_pin=False)
    assert ec['status'] == 'passed' and ec['cells_within_1_point'] == 72
    write_table(0.7)
    ec = A.environment_check({k: v for k, v in sc.items() if k[0] == role}, role, mp, table, check_pin=False)
    assert ec['status'] == 'not_passed' and ec['rows_within_half_point'] == 0
    ec = A.environment_check({}, role, mp, table, check_pin=False)
    assert ec['status'] == 'not_evaluable'


@test
def test_export_round_trip(ctx):
    root = ctx['tmp'] / 'export_root'
    role = 'half_s'
    sc = ctx['scores']
    spec = R.model_spec('hubble', role=role)
    for task in C.TASK_ORDER:
        adir = R.pair_dir(root, role, task) / 'attempt_20261219T000000_000000Z_abcdef'
        mdir = adir / 'lm_eval_output' / C.sanitize_model_name(R.model_name_from_args(spec['model_args']))
        mdir.mkdir(parents=True)
        with open(mdir / f'samples_{task}_2026-12-19T00-00-00.jsonl', 'w') as f:
            for i in range(C.TASKS[task]['n']):
                f.write(json.dumps(dict(doc_id=i, **{m: float(v[i]) for m, v in sc[(role, task)].items()})) + '\n')
        (R.pair_dir(root, role, task) / 'attempt_20261219T000000_000000Z_abcdef.manifest.json').write_text('{}')
    original = R.inspect_pair
    R.inspect_pair = lambda root_, role_, task_, mapping_, spec_: dict(
        valid=[dict(attempt='attempt_20261219T000000_000000Z_abcdef', reason='')], invalid=[], stray=[])
    try:
        recs = A.export_scores(root, ctx['mapping_dir'], ctx['tmp'] / 'exported', [role])
    finally:
        R.inspect_pair = original
    assert all(v['complete'] for v in recs[role]['sources'].values())
    back = A.read_model_scores(ctx['tmp'] / 'exported', [role])
    for task in C.TASK_ORDER:
        for m, v in sc[(role, task)].items():
            assert np.array_equal(back[(role, task)][m], v), (task, m)


@test
def test_code_check_on_registered_results(ctx):
    if not (ctx['registered_scores'] and ctx['registered_result']):
        raise AssertionError('the registered scores and result are needed for this test')
    res = A.code_check(ctx['registered_scores'], ctx['registered_result'], ctx['mapping'], ctx['table'])
    assert res['status'] == 'passed', res['differences'][:10]


@test
def test_full_size_run_and_secondary(ctx):
    d, cal, path = calibrate(ctx, ctx['scores'], 'full', draws=A.DRAWS)
    h = held_out(ctx, d, path, draws=A.DRAWS)
    assert h['test_sets']['P1']['n'] == 180 and cal['draws'] == A.DRAWS
    sec = A.secondary_hypotheses({k: v for k, v in ctx['scores'].items() if k[0] in CALIB}, ctx['mapping'],
                                 ctx['table'], draws=FEW)
    assert sorted(sec) == sorted(c for c in C.CONFIGURATIONS if c != '1B/100B')
    ids = [hh['id'] for hh in sec['8B/100B']['hypotheses']]
    assert 'H6' not in ids and 'H2' in ids
    rep = A.report(dict(status='passed'), cal, h)
    assert rep['c1']['n'] == 36 and set(rep['rules']) == set(h['test_sets'])
    assert set(rep['acc_mutual_info']['rules']) == set(h['test_sets']) and rep['acc_mutual_info']['c1']['n'] == 24
    assert rep['without_models_not_passed'] == dict(excluded=[], identical_to_main=True)
    assert len(rep['environment_checks']) == 17 and rep['models_not_passed'] == []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mapping', default=str(PROJECT / C.MAPPING_DIR))
    ap.add_argument('--table', default=str(PROJECT / C.PUBLIC_TABLE))
    ap.add_argument('--registered-scores', default=str(PROJECT / C.REGISTERED_SCORES))
    ap.add_argument('--registered-result', default=str(PROJECT / C.REGISTERED_RESULT))
    ap.add_argument('--report')
    a = ap.parse_args()
    t0 = time.monotonic()
    tmp = Path(tempfile.mkdtemp(prefix='cmp_analysis_tests_'))
    try:
        mapping = R.load_mapping_with_hash(a.mapping)
        ctx = dict(mapping=mapping, mapping_dir=a.mapping, table=a.table, tmp=tmp,
                   registered_scores=a.registered_scores if Path(a.registered_scores).exists() else None,
                   registered_result=a.registered_result if Path(a.registered_result).exists() else None)
        ctx['scores'] = make_scores(mapping, base_plan(), seed=1)
        ctx['dir'], ctx['cal'], ctx['cal_path'] = calibrate(ctx, ctx['scores'], 'base')
        ctx['held'] = held_out(ctx, ctx['dir'], ctx['cal_path'])
        for fn in (test_quantities_equal_independent_computation, test_margins_from_spillovers,
                   test_draws_shared_between_stages_and_models, test_draws_unchanged_by_missing_output,
                   test_interval_against_independent_bootstrap, test_judge_counts_by_hand, test_b_star_on_grid,
                   test_leave_two_out_margins, test_replication_checks_as_planted,
                   test_calibration_reads_no_held_out_score, test_held_out_refuses_other_calibration,
                   test_test_set_sizes, test_classes_on_planted_scenarios, test_zero_gap_limits_and_error_limits,
                   test_c1_proportional_threshold, test_timing_contrasts, test_lambda_rule,
                   test_mutual_info_held_out, test_results_without_models_not_passed, test_environment_check_rule,
                   test_export_round_trip, test_code_check_on_registered_results, test_full_size_run_and_secondary):
            fn(ctx)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    n_fail = sum(not r['passed'] for r in RESULTS)
    summary = dict(suite='comparison_analysis', tests=len(RESULTS), failed=n_fail, results=RESULTS,
                   seconds=round(time.monotonic() - t0, 1))
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=1) + '\n')
    print(f'comparison analysis tests: {len(RESULTS) - n_fail} passed, {n_fail} failed', flush=True)
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
