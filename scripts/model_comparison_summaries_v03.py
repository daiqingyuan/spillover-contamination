#!/usr/bin/env python3
"""Summaries of evidence/model_comparison_v03 for the exploratory note, version 3 (2026-12-18).

Reads the four tables of evidence/model_comparison_v03 (each checked against the SHA-256 in its RESULT.json) and writes
SUMMARIES.json into a new folder (default evidence/model_comparison_v03_summaries):
  deletion error D = |sigma_X| - |I| for each Hubble configuration and task;
  the share of the gap after deletion that differential spillover makes up, for gaps after deletion that are clear;
  quantiles of |differential spillover| beside the clean gaps;
  comparisons with one model exposed and the other clean;
  a margin rule: an order is declared only when |gap after deletion| > B + 1.96 se (Hubble), or when the 95% interval
  of the gap after deletion, widened by B on each side, excludes zero (stations); and how often the widened interval
  reaches the clean estimate.
Version 2 adds: margin-rule curves over a grid of B for comparisons with both models exposed and with one model exposed,
  each with the declaration rate, the error rate among declared orders (opposite to the clean estimate), the share of
  clear clean orders recovered, and two coverages of the clean estimate: by the interval an evaluator sees,
  Ddel +- (B + 1.96 se_del), and by the interval that also carries the error of the clean estimate,
  Ddel +- (B + 1.96 sqrt(se_del^2 + se_0^2)); a margin for one model exposed equal to the largest |sigma_X| of the task
  over the configurations; and the same curves for the stations, where the 95% interval of the gap is widened by B on
  each side. Station summaries use the designs Z+Zc, R, Q, L, S, T, Z_sd and Q_sd (Z and Z_complement enter through
  Z+Zc), with both the t intervals over worlds and the percentile bootstrap intervals.
Version 3: error rates are undefined (null) when nothing is declared; station curves run to 0.12 and are given for both
  reference types together and for each one, with the smallest B from which no opposite declaration occurs and from which
  coverage is complete; the left-out configuration's sigma_X is compared with the range of the other five; and a margin
  for comparisons where it is unknown which models were exposed is added: for each task,
  B_unknown = max(0, sigma_1, ..., sigma_k) - min(0, sigma_1, ..., sigma_k) over the sigma_X of calibration
  configurations. It covers sigma_A - sigma_B, sigma_A and -sigma_B whenever sigma_A and sigma_B lie in the calibration
  range. It is applied to both-exposed and one-exposed comparisons, calibrated on all six configurations (in sample) and
  on the four configurations other than the two compared (leave two out).
    python3 -I -B scripts/model_comparison_summaries_v03.py [--out DIR]
"""
import argparse, csv, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'evidence/model_comparison_v03'
NON_REDUNDANT = ['Z+Zc', 'R', 'Q', 'L', 'S', 'T', 'Z_sd', 'Q_sd']   # Z and Z_complement are the two halves of Z+Zc
KINDS = (('t', '_t_interval', '_clear_t'), ('bootstrap', '_interval', '_clear'))
Z975 = NormalDist().inv_cdf(0.975)
CHANCE = ('mmlu', 'winogrande_mcq')                      # clean accuracy near chance for most configurations
HUBBLE_B = [0, 1, 2, 3, 4, 5, 6]
CURVE_B = [x / 2 for x in range(0, 25)]          # 0 to 12 points in steps of 0.5
STATION_CURVE_B = [x / 200 for x in range(0, 25)]  # 0 to 0.12 in steps of 0.005
COVERAGE_B = [0, 1, 2, 3, 4, 5, 6, 7.5]
STATION_B = [0, 0.01, 0.02, 0.03, 0.04, 0.05]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(name, pinned):
    assert sha(SRC / name) == pinned[name], name
    with open(SRC / name, newline='') as f:
        return list(csv.DictReader(f))


def q(v, p):
    return float(np.quantile(np.asarray(v, dtype=np.float64), p))


def num(r, k):
    return float(r[k])


def share_summary(rows):
    s = np.array([num(r, 'differential_spillover') / num(r, 'gap_after_deletion') for r in rows])
    if not len(s):
        return dict(n=0)
    return dict(n=len(s), median=q(s, .5), q25=q(s, .25), q75=q(s, .75), below_0=int((s < 0).sum()),
                above_half=int((s > .5).sum()), above_1=int((s > 1).sum()))


def magnitude(rows):
    d = np.array([abs(num(r, 'differential_spillover')) for r in rows])
    g = np.array([abs(num(r, 'clean_gap')) for r in rows])
    return dict(pairs=len(rows), median=q(d, .5), q80=q(d, .8), q90=q(d, .9), q95=q(d, .95), max=float(d.max()),
                median_abs_clean_gap=q(g, .5), diff_exceeds_clean_gap=int((d > g).sum()),
                at_least={str(t): int((d >= t).sum()) for t in (1, 2, 3, 5)})


def curve(rows, Bs):
    """rows: (clean gap, se of clean gap, observed gap, se of observed gap). Margin rule at each B."""
    out = []
    clear0 = [t for t in rows if abs(t[0]) >= Z975 * t[1]]
    base = [t for t in rows if abs(t[2]) > Z975 * t[3]]
    base_wrong = {i for i, t in enumerate(rows) if abs(t[2]) > Z975 * t[3] and t[0] * t[2] < 0}
    base_right = {i for i, t in enumerate(rows) if abs(t[2]) > Z975 * t[3] and t[0] * t[2] > 0}
    for B in Bs:
        dec = {i for i, t in enumerate(rows) if abs(t[2]) > B + Z975 * t[3]}
        wrong = {i for i in dec if rows[i][0] * rows[i][2] < 0}
        right = {i for i in dec if rows[i][0] * rows[i][2] > 0}
        rec = sum(1 for i in right if abs(rows[i][0]) >= Z975 * rows[i][1])
        out.append(dict(B=B, comparisons=len(rows), declared=len(dec), opposite=len(wrong), same=len(right),
                        declared_rate=len(dec) / len(rows), error_rate=len(wrong) / len(dec) if dec else None,
                        clear_clean=len(clear0), clear_clean_recovered=rec,
                        errors_removed_vs_B0=len(base_wrong - wrong), correct_lost_vs_B0=len(base_right - right),
                        coverage_evaluator=float(np.mean([abs(t[2] - t[0]) <= B + Z975 * t[3] for t in rows])),
                        coverage_with_clean_error=float(np.mean([abs(t[2] - t[0]) <= B + Z975 * np.hypot(t[3], t[1]) for t in rows]))))
    return out


def station_curve(rows, Bs):
    """rows: (clean gap, clean interval, observed gap, observed interval); the observed interval is widened by B."""
    out = []
    for B in Bs:
        dec = [t for t in rows if t[3][0] - B > 0 or t[3][1] + B < 0]
        wrong = [t for t in dec if t[0] * t[2] < 0]
        clear0 = [t for t in rows if t[1][0] > 0 or t[1][1] < 0]
        rec = [t for t in dec if t[0] * t[2] > 0 and (t[1][0] > 0 or t[1][1] < 0)]
        out.append(dict(B=B, comparisons=len(rows), declared=len(dec), opposite=len(wrong),
                        declared_rate=len(dec) / len(rows), error_rate=len(wrong) / len(dec) if dec else None,
                        clear_clean=len(clear0), clear_clean_recovered=len(rec),
                        coverage_evaluator=float(np.mean([t[3][0] - B <= t[0] <= t[3][1] + B for t in rows]))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=str(ROOT / 'evidence/model_comparison_v03_summaries'))
    out = Path(ap.parse_args().out)
    assert not out.exists(), f'{out.name} exists already'
    res = json.loads((SRC / 'RESULT.json').read_text())
    hm, hp = load('HUBBLE_MODELS.csv', res['files']), load('HUBBLE_PAIRS.csv', res['files'])
    sp = [r for r in load('STATION_PAIRS.csv', res['files']) if r['metric'] == 'scaled_mae']
    S = {}
    S['hubble_deletion_error'] = [dict(config=r['config'], task=r['task'], sigma_X=num(r, 'spillover'), I=num(r, 'I_all_items'),
                                       D=abs(num(r, 'spillover')) - abs(num(r, 'I_all_items'))) for r in hm]
    S['hubble_deletion_error_positive'] = [(x['config'], x['task']) for x in S['hubble_deletion_error'] if x['D'] > 0]
    clear_dd = [r for r in hp if r['gap_after_deletion_clear'] == 'True']
    S['hubble_share'] = dict(all=share_summary(clear_dd),
                             excluding_chance_tasks=share_summary([r for r in clear_dd if r['task'] not in CHANCE]),
                             pairs=len(hp), clear_after_deletion=len(clear_dd))
    scale = [r for r in hp if 'depth' not in r['A'] and 'depth' not in r['B']]
    S['hubble_magnitude'] = dict(all=magnitude(hp), scale_configs=magnitude(scale),
                                 by_task={t: dict(max=max(abs(num(r, 'differential_spillover')) for r in hp if r['task'] == t),
                                                  median=q([abs(num(r, 'differential_spillover')) for r in hp if r['task'] == t], .5))
                                          for t in dict.fromkeys(r['task'] for r in hp)})
    one = []
    for r in hp:
        for nm in ('A_exposed_B_clean', 'A_clean_B_exposed'):
            one.append(dict(task=r['task'], A=r['A'], B=r['B'], direction=nm, clean_gap=num(r, 'clean_gap'), mixed_gap=num(r, nm),
                            mixed_gap_se=num(r, nm + '_se'), reversal=r[nm + '_reversal'] == 'True',
                            clear_reversal=r[nm + '_clear_reversal'] == 'True'))
    S['hubble_one_exposed'] = dict(directional=len(one), reversals=sum(o['reversal'] for o in one),
                                   clear_reversals=sum(o['clear_reversal'] for o in one),
                                   by_task={t: dict(directional=sum(o['task'] == t for o in one),
                                                    reversals=sum(o['reversal'] for o in one if o['task'] == t),
                                                    clear_reversals=sum(o['clear_reversal'] for o in one if o['task'] == t))
                                            for t in dict.fromkeys(o['task'] for o in one)},
                                   clear=[o for o in one if o['clear_reversal']])
    rule = []
    for B in HUBBLE_B:
        dec = [r for r in hp if abs(num(r, 'gap_after_deletion')) > B + Z975 * num(r, 'gap_after_deletion_se')]
        opp = [r for r in dec if num(r, 'clean_gap') * num(r, 'gap_after_deletion') < 0]
        clear0 = [r for r in dec if abs(num(r, 'clean_gap')) >= Z975 * num(r, 'clean_gap_se')]
        same = [r for r in dec if num(r, 'clean_gap') * num(r, 'gap_after_deletion') > 0]
        rule.append(dict(B=B, declared=len(dec), same_sign_as_clean=len(same), opposite_sign=len(opp),
                         clean_gap_zero=sum(num(r, 'clean_gap') == 0 for r in dec),
                         opposite=[(r['task'], r['A'], r['B']) for r in opp],
                         clean_clear_same=sum(num(r, 'clean_gap') * num(r, 'gap_after_deletion') > 0 for r in clear0),
                         clean_clear_opposite=sum(num(r, 'clean_gap') * num(r, 'gap_after_deletion') < 0 for r in clear0)))
    S['hubble_margin_rule'] = rule
    S['hubble_widened_interval_coverage'] = [dict(B=B, share=float(np.mean([
        abs(num(r, 'gap_after_deletion') - num(r, 'clean_gap')) <= B + Z975 * np.hypot(num(r, 'gap_after_deletion_se'), num(r, 'clean_gap_se'))
        for r in hp]))) for B in COVERAGE_B]
    st = {}
    for dom in dict.fromkeys(r['domain'] for r in sp):
        sel = [r for r in sp if r['domain'] == dom and r['policy'] in NON_REDUNDANT]
        st[dom] = dict(pairs=len(sel), magnitude={c: magnitude([r for r in sel if r['control'] == c]) for c in ('C', 'C_sd')})
        for kind, isuf, csuf in KINDS:
            rows = []
            for B in STATION_B:
                dec, opp, cov = 0, [], 0
                for r in sel:
                    lo, hi = json.loads(r['gap_after_deletion' + isuf])
                    d0, dd = num(r, 'clean_gap'), num(r, 'gap_after_deletion')
                    if lo - B > 0 or hi + B < 0:
                        dec += 1
                        if d0 * dd < 0:
                            opp.append((r['control'], r['policy'], r['A'], r['B']))
                    cov += lo - B <= d0 <= hi + B
                rows.append(dict(B=B, declared=dec, opposite_sign=len(opp), opposite=opp, clean_inside=cov))
            st[dom]['margin_rule_' + kind] = rows
            st[dom]['share_' + kind] = {p: share_summary([r for r in sp if r['domain'] == dom and r['policy'] == p
                                                          and r['control'] == 'C' and r['gap_after_deletion' + csuf] == 'True'])
                                        for p in ('Z+Zc', 'Q', 'S')}
    S['stations'] = st
    # version 2: curves
    both = [(num(r, 'clean_gap'), num(r, 'clean_gap_se'), num(r, 'gap_after_deletion'), num(r, 'gap_after_deletion_se')) for r in hp]
    both_scale = [(num(r, 'clean_gap'), num(r, 'clean_gap_se'), num(r, 'gap_after_deletion'), num(r, 'gap_after_deletion_se'))
                  for r in hp if 'depth' not in r['A'] and 'depth' not in r['B']]
    q95 = S['hubble_magnitude']['all']['q95']
    S['curves_both_exposed'] = dict(all=curve(both, CURVE_B + [q95]), scale_configs=curve(both_scale, CURVE_B + [q95]), q95=q95)
    sig_max = {t: max(abs(num(r, 'spillover')) for r in hm if r['task'] == t) for t in dict.fromkeys(r['task'] for r in hm)}
    one = {t: [] for t in sig_max}
    for r in hp:
        for nm in ('A_exposed_B_clean', 'A_clean_B_exposed'):
            one[r['task']].append((num(r, 'clean_gap'), num(r, 'clean_gap_se'), num(r, nm), num(r, nm + '_se')))
    S['curves_one_exposed'] = dict(all=curve([t for v in one.values() for t in v], CURVE_B + [q95]),
                                   by_task={t: curve(v, CURVE_B + [q95, sig_max[t]]) for t, v in one.items()},
                                   largest_abs_sigma_by_task=sig_max)
    task_margin = []
    for B_of in (lambda t: sig_max[t],):
        dec = wrong = cov = n = 0
        for t, v in one.items():
            for c in v:
                n += 1
                cov += abs(c[2] - c[0]) <= B_of(t) + Z975 * c[3]
                if abs(c[2]) > B_of(t) + Z975 * c[3]:
                    dec += 1
                    wrong += c[0] * c[2] < 0
        task_margin.append(dict(rule='B = largest |sigma_X| of the task', comparisons=n, declared=dec, opposite=wrong,
                                coverage_evaluator=cov / n))
    S['one_exposed_task_margin'] = task_margin
    sc, first = {}, {}
    for dom in dict.fromkeys(r['domain'] for r in sp):
        sc[dom], first[dom] = {}, {}
        for ctrl_name, ctrls in (('all', ('C', 'C_sd')), ('C', ('C',)), ('C_sd', ('C_sd',))):
            sel = [r for r in sp if r['domain'] == dom and r['policy'] in NON_REDUNDANT and r['control'] in ctrls]
            sc[dom][ctrl_name], first[dom][ctrl_name] = {}, {}
            for kind, isuf, _ in KINDS:
                rows_b = [(num(r, 'clean_gap'), json.loads(r['clean_gap' + isuf]), num(r, 'gap_after_deletion'),
                           json.loads(r['gap_after_deletion' + isuf])) for r in sel]
                rows_o = [(num(r, 'clean_gap'), json.loads(r['clean_gap' + isuf]), num(r, nm), json.loads(r[nm + isuf]))
                          for r in sel for nm in ('A_exposed_B_clean', 'A_clean_B_exposed')]
                cur = dict(both_exposed=station_curve(rows_b, STATION_CURVE_B), one_exposed=station_curve(rows_o, STATION_CURVE_B))
                sc[dom][ctrl_name][kind] = cur
                first[dom][ctrl_name][kind] = {
                    k: dict(no_opposite=min((c['B'] for c in v if all(d['opposite'] == 0 for d in v if d['B'] >= c['B'])), default=None),
                            full_coverage=min((c['B'] for c in v if all(d['coverage_evaluator'] >= 1 - 1e-12 for d in v if d['B'] >= c['B'])), default=None))
                    for k, v in cur.items()}
    S['station_first_margins'] = first
    S['station_curves'] = sc
    # version 3: margin when it is unknown which models were exposed
    sigma = {(r['config'], r['task']): num(r, 'spillover') for r in hm}
    configs = sorted({r['config'] for r in hm})

    def b_unknown(task, excluded=()):
        s = [sigma[(c, task)] for c in configs if c not in excluded]
        return max([0.0] + s) - min([0.0] + s)

    def judge(rows):
        """rows: (clean gap, its se, observed gap, its se, B). Declared when |observed| > B + 1.96 se."""
        dec = [t for t in rows if abs(t[2]) > t[4] + Z975 * t[3]]
        clear0 = [t for t in rows if abs(t[0]) >= Z975 * t[1]]
        return dict(comparisons=len(rows), declared=len(dec), declared_rate=len(dec) / len(rows),
                    opposite=sum(t[0] * t[2] < 0 for t in dec), clean_gap_zero=sum(t[0] == 0 for t in dec),
                    clear_clean=len(clear0), clear_clean_recovered=sum(t[0] * t[2] > 0 and abs(t[0]) >= Z975 * t[1] for t in dec),
                    coverage_evaluator=float(np.mean([abs(t[2] - t[0]) <= t[4] + Z975 * t[3] for t in rows])),
                    coverage_with_clean_error=float(np.mean([abs(t[2] - t[0]) <= t[4] + Z975 * np.hypot(t[3], t[1]) for t in rows])))
    unk = {}
    for name, excl in (('in_sample', lambda r: ()), ('leave_two_out', lambda r: (r['A'], r['B']))):
        both_u, one_u = [], []
        for r in hp:
            B = b_unknown(r['task'], excl(r))
            both_u.append((num(r, 'clean_gap'), num(r, 'clean_gap_se'), num(r, 'gap_after_deletion'), num(r, 'gap_after_deletion_se'), B))
            for nm in ('A_exposed_B_clean', 'A_clean_B_exposed'):
                one_u.append((num(r, 'clean_gap'), num(r, 'clean_gap_se'), num(r, nm), num(r, nm + '_se'), B))
        unk[name] = dict(both_exposed=judge(both_u), one_exposed=judge(one_u))
    unk['B_unknown_by_task_all_six'] = {t: b_unknown(t) for t in dict.fromkeys(r['task'] for r in hm)}
    S['unknown_exposure_margin'] = unk
    se_of = {(r['config'], r['task']): num(r, 'spillover_se') for r in hm}
    loo = []
    for t in dict.fromkeys(r['task'] for r in hm):
        for c in configs:
            oth = [sigma[(o, t)] for o in configs if o != c]
            lo, hi = min([0.0] + oth), max([0.0] + oth)
            v, h = sigma[(c, t)], Z975 * se_of[(c, t)]
            loo.append(dict(task=t, config=c, sigma=v, low=lo, high=hi, inside=lo <= v <= hi, inside_with_error=lo - h <= v <= hi + h,
                            abs_within_task_margin=abs(v) <= max(abs(x) for x in oth)))
    S['leave_one_out_range'] = dict(cells=len(loo), inside=sum(x['inside'] for x in loo),
                                    inside_with_error=sum(x['inside_with_error'] for x in loo),
                                    abs_within_task_margin=sum(x['abs_within_task_margin'] for x in loo), rows=loo)
    res_out = dict(id='model_comparison_v03_summaries', status='exploratory summaries of evidence/model_comparison_v03',
                   written_utc=datetime.now(timezone.utc).isoformat(), numpy=np.__version__, z975=Z975,
                   script='scripts/model_comparison_summaries_v03.py', script_sha256=sha(__file__),
                   source_result_sha256=sha(SRC / 'RESULT.json'), summaries=S)
    out.mkdir(parents=True)
    (out / 'SUMMARIES.json').write_text(json.dumps(res_out, indent=1, allow_nan=False) + '\n')
    print('written', out.name)


if __name__ == '__main__':
    main()
