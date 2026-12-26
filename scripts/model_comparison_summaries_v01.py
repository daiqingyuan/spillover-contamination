#!/usr/bin/env python3
"""Summaries of evidence/model_comparison_v01 for the exploratory note (2026-12-18).

Reads the four tables of evidence/model_comparison_v01 (each checked against the SHA-256 in its RESULT.json) and writes
evidence/model_comparison_v01_summaries/SUMMARIES.json:
  deletion error D = |sigma_X| - |I| for each Hubble configuration and task;
  the share of the gap after deletion that differential spillover makes up, for gaps after deletion that are clear;
  quantiles of |differential spillover| beside the clean gaps;
  comparisons with one model exposed and the other clean;
  a margin rule: an order is declared only when |gap after deletion| > B + 1.96 se (Hubble), or when the 95% interval
  of the gap after deletion, widened by B on each side, excludes zero (stations); and how often the widened interval
  reaches the clean estimate.
    python3 -I -B scripts/model_comparison_summaries_v01.py [--out DIR]
"""
import argparse, csv, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'evidence/model_comparison_v01'
Z975 = NormalDist().inv_cdf(0.975)
CHANCE = ('mmlu', 'winogrande_mcq')                      # clean accuracy near chance for most configurations
HUBBLE_B = [0, 1, 2, 3, 4, 5, 6]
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=str(ROOT / 'evidence/model_comparison_v01_summaries'))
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
        sel = [r for r in sp if r['domain'] == dom and r['policy'] != 'Z+Zc']        # the six single designs and the two same-date ones
        rows = []
        for B in STATION_B:
            dec, opp, cov = 0, [], 0
            for r in sel:
                lo, hi = json.loads(r['gap_after_deletion_interval'])
                d0, dd = num(r, 'clean_gap'), num(r, 'gap_after_deletion')
                if lo - B > 0 or hi + B < 0:
                    dec += 1
                    if d0 * dd < 0:
                        opp.append((r['control'], r['policy'], r['A'], r['B']))
                cov += lo - B <= d0 <= hi + B
            rows.append(dict(B=B, declared=dec, opposite_sign=len(opp), opposite=opp, clean_inside=cov))
        st[dom] = dict(pairs=len(sel), margin_rule=rows,
                       magnitude={c: magnitude([r for r in sel if r['control'] == c]) for c in ('C', 'C_sd')},
                       share={p: share_summary([r for r in sp if r['domain'] == dom and r['policy'] == p and r['control'] == 'C'
                                                and r['gap_after_deletion_clear'] == 'True']) for p in ('Z+Zc', 'Q', 'S')})
    S['stations'] = st
    res_out = dict(id='model_comparison_v01_summaries', status='exploratory summaries of evidence/model_comparison_v01',
                   written_utc=datetime.now(timezone.utc).isoformat(), numpy=np.__version__, z975=Z975,
                   script='scripts/model_comparison_summaries_v01.py', script_sha256=sha(__file__),
                   source_result_sha256=sha(SRC / 'RESULT.json'), summaries=S)
    out.mkdir(parents=True)
    (out / 'SUMMARIES.json').write_text(json.dumps(res_out, indent=1, allow_nan=False) + '\n')
    print('written', out.name)


if __name__ == '__main__':
    main()
