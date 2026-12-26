"""Report of wind evaluation units removed by rule A (design 'availability_rule'): draft for review.

Input: an acquisition folder of scripts/acquire_wind_v01.py (rehearsal or formal mode: rule A evaluated). Formed pairs with a
member that has an invalid day in the A range are dropped whole; this report compares the units that failed A, and their
siblings removed with them, with the selected units (members of the P pairs passing A). Characteristics over the shared
screening window: level mean and SD, lag-7 scale, coefficient of variation, share of days with daily mean <= 0; over the
S1 period: share of valid days with fewer than 288 station-intervals; the pair's first-difference correlation r; region.
Failing units are listed with their number of invalid A days and the first one. The GHCN reporting-delay category does not
carry over (the values come from monthly archive files).
Usage: python3 report_a_removed_wind_v01.py --mode {rehearsal,formal} --acq DIR --out REPORT.json
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_wind_v01 as A

SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FIELDS = ('level_mean', 'level_sd', 'scale_lag7', 'cv', 'share_le_zero', 'share_partial_days_s1', 'pair_r')


def unit_rows(acq, pairs, role):
    cal, daily, cand = acq['calendar'], acq['daily'], acq['candidates']
    s1_days = [d for a, b in cal['s1_union'] for d in C.dates(a, b)]
    rows = []
    for p in pairs:
        for s in p['pair']:
            x = np.array([np.nan if v is None else v for v in C.values_in(daily.series(s), *cal['shared_window'])], float)
            x = x[~np.isnan(x)]
            cnt = [daily.count[daily.row[s], daily.col[d]] for d in s1_days if d in daily.col]
            valid = [c for c in cnt if c >= A.VALID_MIN]
            miss = (p.get('missing_target_dates') or {}).get(s, [])
            rows.append(dict(station=s, pair=p['pair'], order=p['order'], role=role, region=cand['wind'][s]['region'],
                             level_mean=float(x.mean()) if len(x) else None, level_sd=float(x.std()) if len(x) else None,
                             scale_lag7=float(np.mean(np.abs(x[7:] - x[:-7]))) if len(x) > 7 else None,
                             cv=float(x.std() / abs(x.mean())) if len(x) and x.mean() != 0 else None,
                             share_le_zero=float(np.mean(x <= 0)) if len(x) else None,
                             share_partial_days_s1=float(np.mean([c < A.INTERVALS for c in valid])) if valid else None,
                             pair_r=p['r'], failed_A=bool(miss), invalid_A_days=len(miss), first_invalid=miss[0] if miss else None))
    return rows


def summary(rows):
    out = {'n': len(rows)}
    for f in FIELDS:
        x = np.array([r[f] for r in rows if r.get(f) is not None], float)
        out[f] = (dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0, q25=float(np.quantile(x, .25)),
                       median=float(np.median(x)), q75=float(np.quantile(x, .75))) if len(x) else None)
    regions = {}
    for r in rows:
        regions[r['region']] = regions.get(r['region'], 0) + 1
    out['regions'] = dict(sorted(regions.items()))
    return out


def smd(a, b):
    out = {}
    for f in FIELDS:
        if a.get(f) and b.get(f):
            pooled = np.sqrt((a[f]['sd'] ** 2 + b[f]['sd'] ** 2) / 2)
            out[f] = float((a[f]['mean'] - b[f]['mean']) / pooled) if pooled > 0 else None
    return out


def report(mode, acq_dir):
    acq = A.load(acq_dir, mode)
    A.require(acq['calendar']['rule_a'], 'Rule A is not evaluated in this mode')
    selected = unit_rows(acq, acq['passed'], 'selected')
    rem = unit_rows(acq, acq['a_removed'], 'removed_pair')
    failed = [r for r in rem if r['failed_A']]
    siblings = [r for r in rem if not r['failed_A']]
    s_sel, s_fail = summary(selected), summary(failed)
    return dict(report='wind units removed by rule A', mode=mode, created_utc=datetime.now(timezone.utc).isoformat(),
                availability_window=acq['calendar']['availability_range'], shared_window=acq['calendar']['shared_window'],
                counts=dict(formed_pairs=len(acq['log']['formed_pairs']), selected_pairs=len(acq['passed']), selected_units=len(selected),
                            removed_pairs=len(acq['a_removed']), units_failing_A=len(failed), siblings_removed_with_them=len(siblings)),
                selected=s_sel, failing_A=s_fail, siblings=summary(siblings), standardized_mean_difference_failing_vs_selected=smd(s_fail, s_sel),
                units_failing_A=[{k: r[k] for k in ('station', 'pair', 'order', 'region', 'pair_r', 'invalid_A_days', 'first_invalid')} for r in failed],
                non_blind_label='non-blind supplementary domain', script_sha256=SCRIPT_SHA)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=('rehearsal', 'formal'))
    ap.add_argument('--acq', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    r = report(a.mode, a.acq)
    a.out.write_text(json.dumps(r, indent=1) + '\n')
    print(json.dumps(dict(r['counts'], smd=r['standardized_mean_difference_failing_vs_selected']), indent=1))


if __name__ == '__main__':
    main()
