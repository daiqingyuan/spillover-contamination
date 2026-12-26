"""Report of evaluation units removed by rule A (designs 'availability_rule'): draft for review.

Input: an acquisition folder (passed_pairs.json, a_removed_pairs.json: pairs that passed S1-S4, the degenerate and the copied
rules and failed only rule A). Compares the pre-period characteristics of the units that failed A with the selected units
(members of the first 32W passed pairs, W = min(16, floor(passed / 32)), or the built world count when given): level mean
and standard deviation, lag-7 scale and share of zero values over the pre context, record completeness over the screening
period, and the pair's first-difference similarity. Units that failed A only on dates on or after the delayed-reporting
threshold (45 days before the download day) are counted separately as possibly removed by reporting delay.
Usage: python3 report_a_removed_v01.py --domain {usgs,ghcn} --mode {formal,rehearsal} --acq DIR --out REPORT.json [--worlds W]
"""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import argparse, hashlib, json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C
import acquire_usgs_v01 as U
import acquire_ghcn_v01 as G

SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
DOWNLOAD_DAY = '2026-11-20'
DELAY_DAYS = 45
FIELDS = ('level_mean', 'level_sd', 'scale_lag7', 'zero_share', 'completeness', 'pair_similarity')


def transform(domain):
    return (lambda x: np.log1p(np.clip(x, 0.0, None))) if domain == 'usgs' else (lambda x: x)


def view(domain, pair, s):
    x = pair['series'][s]
    return G.screening_view(x, set(pair.get('flagged_dates', {}).get(s, []))) if domain == 'ghcn' else x


def unit_rows(domain, pairs, W, overall, role):
    rows = []
    for p in pairs:
        ctx = {s: np.array([np.nan if v is None else v for v in C.values_in(view(domain, p, s), *W['pre_context'])], float) for s in p['pair']}
        u, v = (np.diff(transform(domain)(ctx[s])) for s in p['pair'])
        ok = ~np.isnan(u) & ~np.isnan(v)
        uu, vv = u[ok] - u[ok].mean(), v[ok] - v[ok].mean()
        den = float(np.sqrt((uu * uu).sum() * (vv * vv).sum()))
        sim = float((uu * vv).sum() / den) if den > 0 else 0.0
        for s in p['pair']:
            x = ctx[s][~np.isnan(ctx[s])]
            row = dict(station=s, pair=p['pair'], order=p['order'], role=role, level_mean=float(x.mean()), level_sd=float(x.std()),
                       scale_lag7=float(np.mean(np.abs(x[7:] - x[:-7]))) if len(x) > 7 else None, zero_share=float(np.mean(x == 0)),
                       completeness=C.completeness(view(domain, p, s), *overall), pair_similarity=sim)
            if 'missing_target_dates' in p:
                miss = p['missing_target_dates'][s]
                row.update(failed_A=bool(miss), missing_dates=len(miss), first_missing=miss[0] if miss else None)
            rows.append(row)
    return rows


def summary(rows):
    out = {'n': len(rows)}
    for f in FIELDS:
        x = np.array([r[f] for r in rows if r.get(f) is not None], float)
        out[f] = (dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0, q25=float(np.quantile(x, .25)),
                       median=float(np.median(x)), q75=float(np.quantile(x, .75))) if len(x) else None)
    return out


def smd(a, b):
    out = {}
    for f in FIELDS:
        if a.get(f) and b.get(f):
            pooled = np.sqrt((a[f]['sd'] ** 2 + b[f]['sd'] ** 2) / 2)
            out[f] = float((a[f]['mean'] - b[f]['mean']) / pooled) if pooled > 0 else None
    return out


def report(domain, mode, acq, worlds=None):
    design = json.loads((U.DESIGN if domain == 'usgs' else G.DESIGN).read_text())
    shift = C.REHEARSAL_SHIFT_DAYS if mode == 'rehearsal' else 0
    W, ev, avail, overall = U.rules(design, shift)
    passed = json.loads((Path(acq) / 'passed_pairs.json').read_text())
    removed = json.loads((Path(acq) / 'a_removed_pairs.json').read_text())
    n_worlds = worlds if worlds is not None else min(16, len(passed) // 32)
    selected = unit_rows(domain, passed[:32 * n_worlds], W, overall, 'selected')
    rem = unit_rows(domain, removed, W, overall, 'removed_pair')
    failed = [r for r in rem if r['failed_A']]
    siblings = [r for r in rem if not r['failed_A']]
    threshold = C.shift_date((date.fromisoformat(DOWNLOAD_DAY) - timedelta(days=DELAY_DAYS)).isoformat(), shift)
    delayed = [r for r in failed if r['first_missing'] >= threshold]
    s_sel, s_fail = summary(selected), summary(failed)
    return dict(report='units removed by rule A', domain=domain, mode=mode, created_utc=datetime.now(timezone.utc).isoformat(),
                availability_window=list(avail), worlds_for_selected=n_worlds, delayed_reporting_threshold=threshold,
                counts=dict(selected_units=len(selected), removed_pairs=len(removed), units_failing_A=len(failed), siblings_removed_with_them=len(siblings),
                            possibly_reporting_delay=len(delayed)),
                selected=s_sel, failing_A=s_fail, siblings=summary(siblings), standardized_mean_difference_failing_vs_selected=smd(s_fail, s_sel),
                units_failing_A=[{k: r[k] for k in ('station', 'pair', 'order', 'missing_dates', 'first_missing')} for r in failed],
                script_sha256=SCRIPT_SHA)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=('usgs', 'ghcn'))
    ap.add_argument('--mode', required=True, choices=('formal', 'rehearsal'))
    ap.add_argument('--acq', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--worlds', type=int)
    a = ap.parse_args(argv)
    r = report(a.domain, a.mode, a.acq, a.worlds)
    a.out.write_text(json.dumps(r, indent=1) + '\n')
    print(json.dumps(dict(r['counts'], smd=r['standardized_mean_difference_failing_vs_selected']), indent=1))


if __name__ == '__main__':
    main()
