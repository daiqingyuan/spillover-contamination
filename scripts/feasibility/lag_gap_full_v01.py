"""First-difference correlation at lags -1, 0, +1 over the whole screening period (data start..cutoff), per passed pair."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import tpami_domain_common_v01 as C, acquire_usgs_v01 as U, acquire_ghcn_v01 as G
dom, acq = sys.argv[1], Path(sys.argv[2])
design = json.loads((G.DESIGN if dom == 'ghcn' else U.DESIGN).read_text())
W, ev, avail, (a, b) = U.rules(design, C.REHEARSAL_SHIFT_DAYS)
tf = (lambda x: np.log1p(np.clip(x, 0, None))) if dom == 'usgs' else (lambda x: x)
days = C.dates(a, b)
def series(p, s):
    fl = set(p.get('flagged_dates', {}).get(s, []))
    return np.array([np.nan if (p['series'][s].get(d) is None or d in fl) else p['series'][s][d] for d in days], float)
def corr(u, v):
    ok = ~np.isnan(u) & ~np.isnan(v); u, v = u[ok] - u[ok].mean(), v[ok] - v[ok].mean()
    den = np.sqrt((u * u).sum() * (v * v).sum()); return float((u * v).sum() / den) if den > 0 else 0.0
gaps, c0s = [], []
for p in json.load(open(acq / 'passed_pairs.json')):
    x, y = (np.diff(tf(series(p, s))) for s in p['pair'])
    c = {0: corr(x, y), 1: corr(x[1:], y[:-1]), -1: corr(x[:-1], y[1:])}
    gaps.append(max(c[1], c[-1]) - c[0]); c0s.append(c[0])
g, c0 = np.array(gaps), np.array(c0s)
print(dom, 'pairs', len(g), 'gap>0:', int((g > 0).sum()), '>0.05:', int((g > 0.05).sum()), '>0.1:', int((g > 0.1).sum()), '>0.2:', int((g > 0.2).sum()))
print('hist', np.histogram(g, bins=[-2, -0.5, -0.2, -0.05, 0, 0.05, 0.1, 0.2, 0.4, 1.0])[0].tolist())
