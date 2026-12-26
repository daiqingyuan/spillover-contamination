#!/usr/bin/env python3
"""Independent recomputation of the blind-test comparisons, declarations, scores and counts.

Written separately from scripts/blind_families_analysis_v01.py and from scripts/model_comparison_v03.py and importing
neither: its own file access, its own stratified mean, its own Student t quantile (inverse of the t distribution
function through the regularised incomplete beta function, by bisection). It reads the same stored records and the
frozen margins, recomputes sets S1, S2 and S3 and the family spillovers from the predictions, applies the rules and the
three lines, and compares every value, flag and count (both domains together and each domain) with the output of the
analysis (STAGE1_DECLARATIONS.json, S1_COMPARISONS.csv, S2_COMPARISONS.csv, S3_COMPARISONS.csv, FAMILY_SPILLOVERS.csv,
STAGE2_RESULT.json).

Values must agree to a relative tolerance of 1e-9. A flag is a threshold comparison; where the two computations give
different flags, the recomputation stops unless the quantity lies within 1e-12 of its threshold. Such an exact tie is
decided by the last binary digit of a sum (it arises when a family is itself the one that set the frozen range, as in a
replay on the calibration families); every tie is listed in the output, and the counts are then taken with the flag of
the analysis at the listed ties.

    python3 -I -B scripts/blind_families_recompute_v01.py                    (formal analysis, after stage 2)
    python3 -I -B scripts/blind_families_recompute_v01.py --replay DIR       (a replay on the calibration families)
Writes RECOMPUTATION.json into the folder of the analysis. Standard library and numpy.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parents[1]
MARGINS_FILE = HERE / 'evidence/blind_families_v01/BLIND_MARGINS_v01.json'
FORMAL_DIR = HERE / 'evidence/blind_families_v01/analysis'
SELECTION_FILE = HERE / 'protocol/blind_families_selection_v01.json'
CAL = ('chronos2', 'moirai2', 'timesfm25', 'tirex')
DOMS = ('ghcn', 'usgs')
CELLS = ('Z+Zc', 'R', 'Q', 'L', 'S', 'T')
ALL_POLICIES = ('C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
WHERE = {True: 'evidence/tpami_domain_v01/run_copies/tpami_domain_{f}_{d}_*/out/jobs/train_{f}_{d}_{w}_{p}',
         False: 'evidence/blind_families_v01/run_copies/blind_families_{f}_{d}_*/out/jobs/train_{f}_{d}_{w}_{p}'}
TOL = 1e-9
TIE = 1e-12


def stop(msg):
    raise SystemExit('recomputation differs: ' + msg)


def betacf(a, b, x):
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c; c = c if abs(c) > tiny else tiny
        step = d * c
        h *= step
        if abs(step - 1.0) < 1e-16:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * betacf(a, b, x) / a
    return 1.0 - front * betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


def t_quantile(p, df):
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def interval(values):
    n = len(values)
    m = math.fsum(values) / n
    var = math.fsum((v - m) ** 2 for v in values) / (n - 1)
    half = t_quantile(0.975, n - 1) * math.sqrt(var / n)
    return m, m - half, m + half


def layer_mean(losses, keep, layers):
    parts = []
    for k in sorted(set(int(x) for x in layers)):
        idx = [i for i in range(len(layers)) if keep[i] and int(layers[i]) == k]
        if idx:
            parts.append(math.fsum(float(losses[i]) for i in idx) / len(idx))
    return math.fsum(parts) / len(parts)


class Store:
    def __init__(self, calibration_like):
        self.cal = calibration_like          # family -> True when its records are those of the calibration runs
        self.w, self.l, self.s = {}, {}, {}

    def worlds(self, d):
        man = json.loads((HERE / f'data/domains_v02/{d}/worlds/manifest.json').read_text())
        return list(man.get('world_keys') or [f'world_{i:02d}' for i in range(1, int(man['worlds']) + 1)])

    def world(self, d, w):
        if (d, w) not in self.w:
            base = HERE / f'data/domains_v02/{d}/worlds/{w}'
            units = json.loads((base / 'world_metadata.json').read_text())['units']
            with np.load(base / 'evaluation.npz', allow_pickle=False) as z:
                tgt, scale = np.array(z['pre_target'], dtype=np.float64), np.array(z['scale_lag7_fixed_pre_context'], dtype=np.float64)
            with np.load(base / 'assignments.npz', allow_pickle=False) as z:
                masks = {k: [bool(v) for v in z[k]] for k in z.files}
            self.w[(d, w)] = dict(layers=[u['stratum'] for u in units], tgt=tgt, scale=scale, masks=masks, n=len(units))
        return self.w[(d, w)]

    def folder(self, f, d, w, p):
        hits = sorted(glob.glob(str(HERE / WHERE[self.cal[f]].format(f=f, d=d, w=w, p=p))))
        return Path(hits[0]) if len(hits) == 1 else None

    def passed(self, f, d, w, p):
        if (f, d, w, p) not in self.s:
            fo = self.folder(f, d, w, p)
            self.s[(f, d, w, p)] = fo is not None and (fo / 'result.json').is_file() and json.loads((fo / 'result.json').read_text())['status'] == 'passed'
        return self.s[(f, d, w, p)]

    def usable(self, f, d):
        return [w for w in self.worlds(d) if all(self.passed(f, d, w, p) for p in ALL_POLICIES)]

    def losses(self, f, d, w, p):
        if (f, d, w, p) not in self.l:
            world = self.world(d, w)
            with np.load(self.folder(f, d, w, p) / 'predictions.npz', allow_pickle=False) as z:
                pre = np.array(z['median'], dtype=np.float64)[0]
            self.l[(f, d, w, p)] = [float(np.mean(np.abs(pre[i] - world['tgt'][i]))) / float(world['scale'][i]) for i in range(world['n'])]
        return self.l[(f, d, w, p)]

    def keep(self, d, w, cell):
        world = self.world(d, w)
        if cell == 'Z+Zc':
            return [True] * world['n']
        if cell == 'T':
            hit = {world['layers'][i] for i in range(world['n']) if world['masks']['T'][i]}
            return [(not world['masks']['T'][i]) and world['layers'][i] in hit for i in range(world['n'])]
        return [not world['masks'][cell][i] for i in range(world['n'])]

    def exposed(self, f, d, w, cell):
        world = self.world(d, w)
        if cell == 'Z+Zc':
            z, zc, mz = self.losses(f, d, w, 'Z'), self.losses(f, d, w, 'Z_complement'), world['masks']['Z']
            e = [zc[i] if mz[i] else z[i] for i in range(world['n'])]
        else:
            e = self.losses(f, d, w, cell)
        return layer_mean(e, self.keep(d, w, cell), world['layers'])

    def clean(self, f, d, w, cell):
        return layer_mean(self.losses(f, d, w, 'C'), self.keep(d, w, cell), self.world(d, w)['layers'])


def judge(values, margin, truth_values):
    g, lo, hi = interval(values)
    c, clo, chi = interval(truth_values)
    tol = max(0.0, lo, -hi)
    plain, wide = tol > 0.0, tol > margin
    opp = g * c < 0
    clear = clo > 0 or chi < 0
    d_plain, d_wide, d_opp, d_clear = min(abs(lo), abs(hi)), abs(tol - margin), min(abs(g), abs(c)), min(abs(clo), abs(chi))
    slack = dict(plain_declares=d_plain, margin_declares=d_wide, plain_covers=min(abs(c - lo), abs(hi - c)),
                 margin_covers=min(abs(c - (lo - margin)), abs(hi + margin - c)), plain_opposite=min(d_plain, d_opp),
                 margin_opposite=min(d_wide, d_opp), plain_clear_reversal=min(d_plain, d_opp, d_clear),
                 margin_clear_reversal=min(d_wide, d_opp, d_clear))
    return dict(gap=g, lo=lo, hi=hi, tolerance=tol, plain_declares=plain, margin_declares=wide, clean_gap=c, clean_lo=clo, clean_hi=chi,
                plain_covers=lo <= c <= hi, margin_covers=lo - margin <= c <= hi + margin, plain_opposite=plain and opp, margin_opposite=wide and opp,
                plain_clear_reversal=plain and opp and clear, margin_clear_reversal=wide and opp and clear, slack=slack)


def lines(items, new):
    """items: (key, row) of the judged comparisons, key = (domain, design, A, B); new: the families under test. A verdict is
    given when the judged comparisons involve at least three of them."""
    rows = [r for _, r in items]
    n = len(rows)
    out = dict(judged=n)
    if n == 0:
        return out
    enough = len({x for k, _ in items for x in k[2:4] if x in new}) >= 3
    for rule in ('plain', 'margin'):
        d = sum(r[rule + '_declares'] for r in rows); cov = sum(r[rule + '_covers'] for r in rows); opp = sum(r[rule + '_opposite'] for r in rows)
        ok_c, ok_o, ok_r = cov / n >= 0.85, opp <= math.floor(0.05 * d), d / n >= 0.20
        verdict = ('reliable_and_usable' if ok_r else 'reliable_but_too_conservative') if ok_c and ok_o else 'unreliable'
        out[rule] = dict(declared=d, covered=cov, opposite=opp, clear_reversals=sum(r[rule + '_clear_reversal'] for r in rows),
                         verdict=verdict if enough else 'not_given_fewer_than_three_new_families')
    out['outside_range'] = sum(not r['in_range'] for r in rows)
    return out


def same(a, b, what):
    if abs(a - b) > TOL * max(1.0, abs(a), abs(b)):
        stop(f'{what}: {a!r} against {b!r}')
    return abs(a - b)


def recompute(folder, fams, partners, cal_like):
    """Recompute the analysis found in folder. fams: the families under test, in the order of the analysis; partners: the
    calibration families of set S3; cal_like: family -> True when its records are those of the calibration runs."""
    folder = Path(folder)
    s1_file = json.loads((folder / 'STAGE1_DECLARATIONS.json').read_text())
    res = json.loads((folder / 'STAGE2_RESULT.json').read_text())
    if s1_file['families'] != list(fams) or res['families'] != list(fams) or res['calibration_families'] != list(partners):
        stop('the analysis was run for other families')
    margins = {(c['domain'], c['design']): c for c in json.loads(MARGINS_FILE.read_text())['cells']}
    store = Store(cal_like)
    usable = {(f, d): store.usable(f, d) for f in list(fams) + list(partners) for d in DOMS}
    mine = dict(S1={}, S2={}, S3={})
    spill = {}

    def parts(fa, fb, d, cell):
        ws = [w for w in usable[(fa, d)] if w in usable[(fb, d)]]
        if len(ws) < 8:
            return None
        ea = [store.exposed(fa, d, w, cell) for w in ws]; eb = [store.exposed(fb, d, w, cell) for w in ws]
        ca = [store.clean(fa, d, w, cell) for w in ws]; cb = [store.clean(fb, d, w, cell) for w in ws]
        sa = math.fsum(x - y for x, y in zip(ea, ca)) / len(ws); sb = math.fsum(x - y for x, y in zip(eb, cb)) / len(ws)
        return ws, ea, eb, cb, [x - y for x, y in zip(ca, cb)], sa, sb

    def both_exposed(q, margin):
        ws, ea, eb, cb, truth, sa, sb = q
        r = judge([x - y for x, y in zip(ea, eb)], margin, truth)
        r.update(in_range=abs(sa - sb) <= margin, worlds=len(ws))
        r['slack']['in_range'] = abs(abs(sa - sb) - margin)
        return r
    for d in DOMS:
        for cell in CELLS:
            m = margins[(d, cell)]
            for f in fams:
                ws = usable[(f, d)]
                if len(ws) >= 8:
                    spill[(d, cell, f)] = interval([store.exposed(f, d, w, cell) - store.clean(f, d, w, cell) for w in ws])
            for i, fa in enumerate(fams):
                for j, fb in enumerate(fams):
                    q = parts(fa, fb, d, cell) if i != j else None
                    if q is None:
                        continue
                    if i < j:
                        mine['S1'][(d, cell, fa, fb)] = both_exposed(q, m['B_unk'])
                    ws, ea, eb, cb, truth, sa, sb = q
                    r = judge([x - y for x, y in zip(ea, cb)], m['B_t'], truth)
                    r.update(in_range=abs(sa) <= m['B_t'], worlds=len(ws))
                    r['slack']['in_range'] = abs(abs(sa) - m['B_t'])
                    mine['S2'][(d, cell, fa, fb)] = r
                for fb in partners:
                    q = parts(fa, fb, d, cell)
                    if q is not None:
                        mine['S3'][(d, cell, fa, fb)] = both_exposed(q, m['B_unk'])
    worst, n, ties = 0.0, 0, []

    def check(r, theirs, key):
        nonlocal worst, n
        for a_ in ('gap', 'tolerance', 'clean_gap'):
            worst = max(worst, same(r[a_], float(theirs[a_]), f'{key} {a_}')); n += 1
        iv, civ = json.loads(theirs['interval']), json.loads(theirs['clean_gap_interval'])
        for x, y, nm in ((r['lo'], iv[0], 'lower'), (r['hi'], iv[1], 'upper'), (r['clean_lo'], civ[0], 'clean lower'), (r['clean_hi'], civ[1], 'clean upper')):
            worst = max(worst, same(x, y, f'{key} {nm}')); n += 1
        for flag in ('plain_declares', 'margin_declares', 'plain_covers', 'margin_covers', 'plain_opposite', 'margin_opposite',
                     'plain_clear_reversal', 'margin_clear_reversal', 'in_range'):
            other = str(theirs[flag]) == 'True'
            if bool(r[flag]) != other:
                if r['slack'][flag] > TIE:
                    stop(f'{key} {flag}: {r[flag]} against {other}, {r["slack"][flag]!r} from the threshold')
                ties.append(dict(comparison=key, flag=flag, recomputed=bool(r[flag]), analysis=other, distance_from_threshold=r['slack'][flag]))
                r[flag] = other
            n += 1

    def table(name):
        with open(folder / name, newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    for name in ('S1', 'S2', 'S3'):
        rows = [r for r in table(name + '_COMPARISONS.csv') if r['judged'] == 'True']
        if sorted((r['domain'], r['design'], r['A'], r['B']) for r in rows) != sorted(mine[name]):
            stop(f'{name}: the judged comparisons differ')
        for r in rows:
            key = (r['domain'], r['design'], r['A'], r['B'])
            if int(r['worlds']) != mine[name][key]['worlds']:
                stop(f'{name} {key}: worlds')
            check(mine[name][key], r, name + ' ' + '/'.join(key))
    for r in s1_file['rows']:
        if r['judged']:
            key = (r['domain'], r['design'], r['A'], r['B'])
            worst = max(worst, same(mine['S1'][key]['gap'], r['gap'], 'sealed gap ' + '/'.join(key))); n += 1
            for flag in ('plain_declares', 'margin_declares'):     # ties were settled against S1_COMPARISONS.csv above
                if bool(mine['S1'][key][flag]) != bool(r[flag]):
                    stop('sealed ' + flag + ' ' + '/'.join(key))
                n += 1
    fam_rows = table('FAMILY_SPILLOVERS.csv')
    if sorted((r['domain'], r['design'], r['family']) for r in fam_rows) != sorted(spill):
        stop('FAMILY_SPILLOVERS.csv: rows differ')
    for r in fam_rows:
        mean, lo, hi = spill[(r['domain'], r['design'], r['family'])]
        iv = json.loads(r['spillover_interval'])
        for x, y, nm in ((mean, float(r['spillover']), 'spillover'), (lo, iv[0], 'lower'), (hi, iv[1], 'upper')):
            worst = max(worst, same(x, y, f"{r['domain']}/{r['design']}/{r['family']} {nm}")); n += 1

    def counts_agree(got, theirs, what):
        if got['judged'] != theirs['judged']:
            stop(f'{what}: judged')
        if got['judged'] == 0:
            return
        if got['outside_range'] != theirs['outside_range']:
            stop(f'{what}: outside range, {got["outside_range"]} against {theirs["outside_range"]}')
        for rule in ('plain', 'margin'):
            for k in ('declared', 'covered', 'opposite', 'clear_reversals', 'verdict'):
                if got[rule][k] != theirs[rule][k]:
                    stop(f'{what} {rule} {k}: {got[rule][k]} against {theirs[rule][k]}')
    counts = {}
    for name, key in (('S1', 'S1'), ('S2', 'S2'), ('S3', 'S3_reported_only')):
        counts[name] = lines(list(mine[name].items()), set(fams))
        counts_agree(counts[name], res['summary'][key], name)
        for d in DOMS:
            counts_agree(lines([(k, r) for k, r in mine[name].items() if k[0] == d], set(fams)), res['summary']['by_domain_descriptive'][name][d], f'{name} {d}')
    return dict(id='blind_families_recomputation_v01', written_utc=datetime.now(timezone.utc).isoformat(), status='agrees with the analysis',
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), analysis_stage2_sha256=hashlib.sha256((folder / 'STAGE2_RESULT.json').read_bytes()).hexdigest(),
                families=list(fams), calibration_families=list(partners), values_and_flags_compared=n, largest_absolute_difference=worst, relative_tolerance=TOL, counts=counts,
                exact_ties=dict(rule=f'flags differ and the quantity is within {TIE} of its threshold; the flag of the analysis is taken', number=len(ties), list=ties),
                t_quantiles={str(df): t_quantile(0.975, df) for df in sorted({len(usable[(f, d)]) - 1 for f in fams for d in DOMS if len(usable[(f, d)]) >= 8})})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', help='the folder of a replay on the calibration families')
    a = ap.parse_args()
    folder = Path(a.replay) if a.replay else FORMAL_DIR
    if (folder / 'RECOMPUTATION.json').exists():
        raise SystemExit('RECOMPUTATION.json exists already')
    if a.replay:
        out = recompute(folder, list(CAL), [], {f: True for f in CAL})
    else:
        fams = [x['family'] for x in json.loads(SELECTION_FILE.read_text())['selected']]
        out = recompute(folder, fams, list(CAL), dict({f: False for f in fams}, **{f: True for f in CAL}))
    (folder / 'RECOMPUTATION.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
