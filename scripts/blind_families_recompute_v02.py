#!/usr/bin/env python3
"""Independent recomputation of the blind-test comparisons, declarations, scores and counts.

Written separately from scripts/blind_families_analysis_v02.py and from scripts/model_comparison_v03.py and importing
neither: its own file access, its own stratified mean, its own Student t quantile (inverse of the t distribution
function through the regularised incomplete beta function, by bisection). It reads the same stored records and the
frozen margins, recomputes sets S1, S2 and S3 and the family spillovers from the predictions, applies the rules and the
three lines, forms the equal-number lists and the descriptive counts, and compares them with the output of the analysis:
every column of S1_COMPARISONS.csv, S2_COMPARISONS.csv, S3_COMPARISONS.csv and FAMILY_SPILLOVERS.csv (a column of a table
that is not compared stops the recomputation), every row of the sealed STAGE1_DECLARATIONS.json with its equal-number
lists, and every value of the summary of STAGE2_RESULT.json (both domains together, each domain, pairs, families, each
family left out), which is rebuilt here from the recomputed rows. It also checks, on its own values, the relations
between an opposite declaration, coverage, the margin and the calibration range.

Values must agree to a relative tolerance of 1e-9. A flag is a threshold comparison; where the two computations give
different flags, the recomputation stops unless the quantity lies within 1e-12 of its threshold. Such an exact tie is
decided by the last binary digit of a sum. It arises when a family is itself the one that set the frozen range: in a
replay on the calibration families, and in set S3 of the formal analysis for the calibration family whose spillover is an
end of the range. Every tie is listed in the output, and the counts are then taken with the flag of the analysis at the
listed ties.

Before the comparison the files are tied to one another: the tables to the hashes that STAGE2_RESULT.json records, the
sealed stage-1 file to its seal and to the hash that stage 2 recorded, and the worlds that count for each family to the
worlds found here.

    python3 -I -B scripts/blind_families_recompute_v02.py                    (formal analysis, after stage 2)
    python3 -I -B scripts/blind_families_recompute_v02.py --replay DIR       (a replay on the calibration families)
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
FORMAL_DIR = HERE / 'evidence/blind_families_v02/analysis'
SELECTION_FILE = HERE / 'protocol/blind_families_selection_v02.json'
CAL = ('chronos2', 'moirai2', 'timesfm25', 'tirex')
DOMS = ('ghcn', 'usgs')
CELLS = ('Z+Zc', 'R', 'Q', 'L', 'S', 'T')
ALL_POLICIES = ('C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
WHERE = {True: 'evidence/tpami_domain_v01/run_copies/tpami_domain_{f}_{d}_*/out/jobs/train_{f}_{d}_{w}_{p}',
         False: 'evidence/blind_families_v02/run_copies/blind_families_{f}_{d}_*/out/jobs/train_{f}_{d}_{w}_{p}'}
TOL = 1e-9
TIE = 1e-12
NOT_GIVEN = 'not_given_fewer_than_three_new_families_in_a_domain'
SCOPES = (('pooled', DOMS),) + tuple((d, (d,)) for d in DOMS)
RULE_FIELDS = ('declares', 'covers', 'opposite', 'clear_reversal', 'clearly_correct')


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
    opp, agree = g * c < 0, g * c > 0
    clear = clo > 0 or chi < 0
    d_plain, d_wide, d_sign, d_clear = min(abs(lo), abs(hi)), abs(tol - margin), min(abs(g), abs(c)), min(abs(clo), abs(chi))
    slack = dict(plain_declares=d_plain, margin_declares=d_wide, clean_gap_clear=d_clear, same_direction=d_sign,
                 plain_covers=min(abs(c - lo), abs(hi - c)), margin_covers=min(abs(c - (lo - margin)), abs(hi + margin - c)),
                 plain_opposite=min(d_plain, d_sign), margin_opposite=min(d_wide, d_sign),
                 plain_clear_reversal=min(d_plain, d_sign, d_clear), margin_clear_reversal=min(d_wide, d_sign, d_clear),
                 plain_clearly_correct=min(d_plain, d_sign, d_clear), margin_clearly_correct=min(d_wide, d_sign, d_clear))
    return dict(gap=g, lo=lo, hi=hi, tolerance=tol, margin=margin, lower_loss='A' if g < 0 else ('B' if g > 0 else 'none'),
                plain_declares=plain, margin_declares=wide, clean_gap=c, clean_lo=clo, clean_hi=chi, clean_gap_clear=clear, same_direction=agree,
                plain_covers=lo <= c <= hi, margin_covers=lo - margin <= c <= hi + margin, plain_opposite=plain and opp, margin_opposite=wide and opp,
                plain_clear_reversal=plain and opp and clear, margin_clear_reversal=wide and opp and clear,
                plain_clearly_correct=plain and agree and clear, margin_clearly_correct=wide and agree and clear, slack=slack)


def place(r, cell, sa, sb=None):
    """Spillovers of the models of a comparison on its worlds, and whether each lies in the calibration range of the cell."""
    edge = lambda s: min(abs(s - cell['r_minus']), abs(s - cell['r_plus']))
    a_in = cell['r_minus'] <= sa <= cell['r_plus']
    r.update(spillover_A=sa, A_in_calibration_range=a_in)
    r['slack']['A_in_calibration_range'] = edge(sa)
    if sb is None:
        r['family_outside_range'] = not a_in
        r['slack']['family_outside_range'] = edge(sa)
    else:
        b_in = cell['r_minus'] <= sb <= cell['r_plus']
        r.update(spillover_B=sb, differential_spillover=sa - sb, B_in_calibration_range=b_in, family_outside_range=not (a_in and b_in))
        r['slack'].update(B_in_calibration_range=edge(sb), family_outside_range=min(edge(sa), edge(sb)))


def largest(rows, doms):
    """rows: key -> row in the order of generation. The D comparisons of the given domains with the largest tolerances,
    D being the number the range margin declares there; ties in the order of generation. Returns the chosen keys, D,
    the smallest tolerance taken and the distance between the last tolerance taken and the first one left."""
    items = [(i, k, r) for i, (k, r) in enumerate(rows.items()) if k[0] in doms]
    d = sum(1 for _, _, r in items if r['margin_declares'])
    order = sorted(items, key=lambda t: (-t[2]['tolerance'], t[0]))
    cut = abs(order[d - 1][2]['tolerance'] - order[d][2]['tolerance']) if 0 < d < len(order) else float('inf')
    return {k for _, k, _ in order[:d]}, d, (min(r['tolerance'] for _, _, r in order[:d]) if d else None), cut


def scored(sel):
    return dict(number=len(sel), opposite=sum(1 for r in sel if r['plain_opposite']), clear_reversals=sum(1 for r in sel if r['plain_clear_reversal']),
                clearly_correct=sum(1 for r in sel if r['plain_clearly_correct']),
                same_direction_clean_gap_not_clear=sum(1 for r in sel if r['same_direction'] and not r['clean_gap_clear']))


def part(sel):
    return dict(judged=len(sel), plain_opposite=sum(1 for r in sel if r['plain_opposite']), margin_opposite=sum(1 for r in sel if r['margin_opposite']),
                plain_not_covered=sum(1 for r in sel if not r['plain_covers']), margin_not_covered=sum(1 for r in sel if not r['margin_covers']),
                spillover_above_the_margin=sum(1 for r in sel if not r['in_range']))


def lines(keys, rows, new, doms, label):
    """keys: every comparison of the set that was attempted, judged or not; rows: key -> row of the judged ones. The three
    lines over the judged comparisons; their status is given under label when each of the given domains has judged
    comparisons of at least three of the families in new."""
    judged = [(k, rows[k]) for k in keys if k in rows]
    n = len(judged)
    fams = {d: sorted({x for k, _ in judged if k[0] == d for x in k[2:4] if x in new}) for d in doms}
    enough = all(len(v) >= 3 for v in fams.values())
    out = dict(comparisons=len(keys), judged=n, not_judged=len(keys) - n, new_families_judged=fams, enough_new_families_in_each_domain=enough)
    for rule in ('plain', 'margin'):
        d = sum(1 for _, r in judged if r[rule + '_declares']); cov = sum(1 for _, r in judged if r[rule + '_covers']); opp = sum(1 for _, r in judged if r[rule + '_opposite'])
        one = dict(declared=d, declaration_rate=(d / n if n else None), covered=cov, coverage=(cov / n if n else None), opposite=opp,
                   opposite_share_of_declared=(opp / d if d else None), opposite_allowed=int(math.floor(0.05 * d)),
                   clear_reversals=sum(1 for _, r in judged if r[rule + '_clear_reversal']), clearly_correct=sum(1 for _, r in judged if r[rule + '_clearly_correct']))
        if n:
            ok_c, ok_o, ok_r = cov / n >= 0.85, opp <= math.floor(0.05 * d), d / n >= 0.20
            status = ('reliable_and_usable' if ok_r else 'reliable_but_too_conservative') if ok_c and ok_o else 'unreliable'
            one.update(line_coverage=ok_c, line_opposite=ok_o, line_declaration_rate=ok_r)
            one[label] = status if enough else NOT_GIVEN
        else:
            one[label] = NOT_GIVEN
        out[rule] = one
    inside = sum(1 for _, r in judged if r['in_range'])
    out.update(in_range=inside, outside_range=n - inside, outside_range_share=((n - inside) / n if n else None),
               levels=dict(a_model_outside_the_calibration_range=sum(1 for _, r in judged if r['family_outside_range']),
                           spillover_above_the_margin=n - inside, not_covered=sum(1 for _, r in judged if not r['margin_covers']),
                           opposite_declarations=sum(1 for _, r in judged if r['margin_opposite'])))
    return out


def described(keys, rows, new, ordered, lists):
    """The descriptive counts of a set (equal-number lists, declarations the margin gives up, pairs, families, each
    family left out in turn), from the recomputed rows."""
    judged = [(k, rows[k]) for k in keys if k in rows]
    out = dict(equal_number={}, given_up_by_the_margin={}, equal_number_lists={})
    for name, doms in SCOPES:
        sel = [r for k, r in judged if k[0] in doms]
        flag = 'equal_number_pooled' if name == 'pooled' else 'equal_number_domain'
        out['equal_number'][name] = dict(range_margin=scored([r for r in sel if r['margin_declares']]), largest_tolerances=scored([r for r in sel if r[flag]]),
                                         in_both=sum(1 for r in sel if r['margin_declares'] and r[flag]))
        out['given_up_by_the_margin'][name] = scored([r for r in sel if r['plain_declares'] and not r['margin_declares']])
        out['equal_number_lists'][name] = dict(number=lists[name][0], smallest_tolerance_taken=lists[name][1])
    pairs = {}
    for k, r in judged:
        o = pairs.setdefault(k[2] + ('>' if ordered else '|') + k[3], dict(judged=0, spillover_above_the_margin=0, **{f'{rule}_{f}': 0 for rule in ('plain', 'margin') for f in RULE_FIELDS}))
        o['judged'] += 1
        o['spillover_above_the_margin'] += 0 if r['in_range'] else 1
        for rule in ('plain', 'margin'):
            for f in RULE_FIELDS:
                o[f'{rule}_{f}'] += 1 if r[f'{rule}_{f}'] else 0
    fams = {}
    for f in sorted(new):
        fams[f] = part([r for k, r in judged if f in k[2:4]])
        if ordered:
            fams[f].update(as_exposed_model=part([r for k, r in judged if k[2] == f]), as_clean_model=part([r for k, r in judged if k[3] == f]))
    out.update(pairs=len(pairs), pairs_with_an_opposite_declaration=dict(plain=sum(1 for o in pairs.values() if o['plain_opposite']), margin=sum(1 for o in pairs.values() if o['margin_opposite'])),
               by_pair=pairs, by_family=fams,
               leave_one_family_out={f: lines([k for k in keys if f not in k[2:4]], rows, set(new) - {f}, DOMS, 'descriptive_status') for f in sorted(new)})
    if ordered:
        out['distinct_exposed_model_cells'] = len({k[:3] for k, _ in judged})
    return out


def same(a, b, what):
    if abs(a - b) > TOL * max(1.0, abs(a), abs(b)):
        stop(f'{what}: {a!r} against {b!r}')
    return abs(a - b)


def deep(mine, theirs, where):
    """Every key and value of two nested structures: numbers to the relative tolerance, everything else equal. Returns
    the number of values compared."""
    if isinstance(mine, dict) or isinstance(theirs, dict):
        if not (isinstance(mine, dict) and isinstance(theirs, dict)) or sorted(mine) != sorted(theirs):
            stop(f'{where}: keys differ')
        return sum(deep(mine[k], theirs[k], f'{where}/{k}') for k in sorted(mine))
    if isinstance(mine, (list, tuple)) or isinstance(theirs, (list, tuple)):
        if not (isinstance(mine, (list, tuple)) and isinstance(theirs, (list, tuple))) or len(mine) != len(theirs):
            stop(f'{where}: lists differ')
        return sum(deep(a, b, f'{where}[{i}]') for i, (a, b) in enumerate(zip(mine, theirs)))
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if number(mine) and number(theirs):
        same(float(mine), float(theirs), where)
    elif type(mine) is not type(theirs) or mine != theirs:
        stop(f'{where}: {mine!r} against {theirs!r}')
    return 1


def related(rows, name):
    """The relations of a comparison, on the recomputed values: an opposite declaration is not covered; a comparison the
    margin does not cover has a spillover (difference) above the margin; a spillover (difference) above the margin has a
    model outside the calibration range."""
    for k, r in rows.items():
        s = abs(r['differential_spillover'] if 'differential_spillover' in r else r['spillover_A'])
        slack = TIE * max(1.0, r['margin'], abs(r['gap']), abs(r['clean_gap']))
        tiny = min(abs(r['gap']), abs(r['clean_gap'])) <= slack
        if not tiny and ((r['plain_opposite'] and r['plain_covers']) or (r['margin_opposite'] and r['margin_covers'])):
            stop(f'{name} {k}: an opposite declaration is covered')
        if not r['margin_covers'] and s <= r['margin'] - slack:
            stop(f'{name} {k}: not covered although the spillover is within the margin')
        if not r['in_range'] and not r['family_outside_range'] and s > r['margin'] + slack:
            stop(f'{name} {k}: spillover above the margin with both models in the calibration range')


def recompute(folder, fams, partners, cal_like):
    """Recompute the analysis found in folder. fams: the families under test, in the order of the analysis; partners: the
    calibration families of set S3; cal_like: family -> True when its records are those of the calibration runs."""
    folder = Path(folder)
    s1_file = json.loads((folder / 'STAGE1_DECLARATIONS.json').read_text())
    res = json.loads((folder / 'STAGE2_RESULT.json').read_text())
    if s1_file['families'] != list(fams) or res['families'] != list(fams) or res['calibration_families'] != list(partners):
        stop('the analysis was run for other families')
    digest = lambda name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
    seal = json.loads((folder / 'STAGE1_SEAL.json').read_text())
    if not (digest('STAGE1_DECLARATIONS.json') == seal['sha256'] == res['stage1_sha256']):
        stop('the sealed stage-1 file, its seal and the hash recorded by stage 2 differ')
    for name, recorded in res['tables'].items():
        if digest(name) != recorded:
            stop(f'{name} is not the table that stage 2 recorded')
    margins = {(c['domain'], c['design']): c for c in json.loads(MARGINS_FILE.read_text())['cells']}
    store = Store(cal_like)
    usable = {(f, d): store.usable(f, d) for f in list(fams) + list(partners) for d in DOMS}
    for (f, d), ws in usable.items():
        if res['complete_worlds'][f'{f}/{d}'] != ws or (f in fams and s1_file['complete_worlds'][f'{f}/{d}'] != ws):
            stop(f'the worlds that count for {f} in {d} differ from those of the analysis')
    mine, keys, spill, common = dict(S1={}, S2={}, S3={}), dict(S1=[], S2=[], S3=[]), {}, {}

    def parts(fa, fb, d, cell):
        ws = [w for w in usable[(fa, d)] if w in usable[(fb, d)]]
        common[(d, fa, fb)] = ws
        if len(ws) < 8:
            return None
        ea = [store.exposed(fa, d, w, cell) for w in ws]; eb = [store.exposed(fb, d, w, cell) for w in ws]
        ca = [store.clean(fa, d, w, cell) for w in ws]; cb = [store.clean(fb, d, w, cell) for w in ws]
        sa = math.fsum(x - y for x, y in zip(ea, ca)) / len(ws); sb = math.fsum(x - y for x, y in zip(eb, cb)) / len(ws)
        return ws, ea, eb, cb, [x - y for x, y in zip(ca, cb)], sa, sb

    def both_exposed(q, m):
        ws, ea, eb, cb, truth, sa, sb = q
        r = judge([x - y for x, y in zip(ea, eb)], m['B_unk'], truth)
        r.update(in_range=abs(sa - sb) <= m['B_unk'], worlds=len(ws), world_names=ws, by_world=[x - y for x, y in zip(ea, eb)])
        r['slack']['in_range'] = abs(abs(sa - sb) - m['B_unk'])
        place(r, m, sa, sb)
        return r
    for d in DOMS:
        for cell in CELLS:
            m = margins[(d, cell)]
            for f in fams:
                ws = usable[(f, d)]
                if len(ws) >= 8:
                    e = [store.exposed(f, d, w, cell) for w in ws]; c = [store.clean(f, d, w, cell) for w in ws]
                    mean, lo, hi = interval([x - y for x, y in zip(e, c)])
                    spill[(d, cell, f)] = dict(worlds=len(ws), spillover=mean, lo=lo, hi=hi, exposed_retained=math.fsum(e) / len(e), clean_retained=math.fsum(c) / len(c),
                                               r_minus=m['r_minus'], r_plus=m['r_plus'], point_in_range=m['r_minus'] <= mean <= m['r_plus'],
                                               interval_meets_range=lo <= m['r_plus'] and hi >= m['r_minus'], abs_spillover_within_B_t=abs(mean) <= m['B_t'],
                                               slack=dict(point_in_range=min(abs(mean - m['r_minus']), abs(mean - m['r_plus'])),
                                                          interval_meets_range=min(abs(lo - m['r_plus']), abs(hi - m['r_minus'])), abs_spillover_within_B_t=abs(abs(mean) - m['B_t'])))
            for i, fa in enumerate(fams):
                for j, fb in enumerate(fams):
                    if i == j:
                        continue
                    q = parts(fa, fb, d, cell)
                    if i < j:
                        keys['S1'].append((d, cell, fa, fb))
                        if q is not None:
                            mine['S1'][(d, cell, fa, fb)] = both_exposed(q, m)
                    keys['S2'].append((d, cell, fa, fb))
                    if q is not None:
                        ws, ea, eb, cb, truth, sa, sb = q
                        r = judge([x - y for x, y in zip(ea, cb)], m['B_t'], truth)
                        r.update(in_range=abs(sa) <= m['B_t'], worlds=len(ws))
                        r['slack']['in_range'] = abs(abs(sa) - m['B_t'])
                        place(r, m, sa)
                        mine['S2'][(d, cell, fa, fb)] = r
                for fb in partners:
                    keys['S3'].append((d, cell, fa, fb))
                    q = parts(fa, fb, d, cell)
                    if q is not None:
                        mine['S3'][(d, cell, fa, fb)] = both_exposed(q, m)
    worst, n, ties, columns = 0.0, 0, [], {}

    def number(mine_value, theirs, what):
        nonlocal worst, n
        worst = max(worst, same(float(mine_value), float(theirs), what)); n += 1

    def flag(r, name, theirs, key):
        nonlocal n
        other = theirs if isinstance(theirs, bool) else str(theirs) == 'True'
        if bool(r[name]) != other:
            if r['slack'][name] > TIE:
                stop(f'{key} {name}: {r[name]} against {other}, {r["slack"][name]!r} from the threshold')
            ties.append(dict(comparison=key, flag=name, recomputed=bool(r[name]), analysis=other, distance_from_threshold=r['slack'][name]))
            r[name] = other
        n += 1

    def table(name):
        with open(folder / name, newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    VALUES = dict(gap='gap', tolerance='tolerance', margin='margin', clean_gap='clean_gap', spillover_A='spillover_A', spillover_B='spillover_B',
                  differential_spillover='differential_spillover')
    FLAGS = ('plain_declares', 'margin_declares', 'clean_gap_clear', 'same_direction', 'plain_covers', 'margin_covers', 'plain_opposite', 'margin_opposite',
             'plain_clear_reversal', 'margin_clear_reversal', 'plain_clearly_correct', 'margin_clearly_correct', 'in_range',
             'A_in_calibration_range', 'B_in_calibration_range', 'family_outside_range')
    LISTS = ('equal_number_pooled', 'equal_number_domain')
    tables = {}
    for name in ('S1', 'S2', 'S3'):
        every = table(name + '_COMPARISONS.csv')
        tables[name] = every
        if sorted((r['domain'], r['design'], r['A'], r['B']) for r in every) != sorted(keys[name]):
            stop(f'{name}: the comparisons differ')
        rows = [r for r in every if r['judged'] == 'True']
        if sorted((r['domain'], r['design'], r['A'], r['B']) for r in rows) != sorted(mine[name]):
            stop(f'{name}: the judged comparisons differ')
        seen = {'set', 'domain', 'design', 'A', 'B', 'worlds', 'judged'} | ({'world_names'} if every and 'world_names' in every[0] else set())
        for r in every:                         # every row, judged or not: the set and the worlds of the pair
            ws = common[(r['domain'], r['A'], r['B'])]
            if r['set'] != name or int(r['worlds']) != len(ws) or ('world_names' in r and json.loads(r['world_names']) != ws):
                stop(f"{name} {r['domain']}/{r['design']}/{r['A']}/{r['B']}: set or worlds")
            n += 1
        for r in rows:
            key = (r['domain'], r['design'], r['A'], r['B'])
            m, label = mine[name][key], name + ' ' + '/'.join(key)
            if r['lower_loss'] != m['lower_loss']:
                stop(f'{label}: the model with the lower loss')
            for col, mk in VALUES.items():
                if col in m:
                    number(m[mk], r[col], f'{label} {col}')
            iv, civ = json.loads(r['interval']), json.loads(r['clean_gap_interval'])
            for x, y, nm in ((m['lo'], iv[0], 'lower'), (m['hi'], iv[1], 'upper'), (m['clean_lo'], civ[0], 'clean lower'), (m['clean_hi'], civ[1], 'clean upper')):
                number(x, y, f'{label} {nm}')
            for f in FLAGS:
                if f in m:
                    flag(m, f, r[f], label)
            seen |= {'lower_loss', 'interval', 'clean_gap_interval'} | {c for c in VALUES if c in m} | {f for f in FLAGS if f in m}
        columns[name] = dict(in_the_table=sorted(every[0].keys()) if every else [], compared=sorted(seen) if every else [], judged_rows=len(rows))
    # the equal-number lists, from the flags as settled above
    lists = {}
    for name in ('S1', 'S2'):
        lists[name] = {}
        for scope, doms in SCOPES:
            chosen, d, least, cut = largest(mine[name], doms)
            lists[name][scope] = (d, least)
            col = 'equal_number_pooled' if scope == 'pooled' else 'equal_number_domain'
            for k, r in mine[name].items():
                if k[0] in doms:
                    r[col] = k in chosen
                    r['slack'][col] = cut
        for r in tables[name]:
            if r['judged'] == 'True':
                key = (r['domain'], r['design'], r['A'], r['B'])
                for col in LISTS:
                    flag(mine[name][key], col, r[col], name + ' ' + '/'.join(key))
        if columns[name]['judged_rows']:
            columns[name]['compared'] = sorted(set(columns[name]['compared']) | set(LISTS))
    for name in ('S1', 'S2', 'S3'):
        if tables[name] and sorted(columns[name]['in_the_table']) != columns[name]['compared']:
            stop(f'{name}: columns of the table that are not compared: ' + ', '.join(sorted(set(columns[name]['in_the_table']) ^ set(columns[name]['compared']))))
        related(mine[name], name)
    # the sealed stage-1 file
    if sorted(tuple(r[k] for k in ('domain', 'design', 'A', 'B')) for r in s1_file['rows']) != sorted(keys['S1']):
        stop('sealed file: the comparisons differ')
    for r in s1_file['rows']:
        key = (r['domain'], r['design'], r['A'], r['B'])
        if r['judged'] != (key in mine['S1']) or r['worlds'] != len(common[(key[0], key[2], key[3])]) or r['world_names'] != common[(key[0], key[2], key[3])]:
            stop('sealed file: judged or worlds ' + '/'.join(key))
        if r['judged']:
            m, label = mine['S1'][key], 'sealed ' + '/'.join(key)
            if r['worlds'] != m['worlds'] or r['world_names'] != m['world_names'] or r['lower_loss'] != m['lower_loss'] or len(r['gap_by_world']) != len(m['by_world']):
                stop(f'{label}: worlds or the model with the lower loss')
            for col in ('gap', 'tolerance', 'margin'):
                number(m[col], r[col], f'{label} {col}')
            number(m['lo'], r['interval'][0], f'{label} lower'); number(m['hi'], r['interval'][1], f'{label} upper')
            for x, y in zip(m['by_world'], r['gap_by_world']):
                number(x, y, f'{label} gap in a world')
            for f in ('plain_declares', 'margin_declares') + LISTS:      # ties were settled against the tables above
                if bool(m[f]) != bool(r[f]):
                    stop(f'{label} {f}')
                n += 1
    n += deep({s: dict(number=v[0], smallest_tolerance_taken=v[1]) for s, v in lists['S1'].items()}, s1_file['equal_number'], 'sealed equal-number lists')
    # the family table
    fam_rows = table('FAMILY_SPILLOVERS.csv')
    if sorted((r['domain'], r['design'], r['family']) for r in fam_rows) != sorted(spill):
        stop('FAMILY_SPILLOVERS.csv: rows differ')
    fam_cols = set()
    for r in fam_rows:
        m, label = spill[(r['domain'], r['design'], r['family'])], f"{r['domain']}/{r['design']}/{r['family']}"
        if int(r['worlds']) != m['worlds']:
            stop(f'{label}: worlds')
        iv = json.loads(r['spillover_interval'])
        for x, y, nm in ((m['spillover'], r['spillover'], 'spillover'), (m['lo'], iv[0], 'lower'), (m['hi'], iv[1], 'upper'), (m['exposed_retained'], r['exposed_retained'], 'exposed'),
                         (m['clean_retained'], r['clean_retained'], 'clean'), (m['r_minus'], r['r_minus'], 'r_minus'), (m['r_plus'], r['r_plus'], 'r_plus')):
            number(x, y, f'{label} {nm}')
        for f in ('point_in_range', 'interval_meets_range', 'abs_spillover_within_B_t'):
            flag(m, f, r[f], label)
        fam_cols = {'domain', 'design', 'family', 'worlds', 'spillover', 'spillover_interval', 'exposed_retained', 'clean_retained', 'r_minus', 'r_plus',
                    'point_in_range', 'interval_meets_range', 'abs_spillover_within_B_t'}
    if fam_rows and set(fam_rows[0].keys()) != fam_cols:
        stop('FAMILY_SPILLOVERS.csv: columns that are not compared: ' + ', '.join(sorted(set(fam_rows[0].keys()) ^ fam_cols)))
    columns['FAMILY_SPILLOVERS'] = dict(in_the_table=sorted(fam_rows[0].keys()) if fam_rows else [], compared=sorted(fam_cols))
    # the summary of the analysis, rebuilt from the recomputed rows
    new = set(fams)
    summary = dict(S1=lines(keys['S1'], mine['S1'], new, DOMS, 'verdict'), S2=lines(keys['S2'], mine['S2'], new, DOMS, 'verdict'),
                   S3_reported_only=lines(keys['S3'], mine['S3'], new, DOMS, 'descriptive_status'),
                   by_domain_descriptive={name: {d: lines([k for k in keys[name] if k[0] == d], mine[name], new, (d,), 'descriptive_status') for d in DOMS} for name in ('S1', 'S2', 'S3')},
                   descriptive=dict(S1=described(keys['S1'], mine['S1'], new, False, lists['S1']), S2=described(keys['S2'], mine['S2'], new, True, lists['S2'])))
    theirs = json.loads(json.dumps(res['summary']))
    for name, (num, den) in (('S1', (2, len(CAL) + 2)), ('S2', (1, len(CAL) + 1))):
        bound = theirs[name].pop('calibration_size_bound')
        if (bound['numerator'], bound['denominator']) != (num, den):
            stop(f'{name}: calibration-size bound')
        number(num / den, bound['value'], f'{name} calibration-size bound'); n += 2
    leaves = deep(summary, theirs, 'summary')
    return dict(id='blind_families_recomputation_v02', written_utc=datetime.now(timezone.utc).isoformat(), status='agrees with the analysis',
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), analysis_stage2_sha256=hashlib.sha256((folder / 'STAGE2_RESULT.json').read_bytes()).hexdigest(),
                families=list(fams), calibration_families=list(partners), values_and_flags_compared=n, summary_values_compared=leaves, largest_absolute_difference=worst,
                relative_tolerance=TOL, columns=columns, summary=summary,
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
