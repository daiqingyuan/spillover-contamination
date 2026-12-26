"""Recomputes the numbers of the paper that the release covers and compares them with the numbers as printed.

Inputs: tools/paper_numbers_v02.json, the numbers as the paper prints them; HUBBLE_INTERVALS_RECOMPUTED.json, written by
software/spillcheck_v01/reproduce/hubble_intervals.py from the item scores of the 19 Hubble models (default
outputs/spillcheck_reproduce/); the reruns of E5 to E12 and L1 by tools/rerun_exploratory_v02.py (default
outputs/exploratory/); the PopQA example of SpillCheck; and, for the two parts whose raw data are not distributed, the
comparison tables of the frozen records: evidence/blind_families_v02/analysis/ (the test on new model families) and
evidence/leaderboard_tolerance_v01/ (the public leaderboards). A count agrees when it is equal; a printed decimal agrees
when the recomputed value rounds to it.

- From the recomputed intervals, with the functions of the package: the abstract, Tables 4, 5 and 6, Figure 4, the
  counts of Sections 1 and 6.2 to 6.5 and of the curves and the check C1 in Online Appendix D.
- From the reruns: E5, E6 and the tables of E7, E8, E10, E11 and E12, the counts of E9, and the simulation of E11.
- From the comparison tables: every count is made again from the gap, the interval and the margin of each row.

Most checks compare a recomputed value with one printed number. Some test a statement of the text instead: that the
categories or tasks it lists are all there are (a count of 0 or True), and that Table 6 holds for each of its rows (the
4,000 retained items and B_unknown are checked once per row).

Usage (repository root): python3 -I tools/check_paper_numbers_v02.py [--recomputed FILE] [--exploratory DIR] [--out FILE]
Writes the check (default outputs/PAPER_NUMBERS_CHECK.json); exit status 1 if any number differs.
"""
from pathlib import Path
import argparse, csv, json, re, statistics, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'software' / 'spillcheck_v01' / 'src'))      # the package of this repository
from spillcheck.calibration import Calibration, load_calibration, margins_from_spillovers  # noqa: E402
from spillcheck.compare import compare  # noqa: E402
from spillcheck.evaluate import classify, judge, outcome  # noqa: E402
from spillcheck.io import read_exposure, read_scores  # noqa: E402
from spillcheck.rules import Knowledge, declaration  # noqa: E402

DECIMAL = re.compile(r'[-+]?\d+(\.\d+)?')       # a printed decimal; any other printed string (a judgement letter) must be equal
LETTER = {'reliable_and_usable': 'U', 'reliable_but_too_conservative': 'C', 'unreliable': 'X', 'holds': 'H', 'not_met': 'N'}
E5_DIR = 'E5/evidence/hubble_comparison_v01_exploratory_e5_v01'
VARIANT = {'all': 'main'}     # Table 5 calls the main metric over all items 'all'
E6_DIR = 'E6/evidence/hubble_comparison_v01_exploratory_e6_v01'


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, where, name, printed, value):
        if isinstance(printed, str) and DECIMAL.fullmatch(printed):
            d = len(printed.split('.')[1]) if '.' in printed else 0
            ok = value is not None and abs(float(value) - float(printed)) <= 0.5 * 10 ** -d + 1e-9
        else:
            ok = value == printed
        self.rows.append(dict(where=where, name=name, printed=printed, recomputed=value, agrees=bool(ok)))


def table(spillovers, name):
    return Calibration(name, 'recomputed from the item scores', 'accuracy points',
                       {t: margins_from_spillovers(t, s) for t, s in spillovers.items()})


def margin_of(rule, tab):
    return {'B=0': lambda it: 0.0, 'B=3': lambda it: 3.0, 'B_unknown': lambda it: tab.get(it['task']).B_unknown,
            'B_t': lambda it: tab.get(it['task']).B_t}[rule]


def declared(items, m):
    return [it for it in items if declaration(*it['gap']['interval'], m(it)) != 0]


def more_from_intervals(paper, comp, tabs, C):
    """Sections 6.3 to 6.5 and Online Appendix D, from the recomputed intervals."""
    p1, p2, p3, p4, tm = comp['main']['P1'], comp['main']['P2'], comp['main']['P3'], comp['main']['P4'], tabs['main']
    clean = lambda it: it['clean_gap']['estimate']
    opposite = lambda it: it['gap']['estimate'] * clean(it) < 0
    fixed = lambda b: (lambda it: float(b))
    sets = {'P1': p1, 'P2': p2, 'P3': p3, 'P4': p4}
    f = paper['fixed_margins']
    for s in ('P1', 'P2'):
        for b, want in f[s].items():
            j = judge(sets[s], fixed(b))
            C.add(f['where'], f'{s} B={b}: declared', want['declared'], j['declared'])
            if 'opposite' in want:
                C.add(f['where'], f'{s} B={b}: opposite', want['opposite'], j['opposite'])
                C.add(f['where'], f'{s} B={b}: coverage', want['coverage'], j['coverage_evaluator_rate'])
    q1 = next(it for it in p1 if (it['task'], it['A'], it['B']) == ('popqa_hubble', 'ir_0_25', '1B/100B half depth'))
    C.add(f['where'], 'tolerance of Q1 against half depth on PopQA', f['tolerance_of_Q1_against_half_depth_on_PopQA'], max(0.0, q1['gap']['interval'][0], -q1['gap']['interval'][1]))
    by_task = {}
    for it in declared(p1, fixed(3)):
        if opposite(it):
            by_task[it['task']] = by_task.get(it['task'], 0) + 1
    C.add(f['where'], 'opposite declarations at B=3 by task', f['opposite_at_3_by_task'], by_task)

    c, w = paper['cost'], paper['cost']['where']
    low = c['below_3']
    small1, small3 = [it for it in p1 if abs(clean(it)) < 3], [it for it in p3 if abs(clean(it)) < 3]
    C.add(w, 'P1 below 3 points: comparisons', low['comparisons'], len(small1))
    C.add(w, 'P1 below 3 points: clear clean orders', low['clear_clean_orders'], sum(bool(it['clean_clear']) for it in small1))
    C.add(w, 'P1 below 3 points: declared by B_unknown', low['B_unknown_declared_P1'], len(declared(small1, margin_of('B_unknown', tm))))
    C.add(w, 'P3 below 3 points: declared by B_unknown', low['B_unknown_declared_P3'], len(declared(small3, margin_of('B_unknown', tm))))
    C.add(w, 'P3 below 3 points: declared by B_t', low['B_t_declared_P3'], len(declared(small3, margin_of('B_t', tm))))
    d3 = declared(small1, fixed(3))
    C.add(w, 'P1 below 3 points: declared at B=3', low['B3_declared_P1'], len(d3))
    C.add(w, 'P1 below 3 points: declared at B=3 in the clean direction', low['B3_clean_direction_P1'], sum(it['gap']['estimate'] * clean(it) > 0 for it in d3))
    C.add(w, 'P1 below 3 points: opposite at B=3', low['B3_opposite_P1'], sum(opposite(it) for it in d3))
    top = c['at_least_6']
    for s, key in (('P1', 'B_unknown_percent_P1'), ('P3', 'B_unknown_percent_P3')):
        large = [it for it in sets[s] if abs(clean(it)) >= 6 - 1e-9 and it['clean_clear']]
        if s == 'P1':
            C.add(w, 'P1 at 6 points or more: clear clean orders', top['clear_clean_orders_P1'], len(large))
        C.add(w, f'{s} at 6 points or more: percent of the clear clean orders declared by B_unknown', top[key], 100 * len(declared(large, margin_of('B_unknown', tm))) / len(large))
    both = declared(p1, margin_of('B_unknown', tm)) + declared(p3, margin_of('B_unknown', tm))
    gaps = {(it['task'], it['B']) for it in both}
    C.add(w, 'declarations of B_unknown in P1 and P3', c['B_unknown_declarations_P1_and_P3'], len(both))
    C.add(w, 'clean gaps behind them', c['on_clean_gaps'], len(gaps))
    C.add(w, 'of these, against 8B/500B: declarations and clean gaps', c['against_8B_500B'], [sum(it['B'] == '8B/500B' for it in both), sum(b == '8B/500B' for _, b in gaps)])
    eq = c['equal_number']
    key = lambda it: (it['task'], it['A'], it['B'])
    du, df = {key(it) for it in declared(p1, margin_of('B_unknown', tm))}, declared(p1, fixed(eq['margin']))
    only = [it for it in df if key(it) not in du]
    C.add(w, f"P1 B={eq['margin']}: declared", eq['declared'], len(df))
    C.add(w, f"P1 B={eq['margin']}: opposite", eq['opposite'], sum(opposite(it) for it in df))
    C.add(w, f"P1 B={eq['margin']}: declared by the fixed margin only", eq['only_by_the_fixed_margin'], len(only))
    C.add(w, f"P1 B={eq['margin']}: tasks of these", eq['their_tasks'], sorted({it['task'] for it in only}))
    C.add(w, f"P1 B={eq['margin']}: declared by both", eq['shared'], len(df) - len(only))
    for s, k in (('P1', len(du)), ('P3', eq['declared_P3'])):
        tol = sorted((max(0.0, it['gap']['interval'][0], -it['gap']['interval'][1]) for it in sets[s]), reverse=True)
        lo, hi = eq[f'interval_{s}']
        C.add(w, f'{s}: lower end of the fixed margins that declare {k} winners', lo, tol[k])
        C.add(w, f'{s}: upper end', hi, tol[k - 1])
    C.add(w, 'P3: declared by B_unknown', eq['declared_P3'], len(declared(p3, margin_of('B_unknown', tm))))
    d0 = declared(p1, margin_of('B=0', tm))
    cg = c['clean_gaps']
    C.add(w, 'P1 usual interval: clean gaps with an opposite declaration', cg['with_opposite'], len({(it['task'], it['B']) for it in d0 if opposite(it)}))
    C.add(w, 'P1 usual interval: clean gaps with a clear reversal', cg['with_clear_reversal'], len({(it['task'], it['B']) for it in d0 if opposite(it) and it['clean_clear']}))
    C.add(w, 'P1 B_unknown: clean gaps with a declaration', cg['with_B_unknown_declaration'], len({(t, b) for t, _, b in du}))

    cu = paper['curves']
    for row, want in cu['rows'].items():
        s, what = row.split()
        got = [judge(sets[s], fixed(b))[what] for b in cu['margins']]
        C.add(cu['where'], f'{row} at B = {cu["margins"][0]} to {cu["margins"][-1]}', want, got)

    c1, rows = paper['c1'], comp['main']['C1']
    inside = overlap = 0
    outside = []
    for x in rows:
        est, (lo, hi) = x['spillover']['estimate'], x['spillover']['interval']
        r_lo, r_hi = min(0.0, *comp['main']['spillovers'][x['task']].values()), max(0.0, *comp['main']['spillovers'][x['task']].values())
        printed = c1['tasks'][x['task']][x['model']]
        C.add(c1['where'], f"{x['task']} {x['model']}: spillover", printed.rstrip('*'), est)
        meets = lo <= r_hi + 1e-9 and hi >= r_lo - 1e-9
        C.add(c1['where'], f"{x['task']} {x['model']}: marked as outside the range", printed.endswith('*'), not meets)
        overlap += meets
        inside += r_lo - 1e-9 <= est <= r_hi + 1e-9
        if not meets:
            outside.append((x['task'], x['model'], max(r_lo - est, est - r_hi)))
    for task, want in c1['tasks'].items():
        s = comp['main']['spillovers'][task].values()
        C.add(c1['where'], f'{task}: lower end of the range', want['range'][0], min(0.0, *s))
        C.add(c1['where'], f'{task}: upper end of the range', want['range'][1], max(0.0, *s))
    C.add(c1['where'], 'intervals that overlap their range', c1['intervals_that_overlap'], overlap)
    C.add(c1['where'], 'point estimates inside their range', c1['points_inside'], inside)
    for (task, model, d), got in zip(c1['outside'], outside):
        C.add(c1['where'], f'{task} {model}: distance from the range', d, got[2] if (task, model) == got[:2] else None)
    C.add(c1['where'], 'intervals outside their range', len(c1['outside']), len(outside))


def from_reruns(paper, exploratory, C):
    """E7 to E12 of Online Appendix E, from the reruns."""
    def rerun(k):
        return json.loads((exploratory / f'E{k}' / 'evidence' / f'hubble_comparison_v01_exploratory_e{k}_v01' / f'E{k}_RESULT.json').read_text(encoding='utf-8'))
    groups = ('all_models', 'without_models_not_passed')
    e7, p7 = rerun(7), paper['e7']
    for g in groups:
        for row, want in p7[g].items():
            s, rule = row.split(' ', 1)
            C.add(p7['where'], f'{g} {row}', want, [e7[g][s][rule][c] for c in p7['columns']])
    e8, p8 = rerun(8), paper['e8']
    for g in groups:
        for row, want in p8[g].items():
            got = e8[g][row]
            C.add(p8['where'], f'{g} {row}: declarations kept', want['kept'], [got['declared_by_eps'][x] for x in p8['eps']])
            for name, printed in zip(('min', 'median', 'max'), want['eps_crit_percent']):
                C.add(p8['where'], f'{g} {row}: eps_crit, {name} (%)', printed, 100 * got[f'eps_crit_{name}'])
    e9, p9 = rerun(9), paper['e9']
    for g in groups:
        for s, want in p9[g].items():
            got = e9[g][s]
            C.add(p9['where'], f'{g} {s}: {p9["columns"]}', want, [got['asymmetric']['declared'], got['asymmetric'].get('opposite'), got['B_t']['declared']])
    e10, p10 = rerun(10), paper['e10']
    for name, want in p10['sets'].items():
        got = e10['sets'][name]
        a, low = got['all_three_criteria'], got.get('lowest_opposite_share')
        C.add(p10['where'], f'{name}: comparisons', want['n'], got['n'])
        C.add(p10['where'], f'{name}: most declarations (opposite) that meet all three criteria', want['all_three'], [a['declared'], a['opposite']] if a else None)
        if want['lowest_share'] or (not want['all_three']):
            C.add(p10['where'], f'{name}: lowest share of opposite declarations', want['lowest_share'], low['counts'][0] if low else None)
        C.add(p10['where'], f'{name}: most declarations with no opposite one', want['no_opposite'], got['no_opposite_with_coverage']['declared'])
        C.add(p10['where'], f'{name}: range margins', want['range'], {k: [v['declared'], v['opposite']] for k, v in got['range_margins'].items()})
    win, want = e10['sets']['P1']['window'], p10['window_P1']
    C.add(p10['where'], 'P1: margin from which coverage and declaration rate hold', want['from'], win['coverage_and_rate_hold_from']['lower'])
    C.add(p10['where'], 'P1: declarations there', want['declared'], win['coverage_and_rate_hold_from']['declared'])
    C.add(p10['where'], 'P1: margin up to which they hold', want['to'], win['to']['upper'])
    C.add(p10['where'], 'P1: opposite declarations in the whole window', want['opposite_throughout'], len(win['opposite_declarations_in_the_whole_window']))
    e11, p11 = rerun(11), paper['e11']
    tasks = {r['panel']: r for r in e11['hubble']['tasks']}
    for name, want in p11['tasks'].items():
        got = tasks[name]
        C.add(p11['where'], f'{name}: pairs, beyond the margin, at most, beyond without zero', [want[k] for k in ('pairs', 'beyond', 'at_most', 'beyond_without_zero')],
              [got[k] for k in ('pairs', 'beyond', 'at_most', 'beyond_without_zero')])
        C.add(p11['where'], f'{name}: shared configuration', [want['shared'][0]] if want['shared'] else [], got['shared'])
        if want['shared']:
            C.add(p11['where'], f'{name}: its spillover', want['shared'][1], got['shared_spillover'][0])
    for name, want in p11['domains'].items():
        got = e11['forecasting']['domains'][name]
        C.add(p11['where'], f'{name}: {sorted(want)}', [want[k] for k in sorted(want)], [got[k] for k in sorted(want)])
    tot = e11['hubble']['total']
    C.add(p11['where'], 'Hubble: pairs, beyond the margin, declared among these, against the clean gap', [p11['pairs'], p11['beyond'], p11['beyond_and_declared'], 0],
          [tot[k] for k in ('pairs', 'beyond', 'beyond_and_declared', 'declared_against_the_clean_gap')])
    sim = {(r['n'], r['distribution']): r for r in e11['simulation']['rows']}
    s11 = p11['simulation']
    for name in ('normal', 'cauchy'):
        for n, printed, bound in zip(s11['n'], s11[name], s11['bound']):
            C.add(p11['where'], f'simulated probability, {name}, n={n}', printed, sim[(n, name)]['probability'])
            if name == 'normal':
                C.add(p11['where'], f'bound at n={n}', bound, sim[(n, name)]['bound'])
    C.add(p11['where'], 'panels for each n', s11['panels'], sim[(38, 'normal')]['panels'])
    C.add(p11['where'], 'enumerated and random panels within the bound', True, e11['checks']['enumeration_and_random_panels_within_the_bound'])
    e12, p12 = rerun(12), paper['e12']
    main = e12['forecasting']['main']
    pick = lambda g: [g['n'], [g['usual_declared'], g['usual_opposite']], [g['range_declared'], g['range_opposite']], g['covered'], g['within']]
    for row, want in p12['rows'].items():
        got = main['all'] if row == 'all' else main['domains'][row.rsplit(' ', 1)[0]][row.rsplit(' ', 1)[1] + '_exposed']
        C.add(p12['where'], f'{row}: n, usual interval, range margin, covered, within', [want[k] for k in ('n', 'usual', 'range', 'covered', 'within')], pick(got))
    C.add(p12['where'], 'same-date control: usual interval, range margin', [p12['same_date_control']['usual'], p12['same_date_control']['range']],
          [main['same_date_control']['usual_declared'], main['same_date_control']['range_declared']])
    C.add(p12['where'], 'declarations with a spillover difference beyond the margin, opposite among these', [p12['declared_beyond_the_margin'], 0],
          [main['all']['declared_beyond_the_margin'], main['all']['declared_beyond_the_margin_opposite']])
    for setting in ('bootstrap_intervals', 'unscaled_error'):
        for name, want in p12[setting].items():
            got = e12['forecasting'][setting]['domains'][name]['all']
            C.add(p12['where'], f'{setting}, {name}: range margin, usual interval', want, [got['range_declared'], got['usual_declared']])
        C.add(p12['where'], f'{setting}: opposite declarations of the range margins', 0, e12['forecasting'][setting]['all']['range_opposite'])
    for name, want in p12['hubble'].items():
        got = e12['hubble'][name]
        two = got['two_left_out']
        C.add(p12['where'], f'Hubble {name}, two configurations left out: declared, opposite', [want['declared'], want['opposite']], [two['declared'], two['opposite']])
        if 'coverage' in want:
            C.add(p12['where'], f'Hubble {name}, two configurations left out: coverage', want['coverage'], two['coverage'])
        if 'margins_changed' in want:
            C.add(p12['where'], f'Hubble {name}: margins changed by leaving out the second', want['margins_changed'], got['margins_changed_by_the_second'])


def new_families(paper, C):
    """The test on new model families, counted again from the gap, interval and margin of each comparison."""
    folder = ROOT / 'evidence' / 'blind_families_v02' / 'analysis'
    def read(name):
        with open(folder / name, newline='', encoding='utf-8') as fh:
            return list(csv.DictReader(fh))
    p = paper['new_families']
    w = p['where']
    domain = {'Temperature stations': 'ghcn', 'Stream gauges': 'usgs', 'Both domains': None}
    sets = {}
    for s in ('S1', 'S2', 'S3'):
        sets[s] = []
        for r in read(f'{s}_COMPARISONS.csv'):
            lo, hi = json.loads(r['interval'])
            gap, clean, margin = float(r['gap']), float(r['clean_gap']), float(r['margin'])
            row = dict(domain=r['domain'], clean=clean, margin=margin)
            for rule, b in (('usual', 0.0), ('range', margin)):
                d = declaration(lo, hi, b) != 0
                row[rule] = (d, d and gap * clean < 0, lo - b <= clean <= hi + b)
            sets[s].append(row)
    for s, rows in p['sets'].items():
        for name, want in rows.items():
            x = [r for r in sets[s] if domain[name] in (None, r['domain'])]
            C.add(w, f'{s} {name}: comparisons', want['n'], len(x))
            for rule in ('usual', 'range'):
                dec, opp, cov = (sum(r[rule][i] for r in x) for i in range(3))
                C.add(w, f'{s} {name}, {rule}: declared, opposite', want[rule][:2], [dec, opp])
                C.add(w, f'{s} {name}, {rule}: coverage', want[rule][2], cov / len(x))
                if want[rule][3]:
                    j = dict(n=len(x), declared=dec, opposite=opp, coverage_evaluator_rate=cov / len(x), declaration_rate=dec / len(x))
                    C.add(w, f'{s} {name}, {rule}: judgement', want[rule][3], LETTER[classify(j, 'gap')['class_']])
    for s, want in p['given_up'].items():
        up = [r for r in sets[s] if r['usual'][0] and not r['range'][0]]
        C.add(w, f'{s}: declarations of the usual interval that the margin gives up, opposite among these', [want, 0], [len(up), sum(r['usual'][1] for r in up)])
    C.add(w, 'S1: median of the clean gap over the margin', p['clean_gap_over_margin_median'], statistics.median(abs(r['clean']) / r['margin'] for r in sets['S1']))
    spill = read('FAMILY_SPILLOVERS.csv')
    value = lambda r: float(r['spillover'])
    inside = [float(r['r_minus']) <= value(r) <= float(r['r_plus']) for r in spill]
    C.add(w, 'spillovers: all, below zero, inside the range', [p['spillovers'][k] for k in ('all', 'below_zero', 'inside')], [len(spill), sum(value(r) < 0 for r in spill), sum(inside)])
    q = paper['new_spillovers']
    designs = {'1/2, pooled with its complement': 'Z+Zc', '1/2, a second assignment': 'R', '1/4': 'Q', '1/8': 'L', '1/16': 'S', '1/16 in two strata': 'T'}
    family = {'Time-MoE': 'timemoe', 'Timer': 'timer', 'FlowState': 'flowstate', 't0-gamma': 't0gamma'}
    cell = {(r['domain'], r['design'], r['family']): r for r in spill}
    for name, rows in q['rows'].items():
        for label, printed in rows.items():
            some = cell[(domain[name], designs[label], 'timer')]
            C.add(q['where'], f'{name}, {label}: lower end of the range', printed[0], 1000 * float(some['r_minus']))
            for fam, v in zip(q['columns'][1:], printed[1:]):
                r = cell[(domain[name], designs[label], family[fam])]
                C.add(q['where'], f'{name}, {label}, {fam}: spillover', v.rstrip('*'), 1000 * value(r))
                C.add(q['where'], f'{name}, {label}, {fam}: marked as beyond the range', v.endswith('*'), value(r) < float(r['r_minus']))


def leaderboards(paper, C):
    """The table of tolerances, counted again from the gap and interval of each pair; the rank correlations and the
    items come from the frozen result, which holds the values that need the item-level data."""
    folder = ROOT / 'evidence' / 'leaderboard_tolerance_v01'
    p = paper['leaderboards']
    w, benches = p['where'], p['benchmarks'][:-1]
    frozen = json.loads((folder / 'LEADERBOARD_RESULT.json').read_text(encoding='utf-8'))['benchmarks']
    def read(name):
        with open(folder / name, newline='', encoding='utf-8') as fh:
            return [dict(r, gap=float(r['gap']), tol=max(0.0, float(r['lo']), -float(r['hi'])), top=int(r['rank_leader']) == 1) for r in csv.DictReader(fh)]
    adj, pairs = {b: read(f'LB_{b}_adjacent.csv') for b in benches}, {b: read(f'LB_{b}_pairs.csv') for b in benches}
    turned = {b: {(d['leader'], d['follower']) for d in frozen[b]['adjacent_reversed_on_rephrase_list']} for b in benches}
    adj['all'], pairs['all'] = [r for b in benches for r in adj[b]], [r for b in benches for r in pairs[b]]
    for b in benches:
        for r in adj[b]:
            r['turned'] = (r['leader'], r['follower']) in turned[b]
    tie = lambda r: abs(r['gap']) <= 1e-9
    def quantile(values, q):
        v = sorted(values)
        k = q * (len(v) - 1)
        i = int(k)
        return v[i] + (k - i) * (v[min(i + 1, len(v) - 1)] - v[i])
    holding = lambda rows, b: sum(r['tol'] > b + 1e-9 for r in rows)
    def value(name, b):
        a, q = adj[b], pairs[b]
        m = re.fullmatch(r'(.*), b=(\d(?:\.\d)?)', name)
        bias = float(m[2]) if m else None
        if name == 'Items':
            return sum(frozen[x]['items_used'] for x in benches) if b == 'all' else frozen[b]['items_used']
        if name == 'Score of the top model':
            return frozen[b]['top_score']
        if name == 'Neighbour gap, median':
            return quantile([r['gap'] for r in a], 0.5)
        if name.endswith('first and third quartiles'):
            return [quantile([r['gap'] for r in a], 0.25), quantile([r['gap'] for r in a], 0.75)]
        if m and m[1] == 'Neighbouring leads holding':
            return holding(a, bias)
        if m and m[1] == 'All leads holding (%)':
            return 100 * holding(q, bias) / len(q)
        if m and m[1] == 'Rivals of the top model':
            return sum(r['tol'] <= bias + 1e-9 for r in q if r['top'])
        if name.startswith('Spearman'):
            return frozen[b]['spearman_normal_rephrase']
        if name.startswith('Kendall'):
            return frozen[b]['kendall_tau_b_normal_rephrase']
        if name == 'Ties among neighbours':
            return sum(tie(r) for r in a)
        if name == 'Neighbouring leads reversed on paraphrases':
            return sum(r['turned'] for r in a if not tie(r))
        if name == 'Ties falling the other way on paraphrases':
            return sum(r['turned'] for r in a if tie(r))
        if name.startswith('Leads with '):
            group = [r for r in a if not tie(r) and (r['tol'] <= 1e-9) == ('zero' in name)]
            return f"{sum(r['turned'] for r in group)} of {len(group)}"
        raise ValueError(name)
    for name, *cells in p['rows']:
        for b, printed in zip(p['benchmarks'], cells):
            if not printed:
                continue
            got = value(name, b)
            if isinstance(got, list):
                for part, x in zip(printed.split(', '), got):
                    C.add(w, f'{name}, {b}', part, x)
            elif isinstance(got, int):
                C.add(w, f'{name}, {b}', int(printed.replace(',', '')), got)
            else:
                C.add(w, f'{name}, {b}', printed, got)
    C.add(w, 'neighbouring comparisons, intervals that contain zero', [p['neighbours'], p['intervals_containing_zero']], [len(adj['all']), len(adj['all']) - holding(adj['all'], 0.0)])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--recomputed', type=Path, default=ROOT / 'outputs' / 'spillcheck_reproduce' / 'HUBBLE_INTERVALS_RECOMPUTED.json')
    ap.add_argument('--exploratory', type=Path, default=ROOT / 'outputs' / 'exploratory')
    ap.add_argument('--out', type=Path, default=ROOT / 'outputs' / 'PAPER_NUMBERS_CHECK.json')
    a = ap.parse_args(argv)
    paper = json.loads((ROOT / 'tools' / 'paper_numbers_v02.json').read_text(encoding='utf-8'))
    rec = json.loads(a.recomputed.read_text(encoding='utf-8'))
    comp = rec['comparisons']
    tabs = {v: table(comp[v]['spillovers'], v) for v in ('main', 'without', 'acc_mutual_info')}
    C = Checks()

    # abstract and text: P1 to P3 of the main metric
    p1, p2, p3 = comp['main']['P1'], comp['main']['P2'], comp['main']['P3']
    tm = tabs['main']
    ab, w = paper['abstract'], paper['abstract']['where']
    d0 = declared(p1, margin_of('B=0', tm))
    opp0 = [it for it in d0 if it['gap']['estimate'] * it['clean_gap']['estimate'] < 0]
    d3 = declared(p1, margin_of('B=3', tm))
    opp3 = [it for it in d3 if it['gap']['estimate'] * it['clean_gap']['estimate'] < 0]
    du = declared(p1, margin_of('B_unknown', tm))
    C.add(w, 'P1 comparisons', ab['P1_comparisons'], len(p1))
    C.add(w, 'P1 usual interval: declared', ab['P1_B0_declared'], len(d0))
    C.add(w, 'P1 usual interval: opposite', ab['P1_B0_opposite'], len(opp0))
    C.add(w, 'P1 usual interval: clear reversals', ab['P1_B0_clear_reversals'], sum(bool(it['clean_clear']) for it in opp0))
    C.add(w, 'P1 B=3: declared', ab['P1_B3_declared'], len(d3))
    C.add(w, 'P1 B=3: opposite', ab['P1_B3_opposite'], len(opp3))
    C.add(w, 'P1 B_unknown: declared', ab['P1_Bunknown_declared'], len(du))
    C.add(w, 'P1 B_unknown: opposite', ab['P1_Bunknown_opposite'],
          sum(it['gap']['estimate'] * it['clean_gap']['estimate'] < 0 for it in du))
    C.add(w, 'P1 B_unknown: smallest |clean gap| declared', ab['P1_Bunknown_smallest_abs_clean_gap'],
          min(abs(it['clean_gap']['estimate']) for it in du))
    tx, w = paper['text'], paper['text']['where']
    C.add(w, 'P2 comparisons', tx['P2_comparisons'], len(p2))
    C.add(w, 'P2 usual interval: declared', tx['P2_B0_declared'], len(declared(p2, margin_of('B=0', tm))))
    C.add(w, 'P1 usual interval: every opposite declaration has |clean gap| < 3',
          tx['P1_B0_opposite_all_with_abs_clean_gap_below_3'], all(abs(it['clean_gap']['estimate']) < 3 for it in opp0))
    C.add(w, 'P1 B=3: every opposite declaration has |clean gap| < 3',
          tx['P1_B3_opposite_all_with_abs_clean_gap_below_3'], all(abs(it['clean_gap']['estimate']) < 3 for it in opp3))
    C.add(w, 'P1 usual interval: intervals that contain the clean gap', tx['P1_B0_intervals_containing_the_clean_gap'],
          sum(it['gap']['interval'][0] <= it['clean_gap']['estimate'] <= it['gap']['interval'][1] for it in p1))
    d30 = declared(p3, margin_of('B=0', tm))
    o30 = [it for it in d30 if it['gap']['estimate'] * it['clean_gap']['estimate'] < 0]
    for name, want, got in zip(('declared', 'opposite', 'clear reversals'), tx['P3_B0_declared_opposite_clear'],
                               (len(d30), len(o30), sum(bool(it['clean_clear']) for it in o30))):
        C.add(w, f'P3 usual interval: {name}', want, got)

    # Table 4
    for task, want in paper['table4']['tasks'].items():
        m = tm.get(task)
        for cfg, v in want['spillovers'].items():
            C.add(paper['table4']['where'], f'{task} {cfg}: spillover', v, comp['main']['spillovers'][task][cfg])
        C.add(paper['table4']['where'], f'{task}: B_t', want['B_t'], m.B_t)
        C.add(paper['table4']['where'], f'{task}: B_unknown', want['B_unknown'], m.B_unknown)

    # Table 5
    t5 = paper['table5']
    for variant, sets in ((k, v) for k, v in t5.items() if k != 'where'):
        key = VARIANT.get(variant, variant)
        for s, rules in sets.items():
            items = comp[key][s]
            C.add(t5['where'], f'{variant} {s}: n', rules['n'], len(items))
            for rule, want in ((r, v) for r, v in rules.items() if r != 'n'):
                j = judge(items, margin_of(rule, tabs[key]))
                C.add(t5['where'], f'{variant} {s} {rule}: declared', want['declared'], j['declared'])
                if 'opposite' in want:
                    C.add(t5['where'], f'{variant} {s} {rule}: opposite', want['opposite'], j['opposite'])
                if 'coverage' in want:
                    C.add(t5['where'], f'{variant} {s} {rule}: coverage', want['coverage'], j['coverage_evaluator_rate'])
                if 'judgement' in want:
                    cls = classify(j, 'gap' if s in ('P1', 'P3') else 'zero')['class_']
                    C.add(t5['where'], f'{variant} {s} {rule}: judgement', want['judgement'], LETTER.get(cls, cls))

    # Figure 4
    f4 = paper['figure4']
    for rule in ('B=0', 'B_unknown'):
        m = margin_of(rule, tm)
        counts = {}
        for it in p1:
            o = outcome(it, m(it))
            counts[o] = counts.get(o, 0) + 1
        for k, want in f4[rule].items():
            C.add(f4['where'], f'{rule}: {k}', want, counts.get(k, 0))
        C.add(f4['where'], f'{rule}: no other outcome', True, set(counts) <= set(f4[rule]))

    # Table 6: the SpillCheck example, clean gaps from the recomputed P1
    t6 = paper['table6']
    ex = ROOT / 'software' / 'spillcheck_v01' / 'examples' / 'popqa'
    scores, units = read_scores(ex / 'scores.csv')
    exposure = read_exposure(ex / 'exposure.csv')
    know = Knowledge(True, 'insertion records of the suite')
    cal = load_calibration('hubble-v1')
    by_key = {(it['task'], it['A'], it['B']): it for it in p1}
    for row in t6['rows']:
        r = compare(scores, row['a'], row['b'], task='popqa', exposure=exposure, units=units, knowledge=know,
                    calibration=cal, seed=20261219)
        n = row['comparison']
        C.add(t6['where'], f'{n}: B_unknown', t6['B_unknown'], r.margin)
        C.add(t6['where'], f'{n}: gap', row['gap'], r.gap)
        C.add(t6['where'], f'{n}: lower end', row['interval'][0], r.interval[0])
        C.add(t6['where'], f'{n}: upper end', row['interval'][1], r.interval[1])
        C.add(t6['where'], f'{n}: B_crit', row['B_crit'], r.tolerance)
        dec = 'none' if r.decision.startswith('unresolved') else r.decision.replace(' ahead', '')
        C.add(t6['where'], f'{n}: declaration', row['declaration'], dec)
        C.add(t6['where'], f'{n}: clean gap', row['clean_gap'], by_key[('popqa_hubble', row['A'], row['B'])]['clean_gap']['estimate'])
        C.add(t6['where'], f'{n}: retained items', t6['retained_items'], r.retained)

    # Section 6.4: comparisons whose estimated spillover difference lies within the margin, where the widened interval
    # contains the clean estimate and a declaration takes the clean sign by construction, and those outside it
    cp = paper['construction']
    holds = lambda it, m: abs(it['bias']['estimate']) <= m(it) + 1e-9
    for key, (want, n) in cp['condition_holds'].items():
        s, rule = key.split(' ', 1)
        m, items = margin_of(rule, tm), comp['main'][s]
        C.add(cp['where'], f'{s} {rule}: comparisons', n, len(items))
        C.add(cp['where'], f'{s} {rule}: estimated spillover difference within the margin', want, sum(holds(it, m) for it in items))
    for key, want in ((k, v) for k, v in cp.items() if k.startswith('outside_')):
        _, s, rule = key.split('_', 2)
        m = margin_of(rule, tm)
        out = [it for it in comp['main'][s] if not holds(it, m)]
        dec = [it for it in out if declaration(*it['gap']['interval'], m(it)) != 0]
        got = dict(comparisons=len(out), declared=len(dec),
                   declared_in_clean_direction=sum(it['gap']['estimate'] * it['clean_gap']['estimate'] > 0 for it in dec),
                   widened_interval_covers_clean_gap=sum(it['gap']['interval'][0] - m(it) <= it['clean_gap']['estimate']
                                                         <= it['gap']['interval'][1] + m(it) for it in out))
        for f, v in want.items():
            C.add(cp['where'], f'{s} {rule}, outside the condition: {f}', v, got[f])

    # E5: the rerun, and the same counts from the recomputed intervals
    e5p = paper['e5']
    e5 = json.loads((a.exploratory / E5_DIR / 'E5_RESULT.json').read_text(encoding='utf-8'))
    for group in ('all_models', 'without_models_not_passed'):
        for key, want in e5p[group].items():
            if isinstance(want, dict):
                for f, v in want.items():
                    C.add(e5p['where'], f'E5 {group} {key}: {f}', v, e5[group][key].get(f))
            else:
                C.add(e5p['where'], f'E5 {group} {key}', want, e5[group][key])
    big = [it for it in d0 if abs(it['gap']['estimate']) >= 3 - 1e-9]
    big_opp = [it for it in big if it['gap']['estimate'] * it['clean_gap']['estimate'] < 0]
    C.add(e5p['where'], 'E5 from the recomputed intervals: declared with |gap| >= 3', e5p['all_models']['3_or_more']['declared'], len(big))
    C.add(e5p['where'], 'E5 from the recomputed intervals: opposite', e5p['all_models']['3_or_more']['opposite'], len(big_opp))
    C.add(e5p['where'], 'E5 from the recomputed intervals: clear reversals', e5p['all_models']['3_or_more']['clear_reversals'],
          sum(bool(it['clean_clear']) for it in big_opp))
    opp5 = [(o['task'], o['A'], o['B']) for o in e5['all_models']['opposite_with_abs_gap_3_or_more']]
    by_task = {}
    for t, _, _ in opp5:
        by_task[t] = by_task.get(t, 0) + 1
    for t, want in e5p['opposite_3_or_more_by_task'].items():
        C.add(e5p['where'], f'E5 opposite at 3 points or more: {t}', want, by_task.get(t, 0))
    C.add(e5p['where'], 'E5 opposite at 3 points or more: other tasks', 0, sum(v for t, v in by_task.items() if t not in e5p['opposite_3_or_more_by_task']))
    gaps = {round(by_key[x]['clean_gap']['estimate'], 9) for x in opp5}
    C.add(e5p['where'], 'E5 opposite at 3 points or more: distinct clean gaps', e5p['opposite_3_or_more_distinct_clean_gaps'], len(gaps))
    groups = {}
    for t, _, b in opp5:
        groups.setdefault((t, b), []).append(by_key[(t, _, b)]['clean_gap']['estimate'])
    for t, b, gap, n in e5p['opposite_3_or_more_clean_gaps']:
        got = groups.get((t, b), [])
        C.add(e5p['where'], f'E5 opposite at 3 points or more, {t} against {b}: declarations', n, len(got))
        C.add(e5p['where'], f'E5 opposite at 3 points or more, {t} against {b}: clean gap', gap,
              got[0] if got and max(got) - min(got) < 1e-9 else None)
    C.add(e5p['where'], 'E5 opposite at 3 points or more: no other task and model', 0,
          sum(len(v) for k, v in groups.items() if [k[0], k[1]] not in [g[:2] for g in e5p['opposite_3_or_more_clean_gaps']]))
    cut = e5p['at_exactly_3_points']
    at3 = [it for it in d0 if abs(abs(it['gap']['estimate']) - 3) < 1e-9]
    C.add(e5p['where'], 'E5: declarations at exactly 3 points', 1, len(at3))
    C.add(e5p['where'], 'E5: the declaration at exactly 3 points (task, models, direction)', [cut['task'], cut['A'], cut['B'], cut['direction']],
          [at3[0]['task'], at3[0]['A'], at3[0]['B'], 'clean' if at3[0]['gap']['estimate'] * at3[0]['clean_gap']['estimate'] > 0 else 'opposite']
          if len(at3) == 1 else None)
    C.add(e5p['where'], 'E5: the rerun counts one comparison at the cut', 1, e5['all_models'].get('near_cut'))

    # E6: the rerun
    e6p = paper['e6']
    e6 = json.loads((a.exploratory / E6_DIR / 'E6_RESULT.json').read_text(encoding='utf-8'))
    for group in ('all_models', 'without_models_not_passed'):
        for key, want in e6p[group].items():
            if key == 'clear_reversals_by_task':
                got = e6[group][key]
                for t, v in want.items():
                    C.add(e6p['where'], f'E6 {group} clear changes on {t}', v, got.get(t))
                C.add(e6p['where'], f'E6 {group} clear changes on other tasks', 0, sum(v for t, v in got.items() if t not in want))
            else:
                C.add(e6p['where'], f'E6 {group} {key}', want, e6[group][key])
    C.add(e6p['where'], 'E6 every reversed correct order is against', e6p['breaks_all_against'],
          sorted({x[2] for x in e6['all_models']['deletion_breaks_list']})[0] if len({x[2] for x in e6['all_models']['deletion_breaks_list']}) == 1 else None)
    with open(a.exploratory / E6_DIR / 'E6_P1_all_models.csv', newline='', encoding='utf-8') as fh:
        clear6 = {(r['task'], r['A'], r['B']) for r in csv.DictReader(fh) if r['clear_reversal'] == 'True'}
    clear5 = set(opp5)
    C.add(e6p['where'], 'E6 clear changes that are also among the 17 of E5', e6p['overlap_with_e5'], len(clear6 & clear5))
    C.add(e6p['where'], 'E6 reversed correct orders (task, timing model)', sorted(map(list, e6p['breaks'])),
          sorted([x[0], x[1]] for x in e6['all_models']['deletion_breaks_list']))
    pe = [it for it in p1 if it['gap']['estimate'] * it['clean_gap']['estimate'] < 0]
    want_pe, want_clear = e6p['P1_point_estimates_opposite_and_against_a_clear_clean_order']
    C.add(e6p['where'], 'P1 pairs in the opposite order by point estimates', want_pe, len(pe))
    C.add(e6p['where'], 'P1 pairs in the opposite order by point estimates, against a clear clean order', want_clear,
          sum(bool(it['clean_clear']) for it in pe))
    C.add(ab['where'], 'E6 orders that deletion corrected', ab['E6_corrected'], e6['all_models']['deletion_corrects'])
    C.add(ab['where'], 'E6 correct orders that deletion reversed', ab['E6_reversed'], e6['all_models']['deletion_breaks'])
    ex6 = e6['example_piqa_H1_double_depth']
    for part, (est, lo, hi) in e6p['example_piqa_H1_double_depth'].items():
        C.add(e6p['where'], f'E6 PIQA example {part}: estimate', est, ex6[part]['estimate'])
        C.add(e6p['where'], f'E6 PIQA example {part}: lower end', lo, ex6[part]['interval'][0])
        C.add(e6p['where'], f'E6 PIQA example {part}: upper end', hi, ex6[part]['interval'][1])

    more_from_intervals(paper, comp, tabs, C)
    from_reruns(paper, a.exploratory, C)
    new_families(paper, C)
    leaderboards(paper, C)

    bad = [r for r in C.rows if not r['agrees']]
    out = dict(manuscript=paper['manuscript'], inputs=dict(recomputed=a.recomputed.name, recomputed_inputs=rec.get('inputs')),
               numbers=len(C.rows), agree=len(C.rows) - len(bad), differ=bad, checks=C.rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    groups = {}
    for r in C.rows:
        g = groups.setdefault(r['where'], [0, 0])
        g[0] += 1
        g[1] += r['agrees']
    for wh, (n, ok) in groups.items():
        print(f'{ok:4d} of {n:4d} agree   {wh}')
    for r in bad:
        print('DIFFERS:', r['where'], '|', r['name'], '| printed', r['printed'], '| recomputed', r['recomputed'])
    print(f'{len(C.rows) - len(bad)} of {len(C.rows)} checks agree ->', a.out)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
