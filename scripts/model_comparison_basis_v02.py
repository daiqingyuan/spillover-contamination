"""Phase-A basis for C1 and test sets P1 to P4 of the comparison design, version 2.

Version 1 (scripts/model_comparison_basis_v01.py) stays as written. This version
reads the same phase-A tables of evidence/model_comparison_v03, computes
everything version 1 computes (parts 1 and 2) and adds parts 3 to 5.

1. Left-out configuration (basis of C1): each configuration's spillover on each
   task against the range of 0 and the other five spillovers; point inside,
   interval meeting the range at full, three-quarter, half and zero half-width,
   whole interval inside, distance outside; the zero-gap counterpart of P4.
   The number of points inside follows from the signs alone: a configuration
   with the largest positive or the most negative spillover of a task lies
   outside the range of the others, and every other configuration lies inside.
2. The 30 comparisons of 1B/100B with the other five configurations (the clean
   gaps of P1), both exposed and with 1B/100B exposed against the clean other
   configuration, under 3 points, the conservative margin, the task margin and
   the margin for unknown exposure.
3. Margins with the two compared configurations left out of the calibration:
   the margin for unknown exposure (both exposed, 90 comparisons; one exposed,
   180) and the task margin (one exposed, 180); for one exposed also with only
   the exposed configuration left out. In-sample declarations of the margin for
   unknown exposure computed on all six configurations.
4. Narrower intervals. Phase B pairs every comparison over items; phase A pairs
   only the spillover of 1B/100B. The half-width of each gap is scaled by the
   ratio of the paired to the unpaired standard error of the 1B/100B spillover
   of its task, by one half and by zero; evaluator coverage at B = 3, B* (the
   smallest B on the grid 0, 0.5, ..., 12 with coverage of at least 90% and no
   opposite declaration) and declarations are computed again on the 90
   both-exposed comparisons and on the 30 comparisons of 1B/100B.
5. The conservative margin as the 95th percentile of |differential spillover|
   over the 90 both-exposed comparisons (numpy default, linear interpolation);
   the largest |differential spillover| of each task; points of the
   both-exposed curve at B = 0, 0.5, 3 and that percentile.

Rules: declare when |gap| > B + z * SE; opposite when declared with the sign
opposite to the clean gap; evaluator coverage when |gap - clean gap| <= B + z * SE;
coverage of the bias when |gap - clean gap| <= B + z * SE of (gap - clean gap);
recovered when the clean order is clear (|clean gap| > z * SE of the clean gap)
and the declaration has its sign. Standard errors are those of the phase-A
tables: paired over items for 1B/100B, unpaired for the other configurations.

Usage: python3 -I -B scripts/model_comparison_basis_v02.py
Writes evidence/model_comparison_basis_v02/BASIS.json and refuses to
overwrite it.
"""

import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = 'evidence/model_comparison_v03/HUBBLE_MODELS.csv'
PAIRS = 'evidence/model_comparison_v03/HUBBLE_PAIRS.csv'
SUMMARIES = 'evidence/model_comparison_v03_summaries/SUMMARIES.json'
OUT = ROOT / 'evidence' / 'model_comparison_basis_v02' / 'BASIS.json'
REF = '1B/100B'
WIDTHS = (1.0, 0.75, 0.5, 0.0)
GRID = [0.5 * k for k in range(25)]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_csv(rel):
    with open(ROOT / rel, newline='') as handle:
        return list(csv.DictReader(handle))


def calibration_range(values):
    return min(0.0, min(values)), max(0.0, max(values))


def width_key(width):
    return 'meets_range_at_half_width_%s' % width


COUNT_KEYS = (['point_inside', 'interval_inside'] + [width_key(w) for w in WIDTHS]
              + ['zero_gap_declared_task_margin', 'zero_gap_declared_unknown_margin'])


def left_out_cells(sig, sse, configs, tasks, z):
    cells = []
    for config in configs:
        for task in tasks:
            others = [sig[(o, task)] for o in configs if o != config]
            low, high = calibration_range(others)
            s, e = sig[(config, task)], sse[(config, task)]
            if s > high:
                dist = s - high
            elif s < low:
                dist = low - s
            else:
                dist = 0.0
            cell = {
                'config': config, 'task': task, 'size': '8B' if config.startswith('8B') else '1B',
                'spillover': s, 'se': e, 'range_low': low, 'range_high': high,
                'point_inside': low <= s <= high,
                'interval_inside': (s - z * e >= low) and (s + z * e <= high),
                'distance_outside': dist, 'distance_outside_in_se': dist / e,
                'task_margin_of_others': max(abs(v) for v in others),
                'unknown_margin_of_others': high - low,
            }
            for width in WIDTHS:
                cell[width_key(width)] = (s - width * z * e <= high) and (s + width * z * e >= low)
            cell['zero_gap_declared_task_margin'] = abs(s) > cell['task_margin_of_others'] + z * e
            cell['zero_gap_declared_unknown_margin'] = abs(s) > cell['unknown_margin_of_others'] + z * e
            cells.append(cell)
    return cells


def counts(cells):
    out = {'n': len(cells)}
    for key in COUNT_KEYS:
        out[key] = sum(1 for c in cells if c[key])
    return out


def task_margins(sig, configs, tasks):
    task_margin, unknown = {}, {}
    for task in tasks:
        values = [sig[(c, task)] for c in configs]
        task_margin[task] = max(abs(v) for v in values)
        low, high = calibration_range(values)
        unknown[task] = high - low
    return task_margin, unknown


def judge(items, margin_of, z, tasks, scale=None):
    """margin_of(item) gives B; scale[task] multiplies z * SE of the gap."""
    out = {'n': len(items), 'declared': 0, 'declared_same_sign': 0, 'opposite': 0,
           'coverage_evaluator': 0, 'coverage_of_bias': 0, 'clean_order_clear': 0, 'recovered': 0,
           'declared_by_task': {t: 0 for t in tasks}}
    for item in items:
        b = margin_of(item)
        f = 1.0 if scale is None else scale[item['task']]
        half = f * z * item['gap_se']
        declared = abs(item['gap']) > b + half
        out['declared'] += int(declared)
        out['declared_same_sign'] += int(declared and item['gap'] * item['clean_gap'] > 0)
        out['opposite'] += int(declared and item['gap'] * item['clean_gap'] < 0)
        out['coverage_evaluator'] += int(abs(item['gap'] - item['clean_gap']) <= b + half)
        out['coverage_of_bias'] += int(abs(item['gap'] - item['clean_gap']) <= b + z * item['bias_se'])
        out['clean_order_clear'] += int(item['clean_clear'])
        out['recovered'] += int(item['clean_clear'] and declared and item['gap'] * item['clean_gap'] > 0)
        out['declared_by_task'][item['task']] += int(declared)
    return out


def b_star(items, z, tasks, scale=None):
    for b in GRID:
        res = judge(items, lambda item, b=b: b, z, tasks, scale)
        if res['opposite'] == 0 and res['coverage_evaluator'] >= 0.9 * res['n']:
            return b
    return None


def build_items(pairs, sig, sse, z):
    both, one = [], []
    for r in pairs:
        task = r['task']
        clean_gap = float(r['clean_gap'])
        clear = r['clean_gap_clear'] == 'True'
        assert clear == (abs(clean_gap) > z * float(r['clean_gap_se']))
        gap = float(r['gap_after_deletion'])
        assert abs(gap - clean_gap - float(r['differential_spillover'])) < 1e-9
        both.append({'task': task, 'A': r['A'], 'B': r['B'], 'gap': gap,
                     'gap_se': float(r['gap_after_deletion_se']), 'clean_gap': clean_gap, 'clean_clear': clear,
                     'bias': float(r['differential_spillover']), 'bias_se': float(r['differential_spillover_se'])})
        for exposed, clean, key in ((r['A'], r['B'], 'A_exposed_B_clean'), (r['B'], r['A'], 'A_clean_B_exposed')):
            g = float(r[key])
            assert abs(abs(g - clean_gap) - abs(sig[(exposed, task)])) < 1e-9
            one.append({'task': task, 'A': r['A'], 'B': r['B'], 'exposed': exposed, 'clean': clean, 'gap': g,
                        'gap_se': float(r[key + '_se']), 'clean_gap': clean_gap, 'clean_clear': clear,
                        'bias_se': sse[(exposed, task)]})
    return both, one


def main():
    if OUT.exists():
        sys.exit('%s exists; this script writes it once' % OUT.relative_to(ROOT))
    summaries = json.loads((ROOT / SUMMARIES).read_text())
    z = float(summaries['z975'])
    models = read_csv(MODELS)
    pairs = read_csv(PAIRS)
    configs = list(dict.fromkeys(r['config'] for r in models))
    tasks = list(dict.fromkeys(r['task'] for r in models))
    assert len(configs) == 6 and len(tasks) == 6 and len(models) == 36 and len(pairs) == 90
    sig = {(r['config'], r['task']): float(r['spillover']) for r in models}
    sse = {(r['config'], r['task']): float(r['spillover_se']) for r in models}
    model_row = {(r['config'], r['task']): r for r in models}
    assert model_row[(REF, tasks[0])]['se_kind'] == 'paired over items'

    # 1. left-out configuration
    cells = left_out_cells(sig, sse, configs, tasks, z)
    groups = {'all': cells, '1B': [c for c in cells if c['size'] == '1B'],
              '8B': [c for c in cells if c['size'] == '8B']}
    extremes = 0
    for task in tasks:
        values = [sig[(c, task)] for c in configs]
        extremes += int(max(values) > 0) + int(min(values) < 0)
    left_out = {
        'counts': {name: counts(sel) for name, sel in groups.items()},
        'by_task': {t: counts([c for c in cells if c['task'] == t]) for t in tasks},
        'points_outside_from_signs_alone': extremes,
        'not_meeting_range_at_full_width': [
            {k: c[k] for k in ('config', 'task', 'spillover', 'se', 'range_low', 'range_high')}
            for c in cells if not c[width_key(1.0)]],
        'point_outside_range': [
            {k: c[k] for k in ('config', 'task', 'spillover', 'distance_outside', 'distance_outside_in_se')}
            for c in cells if not c['point_inside']],
        'cells': cells,
    }
    assert left_out['counts']['all']['n'] - left_out['counts']['all']['point_inside'] == extremes

    both, one = build_items(pairs, sig, sse, z)
    assert len(both) == 90 and len(one) == 180
    task_six, unknown_six = task_margins(sig, configs, tasks)
    q95 = float(np.percentile([abs(i['bias']) for i in both], 95))

    # 2. the 30 comparisons of 1B/100B
    both30 = [i for i in both if REF in (i['A'], i['B'])]
    one30 = [i for i in one if i['exposed'] == REF]
    assert len(both30) == 30 and len(one30) == 30
    five = [c for c in configs if c != REF]
    task_five, unknown_five = task_margins(sig, five, tasks)
    fixed = {'B=3': lambda item: 3.0, 'B=95th percentile': lambda item: q95}
    counterpart = {
        'reference': REF,
        'both_exposed': {
            **{name: judge(both30, m, z, tasks) for name, m in fixed.items()},
            'unknown exposure, six configurations': judge(both30, lambda i: unknown_six[i['task']], z, tasks),
            'unknown exposure, five without 1B/100B': judge(both30, lambda i: unknown_five[i['task']], z, tasks)},
        'one_exposed_reference_exposed': {
            'B=3': judge(one30, fixed['B=3'], z, tasks),
            'task margin, six configurations': judge(one30, lambda i: task_six[i['task']], z, tasks),
            'task margin, five without 1B/100B': judge(one30, lambda i: task_five[i['task']], z, tasks),
            'unknown exposure, six configurations': judge(one30, lambda i: unknown_six[i['task']], z, tasks),
            'unknown exposure, five without 1B/100B': judge(one30, lambda i: unknown_five[i['task']], z, tasks)},
    }

    # 3. margins with compared configurations left out; in-sample declarations
    def left_out_margin(item, kind, leave):
        keep = [c for c in configs if c not in leave(item)]
        tm, um = task_margins(sig, keep, [item['task']])
        return (tm if kind == 'task' else um)[item['task']]
    pair_out = lambda item: (item['A'], item['B'])
    exposed_out = lambda item: (item['exposed'],)
    calibration = {
        'in_sample_six': {
            'both_exposed_unknown': judge(both, lambda i: unknown_six[i['task']], z, tasks),
            'one_exposed_unknown': judge(one, lambda i: unknown_six[i['task']], z, tasks),
            'one_exposed_task': judge(one, lambda i: task_six[i['task']], z, tasks)},
        'both_compared_left_out': {
            'both_exposed_unknown': judge(both, lambda i: left_out_margin(i, 'unknown', pair_out), z, tasks),
            'one_exposed_unknown': judge(one, lambda i: left_out_margin(i, 'unknown', pair_out), z, tasks),
            'one_exposed_task': judge(one, lambda i: left_out_margin(i, 'task', pair_out), z, tasks)},
        'exposed_left_out': {
            'one_exposed_unknown': judge(one, lambda i: left_out_margin(i, 'unknown', exposed_out), z, tasks),
            'one_exposed_task': judge(one, lambda i: left_out_margin(i, 'task', exposed_out), z, tasks)},
    }

    # 4. narrower intervals
    ratio = {}
    for task in tasks:
        row = model_row[(REF, task)]
        unpaired = math.sqrt(float(row['exposed_retained_se']) ** 2 + float(row['clean_retained_se']) ** 2)
        ratio[task] = sse[(REF, task)] / unpaired
    scales = {'unscaled': None, 'paired_to_unpaired_ratio_of_1B/100B': ratio,
              'half': {t: 0.5 for t in tasks}, 'zero': {t: 0.0 for t in tasks}}
    narrower = {'ratio_by_task': ratio, 'scenarios': {}}
    for name, scale in scales.items():
        narrower['scenarios'][name] = {
            'all_90_B=3': judge(both, fixed['B=3'], z, tasks, scale),
            'all_90_B_star': b_star(both, z, tasks, scale),
            'P1_counterpart_30_B=3': judge(both30, fixed['B=3'], z, tasks, scale),
            'P1_counterpart_30_unknown_six': judge(both30, lambda i: unknown_six[i['task']], z, tasks, scale),
            'P3_counterpart_30_task_six': judge(one30, lambda i: task_six[i['task']], z, tasks, scale),
            'P3_counterpart_30_unknown_six': judge(one30, lambda i: unknown_six[i['task']], z, tasks, scale),
        }

    # 5. conservative margin, largest differential spillover, curve points
    largest = {t: max(abs(i['bias']) for i in both if i['task'] == t) for t in tasks}
    curve = {('B=%r' % b): judge(both, lambda item, b=b: b, z, tasks) for b in (0.0, 0.5, 3.0, q95)}

    result = {
        'id': 'model_comparison_basis_v02',
        'written_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'python': sys.version.split()[0],
        'numpy': np.__version__,
        'script': 'scripts/model_comparison_basis_v02.py',
        'script_sha256': sha256(Path(__file__).resolve()),
        'inputs': {rel: sha256(ROOT / rel) for rel in (MODELS, PAIRS, SUMMARIES)},
        'z975': z,
        'margins': {'task_margin_six': task_six, 'unknown_exposure_six': unknown_six,
                    'task_margin_five_without_1B/100B': task_five,
                    'unknown_exposure_five_without_1B/100B': unknown_five,
                    'conservative_95th_percentile': q95,
                    'largest_abs_differential_spillover_by_task': largest},
        'left_out_configuration': left_out,
        'phase_a_counterpart_of_P1_P3': counterpart,
        'calibration_left_out': calibration,
        'narrower_intervals': narrower,
        'both_exposed_curve_points': curve,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'x') as handle:
        json.dump(result, handle, indent=1)
        handle.write('\n')

    keys = ('n', 'declared', 'declared_same_sign', 'opposite', 'coverage_evaluator', 'coverage_of_bias',
            'clean_order_clear', 'recovered')
    short = lambda res: {k: res[k] for k in keys}
    print('q95', q95, 'largest', {t: round(v, 4) for t, v in largest.items()})
    print('points outside from signs', extremes, left_out['counts']['all'])
    for part, block in calibration.items():
        for name, res in block.items():
            print(part, name, short(res))
    print('ratio', {t: round(v, 4) for t, v in ratio.items()})
    for name, sc in narrower['scenarios'].items():
        print(name, 'B*', sc['all_90_B_star'], 'all90 B=3', short(sc['all_90_B=3']))
        for key in ('P1_counterpart_30_B=3', 'P1_counterpart_30_unknown_six', 'P3_counterpart_30_task_six',
                    'P3_counterpart_30_unknown_six'):
            print('   ', key, short(sc[key]))
    for name, res in curve.items():
        print('curve', name, short(res))
    print('wrote', OUT.relative_to(ROOT), sha256(OUT))


if __name__ == '__main__':
    main()
