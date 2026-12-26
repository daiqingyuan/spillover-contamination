"""Phase-A basis for proposition C1 and test sets P1 and P3 of the comparison design.

Reads the phase-A tables of evidence/model_comparison_v03 (six Hubble
configurations, six tasks) and computes two things.

1. Left-out configuration (basis of C1). For each configuration and task, the
   spillover is set against the calibration range of the other five
   configurations, [min(0, others), max(0, others)]: whether the point estimate
   lies in the range; whether its 95% interval meets the range at full,
   three-quarter, half and zero half-width; whether the whole interval lies in
   the range; and the distance outside the range, in points and in standard
   errors. Counts are given for all configurations, for the four 1B and the two
   8B configurations, and by task. The same cells give the zero-gap counterpart
   of P4: a declaration with the task margin or the margin for unknown
   exposure of the other five configurations.

2. The phase-A counterpart of P1 and P3: the 30 comparisons of 1B/100B with
   the other five configurations (5 x 6 tasks). In P1 the clean gaps are these
   30 clean gaps, and only the spillover of the exposed 1B/100B model changes.
   Both exposed: the gap after deletion. One exposed: 1B/100B exposed against
   the clean other configuration. Margins: 3 and 5.96 points, the task margin
   (largest absolute spillover of the task) and the margin for unknown exposure
   (width of the range of 0 and the spillovers of the task), each computed on
   all six configurations and on the five without 1B/100B.

Rules, as in the design: declare when |gap| > B + z * SE; a declaration is
opposite when its sign differs from the clean gap; evaluator coverage holds
when |gap - clean gap| <= B + z * SE; coverage of the bias holds when
|gap - clean gap| <= B + z * SE of (gap - clean gap); a comparison is recovered
when its clean order is clear (|clean gap| > z * SE of the clean gap) and it is
declared in that direction. Standard errors are those of the phase-A tables:
paired over items for 1B/100B, unpaired for the other configurations.

Usage: python3 -I -B scripts/model_comparison_basis_v01.py
Writes evidence/model_comparison_basis_v01/BASIS.json and refuses to
overwrite it.
"""

import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = 'evidence/model_comparison_v03/HUBBLE_MODELS.csv'
PAIRS = 'evidence/model_comparison_v03/HUBBLE_PAIRS.csv'
SUMMARIES = 'evidence/model_comparison_v03_summaries/SUMMARIES.json'
OUT = ROOT / 'evidence' / 'model_comparison_basis_v01' / 'BASIS.json'
REF = '1B/100B'
WIDTHS = (1.0, 0.75, 0.5, 0.0)
FIXED = (3.0, 5.96)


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
                'config': config,
                'task': task,
                'size': '8B' if config.startswith('8B') else '1B',
                'spillover': s,
                'se': e,
                'range_low': low,
                'range_high': high,
                'point_inside': low <= s <= high,
                'interval_inside': (s - z * e >= low) and (s + z * e <= high),
                'distance_outside': dist,
                'distance_outside_in_se': dist / e,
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


def margins(sig, configs, tasks):
    task_margin, unknown = {}, {}
    for task in tasks:
        values = [sig[(c, task)] for c in configs]
        task_margin[task] = max(abs(v) for v in values)
        low, high = calibration_range(values)
        unknown[task] = high - low
    return task_margin, unknown


def judge(items, margin, z, tasks):
    out = {'n': len(items), 'declared': 0, 'opposite': 0, 'coverage_evaluator': 0,
           'coverage_of_bias': 0, 'clean_order_clear': 0, 'recovered': 0,
           'declared_by_task': {t: 0 for t in tasks}}
    for item in items:
        b = margin[item['task']]
        declared = abs(item['gap']) > b + z * item['gap_se']
        out['declared'] += int(declared)
        out['opposite'] += int(declared and item['gap'] * item['clean_gap'] < 0)
        out['coverage_evaluator'] += int(abs(item['gap'] - item['clean_gap']) <= b + z * item['gap_se'])
        out['coverage_of_bias'] += int(abs(item['gap'] - item['clean_gap']) <= b + z * item['bias_se'])
        out['clean_order_clear'] += int(item['clean_clear'])
        out['recovered'] += int(item['clean_clear'] and declared and item['gap'] * item['clean_gap'] > 0)
        out['declared_by_task'][item['task']] += int(declared)
    return out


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
    assert REF in configs
    sig = {(r['config'], r['task']): float(r['spillover']) for r in models}
    sse = {(r['config'], r['task']): float(r['spillover_se']) for r in models}
    se_kind = {r['config']: r['se_kind'] for r in models}

    cells = left_out_cells(sig, sse, configs, tasks, z)
    groups = {'all': cells,
              '1B': [c for c in cells if c['size'] == '1B'],
              '8B': [c for c in cells if c['size'] == '8B']}
    left_out = {
        'counts': {name: counts(sel) for name, sel in groups.items()},
        'by_task': {t: counts([c for c in cells if c['task'] == t]) for t in tasks},
        'not_meeting_range_at_full_width': [
            {k: c[k] for k in ('config', 'task', 'spillover', 'se', 'range_low', 'range_high')}
            for c in cells if not c[width_key(1.0)]],
        'point_outside_range': [
            {k: c[k] for k in ('config', 'task', 'spillover', 'distance_outside', 'distance_outside_in_se')}
            for c in cells if not c['point_inside']],
        'cells': cells,
    }

    rows = [r for r in pairs if REF in (r['A'], r['B'])]
    assert len(rows) == 30
    both, one = [], []
    for r in rows:
        task = r['task']
        other = r['B'] if r['A'] == REF else r['A']
        clean_gap = float(r['clean_gap'])
        clear = r['clean_gap_clear'] == 'True'
        assert clear == (abs(clean_gap) > z * float(r['clean_gap_se']))
        gap = float(r['gap_after_deletion'])
        assert abs(gap - clean_gap - float(r['differential_spillover'])) < 1e-9
        both.append({'task': task, 'other': other, 'gap': gap,
                     'gap_se': float(r['gap_after_deletion_se']), 'clean_gap': clean_gap,
                     'clean_clear': clear, 'bias_se': float(r['differential_spillover_se'])})
        if r['A'] == REF:
            g, g_se = float(r['A_exposed_B_clean']), float(r['A_exposed_B_clean_se'])
        else:
            g, g_se = float(r['A_clean_B_exposed']), float(r['A_clean_B_exposed_se'])
        assert abs(abs(g - clean_gap) - abs(sig[(REF, task)])) < 1e-9
        one.append({'task': task, 'other': other, 'gap': g, 'gap_se': g_se, 'clean_gap': clean_gap,
                    'clean_clear': clear, 'bias_se': sse[(REF, task)]})

    task_six, unknown_six = margins(sig, configs, tasks)
    five = [c for c in configs if c != REF]
    task_five, unknown_five = margins(sig, five, tasks)
    fixed = {('B=%s' % b): {t: b for t in tasks} for b in FIXED}
    both_rules = dict(fixed)
    both_rules['unknown exposure, six configurations'] = unknown_six
    both_rules['unknown exposure, five without 1B/100B'] = unknown_five
    one_rules = {'B=3.0': fixed['B=3.0']}
    one_rules['task margin, six configurations'] = task_six
    one_rules['task margin, five without 1B/100B'] = task_five
    one_rules['unknown exposure, six configurations'] = unknown_six
    one_rules['unknown exposure, five without 1B/100B'] = unknown_five
    counterpart = {
        'reference': REF,
        'margins': {'task margin, six': task_six, 'task margin, five': task_five,
                    'unknown exposure, six': unknown_six, 'unknown exposure, five': unknown_five},
        'both_exposed': {name: judge(both, m, z, tasks) for name, m in both_rules.items()},
        'one_exposed_reference_exposed': {name: judge(one, m, z, tasks) for name, m in one_rules.items()},
        'comparisons': {'both_exposed': both, 'one_exposed_reference_exposed': one},
    }

    result = {
        'id': 'model_comparison_basis_v01',
        'written_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'python': sys.version.split()[0],
        'script': 'scripts/model_comparison_basis_v01.py',
        'script_sha256': sha256(Path(__file__).resolve()),
        'inputs': {rel: sha256(ROOT / rel) for rel in (MODELS, PAIRS, SUMMARIES)},
        'z975': z,
        'se_kind': se_kind,
        'left_out_configuration': left_out,
        'phase_a_counterpart_of_P1_P3': counterpart,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'x') as handle:
        json.dump(result, handle, indent=1)
        handle.write('\n')

    for name, c in left_out['counts'].items():
        print('left out', name, c)
    for kind in ('both_exposed', 'one_exposed_reference_exposed'):
        for name, res in counterpart[kind].items():
            print(kind, name, {k: res[k] for k in ('n', 'declared', 'opposite', 'coverage_evaluator',
                                                  'coverage_of_bias', 'clean_order_clear', 'recovered')})
    print('wrote', OUT.relative_to(ROOT), sha256(OUT))


if __name__ == '__main__':
    main()
