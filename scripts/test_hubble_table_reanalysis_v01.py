#!/usr/bin/env python3
"""Test of scripts/hubble_table_reanalysis_v01.py on synthetic tables, before any value of the real table is read.

A synthetic table in the layout of plotting_data/testset.csv is built from simulated 0/1 outcomes of every item under
every model (planted gains on inserted items, a negative spillover to the minimal pairs, a positive spillover to the
never-inserted items of one test set, outcomes of two models on an item positively dependent), with means and standard
errors computed as the plotting code does. Five cases: the table in fractions; the same table in points; one row whose
standard errors come from twice the items; one row with standard errors that are not those of items; a wrong hash.

Standard library only.    python3 scripts/test_hubble_table_reanalysis_v01.py --work <empty dir>
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hub', HERE / 'hubble_table_reanalysis_v01.py')
hub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hub)

BASE = dict(popqa=0.20, mmlu=0.30, hellaswag=0.40, piqa=0.60, winogrande_infill=0.55, winogrande_mcq=0.52, ellie=0.03, munch=0.97)
GAIN = {1: 0.05, 4: 0.12, 16: 0.30, 64: 0.40, 256: 0.43}
PAIR_DROP = {1: 0.02, 4: 0.04, 16: 0.08, 64: 0.12, 256: 0.15}
FLIP = 0.03
EXPOSED = {c['exposed'] for c in hub.CONTRASTS.values()} | set(hub.PARAPHRASED.values())
CONTROLS = {m for c in hub.CONTRASTS.values() for m in c['control']}
OTHERS = [f'1b-100b_toks-injectrange_{a}' for a in ('0_25', '25_50', '50_75', '75_100', '0_50', '50_100')]
MODELS = sorted(EXPOSED | CONTROLS | set(OTHERS))


def prob(model, task, row, d):
    p = BASE[task]
    if model in EXPOSED or model in OTHERS:
        if row.endswith('_paired'):
            p -= PAIR_DROP[d] if d >= 1 else 0.0
        elif row in hub.CROSS:
            p -= 0.5 * PAIR_DROP[d] if d >= 1 else 0.0                       # the other format loses a little
        elif d >= 1:
            p += GAIN[d]
        elif task == 'ellie':
            p += 0.50                                                         # never-inserted minimal variants gain
        elif task == 'popqa':
            p += 0.01
    return min(max(p, 0.002), 0.995)


def build(path, seed, percent=False, double_row=None, scramble_row=None):
    rng, other = random.Random(seed), random.Random(seed + 1)                   # a second stream, so that the outcomes are the same in every case
    rows = []
    layout = [(t, t, hub.TASKS[t]) for t in hub.TASKS] + [(t, t + '_paired', hub.TASKS[t]) for t in hub.PAIRED] + [(i, x, hub.TASKS[i]) for x, i in hub.CROSS.items()]
    offset = {m: rng.uniform(-0.01, 0.01) for m in MODELS}
    for task, row, (metric, counts) in layout:
        for d, n in counts.items():
            u = [rng.random() for _ in range(n)]
            for m in MODELS:
                p = min(max(prob(m, task, row, d) + offset[m], 0.002), 0.995)
                k = sum((x < p) != (rng.random() < FLIP) for x in u)
                mean = k / n
                sem = math.sqrt(mean * (1 - mean) / (n - 1))
                if row == double_row and d == 0:
                    sem /= math.sqrt(2)
                if row == scramble_row:
                    sem *= other.uniform(0.5, 2.0)
                f = 100.0 if percent else 1.0
                rows.append(dict(task=row, model=hub.name(m), duplicates=d, metric=metric, mean=repr(mean * f), sem=repr(sem * f)))
                rows.append(dict(task=row, model=hub.name(m), duplicates=d, metric='perplexity', mean=repr(3.0 + mean), sem='0.01'))
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['task', 'model', 'duplicates', 'metric', 'mean', 'sem'])
        w.writeheader()
        w.writerows(rows)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(work, tag, **kw):
    table, out = work / f'table_{tag}.csv', work / f'RESULT_{tag}.json'
    digest = build(table, 7, **kw)
    subprocess.run([sys.executable, '-B', str(HERE / 'hubble_table_reanalysis_v01.py'), '--table', str(table), '--sha256', digest, '--out', str(out)], check=True,
                   stdout=subprocess.DEVNULL)
    return json.loads(out.read_text()), table


def flat(x, pre=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f'{pre}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f'{pre}/{i}')
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield pre, float(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    assert not any(work.iterdir()), 'the work directory is not empty'

    r, table = run(work, 'fraction')
    assert all(s['status'] == 'confirmed' for s in r['row_checks'].values()), {k: s['status'] for k, s in r['row_checks'].items()}
    assert r['excluded_tasks'] == [] and r['fallback_rows'] == [] and r['largest_identity_residual'] < 1e-9 and r['units']['acc'].startswith('fraction')
    assert r['units']['perplexity'] == 'points' and r['models_in_table'] == 22
    w = r['contrasts']['K2']['tasks']['winogrande_infill']
    truth = (1 - 2 * FLIP) * sum(hub.BIG[d] * GAIN[d] for d in GAIN) / sum(hub.BIG[d] for d in GAIN) * 100
    x = w['levels']['all']
    assert abs(x['g']['value'] - truth) < 3 * x['g']['se'] + 2.5, (x['g'], truth)                 # the model offsets add up to 2 points
    assert x['g']['se_bounds_same_items'][0] <= x['g']['se'] <= x['g']['se_bounds_same_items'][1] + 1e-12
    assert x['ratios_reported'] and x['s_pair']['value'] < 0 and x['lambda_sib']['value'] < 0 and x['share_pair']['value'] > 1 and x['share_star']['value'] > 1
    assert abs(x['share_far']['value'] - (1 - x['lambda_far']['value'] + x['b_far']['value'] / x['g']['value'])) < 1e-9
    assert abs(x['share_pair']['value'] - (1 - x['lambda_sib']['value'] + x['b_pair']['value'] / x['g']['value'])) < 1e-9
    assert x['share_far']['interval'][0] <= x['share_far']['value'] <= x['share_far']['interval'][1]
    high = w['levels']['high']
    assert high['items'] == 429 and high['s_pair']['value'] < w['levels']['1']['s_pair']['value'] + 6
    e = r['contrasts']['K2']['tasks']['ellie']['levels']['all']
    assert e['lambda_far']['value'] > 0.5 and e['share_far']['value'] < 0.6
    assert r['contrasts']['K4']['tasks']['mmlu']['levels']['all']['g']['value'] > 5 and 'se_bounds_same_items' not in r['contrasts']['K4']['tasks']['mmlu']['levels']['all']['g']
    assert r['X1']['cells'] == 5 * (6 * 5 + 2 * 3) and r['X1']['share'] >= 0.85
    for row, s in r['run_scale'].items():
        assert s['delta_run'] < 3.0, (row, s)                                                    # offsets of at most one point each
    assert not r['contrasts']['K2']['tasks']['munch']['levels']['1']['ratios_reported']           # the ceiling leaves no gain to divide by
    m = r['other_relatives']['K2']
    assert m['winogrande_mcq_on_infill']['all']['lambda_format'] < 0 and abs(m['mmlu_paraphrased']['all']['lambda_paraphrase'] - 1) < 0.3
    print('case 1 (fractions): row checks confirmed, identities to 1e-9, planted effects found')

    rp, _ = run(work, 'percent', percent=True)
    a1, a2 = dict(flat({k: r[k] for k in ('contrasts', 'run_scale', 'X1', 'other_relatives')})), dict(flat({k: rp[k] for k in ('contrasts', 'run_scale', 'X1', 'other_relatives')}))
    assert a1.keys() == a2.keys() and max(abs(a1[k] - a2[k]) for k in a1) < 1e-7, max(abs(a1[k] - a2[k]) for k in a1)
    assert rp['units']['acc'] == 'points'
    print('case 2 (points): the same values')

    rd, _ = run(work, 'double', double_row='winogrande_infill')
    s = rd['row_checks']['winogrande_infill']
    assert s['status'] == 'another number of items' and abs(s['implied_items_median']['0'] - 7999) < 80 and rd['excluded_tasks'] == ['winogrande_infill']
    assert 'winogrande_infill' not in rd['contrasts']['K2']['tasks'] and rd['contrasts']['K2']['tasks']['piqa'] == r['contrasts']['K2']['tasks']['piqa']
    print('case 3 (a row with other items): the task is set aside, the others are unchanged')

    rs, _ = run(work, 'scramble', scramble_row='piqa')
    assert rs['row_checks']['piqa']['status'] == 'not an item-level standard error' and rs['fallback_rows'] == ['piqa'] and rs['excluded_tasks'] == []
    xs, x1 = rs['contrasts']['K2']['tasks']['piqa']['levels']['1'], r['contrasts']['K2']['tasks']['piqa']['levels']['1']
    assert abs(xs['g']['value'] - x1['g']['value']) < 1e-12 and abs(xs['g']['se'] - x1['g']['se']) < 1e-9
    print('case 4 (standard errors not of items): means kept, standard errors computed from the numbers of items')

    bad = subprocess.run([sys.executable, '-B', str(HERE / 'hubble_table_reanalysis_v01.py'), '--table', str(table), '--sha256', '0' * 64, '--out', str(work / 'RESULT_bad.json')],
                         capture_output=True)
    assert bad.returncode != 0 and not (work / 'RESULT_bad.json').exists()
    again = subprocess.run([sys.executable, '-B', str(HERE / 'hubble_table_reanalysis_v01.py'), '--table', str(table), '--sha256', hashlib.sha256(table.read_bytes()).hexdigest(),
                            '--out', str(work / 'RESULT_fraction.json')], capture_output=True)
    assert again.returncode != 0
    print('case 5: a table with another hash is refused; an existing result is not overwritten')
    print('all tests passed')


if __name__ == '__main__':
    main()
