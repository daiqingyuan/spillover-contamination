#!/usr/bin/env python3
"""Test of scripts/fev_wind_tasks_check_v01.py on synthetic result files, before any real result file is read.

Builds a small tree in the layout of the pinned commit (ten models, twelve tasks, random errors with ties, missing values,
missing rows, flags, one hidden model), runs the check and then the comparison with the functions of the benchmark
(scripts/fev_wind_tasks_official_crosscheck_v01.py), which must agree within 1e-9, and tests three properties by hand.
The pinned src/fev/analysis.py and src/fev/constants.py are taken from --pin.

Needs pandas, scipy, packaging and PyYAML (for the comparison).

    python3 scripts/test_fev_wind_tasks_check_v01.py --pin <dir with analysis.py and constants.py> --work <empty dir>
"""
import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = ['model_name', 'model_class', 'dataset_path', 'dataset_config', 'horizon', 'num_windows', 'initial_cutoff', 'window_step_size', 'min_context_length',
           'max_context_length', 'seasonality', 'eval_metric', 'extra_metrics', 'quantile_levels', 'id_column', 'timestamp_column', 'target',
           'generate_univariate_targets_from', 'known_dynamic_columns', 'past_dynamic_columns', 'static_columns', 'task_name', 'test_error', 'training_time_s',
           'inference_time_s', 'num_forecasts', 'dataset_fingerprint', 'trained_on_this_dataset', 'fev_version', 'SQL', 'MASE', 'WAPE', 'WQL', 'framework_version',
           'model_kwargs', 'fev_commit']
MODELS = [  # stem, model_name, type, zero_shot, hidden, flags the 10-minute task
    ('seasonal_naive', 'Seasonal Naive', 'statistical', False, False, False), ('autoets', 'AutoETS', 'statistical', False, False, False),
    ('gbm', 'GBM', 'task-specific', False, False, False), ('chronos-bolt', 'Chronos-Bolt', 'pretrained', True, False, False),
    ('tirex', 'TiRex', 'pretrained', True, False, True), ('alpha', 'Alpha', 'pretrained', True, False, True),
    ('beta', 'Beta', 'pretrained', True, False, False), ('gamma', 'Gamma', 'pretrained', True, False, False),
    ('gamma-small', 'Gamma-small', 'pretrained', True, True, False), ('service', 'Service', 'closed-api', True, False, False)]
TASKS = ['kdd_cup_2022_10T', 'kdd_cup_2022_30T', 'kdd_cup_2022_1D'] + [f'task_{i:02d}' for i in range(9)]


def build(root, seed):
    rng = random.Random(seed)
    res = root / 'benchmarks/fev_bench/results'
    res.mkdir(parents=True)
    lines = ['# synthetic', '']
    for stem, name, kind, zs, hidden, flags10 in MODELS:
        lines += [f'{stem}:', '  organization: "—"', '  url: https://example.org/x', f'  model_type: {kind}', f'  zero_shot: {str(zs).lower()}', '  commercial_use: true']
        lines += ['  hidden: true'] if hidden else []
        lines += ['']
        rows = []
        for k, t in enumerate(TASKS):
            if name == 'Service' and t == 'task_03':
                continue                                              # a missing row
            miss = name in ('Gamma', 'GBM') and t in ('task_05', 'kdd_cup_2022_1D') and name != 'GBM' or (name == 'GBM' and t == 'task_07')
            val = lambda: '' if miss else repr(round(rng.uniform(0.2, 3.0), 1 if rng.random() < 0.3 else 6))   # coarse values give ties
            flag = (flags10 and t == 'kdd_cup_2022_10T') or (name == 'Alpha' and t == 'task_01') or (name == 'Beta' and t == 'task_02')
            sql = val()
            rows.append(dict(model_name=name, model_class=name, dataset_path='synthetic/data', dataset_config=t, horizon=8 + k, num_windows=2, initial_cutoff='',
                             window_step_size='', min_context_length=1, max_context_length='', seasonality=7, eval_metric='SQL', extra_metrics="['MASE', 'WAPE', 'WQL']",
                             quantile_levels='[0.1, 0.5, 0.9]', id_column='id', timestamp_column='timestamp', target='target', generate_univariate_targets_from='',
                             known_dynamic_columns='[]', past_dynamic_columns='[]', static_columns='[]', task_name=t, test_error=sql, training_time_s=0.0,
                             inference_time_s=1.0, num_forecasts=10 * (k + 1), dataset_fingerprint='x', trained_on_this_dataset=str(bool(flag)), fev_version='0.8.0',
                             SQL=sql, MASE=val(), WAPE=val(), WQL=val(), framework_version='', model_kwargs='{}', fev_commit=''))
        with (res / f'{stem}.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
    (root / 'benchmarks/fev_bench/models.yaml').write_text('\n'.join(lines), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pin', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    work = Path(a.work)
    assert not any(work.iterdir()) if work.exists() else True, 'the work directory is not empty'
    work.mkdir(parents=True, exist_ok=True)
    rules = work / 'rules.json'
    rules.write_text('{"id": "synthetic"}\n')
    for seed in (1, 2, 3):
        root = work / f'tree_{seed}'
        build(root, seed)
        (root / 'src/fev').mkdir(parents=True)
        for name in ('analysis.py', 'constants.py'):
            shutil.copy(Path(a.pin) / name, root / 'src/fev' / name)
        result, cross = work / f'RESULT_{seed}.json', work / f'CROSSCHECK_{seed}.json'
        subprocess.run([sys.executable, '-B', str(HERE / 'fev_wind_tasks_check_v01.py'), '--data', str(root), '--rules', str(rules), '--out', str(result)], check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, '-B', str(HERE / 'fev_wind_tasks_official_crosscheck_v01.py'), '--data', str(root), '--result', str(result), '--out', str(cross)],
                       check=True, stdout=subprocess.DEVNULL)
        r, c = json.loads(result.read_text()), json.loads(cross.read_text())
        assert c['agree'] and c['largest_difference'] <= 1e-9, c
        assert r['sets']['F'] == ['Alpha', 'TiRex'] and r['sets']['hidden'] == ['Gamma-small'] and r['sets']['S'] == ['AutoETS', 'GBM', 'Seasonal Naive'], r['sets']
        assert r['sets']['U'] == ['Beta', 'Chronos-Bolt', 'Gamma'] and r['counts']['tasks'] == 12 and r['counts']['tasks_VB'] == 10
        for metric in r['configuration']['metrics']:
            lb = r['R1_leaderboard'][metric]
            # by hand: the overlap of TiRex is 1 of 12 tasks as published and 3 of 12 with the two tasks flagged; Seasonal Naive has skill 0
            assert abs(lb['V0']['TiRex']['training_corpus_overlap'] - 1 / 12) < 1e-12 and abs(lb['VC']['TiRex']['training_corpus_overlap'] - 3 / 12) < 1e-12
            assert abs(lb['VC']['Alpha']['training_corpus_overlap'] - 4 / 12) < 1e-12 and abs(lb['VC_tirex']['Alpha']['training_corpus_overlap'] - 2 / 12) < 1e-12
            assert all(abs(lb[v]['Seasonal Naive']['skill_score']) < 1e-12 for v in lb)
            # by hand: with the two tasks flagged, TiRex and Chronos-Bolt tie on them, so their pairwise win rate counts one half for each
            pw = r['R2_pairwise'][metric]['VC']['TiRex']['Chronos-Bolt']
            assert 3 * 0.5 / 12 <= pw['win_rate'] <= (3 * 0.5 + 9) / 12
            # a model outside F is unchanged between V0 and VC_tirex only through the others; its own relative errors are the same
            assert lb['V0']['Beta']['skill_score'] == lb['VC']['Beta']['skill_score'] == lb['VC_tirex']['Beta']['skill_score']
            for t, x in r['R3_task_level'][metric].items():
                for m, row in x['rows'].items():
                    assert 1 <= row['rank'] <= x['models_with_value'] and (row['q'] is None or 0 < row['q'] <= 1)
        print(f'seed {seed}: agreement within 1e-9 on {c["values_compared"]} values; hand checks passed')
    print('all tests passed')


if __name__ == '__main__':
    main()
