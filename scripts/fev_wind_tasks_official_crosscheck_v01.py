#!/usr/bin/env python3
"""Comparison of the result of scripts/fev_wind_tasks_check_v01.py with the functions of the benchmark itself.

The functions leaderboard and pairwise_comparison of src/fev/analysis.py at the pinned commit of autogluon/fev are run
unchanged (the file and src/fev/constants.py are copied into a temporary package), with the configuration of
scripts/generate_fev_bench_figures.py at that commit: hidden models dropped, missing_strategy impute, baseline model
Seasonal Naive, leakage imputation model Chronos-Bolt. The variants are given to them as edited copies of the table of
summaries (rows of the two tasks removed; the flag trained_on_this_dataset set). Every value of R1 (win rate, skill
score, training-corpus overlap, number of failures) and of R2 (pairwise win rate and skill score) is compared.

Needs pandas, scipy, packaging and PyYAML. The inputs are read only.

    python3 scripts/fev_wind_tasks_official_crosscheck_v01.py --data <pinned tree> \
        --result evidence/fev_wind_tasks_check_v01/RESULT.json --out evidence/fev_wind_tasks_check_v01/CROSSCHECK.json
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import shutil
import sys
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

BASELINE, IMPUTER, FOCAL = 'Seasonal Naive', 'Chronos-Bolt', 'TiRex'
TWO = ('kdd_cup_2022_30T', 'kdd_cup_2022_1D')
TOL = 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--result', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    data, out_path = Path(a.data), Path(a.out)
    assert not out_path.exists(), f'{out_path} exists'
    res = json.loads(Path(a.result).read_text(encoding='utf-8'))
    inputs = {}

    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / 'fevpin'
        pkg.mkdir()
        (pkg / '__init__.py').write_text('')
        for name in ('analysis.py', 'constants.py'):
            src = data / 'src/fev' / name
            inputs[str(src)] = hashlib.sha256(src.read_bytes()).hexdigest()
            shutil.copy(src, pkg / name)
        sys.path.insert(0, tmp)
        sys.dont_write_bytecode = True
        A = importlib.import_module('fevpin.analysis')

        files = sorted((data / 'benchmarks/fev_bench/results').glob('*.csv'))
        for p in files:
            inputs[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        frames = {p.stem: pd.read_csv(p) for p in files}
        meta_path = data / 'benchmarks/fev_bench/models.yaml'
        inputs[str(meta_path)] = hashlib.sha256(meta_path.read_bytes()).hexdigest()
        meta = yaml.safe_load(meta_path.read_text(encoding='utf-8'))
        # the reader of models.yaml in the checked script against PyYAML
        spec = importlib.util.spec_from_file_location('chk', Path(__file__).with_name('fev_wind_tasks_check_v01.py'))
        chk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(chk)
        mini = chk.parse_models_yaml(meta_path.read_text(encoding='utf-8'))
        yaml_equal = set(mini) == set(meta) and all(mini[k].get(f, False) == meta[k].get(f, False) for k in meta for f in ('model_type', 'zero_shot', 'hidden'))
        hidden = sorted(str(frames[s]['model_name'].iloc[0]) for s in frames if meta[s].get('hidden', False))
        summaries = pd.concat(list(frames.values()), ignore_index=True)
        summaries = summaries[~summaries['model_name'].isin(hidden)].reset_index(drop=True)
        F = res['sets']['F']

        def flagged(models):
            df = summaries.copy()
            df.loc[df['model_name'].isin(models) & df['task_name'].isin(TWO), 'trained_on_this_dataset'] = True
            return df

        tables = dict(V0=summaries, VB=summaries[~summaries['task_name'].isin(TWO)].reset_index(drop=True), VC=flagged(F), VC_tirex=flagged([FOCAL]))
        worst, compared, rows_official, notes = {}, 0, {}, []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for metric in res['configuration']['metrics']:
                for v, df in tables.items():
                    lb = A.leaderboard(summaries=df, metric_column=metric, missing_strategy='impute', baseline_model=BASELINE,
                                       leakage_imputation_model=IMPUTER, normalize_time_per_n_forecasts=100)
                    mine = res['R1_leaderboard'][metric][v]
                    assert set(lb.index) == set(mine), (metric, v)
                    rows_official[f'{metric}/{v}'] = int(len(A.pivot_table(df, metric_column=metric)))
                    for m in mine:
                        for k in ('win_rate', 'skill_score', 'training_corpus_overlap', 'num_failures'):
                            d = abs(float(lb.loc[m, k]) - float(mine[m][k]))
                            compared += 1
                            if d > worst.get(k, (0, None))[0]:
                                worst[k] = (d, f'{metric}/{v}/{m}')
                    if v == 'VC_tirex':
                        continue
                    pw = A.pairwise_comparison(df, metric_column=metric, baseline_model=BASELINE, missing_strategy='impute', n_resamples=None,
                                               leakage_imputation_model=IMPUTER)
                    for m1, others in res['R2_pairwise'][metric][v].items():
                        for m2, x in others.items():
                            for k in ('win_rate', 'skill_score'):
                                d = abs(float(pw.loc[(m1, m2), k]) - float(x[k]))
                                compared += 1
                                if d > worst.get('pairwise_' + k, (0, None))[0]:
                                    worst['pairwise_' + k] = (d, f'{metric}/{v}/{m1}/{m2}')
        sys.path.remove(tmp)

    largest = max((d for d, _ in worst.values()), default=0.0)
    tasks_expected = {f'{metric}/{v}': res['counts']['tasks_VB' if v == 'VB' else 'tasks'] for metric in res['configuration']['metrics'] for v in tables}
    out = dict(check_id='fev_wind_tasks_official_crosscheck_v01', created_utc=datetime.now(timezone.utc).isoformat(), result=a.result,
               result_sha256=hashlib.sha256(Path(a.result).read_bytes()).hexdigest(), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               versions=dict(python=sys.version.split()[0], pandas=pd.__version__, scipy=importlib.import_module('scipy').__version__),
               values_compared=compared, tolerance=TOL, largest_difference=largest, largest_by_quantity={k: dict(difference=d, where=w) for k, (d, w) in worst.items()},
               task_rows_of_the_official_pivot=rows_official, task_rows_equal_to_task_names=rows_official == tasks_expected,
               models_yaml_reader_equal_to_pyyaml=bool(yaml_equal), hidden_models=hidden, hidden_equal=hidden == res['sets']['hidden'],
               agree=bool(largest <= TOL and yaml_equal and hidden == res['sets']['hidden'] and rows_official == tasks_expected), inputs_sha256=inputs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('values_compared', 'largest_difference', 'task_rows_equal_to_task_names', 'models_yaml_reader_equal_to_pyyaml', 'hidden_equal', 'agree')}))


if __name__ == '__main__':
    main()
