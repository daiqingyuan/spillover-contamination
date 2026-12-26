#!/usr/bin/env python3
"""Leaderboard consequence check of the two wind-power tasks of data check E5 (post hoc, descriptive; not registered).

Follows protocol/fev_wind_tasks_check_rules_v01.json, written before any error value of a task was read for this check.
The script recomputes the fev-bench leaderboard from the result files of the pinned commit of autogluon/fev in the
way of the benchmark (scripts/generate_fev_bench_figures.py and src/fev/analysis.py of that commit) under four variants:

    V0        as published: every task, flags as in the files
    VB        without kdd_cup_2022_30T and kdd_cup_2022_1D
    VC        the two tasks flagged as trained on for every model that flags kdd_cup_2022_10T
    VC_tirex  the two tasks flagged as trained on for TiRex alone

and reports the leaderboard values of every model (R1), the pairwise values of the flagged models (R2), the standing of
the flagged and of the unflagged pretrained models on the two tasks relative to the models without a pretraining corpus
(R3) and the flags of the three tasks (R4). It measures no gain from exposure.

Standard library only. The inputs are read only; the result file is written once.

    python3 scripts/fev_wind_tasks_check_v01.py --data data/fev_wind_tasks_check_v01/raw/github/autogluon__fev/<commit> \
        --rules protocol/fev_wind_tasks_check_rules_v01.json --out evidence/fev_wind_tasks_check_v01/RESULT.json
"""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

BASELINE, IMPUTER, FOCAL = 'Seasonal Naive', 'Chronos-Bolt', 'TiRex'
METRICS = ('SQL', 'MASE', 'WQL', 'WAPE')
TWO, CONTEXT = ('kdd_cup_2022_30T', 'kdd_cup_2022_1D'), 'kdd_cup_2022_10T'
LO, HI = 1e-2, 100.0
INPUTS = {}


def sha(path):
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    INPUTS[str(path)] = h
    return h


def parse_models_yaml(text):
    """The entries of benchmarks/fev_bench/models.yaml: top-level keys and one level of 'key: value' lines."""
    out, cur = {}, None
    for line in text.split('\n'):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        if not line.startswith(' '):
            assert line.endswith(':') and ' ' not in line, line
            cur = line[:-1]
            assert cur not in out, cur
            out[cur] = {}
        else:
            k, sep, v = line.strip().partition(': ')
            assert sep and cur is not None, line
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in '"\'':
                v = v[1:-1]
            out[cur][k] = {'true': True, 'false': False}.get(v, v)
    return out


def number(s):
    s = (s or '').strip()
    if s == '' or s.lower() == 'nan':
        return None
    return float(s)


def flag(s):
    s = (s or '').strip()
    assert s in ('True', 'False', ''), s
    return s == 'True'


def load(data):
    meta_path = data / 'benchmarks/fev_bench/models.yaml'
    sha(meta_path)
    meta = parse_models_yaml(meta_path.read_text(encoding='utf-8'))
    files = sorted((data / 'benchmarks/fev_bench/results').glob('*.csv'))
    assert {p.stem for p in files} == set(meta), sorted({p.stem for p in files} ^ set(meta))
    models = {}
    for p in files:
        sha(p)
        with p.open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        names = {r['model_name'] for r in rows}
        assert len(names) == 1, (p.name, names)
        name = names.pop()
        assert name not in models, name
        tasks = [r['task_name'] for r in rows]
        assert len(tasks) == len(set(tasks)), p.name
        m = meta[p.stem]
        models[name] = dict(file=p.name, type=m['model_type'], zero_shot=m['zero_shot'], hidden=bool(m.get('hidden', False)),
                            err={k: {r['task_name']: number(r.get(k)) for r in rows} for k in METRICS},
                            flag={r['task_name']: flag(r.get('trained_on_this_dataset')) for r in rows})
    return models


def flags_of(models, L, T, flag_for=()):
    return {m: {t: bool(models[m]['flag'].get(t, False) or (m in flag_for and t in TWO)) for t in T} for m in L}


def leaderboard(models, L, T, G, metric):
    """fev.analysis.leaderboard with missing_strategy='impute', the baseline and the leakage imputation model of the benchmark."""
    base = models[BASELINE]['err'][metric]
    assert all(base.get(t) is not None and base[t] > 0 for t in T), 'baseline incomplete'
    assert not any(models[IMPUTER]['flag'].values()), 'the imputation model carries a flag'
    rel = {m: {t: (None if models[m]['err'][metric].get(t) is None else models[m]['err'][metric][t] / base[t]) for t in T} for m in L}
    val, failures = {}, {}
    for m in L:
        v = {t: (rel[IMPUTER][t] if G[m][t] else rel[m][t]) for t in T}
        failures[m] = sum(x is None for x in v.values())
        val[m] = {t: (1.0 if x is None else min(max(x, LO), HI)) for t, x in v.items()}
    n = len(T)
    out = {}
    for a in L:
        shares = [sum((val[a][t] < val[b][t]) + 0.5 * (val[a][t] == val[b][t]) for t in T) / n for b in L if b != a]
        rows = [t for t in T if t in models[a]['flag']]
        out[a] = dict(win_rate=sum(shares) / len(shares), skill_score=1 - math.exp(sum(math.log(val[a][t]) for t in T) / n),
                      training_corpus_overlap=sum(G[a][t] for t in rows) / len(rows) if rows else None, num_failures=failures[a])
    for key, name in (('win_rate', 'rank_by_win_rate'), ('skill_score', 'rank_by_skill_score')):
        for a in L:
            out[a][name] = 1 + sum(out[b][key] > out[a][key] for b in L)
    return out


def pairwise(models, L, T, G, metric, focus):
    """fev.analysis.pairwise_comparison with missing_strategy='impute' for the pairs (model of focus, other model)."""
    raw = {m: models[m]['err'][metric] for m in L}
    assert all(raw[BASELINE].get(t) is not None for t in T)
    val = {}
    for m in L:
        val[m] = {}
        for t in T:
            x = raw[IMPUTER].get(t) if G[m][t] else raw[m].get(t)
            val[m][t] = raw[BASELINE][t] if x is None else x
    out = {}
    for a in focus:
        out[a] = {}
        for b in L:
            if b == a:
                continue
            win = sum((val[a][t] < val[b][t]) + 0.5 * (val[a][t] == val[b][t]) for t in T) / len(T)
            ratios = [min(max(val[a][t] / val[b][t], LO), HI) for t in T]
            out[a][b] = dict(win_rate=win, skill_score=1 - math.exp(sum(map(math.log, ratios)) / len(T)))
    return out


def task_level(models, L, tasks, metric, F, U, S):
    """Standing on the errors as reported: rank among the models of L, advantage over the median of S, and its position among the tasks of the model."""
    err = {m: models[m]['err'][metric] for m in L}
    ref, ref_n = {}, {}
    for t in tasks:
        v = [err[s][t] for s in S if err[s].get(t) is not None and err[s][t] > 0]
        ref[t], ref_n[t] = (median(v) if v else None), len(v)

    def adv(m, t):
        e = err[m].get(t)
        return None if e is None or e <= 0 or ref[t] is None else math.log(e / ref[t])

    out = {}
    for t in TWO + (CONTEXT,):
        if t not in tasks:
            continue
        with_value = [m for m in L if err[m].get(t) is not None]
        rows = {}
        for m in F + U:
            e = err[m].get(t)
            if e is None:
                continue
            a_all = {u: adv(m, u) for u in tasks}
            a_all = {u: x for u, x in a_all.items() if x is not None}
            rows[m] = dict(group='F' if m in F else 'U', error=e,
                           rank=1 + sum(err[o][t] < e for o in with_value) + 0.5 * (sum(err[o][t] == e for o in with_value) - 1),
                           advantage=a_all.get(t), tasks_of_model=len(a_all),
                           q=(sum(x <= a_all[t] for x in a_all.values()) / len(a_all)) if t in a_all else None,
                           median_advantage_over_tasks=median(a_all.values()) if a_all else None)
        qs = {g: [r['q'] for r in rows.values() if r['group'] == g and r['q'] is not None] for g in 'FU'}
        ranks = {g: [r['rank'] for r in rows.values() if r['group'] == g] for g in 'FU'}
        out[t] = dict(models_with_value=len(with_value), reference_models=ref_n[t], reference_median_error=ref[t], rows=rows,
                      median_q={g: (median(v) if v else None) for g, v in qs.items()}, n_q={g: len(v) for g, v in qs.items()},
                      median_rank={g: (median(v) if v else None) for g, v in ranks.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--rules', default='protocol/fev_wind_tasks_check_rules_v01.json')
    ap.add_argument('--out', default='evidence/fev_wind_tasks_check_v01/RESULT.json')
    a = ap.parse_args()
    out_path = Path(a.out)
    assert not out_path.exists(), f'{out_path} exists; the result is written once'
    rules_sha = hashlib.sha256(Path(a.rules).read_bytes()).hexdigest()
    models = load(Path(a.data))
    L = sorted(m for m in models if not models[m]['hidden'])
    hidden = sorted(m for m in models if models[m]['hidden'])
    for needed in (BASELINE, IMPUTER, FOCAL):
        assert needed in L, needed
    tasks = sorted({t for m in L for t in models[m]['flag']})
    assert all(t in tasks for t in TWO + (CONTEXT,))
    F = [m for m in L if models[m]['flag'].get(CONTEXT, False)]
    U = [m for m in L if models[m]['type'] == 'pretrained' and models[m]['zero_shot'] is True and m not in F]
    S = [m for m in L if models[m]['type'] in ('statistical', 'task-specific')]
    assert FOCAL in F, 'TiRex does not flag the 10-minute task'
    kept = [t for t in tasks if t not in TWO]
    variants = dict(V0=(tasks, flags_of(models, L, tasks)), VB=(kept, flags_of(models, L, kept)),
                    VC=(tasks, flags_of(models, L, tasks, flag_for=F)), VC_tirex=(tasks, flags_of(models, L, tasks, flag_for=[FOCAL])))

    r1, r2, summary = {}, {}, {}
    for metric in METRICS:
        r1[metric] = {v: leaderboard(models, L, T, G, metric) for v, (T, G) in variants.items()}
        r2[metric] = {v: pairwise(models, L, T, G, metric, F) for v, (T, G) in variants.items() if v != 'VC_tirex'}
        s = {}
        for v in ('VB', 'VC', 'VC_tirex'):
            d = {m: dict(win_rate_points=100 * (r1[metric][v][m]['win_rate'] - r1[metric]['V0'][m]['win_rate']),
                         skill_score_points=100 * (r1[metric][v][m]['skill_score'] - r1[metric]['V0'][m]['skill_score']),
                         rank_by_win_rate=[r1[metric]['V0'][m]['rank_by_win_rate'], r1[metric][v][m]['rank_by_win_rate']],
                         rank_by_skill_score=[r1[metric]['V0'][m]['rank_by_skill_score'], r1[metric][v][m]['rank_by_skill_score']]) for m in L}
            big = lambda group, key: max(((abs(d[m][key]), m, d[m][key]) for m in group), default=None)
            s[v] = dict(differences=d,
                        rank_changes_by_win_rate={m: x['rank_by_win_rate'] for m, x in d.items() if x['rank_by_win_rate'][0] != x['rank_by_win_rate'][1]},
                        rank_changes_by_skill_score={m: x['rank_by_skill_score'] for m, x in d.items() if x['rank_by_skill_score'][0] != x['rank_by_skill_score'][1]},
                        largest_change={g: {k: (None if big(grp, k) is None else dict(model=big(grp, k)[1], points=big(grp, k)[2]))
                                            for k in ('win_rate_points', 'skill_score_points')} for g, grp in (('F', F), ('L', L))})
        pw = {}
        for m in F:
            pw[m] = {}
            for v in ('VB', 'VC'):
                dw = {o: 100 * (r2[metric][v][m][o]['win_rate'] - r2[metric]['V0'][m][o]['win_rate']) for o in r2[metric]['V0'][m]}
                ds = {o: 100 * (r2[metric][v][m][o]['skill_score'] - r2[metric]['V0'][m][o]['skill_score']) for o in r2[metric]['V0'][m]}
                ow, os_ = max(dw, key=lambda o: abs(dw[o])), max(ds, key=lambda o: abs(ds[o]))
                pw[m][v] = dict(largest_win_rate_change=dict(opponent=ow, points=dw[ow]), largest_skill_score_change=dict(opponent=os_, points=ds[os_]))
        summary[metric] = dict(leaderboard=s, pairwise=pw,
                               focal={v: {k: r1[metric][v][FOCAL][k] for k in ('win_rate', 'skill_score', 'training_corpus_overlap', 'rank_by_win_rate', 'rank_by_skill_score')}
                                      for v in variants})
    r3 = {metric: task_level(models, L, tasks, metric, F, U, S) for metric in METRICS}
    r4 = {m: dict(file=models[m]['file'], type=models[m]['type'], zero_shot=models[m]['zero_shot'],
                  group=('F' if m in F else 'U' if m in U else 'S' if m in S else 'other'),
                  flags={t: models[m]['flag'].get(t) for t in (CONTEXT,) + TWO}, flagged_tasks=sum(models[m]['flag'].values()),
                  tasks_with_row=len(models[m]['flag'])) for m in L}

    out = dict(result_id='fev_wind_tasks_check_v01', role='post hoc, descriptive; not registered; measures no gain from exposure',
               created_utc=datetime.now(timezone.utc).isoformat(), rules=a.rules, rules_sha256=rules_sha,
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), data=a.data,
               configuration=dict(baseline_model=BASELINE, leakage_imputation_model=IMPUTER, missing_strategy='impute', clip=[LO, HI], metrics=list(METRICS),
                                  tasks_matched_by='task_name'),
               counts=dict(result_files=len(models), hidden=len(hidden), L=len(L), F=len(F), U=len(U), S=len(S), tasks=len(tasks), tasks_VB=len(kept)),
               sets=dict(F=F, U=U, S=S, hidden=hidden), two_tasks=list(TWO), context_task=CONTEXT,
               summary=summary, R1_leaderboard=r1, R2_pairwise=r2, R3_task_level=r3, R4_context=r4, inputs_sha256=INPUTS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f"written {out_path}; models {len(L)} (hidden {len(hidden)}), tasks {len(tasks)}, F {len(F)}, U {len(U)}, S {len(S)}")
    for metric in ('SQL', 'MASE'):
        f = summary[metric]['focal']
        print(metric, FOCAL, {v: (round(100 * f[v]['win_rate'], 2), round(100 * f[v]['skill_score'], 2), f[v]['rank_by_win_rate'], f[v]['rank_by_skill_score']) for v in f})


if __name__ == '__main__':
    main()
