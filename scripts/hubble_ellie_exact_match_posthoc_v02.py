#!/usr/bin/env python3
"""ELLie with the metric of the published figure (exact_match of the generation task). Not registered. Second version.

The table holds exact_match of ELLie for seven models only, so the frozen function analyse cannot be applied as it
is (protocol/hubble_ellie_exact_match_posthoc_rules_v02.json). The loop of the frozen analysis script for a test set
without minimal pairs is written here again with the functions and constants of that script, which is loaded unchanged
(Table, diff, paired_bounds, intervals, check_row; thresholds, draws and seeds). The self-test runs this loop with the
registered metric, all seven contrasts and the registered difference between runs: it must reproduce the registered
result of ELLie entry by entry, the intervals included. Nothing of the registered result is replaced.

Standard library only.
    python3 scripts/hubble_ellie_exact_match_posthoc_v02.py --selftest
    python3 scripts/hubble_ellie_exact_match_posthoc_v02.py              # metric exact_match, contrasts K1 to K3; written once
"""
import argparse, hashlib, importlib.util, json, math, random, sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
RULES = 'protocol/hubble_ellie_exact_match_posthoc_rules_v02.json'
FROZEN = 'scripts/hubble_table_reanalysis_v01.py'
REGISTERED = 'evidence/hubble_table_reanalysis_v01/RESULT.json'
OUT = 'evidence/hubble_ellie_exact_match_posthoc_v02'
ROW, REGISTERED_METRIC, METRIC = 'ellie', 'acc', 'exact_match'
AVAILABLE = ('K1', 'K2', 'K3')                       # contrasts whose two models have the metric
WITHIN_ONLY = '1b-100b_toks-perturbed'               # has the metric, its controls do not


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def plain(x):
    return json.loads(json.dumps(x))


def frozen():
    spec = importlib.util.spec_from_file_location('frozen_analysis', ROOT / FROZEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute(mod, T, metric, contrasts, delta_run):
    counts = mod.TASKS[ROW][1]
    models = sorted({k[1] for k in T if k[0] == ROW and k[3] == metric})
    status = mod.check_row(T, ROW, metric, counts, models)
    if status['status'] == 'another number of items':
        return dict(row_checks={ROW: status}, excluded_tasks=[ROW], fallback_rows=[], contrasts={}, models_with_metric=models)
    fallback = {ROW} if status['status'] in ('not an item-level standard error', 'no cell in the range of the check') else set()
    tab = mod.Table(T, fallback)

    def exceeds(e):
        return abs(e[0]) > mod.RUN_FACTOR * math.sqrt(delta_run ** 2 + e[1] ** 2)

    def effect(e):
        return dict(value=e[0], se=e[1], exceeds_run_difference=exceeds(e))

    inserted = [d for d in sorted(counts) if d >= 1]
    groups = {str(d): [d] for d in inserted}
    groups['all'] = inserted
    groups['high'] = [d for d in inserted if d >= 64]
    res = {}
    for K in contrasts:
        c = mod.CONTRASTS[K]
        P0, S0 = tab.pooled(ROW, metric, counts, [c['exposed']], [0]), tab.pooled(ROW, metric, counts, c['control'], [0])
        s_far = mod.diff(P0, S0)
        t = dict(metric=metric, s_far=effect(s_far), inflation=sum(counts[d] * mod.diff(tab.pooled(ROW, metric, counts, [c['exposed']], [d]),
                 tab.pooled(ROW, metric, counts, c['control'], [d]))[0] for d in counts) / sum(counts.values()), levels={})
        for label, lv in groups.items():
            P, S = tab.pooled(ROW, metric, counts, [c['exposed']], lv), tab.pooled(ROW, metric, counts, c['control'], lv)
            g, b_far, G_far = mod.diff(P, S), mod.diff(S, S0), mod.diff(P, P0)
            n = sum(counts[d] for d in lv)
            x = dict(items=n, P=P[0], S=S[0], g=effect(g), b_far=dict(value=b_far[0], se=b_far[1]), G_far=dict(value=G_far[0], se=G_far[1]),
                     identity_far=G_far[0] - (g[0] - s_far[0] + b_far[0]))
            if len(c['control']) == 1:
                x['g']['se_bounds_same_items'] = mod.paired_bounds(P, S, n)
            ratio = g[0] >= mod.MIN_GAIN and g[0] >= mod.MIN_SE * g[1]
            x['ratios_reported'] = ratio
            x['ratios_imprecise'] = bool(ratio and (g[0] < mod.PRECISE_SE * g[1] or not exceeds(g)))
            if ratio:
                iv = mod.intervals(random.Random(f'{mod.SEED}/{K}/{ROW}/{label}'), dict(P=P, S=S, P0=P0, S0=S0),
                                   dict(lambda_far=lambda z: z['P0'] - z['S0'], share_far=lambda z: z['P'] - z['P0']))
                x['lambda_far'], x['share_far'] = dict(value=s_far[0] / g[0], interval=iv['lambda_far']), dict(value=G_far[0] / g[0], interval=iv['share_far'])
            t['levels'][label] = x
        res[K] = dict(exposed=c['exposed'], control=c['control'], role=c['role'], tasks={ROW: t})
    within = None
    if mod.name(WITHIN_ONLY) in models and metric != REGISTERED_METRIC:
        P0 = tab.pooled(ROW, metric, counts, [WITHIN_ONLY], [0])
        within = dict(model=WITHIN_ONLY, P0=dict(value=P0[0], se=P0[1]), levels={})
        for label, lv in groups.items():
            P = tab.pooled(ROW, metric, counts, [WITHIN_ONLY], lv)
            G = mod.diff(P, P0)
            within['levels'][label] = dict(P=P[0], G_far=dict(value=G[0], se=G[1]))
    background = []
    for K in contrasts:
        for m in mod.CONTRASTS[K]['control']:
            for d in inserted:
                b = mod.diff(tab.cell(ROW, metric, counts, m, d), tab.cell(ROW, metric, counts, m, 0))
                background.append(dict(model=m, level=d, b_far=b[0], se=b[1]))
    worst = max([abs(x['identity_far']) for c in res.values() for x in c['tasks'][ROW]['levels'].values()], default=0.0)
    return dict(row_checks={ROW: status}, excluded_tasks=[], fallback_rows=sorted(fallback), contrasts=res, within_model_only=within, background_terms=background,
                largest_identity_residual=worst, models_with_metric=[m.replace(mod.PFX, '')[:-len(mod.SFX)] for m in models])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    rules, reg = json.loads((ROOT / RULES).read_text(encoding='utf-8')), json.loads((ROOT / REGISTERED).read_text(encoding='utf-8'))
    assert all(sha(rel) == h for rel, h in rules['files'].items()), 'a file named by the rules has changed'
    assert rules['registered_result_sha256'] == sha(REGISTERED) and sha(reg['table']) == reg['table_sha256'] == rules['table']['sha256']
    mod = frozen()
    T, scale, n_rows, models = mod.load(ROOT / reg['table'])
    head = dict(created_utc=datetime.now(timezone.utc).isoformat(), status=rules['status'], rules=RULES, rules_sha256=sha(RULES), registered_design='https://osf.io/c457r',
                registered_result=REGISTERED, registered_result_sha256=sha(REGISTERED), table=reg['table'], table_sha256=reg['table_sha256'],
                frozen_script=FROZEN, frozen_script_sha256=sha(FROZEN), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), row=ROW)
    out_dir = ROOT / OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.selftest:
        target = out_dir / 'SELFTEST.json'
        assert not target.exists(), 'SELFTEST.json exists'
        got = plain(compute(mod, T, REGISTERED_METRIC, list(mod.CONTRASTS), reg['run_scale'][ROW]['delta_run']))
        same = {f'contrasts/{K}': got['contrasts'][K]['tasks'][ROW] == reg['contrasts'][K]['tasks'][ROW] for K in reg['contrasts']}
        same['row_checks'] = got['row_checks'][ROW] == reg['row_checks'][ROW]
        entries = sum(json.dumps(got['contrasts'][K]['tasks'][ROW]).count(':') for K in reg['contrasts'])
        target.write_text(json.dumps(dict(record_id='hubble_ellie_exact_match_posthoc_selftest_v02', metric=REGISTERED_METRIC, **head, compared=same, entries_compared=entries,
                          reproduces_the_registered_result=all(same.values())), indent=1) + '\n', encoding='utf-8')
        print('selftest', all(same.values()), entries, same)
        assert all(same.values())
        return
    target = out_dir / 'RESULT.json'
    assert not target.exists(), 'RESULT.json exists; the result is written once'
    test = json.loads((out_dir / 'SELFTEST.json').read_text())
    assert test['reproduces_the_registered_result'] and test['script_sha256'] == head['script_sha256']
    row, delta = max(reg['run_scale'].items(), key=lambda kv: kv[1]['delta_run'])
    got = plain(compute(mod, T, METRIC, list(AVAILABLE), delta['delta_run']))
    run_scale = dict(delta_run=delta['delta_run'], source=f'stand-in: the largest difference between two runs over the rows of the registered analysis (row {row}); the table has no pair of runs with this metric')
    target.write_text(json.dumps(dict(result_id='hubble_ellie_exact_match_posthoc_v02', metric=METRIC, registered_metric=REGISTERED_METRIC, **head,
                      units={METRIC: 'fraction, converted to points' if scale[METRIC] == 100.0 else 'points'}, contrasts_available=list(AVAILABLE), run_scale={ROW: run_scale},
                      rules_applied=dict(ratio_min_gain_points=mod.MIN_GAIN, ratio_min_gain_in_se=mod.MIN_SE, precise_gain_in_se=mod.PRECISE_SE, run_factor=mod.RUN_FACTOR,
                                         sem_tolerance=mod.SEM_TOL, sem_p_range=[mod.P_LO, mod.P_HI], draws=mod.DRAWS, seed=mod.SEED), **got), indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('written', OUT + '/RESULT.json; row check', got['row_checks'][ROW]['status'], '; excluded', got['excluded_tasks'], '; fallback', got['fallback_rows'],
          '; identity residual', f"{got.get('largest_identity_residual', 0.0):.2e}")


if __name__ == '__main__':
    main()
