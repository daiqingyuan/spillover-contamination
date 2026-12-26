#!/usr/bin/env python3
"""ELLie with the metric of the published figure (exact_match of the generation task). Not registered.

The registered design (https://osf.io/c457r) lists acc for ELLie; the figure that the plotting notebook of the
repository saves for ELLie shows exact_match first (protocol/hubble_ellie_exact_match_posthoc_rules_v01.json). This
script loads the frozen analysis script unchanged and applies its functions to the row ellie with another metric.
Nothing of the registered result is replaced.

Standard library only.
    python3 scripts/hubble_ellie_exact_match_posthoc_v01.py --selftest    # metric acc: must reproduce the registered result of ELLie
    python3 scripts/hubble_ellie_exact_match_posthoc_v01.py               # metric exact_match; written once
"""
import argparse, hashlib, importlib.util, json, sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
RULES = 'protocol/hubble_ellie_exact_match_posthoc_rules_v01.json'
FROZEN = 'scripts/hubble_table_reanalysis_v01.py'
REGISTERED = 'evidence/hubble_table_reanalysis_v01/RESULT.json'
OUT = 'evidence/hubble_ellie_exact_match_posthoc_v01'
ROW, REGISTERED_METRIC, METRIC = 'ellie', 'acc', 'exact_match'


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def plain(x):
    return json.loads(json.dumps(x))


def run(metric, reg):
    spec = importlib.util.spec_from_file_location('frozen_analysis', ROOT / FROZEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    counts = mod.TASKS[ROW][1]
    assert mod.TASKS[ROW][0] == REGISTERED_METRIC
    mod.TASKS, mod.CROSS, mod.PARAPHRASED = {ROW: (metric, counts)}, {}, {}        # the row ellie alone; everything else as frozen
    T, scale, n_rows, models = mod.load(ROOT / reg['table'])
    statuses = {ROW: mod.check_row(T, ROW, metric, counts, models)}
    res = mod.analyse(T, statuses)
    worst = max([abs(x['identity_far']) for c in res['contrasts'].values() for t in c['tasks'].values() for x in t['levels'].values()], default=0.0)
    rules = dict(ratio_min_gain_points=mod.MIN_GAIN, ratio_min_gain_in_se=mod.MIN_SE, precise_gain_in_se=mod.PRECISE_SE, run_factor=mod.RUN_FACTOR,
                 sem_tolerance=mod.SEM_TOL, sem_p_range=[mod.P_LO, mod.P_HI], draws=mod.DRAWS, seed=mod.SEED)
    return plain(dict(units={metric: 'fraction, converted to points' if scale[metric] == 100.0 else 'points'}, rules=rules, row_checks=statuses,
                      largest_identity_residual=worst, table_rows=n_rows, models_in_table=len(models), **res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    rules, reg = json.loads((ROOT / RULES).read_text(encoding='utf-8')), json.loads((ROOT / REGISTERED).read_text(encoding='utf-8'))
    assert all(sha(rel) == h for rel, h in rules['files'].items()), 'a file named by the rules has changed'
    assert rules['registered_result_sha256'] == sha(REGISTERED) and sha(reg['table']) == reg['table_sha256'] == rules['table']['sha256']
    head = dict(created_utc=datetime.now(timezone.utc).isoformat(), status=rules['status'], rules=RULES, rules_sha256=sha(RULES), registered_design='https://osf.io/c457r',
                registered_result=REGISTERED, registered_result_sha256=sha(REGISTERED), table=reg['table'], table_sha256=reg['table_sha256'],
                frozen_script=FROZEN, frozen_script_sha256=sha(FROZEN), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), row=ROW)
    out_dir = ROOT / OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.selftest:
        target = out_dir / 'SELFTEST.json'
        assert not target.exists(), 'SELFTEST.json exists'
        got = run(REGISTERED_METRIC, reg)
        same = {f'contrasts/{K}': got['contrasts'][K]['tasks'][ROW] == reg['contrasts'][K]['tasks'][ROW] for K in reg['contrasts']}
        same.update({'run_scale': got['run_scale'][ROW] == reg['run_scale'][ROW], 'placebo_by_level': got['placebo_by_level'][ROW] == reg['placebo_by_level'][ROW],
                     'row_checks': got['row_checks'][ROW] == reg['row_checks'][ROW]})
        values = sum(1 for _ in json.dumps([got['contrasts'][K]['tasks'][ROW] for K in reg['contrasts']]).split(':')) - 1
        target.write_text(json.dumps(dict(record_id='hubble_ellie_exact_match_posthoc_selftest_v01', metric=REGISTERED_METRIC, **head, compared=same,
                          entries_compared=values, reproduces_the_registered_result=all(same.values())), indent=1) + '\n', encoding='utf-8')
        print('selftest', all(same.values()), same)
        assert all(same.values())
        return
    target = out_dir / 'RESULT.json'
    assert not target.exists(), 'RESULT.json exists; the result is written once'
    test = json.loads((out_dir / 'SELFTEST.json').read_text())
    assert test['reproduces_the_registered_result'] and test['script_sha256'] == head['script_sha256']
    got = run(METRIC, reg)
    target.write_text(json.dumps(dict(result_id='hubble_ellie_exact_match_posthoc_v01', metric=METRIC, registered_metric=REGISTERED_METRIC, **head, **got), indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('written', OUT + '/RESULT.json', 'row check', got['row_checks'][ROW]['status'], 'excluded', got['excluded_tasks'], 'fallback', got['fallback_rows'],
          'identity residual', f"{got['largest_identity_residual']:.2e}")


if __name__ == '__main__':
    main()
