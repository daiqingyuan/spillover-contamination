"""Dry run of the analysis script of the persistence study on the registered main grid (no prediction of the study is used).

The verified main-grid predictions of F, C, Z and Z_complement of a family are put in the place of every checkpoint of the
study (k000, k128, k256 and k384 all equal to the main-grid model), and the records and pooled values of the analysis
script (world_records, pooled, comparison) are compared with the registered main-grid results:
  - at k000, every pooled mean and ratio of Z and Z_complement together, for the three losses and the five scopes, against the
    value formed from the registered per-policy results of Z and of Z_complement (16 worlds each, one record per world:
    mean = (mean_Z + mean_Zc) / 2, ratio = (numerator_Z + numerator_Zc) / (denominator_Z + denominator_Zc));
  - every later checkpoint against k000: ratio of tau 1 and differences 0, with intervals [1, 1] and [0, 0];
  - the identity recovery_G = 1 - lambda_X of the two policies pooled together.
Usage: python3 scripts/dry_run_persistence_analysis_v01.py
Writes evidence/persistence_wiki_v01/dry_run/analysis_dry_run_v01.json once.
"""
from datetime import datetime, timezone
from pathlib import Path
import json, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_persistence_wiki_v01 as A

MA, M, R = A.MA, A.M, A.R
OUT = ROOT / 'evidence/persistence_wiki_v01/dry_run/analysis_dry_run_v01.json'
REGISTERED = ROOT / 'evidence/tpami_main_wiki_v01'
TOL = 1e-12
require = R.require


def main_grid_predictions(family):
    """The verified main-grid medians of F, C, Z and Z_complement, keyed as in the analysis script."""
    preds, sources = {}, {}
    for name in ('old', 'new'):
        path = A.MAIN_SESSIONS / f'{family}_{name}_verification.json'
        rec = json.loads(path.read_text())
        p = Path(rec['run_copy'])
        run = p if p.is_absolute() else ROOT / p
        sources[name] = dict(verification_record=str(path.relative_to(ROOT)), verification_record_sha256=R.file_sha(path), run_id=rec['run_id'])
        for w in (M.OLD if name == 'old' else M.NEW):
            ids = A.checkpoint_jobs(family, w)
            for role, job in ids.items():
                folder = run / 'out/jobs' / job
                result = json.loads((folder / 'result.json').read_text())
                require(result['status'] == 'passed' and R.file_sha(folder / 'predictions.npz') == result['predictions']['file_sha256'],
                        'Main-grid job not passed or prediction file changed: ' + job)
                with np.load(folder / 'predictions.npz', allow_pickle=False) as z:
                    median = z['median'].astype(np.float32)
                if role == 'F':
                    preds[(job, None)] = median
                else:
                    for k in A.CHECKPOINTS:
                        preds[(job, k)] = median
    return preds, sources


def dry_run(family, index, main_design):
    preds, sources = main_grid_predictions(family)
    rows = []
    for w in R.WORLDS:
        rows += A.world_records(family, w, MA.world_inputs(w, main_design), preds)
    by_key = {(r['world'], r['checkpoint'], r['metric'], r['policy'], r['scope']): r for r in rows}
    result_path = REGISTERED / family / 'RESULT.json'
    reg = json.loads(result_path.read_text())['pooled']
    worst, compared, identity = 0.0, 0, 0.0
    for metric in A.METRICS:
        for scope in A.SCOPES:
            q = A.pooled(by_key, 'k000', metric, scope, index)['quantities']
            z, zc = (reg[metric][p][scope]['all16']['quantities'] for p in ('Z', 'Z_complement'))
            for name in A.MEANS:
                worst = max(worst, abs(q[name]['point'] - (z[name]['point'] + zc[name]['point']) / 2))
                compared += 1
            for name, (a, b) in A.RATIOS.items():
                worst = max(worst, abs(q[name]['point'] - (z[a]['point'] + zc[a]['point']) / (z[b]['point'] + zc[b]['point'])))
                compared += 1
            identity = max(identity, abs(q['recovery_G']['point'] + q['lambda_X']['point'] - 1))
    later = {}
    for k in A.CHECKPOINTS[1:]:
        c = A.comparison(by_key, k, A.PRIMARY, 'overall', index)
        later[k] = dict(tau_ratio=c['tau_ratio'], difference_lambda_X=c['differences']['lambda_X'], difference_recovery_G=c['differences']['recovery_G'])
        require(c['tau_ratio']['point'] == 1.0 and c['tau_ratio']['interval'] == [1.0, 1.0]
                and all(v['point'] == 0.0 and v['interval'] == [0.0, 0.0] for v in c['differences'].values()), 'Equal checkpoints do not compare as equal: ' + k)
    require(worst <= TOL and identity <= TOL, f'{family}: the pooling differs from the registered main grid ({worst}, {identity})')
    k000 = A.pooled(by_key, 'k000', A.PRIMARY, 'overall', index)['quantities']
    return dict(main_grid_sessions=sources, registered_result=str(result_path.relative_to(ROOT)), registered_result_sha256=R.file_sha(result_path),
                records=len(rows), values_compared=compared, max_abs_difference=worst, max_abs_recovery_G_plus_lambda_X_minus_1=identity,
                k000_primary_overall={q: k000[q] for q in ('tau', 'lambda_X', 'recovery_G')}, later_checkpoints_against_k000=later)


def main():
    require(not OUT.exists(), 'Dry run exists: ' + str(OUT.relative_to(ROOT)))
    index, main_design = MA.bootstrap_index()['all16'], M.design()
    out = dict(record_id='persistence_wiki_analysis_dry_run_v01', created_utc=datetime.now(timezone.utc).isoformat(),
               note='engineering check of the analysis script before its freeze; no prediction of the persistence study was used',
               analysis_sha256=R.file_sha(ROOT / A.SELF), script_sha256=R.file_sha(Path(__file__)), main_analysis_sha256=R.file_sha(Path(MA.__file__)),
               tolerance=TOL, families={f: dry_run(f, index, main_design) for f in R.FAMILIES})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({f: dict(values_compared=v['values_compared'], max_abs_difference=v['max_abs_difference'],
                              identity=v['max_abs_recovery_G_plus_lambda_X_minus_1']) for f, v in out['families'].items()}, indent=1))


if __name__ == '__main__':
    main()
