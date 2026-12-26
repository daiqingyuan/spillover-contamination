"""Frozen analysis of the TPAMI learning-rate pilot (protocol/tpami_lr_pilot_design_v01.json, selection_rule, with
protocol/tpami_lr_pilot_design_v01_amendment_a.json and _amendment_b.json; identical to the v01a analysis except that it
reads the v01b runner and requires amendment B in every job record).

Runs once on an extracted pilot run directory. Verifies every job record, computes per-unit scaled MAE of the median
forecasts, applies the frozen learning-rate rule, and reports the engineering checks (GPU gates, repeats, Block-1
reproduction, TimesFM configuration comparison, timings). Amendment A: a new-family training job may end with status
'nonfinite'; any (family, learning rate) with such a job is not admissible and has no tau_rel. Also reports tau_rel on
each pilot world separately and the choice each world alone would give (descriptive). No p-values.
Usage: python3 analyze_tpami_lr_pilot_v01b.py --run RUN_DIR --block1-c-predictions PATH --block1-c-result PATH --out evidence/TPAMI_LR_PILOT_RESULT_v01b.json
(Block-1 world_01 policy C: evaluation/C/predictions.npz and arms/C/result.json of the Block-1 worker-1 run copy.)
"""
from pathlib import Path
import argparse, json, math, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01b as R  # job list, constants and data loaders only

PERIODS = R.PERIODS


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def load_eval(world):
    d = R.world_dir(world)
    meta = json.loads((d / 'world_metadata.json').read_text())
    require(R.file_sha(d / 'evaluation.npz') == meta['evaluation_sha256'], 'evaluation.npz changed')
    with np.load(d / 'evaluation.npz', allow_pickle=False) as z:
        ev = {k: z[k] for k in z.files}
    targets = np.stack([ev[p + '_target'] for p in PERIODS]).astype(np.float64)  # [3, 64, 16]
    scale = ev['scale_lag7_fixed_pre_context'].astype(np.float64)
    assign = None
    if world != 'block1_world_01':
        with np.load(d / 'assignments.npz', allow_pickle=False) as z:
            assign = {k: z[k].astype(int) for k in z.files}
    return targets, scale, assign


def job_record(run, job):
    job_id = job['id']
    d = Path(run) / 'jobs' / job_id
    r = json.loads((d / 'result.json').read_text())
    require(r['job']['id'] == job_id and r['design_sha256'] == R.DESIGN_SHA and r.get('amendment_sha256') == R.AMENDMENT_SHA
            and r.get('amendment_b_sha256') == R.AMENDMENT_B_SHA,
            'Job record not bound to the design and amendment: ' + job_id)
    may_be_nonfinite = job['kind'] == 'train' and job['family'] in R.NEW
    require(r['status'] == 'passed' or (may_be_nonfinite and r['status'] == 'nonfinite'), f"Job status {r['status']}: {job_id}")
    pred = None
    if r['status'] == 'passed' and job['kind'] != 'gate':
        require(R.file_sha(d / 'predictions.npz') == r['predictions']['file_sha256'], 'Predictions changed: ' + job_id)
        with np.load(d / 'predictions.npz', allow_pickle=False) as z:
            pred = {k: z[k] for k in z.files}
        require(R.array_hash(pred['median']) == r['predictions']['median_array_hash'], 'Median hash differs: ' + job_id)
    if r['status'] == 'nonfinite':
        require(not (d / 'predictions.npz').exists() and r['nonfinite']['stage'] in ('loss', 'gradient', 'prediction'),
                'Inconsistent nonfinite record: ' + job_id)
    return r, pred


def scaled_mae(median, targets, scale):
    mae = np.abs(median.astype(np.float64) - targets).mean(axis=-1)  # [3, 64]
    return mae / scale[None, :]


def driver_of(rec):
    probe = rec.get('cuda_device_probe') or {}
    if probe.get('driver_versions'):
        return ','.join(probe['driver_versions'])
    smi = (rec.get('environment') or {}).get('nvidia_smi') or ''
    return smi.split(',')[0].strip() if smi else None


def choose(table_f, lrs, tau_ref):
    """The frozen choice rule (design v01 selection_rule.choice) for one family."""
    if tau_ref is None or tau_ref >= 0:
        return dict(learning_rate=1e-06, flag='inconclusive_reference')
    adm = [lr for lr in lrs if table_f[f'{lr:.0e}']['admissible']]
    neg = [lr for lr in adm if table_f[f'{lr:.0e}']['tau_rel'] < 0]
    if not adm:
        return dict(learning_rate=None, flag='no_admissible_learning_rate')
    if not neg:
        return dict(learning_rate=max(adm), flag='no_detectable_effect')
    dist = {lr: abs(math.log(table_f[f'{lr:.0e}']['tau_rel'] / tau_ref)) for lr in neg}
    best = min(neg, key=lambda lr: (dist[lr], lr))
    return dict(learning_rate=best, log_ratio_distance={f'{k:.0e}': v for k, v in dist.items()}, flag=None)


def build_table(worlds, s, ev, statuses):
    """tau_rel and admissibility per (family, lr) pooled over the given worlds; None where a training did not pass."""
    table = {}
    for f in R.FAMILIES:
        table[f] = {}
        for lr in R.LRS[f]:
            ids = [f'train_{f}_{w}_{p}_lr{lr:.0e}' for w in worlds for p in ('C', 'Z')]
            st = {k: statuses[k] for k in ids}
            row = dict(training_status=st, finite_training=all(v == 'passed' for v in st.values()))
            if row['finite_training']:
                num = den = 0.0
                sc, sf = [], []
                for w in worlds:
                    E = np.flatnonzero(ev[w][2]['Z'])
                    z, c, fz = s[(f, w, f'Z@{lr:.0e}')][0], s[(f, w, f'C@{lr:.0e}')][0], s[(f, w, 'F')][0]
                    num += math.fsum((z[E] - c[E]).tolist()); den += math.fsum(c[E].tolist())
                    sc += c.tolist(); sf += fz.tolist()
                mean_c, mean_f = math.fsum(sc) / len(sc), math.fsum(sf) / len(sf)
                row.update(tau_rel=num / den, exposed_units=int(sum(ev[w][2]['Z'].sum() for w in worlds)),
                           mean_scaled_mae_C_pre=mean_c, mean_scaled_mae_F_pre=mean_f, harm_ratio_C_over_F=mean_c / mean_f,
                           admissible=bool(mean_c <= 1.10 * mean_f))
            else:
                row.update(tau_rel=None, admissible=False)
            table[f][f'{lr:.0e}'] = row
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--block1-c-predictions', type=Path, required=True)
    ap.add_argument('--block1-c-result', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    require(R.file_sha(R.DESIGN) == R.DESIGN_SHA and R.file_sha(R.AMENDMENT) == R.AMENDMENT_SHA
            and R.file_sha(R.AMENDMENT_B) == R.AMENDMENT_B_SHA, 'Frozen design or amendment changed')
    design = json.loads(R.DESIGN.read_text()); amendment = json.loads(R.AMENDMENT.read_text())
    require(not a.out.exists(), 'Analysis runs once; output exists')
    jobs = R.job_list()
    recs, preds = {}, {}
    for j in jobs:
        recs[j['id']], preds[j['id']] = job_record(a.run, j)
    statuses = {k: r['status'] for k, r in recs.items()}
    gpus = sorted({recs[k]['environment']['gpu'] for k in recs})
    require(gpus == [R.REQUIRED_GPU], 'All jobs must run on ' + R.REQUIRED_GPU + f'; got {gpus}')
    drivers = sorted({driver_of(recs[k]) for k in recs} - {None})
    ev = {w: load_eval(w) for w in R.WORLDS}
    s = {}  # (family, world, model) -> [3, 64] scaled MAE
    for f in R.FAMILIES:
        for w in R.WORLDS:
            s[(f, w, 'F')] = scaled_mae(preds[f'F_{f}_{w}']['median'], *ev[w][:2])
            for lr in R.LRS[f]:
                for pol in ('C', 'Z'):
                    k = f'train_{f}_{w}_{pol}_lr{lr:.0e}'
                    if statuses[k] == 'passed':
                        s[(f, w, f'{pol}@{lr:.0e}')] = scaled_mae(preds[k]['median'], *ev[w][:2])
    table = build_table(R.WORLDS, s, ev, statuses)
    tau_ref = table['chronos2']['1e-06']['tau_rel']
    selection = {'chronos2': dict(learning_rate=1e-06, rule='kept from Block 1')}
    for f in R.NEW:
        selection[f] = choose(table[f], R.LRS[f], tau_ref)
    by_world = {}
    for w in R.WORLDS:
        tw = build_table((w,), s, ev, statuses)
        ref_w = tw['chronos2']['1e-06']['tau_rel']
        by_world[w] = dict(tau_ref=ref_w, tau_rel={f: {k: v['tau_rel'] for k, v in tw[f].items()} for f in R.NEW},
                           choice={f: choose(tw[f], R.LRS[f], ref_w)['learning_rate'] for f in R.NEW})
    stability = {f: dict(pooled=selection[f]['learning_rate'], **{w: by_world[w]['choice'][f] for w in R.WORLDS},
                         same_as_pooled_in_both_worlds=len({selection[f]['learning_rate']} | {by_world[w]['choice'][f] for w in R.WORLDS}) == 1)
                 for f in R.NEW}
    nonfinite = {k: dict(stage=r['nonfinite']['stage'], step=r['nonfinite']['step'], steps_completed=r.get('steps_completed'))
                 for k, r in recs.items() if r['status'] == 'nonfinite'}
    # engineering checks
    gates = {f: dict(passed=recs[f'gate_{f}']['gate_passed'], equivalence=recs[f'gate_{f}']['selftest']['equivalence'],
                     bitwise_repeat=recs[f'gate_{f}']['selftest']['bitwise_repeat']) for f in R.NEW}
    repeats = {}
    for f in R.FAMILIES:
        r1, r2 = recs[f'train_{f}_pilot_01_Z_lr1e-06'], recs[f'repeat_{f}_pilot_01_Z_lr1e-06']
        rep = dict(status_original=r1['status'], status_repeat=r2['status'], status_identical=r1['status'] == r2['status'],
                   final_state_identical=r1['final_state_sha256'] == r2['final_state_sha256'], losses_identical=r1['losses'] == r2['losses'])
        if r1['status'] == r2['status'] == 'passed':
            rep['predictions_identical'] = r1['predictions']['median_array_hash'] == r2['predictions']['median_array_hash']
        rep['determinism_failure'] = not (rep['status_identical'] and rep['final_state_identical'] and rep['losses_identical']
                                          and rep.get('predictions_identical', True))
        repeats[f] = rep
    with np.load(a.block1_c_predictions, allow_pickle=False) as z:
        b1 = z['median']
    b1r = json.loads(a.block1_c_result.read_text())
    b1_gpu = b1r['platform']['cuda_device_name']
    b1_driver = ','.join(b1r['cuda_device_probe']['driver_versions'])
    repro = recs['block1_repro_chronos2_world_01_C']
    rep = preds['block1_repro_chronos2_world_01_C']['median']
    diff = np.abs(rep.astype(np.float64) - b1.astype(np.float64))
    b1_targets, b1_scale, _ = load_eval('block1_world_01')
    block1 = dict(training_final_state_identical=repro['final_state_sha256'] == b1r['clone_final_state_sha256'],
                  bit_identical=bool(np.array_equal(rep, b1)), max_abs_diff=float(diff.max()),
                  max_rel_diff=float((diff / np.maximum(np.abs(b1.astype(np.float64)), 1e-12)).max()),
                  pilot_gpu=gpus[0], block1_gpu=b1_gpu, same_gpu_model=gpus[0] == b1_gpu,
                  pilot_driver=driver_of(repro), block1_driver=b1_driver, same_driver=driver_of(repro) == b1_driver,
                  mean_scaled_mae_pre_pilot=float(scaled_mae(rep, b1_targets, b1_scale)[0].mean()),
                  mean_scaled_mae_pre_block1=float(scaled_mae(b1, b1_targets, b1_scale)[0].mean()))
    tfm = {}
    for w in R.WORLDS:
        sr = scaled_mae(preds[f'F_timesfm25_{w}']['median_readme'], *ev[w][:2]); sf = s[('timesfm25', w, 'F')]
        tfm[w] = {p: dict(frozen=float(sf[i].mean()), readme=float(sr[i].mean())) for i, p in enumerate(PERIODS)}
    timing = {f: dict(mean_train_seconds=float(np.mean([recs[k]['train_seconds'] for k in recs
                                                        if recs[k]['job']['family'] == f and 'train_seconds' in recs[k]])),
                      max_peak_cuda_allocated_bytes=int(max(recs[k].get('peak_cuda_allocated_bytes') or 0 for k in recs if recs[k]['job']['family'] == f)))
              for f in R.FAMILIES}
    out = dict(status='pilot_analysis_complete', design_sha256=R.DESIGN_SHA, amendment_sha256=R.AMENDMENT_SHA,
               amendment_b_sha256=R.AMENDMENT_B_SHA,
               analysis_sha256=R.file_sha(__file__), runner_sha256=R.file_sha(ROOT / 'scripts/run_tpami_lr_pilot_v01b.py'),
               gpu=gpus[0], drivers=drivers, jobs_verified=len(recs), job_status_counts={v: list(statuses.values()).count(v) for v in sorted(set(statuses.values()))},
               nonfinite_jobs=nonfinite, tau_ref=tau_ref, table=table, selection=selection,
               by_world=by_world, selection_stability=stability, engineering_gates=gates, repeats=repeats,
               block1_reproduction=block1, timesfm_config_check=tfm, timing=timing,
               rule=design['selection_rule'], amendment_changes=amendment['changes'], descriptive_only=True)
    a.out.write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    print(json.dumps(dict(tau_ref=tau_ref, selection=selection, stability=stability, nonfinite_jobs=sorted(nonfinite)), indent=1))


if __name__ == '__main__':
    main()
