"""Frozen analysis of the TPAMI learning-rate pilot (protocol/tpami_lr_pilot_design_v01.json, selection_rule).

Runs once on an extracted pilot run directory. Verifies every job record, computes per-unit scaled MAE of the median
forecasts, applies the frozen learning-rate rule, and reports the engineering checks (GPU gates, repeats, Block-1
reproduction, TimesFM configuration comparison, timings). Descriptive only; no p-values.
Usage: python3 analyze_tpami_lr_pilot_v01.py --run RUN_DIR --block1-c-predictions PATH --block1-c-result PATH --out evidence/TPAMI_LR_PILOT_RESULT_v01.json
(Block-1 world_01 policy C: evaluation/C/predictions.npz and arms/C/result.json of the Block-1 worker-1 run copy.)
"""
from pathlib import Path
import argparse, hashlib, json, math, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01 as R  # job list, constants and data loaders only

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


def job_record(run, job_id):
    d = Path(run) / 'jobs' / job_id
    r = json.loads((d / 'result.json').read_text())
    require(r['status'] == 'passed' and r['job']['id'] == job_id and r['design_sha256'] == R.DESIGN_SHA, 'Job not passed: ' + job_id)
    pred = None
    if (d / 'predictions.npz').exists():
        require(R.file_sha(d / 'predictions.npz') == r['predictions']['file_sha256'], 'Predictions changed: ' + job_id)
        with np.load(d / 'predictions.npz', allow_pickle=False) as z:
            pred = {k: z[k] for k in z.files}
        require(R.array_hash(pred['median']) == r['predictions']['median_array_hash'], 'Median hash differs: ' + job_id)
    return r, pred


def scaled_mae(median, targets, scale):
    mae = np.abs(median.astype(np.float64) - targets).mean(axis=-1)  # [3, 64]
    return mae / scale[None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--block1-c-predictions', type=Path, required=True)
    ap.add_argument('--block1-c-result', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    require(R.file_sha(R.DESIGN) == R.DESIGN_SHA, 'Frozen design changed')
    design = json.loads(R.DESIGN.read_text())
    require(not a.out.exists(), 'Analysis runs once; output exists')
    jobs = R.job_list()
    recs, preds = {}, {}
    for j in jobs:
        recs[j['id']], preds[j['id']] = job_record(a.run, j['id'])
    gpus = sorted({recs[k]['environment']['gpu'] for k in recs})
    require(len(gpus) == 1, 'All jobs must use one GPU model')
    ev = {w: load_eval(w) for w in R.WORLDS}
    s = {}  # (family, world, model) -> [3, 64] scaled MAE
    for f in R.FAMILIES:
        for w in R.WORLDS:
            s[(f, w, 'F')] = scaled_mae(preds[f'F_{f}_{w}']['median'], *ev[w][:2])
            for lr in R.LRS[f]:
                for pol in ('C', 'Z'):
                    s[(f, w, f'{pol}@{lr:.0e}')] = scaled_mae(preds[f'train_{f}_{w}_{pol}_lr{lr:.0e}']['median'], *ev[w][:2])
    table = {}
    for f in R.FAMILIES:
        table[f] = {}
        for lr in R.LRS[f]:
            num = den = 0.0
            sc, sf = [], []
            for w in R.WORLDS:
                E = np.flatnonzero(ev[w][2]['Z'])
                z, c, fz = s[(f, w, f'Z@{lr:.0e}')][0], s[(f, w, f'C@{lr:.0e}')][0], s[(f, w, 'F')][0]
                num += math.fsum((z[E] - c[E]).tolist()); den += math.fsum(c[E].tolist())
                sc += c.tolist(); sf += fz.tolist()
            losses_ok = all(all(map(math.isfinite, recs[f'train_{f}_{w}_{p}_lr{lr:.0e}']['losses'])) for w in R.WORLDS for p in ('C', 'Z'))
            mean_c, mean_f = math.fsum(sc) / len(sc), math.fsum(sf) / len(sf)
            table[f][f'{lr:.0e}'] = dict(tau_rel=num / den, exposed_units=int(sum(ev[w][2]['Z'].sum() for w in R.WORLDS)),
                                         mean_scaled_mae_C_pre=mean_c, mean_scaled_mae_F_pre=mean_f, harm_ratio_C_over_F=mean_c / mean_f,
                                         finite_training=losses_ok, admissible=bool(losses_ok and mean_c <= 1.10 * mean_f))
    tau_ref = table['chronos2']['1e-06']['tau_rel']
    selection = {'chronos2': dict(learning_rate=1e-06, rule='kept from Block 1')}
    if tau_ref >= 0:
        for f in R.NEW:
            selection[f] = dict(learning_rate=1e-06, flag='inconclusive_reference')
    else:
        for f in R.NEW:
            adm = [lr for lr in R.LRS[f] if table[f][f'{lr:.0e}']['admissible']]
            neg = [lr for lr in adm if table[f][f'{lr:.0e}']['tau_rel'] < 0]
            if not adm:
                selection[f] = dict(learning_rate=None, flag='no_admissible_learning_rate')
            elif not neg:
                selection[f] = dict(learning_rate=max(adm), flag='no_detectable_effect')
            else:
                dist = {lr: abs(math.log(table[f][f'{lr:.0e}']['tau_rel'] / tau_ref)) for lr in neg}
                best = min(neg, key=lambda lr: (dist[lr], lr))
                selection[f] = dict(learning_rate=best, log_ratio_distance={f'{k:.0e}': v for k, v in dist.items()}, flag=None)
    # engineering checks
    gates = {f: dict(passed=recs[f'gate_{f}']['gate_passed'], equivalence=recs[f'gate_{f}']['selftest']['equivalence'],
                     bitwise_repeat=recs[f'gate_{f}']['selftest']['bitwise_repeat']) for f in R.NEW}
    repeats = {}
    for f in R.FAMILIES:
        r1, r2 = recs[f'train_{f}_pilot_01_Z_lr1e-06'], recs[f'repeat_{f}_pilot_01_Z_lr1e-06']
        repeats[f] = dict(final_state_identical=r1['final_state_sha256'] == r2['final_state_sha256'],
                          predictions_identical=r1['predictions']['median_array_hash'] == r2['predictions']['median_array_hash'],
                          losses_identical=r1['losses'] == r2['losses'])
    with np.load(a.block1_c_predictions, allow_pickle=False) as z:
        b1 = z['median']
    b1r = json.loads(a.block1_c_result.read_text())
    b1_gpu = b1r['platform']['cuda_device_name']
    rep = preds['block1_repro_chronos2_world_01_C']['median']
    diff = np.abs(rep.astype(np.float64) - b1.astype(np.float64))
    b1_targets, b1_scale, _ = load_eval('block1_world_01')
    block1 = dict(training_final_state_identical=recs['block1_repro_chronos2_world_01_C']['final_state_sha256'] == b1r['clone_final_state_sha256'],
                  bit_identical=bool(np.array_equal(rep, b1)), max_abs_diff=float(diff.max()),
                  max_rel_diff=float((diff / np.maximum(np.abs(b1.astype(np.float64)), 1e-12)).max()),
                  pilot_gpu=gpus[0], block1_gpu=b1_gpu, same_gpu_model=gpus[0] == b1_gpu,
                  mean_scaled_mae_pre_pilot=float(scaled_mae(rep, b1_targets, b1_scale)[0].mean()),
                  mean_scaled_mae_pre_block1=float(scaled_mae(b1, b1_targets, b1_scale)[0].mean()))
    tfm = {}
    for w in R.WORLDS:
        sr = scaled_mae(preds[f'F_timesfm25_{w}']['median_readme'], *ev[w][:2]); sf = s[('timesfm25', w, 'F')]
        tfm[w] = {p: dict(frozen=float(sf[i].mean()), readme=float(sr[i].mean())) for i, p in enumerate(PERIODS)}
    timing = {f: dict(mean_train_seconds=float(np.mean([recs[k]['train_seconds'] for k in recs if recs[k]['job']['family'] == f and 'train_seconds' in recs[k]])),
                      max_peak_cuda_allocated_bytes=int(max(recs[k].get('peak_cuda_allocated_bytes') or 0 for k in recs if recs[k]['job']['family'] == f)))
              for f in R.FAMILIES}
    out = dict(status='pilot_analysis_complete', design_sha256=R.DESIGN_SHA, analysis_sha256=R.file_sha(__file__),
               runner_sha256=R.file_sha(ROOT / 'scripts/run_tpami_lr_pilot_v01.py'), gpu=gpus[0], jobs_verified=len(recs),
               tau_ref=tau_ref, table=table, selection=selection, engineering_gates=gates, repeats=repeats,
               block1_reproduction=block1, timesfm_config_check=tfm, timing=timing,
               rule=design['selection_rule'], descriptive_only=True)
    a.out.write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    print(json.dumps(dict(tau_ref=tau_ref, selection=selection), indent=1))


if __name__ == '__main__':
    main()
