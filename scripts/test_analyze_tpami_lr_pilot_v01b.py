"""Tests for the pilot analysis with amendments A and B on fabricated job records (no model, no GPU).
Run from the project root: python3 -m pytest -q scripts/test_analyze_tpami_lr_pilot_v01b.py"""
import json, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01b as R

EFFECT = {('chronos2', 1e-06): 0.10, ('timesfm25', 1e-06): 0.20, ('timesfm25', 3e-06): 0.50, ('timesfm25', 1e-05): 0.90,
          ('moirai2', 1e-06): 0.02, ('moirai2', 3e-06): 0.06, ('moirai2', 1e-05): 0.20,
          ('tirex', 1e-06): 0.0, ('tirex', 3e-06): 0.0, ('tirex', 1e-05): 0.0}
HARM = {('tirex', 1e-05): 1.5}  # C-model error multiplier that makes tirex 1e-5 inadmissible
GPU = 'NVIDIA A100-SXM4-40GB'
SCRIPT = ROOT / 'scripts/analyze_tpami_lr_pilot_v01b.py'


def targets(world):
    with np.load(R.world_dir(world) / 'evaluation.npz') as z:
        return np.stack([z[p + '_target'] for p in R.PERIODS]).astype(np.float32)


def base_record(job, gpu=GPU):
    env = dict(gpu=gpu, nvidia_smi='580.82.07, ' + gpu)
    rec = dict(job=job, status='passed', design_sha256=R.DESIGN_SHA, amendment_sha256=R.AMENDMENT_SHA,
               amendment_b_sha256=R.AMENDMENT_B_SHA, environment=env,
               peak_cuda_allocated_bytes=1)
    if job['family'] == 'chronos2':
        rec['cuda_device_probe'] = dict(driver_versions=['580.82.07'])
    return rec


def write_job(run, job, median, extra=None, gpu=GPU, **fields):
    d = run / 'jobs' / job['id']; d.mkdir(parents=True)
    rec = base_record(job, gpu)
    if median is not None:
        arrays = dict(median=median.astype(np.float32), **(extra or {}))
        np.savez(d / 'predictions.npz', **arrays)
        rec['predictions'] = dict(file_sha256=R.file_sha(d / 'predictions.npz'), median_array_hash=R.array_hash(arrays['median']))
    rec.update(fields)
    (d / 'result.json').write_text(json.dumps(rec))


def write_nonfinite(run, job, stage='gradient', step=40, with_predictions=False):
    d = run / 'jobs' / job['id']; d.mkdir(parents=True)
    rec = base_record(job)
    rec.update(status='nonfinite', nonfinite=dict(stage=stage, step=step, value='nan'), nonfinite_message='x',
               losses=[0.1] * step, final_state_sha256='nf' + job['id'], train_seconds=1.0, steps_completed=step)
    if with_predictions:
        np.savez(d / 'predictions.npz', median=np.zeros((3, 64, 16), np.float32))
    (d / 'result.json').write_text(json.dumps(rec))


def fabricate(run, nonfinite=(), repeat_nonfinite=False, bad_nonfinite_record=False, chronos_nonfinite=False, gpu=GPU):
    b1_median = None
    for job in R.job_list():
        f = job['family']
        if job['kind'] == 'gate':
            write_job(run, job, None, gpu=gpu, gate_passed=True,
                      selftest=dict(equivalence=dict(max_abs=0.0, max_rel=0.0, bit_identical=True), bitwise_repeat=True))
            continue
        T = targets(job['world'])
        if job['world'] == 'block1_world_01':
            b1_median = (T * 1.3).astype(np.float32)
            write_job(run, job, b1_median, gpu=gpu, losses=[0.1] * 96, final_state_sha256='b1', train_seconds=1.0)
            continue
        if job['kind'] == 'f_eval':
            extra = {'median_readme': (T * 1.25).astype(np.float32)} if f == 'timesfm25' else None
            write_job(run, job, T * 1.3, extra, gpu=gpu)
            continue
        if job['id'] in nonfinite or (repeat_nonfinite and job['id'] == 'repeat_moirai2_pilot_01_Z_lr1e-06'):
            write_nonfinite(run, job, with_predictions=bad_nonfinite_record)
            continue
        if chronos_nonfinite and job['id'] == 'train_chronos2_pilot_02_Z_lr1e-06':
            write_nonfinite(run, job)
            continue
        lr, pol = job['lr'], job['policy']
        with np.load(R.world_dir(job['world']) / 'assignments.npz') as z:
            exposed = z['Z'].astype(bool)
        err = np.full(64, 0.3 * HARM.get((f, lr), 1.0))
        if pol == 'Z':
            err[exposed] = 0.3 * HARM.get((f, lr), 1.0) * (1 - EFFECT[(f, lr)])
        med = T * (1 + err[None, :, None])
        write_job(run, job, med, gpu=gpu, losses=[0.1] * 96, final_state_sha256='s' + job['id'].replace('repeat', 'train'),
                  train_seconds=2.0, steps_completed=96)
    np.savez(run / 'b1_C.npz', median=b1_median)
    (run / 'b1_C_result.json').write_text(json.dumps(dict(clone_final_state_sha256='b1', platform=dict(cuda_device_name=GPU),
                                                          cuda_device_probe=dict(driver_versions=['580.82.07']))))


def analyse(run, out):
    return subprocess.run([sys.executable, str(SCRIPT), '--run', str(run), '--block1-c-predictions', str(run / 'b1_C.npz'),
                           '--block1-c-result', str(run / 'b1_C_result.json'), '--out', str(out)], capture_output=True, text=True)


def run_analysis(tmp_path, **kw):
    run = tmp_path / 'run'; run.mkdir()
    fabricate(run, **kw)
    out = tmp_path / 'result.json'
    p = analyse(run, out)
    assert p.returncode == 0, p.stderr
    return json.loads(out.read_text())


def test_selection_rule_without_nonfinite(tmp_path):
    r = run_analysis(tmp_path)
    assert r['tau_ref'] == pytest.approx(-0.10, abs=1e-6)
    assert r['table']['timesfm25']['3e-06']['tau_rel'] == pytest.approx(-0.50, abs=1e-6)
    assert r['selection']['timesfm25']['learning_rate'] == 1e-06
    assert r['selection']['moirai2']['learning_rate'] == 3e-06
    assert r['table']['tirex']['1e-05']['admissible'] is False
    assert r['selection']['tirex'] == dict(learning_rate=3e-06, flag='no_detectable_effect')
    assert r['job_status_counts'] == {'passed': 56} and r['nonfinite_jobs'] == {}
    assert all(v['same_as_pooled_in_both_worlds'] for v in r['selection_stability'].values())
    assert r['by_world']['pilot_01']['tau_rel']['timesfm25']['3e-06'] == pytest.approx(-0.50, abs=1e-6)
    b = r['block1_reproduction']
    assert b['bit_identical'] and b['training_final_state_identical'] and b['same_gpu_model'] and b['same_driver']
    assert not any(v['determinism_failure'] for v in r['repeats'].values())


def test_nonfinite_grid_point_is_inadmissible_and_run_is_analysed(tmp_path):
    r = run_analysis(tmp_path, nonfinite=('train_moirai2_pilot_01_Z_lr3e-06', 'train_timesfm25_pilot_02_C_lr1e-05'))
    m = r['table']['moirai2']['3e-06']
    assert m['tau_rel'] is None and m['admissible'] is False and m['training_status']['train_moirai2_pilot_01_Z_lr3e-06'] == 'nonfinite'
    assert r['selection']['moirai2']['learning_rate'] == 1e-05      # |ln 2| beats |ln 0.2| once 3e-6 is out
    assert r['table']['timesfm25']['1e-05']['admissible'] is False
    assert r['selection']['timesfm25']['learning_rate'] == 1e-06
    assert r['job_status_counts'] == {'nonfinite': 2, 'passed': 54}
    assert r['nonfinite_jobs']['train_moirai2_pilot_01_Z_lr3e-06'] == dict(stage='gradient', step=40, steps_completed=40)
    # pilot_02 alone still sees moirai2 3e-6, so its choice differs from the pooled one
    assert r['by_world']['pilot_02']['choice']['moirai2'] == 3e-06
    assert r['selection_stability']['moirai2']['same_as_pooled_in_both_worlds'] is False


def test_repeat_status_mismatch_is_a_determinism_failure(tmp_path):
    r = run_analysis(tmp_path, repeat_nonfinite=True)
    assert r['repeats']['moirai2']['determinism_failure'] is True and r['repeats']['moirai2']['status_identical'] is False
    assert not r['repeats']['timesfm25']['determinism_failure']


@pytest.mark.parametrize('kw', [dict(chronos_nonfinite=True),
                                dict(nonfinite=('train_tirex_pilot_01_C_lr1e-06',), bad_nonfinite_record=True),
                                dict(gpu='NVIDIA A100-SXM4-80GB')])
def test_refusals(tmp_path, kw):
    run = tmp_path / 'run'; run.mkdir()
    fabricate(run, **kw)
    p = analyse(run, tmp_path / 'result.json')
    assert p.returncode != 0 and not (tmp_path / 'result.json').exists()


def test_analysis_refuses_second_run(tmp_path):
    run_analysis(tmp_path)
    p = analyse(tmp_path / 'run', tmp_path / 'result.json')
    assert p.returncode != 0


def test_record_without_amendment_b_is_refused(tmp_path):
    run = tmp_path / 'run'; run.mkdir()
    fabricate(run)
    p = run / 'jobs' / 'F_moirai2_pilot_01' / 'result.json'
    rec = json.loads(p.read_text()); rec.pop('amendment_b_sha256'); p.write_text(json.dumps(rec))
    out = analyse(run, tmp_path / 'result.json')
    assert out.returncode != 0 and not (tmp_path / 'result.json').exists()
