"""Tests for the frozen pilot analysis on fabricated job records (no model, no GPU).
Run from the project root: python3 -m pytest -q scripts/test_analyze_tpami_lr_pilot_v01.py"""
import json, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_lr_pilot_v01 as R

EFFECT = {('chronos2', 1e-06): 0.10, ('timesfm25', 1e-06): 0.20, ('timesfm25', 3e-06): 0.50, ('timesfm25', 1e-05): 0.90,
          ('moirai2', 1e-06): 0.02, ('moirai2', 3e-06): 0.06, ('moirai2', 1e-05): 0.20,
          ('tirex', 1e-06): 0.0, ('tirex', 3e-06): 0.0, ('tirex', 1e-05): 0.0}
HARM = {('tirex', 1e-05): 1.5}  # C-model error multiplier that makes tirex 1e-5 inadmissible


def targets(world):
    with np.load(R.world_dir(world) / 'evaluation.npz') as z:
        return np.stack([z[p + '_target'] for p in R.PERIODS]).astype(np.float32)


def write_job(run, job, median, extra=None, **fields):
    d = run / 'jobs' / job['id']; d.mkdir(parents=True)
    arrays = dict(median=median.astype(np.float32), **(extra or {}))
    np.savez(d / 'predictions.npz', **arrays)
    rec = dict(job=job, status='passed', design_sha256=R.DESIGN_SHA, environment=dict(gpu='NVIDIA A100-SXM4-40GB'),
               predictions=dict(file_sha256=R.file_sha(d / 'predictions.npz'), median_array_hash=R.array_hash(arrays['median'])),
               peak_cuda_allocated_bytes=1, **fields)
    (d / 'result.json').write_text(json.dumps(rec))


def fabricate(run, repeat_differs=False):
    b1_median = None
    for job in R.job_list():
        f = job['family']
        if job['kind'] == 'gate':
            write_job(run, job, np.zeros((3, 64, 16)), gate_passed=True,
                      selftest=dict(equivalence=dict(max_abs=0.0, max_rel=0.0, bit_identical=True), bitwise_repeat=True))
            continue
        T = targets(job['world'])
        if job['world'] == 'block1_world_01':
            b1_median = (T * 1.3).astype(np.float32)
            write_job(run, job, b1_median, losses=[0.1] * 96, final_state_sha256='b1', train_seconds=1.0)
            continue
        if job['kind'] == 'f_eval':
            extra = {'median_readme': (T * 1.25).astype(np.float32)} if f == 'timesfm25' else None
            write_job(run, job, T * 1.3, extra)
            continue
        lr, pol = job['lr'], job['policy']
        with np.load(R.world_dir(job['world']) / 'assignments.npz') as z:
            exposed = z['Z'].astype(bool)
        err = np.full(64, 0.3 * HARM.get((f, lr), 1.0))
        if pol == 'Z':
            err[exposed] = 0.3 * HARM.get((f, lr), 1.0) * (1 - EFFECT[(f, lr)])
        med = T * (1 + err[None, :, None])
        state = 'r' if (job['id'].startswith('repeat') and repeat_differs) else 's'
        write_job(run, job, med, losses=[0.1] * 96, final_state_sha256=state + job['id'].replace('repeat', 'train'), train_seconds=2.0)
    np.savez(run / 'b1_C.npz', median=b1_median)
    (run / 'b1_C_result.json').write_text(json.dumps(dict(clone_final_state_sha256='b1', platform=dict(cuda_device_name='NVIDIA A100-SXM4-40GB'))))


def run_analysis(tmp_path, **kw):
    run = tmp_path / 'run'; run.mkdir()
    fabricate(run, **kw)
    out = tmp_path / 'result.json'
    subprocess.run([sys.executable, str(ROOT / 'scripts/analyze_tpami_lr_pilot_v01.py'), '--run', str(run),
                    '--block1-c-predictions', str(run / 'b1_C.npz'), '--block1-c-result', str(run / 'b1_C_result.json'),
                    '--out', str(out)], check=True, capture_output=True)
    return json.loads(out.read_text())


def test_selection_rule(tmp_path):
    r = run_analysis(tmp_path)
    assert r['tau_ref'] == pytest.approx(-0.10, abs=1e-6)
    assert r['table']['timesfm25']['3e-06']['tau_rel'] == pytest.approx(-0.50, abs=1e-6)
    assert r['selection']['timesfm25']['learning_rate'] == 1e-06       # |ln 2| beats |ln 5| and |ln 9|
    assert r['selection']['moirai2']['learning_rate'] == 3e-06         # |ln 0.6| beats |ln 0.2| and |ln 2|
    assert r['table']['tirex']['1e-05']['admissible'] is False         # C error 1.5x the F error
    assert r['selection']['tirex'] == dict(learning_rate=3e-06, flag='no_detectable_effect')
    assert r['block1_reproduction']['bit_identical'] is True and r['block1_reproduction']['training_final_state_identical'] is True
    assert r['block1_reproduction']['same_gpu_model'] is True
    assert all(v['final_state_identical'] for v in r['repeats'].values())
    assert r['timesfm_config_check']['pilot_01']['pre']['readme'] < r['timesfm_config_check']['pilot_01']['pre']['frozen']


def test_repeat_difference_is_reported(tmp_path):
    r = run_analysis(tmp_path, repeat_differs=True)
    assert not any(v['final_state_identical'] for v in r['repeats'].values())


def test_analysis_refuses_second_run(tmp_path):
    run_analysis(tmp_path)
    with pytest.raises(subprocess.CalledProcessError):
        subprocess.run([sys.executable, str(ROOT / 'scripts/analyze_tpami_lr_pilot_v01.py'), '--run', str(tmp_path / 'run'),
                        '--block1-c-predictions', str(tmp_path / 'run/b1_C.npz'), '--block1-c-result', str(tmp_path / 'run/b1_C_result.json'),
                        '--out', str(tmp_path / 'result.json')],
                       check=True, capture_output=True)
