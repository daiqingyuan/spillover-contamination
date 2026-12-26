"""Tests of scripts/run_llm_module_emulation_rehearsal_v01.py in the CPU test mode of the pilot runner."""
import json, os

os.environ['LLM_PILOT_TEST'] = '1'

import pytest

import run_llm_module_emulation_rehearsal_v01 as H
import run_llm_module_pilot_v01 as R
from test_prepare_llm_module_worlds_v01 import acquisition, build, similarity_file


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_emu_rehearsal')
    acq = acquisition(tmp / 'acq')
    build(acq, similarity_file(acq), tmp / 'worlds', test=True)
    saved = R.DESIGN_SHA
    R.DESIGN_SHA = None
    try:
        yield dict(tmp=tmp, worlds=tmp / 'worlds')
    finally:
        R.DESIGN_SHA = saved


@pytest.mark.skipif(not H.SELECTION.is_file(), reason='the selection of the learning rates is not in this copy of the project')
def test_jobs_and_one_job_in_the_test_mode(env, capsys):
    d = R.design()
    assert H.sessions(d) == ['qwen3_17b_emu_rehearsal', 'eurollm_17b_emu_rehearsal', 'granite4_1b_emu_rehearsal']
    H.main(['--session', 'granite4_1b_emu_rehearsal', '--list', '--worlds', str(env['worlds'])])
    jobs = json.loads(capsys.readouterr().out)
    assert jobs == [dict(id='emu_rehearsal_granite4_1b', kind='gate', family='granite4_1b', world='pilot_01', policy='C')]
    H.main(['--session', 'granite4_1b_emu_rehearsal', '--job', 'emu_rehearsal_granite4_1b', '--out', str(env['tmp'] / 'out'), '--worlds', str(env['worlds'])])
    r = R.read_result(env['tmp'] / 'out', 'emu_rehearsal_granite4_1b')
    g = r['gate']
    assert r['status'] == 'passed' and r['gate_passed'] is True and r['rehearsal'] is True and r['not_evidence'] is True and r['lr'] == 3e-08 and r['steps'] == R.TEST_STEPS
    assert g['step0_identical'] is True and g['emulation']['steps_completed'] == g['training']['steps_completed'] == R.TEST_STEPS
    assert g['emulation']['losses'][0] == g['training']['losses'][0] and g['emulation']['state_sha256'] != r['initial_state_sha256'] != g['training']['state_sha256']
    assert set(g['differences']) >= {'displacement_relative_l2', 'displacement_cosine', 'mean_loss_change_relative_difference', 'fragment_loss_change_correlation'}
    assert g['differences']['displacement_cosine'] > 0.9 and g['displacement']['parameters'] == r['parameter_count'] and r['peak_cuda_allocated_bytes'] is None
    assert r['emulation_sha256'] == R.file_sha(H.E.__file__) and r['pilot_runner_sha256'] == R.file_sha(R.__file__)
    with pytest.raises(RuntimeError, match='Unknown session'):
        H.job_list('granite4_1b_pilot', d)
    with pytest.raises(FileExistsError):
        H.main(['--session', 'granite4_1b_emu_rehearsal', '--job', 'emu_rehearsal_granite4_1b', '--out', str(env['tmp'] / 'out'), '--worlds', str(env['worlds'])])
