# E4 copy of scripts/test_run_llm_module_formal_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/test_run_llm_module_formal_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Tests of scripts/run_llm_module_strength_v01.py in the CPU test mode of the pilot runner, on 16 synthetic formal worlds."""
import json, os

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest

import llm_module_formal_inputs_v01 as F
import prepare_llm_module_worlds_v01 as W
import run_llm_module_strength_v01 as X
import run_llm_module_pilot_v01 as R
from test_prepare_llm_module_worlds_v01 import TOKS, acquisition, similarity_file

FAMILY = 'granite4_1b'
POLICIES = ['C', 'Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T']


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_strength_run')
    seed = json.loads(X.DESIGN.read_text())['master_seed']
    folder = acquisition(tmp / 'acq', n_pairs=1100, n_background=1600, test=True)
    (folder / 'report.json').write_text(json.dumps(dict(design_frozen=True, test=True, master_seed=seed)))
    (folder / 'manifest.json').write_text(json.dumps(dict(design_sha256='x', files={n: dict(sha256=W.file_sha(folder / n)) for n in W.INPUT_FILES})))
    saved = F.ACQ_DESIGN_SHA, F.WORLDS_DESIGN_SHA, X.DESIGN_SHA
    F.ACQ_DESIGN_SHA = F.WORLDS_DESIGN_SHA = X.DESIGN_SHA = None
    try:
        F.build_worlds(folder, similarity_file(folder), tmp / 'worlds', TOKS, {}, test=True)
        d = X.design()
        man = X.open_worlds(d, tmp / 'worlds')
        yield dict(tmp=tmp, worlds=tmp / 'worlds', d=d, man=man)
    finally:
        F.ACQ_DESIGN_SHA, F.WORLDS_DESIGN_SHA, X.DESIGN_SHA = saved


def run(env, session, job_id, out='out', extra=()):
    X.main(['--session', session, '--job', job_id, '--out', str(env['tmp'] / out / session), '--worlds', str(env['worlds']), *extra])
    return R.read_result(env['tmp'] / out / session, job_id)


def test_sessions_and_job_lists(env):
    d, man = env['d'], env['man']
    assert d['policies'] == POLICIES == man['policies'] and {f: v['learning_rate'] for f, v in d['families'].items()} == dict(qwen3_17b=1e-06, eurollm_17b=1e-06, granite4_1b=3e-07)
    assert X.sessions(d) == [f'{f}_{k}_{p}' for k in ('emu', 'train') for f in ('qwen3_17b', 'eurollm_17b', 'granite4_1b') for p in 'ab']
    assert X.parts(man) == dict(a=[f'world_{k:02d}' for k in range(1, 9)], b=[f'world_{k:02d}' for k in range(9, 17)])
    assert X.parts(dict(world_keys=list('abcdefghi'))) == dict(a=list('abcde'), b=list('fghi'))
    for kind in ('emu', 'train'):
        a, b = X.job_list(f'{FAMILY}_{kind}_a', d, man), X.job_list(f'{FAMILY}_{kind}_b', d, man)
        ids = [j['id'] for j in a]
        assert len(a) == 74 and len(b) == 75 and len(set(ids)) == 74 and ids[0] == f'gate_{FAMILY}' and ids[1:9] == [f'f_eval_{FAMILY}_world_{k:02d}' for k in range(1, 9)]
        assert ids[9:73] == [f'{kind}_{FAMILY}_world_{k:02d}_{p}' for k in range(1, 9) for p in POLICIES] and all(j['lr'] == 3e-07 and j['stage'] == 'A' and j['kind'] == kind for j in a[9:])
        assert a[73] == dict(a[9], id=f'{kind}_{FAMILY}_world_01_C_again', same_as=f'{kind}_{FAMILY}_world_01_C') and not any('repeat_of' in j for j in a + b)
        assert b[9]['id'] == f'{kind}_{FAMILY}_world_09_C' and b[73]['same_as'] == b[9]['id']
        assert b[74] == dict(a[9], id=f'{kind}_{FAMILY}_world_01_C_as_in_a', as_in_session=f'{FAMILY}_{kind}_a', as_job=a[9]['id'])
    a = X.job_list(f'{FAMILY}_emu_a', d, man)
    cont = X.job_list(f'{FAMILY}_emu_a', d, man, resume_after=f'emu_{FAMILY}_world_02_Q', part=1)
    assert cont[0]['id'] == f'gate_{FAMILY}_resumed1' and cont[1] == dict(a[9], id=f'emu_{FAMILY}_world_01_C_resumed1', resumed_job=a[9]['id'])
    assert [j['id'] for j in cont[2:-1]] == [j['id'] for j in a[9 + 8 + 5:73]] and cont[-1]['same_as'] == cont[1]['id'] and cont[-1]['id'] == a[73]['id']
    early = X.job_list(f'{FAMILY}_emu_a', d, man, resume_after=f'f_eval_{FAMILY}_world_03', part=2)
    assert [j['id'] for j in early] == [f'gate_{FAMILY}_resumed2'] + [j['id'] for j in a[4:]] and early[-1]['same_as'] == a[9]['id']
    after_gate = X.job_list(f'{FAMILY}_emu_a', d, man, resume_after=f'gate_{FAMILY}', part=1)          # the session completed its gate only
    assert after_gate == [dict(a[0], id=f'gate_{FAMILY}_resumed1')] + a[1:]
    for bad in (dict(resume_after=f'gate_{FAMILY}_resumed1', part=2), dict(resume_after='other', part=1), dict(resume_after=a[9]['id']), dict(resume_after=a[9]['id'], part=0), dict(part=1)):
        with pytest.raises(RuntimeError):
            X.job_list(f'{FAMILY}_emu_a', d, man, **bad)
    with pytest.raises(RuntimeError, match='Unknown session'):
        X.job_list(f'{FAMILY}_pilot', d, man)


def test_emulation_and_training_jobs_of_one_world(env):
    emu, trn = f'{FAMILY}_emu_a', f'{FAMILY}_train_a'
    arrays = R.load_world('world_01')[1]
    head = lambda p: R.intended_batches(R.policy_fragments(arrays, FAMILY, p), arrays['schedule'])[:R.TEST_STEPS]
    Q = next(p for p in POLICIES[1:] if head(p) != head('C'))          # a policy whose first batches (the steps of the test mode) differ from the control
    for session in (emu, trn):
        assert run(env, session, f'gate_{FAMILY}')['gate_passed'] is True
        assert run(env, session, f'f_eval_{FAMILY}_world_01')['status'] == 'passed'
    e = {p: run(env, emu, f'emu_{FAMILY}_world_01_{p}') for p in ('C', Q)}
    t = {p: run(env, trn, f'train_{FAMILY}_world_01_{p}') for p in ('C', Q)}
    f_e, f_t = (R.read_result(env['tmp'] / 'out' / s, f'f_eval_{FAMILY}_world_01') for s in (emu, trn))
    assert f_e['evaluation']['arrays'] == f_t['evaluation']['arrays'] and f_e['initial_state_sha256'] == e['C']['initial_state_sha256'] == t['C']['initial_state_sha256']
    for p in ('C', Q):
        assert e[p]['status'] == t[p]['status'] == 'passed' and e[p]['parameters_unchanged_by_emulation'] is True and e[p]['job']['kind'] == 'emu'
        assert e[p]['intended_batches'] == t[p]['intended_batches'] and e[p]['training_seed'] == t[p]['training_seed'] and e[p]['learning_rates'] == t[p]['learning_rates']
        assert e[p]['losses'][0] == t[p]['losses'][0] and e[p]['grad_norms_before_clipping'][0] == t[p]['grad_norms_before_clipping'][0] and e[p]['steps_completed'] == R.TEST_STEPS
        assert e[p]['final_state_sha256'] != e[p]['initial_state_sha256'] and e[p]['displacement_norm'] > 0 and e[p]['evaluation']['finite'] is True
        assert e[p]['design_sha256'] == R.file_sha(X.DESIGN) and e[p]['emulation_sha256'] == R.file_sha(X.E.__file__) and e[p]['pilot_runner_sha256'] == R.file_sha(R.__file__)
        with np.load(env['tmp'] / 'out' / emu / 'jobs' / f'emu_{FAMILY}_world_01_{p}' / 'evaluation.npz') as a, np.load(env['tmp'] / 'out' / trn / 'jobs' / f'train_{FAMILY}_world_01_{p}' / 'evaluation.npz') as b:
            assert sorted(a.files) == sorted(b.files) and np.array_equal(a['token_offsets'], b['token_offsets']) and np.allclose(a['loss_target'], b['loss_target'], rtol=1e-5, atol=0)
    assert e['C']['intended_batches'] != e[Q]['intended_batches'] and e['C']['final_state_sha256'] != e[Q]['final_state_sha256']
    for session, first in ((emu, e['C']), (trn, t['C'])):
        kind = first['job']['kind']
        again = run(env, session, f'{kind}_{FAMILY}_world_01_C_again')
        assert again['repeat'] == dict(of=f'{kind}_{FAMILY}_world_01_C', identical=True) and again['final_state_sha256'] == first['final_state_sha256']
        other = run(env, f'{FAMILY}_{kind}_b', f'{kind}_{FAMILY}_world_01_C_as_in_a')                   # the job of part a run in a session of part b
        assert 'repeat' not in other and other['final_state_sha256'] == first['final_state_sha256'] and other['evaluation']['arrays'] == first['evaluation']['arrays']
    resumed = run(env, emu, f'emu_{FAMILY}_world_01_C_resumed1', out='resumed', extra=('--resume-after', f'emu_{FAMILY}_world_01_Z', '--part', '1'))
    assert resumed['part'] == 1 and resumed['resume_after'] == f'emu_{FAMILY}_world_01_Z' and resumed['final_state_sha256'] == e['C']['final_state_sha256']


def test_rehearsal_mode(env, monkeypatch):
    d, man = env['d'], env['man']
    monkeypatch.setattr(X, 'REHEARSAL', True)
    session, w = f'{FAMILY}_rehearsal', man['world_keys'][0]
    assert X.sessions(d) == [f + '_rehearsal' for f in d['families']]
    jobs = X.job_list(session, d, man)
    assert [j['id'] for j in jobs] == [f'gate_{FAMILY}', f'f_eval_{FAMILY}_{w}', f'emu_{FAMILY}_{w}_C', f'emu_{FAMILY}_{w}_C_again', f'train_{FAMILY}_{w}_C']
    assert {j['policy'] for j in jobs[2:]} == {'C'} and all(j['lr'] == 3e-07 for j in jobs[2:]) and jobs[3]['same_as'] == jobs[2]['id']       # the control policy only
    for bad in (dict(resume_after=jobs[2]['id'], part=1), ):
        with pytest.raises(RuntimeError, match='A rehearsal has no continuation'):
            X.job_list(session, d, man, **bad)
    with pytest.raises(RuntimeError, match='Unknown session'):
        X.job_list(f'{FAMILY}_emu_a', d, man)
    results = [run(env, session, j['id'], out='rehearsal') for j in jobs]
    assert [r['status'] for r in results] == ['passed'] * 5 and all(r['formal_rehearsal'] is True for r in results) and results[3]['repeat']['identical'] is True
    assert results[2]['parameters_unchanged_by_emulation'] is True and results[2]['losses'][0] == results[4]['losses'][0]
    monkeypatch.setattr(X, 'DESIGN_SHA', R.file_sha(X.DESIGN))
    with pytest.raises(RuntimeError, match='The rehearsal runs before the freeze only'):
        X.design()
    monkeypatch.setattr(X, 'DESIGN_SHA', None)
    monkeypatch.setattr(R, 'TEST_MODE', False)                # outside the test mode: the frozen pilot design and its pinned worlds
    assert X.design()['master_seed'] == d['master_seed']
    pilot = X.open_worlds(X.design())
    assert pilot['mode'] == 'pilot' and pilot['world_keys'][0] == 'pilot_01' and [j['id'] for j in X.job_list(session, d, pilot)][2] == f'emu_{FAMILY}_pilot_01_C'
    with pytest.raises(RuntimeError, match='accepted only in the test mode'):
        X.open_worlds(d, env['worlds'])
    monkeypatch.setattr(R, 'TEST_MODE', True)
    monkeypatch.setattr(X, 'REHEARSAL', False)
    X.open_worlds(d, env['worlds'])
    assert run(env, f'{FAMILY}_emu_a', f'f_eval_{FAMILY}_world_02', out='after')['formal_rehearsal'] is False


def test_nonfinite_and_refusals(env, monkeypatch):
    job_id = f'emu_{FAMILY}_world_02_S'
    monkeypatch.setattr(R, 'TEST_FORCE_NONFINITE', job_id)
    r = run(env, f'{FAMILY}_emu_a', job_id, out='nonfinite')
    assert r['status'] == 'nonfinite' and 'evaluation' not in r and r['nonfinite']['stage'] == 'loss' and r['steps_completed'] == 1
    monkeypatch.setattr(R, 'TEST_FORCE_NONFINITE', '')
    with pytest.raises(RuntimeError, match='Unknown job'):
        run(env, f'{FAMILY}_emu_a', f'train_{FAMILY}_world_01_C', out='x')
    with pytest.raises(RuntimeError, match='The first run of the repeated job is missing'):
        run(env, f'{FAMILY}_train_b', f'train_{FAMILY}_world_09_C_again', out='y')
    monkeypatch.setattr(X, 'DESIGN_SHA', '0' * 64)
    with pytest.raises(RuntimeError, match='differs from the frozen one'):
        X.design()
    monkeypatch.setattr(X, 'DESIGN_SHA', None)
    monkeypatch.setattr(R, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='not frozen; only the test mode'):
        X.design()
    monkeypatch.setattr(R, 'TEST_MODE', True)
    other = dict(env['man'], master_seed=1)
    (env['tmp'] / 'other').mkdir()
    (env['tmp'] / 'other/manifest.json').write_text(json.dumps(other))
    with pytest.raises(RuntimeError, match='belong to another design'):
        X.open_worlds(env['d'], env['tmp'] / 'other')
    X.open_worlds(env['d'], env['worlds'])
