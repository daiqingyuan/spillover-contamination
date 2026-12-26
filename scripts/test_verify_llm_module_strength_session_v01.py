# E4 copy of scripts/test_verify_llm_module_formal_session_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/test_verify_llm_module_formal_session_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Tests of scripts/verify_llm_module_strength_session_v01.py on runs that the formal runner produced in the CPU test mode on 16
synthetic formal worlds; the job records are then rewritten to look like records of real sessions."""
import json, os, shutil

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest

import llm_module_formal_inputs_v01 as F
import prepare_llm_module_worlds_v01 as W
import run_llm_module_strength_v01 as X
import run_llm_module_pilot_v01 as R
import verify_llm_module_strength_session_v01 as Y
from test_prepare_llm_module_worlds_v01 import TOKS, acquisition, similarity_file

FAMILY, GPU = 'eurollm_17b', 'NVIDIA A100-SXM4-40GB'


def rewrite(path, change):
    rep = json.loads(path.read_text())
    change(rep)
    path.write_text(json.dumps(rep, indent=1))


def formal(rep, d):
    rep.update(design_frozen=True, test_mode=False, device='cuda:0', model=dict(repo=d['families'][FAMILY]['repo'], revision=d['families'][FAMILY]['revision']))
    rep['environment']['gpu'] = GPU
    if rep['job']['kind'] == 'gate':
        rep['gate']['weight_files_sha256'] = d['families'][FAMILY]['weights']


def produce(env, session, stamp, resume=None, part=None, stop=None, unfinished=False):
    """A run of the session in the test mode, rewritten as a real one: all jobs, or the first `stop` jobs (the last one unfinished)."""
    d, man = env['d'], env['man']
    name = Y.run_name(session, part)
    folder = env['tmp'] / 'copies' / f'llm_strength_{name}_v01_{stamp}'
    jobs = X.job_list(session, d, man, resume, part)
    extra = [] if resume is None else ['--resume-after', resume, '--part', str(part)]
    todo = jobs if stop is None else jobs[:stop]
    for job in todo:
        X.main(['--session', session, '--job', job['id'], '--out', str(folder / 'out'), '--worlds', str(env['worlds']), *extra])
        rewrite(folder / 'out/jobs' / job['id'] / 'result.json', lambda rep: formal(rep, d))
    if unfinished:
        rewrite(folder / 'out/jobs' / todo[-1]['id'] / 'result.json', lambda rep: rep.update(status='running'))
    ev = folder / 'evidence'
    ev.mkdir()
    files = dict(run=dict(run_id=folder.name, zip_sha256=env['bundles'][session.rsplit('_', 2)[1]]['zip_sha256']), gpu=dict(name=GPU), job_list={session: jobs})
    if stop is None:
        files['jobs_completed'] = dict(count=len(jobs) - 1, ended='all jobs')
    for k, v in files.items():
        (ev / f'{k}.json').write_text(json.dumps(v))
    return folder, jobs


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_strength_verify')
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
        files = {Y.RUNNER: R.file_sha(X.__file__), Y.DESIGN: R.file_sha(X.DESIGN), Y.PILOT_RUNNER: R.file_sha(R.__file__), Y.EMULATION: R.file_sha(X.E.__file__)}
        pin = dict(worlds_manifest_sha256=R.file_sha(tmp / 'worlds/manifest.json'))
        bundles = {k: dict(mode=k, zip_sha256=k[0] * 64, design_sha256=files[Y.DESIGN], files=files, worlds_manifest_sha256=pin['worlds_manifest_sha256']) for k in ('emu', 'train')}
        e = dict(tmp=tmp, worlds=tmp / 'worlds', d=d, man=man, bundles=bundles, pin=pin, evidence=tmp / 'evidence', copies=tmp / 'copies')
        e['emu_a'], _ = produce(e, f'{FAMILY}_emu_a', '20261120T000000_000000Z')
        e['emu_b'], _ = produce(e, f'{FAMILY}_emu_b', '20261120T040000_000000Z')
        e['train_a0'], jobs = produce(e, f'{FAMILY}_train_a', '20261122T000000_000000Z', stop=15, unfinished=True)
        e['resume'] = jobs[13]['id']                          # the 14th job is the last finished one: gate, 8 F evaluations, 5 trainings
        e['train_a1'], _ = produce(e, f'{FAMILY}_train_a', '20261122T030000_000000Z', resume=e['resume'], part=1)
        e['train_a1x'], jx = produce(e, f'{FAMILY}_train_a', '20261122T040000_000000Z', resume=e['resume'], part=1, stop=4, unfinished=True)      # a continuation that is interrupted itself
        e['resume_x'] = jx[2]['id']                           # gate, the resumed first training and one more training are finished
        e['train_a2x'], _ = produce(e, f'{FAMILY}_train_a', '20261122T050000_000000Z', resume=e['resume_x'], part=2, stop=3, unfinished=True)
        e['train_b0'], jb = produce(e, f'{FAMILY}_train_b', '20261124T000000_000000Z', stop=2, unfinished=True)                               # interrupted during its first F evaluation
        e['train_b1'], _ = produce(e, f'{FAMILY}_train_b', '20261124T010000_000000Z', resume=jb[0]['id'], part=1, stop=3, unfinished=True)
        X.DESIGN_SHA = files[Y.DESIGN]                         # as after the freeze
        yield e
    finally:
        F.ACQ_DESIGN_SHA, F.WORLDS_DESIGN_SHA, X.DESIGN_SHA = saved


def check(env, session, part, folder, write=True, **kw):
    kind = session.rsplit('_', 2)[1]
    evidence = kw.pop('evidence', env['evidence'])
    rec = Y.verify(session, part, folder, env['d'], kw.pop('bundle', env['bundles'][kind]), env['pin'], evidence, kw.pop('copies', env['copies']))
    if write:
        path = Y.record_path(session, part, evidence)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec))
    return rec


def test_emulation_sessions_and_the_repeat_across_sessions(env):
    a = check(env, f'{FAMILY}_emu_a', None, env['emu_a'])
    assert a['status'] == 'passed' and a['complete'] is True and a['jobs_finished'] == a['jobs_expected'] == 74 and a['kind'] == 'emu' and a['half'] == 'a' and a['checks'] > 600
    assert a['repeats'] == dict(within_run=dict(job=f'emu_{FAMILY}_world_01_C_again', of=f'emu_{FAMILY}_world_01_C', identical=True)) and a['nonfinite_jobs'] == [] and len(a['result_sha256']) == 74
    b = check(env, f'{FAMILY}_emu_b', None, env['emu_b'])
    assert b['jobs_finished'] == 75 and b['repeats']['across_sessions'] == dict(job=f'emu_{FAMILY}_world_01_C_as_in_a', of=f'emu_{FAMILY}_world_01_C', session=f'{FAMILY}_emu_a', run_id=a['run_id'],
                                                                                 same_gpu_model=True, identical=True)
    changed = env['tmp'] / 'b_changed' / env['emu_b'].name
    shutil.copytree(env['emu_b'], changed)
    rewrite(changed / 'out/jobs' / f'emu_{FAMILY}_world_01_C_as_in_a' / 'result.json', lambda r: r.update(final_state_sha256='5' * 64))
    with pytest.raises(RuntimeError, match='differs in part b although both sessions used the same GPU model'):
        check(env, f'{FAMILY}_emu_b', None, changed, write=False)
    other = env['tmp'] / 'evidence_other_gpu'
    shutil.copytree(env['evidence'], other)
    rewrite(Y.record_path(f'{FAMILY}_emu_a', None, other), lambda r: r.update(gpu='NVIDIA A100-SXM4-80GB'))
    rec = check(env, f'{FAMILY}_emu_b', None, changed, write=False, evidence=other)
    assert rec['repeats']['across_sessions']['identical'] is False and rec['repeats']['across_sessions']['same_gpu_model'] is False and rec['status'] == 'passed'


def test_an_interrupted_session_and_its_continuation(env):
    session = f'{FAMILY}_train_a'
    with pytest.raises(RuntimeError, match='No verification record'):
        Y.session_jobs(session, env['d'], env['man'], env['evidence'], env['copies'])
    first = check(env, session, None, env['train_a0'])
    assert first['complete'] is False and first['jobs_finished'] == 14 and first['last_completed_job'] == first['resume_point'] == env['resume'] == f'train_{FAMILY}_world_01_Q' and first['repeats'] == {}
    with pytest.raises(RuntimeError, match='No verification record of ' + session + '_r1'):
        Y.session_jobs(session, env['d'], env['man'], env['evidence'], env['copies'])
    second = check(env, session, 1, env['train_a1'])
    assert second['complete'] is True and second['resume_after'] == env['resume'] and second['jobs_finished'] == second['jobs_expected'] == 2 + 59 + 1
    assert second['repeats']['resumed'] == dict(job=f'train_{FAMILY}_world_01_C_resumed1', of=f'train_{FAMILY}_world_01_C', run_id=first['run_id'], identical=True)
    assert second['repeats']['within_run']['of'] == f'train_{FAMILY}_world_01_C_resumed1'
    jobs, records = Y.session_jobs(session, env['d'], env['man'], env['evidence'], env['copies'])
    wanted = [j['id'] for j in X.job_list(session, env['d'], env['man'])]
    assert sorted(jobs) == sorted(wanted) and len(jobs) == 74 and [r['run'] for r in records] == [session, session + '_r1']
    assert all(jobs[i][0] == env['train_a0'] for i in wanted[:14]) and all(jobs[i][0] == env['train_a1'] for i in wanted[14:]) and jobs[wanted[20]][1]['status'] == 'passed'
    other = env['tmp'] / 'evidence_gpu'
    shutil.copytree(env['evidence'], other)
    rewrite(Y.record_path(session, None, other), lambda r: r.update(gpu='NVIDIA A100-SXM4-80GB'))
    with pytest.raises(RuntimeError, match='does not continue the verified interrupted part on the same GPU model'):
        check(env, session, 1, env['train_a1'], write=False, evidence=other)
    with pytest.raises(RuntimeError, match='is a run of another session'):                     # a continuation is not accepted as the session itself
        check(env, session, None, env['train_a1'], write=False)


def test_an_interrupted_continuation_and_a_session_interrupted_after_its_gate(env):
    session, ev = f'{FAMILY}_train_a', env['tmp'] / 'evidence_chain'
    first = check(env, session, None, env['train_a0'], evidence=ev)
    with pytest.raises(RuntimeError, match='No verification record of ' + session + '_r1'):
        check(env, session, 2, env['train_a2x'], write=False, evidence=ev)
    second = check(env, session, 1, env['train_a1x'], evidence=ev)
    assert second['complete'] is False and second['jobs_finished'] == 3 and second['last_completed_job'] == second['resume_point'] == env['resume_x'] == f'train_{FAMILY}_world_01_L'
    assert second['repeats'] == dict(resumed=dict(job=f'train_{FAMILY}_world_01_C_resumed1', of=f'train_{FAMILY}_world_01_C', run_id=first['run_id'], identical=True))
    third = check(env, session, 2, env['train_a2x'], evidence=ev)                 # completed no job of the job list of the session: its resume point is the one it started from
    assert third['complete'] is False and third['jobs_finished'] == 2 and third['last_completed_job'] == f'train_{FAMILY}_world_01_C_resumed2' and third['resume_point'] == third['resume_after'] == env['resume_x']
    assert third['repeats'] == dict(resumed=dict(job=f'train_{FAMILY}_world_01_C_resumed2', of=f'train_{FAMILY}_world_01_C', run_id=first['run_id'], identical=True))
    rewrite(Y.record_path(session, 1, ev), lambda r: r.update(resume_point=env['resume']))
    with pytest.raises(RuntimeError, match='does not continue the verified interrupted parts of the session'):
        check(env, session, 2, env['train_a2x'], write=False, evidence=ev)
    sb = f'{FAMILY}_train_b'
    b0 = check(env, sb, None, env['train_b0'], evidence=ev)
    assert b0['complete'] is False and b0['jobs_finished'] == 1 and b0['last_completed_job'] == b0['resume_point'] == f'gate_{FAMILY}'
    b1 = check(env, sb, 1, env['train_b1'], evidence=ev)
    assert b1['resume_after'] == f'gate_{FAMILY}' and b1['jobs_finished'] == 2 and b1['resume_point'] == f'f_eval_{FAMILY}_world_09' and b1['repeats'] == {} and b1['complete'] is False
    rewrite(Y.record_path(sb, None, ev), lambda r: r.update(complete=True))                  # the part before must be an interrupted one
    with pytest.raises(RuntimeError, match='does not continue the verified interrupted parts of the session'):
        check(env, sb, 1, env['train_b1'], write=False, evidence=ev)


def edit_evaluation(folder, job_id):
    path = folder / 'out/jobs' / job_id / 'evaluation.npz'
    with np.load(path) as z:
        ev = {k: z[k].copy() for k in z.files}
    ev['loss_target'][3] += 1e-9
    np.savez(path, **ev)
    rewrite(path.parent / 'result.json', lambda rep: rep['evaluation'].update(sha256=R.file_sha(path), arrays={k: R.array_hash(v) for k, v in ev.items()}))


J = lambda f, name: f / 'out/jobs' / name / 'result.json'
CASES = {
    'unit losses': (lambda f: edit_evaluation(f, f'emu_{FAMILY}_world_05_T'), 'Unit losses differ from the token losses'),
    'emulation flag': (lambda f: rewrite(J(f, f'emu_{FAMILY}_world_03_R'), lambda r: r.update(parameters_unchanged_by_emulation=False)), 'Emulation record malformed'),
    'learning rates': (lambda f: rewrite(J(f, f'emu_{FAMILY}_world_02_L'), lambda r: r['learning_rates'].__setitem__(0, 3e-08)), 'Log of a job malformed'),
    'batches': (lambda f: rewrite(J(f, f'emu_{FAMILY}_world_08_S'), lambda r: r['intended_batches'][4]['fragment_ids'].reverse()), 'Batches or seed differ'),
    'weights': (lambda f: rewrite(J(f, f'emu_{FAMILY}_world_04_Z'), lambda r: r.update(initial_state_sha256='0' * 64)), 'did not start from the same weights'),
    'repeat': (lambda f: rewrite(J(f, f'emu_{FAMILY}_world_01_C_again'), lambda r: r.update(final_state_sha256='1' * 64)), 'repeat within the run differs'),
    'emulation module': (lambda f: rewrite(J(f, f'emu_{FAMILY}_world_06_Q'), lambda r: r.update(emulation_sha256='2' * 64)), 'Runner, design or worlds of a job differ'),
    'missing job': (lambda f: shutil.move(str(f / 'out/jobs' / f'emu_{FAMILY}_world_02_Z_complement'), str(f / 'moved')), 'not a first part of the job list'),
    'job list': (lambda f: rewrite(f / 'evidence/job_list.json', lambda r: r[f'{FAMILY}_emu_a'][20].update(lr=1e-05)), 'job list of the run differs'),
    'completion': (lambda f: (f / 'evidence/jobs_completed.json').unlink(), 'did not record their completion'),
    'gpu': (lambda f: rewrite(J(f, f'emu_{FAMILY}_world_07_C'), lambda r: r['environment'].update(gpu='Tesla T4')), 'GPU or mode of a job differs'),
    'bundle': (lambda f: rewrite(f / 'evidence/run.json', lambda r: r.update(zip_sha256='y' * 64)), 'did not use the bundle'),
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_changed_runs_are_refused(name, env):
    folder = env['tmp'] / ('case_' + name.replace(' ', '_')) / env['emu_a'].name
    shutil.copytree(env['emu_a'], folder)
    edit, message = CASES[name]
    edit(folder)
    with pytest.raises(RuntimeError, match=message):
        check(env, f'{FAMILY}_emu_a', None, folder, write=False)


def test_the_bundle_of_the_other_kind_is_refused(env):
    with pytest.raises(RuntimeError, match='bundle is of the other kind'):
        check(env, f'{FAMILY}_emu_a', None, env['emu_a'], write=False, bundle=dict(env['bundles']['train'], zip_sha256='e' * 64))
