"""Tests of scripts/verify_llm_module_lr_extension_v01.py on a session that the extension runner produced in the CPU test
mode; the job records are then rewritten to look like records of a real session. The pilot session it is compared with
is three jobs of the pilot runner in the same test mode."""
import json, os, shutil

os.environ['LLM_PILOT_TEST'] = '1'

import numpy as np
import pytest

import run_llm_module_lr_extension_v01 as X
import run_llm_module_pilot_v01 as R
import verify_llm_module_lr_extension_v01 as E
from test_prepare_llm_module_worlds_v01 import acquisition, build, similarity_file

FAMILY, SESSION, GPU = 'eurollm_17b', 'eurollm_17b_lrx', 'NVIDIA A100-SXM4-40GB'
PILOT_JOBS = [f'f_eval_{FAMILY}_pilot_01', f'f_eval_{FAMILY}_pilot_02', f'train_{FAMILY}_pilot_01_C_lr0']
PILOT_TABLE = [dict(lr_index=i, lr=lr, complete=True, statuses={}, tau_rel=t, control_ratio=c, admissible=c <= 1.1, distance=None)
               for i, (lr, t, c) in enumerate([(1e-07, -0.0213, 0.983), (3e-07, -0.0601, 0.968), (1e-06, -0.1859, 0.962), (3e-06, -0.4704, 1.015), (1e-05, -0.8413, 1.217)])]


def rewrite(path, change):
    rep = json.loads(path.read_text())
    change(rep)
    path.write_text(json.dumps(rep, indent=1))


def formal(rep, d):
    """A test-mode job record with the fields that a real session writes."""
    rep.update(design_frozen=True, test_mode=False, device='cuda:0', model=dict(repo=d['families'][FAMILY]['repo'], revision=d['families'][FAMILY]['revision']))
    rep['environment']['gpu'] = GPU
    if rep['job']['kind'] == 'gate':
        rep['gate']['weight_files_sha256'] = d['families'][FAMILY]['weights']


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('llm_lrx_verify')
    acq = acquisition(tmp / 'acq')
    build(acq, similarity_file(acq), tmp / 'worlds', test=True)
    saved = R.DESIGN_SHA, X.DESIGN_SHA
    R.DESIGN_SHA = X.DESIGN_SHA = None
    x, d = X.design()
    R.open_worlds(d, tmp / 'worlds')
    run_id, pilot_id = f'llm_lrx_{SESSION}_v01_20261113T000000_000000Z', f'llm_pilot_{FAMILY}_pilot_v01_20261112T000000_000000Z'
    folder, pilot_out = tmp / 'copies' / run_id, tmp / 'pilot_copies' / pilot_id / 'out'
    jobs = X.job_list(SESSION, x, d)
    for job in jobs:
        X.main(['--session', SESSION, '--job', job['id'], '--out', str(folder / 'out'), '--worlds', str(tmp / 'worlds')])
        rewrite(folder / 'out/jobs' / job['id'] / 'result.json', lambda rep: formal(rep, d))
    for job_id in PILOT_JOBS:
        R.main(['--session', f'{FAMILY}_pilot', '--job', job_id, '--out', str(pilot_out), '--worlds', str(tmp / 'worlds')])
    R.DESIGN_SHA, X.DESIGN_SHA = R.file_sha(R.DESIGN), R.file_sha(X.DESIGN)          # as after the freezes
    d = dict(d, input_pins=dict(worlds_manifest_sha256=R.file_sha(tmp / 'worlds/manifest.json')))
    bundle = dict(zip_sha256='z' * 64, design_sha256=X.DESIGN_SHA, files={E.RUNNER: R.file_sha(X.__file__), E.DESIGN: X.DESIGN_SHA,
                                                                           E.PILOT_RUNNER: R.file_sha(R.__file__), E.PILOT_DESIGN: R.DESIGN_SHA})
    pilot = dict(session=f'{FAMILY}_pilot', family=FAMILY, status='passed', run_id=pilot_id, gpu=GPU,
                 initial_state_sha256=R.read_result(pilot_out, PILOT_JOBS[0])['initial_state_sha256'],
                 result_sha256={j: R.file_sha(pilot_out / 'jobs' / j / 'result.json') for j in PILOT_JOBS},
                 selection=dict(table=PILOT_TABLE, selected_lr=1e-07, selected_index=0, flag=None))
    ev = folder / 'evidence'
    ev.mkdir()
    for name, value in (('run.json', dict(run_id=run_id, zip_sha256='z' * 64)), ('gpu.json', dict(name=GPU)), ('job_list.json', {SESSION: jobs}),
                        ('jobs_completed.json', dict(count=len(jobs) - 1, ended='all jobs'))):
        (ev / name).write_text(json.dumps(value))
    try:
        yield dict(tmp=tmp, worlds=tmp / 'worlds', x=x, d=d, folder=folder, jobs=jobs, bundle=bundle, pilot=pilot, pilot_copies=tmp / 'pilot_copies')
    finally:
        R.DESIGN_SHA, X.DESIGN_SHA = saved


def check(env, folder=None, pilot=None, pilot_copies=None):
    return E.verify(SESSION, folder or env['folder'], env['x'], env['d'], env['bundle'], pilot or env['pilot'], pilot_copies or env['pilot_copies'])


def copy_of(env, name, what='folder'):
    src = env[what] if what == 'folder' else env['pilot_copies']
    dst = env['tmp'] / name / (src.name if what == 'folder' else 'pilot_copies')
    shutil.copytree(src, dst)
    return dst


def losses(folder, job_id):
    with np.load(folder / 'out/jobs' / job_id / 'evaluation.npz') as z:
        return z['loss_target'].copy()


def test_a_session_passes_every_check(env):
    rec = check(env)
    assert rec['status'] == 'passed' and rec['jobs_present'] == rec['jobs_expected'] == 13 and rec['checks'] > 100 and rec['nonfinite_jobs'] == []
    assert rec['gpu'] == GPU and len(rec['result_sha256']) == 13 and rec['runner_sha256'] == R.file_sha(X.__file__) and rec['verifier_sha256'] == R.file_sha(E.__file__)
    assert [r['lr'] for r in rec['rows']] == [1e-08, 3e-08] and all(r['complete'] and r['tau_rel'] is not None and r['control_ratio'] > 0 for r in rec['rows'])
    a = rec['across_sessions']
    assert a['initial_state_identical'] is True and [f['evaluation_identical'] for f in a['f_eval']] == [True, True] and a['training']['final_state_identical'] is True
    assert a['training']['step_losses_identical'] is True and a['training']['largest_unit_loss_difference'] == 0.0 and a['training']['batches_identical'] is True
    assert a['training']['pilot_job'] == f'train_{FAMILY}_pilot_01_C_lr0' and a['pilot_run_id'] == env['pilot']['run_id']


def test_rows_against_a_plain_computation_and_the_pilot_runner(env):
    rec, folder, tmp = check(env), env['folder'], env['tmp']
    masks = [R.load_world(w)[1]['mask_Z'].astype(bool) for w in ('pilot_01', 'pilot_02')]
    f = np.concatenate([losses(folder, f'f_eval_{FAMILY}_{w}') for w in ('pilot_01', 'pilot_02')])
    for i, row in enumerate(rec['rows']):
        c = [losses(folder, f'train_{FAMILY}_{w}_C_x{i}') for w in ('pilot_01', 'pilot_02')]
        z = [losses(folder, f'train_{FAMILY}_{w}_Z_x{i}') for w in ('pilot_01', 'pilot_02')]
        num = sum(float(zz[k] - cc[k]) for cc, zz, m in zip(c, z, masks) for k in np.flatnonzero(m))
        den = sum(float(cc[k]) for cc, m in zip(c, masks) for k in np.flatnonzero(m))
        assert abs(row['tau_rel'] - num / den) < 1e-12 and abs(row['control_ratio'] - np.concatenate(c).mean() / f.mean()) < 1e-12
    out = tmp / 'as_pilot' / 'out'                         # the same files under the job names of stage A of the pilot: stage_a_rows of the pilot runner
    shutil.copytree(folder / 'out', out)
    for w in ('pilot_01', 'pilot_02'):
        for p in ('C', 'Z'):
            for i in (0, 1):
                (out / 'jobs' / f'train_{FAMILY}_{w}_{p}_x{i}').rename(out / 'jobs' / f'train_{FAMILY}_{w}_{p}_lr{i}')
    d2 = dict(env['d'], learning_rate_rule=dict(env['d']['learning_rate_rule'], grid=env['x']['grid_extension']))
    pilot_rows = R.stage_a_rows(out, FAMILY, d2)
    assert [(r['lr'], r['complete'], r['tau_rel'], r['control_ratio']) for r in pilot_rows] == [(r['lr'], r['complete'], r['tau_rel'], r['control_ratio']) for r in rec['rows']]


def edit_evaluation(folder, job_id):
    path = folder / 'out/jobs' / job_id / 'evaluation.npz'
    with np.load(path) as z:
        ev = {k: z[k].copy() for k in z.files}
    ev['loss_target'][3] += 1e-9
    np.savez(path, **ev)
    rewrite(path.parent / 'result.json', lambda rep: rep['evaluation'].update(sha256=R.file_sha(path), arrays={k: R.array_hash(v) for k, v in ev.items()}))


J = lambda f, name: f / 'out/jobs' / name / 'result.json'
CASES = {
    'unit losses': (lambda f: edit_evaluation(f, f'f_eval_{FAMILY}_pilot_02'), 'Unit losses differ from the token losses'),
    'evaluation file': (lambda f: (f / 'out/jobs' / f'train_{FAMILY}_pilot_02_Z_x1' / 'evaluation.npz').write_bytes(b'x'), 'Evaluation file differs'),
    'learning rates': (lambda f: rewrite(J(f, f'train_{FAMILY}_pilot_01_Z_x1'), lambda r: r['learning_rates'].__setitem__(0, 1e-08)), 'Training log malformed'),
    'batches': (lambda f: rewrite(J(f, f'train_{FAMILY}_pilot_02_C_x0'), lambda r: r['intended_batches'][4]['fragment_ids'].reverse()), 'Batches or seed differ'),
    'weights': (lambda f: rewrite(J(f, f'train_{FAMILY}_pilot_02_C_x1'), lambda r: r.update(initial_state_sha256='0' * 64)), 'did not start from the same weights'),
    'repeat flag': (lambda f: rewrite(J(f, f'train_{FAMILY}_pilot_01_C_x0_again'), lambda r: r['repeat'].update(identical=False)), 'repeat within the session differs'),
    'repeat state': (lambda f: rewrite(J(f, f'train_{FAMILY}_pilot_01_C_x0_again'), lambda r: r.update(final_state_sha256='1' * 64)), 'repeat within the session differs'),
    'bundle': (lambda f: rewrite(f / 'evidence/run.json', lambda r: r.update(zip_sha256='y' * 64)), 'did not use the bundle'),
    'gpu': (lambda f: rewrite(J(f, f'train_{FAMILY}_pilot_01_C_x0'), lambda r: r['environment'].update(gpu='Tesla T4')), 'GPU or mode of a job differs'),
    'test mode': (lambda f: rewrite(J(f, f'f_eval_{FAMILY}_pilot_01'), lambda r: r.update(test_mode=True)), 'GPU or mode of a job differs'),
    'pilot runner': (lambda f: rewrite(J(f, f'train_{FAMILY}_pilot_01_C_pilot_lr0'), lambda r: r.update(pilot_runner_sha256='2' * 64)), 'Runner, design or worlds of a job differ'),
    'missing job': (lambda f: shutil.move(str(f / 'out/jobs' / f'train_{FAMILY}_pilot_01_C_pilot_lr0'), str(f / 'moved')), 'job folders are not the jobs'),
    'job list': (lambda f: rewrite(f / 'evidence/job_list.json', lambda r: r[SESSION].pop()), 'job list of the run differs'),
    'count': (lambda f: rewrite(f / 'evidence/jobs_completed.json', lambda r: r.update(count=11)), 'did not complete all jobs'),
    'state': (lambda f: rewrite(J(f, f'train_{FAMILY}_pilot_02_Z_x0'), lambda r: r.update(final_state_sha256=r['initial_state_sha256'])), 'incomplete or without effect'),
    'gate': (lambda f: rewrite(J(f, f'gate_{FAMILY}'), lambda r: r['gate'].update(bitwise_repeat=False)), 'gate did not pass'),
}


@pytest.mark.parametrize('name', sorted(CASES))
def test_changed_sessions_are_refused(name, env):
    folder = copy_of(env, 'case_' + name.replace(' ', '_'))
    edit, message = CASES[name]
    edit(folder)
    with pytest.raises(RuntimeError, match=message):
        check(env, folder=folder)


def test_differences_across_sessions_are_reported_not_refused(env):
    copies = copy_of(env, 'pilot_changed', what='pilot')
    path = copies / env['pilot']['run_id'] / 'out/jobs' / PILOT_JOBS[2] / 'result.json'
    rewrite(path, lambda r: r.update(final_state_sha256='3' * 64))
    with pytest.raises(RuntimeError, match='A pilot job record differs from its verification record'):
        check(env, pilot_copies=copies)                    # the pilot files must be the verified ones
    pilot = dict(env['pilot'], result_sha256=dict(env['pilot']['result_sha256'], **{PILOT_JOBS[2]: R.file_sha(path)}), initial_state_sha256='4' * 64)
    rec = check(env, pilot=pilot, pilot_copies=copies)
    a = rec['across_sessions']
    assert rec['status'] == 'passed' and a['initial_state_identical'] is False and a['training']['final_state_identical'] is False
    assert a['training']['evaluation_identical'] is True and [f['evaluation_identical'] for f in a['f_eval']] == [True, True]


def test_a_nonfinite_training_makes_its_learning_rate_incomplete(env, monkeypatch):
    job_id = f'train_{FAMILY}_pilot_02_Z_x1'
    folder = copy_of(env, 'nonfinite')
    shutil.rmtree(folder / 'out/jobs' / job_id)
    monkeypatch.setattr(R, 'DESIGN_SHA', None)
    monkeypatch.setattr(X, 'DESIGN_SHA', None)
    monkeypatch.setattr(R, 'TEST_FORCE_NONFINITE', job_id)
    X.main(['--session', SESSION, '--job', job_id, '--out', str(folder / 'out'), '--worlds', str(env['worlds'])])
    monkeypatch.undo()
    rewrite(folder / 'out/jobs' / job_id / 'result.json', lambda rep: formal(rep, env['d']))
    rec = check(env, folder=folder)
    assert rec['nonfinite_jobs'] == [job_id] and rec['rows'][0]['complete'] is True and rec['rows'][1] == dict(
        lr=3e-08, complete=False, statuses=dict(pilot_01_C='passed', pilot_01_Z='passed', pilot_02_C='passed', pilot_02_Z='nonfinite'), tau_rel=None, control_ratio=None)
    rows = E.union_rows(env['x'], dict(rec, session=SESSION), env['pilot'])
    table = R.select_learning_rate(rows, R.rule_of(env['d']))['table']
    assert table[1]['admissible'] is False and table[1]['distance'] is None and table[0]['admissible'] is True


def extension(family, taus, ratios=(0.999, 0.998), complete=(True, True)):
    return dict(session=family + '_lrx', family=family, status='passed', run_id='run_' + family,
                rows=[dict(lr=lr, complete=k, statuses={}, tau_rel=t if k else None, control_ratio=r if k else None) for lr, t, r, k in zip((1e-08, 3e-08), taus, ratios, complete)])


def pilot_of(family, taus, ratios=(0.99, 0.98, 0.97, 0.98, 1.05)):
    return dict(session=family + '_pilot', family=family, status='passed', run_id='pilot_' + family,
                selection=dict(selected_lr=1e-07, table=[dict(lr_index=i, lr=lr, complete=True, tau_rel=t, control_ratio=r)
                                                         for i, (lr, t, r) in enumerate(zip((1e-07, 3e-07, 1e-06, 3e-06, 1e-05), taus, ratios))]))


def test_selection_over_the_seven_learning_rates(env):
    x, d = env['x'], env['d']
    ref = d['learning_rate_rule']['tau_ref']
    pilots = dict(qwen3_17b=pilot_of('qwen3_17b', (-0.0077, -0.0227, -0.0715, -0.1988, -0.5194)), eurollm_17b=pilot_of('eurollm_17b', (-0.0109, -0.032, -0.1012, -0.2694, -0.6539)),
                  granite4_1b=pilot_of('granite4_1b', (-0.0213, -0.0601, -0.1859, -0.4704, -0.8413)))
    records = dict(qwen3_17b=extension('qwen3_17b', (-0.0008, -0.0023)), eurollm_17b=extension('eurollm_17b', (-0.0085, -0.0100)),
                   granite4_1b=extension('granite4_1b', (-0.0021, -0.0064)))
    res = E.select(x, d, records, pilots)
    fam = res['families']
    assert res['grid'] == [1e-08, 3e-08, 1e-07, 3e-07, 1e-06, 3e-06, 1e-05] and res['rule'] == dict(tau_ref=ref, control_ratio_max=1.1)
    assert (fam['qwen3_17b']['selected_lr'], fam['qwen3_17b']['selected_index'], fam['qwen3_17b']['differs_from_pilot'], fam['qwen3_17b']['on_lower_edge']) == (1e-07, 2, False, False)
    assert (fam['granite4_1b']['selected_lr'], fam['granite4_1b']['selected_index'], fam['granite4_1b']['differs_from_pilot']) == (3e-08, 1, True)
    assert (fam['eurollm_17b']['selected_lr'], fam['eurollm_17b']['on_lower_edge'], fam['eurollm_17b']['flag']) == (1e-08, True, None)     # |ln| smallest at 1e-8 here
    table = fam['granite4_1b']['table']
    assert [r['lr_index'] for r in table] == list(range(7)) and [r['source'] for r in table] == ['granite4_1b_lrx'] * 2 + ['granite4_1b_pilot'] * 5
    best = min((r for r in table if r['distance'] is not None), key=lambda r: abs(np.log(r['tau_rel'] / ref)))
    assert best['lr'] == 3e-08 and table[6]['admissible'] is True and fam['granite4_1b']['pilot_selected_lr'] == 1e-07
    records['granite4_1b'] = extension('granite4_1b', (-0.0021, -0.0064), complete=(True, False))       # an incomplete learning rate cannot be selected
    assert E.select(x, d, records, pilots)['families']['granite4_1b']['selected_lr'] == 1e-07
    records['granite4_1b'] = dict(extension('granite4_1b', (-0.0021, -0.0064)), status='failed')
    with pytest.raises(RuntimeError, match='Not a passed extension record'):
        E.select(x, d, records, pilots)
    bad = extension('qwen3_17b', (-0.0008, -0.0023))
    bad['rows'][0]['lr'] = 2e-08
    with pytest.raises(RuntimeError, match='not the seven learning rates'):
        E.union_rows(x, bad, pilots['qwen3_17b'])


def test_the_pilot_record_must_be_the_pinned_file(env, tmp_path):
    x = env['x']
    for family, pin in x['pilot_sessions'].items():
        path = R.ROOT / pin['verification_record']
        if not path.is_file():
            pytest.skip('the pilot verification records are not in this copy of the project')
        rec = E.pilot_record(family, x)
        assert rec['run_id'] == pin['run_id'] and [r['lr'] for r in rec['selection']['table']] == [1e-07, 3e-07, 1e-06, 3e-06, 1e-05]
        assert all(job in rec['result_sha256'] for job in (f'f_eval_{family}_pilot_01', f'f_eval_{family}_pilot_02', f'train_{family}_pilot_01_C_lr0'))
        dst = tmp_path / pin['verification_record']
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(path.read_text() + ' ')
        with pytest.raises(RuntimeError, match='differs from the pin'):
            E.pilot_record(family, x, root=tmp_path)
