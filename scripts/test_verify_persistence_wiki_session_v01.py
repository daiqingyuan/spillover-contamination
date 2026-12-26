"""Tests of the session verifier of the persistence study on synthetic run folders that follow the frozen job lists (no model
output is used). The frozen state is stood in for: the inputs are built by the input builder into a temporary folder, and the
first freeze record, the bundle manifest and the second freeze record are written for the test from the files that are here.
The helpers are shared with the tests of the analysis script.
Run from the project root: python3 -m pytest -q scripts/test_verify_persistence_wiki_session_v01.py"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib, io, json, shutil, sys, tarfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_persistence_wiki_v01 as FZ
import prepare_persistence_wiki_v01 as G
import run_persistence_wiki_v01 as R
import verify_persistence_wiki_session_v01 as V

X = V.X
ROOT = V.ROOT
START = datetime(2026, 11, 14, 16, 0, tzinfo=timezone.utc)
REGISTERED = '2026-11-14T15:00:00+00:00'
GPU = 'NVIDIA A100-SXM4-40GB'
ANALYSIS = 'scripts/analyze_persistence_wiki_v01.py'
_STAND_IN = {}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def read(path):
    return json.loads(path.read_text())


def stand_in(root):
    """Inputs built by the input builder and the three records of the frozen state, written once per test process."""
    if not _STAND_IN:
        root = Path(root)
        inputs = root / 'inputs'
        G.main(['--out', str(inputs)])
        design_sha, inputs_sha = R.file_sha(R.DESIGN), R.file_sha(inputs / 'manifest.json')
        base = {p: R.file_sha(ROOT / p) for p in FZ.BASE}
        runner = dict(path=FZ.RUNNER, sha256=R.file_sha(ROOT / FZ.RUNNER))
        first = root / 'first_freeze_record.json'
        write(first, dict(record_id='test', created_utc='2026-11-14T14:00:00+00:00', design=dict(path=FZ.DESIGN, sha256=design_sha), runner=runner,
                          inputs=dict(path=str(inputs), manifest_sha256=inputs_sha), base_files=base,
                          bundle_builder=dict(path=FZ.BUNDLER, sha256=R.file_sha(ROOT / FZ.BUNDLER))))
        bundle = root / 'bundle_manifest.json'
        write(bundle, dict(kind='formal', design_sha256=design_sha, inputs_manifest_sha256=inputs_sha, builder_sha256=R.file_sha(ROOT / FZ.BUNDLER),
                           zip_name='pretraining_exposure_persistence_wiki_v01.zip', zip_sha256='5' * 64,
                           files=dict(base, **{FZ.RUNNER: runner['sha256'], FZ.DESIGN: design_sha})))
        _STAND_IN.update(inputs=inputs, design_sha=design_sha, inputs_sha=inputs_sha, first=first, bundle=bundle, root=root)
    return _STAND_IN


def second_record(path):
    files = {p: R.file_sha(ROOT / p) for p in (V.SELF, ANALYSIS) if (ROOT / p).is_file()}
    write(path, dict(record_id='test', first_freeze_record_sha256=R.file_sha(V.FREEZE_RECORD), files=files))
    return path


def use_stand_in(monkeypatch, tmp_path_factory):
    s = stand_in(tmp_path_factory.getbasetemp() / 'persistence_stand_in')
    monkeypatch.setattr(R, 'INPUTS', s['inputs'])
    monkeypatch.setattr(R, 'DESIGN_SHA', s['design_sha'])
    monkeypatch.setattr(R, 'INPUTS_SHA', s['inputs_sha'])
    monkeypatch.setattr(V, 'FREEZE_RECORD', s['first'])
    monkeypatch.setattr(V, 'MANIFEST', s['bundle'])
    monkeypatch.setattr(V, 'ANALYSIS_FREEZE_RECORD', second_record(s['root'] / 'second_freeze_record.json'))
    return s


def median_of(job_id, checkpoint=None):
    rng = np.random.default_rng(int(sha(job_id + '/' + str(checkpoint))[:12], 16))
    return (100 + 20 * rng.random(V.SHAPE)).astype(np.float32)


def save(folder, median):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / 'predictions.npz', median=median)
    return dict(file_sha256=R.file_sha(folder / 'predictions.npz'), median_array_hash=X.array_hash(median))


def phase(family, n, lr, losses, final, intended):
    rec = dict(intended_batches=intended, steps_completed=len(losses), losses=losses, final_state_sha256=final)
    if family == 'chronos2':
        rec['grad_norms_after_native_clipping'] = [0.5] * len(losses)
    else:
        rec.update(grad_norms_before_clipping=[0.5] * len(losses), learning_rates=[lr * (n - s) / n for s in range(len(losses))])
    return rec


def training(j, dd, man, family, source, medians, failure):
    """Exposure, background and checkpoints of one training job; failure None (passed), 'exposure', or the number of finite
    background steps before a non-finite one."""
    states = {k: sha(source + '/' + k) for k in R.CHECKPOINTS}
    exp_batches = V.intended(man, j['world'], 'B', j['policy'], R.STEPS_EXPOSURE)
    if failure == 'exposure':
        exp = phase(family, R.STEPS_EXPOSURE, j['lr'], [1.0] * 3, 'partial', exp_batches)
        return dict(exposure=exp, checkpoints={}, nonfinite=dict(stage='loss', step=3, phase='exposure')), 'nonfinite'
    exp = phase(family, R.STEPS_EXPOSURE, j['lr'], [1.0] * R.STEPS_EXPOSURE, states['k000'], exp_batches)
    if family == 'chronos2':
        write(dd / 'audit_exposure.json', dict(status='passed'))
    steps = R.STEPS_BACKGROUND if failure is None else failure
    bg = phase(family, R.STEPS_BACKGROUND, j['lr'], [0.9] * steps, states['k384'] if failure is None else 'partial',
               V.intended(man, j['world'], 'P', 'background', R.STEPS_BACKGROUND))
    bg['initial_state_sha256'] = states['k000']
    kept = {str(s): states[f'k{s:03d}'] for s in R.KEEP if s <= steps}
    bg['kept_state_sha256' if family == 'timesfm25' else 'saved_state_sha256'] = kept
    if family == 'chronos2':
        write(dd / 'audit_background.json', dict(status='passed' if failure is None else 'failed'))
        if failure is not None:                     # the native path records no steps when the trainer raises
            bg = {k: bg[k] for k in ('intended_batches', 'initial_state_sha256', 'saved_state_sha256')}
    done = ['k000'] + [f'k{int(s):03d}' for s in kept] + (['k384'] if failure is None else [])
    ck = {k: dict(state_sha256=states[k], predictions=save(dd / k, medians(source, k))) for k in done}
    out = dict(exposure=exp, background=bg, checkpoints=ck)
    if failure is not None:
        out['nonfinite'] = dict(stage='loss', step=failure, phase='background')
    return out, 'passed' if failure is None else 'nonfinite'


def make_run(root, session, medians=median_of, nonfinite=None, repeat_identical=True, gpu=GPU):
    """A run folder of the session with one record per job of the frozen list; nonfinite maps job ids to failures."""
    nonfinite = nonfinite or {}
    first, manifest = read(V.FREEZE_RECORD), read(V.MANIFEST)
    man, man_sha = R.inputs_manifest()
    family = R.sessions()[session][0]
    jobs = R.job_list(session, R.design())
    run = Path(root) / f'persistence_wiki_{session}_20261114T160000_000000Z'
    ev = run / 'evidence'
    write(ev / 'run.json', dict(run_id=run.name, zip_name=manifest['zip_name'], zip_sha256=manifest['zip_sha256'], started_utc=START.isoformat()))
    write(ev / 'gpu.json', dict(name=gpu, driver='1', bound_for_all_jobs=True))
    write(ev / 'job_list.json', jobs)
    write(ev / 'chronos2_gate/result.json', dict(status='passed', actual_verified_optimizer_updates=2, base_all_state_unchanged=True,
                                                 base_initial_state_sha256=X.CHRONOS['base_sha'], base_final_state_sha256=X.CHRONOS['base_sha'],
                                                 clone_parameters_changed=True, clone_final_state_sha256='clone'))
    sources = dict(first['base_files'], **{first['runner']['path']: first['runner']['sha256']})
    t, bad, stages = START + timedelta(seconds=60), [], [dict(stage='gate_chronos2_two_updates', returncode=0, seconds=1.0)]
    for j in jobs:
        dd = run / 'out/jobs' / j['id']
        dd.mkdir(parents=True)
        r = dict(job=j, session=session, status='passed', started_utc=t.isoformat(), design_sha256=R.DESIGN_SHA, inputs_manifest_sha256=man_sha,
                 rehearsal=False, test_mode=False, steps_of_execution_code=R.STEPS_EXPOSURE, environment=dict(gpu=gpu),
                 **{k: sources[p] for k, p in V.SOURCES.items()})
        t += timedelta(seconds=10)
        r.update(finished_utc=t.isoformat(), elapsed_seconds=10.0)
        if j['kind'] == 'gate':
            r.update(gate_passed=True, selftest={})
        else:
            r.update(training_seed=man['worlds'][j['world']]['training_seed'], initial_state_sha256='initial')
        if j['kind'] == 'base_eval':
            r['predictions'] = save(dd, medians(j['id']))
        if j['kind'] == 'train':
            source = j.get('repeat_of', j['id']) if repeat_identical else j['id']
            rec, status = training(j, dd, man, family, source, medians, nonfinite.get(j['id']))
            r.update(rec, status=status)
            if status == 'nonfinite':
                bad.append(dict(job=j['id'], stage='loss'))
        write(dd / 'result.json', r)
        stages.append(dict(stage=j['id'], returncode=0, seconds=10.0))
    write(ev / 'stages.json', stages)
    write(ev / 'jobs_completed.json', dict(count=len([j for j in jobs if j['kind'] != 'gate']), session=session, nonfinite_jobs=bad,
                                           finished_utc=(t + timedelta(seconds=5)).isoformat()))
    return run


def export(run, dest):
    """The export folder of a run: one part and its index."""
    buf = io.BytesIO()
    files = sorted(p for p in run.rglob('*') if p.is_file())
    with tarfile.open(fileobj=buf, mode='w:xz', preset=0) as tar:
        for p in files:
            tar.add(p, arcname=p.relative_to(run).as_posix())
    data = buf.getvalue()
    dest.mkdir(parents=True)
    name = run.name + '_results.tar.xz.part00'
    (dest / name).write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    write(dest / 'export_index.json', dict(run_id=run.name, archive_sha256=digest, archive_bytes=len(data), mirrored_files=len(files), gpu=GPU,
                                           parts=[dict(name=name, bytes=len(data), sha256=digest)]))
    return dest


def edit(run, job, change):
    path = run / 'out/jobs' / job / 'result.json'
    r = read(path)
    change(r)
    write(path, r)


@pytest.fixture(autouse=True)
def frozen_state(monkeypatch, tmp_path_factory):
    assert not R.REHEARSAL
    return use_stand_in(monkeypatch, tmp_path_factory)


def test_the_stand_in_has_the_inputs_of_the_study():
    man, _ = R.inputs_manifest()
    assert man['status'] == 'prepared_persistence_inputs_no_model_results' and len(man['files']) == FZ.N_FILES
    assert len(V.intended(man, 'world_05', 'P', 'background', 384)) == 384 and len(V.intended(man, 'world_05', 'B', 'Z', 96)) == 96


def test_export_is_unpacked_verified_and_recorded(tmp_path):
    run = make_run(tmp_path / 'colab', 'chronos2_per_a')
    record = tmp_path / 'sessions/chronos2_per_a_verification.json'
    V.main(['--session', 'chronos2_per_a', '--export', str(export(run, tmp_path / 'export')), '--registered-utc', REGISTERED,
            '--dest', str(tmp_path / 'run_copies'), '--record', str(record)])
    out = read(record)
    assert out['status'] == 'passed_session_export_verification' and out['jobs'] == 33 and out['statuses'] == {'passed': 33}
    assert out['repeat'] == dict(job='repeat_train_chronos2_world_01_C', of='train_chronos2_world_01_C', both_passed=True, identical=True)
    assert out['nonfinite_jobs'] == [] and out['verifier_sha256'] == R.file_sha(ROOT / V.SELF)
    assert (tmp_path / 'run_copies' / run.name / 'out/jobs/train_chronos2_world_08_Z_complement/k256/predictions.npz').is_file()
    with pytest.raises(RuntimeError, match='Verification record exists'):
        V.main(['--session', 'chronos2_per_a', '--export', str(tmp_path / 'export'), '--registered-utc', REGISTERED,
                '--dest', str(tmp_path / 'other'), '--record', str(record)])


def test_timesfm_session_with_two_nonfinite_jobs_and_a_repeat_that_differs(tmp_path):
    bad = {'train_timesfm25_world_03_Z': 200, 'train_timesfm25_world_11_C': 'exposure'}
    run = make_run(tmp_path, 'timesfm25_per_a', nonfinite=bad, repeat_identical=False)
    out = V.verify('timesfm25_per_a', run, REGISTERED)
    assert out['jobs'] == 66 and out['statuses'] == {'passed': 64, 'nonfinite': 2} and out['nonfinite_jobs'] == sorted(bad)
    assert out['checkpoints_of_nonfinite_jobs'] == {'train_timesfm25_world_03_Z': ['k000', 'k128'], 'train_timesfm25_world_11_C': []}
    assert out['repeat']['identical'] is False and out['repeat']['both_passed'] is True


def test_chronos_session_with_a_failure_late_in_the_background_phase(tmp_path):
    run = make_run(tmp_path, 'chronos2_per_b', nonfinite={'train_chronos2_world_12_Z_complement': 300})
    out = V.verify('chronos2_per_b', run, REGISTERED)
    assert out['checkpoints_of_nonfinite_jobs'] == {'train_chronos2_world_12_Z_complement': ['k000', 'k128', 'k256']}


def test_a_nonfinite_prediction_after_a_finite_background_phase(tmp_path):
    job = 'train_timesfm25_world_06_Z'
    run = make_run(tmp_path, 'timesfm25_per_a')
    folder = run / 'out/jobs' / job

    def drop_k128(r):                               # the adapter path evaluates k384 first, then k128 and k256
        r.update(status='nonfinite', nonfinite=dict(stage='prediction', checkpoint='k128'))
        del r['checkpoints']['k128'], r['checkpoints']['k256']
    edit(run, job, drop_k128)
    for k in ('k128', 'k256'):
        shutil.move(folder / k, run / ('moved_' + k))
    write(run / 'evidence/jobs_completed.json', dict(read(run / 'evidence/jobs_completed.json'), nonfinite_jobs=[dict(job=job)]))
    out = V.verify('timesfm25_per_a', run, REGISTERED)
    assert out['checkpoints_of_nonfinite_jobs'] == {job: ['k000', 'k384']}


def test_the_second_gpu_model_is_allowed_and_another_is_not(tmp_path):
    assert V.verify('chronos2_per_b', make_run(tmp_path / 'a', 'chronos2_per_b', gpu='NVIDIA A100-SXM4-80GB'), REGISTERED)['gpu'].endswith('80GB')
    with pytest.raises(RuntimeError, match='GPU differs'):
        V.verify('chronos2_per_b', make_run(tmp_path / 'b', 'chronos2_per_b', gpu='Tesla T4'), REGISTERED)


def other_predictions(run):
    np.savez(run / 'out/jobs/train_chronos2_world_02_Z/k384/predictions.npz', median=median_of('other'))


def same_final_state(run):
    state = read(run / 'out/jobs/train_chronos2_world_02_C/result.json')['background']['final_state_sha256']

    def change(r):
        r['background']['final_state_sha256'] = state
        r['checkpoints']['k384']['state_sha256'] = state
    edit(run, 'train_chronos2_world_02_Z', change)


def same_checkpoint_state(run):
    def change(r):
        r['background']['saved_state_sha256']['256'] = r['background']['saved_state_sha256']['128']
        r['checkpoints']['k256']['state_sha256'] = r['checkpoints']['k128']['state_sha256']
    edit(run, 'train_chronos2_world_03_C', change)


def set_in(phase_name, key, value):
    return lambda r: r[phase_name].update({key: value})


def nan_at(phase_name, step):
    return lambda r: r[phase_name]['losses'].__setitem__(step, float('nan'))


TRAIN = 'train_chronos2_world_01_Z'
MUTATIONS = {
    'another bundle': (lambda run: write(run / 'evidence/run.json', dict(read(run / 'evidence/run.json'), zip_sha256='0' * 64)), 'another bundle'),
    'job list': (lambda run: write(run / 'evidence/job_list.json', read(run / 'evidence/job_list.json')[:-1]), 'Job list differs'),
    'extra folder': (lambda run: (run / 'out/jobs/train_chronos2_world_01_Q').mkdir(), 'Job folders differ'),
    'failed stage': (lambda run: write(run / 'evidence/stages.json', read(run / 'evidence/stages.json') + [dict(stage='x', returncode=1)]), 'stage failed'),
    'rehearsal record': (lambda run: edit(run, 'F_chronos2_world_01', lambda r: r.update(rehearsal=True)), 'Rehearsal or test record'),
    'other runner': (lambda run: edit(run, 'F_chronos2_world_02', lambda r: r.update(runner_sha256='0' * 64)), 'other sources'),
    'other runtime': (lambda run: edit(run, TRAIN, lambda r: r.update(runtime_sha256='0' * 64)), 'other sources'),
    'other design': (lambda run: edit(run, 'F_chronos2_world_02', lambda r: r.update(design_sha256='0' * 64)), 'not bound'),
    'failed job': (lambda run: edit(run, 'train_chronos2_world_04_Z', lambda r: r.update(status='failed')), 'status failed'),
    'non-finite F': (lambda run: edit(run, 'F_chronos2_world_01', lambda r: r.update(status='nonfinite')), 'status nonfinite'),
    'seed': (lambda run: edit(run, 'train_chronos2_world_04_Z_complement', lambda r: r.update(training_seed=1)), 'Training seed differs'),
    'steps of the code': (lambda run: edit(run, TRAIN, lambda r: r.update(steps_of_execution_code=384)), 'Exposure phase: steps or intended batches'),
    'exposure batches': (lambda run: edit(run, TRAIN, lambda r: r['exposure']['intended_batches'][5].update(context_hash='0' * 64)),
                         'Exposure phase: steps or intended batches'),
    'background batches': (lambda run: edit(run, TRAIN, lambda r: r['background']['intended_batches'][200].update(target_hash='0' * 64)),
                           'Background phase: intended batches'),
    'exposure steps': (lambda run: edit(run, TRAIN, set_in('exposure', 'steps_completed', 95)), 'exposure phase incomplete'),
    'exposure loss': (lambda run: edit(run, TRAIN, nan_at('exposure', 7)), 'exposure phase incomplete'),
    'background loss': (lambda run: edit(run, TRAIN, nan_at('background', 300)), 'background phase incomplete'),
    'no exposure effect': (lambda run: edit(run, TRAIN, set_in('exposure', 'final_state_sha256', 'initial')), 'exposure phase incomplete, non-finite or without effect'),
    'not from the exposure weights': (lambda run: edit(run, TRAIN, set_in('background', 'initial_state_sha256', 'other')), 'exposure weights'),
    'no audit': (lambda run: (run / 'out/jobs' / TRAIN / 'audit_background.json').unlink(), 'audit of the background phase missing'),
    'audit failed': (lambda run: write(run / 'out/jobs' / TRAIN / 'audit_exposure.json', dict(status='failed')), 'audit of the exposure phase'),
    'kept state missing': (lambda run: edit(run, TRAIN, lambda r: r['background']['saved_state_sha256'].pop('256')), 'States after 128 and 256'),
    'checkpoint state': (lambda run: edit(run, TRAIN, lambda r: r['checkpoints']['k128'].update(state_sha256='0' * 64)), 'Checkpoints differ from the states'),
    'same checkpoint state': (same_checkpoint_state, 'two checkpoints with the same state'),
    'checkpoint missing': (lambda run: edit(run, TRAIN, lambda r: r['checkpoints'].pop('k256')), 'Prediction files differ from the checkpoints'),
    'prediction file missing': (lambda run: shutil.move(run / 'out/jobs' / TRAIN / 'k128/predictions.npz', run / 'moved.npz'),
                                'Prediction files differ from the checkpoints'),
    'prediction file at the top': (lambda run: shutil.copyfile(run / 'out/jobs' / TRAIN / 'k000/predictions.npz', run / 'out/jobs' / TRAIN / 'predictions.npz'),
                                   'Prediction files differ from the checkpoints'),
    'predictions': (other_predictions, 'Prediction file differs from its record'),
    'same final state': (same_final_state, 'ended the background phase in the same state'),
    'initial state': (lambda run: edit(run, 'train_chronos2_world_04_C', lambda r: r.update(initial_state_sha256='other')), 'one initial state'),
    'order': (lambda run: edit(run, 'train_chronos2_world_02_C', lambda r: r.update(started_utc=START.isoformat())), 'frozen order'),
    'unlisted non-finite': (lambda run: write(run / 'evidence/jobs_completed.json',
                                              dict(read(run / 'evidence/jobs_completed.json'), nonfinite_jobs=[dict(job=TRAIN)])),
                            'Non-finite list differs'),
    'non-finite without its record': (lambda run: edit(run, TRAIN, lambda r: r.update(status='nonfinite')), 'without its record of the failure'),
}


@pytest.mark.parametrize('name', sorted(MUTATIONS))
def test_a_changed_run_is_refused(tmp_path, name):
    change, message = MUTATIONS[name]
    run = make_run(tmp_path, 'chronos2_per_a')
    change(run)
    with pytest.raises(RuntimeError, match=message):
        V.verify('chronos2_per_a', run, REGISTERED)


def test_learning_rates_must_decay_over_each_phase(tmp_path):
    run = make_run(tmp_path, 'timesfm25_per_a')
    edit(run, 'train_timesfm25_world_12_Z', lambda r: r['background'].update(learning_rates=r['background']['learning_rates'][:96] * 4))
    with pytest.raises(RuntimeError, match='Learning rates of the background phase'):
        V.verify('timesfm25_per_a', run, REGISTERED)


def test_the_run_must_start_after_the_registration_and_the_registration_after_the_freeze(tmp_path):
    run = make_run(tmp_path, 'chronos2_per_b')
    for registered in ('2026-11-14T16:00:30+00:00', '2026-11-14T12:00:00+00:00'):
        with pytest.raises(RuntimeError, match='did not start after the registration'):
            V.verify('chronos2_per_b', run, registered)
    with pytest.raises(RuntimeError, match='without time zone'):
        V.verify('chronos2_per_b', run, '2026-11-14T15:00:00')


def test_nothing_is_verified_without_the_second_freeze_record(tmp_path, monkeypatch):
    run = make_run(tmp_path, 'chronos2_per_b')
    monkeypatch.setattr(V, 'ANALYSIS_FREEZE_RECORD', tmp_path / 'missing.json')
    with pytest.raises(RuntimeError, match='not frozen'):
        V.verify('chronos2_per_b', run, REGISTERED)
    record = tmp_path / 'changed.json'
    write(record, dict(first_freeze_record_sha256=R.file_sha(V.FREEZE_RECORD), files={V.SELF: '0' * 64}))
    monkeypatch.setattr(V, 'ANALYSIS_FREEZE_RECORD', record)
    with pytest.raises(RuntimeError, match='second freeze record changed'):
        V.verify('chronos2_per_b', run, REGISTERED)


def test_a_rehearsal_is_not_verified(tmp_path, monkeypatch):
    run = make_run(tmp_path, 'chronos2_per_b')
    monkeypatch.setattr(R, 'REHEARSAL', True)
    with pytest.raises(RuntimeError, match='rehearsal is not verified'):
        V.verify('chronos2_per_b', run, REGISTERED)
