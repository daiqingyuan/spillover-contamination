"""Tests of the session verifier of the exposure-intensity study on synthetic run folders that follow the frozen job
lists (no model output is used). The helpers are shared with the tests of the analysis script."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib, io, json, shutil, sys, tarfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_intensity_wiki_v01 as R
import verify_intensity_wiki_session_v01 as V

X = V.X
START = datetime(2026, 11, 14, 16, 0, tzinfo=timezone.utc)
REGISTERED = '2026-11-14T15:00:00+00:00'
GPU = 'NVIDIA A100-SXM4-40GB'


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def second_record(path):
    files = {p: R.file_sha(V.ROOT / p) for p in (V.SELF, 'scripts/analyze_intensity_wiki_v01.py')}
    path.write_text(json.dumps(dict(record_id='test', first_freeze_record_sha256=R.file_sha(V.FREEZE_RECORD), files=files)))
    return path


def median_of(job_id):
    rng = np.random.default_rng(int(sha(job_id)[:12], 16))
    return (100 + 20 * rng.random(V.SHAPE)).astype(np.float32)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def read(path):
    return json.loads(path.read_text())


def make_run(root, session, medians=median_of, nonfinite=(), repeat_identical=True, gpu=GPU):
    """A run folder of the session with one record per job of the frozen list."""
    first, manifest = read(V.FREEZE_RECORD), read(V.MANIFEST)
    man, man_sha = R.inputs_manifest()
    family = R.sessions()[session][0]
    jobs = R.job_list(session, R.design())
    run = Path(root) / f'intensity_wiki_{session}_20261114T160000_000000Z'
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
                 rehearsal=False, test_mode=False, steps_of_execution_code=j.get('steps', 96), environment=dict(gpu=gpu),
                 **{k: sources[p] for k, p in V.SOURCES.items()})
        t += timedelta(seconds=10)
        r.update(finished_utc=t.isoformat(), elapsed_seconds=10.0)
        source = j.get('repeat_of', j['id']) if repeat_identical else j['id']
        if j['kind'] == 'gate':
            r.update(gate_passed=True, selftest={})
        else:
            r.update(training_seed=man['worlds'][j['world']]['training_seed'], initial_state_sha256='initial')
        if j['kind'] == 'train':
            n = j['steps']
            r.update(intended_batches=V.intended(man, j), steps_completed=n, losses=[1.0] * n, final_state_sha256=sha(source))
            if family == 'chronos2':
                r['grad_norms_after_native_clipping'] = [0.5] * n
                write(dd / 'audit.json', dict(status='passed'))
            else:
                r.update(grad_norms_before_clipping=[0.5] * n, learning_rates=[j['lr'] * (n - s) / n for s in range(n)])
        if j['id'] in nonfinite:
            r.update(status='nonfinite', nonfinite=dict(stage='loss', step=3), steps_completed=3)
            bad.append(dict(job=j['id'], stage='loss', step=3))
        elif j['kind'] != 'gate':
            if source != j['id']:
                shutil.copyfile(run / 'out/jobs' / source / 'predictions.npz', dd / 'predictions.npz')
            else:
                np.savez(dd / 'predictions.npz', median=medians(j['id']))
            with np.load(dd / 'predictions.npz') as z:
                r['predictions'] = dict(file_sha256=R.file_sha(dd / 'predictions.npz'), median_array_hash=X.array_hash(z['median']))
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
def frozen_state(monkeypatch, tmp_path):
    assert not R.REHEARSAL
    monkeypatch.setattr(V, 'ANALYSIS_FREEZE_RECORD', second_record(tmp_path / 'second_freeze_record.json'))


def test_export_is_unpacked_verified_and_recorded(tmp_path):
    run = make_run(tmp_path / 'colab', 'chronos2_int_a')
    record = tmp_path / 'sessions/chronos2_int_a_verification.json'
    V.main(['--session', 'chronos2_int_a', '--export', str(export(run, tmp_path / 'export')), '--registered-utc', REGISTERED,
            '--dest', str(tmp_path / 'run_copies'), '--record', str(record)])
    out = read(record)
    assert out['status'] == 'passed_session_export_verification' and out['jobs'] == 81 and out['statuses'] == {'passed': 81}
    assert out['repeat'] == dict(job='repeat_train_chronos2_world_01_B_C', of='train_chronos2_world_01_B_C', both_passed=True, identical=True)
    assert out['nonfinite_jobs'] == [] and out['verifier_sha256'] == R.file_sha(V.ROOT / V.SELF)
    assert (tmp_path / 'run_copies' / run.name / 'out/jobs/F_chronos2_world_01/result.json').is_file()
    with pytest.raises(RuntimeError, match='Verification record exists'):
        V.main(['--session', 'chronos2_int_a', '--export', str(tmp_path / 'export'), '--registered-utc', REGISTERED,
                '--dest', str(tmp_path / 'other'), '--record', str(record)])


def test_timesfm_session_with_a_nonfinite_job_and_a_repeat_that_differs(tmp_path):
    bad = 'train_timesfm25_world_03_LP_Z'
    run = make_run(tmp_path, 'timesfm25_int_a', nonfinite=(bad,), repeat_identical=False)
    out = V.verify('timesfm25_int_a', run, REGISTERED)
    assert out['jobs'] == 162 and out['statuses'] == {'passed': 161, 'nonfinite': 1} and out['nonfinite_jobs'] == [bad]
    assert out['repeat']['identical'] is False and out['repeat']['both_passed'] is True
    assert set(out['median_job_seconds_by_steps']) == {'96', '144', '384'}


def test_the_second_gpu_model_is_allowed_and_another_is_not(tmp_path):
    assert V.verify('chronos2_int_b', make_run(tmp_path / 'a', 'chronos2_int_b', gpu='NVIDIA A100-SXM4-80GB'), REGISTERED)['gpu'].endswith('80GB')
    with pytest.raises(RuntimeError, match='GPU differs'):
        V.verify('chronos2_int_b', make_run(tmp_path / 'b', 'chronos2_int_b', gpu='Tesla T4'), REGISTERED)


def other_predictions(run):
    np.savez(run / 'out/jobs/train_chronos2_world_02_D_Z/predictions.npz', median=median_of('other'))


def same_state(run):
    state = read(run / 'out/jobs/train_chronos2_world_02_B_C/result.json')['final_state_sha256']
    edit(run, 'train_chronos2_world_02_LM_C', lambda r: r.update(final_state_sha256=state))


def other_batches(run):
    edit(run, 'train_chronos2_world_01_A9_Z', lambda r: r['intended_batches'][5].update(context_hash='0' * 64))


MUTATIONS = {
    'another bundle': (lambda run: write(run / 'evidence/run.json', dict(read(run / 'evidence/run.json'), zip_sha256='0' * 64)), 'another bundle'),
    'job list': (lambda run: write(run / 'evidence/job_list.json', read(run / 'evidence/job_list.json')[:-1]), 'Job list differs'),
    'extra folder': (lambda run: (run / 'out/jobs/train_chronos2_world_01_B_Q').mkdir(), 'Job folders differ'),
    'failed stage': (lambda run: write(run / 'evidence/stages.json', read(run / 'evidence/stages.json') + [dict(stage='x', returncode=1)]), 'stage failed'),
    'rehearsal record': (lambda run: edit(run, 'F_chronos2_world_01', lambda r: r.update(rehearsal=True)), 'Rehearsal or test record'),
    'other runner': (lambda run: edit(run, 'F_chronos2_world_02', lambda r: r.update(runner_sha256='0' * 64)), 'other sources'),
    'other design': (lambda run: edit(run, 'F_chronos2_world_02', lambda r: r.update(design_sha256='0' * 64)), 'not bound'),
    'failed job': (lambda run: edit(run, 'train_chronos2_world_01_D1_Z', lambda r: r.update(status='failed')), 'status failed'),
    'non-finite F': (lambda run: edit(run, 'F_chronos2_world_01', lambda r: r.update(status='nonfinite')), 'status nonfinite'),
    'seed': (lambda run: edit(run, 'train_chronos2_world_04_LP_Z', lambda r: r.update(training_seed=1)), 'Training seed differs'),
    'steps': (lambda run: edit(run, 'train_chronos2_world_03_D_C', lambda r: r.update(steps_completed=96)), 'Training incomplete'),
    'steps of the code': (lambda run: edit(run, 'train_chronos2_world_03_A9_C', lambda r: r.update(steps_of_execution_code=96)), 'Steps or intended batches'),
    'batches': (other_batches, 'Steps or intended batches'),
    'non-finite loss': (lambda run: edit(run, 'train_chronos2_world_01_B_Z', lambda r: r['losses'].__setitem__(4, float('nan'))), 'Training incomplete'),
    'no effect': (lambda run: edit(run, 'train_chronos2_world_01_B_Z', lambda r: r.update(final_state_sha256='initial')), 'without effect'),
    'no audit': (lambda run: (run / 'out/jobs/train_chronos2_world_01_B_Z/audit.json').unlink(), 'audit missing'),
    'predictions': (other_predictions, 'Prediction file differs'),
    'same state': (same_state, 'ended in the same state'),
    'initial state': (lambda run: edit(run, 'train_chronos2_world_04_LM_Z', lambda r: r.update(initial_state_sha256='other')), 'one initial state'),
    'order': (lambda run: edit(run, 'train_chronos2_world_02_B_C', lambda r: r.update(started_utc=START.isoformat())), 'frozen order'),
    'unlisted non-finite': (lambda run: write(run / 'evidence/jobs_completed.json',
                                              dict(read(run / 'evidence/jobs_completed.json'), nonfinite_jobs=[dict(job='train_chronos2_world_01_B_Z')])),
                            'Non-finite list differs'),
}


@pytest.mark.parametrize('name', sorted(MUTATIONS))
def test_a_changed_run_is_refused(tmp_path, name):
    change, message = MUTATIONS[name]
    run = make_run(tmp_path, 'chronos2_int_a')
    change(run)
    with pytest.raises(RuntimeError, match=message):
        V.verify('chronos2_int_a', run, REGISTERED)


def test_learning_rates_must_follow_the_condition(tmp_path):
    run = make_run(tmp_path, 'timesfm25_int_b')
    edit(run, 'train_timesfm25_world_12_LP_Z', lambda r: r.update(learning_rates=[x / 10 for x in r['learning_rates']]))
    with pytest.raises(RuntimeError, match='Learning rates do not follow'):
        V.verify('timesfm25_int_b', run, REGISTERED)


def test_the_run_must_start_after_the_registration_and_the_registration_after_the_freeze(tmp_path):
    run = make_run(tmp_path, 'chronos2_int_c')
    for registered in ('2026-11-14T16:00:30+00:00', '2026-11-14T12:00:00+00:00'):
        with pytest.raises(RuntimeError, match='did not start after the registration'):
            V.verify('chronos2_int_c', run, registered)
    with pytest.raises(RuntimeError, match='without time zone'):
        V.verify('chronos2_int_c', run, '2026-11-14T15:00:00')


def test_nothing_is_verified_without_the_second_freeze_record(tmp_path, monkeypatch):
    run = make_run(tmp_path, 'chronos2_int_d')
    monkeypatch.setattr(V, 'ANALYSIS_FREEZE_RECORD', tmp_path / 'missing.json')
    with pytest.raises(RuntimeError, match='not frozen'):
        V.verify('chronos2_int_d', run, REGISTERED)
    record = tmp_path / 'changed.json'
    write(record, dict(first_freeze_record_sha256=R.file_sha(V.FREEZE_RECORD), files={V.SELF: '0' * 64}))
    monkeypatch.setattr(V, 'ANALYSIS_FREEZE_RECORD', record)
    with pytest.raises(RuntimeError, match='second freeze record changed'):
        V.verify('chronos2_int_d', run, REGISTERED)
