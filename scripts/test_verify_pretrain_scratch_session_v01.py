"""Tests of the session verifier of the from-scratch pretraining control (draft): a test-mode session packed as an export."""
import hashlib
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

import os
import subprocess

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip('torch')
pytest.importorskip('chronos')
pytest.importorskip('pyarrow')
import run_pretrain_scratch_v01 as R
import verify_pretrain_scratch_session_v01 as V
from test_run_pretrain_scratch_v01 import RUNNER, run, session  # noqa: F401  (the test-mode pilot session, run once)


def pack(run_dir, tmp, name='pretrain_scratch_pilot_r10_T'):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        for base in ('out', 'evidence'):
            for p in sorted((run_dir / base).rglob('*')):
                if p.is_file():
                    tar.add(p, arcname=base + '/' + str(p.relative_to(run_dir / base)), recursive=False)
    data = buf.getvalue()
    export = tmp / 'export'
    export.mkdir()
    parts = []
    for k in range(0, len(data), 40_000):
        part = export / f'part{len(parts):02d}'
        part.write_bytes(data[k:k + 40_000])
        parts.append(dict(name=part.name, bytes=part.stat().st_size, sha256=hashlib.sha256(part.read_bytes()).hexdigest()))
    (export / 'export_index.json').write_text(json.dumps(dict(run_id=name, archive_sha256=hashlib.sha256(data).hexdigest(), archive_bytes=len(data), parts=parts)))
    return export


def round_log(jobs):
    run_jobs = [j for j in jobs if j['kind'] != 'gate']
    return [dict(round=n, jobs=[j['id'] for j in run_jobs if j['round'] == k], cpus=os.cpu_count(), gpu_utilization_mean=None, gpu_memory_used_max_mib=None)
            for n, k in enumerate(sorted({j['round'] for j in run_jobs}), 1)]


@pytest.fixture()
def exported(session, tmp_path):
    run = tmp_path / 'run'
    shutil.copytree(session['out'], run / 'out')
    ev = run / 'evidence'
    ev.mkdir()
    jobs = session['jobs']
    manifest = dict(zip_sha256='z' * 64, sessions=dict(pilot_r10=[j['id'] for j in jobs]), files={})
    for name, value in (('run.json', dict(zip_sha256='z' * 64)), ('gpu.json', dict(name='cpu (test mode)', driver='none')), ('job_list.json', jobs),
                        ('stages.json', [dict(stage=j['id'], returncode=0) for j in jobs]), ('jobs_completed.json', dict(session='pilot_r10', count=7)),
                        ('rounds.json', round_log(jobs)),
                        ('big_files.json', {f"{j['id']}/{n}": 'a' * 64 for j in jobs if j['kind'] in ('train', 'repeat') for n in ('digests.npy', 'losses.npy')})):
        (ev / name).write_text(json.dumps(value))
    d = json.loads(R.DESIGN.read_text())
    return dict(run=run, manifest=manifest, jobs=jobs, d=d, tmp=tmp_path)


def check(e, run=None):
    return V.verify('pilot_r10', run or e['run'], e['d'], e['manifest'], e['jobs'], 'pilot', allow_test=True)


def test_export_round_trip_and_verification(exported):
    e = exported
    idx, data = V.reassemble(pack(e['run'], e['tmp']))
    run, n = V.extract(data, idx, e['tmp'] / 'copies')
    out = check(e, run)
    assert out['jobs'] == 9 and out['worlds'] == ['world_01', 'world_02'] and len(out['training_jobs']) == 7 and out['repeats_identical'] == 1 and n > 20
    assert out['per_step_files'] == 14 and out['earlier_runs'] is None
    with pytest.raises(RuntimeError):
        V.extract(data, idx, e['tmp'] / 'copies')                                   # a run copy is never overwritten
    export = pack(e['run'], e['tmp'] / 'second' if (e['tmp'] / 'second').mkdir() is None else None)
    part = export / 'part00'
    part.write_bytes(part.read_bytes()[:-1] + b'\x00')
    with pytest.raises(RuntimeError):
        V.reassemble(export)


def edit(e, job, fn):
    path = e['run'] / 'out/jobs' / job / 'result.json'
    r = json.loads(path.read_text())
    fn(r)
    path.write_text(json.dumps(r))


@pytest.mark.parametrize('case', ['forecast', 'status', 'flag', 'steps', 'same_final', 'repeat', 'selftest', 'missing', 'bundle', 'gpu', 'seed', 'count', 'rounds', 'no_rounds',
                                  'repeat_fields', 'same_batches', 'copied_forecasts', 'no_stages', 'gate_flag', 'environment', 'per_step'])
def test_tampered_exports_are_refused(exported, case):
    e = exported
    if case == 'forecast':
        p = e['run'] / 'out/jobs/world_02_Q_r10/forecasts.npy'
        f = np.load(p)
        f[0, 0, 0] += 1e-9
        np.save(p, f)
    elif case == 'status':
        edit(e, 'world_01_C2_r10', lambda r: r.update(status='failed'))
    elif case == 'flag':
        edit(e, 'world_01_Q_r10', lambda r: r['record'].update(equal_to_control_outside_exposed_steps=False))
    elif case == 'steps':
        edit(e, 'world_01_Q_r10', lambda r: r['record'].update(steps_differing_from_control=r['record']['exposed_steps'] - 1))
    elif case == 'same_final':
        c = json.loads((e['run'] / 'out/jobs/world_02_C_r10/result.json').read_text())['record']['final_state_sha256']
        edit(e, 'world_02_C2_r10', lambda r: r['record'].update(final_state_sha256=c))
    elif case == 'repeat':
        edit(e, 'world_01_C_r10_repeat', lambda r: r['repeat'].update(identical=False))
    elif case == 'selftest':
        edit(e, 'gate_selftest', lambda r: r['selftest'].update(equals_reference=False))
    elif case == 'missing':
        (e['run'] / 'out/jobs/world_02_C2_r10/result.json').rename(e['run'] / 'out/jobs/world_02_C2_r10/gone.json')
    elif case == 'bundle':
        e['manifest']['zip_sha256'] = 'y' * 64
    elif case == 'gpu':
        edit(e, 'world_02_Q_r10', lambda r: r['environment'].update(gpu='another'))
    elif case == 'seed':
        edit(e, 'world_02_Q_r10', lambda r: r['record']['seeds'].update(plan=1))
    elif case == 'count':
        (e['run'] / 'evidence/jobs_completed.json').write_text(json.dumps(dict(session='pilot_r10', count=6)))
    elif case == 'rounds':                                                          # the session ran its jobs in other groups than planned
        log = round_log(e['jobs'])
        log[0]['jobs'], log[-1]['jobs'] = log[0]['jobs'][:-1], log[-1]['jobs'] + log[0]['jobs'][-1:]
        (e['run'] / 'evidence/rounds.json').write_text(json.dumps(log))
    elif case == 'no_rounds':
        (e['run'] / 'evidence/rounds.json').unlink()
    elif case == 'repeat_fields':                                                   # the repeat says identical, but its batches differ from the first run
        edit(e, 'world_01_C_r10_repeat', lambda r: r['record'].update(batches_sha256='b' * 64))
    elif case == 'same_batches':                                                    # a treated arm that saw the batches of the control
        c = json.loads((e['run'] / 'out/jobs/world_01_C_r10/result.json').read_text())['record']['batches_sha256']
        edit(e, 'world_01_Q_r10', lambda r: r['record'].update(batches_sha256=c))
    elif case == 'copied_forecasts':                                                # the forecasts of the control under the name of a treated arm
        shutil.copyfile(e['run'] / 'out/jobs/world_02_C_r10/forecasts.npy', e['run'] / 'out/jobs/world_02_Q_r10/forecasts.npy')
        c = json.loads((e['run'] / 'out/jobs/world_02_C_r10/result.json').read_text())['record']['forecasts_sha256']
        edit(e, 'world_02_Q_r10', lambda r: r['record'].update(forecasts_sha256=c))
    elif case == 'no_stages':
        (e['run'] / 'evidence/stages.json').write_text('[]')
    elif case == 'gate_flag':
        edit(e, 'gate_selftest', lambda r: r.pop('gate_passed'))
    elif case == 'environment':
        edit(e, 'world_02_C2_r10', lambda r: r['environment'].update(numpy='0.0'))
    elif case == 'per_step':                                                        # the per-step arrays of one job were not copied to Drive
        files = json.loads((e['run'] / 'evidence/big_files.json').read_text())
        files.pop('world_02_Q_r10/digests.npy')
        (e['run'] / 'evidence/big_files.json').write_text(json.dumps(files))
    with pytest.raises((RuntimeError, FileNotFoundError)):
        check(e)


def test_formal_verification_refuses_test_mode_records(exported):
    e = exported
    with pytest.raises((RuntimeError, FileNotFoundError, KeyError)):
        V.verify('pilot_r10', e['run'], e['d'], e['manifest'], e['jobs'], 'pilot', allow_test=False)


@pytest.fixture(scope='module')
def probes(session):
    """The second rehearsal in test mode: the gates, then the speed tests of every round side by side."""
    env, out = session['env'], session['tmp'] / 'probe_run' / 'out'
    out.mkdir(parents=True)
    jobs = json.loads(subprocess.run([sys.executable, str(RUNNER), '--session', 'rehearsal2', '--list'], capture_output=True, text=True, env=env, check=True).stdout)
    for j in jobs[:2]:
        run('rehearsal2', j['id'], out, env)
    for k in sorted({j['round'] for j in jobs[2:]}):
        procs = [subprocess.Popen([sys.executable, str(RUNNER), '--session', 'rehearsal2', '--job', j['id'], '--out', str(out)], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, env=env) for j in jobs[2:] if j['round'] == k]
        assert all(p.wait(timeout=900) == 0 for p in procs)
    return dict(out=out, jobs=jobs)


def test_second_rehearsal_export(probes, tmp_path):
    run_dir, jobs = tmp_path / 'run', probes['jobs']
    shutil.copytree(probes['out'], run_dir / 'out')
    ev = run_dir / 'evidence'
    ev.mkdir()
    manifest = dict(zip_sha256='z' * 64, sessions=dict(rehearsal2=[j['id'] for j in jobs]), files={})
    for name, value in (('run.json', dict(zip_sha256='z' * 64)), ('gpu.json', dict(name='cpu (test mode)', driver='none')), ('job_list.json', jobs),
                        ('stages.json', [dict(stage=j['id'], returncode=0) for j in jobs]), ('jobs_completed.json', dict(session='rehearsal2', count=10)),
                        ('rounds.json', round_log(jobs))):
        (ev / name).write_text(json.dumps(value))
    d = json.loads(R.DESIGN.read_text())
    out = V.verify('rehearsal2', run_dir, d, manifest, jobs, 'rehearsal2', allow_test=True)
    assert [x['jobs'] for x in out['side_by_side']] == [1, 2, 3, 4] and out['training_jobs'] == {} and out['repeats_identical'] == 0
    assert all(x['seconds_per_1000_steps']['slowest'] >= x['seconds_per_1000_steps']['mean'] > 0 for x in out['side_by_side'])
    assert out['speed'] == json.loads((run_dir / 'out/jobs/probe1a_world_01/result.json').read_text())['speed']
    path = run_dir / 'out/jobs/probe4c_world_01/result.json'
    r = json.loads(path.read_text())
    r['record']['final_state_sha256'] = 'f' * 64
    path.write_text(json.dumps(r))
    with pytest.raises(RuntimeError, match='end differently'):
        V.verify('rehearsal2', run_dir, d, manifest, jobs, 'rehearsal2', allow_test=True)
