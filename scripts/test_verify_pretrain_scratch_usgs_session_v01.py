"""Tests of the session verifier of the control pretrained from scratch in the streamflow domain (E8): a test-mode session
packed as an export."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip('torch')
pytest.importorskip('chronos')
pytest.importorskip('pyarrow')
import pretrain_scratch_data_v01 as D
import pretrain_scratch_usgs_standin_v01 as T
import run_pretrain_scratch_usgs_v01 as R
import verify_pretrain_scratch_session_v01 as V0
import verify_pretrain_scratch_usgs_session_v01 as V
from test_run_pretrain_scratch_usgs_v01 import SCALE, SESSION, session  # noqa: F401  (the test-mode pilot session, run once)


@pytest.fixture()
def exported(session, tmp_path, monkeypatch):
    run = tmp_path / 'run'
    shutil.copytree(session['out'], run / 'out')
    manifest = T.evidence_files(run, SESSION, session['jobs'])
    monkeypatch.setattr(R, 'PACK', session['tmp'] / 'pack')                    # the stand-in pack of the session
    d = json.loads(R.DESIGN.read_text())
    d = dict(d, test_scale=SCALE, worlds=dict(d['worlds'], pack_sha256=session['pack']['worlds_sha256']))
    return dict(run=run, manifest=manifest, jobs=session['jobs'], d=d, tmp=tmp_path)


def check(e, run=None, jobs=None):
    return V.verify(SESSION, run or e['run'], e['d'], e['manifest'], jobs or e['jobs'], allow_test=True)


def edit(e, job, fn):
    path = e['run'] / 'out/jobs' / job / 'result.json'
    r = json.loads(path.read_text())
    fn(r)
    path.write_text(json.dumps(r))


def test_export_round_trip_and_verification(exported):
    e = exported
    idx, data = V0.reassemble(T.export_of(e['run'], e['tmp'] / 'export', 'pretrain_scratch_usgs_pilot_T'))
    run, n = V0.extract(data, idx, e['tmp'] / 'copies')
    out = check(e, run)
    assert out['jobs'] == 9 and out['worlds'] == ['world_01', 'world_02'] and len(out['training_jobs']) == 7 and out['repeats_identical'] == 1 and n > 20
    assert out['per_step_files'] == 14 and out['stage'] == 'pilot' and out['session'] == SESSION and out['earlier_runs'] == []
    with pytest.raises(RuntimeError):
        V0.extract(data, idx, e['tmp'] / 'copies')                                  # a run copy is never overwritten
    export = T.export_of(e['run'], e['tmp'] / 'second', 'pretrain_scratch_usgs_pilot_T')
    part = export / 'part00'
    part.write_bytes(part.read_bytes()[:-1] + b'\x00')
    with pytest.raises(RuntimeError):
        V0.reassemble(export)


def test_the_partner_worlds_and_the_pack_of_this_study_are_required(exported):
    e = exported
    check(e)
    assert D.PARTNER['world_16'] == 'world_03'                                       # the registered verifier reads the partner worlds of this study
    edit(e, 'world_02_Q_r2', lambda r: r['record'].update(partner='world_03'))
    with pytest.raises(RuntimeError, match='Partner world'):
        check(e)


def test_another_pack_is_refused(exported):
    e = exported
    edit(e, 'world_01_C_r2', lambda r: r.update(pack_sha256='0' * 64))
    with pytest.raises(RuntimeError, match='World pack'):
        check(e)


def test_incomplete_or_failed_runs_are_refused(exported):
    e = exported
    shutil.move(str(e['run'] / 'out/jobs/world_02_C2_r2'), str(e['tmp'] / 'moved'))
    with pytest.raises(FileNotFoundError):
        check(e)
    shutil.move(str(e['tmp'] / 'moved'), str(e['run'] / 'out/jobs/world_02_C2_r2'))
    check(e)
    edit(e, 'world_02_C2_r2', lambda r: r.update(status='failed'))
    with pytest.raises(RuntimeError, match='did not pass'):
        check(e)


def test_changed_records_are_refused(exported):
    e = exported
    def expect(job, fn, match):
        path = e['run'] / 'out/jobs' / job / 'result.json'
        saved = path.read_text()
        edit(e, job, fn)
        with pytest.raises(RuntimeError, match=match):
            check(e)
        path.write_text(saved)
    expect('world_01_Q_r2', lambda r: r['record'].update(steps_differing_from_control=r['record']['steps_differing_from_control'] + 1), 'exposed steps')
    expect('world_01_C_r2_repeat', lambda r: r['repeat'].update(identical=False), 'repeated control')
    expect('world_02_C_r2', lambda r: r['record'].update(seeds=dict(r['record']['seeds'], init=1)), 'Seeds')
    expect('world_02_C2_r2', lambda r: r['record'].update(plan_sha256='0' * 64), 'share plan')
    expect('gate_selftest', lambda r: r['selftest'].update(equals_reference=False), 'Self-test')
    expect('world_01_Q_r2', lambda r: r['sources'].update({'pretrain_scratch_v01.py': '0' * 64}) or r.update(environment=dict(r['environment'], torch='0')), 'different environments')
    path = e['run'] / 'out/jobs/world_01_Q_r2/forecasts.npy'
    f = np.load(path)
    f[0, 0, 0] += 1.0
    np.save(path, f)
    with pytest.raises(RuntimeError, match='Forecasts malformed'):
        check(e)


def test_job_list_bundle_and_rounds_must_match(exported):
    e = exported
    other = [dict(j, repeats=3) if j['kind'] != 'gate' else j for j in e['jobs']]
    with pytest.raises(RuntimeError, match='job list'):
        check(e, jobs=other)
    (e['run'] / 'evidence/run.json').write_text(json.dumps(dict(zip_sha256='y' * 64)))
    with pytest.raises(RuntimeError, match='another bundle'):
        check(e)
    T.evidence_files(e['run'], SESSION, e['jobs'])
    log = json.loads((e['run'] / 'evidence/rounds.json').read_text())
    log[0]['jobs'] = log[0]['jobs'][::-1]
    (e['run'] / 'evidence/rounds.json').write_text(json.dumps(log))
    with pytest.raises(RuntimeError, match='rounds'):
        check(e)


def test_main_writes_one_record_per_session(exported, monkeypatch, tmp_path):
    e = exported
    export = T.export_of(e['run'], tmp_path / 'export_main', 'pretrain_scratch_usgs_pilot_T')
    manifest = dict(e['manifest'], design_sha256='d' * 64, files={})
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    seen = {}
    monkeypatch.setattr(V, 'EVIDENCE', tmp_path / 'evidence')
    monkeypatch.setattr(V, 'record_path', lambda s, evidence=None: tmp_path / 'evidence' / 'sessions' / f'{s}_verification.json')
    monkeypatch.setattr(V, 'manifest_path', lambda stage: seen.update(stage=stage) or tmp_path / 'manifest.json')
    monkeypatch.setattr(R, 'design', lambda: e['d'])
    monkeypatch.setattr(R, 'frozen', lambda d: True)
    monkeypatch.setattr(R, 'TEST', False)
    monkeypatch.setattr(R, 'DESIGN_SHA', 'd' * 64)
    monkeypatch.setattr(R, 'require_frozen_files', lambda: {})
    monkeypatch.setattr(R, 'job_list', lambda s, d: e['jobs'])
    monkeypatch.setattr(V, 'verify', lambda session, run, d, manifest, jobs: dict(session=session, stage='pilot', run_id=Path(run).name, jobs=len(jobs)))
    V.main(['--session', SESSION, '--export', str(export), '--dest', str(tmp_path / 'copies')])
    rec = json.loads((tmp_path / 'evidence/sessions/usgs_pilot_verification.json').read_text())
    assert rec['status'] == 'passed_session_export_verification' and rec['evidence'] is True and seen == dict(stage='pilot') and rec['jobs'] == 9
    assert rec['verifier_sha256'] == D.file_sha(V.__file__) and rec['registered_verifier_sha256'] == D.file_sha(V0.__file__) and rec['extracted_files'] > 20
    assert (tmp_path / 'copies' / 'pretrain_scratch_usgs_pilot_T' / 'out/jobs/world_01_C_r2/forecasts.npy').exists()
    with pytest.raises(RuntimeError, match='Verification record exists'):
        V.main(['--session', SESSION, '--export', str(export), '--dest', str(tmp_path / 'copies2')])
