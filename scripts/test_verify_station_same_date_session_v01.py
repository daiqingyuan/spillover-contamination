"""Tests of scripts/verify_station_same_date_session_v01.py (E2). The bundle is a draft build in a temporary folder, the session
a made-up run folder whose job records carry the fields the verifier reads; the reference records are those of the registered
domain sessions. Nothing is written into the project."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import io, json, os, sys, tarfile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_station_same_date_colab_v01 as BS
import prepare_station_same_date_v01 as E
import verify_station_same_date_session_v01 as V

R, RD, X, ROOT = V.R, V.RD, V.X, V.ROOT
GPU = 'NVIDIA A100-SXM4-40GB'
FROZEN, REGISTERED, START = '2026-11-27T00:00:00+00:00', '2026-11-27T12:00:00+00:00', datetime(2026, 11, 28, tzinfo=timezone.utc)


@pytest.fixture(scope='module')
def setup(tmp_path_factory):
    base = tmp_path_factory.mktemp('verify')
    tree = base / 'project'
    (tree / 'data/domains_v02').mkdir(parents=True)
    for name in ('protocol', 'scripts'):
        os.symlink(ROOT / name, tree / name)
    d = json.loads(R.DESIGN.read_text())
    inputs = {}
    for domain in R.DOMAINS:
        blobs, man = E.build(domain)
        E.write(base / 'inputs' / domain, blobs, man)
        (tree / d['domains'][domain]['inputs']).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(ROOT / d['domains'][domain]['formal_worlds']['path'], tree / d['domains'][domain]['formal_worlds']['path'])
        os.symlink(base / 'inputs' / domain, tree / d['domains'][domain]['inputs'])
        inputs[domain] = base / 'inputs' / domain
    saved = X.TEST_MODE
    X.TEST_MODE = True
    try:
        outputs, manifest = BS.build(tree, draft=True)
    finally:
        X.TEST_MODE = saved
    manifest['draft'] = False
    (base / 'dist').mkdir()
    (base / 'dist' / BS.ZIP_NAME).write_bytes(dict((str(p), b) for p, b in outputs)['dist/' + BS.ZIP_NAME])
    (base / 'dist' / BS.MANIFEST_NAME).write_text(json.dumps(manifest))
    pins = dict(design=X.file_sha(R.DESIGN), inputs={dom: X.file_sha(p / 'manifest.json') for dom, p in inputs.items()})
    freeze = dict(created_utc=FROZEN, design=dict(sha256=pins['design']), inputs_manifest_sha256=pins['inputs'],
                  files={p: X.file_sha(ROOT / p) for p in V.SOURCES.values()})
    (base / 'freeze.json').write_text(json.dumps(freeze))
    return dict(base=base, manifest=manifest, inputs=inputs, pins=pins, design=d)


@pytest.fixture
def frozen(setup, monkeypatch):
    monkeypatch.setattr(X, 'TEST_MODE', False)
    monkeypatch.setattr(R, 'DESIGN_SHA', setup['pins']['design'])
    monkeypatch.setattr(R, 'INPUTS_SHA', dict(setup['pins']['inputs']))
    monkeypatch.setattr(V, 'MANIFEST', setup['base'] / 'dist' / BS.MANIFEST_NAME)
    monkeypatch.setattr(V, 'FREEZE_RECORD', setup['base'] / 'freeze.json')
    real = R.job_list

    def job_list(session, d=None, inputs_dir=None):      # the draft inputs stand in for the inputs fixed at a freeze
        saved, X.TEST_MODE = X.TEST_MODE, True
        try:
            return real(session, d, setup['inputs'][R.sessions()[session][1]])
        finally:
            X.TEST_MODE = saved
    monkeypatch.setattr(R, 'job_list', job_list)
    return setup


def make_run(dest, session, setup, tweak=None, nonfinite=()):
    family, domain = R.sessions()[session]
    jobs = R.job_list(session)
    run = dest / f'station_same_date_{session}_20261128T000000_000000Z'
    (run / 'evidence/chronos2_gate').mkdir(parents=True); (run / 'out/jobs').mkdir(parents=True)
    put = lambda rel, value: (run / rel).write_text(json.dumps(value))
    man = setup['manifest']
    put('evidence/run.json', dict(run_id=run.name, zip_name=man['zip_name'], zip_sha256=man['zip_sha256'], started_utc=START.isoformat()))
    put('evidence/gpu.json', dict(name=GPU, driver='0', bound_for_all_jobs=True))
    put('evidence/job_list.json', jobs)
    base_sha = X.CHRONOS['base_sha']
    put('evidence/chronos2_gate/result.json', dict(status='passed', actual_verified_optimizer_updates=2, base_all_state_unchanged=True,
                                                   base_initial_state_sha256=base_sha, base_final_state_sha256=base_sha, clone_parameters_changed=True,
                                                   clone_final_state_sha256='c' * 64))
    put('evidence/stages.json', [dict(stage='gate_chronos2_two_updates', returncode=0)] + [dict(stage=j['id'], returncode=0) for j in jobs])
    sources = {k: X.file_sha(ROOT / p) for k, p in V.SOURCES.items()}
    rng, t, recs = np.random.default_rng(0), START, {}
    for j in jobs:
        dd = run / 'out/jobs' / j['id']
        dd.mkdir()
        r = dict(job=j, session=session, status='passed', design_sha256=R.DESIGN_SHA, test_mode=False, environment=dict(gpu=GPU),
                 inputs_manifest_sha256=R.INPUTS_SHA[domain], worlds_manifest_sha256=setup['design']['domains'][domain]['formal_worlds']['manifest_sha256'],
                 domain_runs_design_sha256=RD.DESIGN_SHA, started_utc=(t + timedelta(seconds=1)).isoformat(),
                 finished_utc=(t + timedelta(seconds=2)).isoformat(), **sources)
        t += timedelta(seconds=2)
        if j['kind'] == 'gate':
            r['gate_passed'] = True
        else:
            ref_id = j.get('reproduces') or (j['id'] if j['kind'] == 'base_eval' else None)
            ref = V.registered_record(family, domain, ref_id)[0] if ref_id else dict(training_seed=7, initial_state_sha256='a' * 64, intended_batches=['b'])
            r.update(training_seed=ref['training_seed'], initial_state_sha256=ref['initial_state_sha256'], final_state_sha256=ref.get('final_state_sha256', 'f' * 64))
            if 'intended_batches' in ref:
                r['intended_batches'] = ref['intended_batches']
            if j['id'] in nonfinite:
                r.update(status='nonfinite', nonfinite=dict(stage='loss'))
            else:
                median = rng.normal(size=(3, 64, 16)).astype(np.float32)
                np.savez(dd / 'predictions.npz', median=median)
                same = recs[j['repeat_of']]['predictions']['median_array_hash'] if 'repeat_of' in j else ref['predictions']['median_array_hash'] if ref_id else X.array_hash(median)
                r['predictions'] = dict(file_sha256=X.file_sha(dd / 'predictions.npz'), median_array_hash=same)
        if tweak is not None:
            tweak(j, r, dd)
        recs[j['id']] = r
        (dd / 'result.json').write_text(json.dumps(r))
    put('evidence/jobs_completed.json', dict(count=sum(j['kind'] != 'gate' for j in jobs), session=session,
                                             nonfinite_jobs=[dict(job=i) for i in nonfinite], finished_utc=(t + timedelta(seconds=1)).isoformat()))
    return run, jobs


def test_a_complete_session_passes(frozen, tmp_path):
    run, jobs = make_run(tmp_path, 'timesfm25_ghcn_sd', frozen)
    out = V.verify('timesfm25_ghcn_sd', run, REGISTERED)
    assert out['jobs'] == len(jobs) == 36 and out['statuses'] == dict(passed=36) and out['nonfinite_jobs'] == [] and out['gpu'] == GPU
    cmp = out['comparison_with_registered_sessions']
    assert sorted(cmp) == sorted(j['id'] for j in jobs if j['kind'] == 'base_eval' or 'reproduces' in j) and len(cmp) == 10
    assert all(v['identical'] and v['registered_run'].startswith('tpami_domain_timesfm25_ghcn_') for v in cmp.values())
    assert cmp['repro_train_timesfm25_ghcn_world_01_C_sd']['registered_job'] == 'train_timesfm25_ghcn_world_01_C_sd'
    assert out['repeat']['identical'] is True and out['repeat']['of'] == jobs[-1]['repeat_of'] and out['registered_utc'] == REGISTERED


def test_differences_from_the_registered_sessions_are_recorded_not_refused(frozen, tmp_path):
    def tweak(j, r, dd):
        if 'reproduces' in j or 'repeat_of' in j:
            r['predictions']['median_array_hash'] = 'd' * 64
    run, _ = make_run(tmp_path, 'timesfm25_ghcn_sd', frozen, tweak)
    out = V.verify('timesfm25_ghcn_sd', run, REGISTERED)
    assert out['comparison_with_registered_sessions']['repro_train_timesfm25_ghcn_world_01_C_sd']['identical'] is False
    assert out['repeat']['identical'] is False and out['comparison_with_registered_sessions']['F_timesfm25_ghcn_world_01']['identical'] is True


def test_non_finite_jobs(frozen, tmp_path):
    job = 'train_timesfm25_ghcn_world_07_Q_sd'
    run, _ = make_run(tmp_path / 'a', 'timesfm25_ghcn_sd', frozen, nonfinite=(job,))
    out = V.verify('timesfm25_ghcn_sd', run, REGISTERED)
    assert out['nonfinite_jobs'] == [job] and out['statuses'] == dict(passed=35, nonfinite=1)
    run, _ = make_run(tmp_path / 'b', 'chronos2_usgs_sd', frozen, nonfinite=('train_chronos2_usgs_world_07_Q_sd',))
    with pytest.raises(RuntimeError, match='status nonfinite'):
        V.verify('chronos2_usgs_sd', run, REGISTERED)


@pytest.mark.parametrize('case,message', [('design', 'Job record differs'), ('sources', 'other sources'), ('inputs', 'other inputs'), ('gpu', 'another GPU'),
                                          ('seed', 'other inputs than its registered job'), ('file', 'Prediction file differs'), ('test', 'Job record differs')])
def test_a_wrong_job_record_is_refused(frozen, tmp_path, case, message):
    def tweak(j, r, dd):
        if case == 'seed' and 'reproduces' in j:
            r['training_seed'] += 1
        if j['id'] != 'train_timesfm25_ghcn_world_05_Z_sd':
            return
        if case == 'design': r['design_sha256'] = '0' * 64
        if case == 'sources': r['runner_sha256'] = '0' * 64
        if case == 'inputs': r['inputs_manifest_sha256'] = '0' * 64
        if case == 'gpu': r['environment'] = dict(gpu='NVIDIA A100-SXM4-80GB')
        if case == 'test': r['test_mode'] = True
        if case == 'file': (dd / 'predictions.npz').write_bytes(b'0')
    run, _ = make_run(tmp_path, 'timesfm25_ghcn_sd', frozen, tweak)
    with pytest.raises(RuntimeError, match=message):
        V.verify('timesfm25_ghcn_sd', run, REGISTERED)


def test_order_and_identity(frozen, tmp_path):
    run, _ = make_run(tmp_path / 'a', 'timesfm25_ghcn_sd', frozen)
    with pytest.raises(RuntimeError, match='before the registration'):
        V.verify('timesfm25_ghcn_sd', run, '2026-11-28T00:00:30+00:00')
    with pytest.raises(RuntimeError, match='not later than the freeze'):
        V.verify('timesfm25_ghcn_sd', run, '2026-11-26T00:00:00+00:00')
    with pytest.raises(RuntimeError, match='Run identity differs'):
        V.verify('tirex_ghcn_sd', run, REGISTERED)
    os.rename(run / 'out/jobs/train_timesfm25_ghcn_world_05_Z_sd', run / 'out/jobs/other')
    with pytest.raises(RuntimeError, match='Job folders differ'):
        V.verify('timesfm25_ghcn_sd', run, REGISTERED)


def test_main_from_an_export(frozen, tmp_path, capsys):
    run, jobs = make_run(tmp_path / 'made', 'tirex_usgs_sd', frozen)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as t:
        for p in sorted(run.rglob('*')):
            if p.is_file():
                t.add(p, arcname=p.relative_to(run).as_posix())
    data = buf.getvalue()
    export = tmp_path / 'export'
    export.mkdir()
    (export / 'x.part00').write_bytes(data)
    (export / 'export_index.json').write_text(json.dumps(dict(run_id=run.name, archive_sha256=V.VD.sha_bytes(data), archive_bytes=len(data),
                                                              parts=[dict(name='x.part00', bytes=len(data), sha256=V.VD.sha_bytes(data))])))
    args = ['--session', 'tirex_usgs_sd', '--export', str(export), '--registered-utc', REGISTERED, '--dest', str(tmp_path / 'copies'),
            '--record', str(tmp_path / 'record.json')]
    V.main(args)
    rec = json.loads((tmp_path / 'record.json').read_text())
    assert rec['status'] == V.STATUS and rec['jobs'] == len(jobs) == 48 and rec['run_copy'] == str(tmp_path / 'copies' / run.name)
    assert rec['verifier_sha256'] == X.file_sha(Path(V.__file__)) and rec['archive_sha256'] == V.VD.sha_bytes(data)
    with pytest.raises(RuntimeError, match='Verification record exists'):
        V.main(args)
