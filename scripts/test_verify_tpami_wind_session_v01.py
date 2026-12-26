"""Tests of scripts/verify_tpami_wind_session_v01.py with a synthetic multi-part export over a formal-marked copy of the
2025 wind rehearsal worlds (no model, no predictions decoded). Run from the project root."""
import hashlib, inspect, io, json, shutil, sys, tarfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_wind_v01 as M
import run_tpami_lr_pilot_v01b as X
import verify_tpami_domain_session_v01 as SV     # the station verifier, from which the checks are copied
import verify_tpami_wind_session_v01 as V

REHEARSAL = ROOT / 'data/domains_rehearsal_v01/wind_2025/worlds'
pytestmark = pytest.mark.skipif(not (REHEARSAL / 'manifest.json').exists(), reason='no wind rehearsal worlds present')
SESSION = 'moirai2_wind_a'
sha = lambda b: hashlib.sha256(b).hexdigest()


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    worlds = tmp_path / 'worlds'
    shutil.copytree(REHEARSAL, worlds)
    man = json.loads((worlds / 'manifest.json').read_text())
    man['mode'] = 'formal'
    (worlds / 'manifest.json').write_text(json.dumps(man))
    d = json.loads(M.DESIGN.read_text())
    d['domains']['wind']['worlds'] = str(worlds)
    d['input_pins']['wind'] = dict(manifest_sha256=sha((worlds / 'manifest.json').read_bytes()),
                                   world_metadata_sha256={w: sha((worlds / w / 'world_metadata.json').read_bytes()) for w in M.world_names(man)})
    monkeypatch.setattr(M, 'design', lambda: d)
    monkeypatch.setattr(M, 'DESIGN_SHA', 'ee' * 32)
    monkeypatch.setattr(X, 'TEST_MODE', False)
    return d


def mk(p):
    p.mkdir(parents=True)
    return p


def make_export(root, d, tamper=None, nonfinite=None, gpu=None, session=SESSION):
    """A synthetic multi-part export of every job of the session, its bundle manifest and freeze record.
    nonfinite: a training job recorded as nonfinite (listed in the completion record unless tamper says otherwise).
    gpu: the GPU of the session (gpu.json) and of every job record; tamper 'job_gpu' puts one job on the other model."""
    gpu = gpu or M.ALLOWED_GPUS[0]
    prefix = 'tpami_domain_' if tamper == 'station_names' else 'tpami_wind_'
    run_id = f'{prefix}{session}_20261128T000000_000000Z'
    jobs = M.job_list(session, d)
    frozen_files = {p: sha((ROOT / p).read_bytes()) for p in V.BUNDLED_FROZEN}
    runner = sha((ROOT / 'scripts/run_tpami_wind_v01.py').read_bytes())
    pins = d['input_pins']['wind']
    manifest = dict(zip_name='pretraining_exposure_tpami_wind_v01.zip', zip_sha256='ab' * 32, design_sha256=M.DESIGN_SHA,
                    files=dict(frozen_files, **{'scripts/run_tpami_wind_v01.py': runner if tamper != 'bundled_runner' else '0' * 64,
                                                d['domains']['wind']['worlds'] + '/manifest.json':
                                                    pins['manifest_sha256'] if tamper != 'bundled_worlds' else '0' * 64}))
    (root / 'freeze.json').write_text(json.dumps(dict(design=dict(sha256=M.DESIGN_SHA if tamper != 'freeze_design' else '0' * 64),
                                                      runner_sha256=runner, files=frozen_files)))
    (root / 'manifest.json').write_text(json.dumps(manifest))
    bad = nonfinite if nonfinite else None
    completed = dict(count=sum(j['kind'] != 'gate' for j in jobs), session=session, finished_utc='2026-11-28T12:00:00+00:00',
                     nonfinite_jobs=[dict(job=bad, stage='loss', step=1, value='nan')] if bad and tamper != 'nonfinite_unlisted' else [])
    stage_names = ['gate_chronos2_two_updates'] + [j['id'] for j in jobs]
    evidence = {
        'run.json': dict(run_id=run_id, zip_name=manifest['zip_name'], zip_sha256=manifest['zip_sha256'] if tamper != 'other_bundle' else 'ba' * 32),
        'gpu.json': dict(name=gpu, driver='580.82.07', memory='40960 MiB', bound_for_all_jobs=tamper != 'gpu_not_bound'),
        'job_list.json': jobs if tamper != 'job_list' else jobs[:-1],
        'jobs_completed.json': completed,
        'stages.json': [dict(stage=s, returncode=int(tamper == 'stage_failed' and s == stage_names[3]), seconds=1.0)
                        for s in (stage_names if tamper != 'no_chronos_gate' else stage_names[1:])],
        'chronos2_gate/result.json': dict(status='passed', actual_verified_optimizer_updates=2 if tamper != 'gate_updates' else 1,
                                          base_all_state_unchanged=True, base_initial_state_sha256=X.CHRONOS['base_sha'],
                                          base_final_state_sha256=X.CHRONOS['base_sha'], clone_parameters_changed=True,
                                          clone_final_state_sha256='cd' * 32)}
    buf = io.BytesIO()
    rng = np.random.default_rng(0)
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        def add(name, data):
            info = tarfile.TarInfo(name); info.size = len(data); tar.addfile(info, io.BytesIO(data))
        for name, value in evidence.items():
            add('evidence/' + name, json.dumps(value).encode())
        if tamper == 'member':
            add('scripts/extra.py', b'x = 1\n')
        for j in jobs:
            rec = dict(job=j, session=session, status='passed', design_sha256=M.DESIGN_SHA, worlds_manifest_sha256=pins['manifest_sha256'],
                       worlds_mode='formal' if tamper != 'worlds' else 'rehearsal', environment=dict(gpu=gpu))
            if j is jobs[5] and tamper == 'job_gpu':
                rec['environment'] = dict(gpu=next(g for g in M.ALLOWED_GPUS if g != gpu))
            if j is jobs[5] and tamper == 'no_environment':
                del rec['environment']
            if j is jobs[5] and tamper == 'job_design':
                rec['design_sha256'] = '0' * 64
            if j is jobs[5] and tamper == 'job_failed':
                rec['status'] = 'failed'
            if tamper == 'repeat' and 'repeat_of' in j:
                rec['job'] = dict(j, repeat_of=j['id'])
            if j['kind'] == 'gate':
                rec['gate_passed'] = tamper != 'adapter_gate'
            elif j['id'] == bad:
                rec.update(status='nonfinite', nonfinite=dict(stage='loss', step=1, value='nan'))
            else:
                b = io.BytesIO(); np.savez(b, median=rng.normal(size=(3, 64, 16)).astype(np.float32)); pred = b.getvalue()
                rec['predictions'] = dict(file_sha256=sha(pred) if not (j is jobs[7] and tamper == 'prediction') else '0' * 64)
                add(f"out/jobs/{j['id']}/predictions.npz", pred)
            add(f"out/jobs/{j['id']}/result.json", json.dumps(rec).encode())
    data = buf.getvalue()
    export = root / 'export'; export.mkdir()
    parts, size = [], 200_000
    for k in range(0, len(data), size):
        chunk = data[k:k + size]
        if tamper == 'part' and k == 0:
            chunk = chunk[:-1] + bytes([chunk[-1] ^ 1])
        name = f'tpami_wind_{session}_results.tar.xz.part{len(parts):02d}'
        (export / name).write_bytes(chunk)
        parts.append(dict(name=name, bytes=len(chunk), sha256=sha(data[k:k + size])))
    (export / 'export_index.json').write_text(json.dumps(dict(run_id=run_id, archive_sha256=sha(data), archive_bytes=len(data), parts=parts)))
    return export, root / 'manifest.json', root / 'freeze.json'


def run_verifier(tmp_path, export, manifest, freeze, monkeypatch, session=SESSION):
    monkeypatch.setattr(V, 'MANIFEST', manifest)
    monkeypatch.setattr(V, 'FREEZE_RECORD', freeze)
    V.main(['--session', session, '--export', str(export), '--dest', str(tmp_path / 'copies'), '--record', str(tmp_path / 'rec.json')])
    return json.loads((tmp_path / 'rec.json').read_text())


def test_the_checks_are_those_of_the_station_verifier():
    """reassemble and extract are copies; verify is the station's formal path with the wind names and without a test mode."""
    for name in ('require', 'sha_bytes', 'reassemble', 'extract'):
        assert inspect.getsource(getattr(V, name)) == inspect.getsource(getattr(SV, name)), name
    station = inspect.getsource(SV.verify)
    for old, new in (("    if X.TEST_MODE:\n        return verify_rehearsal(session, run)\n", "    require(not X.TEST_MODE, 'The wind verifier has no test mode')\n"),
                     ("'Domain-run design is not frozen'", "'Wind-run design is not frozen'"),
                     ("startswith('tpami_domain_' + session + '_')", "startswith('tpami_wind_' + session + '_')"),
                     ("manifest['files']['scripts/run_tpami_domain_v01.py']", "manifest['files']['scripts/run_tpami_wind_v01.py']")):
        assert station.count(old) == 1
        station = station.replace(old, new)
    assert inspect.getsource(V.verify) == station
    assert V.BUNDLED_FROZEN == SV.BUNDLED_FROZEN and V.M is M and not hasattr(V, 'verify_rehearsal')
    assert V.MANIFEST.name == 'tpami_wind_bundle_manifest_v01.json' and V.FREEZE_RECORD.name == 'wind_runs_freeze_record_v01.json'


def test_session_export_verifies(frozen, tmp_path, monkeypatch):
    rec = run_verifier(tmp_path, *make_export(tmp_path, frozen), monkeypatch)
    assert rec['status'] == 'passed_session_export_verification' and rec['parts'] > 1 and rec['statuses'] == {'passed': 74} and rec['jobs'] == 74
    assert rec['domain'] == 'wind' and rec['worlds_manifest_sha256'] == frozen['input_pins']['wind']['manifest_sha256']
    assert rec['label'] == 'non-blind supplementary domain' and rec['run_id'].startswith('tpami_wind_moirai2_wind_a_')
    assert rec['stages'] == 75 and rec['design_sha256'] == 'ee' * 32 and rec['verifier_sha256'] == sha(Path(V.__file__).read_bytes())
    assert not list((tmp_path / 'copies').glob('*.tmp')) and 'test_mode' not in rec
    assert (tmp_path / 'copies' / rec['run_id'] / 'out/jobs/gate_moirai2/result.json').exists()


def test_chronos2_session_has_no_adapter_gate(frozen, tmp_path, monkeypatch):
    rec = run_verifier(tmp_path, *make_export(tmp_path, frozen, session='chronos2_wind_a'), monkeypatch, session='chronos2_wind_a')
    assert rec['statuses'] == {'passed': 73} and rec['stages'] == 74


@pytest.mark.parametrize('tamper,message', [
    ('part', 'Export part differs'), ('member', 'Unexpected archive member'), ('station_names', 'Run identity differs'),
    ('other_bundle', 'Session ran another bundle'), ('freeze_design', 'Bundle built from another design'),
    ('bundled_runner', 'differ from the freeze record'), ('bundled_worlds', 'Bundle holds other worlds'), ('gpu_not_bound', 'GPU differs'),
    ('job_list', 'Job list differs'), ('stage_failed', 'A supervised stage failed'), ('no_chronos_gate', 'Stages missing'),
    ('gate_updates', 'two-update gate differs'), ('job_design', 'Job record differs'), ('repeat', 'Job record differs: repeat_'),
    ('worlds', 'other worlds'), ('job_gpu', 'another GPU than the session'), ('no_environment', 'another GPU than the session'),
    ('job_failed', 'status failed'), ('adapter_gate', 'Adapter gate failed'), ('prediction', 'Prediction file differs')])
def test_tampered_exports_are_refused(frozen, tmp_path, monkeypatch, tamper, message):
    with pytest.raises(RuntimeError, match=message):
        run_verifier(tmp_path, *make_export(tmp_path, frozen, tamper), monkeypatch)
    assert not (tmp_path / 'rec.json').exists()


def test_nonfinite_handling(frozen, tmp_path, monkeypatch):
    job = 'train_moirai2_wind_world_03_Q'
    rec = run_verifier(tmp_path / 'a', *make_export(mk(tmp_path / 'a'), frozen, nonfinite=job), monkeypatch)
    assert rec['statuses'] == {'passed': 73, 'nonfinite': 1} and rec['nonfinite_jobs'] == [job]
    with pytest.raises(RuntimeError, match='Nonfinite list differs'):
        run_verifier(tmp_path / 'b', *make_export(mk(tmp_path / 'b'), frozen, 'nonfinite_unlisted', nonfinite=job), monkeypatch)
    job = 'train_chronos2_wind_world_03_Q'             # a nonfinite Chronos-2 job is a failure
    with pytest.raises(RuntimeError, match='status nonfinite'):
        run_verifier(tmp_path / 'c', *make_export(mk(tmp_path / 'c'), frozen, nonfinite=job, session='chronos2_wind_a'), monkeypatch,
                     session='chronos2_wind_a')


def test_there_is_no_test_mode(frozen, tmp_path, monkeypatch):
    export, manifest, freeze = make_export(tmp_path, frozen)
    monkeypatch.setattr(X, 'TEST_MODE', True)
    with pytest.raises(RuntimeError, match='no test mode'):
        run_verifier(tmp_path, export, manifest, freeze, monkeypatch)
    assert not (tmp_path / 'copies').exists() and not (tmp_path / 'rec.json').exists()
    with pytest.raises(RuntimeError, match='no test mode'):
        V.verify(SESSION, tmp_path)


def test_unfrozen_or_unpinned_design_is_refused(frozen, tmp_path, monkeypatch):
    export, manifest, freeze = make_export(tmp_path, frozen)
    monkeypatch.setattr(M, 'DESIGN_SHA', None)
    with pytest.raises(RuntimeError, match='not frozen'):
        run_verifier(mk(tmp_path / 'a'), export, manifest, freeze, monkeypatch)
    monkeypatch.setattr(M, 'DESIGN_SHA', 'ee' * 32)
    frozen['input_pins']['wind'] = None
    with pytest.raises(RuntimeError, match='not pinned'):
        run_verifier(mk(tmp_path / 'b'), export, manifest, freeze, monkeypatch)


def test_an_existing_record_or_copy_is_not_overwritten(frozen, tmp_path, monkeypatch):
    export, manifest, freeze = make_export(tmp_path, frozen)
    rec = run_verifier(tmp_path, export, manifest, freeze, monkeypatch)
    with pytest.raises(RuntimeError, match='Verification record exists'):
        run_verifier(tmp_path, export, manifest, freeze, monkeypatch)
    (tmp_path / 'rec.json').rename(tmp_path / 'rec_first.json')
    with pytest.raises(RuntimeError, match='Destination exists'):
        run_verifier(tmp_path, export, manifest, freeze, monkeypatch)
    assert rec['run_copy'].endswith(rec['run_id'])


@pytest.mark.parametrize('gpu', ['NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB'])
def test_both_models_of_the_gpu_amendment_verify(frozen, tmp_path, monkeypatch, gpu):
    assert tuple(M.ALLOWED_GPUS) == ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
    rec = run_verifier(tmp_path, *make_export(tmp_path, frozen, gpu=gpu), monkeypatch)
    assert rec['status'] == 'passed_session_export_verification' and rec['gpu'] == gpu


@pytest.mark.parametrize('gpu', ['Tesla T4', 'NVIDIA L4', 'NVIDIA A100-PCIE-40GB'])
def test_other_gpu_models_are_refused(frozen, tmp_path, monkeypatch, gpu):
    with pytest.raises(RuntimeError, match='GPU differs'):
        run_verifier(tmp_path, *make_export(tmp_path, frozen, gpu=gpu), monkeypatch)
