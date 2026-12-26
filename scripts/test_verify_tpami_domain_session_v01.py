"""Tests of scripts/verify_tpami_domain_session_v01.py with a synthetic multi-part export over a formal-marked copy of the
GHCN rehearsal worlds (no model, no predictions decoded), and of its test mode with a synthetic rehearsal export of the
rehearsal bundle (scripts/build_tpami_domain_colab_rehearsal_v01.py: unpinned rehearsal worlds, draft design, runner test
mode, rehearsal names). Run from the project root."""
import hashlib, io, json, shutil, sys, tarfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_domain_v01 as M
import run_tpami_lr_pilot_v01b as X
import verify_tpami_domain_session_v01 as V

REHEARSAL = ROOT / 'data/domains_rehearsal_v01/ghcn_2020_worlds'
REHEARSAL_REL = 'data/domains_rehearsal_v01/ghcn_2020_worlds'
pytestmark = pytest.mark.skipif(not (REHEARSAL / 'manifest.json').exists(), reason='GHCN rehearsal worlds not present')
SESSION = 'moirai2_ghcn_a'
sha = lambda b: hashlib.sha256(b).hexdigest()


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    worlds = tmp_path / 'worlds'
    shutil.copytree(REHEARSAL, worlds)
    man = json.loads((worlds / 'manifest.json').read_text())
    man['mode'] = 'formal'
    (worlds / 'manifest.json').write_text(json.dumps(man))
    d = json.loads(M.DESIGN.read_text())
    d['domains']['ghcn']['worlds'] = str(worlds)
    d['input_pins']['ghcn'] = dict(manifest_sha256=sha((worlds / 'manifest.json').read_bytes()),
                                   world_metadata_sha256={w: sha((worlds / w / 'world_metadata.json').read_bytes()) for w in M.world_names(man)})
    monkeypatch.setattr(M, 'design', lambda: d)
    monkeypatch.setattr(M, 'DESIGN_SHA', 'ee' * 32)
    return d


@pytest.fixture
def rehearsal(monkeypatch):
    """The verifier's test mode (TPAMI_PILOT_TEST=1) on the project's own design and rehearsal worlds."""
    monkeypatch.setattr(X, 'TEST_MODE', True)
    return json.loads(M.DESIGN.read_text())


def make_export(root, d, tamper=None, rehearsal=False, nonfinite=None, gpu=None):
    """A synthetic multi-part export of every job of the session, its bundle manifest and (formal) freeze record.
    rehearsal: the names, bundle manifest and job records of the rehearsal bundle (runner test mode, rehearsal worlds).
    nonfinite: a training job recorded as nonfinite (listed in the completion record unless tamper says otherwise).
    gpu: the GPU of the session (gpu.json) and of every job record; tamper 'job_gpu' puts one job on the other model."""
    gpu = gpu or M.ALLOWED_GPUS[0]
    run_id = f'tpami_domain_{"rehearsal_" if rehearsal else ""}{SESSION}_20261121T000000_000000Z'
    if tamper == 'formal_names':
        run_id = f'tpami_domain_{SESSION}_20261121T000000_000000Z'
    jobs = M.job_list(SESSION, d, REHEARSAL if rehearsal else None)
    frozen_files = {p: sha((ROOT / p).read_bytes()) for p in V.BUNDLED_FROZEN}
    runner = sha((ROOT / 'scripts/run_tpami_domain_v01.py').read_bytes())
    if rehearsal:
        worlds_sha, worlds_mode = sha((REHEARSAL / 'manifest.json').read_bytes()), 'rehearsal'
        files = dict(frozen_files, **{'scripts/run_tpami_domain_v01.py': runner, REHEARSAL_REL + '/manifest.json': worlds_sha,
                                      'protocol/tpami_domain_runs_design_v01.json': sha(M.DESIGN.read_bytes())})
        if tamper == 'local_runner':
            files['scripts/run_tpami_domain_v01.py'] = '0' * 64
        if tamper == 'design':
            files['protocol/tpami_domain_runs_design_v01.json'] = '0' * 64
        manifest = dict(zip_name='pretraining_exposure_tpami_domain_rehearsal_v01.zip', zip_sha256='ab' * 32, design_sha256=M.DESIGN_SHA,
                        files=files, sessions=[SESSION], rehearsal=dict(worlds=REHEARSAL_REL, worlds_manifest_sha256=worlds_sha))
    else:
        pins = d['input_pins']['ghcn']
        worlds_sha, worlds_mode = pins['manifest_sha256'], 'formal'
        manifest = dict(zip_name='pretraining_exposure_tpami_domain_v01.zip', zip_sha256='ab' * 32, design_sha256=M.DESIGN_SHA,
                        files=dict(frozen_files, **{'scripts/run_tpami_domain_v01.py': runner,
                                                    d['domains']['ghcn']['worlds'] + '/manifest.json': pins['manifest_sha256']}))
        (root / 'freeze.json').write_text(json.dumps(dict(design=dict(sha256=M.DESIGN_SHA), runner_sha256=runner, files=frozen_files)))
    (root / 'manifest.json').write_text(json.dumps(manifest))
    bad = nonfinite if nonfinite else None
    completed = dict(count=sum(j['kind'] != 'gate' for j in jobs), session=SESSION, finished_utc='2026-11-21T12:00:00+00:00',
                     nonfinite_jobs=[dict(job=bad, stage='loss', step=1, value='nan')] if bad and tamper != 'nonfinite_unlisted' else [])
    evidence = {
        'run.json': dict(run_id=run_id, zip_name=manifest['zip_name'], zip_sha256=manifest['zip_sha256']),
        'gpu.json': dict(name=gpu, driver='580.82.07', memory='40960 MiB', bound_for_all_jobs=True),
        'job_list.json': jobs if tamper != 'job_list' else jobs[:-1],
        'jobs_completed.json': completed,
        'stages.json': [dict(stage=s, returncode=0, seconds=1.0) for s in ['gate_chronos2_two_updates'] + [j['id'] for j in jobs]],
        'chronos2_gate/result.json': dict(status='passed', actual_verified_optimizer_updates=2, base_all_state_unchanged=True,
                                          base_initial_state_sha256=X.CHRONOS['base_sha'], base_final_state_sha256=X.CHRONOS['base_sha'],
                                          clone_parameters_changed=True, clone_final_state_sha256='cd' * 32)}
    buf = io.BytesIO()
    rng = np.random.default_rng(0)
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        def add(name, data):
            info = tarfile.TarInfo(name); info.size = len(data); tar.addfile(info, io.BytesIO(data))
        for name, value in evidence.items():
            add('evidence/' + name, json.dumps(value).encode())
        for j in jobs:
            rec = dict(job=j, session=SESSION, status='passed', design_sha256=M.DESIGN_SHA, worlds_manifest_sha256=worlds_sha,
                       worlds_mode=worlds_mode if tamper != 'worlds' else ('formal' if rehearsal else 'rehearsal'),
                       environment=dict(gpu=gpu))
            if j is jobs[5] and tamper == 'job_gpu':
                rec['environment'] = dict(gpu=next(g for g in M.ALLOWED_GPUS if g != gpu))
            if j is jobs[5] and tamper == 'no_environment':
                del rec['environment']
            if rehearsal:
                rec['test_mode'] = tamper != 'not_test_mode'
            if tamper == 'repeat' and 'repeat_of' in j:
                rec['job'] = dict(j, repeat_of=j['id'])
            if j['kind'] == 'gate':
                rec['gate_passed'] = True
            elif j['id'] == bad:
                rec.update(status='nonfinite', nonfinite=dict(stage='loss', step=1, value='nan'))
            else:
                b = io.BytesIO(); np.savez(b, median=rng.normal(size=(3, 64, 16)).astype(np.float32)); pred = b.getvalue()
                rec['predictions'] = dict(file_sha256=sha(pred))
                add(f"out/jobs/{j['id']}/predictions.npz", pred)
            add(f"out/jobs/{j['id']}/result.json", json.dumps(rec).encode())
    data = buf.getvalue()
    export = root / 'export'; export.mkdir()
    parts, size = [], 200_000
    for k in range(0, len(data), size):
        chunk = data[k:k + size]
        if tamper == 'part' and k == 0:
            chunk = chunk[:-1] + bytes([chunk[-1] ^ 1])
        name = (f'tpami_domain_rehearsal_{SESSION}_results.tar.xz.part{len(parts):02d}' if rehearsal and tamper != 'part_names'
                else f'part{len(parts):02d}')
        (export / name).write_bytes(chunk)
        parts.append(dict(name=name, bytes=len(chunk), sha256=sha(data[k:k + size])))
    (export / 'export_index.json').write_text(json.dumps(dict(run_id=run_id, archive_sha256=sha(data), archive_bytes=len(data), parts=parts)))
    return export, root / 'manifest.json', root / 'freeze.json'


def run_verifier(tmp_path, export, manifest, freeze, monkeypatch):
    monkeypatch.setattr(V, 'MANIFEST', manifest)
    monkeypatch.setattr(V, 'FREEZE_RECORD', freeze)
    monkeypatch.setattr(V, 'REHEARSAL_MANIFEST', manifest)
    V.main(['--session', SESSION, '--export', str(export), '--dest', str(tmp_path / 'copies'), '--record', str(tmp_path / 'rec.json')])
    return json.loads((tmp_path / 'rec.json').read_text())


def test_session_export_verifies(frozen, tmp_path, monkeypatch):
    rec = run_verifier(tmp_path, *make_export(tmp_path, frozen), monkeypatch)
    assert rec['status'] == 'passed_session_export_verification' and rec['parts'] > 1 and rec['statuses'] == {'passed': 86}
    assert rec['domain'] == 'ghcn' and rec['worlds_manifest_sha256'] == frozen['input_pins']['ghcn']['manifest_sha256']
    assert not list((tmp_path / 'copies').glob('*.tmp')) and 'test_mode' not in rec


@pytest.mark.parametrize('tamper,message', [('part', 'Export part differs'), ('job_list', 'Job list differs'), ('worlds', 'other worlds'),
                                            ('job_gpu', 'another GPU than the session'), ('no_environment', 'another GPU than the session')])
def test_tampered_exports_are_refused(frozen, tmp_path, monkeypatch, tamper, message):
    with pytest.raises(RuntimeError, match=message):
        run_verifier(tmp_path, *make_export(tmp_path, frozen, tamper), monkeypatch)


def test_rehearsal_export_verifies_in_the_test_mode(rehearsal, tmp_path, monkeypatch):
    """Test mode: the rehearsal export (unpinned rehearsal worlds, draft or frozen design, test-mode job records,
    rehearsal names) passes, with a status that is not that of a formal verification."""
    export, manifest, freeze = make_export(tmp_path, rehearsal, rehearsal=True)
    rec = run_verifier(tmp_path, export, manifest, freeze, monkeypatch)
    assert rec['status'] == V.TEST_STATUS != 'passed_session_export_verification' and rec['test_mode'] is True
    assert rec['statuses'] == {'passed': 86} and rec['jobs'] == 86 and rec['parts'] > 1 and rec['worlds'] == REHEARSAL_REL
    assert rec['worlds_manifest_sha256'] == sha((REHEARSAL / 'manifest.json').read_bytes()) and rec['design_sha256'] == M.DESIGN_SHA
    assert rec['run_id'].startswith('tpami_domain_rehearsal_' + SESSION + '_')


def test_rehearsal_nonfinite_handling(rehearsal, tmp_path, monkeypatch):
    job = 'train_moirai2_ghcn_world_03_Q'
    rec = run_verifier(tmp_path / 'a', *make_export(mk(tmp_path / 'a'), rehearsal, rehearsal=True, nonfinite=job), monkeypatch)
    assert rec['statuses'] == {'passed': 85, 'nonfinite': 1} and rec['nonfinite_jobs'] == [job]
    with pytest.raises(RuntimeError, match='Nonfinite list differs'):
        run_verifier(tmp_path / 'b', *make_export(mk(tmp_path / 'b'), rehearsal, 'nonfinite_unlisted', rehearsal=True, nonfinite=job), monkeypatch)


def mk(p):
    p.mkdir(parents=True)
    return p


@pytest.mark.parametrize('tamper,message', [('part', 'Export part differs'), ('job_list', 'Job list differs'),
                                            ('worlds', 'other worlds'), ('repeat', 'Job record differs: repeat_'),
                                            ('not_test_mode', 'not from the runner test mode'), ('formal_names', 'Run identity differs'),
                                            ('part_names', 'not named rehearsal'), ('local_runner', 'differ from the local copy'),
                                            ('design', 'another design'), ('job_gpu', 'another GPU than the session')])
def test_tampered_rehearsal_exports_are_refused(rehearsal, tmp_path, monkeypatch, tamper, message):
    with pytest.raises(RuntimeError, match=message):
        run_verifier(tmp_path, *make_export(tmp_path, rehearsal, tamper, rehearsal=True), monkeypatch)


def test_the_modes_do_not_accept_each_other(frozen, tmp_path, monkeypatch):
    """Without the test mode the rehearsal export is refused (formal path); in the test mode a formal export is refused."""
    export, manifest, freeze = make_export(mk(tmp_path / 'r'), frozen, rehearsal=False)
    monkeypatch.setattr(X, 'TEST_MODE', True)
    rehearsal_export = make_export(mk(tmp_path / 'h'), json.loads(M.DESIGN.read_text()), rehearsal=True)
    with pytest.raises(RuntimeError, match='Not the rehearsal bundle|not named rehearsal'):
        run_verifier(mk(tmp_path / 'v1'), export, manifest, freeze, monkeypatch)
    monkeypatch.setattr(X, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='Run identity differs|Session ran another bundle'):
        run_verifier(mk(tmp_path / 'v2'), *rehearsal_export, monkeypatch)
    assert V.verify.__code__.co_names.count('verify_rehearsal') == 1     # the test mode is a separate function


@pytest.mark.parametrize('gpu', ['NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB'])
def test_both_models_of_the_gpu_amendment_verify(frozen, rehearsal_design, tmp_path, monkeypatch, gpu):
    """protocol/tpami_domains_gpu_amendment_v01.json: a session on either model verifies, and the record names the model."""
    assert tuple(M.ALLOWED_GPUS) == ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')
    rec = run_verifier(mk(tmp_path / 'f'), *make_export(mk(tmp_path / 'fx'), frozen, gpu=gpu), monkeypatch)
    assert rec['status'] == 'passed_session_export_verification' and rec['gpu'] == gpu
    monkeypatch.setattr(X, 'TEST_MODE', True)
    rec = run_verifier(mk(tmp_path / 'r'), *make_export(mk(tmp_path / 'rx'), rehearsal_design, rehearsal=True, gpu=gpu), monkeypatch)
    assert rec['status'] == V.TEST_STATUS and rec['gpu'] == gpu


@pytest.mark.parametrize('gpu', ['Tesla T4', 'NVIDIA L4', 'NVIDIA A100-PCIE-40GB'])
def test_other_gpu_models_are_refused(frozen, rehearsal_design, tmp_path, monkeypatch, gpu):
    with pytest.raises(RuntimeError, match='GPU differs'):
        run_verifier(mk(tmp_path / 'f'), *make_export(mk(tmp_path / 'fx'), frozen, gpu=gpu), monkeypatch)
    monkeypatch.setattr(X, 'TEST_MODE', True)
    with pytest.raises(RuntimeError, match='GPU differs'):
        run_verifier(mk(tmp_path / 'r'), *make_export(mk(tmp_path / 'rx'), rehearsal_design, rehearsal=True, gpu=gpu), monkeypatch)


@pytest.fixture
def rehearsal_design():
    """The project's own design, for an export of the rehearsal bundle (the test mode is switched on in the test)."""
    return json.loads(M.DESIGN.read_text())
