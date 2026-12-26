"""Tests of scripts/verify_tpami_main_wiki_session_v01.py with a synthetic multi-part session export."""
import hashlib, io, json, sys, tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_main_wiki_v01 as M
import run_tpami_lr_pilot_v01b as X
import verify_tpami_main_wiki_session_v01 as V
import test_analyze_tpami_main_wiki_v01 as T

SESSION = 'moirai2_new'
frozen, W = T.frozen, T.W   # reuse the frozen-design and world fixtures


def sha(b):
    return hashlib.sha256(b).hexdigest()


def make_export(root, W, d, tamper=None):
    runs = T.write_sessions(root / 'runs', 'moirai2', W, d)
    run_id = 'tpami_main_wiki_moirai2_new_20261108T000000_000000Z'
    jobs = M.job_list(SESSION, d)
    frozen_files = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in V.BUNDLED_FROZEN}
    runner = hashlib.sha256((ROOT / 'scripts/run_tpami_main_wiki_v01.py').read_bytes()).hexdigest()
    manifest = dict(zip_name='pretraining_exposure_tpami_main_wiki_v01.zip', zip_sha256='ab' * 32, design_sha256=M.DESIGN_SHA,
                    files=dict(frozen_files, **{'scripts/run_tpami_main_wiki_v01.py': runner}))
    if tamper == 'bundle':
        manifest['files']['scripts/controlled_training_cuda_runtime.py'] = '0' * 64
    (root / 'manifest.json').write_text(json.dumps(manifest))
    (root / 'freeze.json').write_text(json.dumps(dict(design=dict(sha256=M.DESIGN_SHA), runner_sha256=runner, files=frozen_files)))
    evidence = {
        'run.json': dict(run_id=run_id, zip_name=manifest['zip_name'], zip_sha256=manifest['zip_sha256']),
        'gpu.json': dict(name=X.REQUIRED_GPU, driver='580.82.07', memory='40960 MiB', bound_for_all_jobs=True),
        'job_list.json': jobs if tamper != 'job_list' else jobs[:-1],
        'jobs_completed.json': dict(count=sum(j['kind'] != 'gate' for j in jobs), session=SESSION, nonfinite_jobs=[],
                                    finished_utc='2026-11-08T12:00:00+00:00'),
        'stages.json': [dict(stage=s, returncode=0, seconds=1.0) for s in ['gate_chronos2_two_updates'] + [j['id'] for j in jobs]],
        'chronos2_gate/result.json': dict(status='passed', actual_verified_optimizer_updates=2, base_all_state_unchanged=True,
                                          base_initial_state_sha256=X.CHRONOS['base_sha'], base_final_state_sha256=X.CHRONOS['base_sha'],
                                          clone_parameters_changed=True, clone_final_state_sha256='cd' * 32)}
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        def add(name, data):
            info = tarfile.TarInfo(name); info.size = len(data); tar.addfile(info, io.BytesIO(data))
        for name, value in evidence.items():
            add('evidence/' + name, json.dumps(value).encode())
        out_dir = runs['new'][1] / 'out'
        for p in sorted((out_dir / 'jobs').rglob('*')):
            if p.is_file():
                add('out/' + str(p.relative_to(out_dir)), p.read_bytes())
    data = buf.getvalue()
    export = root / 'export'; export.mkdir()
    parts, size = [], 400_000
    for k in range(0, len(data), size):
        name = f'part{len(parts):02d}'
        chunk = data[k:k + size]
        if tamper == 'part' and k == 0:
            chunk = chunk[:-1] + bytes([chunk[-1] ^ 1])
        (export / name).write_bytes(chunk)
        parts.append(dict(name=name, bytes=len(chunk), sha256=sha(data[k:k + size])))
    (export / 'export_index.json').write_text(json.dumps(dict(run_id=run_id, archive_sha256=sha(data), archive_bytes=len(data), parts=parts)))
    return export, root / 'manifest.json', root / 'freeze.json'


def test_session_export_verifies(frozen, W, tmp_path):
    export, manifest, freeze = make_export(tmp_path, W, frozen)
    saved = V.MANIFEST, V.FREEZE_RECORD; V.MANIFEST, V.FREEZE_RECORD = manifest, freeze
    try:
        V.main(['--session', SESSION, '--export', str(export), '--dest', str(tmp_path / 'copies'), '--record', str(tmp_path / 'rec.json')])
    finally:
        V.MANIFEST, V.FREEZE_RECORD = saved
    rec = json.loads((tmp_path / 'rec.json').read_text())
    assert rec['status'] == 'passed_session_export_verification' and rec['parts'] > 1 and rec['statuses'] == {'passed': 86}


@pytest.mark.parametrize('tamper,message', [('part', 'Export part differs'), ('job_list', 'Job list differs'),
                                            ('bundle', 'differ from the freeze record')])
def test_tampered_exports_are_refused(frozen, W, tmp_path, tamper, message):
    export, manifest, freeze = make_export(tmp_path, W, frozen, tamper=tamper)
    saved = V.MANIFEST, V.FREEZE_RECORD; V.MANIFEST, V.FREEZE_RECORD = manifest, freeze
    try:
        with pytest.raises(RuntimeError, match=message):
            V.main(['--session', SESSION, '--export', str(export), '--dest', str(tmp_path / 'copies'), '--record', str(tmp_path / 'rec.json')])
    finally:
        V.MANIFEST, V.FREEZE_RECORD = saved
