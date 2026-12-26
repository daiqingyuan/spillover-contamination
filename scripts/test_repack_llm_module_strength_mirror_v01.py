# E4 copy of scripts/test_repack_llm_module_formal_mirror_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/test_repack_llm_module_formal_mirror_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Tests of scripts/repack_llm_module_strength_mirror_v01.py on a synthetic run folder; the repacked export is read by unpack() of the pilot verifier."""
import hashlib, io, json, os, zipfile

os.environ['LLM_PILOT_TEST'] = '1'

import pytest

import repack_llm_module_strength_mirror_v01 as K
import verify_llm_module_pilot_session_v01 as V

RUN = 'llm_strength_eurollm_17b_train_a_r1_v01_20261122T030000_123456Z'


def run_files(completed=False, big=False):
    files = {'evidence/run.json': json.dumps(dict(run_id=RUN, zip_sha256='a' * 64)).encode(), 'evidence/gpu.json': json.dumps(dict(name='NVIDIA A100-SXM4-40GB')).encode(),
             'evidence/logs/gate.log': b'gate ok\n', 'evidence/job_list.json': b'{}'}
    for k in range(3):
        files[f'out/jobs/job_{k}/result.json'] = json.dumps(dict(status='passed', k=k)).encode()
        files[f'out/jobs/job_{k}/evaluation.npz'] = (os.urandom(2_500_000) if big else bytes([k]) * 1000)
    if completed:
        files['evidence/jobs_completed.json'] = json.dumps(dict(count=3, ended='all jobs')).encode()
    return files


def make_zip(path, files, receipt=None, extra=None, top=RUN, science=True):
    receipt = receipt if receipt is not None else dict(files={n: hashlib.sha256(b).hexdigest() for n, b in files.items()}, updated_utc='2026-11-22T03:40:00+00:00')
    members = dict(files, **{'MIRROR_RECEIPT.json': json.dumps(receipt).encode()}, **(extra or {}))
    if science:
        members['SCIENCE_STARTED'] = (RUN + '\n').encode()
    with zipfile.ZipFile(path, 'w') as z:
        for n, b in members.items():
            z.writestr(f'{top}/{n}', b)
    return path


def test_an_interrupted_run_is_repacked_as_the_export_cell_packs(tmp_path):
    files = run_files(big=True)
    index = K.repack(make_zip(tmp_path / 'run.zip', files), tmp_path / 'export', tmp_path / 'keep')
    assert index['run_id'] == RUN and index['mirrored_files'] == len(files) == 10 and index['gpu'] == 'NVIDIA A100-SXM4-40GB' and len(index['parts']) >= 2
    assert [p['name'] for p in index['parts']] == [f'llm_strength_eurollm_17b_train_a_r1_results.tar.xz.part{k:02d}' for k in range(len(index['parts']))]
    r = index['repacked']
    assert r['jobs_completed_recorded'] is False and r['job_folders'] == 3 and r['files_checked_against_receipt'] == 10 and r['zip_sha256'] == hashlib.sha256((tmp_path / 'run.zip').read_bytes()).hexdigest()
    assert json.loads((tmp_path / 'keep/MIRROR_RECEIPT.json').read_text())['files'].keys() == files.keys() and json.loads((tmp_path / 'export/export_index.json').read_text()) == index
    folder, read = V.unpack(tmp_path / 'export', tmp_path / 'copies')                          # the export is read by the verifier's unpack
    assert folder.name == RUN and read == index and {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob('*') if p.is_file()} == files
    with pytest.raises(RuntimeError, match='The output folder or a kept receipt exists'):
        K.repack(tmp_path / 'run.zip', tmp_path / 'export', tmp_path / 'keep2')
    done = K.repack(make_zip(tmp_path / 'done.zip', run_files(completed=True)), tmp_path / 'export_done', tmp_path / 'keep_done')
    assert done['repacked']['jobs_completed_recorded'] is True and len(done['parts']) == 1


def test_refusals(tmp_path):
    files = run_files()
    good = dict(files={n: hashlib.sha256(b).hexdigest() for n, b in files.items()}, updated_utc='t')
    cases = {
        'changed file': (dict(files=dict(files, **{'out/jobs/job_1/result.json': b'{}'}), receipt=good), 'Files differ from the mirror receipt: out/jobs/job_1/result.json'),
        'file not in receipt': (dict(files=dict(files, **{'out/jobs/job_3/result.json': b'{}'}), receipt=good), 'are not the files of the mirror receipt'),
        'file missing': (dict(files={n: b for n, b in files.items() if n != 'evidence/logs/gate.log'}, receipt=good), 'are not the files of the mirror receipt'),
        'export present': (dict(files=files, extra={'export/export_index.json': b'{}'}), 'holds an export'),
        'other file': (dict(files=files, extra={'notes.txt': b'x'}), 'Unexpected files in the run folder: notes.txt'),
        'not started': (dict(files=files, science=False), 'did not start its jobs'),
        'other run': (dict(files=dict(files, **{'evidence/run.json': json.dumps(dict(run_id=RUN[:-2] + '9Z')).encode()})), 'names another run'),
        'other folder': (dict(files=files, top='llm_pilot_x_v01_20261112T000000_000000Z'), 'not a run of the formal language-model module'),
    }
    for name, (kw, message) in cases.items():
        z = make_zip(tmp_path / (name.replace(' ', '_') + '.zip'), **kw)
        with pytest.raises(RuntimeError, match=message):
            K.repack(z, tmp_path / ('out_' + name.replace(' ', '_')), tmp_path / ('keep_' + name.replace(' ', '_')))
        assert not (tmp_path / ('out_' + name.replace(' ', '_'))).exists()
    with zipfile.ZipFile(tmp_path / 'two.zip', 'w') as z:
        z.writestr('a/x', b'1'); z.writestr('b/y', b'2')
    with pytest.raises(RuntimeError, match='does not hold one run folder'):
        K.repack(tmp_path / 'two.zip', tmp_path / 'out_two', tmp_path / 'keep_two')
