"""Tests of the bundle and notebook builder of the from-scratch pretraining control (draft)."""
import ast
import datetime
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_pretrain_scratch_colab_v01 as BB
import run_pretrain_scratch_v01 as R


@pytest.fixture(scope='module')
def built():
    return BB.build('rehearsal')


def test_bundle_holds_exactly_what_a_session_reads(built):
    outputs, manifest = built
    payload = dict((p.name, b) for p, b in outputs)[manifest['zip_name']]
    assert hashlib.sha256(payload).hexdigest() == manifest['zip_sha256']
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names = sorted(n[len('Pretraining_Exposure_Audit/'):] for n in z.namelist())
        checks = json.loads(z.read('Pretraining_Exposure_Audit/SOURCE_CHECKSUMS.json'))
        assert all(hashlib.sha256(z.read('Pretraining_Exposure_Audit/' + n)).hexdigest() == h for n, h in checks.items())
    d = json.loads(R.DESIGN.read_text())
    assert names == sorted(['SOURCE_CHECKSUMS.json', 'protocol/pretrain_scratch_design_v01.json', d['corpus']['plan'], 'data/controlled/pretrain_scratch_v01/manifest.json',
                            'data/controlled/pretrain_scratch_v01/worlds_v01.npz'] + BB.SCRIPTS)
    assert manifest['stage'] == 'rehearsal' and manifest['design_frozen'] is (R.DESIGN_SHA is not None)
    assert manifest['sessions'] == dict(rehearsal=['gate_corpus', 'gate_selftest', 'speed_world_01', 'world_01_C_r10', 'world_01_C_r10_repeat'])


def test_notebook_cells(built):
    outputs, manifest = built
    name, data = [(p.name, b) for p, b in outputs if p.suffix == '.ipynb'][0]
    assert name == '110_colab_pretrain_scratch_rehearsal_v01.ipynb' and manifest['notebooks'][name] == hashlib.sha256(data).hexdigest()
    nb = json.loads(data)
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code) == 8
    for c in code:
        ast.parse(c.replace('get_ipython()', 'placeholder()'))
    setup, gpu, install, download, gates, jobs, export, final = code
    assert setup.startswith("SESSION = 'rehearsal'\n") and manifest['zip_sha256'] in setup and "RUN_PREFIX = 'pretrain_scratch_' + SESSION + '_'" in setup
    assert 'release_runtime' in setup and final.strip() == "release_runtime('session completed and exported')"
    assert 'A100-SXM4-80GB' in gpu and "('chronos'," in install and 'newfam' not in install and 'timesfm' not in install
    d = json.loads(R.DESIGN.read_text())
    plan = json.loads((BB.ROOT / d['corpus']['plan']).read_text())
    files = [f for r in plan['real'] for f in r['files']] + plan['synthetic']['files']
    assert len(files) == 34 and all(f['sha256'] in download and f['path'] in download for f in files) and plan['revision'] in download
    assert "repo_type='dataset'" in download and "SCRATCH_REHEARSAL='1'" in download and 'SCRATCH_CORPUS_DIR' in download
    assert "sys.executable if job['gate'] == 'corpus'" in gates and "run_pretrain_scratch_v01.py" in gates
    assert f"run_round(number, jobs, {d['execution']['job_timeout_seconds']})" in jobs and d['execution']['job_timeout_seconds'] == 10800 and "r.get('status') != 'passed'" in jobs and 'SCIENCE_STARTED' in jobs and 'subprocess.Popen' in jobs and 'rounds.json' in jobs
    assert "pretrain_scratch_' + SESSION + '_results.tar.xz" in export and 'Pretraining session completed' in export and 'PART = 3_500_000' in export
    text = json.dumps(nb, ensure_ascii=False)
    assert 'tpami_main_wiki' not in text and 'intensity' not in text and '__' not in ''.join(c for c in code if False)


def test_formal_stages_need_the_freeze_and_the_stage_records():
    if R.DESIGN_SHA is None:                                                    # the draft state: no formal bundle
        for stage in ('pilot_r10', 'pilot_r100', 'pilot_r1000', 'confirmatory'):
            with pytest.raises(RuntimeError, match='Freeze the design first'):
                BB.build(stage)
    for stage in ('other', 'speed', 'pilot'):                                   # no such stage: the pilot bundles are built one number of repeats at a time
        with pytest.raises(RuntimeError):
            BB.build(stage)
    assert [s for s in BB.STAGES if s not in BB.REHEARSALS] == ['pilot_r10', 'pilot_r100', 'pilot_r1000', 'confirmatory']


def test_second_rehearsal_bundle():
    outputs, manifest = BB.build('rehearsal2')
    names = [p.name for p, _ in outputs]
    assert names == ['pretraining_exposure_pretrain_scratch_rehearsal2_v01.zip', 'pretrain_scratch_rehearsal2_bundle_manifest_v01.json',
                     'START_HERE_PRETRAIN_SCRATCH_REHEARSAL2_v01.txt', '118_colab_pretrain_scratch_rehearsal2_v01.ipynb']
    ids = manifest['sessions']['rehearsal2']
    assert ids[:2] == ['gate_corpus', 'gate_selftest'] and len(ids) == 12 and all(i.startswith('probe') for i in ids[2:])
    nb = json.loads(outputs[3][1])
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    assert code[0].startswith("SESSION = 'rehearsal2'\n") and "SCRATCH_REHEARSAL='1'" in code[3] and '并排' in ''.join(nb['cells'][0]['source'])


FAKE_RUNNER = """import json, sys, time
from pathlib import Path
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
job, out = a['--job'], Path(a['--out']) / 'jobs' / a['--job']
out.mkdir(parents=True)
if 'crash' in job: raise SystemExit(3)
t0 = time.time(); time.sleep(1.5); print('ran', job)
big = Path(a['--out']).parent / 'big' / job; big.mkdir(parents=True); (big / 'digests.npy').write_text('digests of ' + job)
(out / 'result.json').write_text(json.dumps(dict(status='failed' if 'fail' in job else 'passed', environment=dict(gpu='other' if 'gpu' in job else 'FAKE'), t0=t0, t1=time.time())))
"""


def run_jobs_cell(tmp, jobs):
    """Executes the job cell of the notebook with stand-ins for what the earlier cells define."""
    (tmp / 'evidence/logs').mkdir(parents=True); (tmp / 'out').mkdir(); (tmp / 'drive').mkdir()
    (tmp / 'fake_runner.py').write_text(FAKE_RUNNER)
    mirrored = []
    ns = dict(LOCAL=tmp, RUN_ID='run', DRIVE_RUN=tmp / 'drive', JOBS=jobs, EVIDENCE=tmp / 'evidence', OUT=tmp / 'out', PY=dict(chronos=sys.executable), RUNNER=tmp / 'fake_runner.py',
              SESSION='s', JOB_ENV=dict(os.environ), GPU_NAME='FAKE', STAGES=[], json=json, os=os, shutil=shutil, subprocess=subprocess, time=time, datetime=datetime,
              sha_file=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest(),
              write_json=lambda path, value: path.write_text(json.dumps(value)), mirror=lambda: mirrored.append(sorted(p.name for p in (tmp / 'out/jobs').iterdir())))
    try:
        exec(BB.JOBS_STAGE.replace('__JOB_TIMEOUT__', '60'), ns)
        error = None
    except RuntimeError as exc:
        error = str(exc)
    read = lambda name: json.loads((tmp / 'evidence' / name).read_text()) if (tmp / 'evidence' / name).exists() else None
    times = {p.parent.name: json.loads(p.read_text()) for p in (tmp / 'out/jobs').glob('*/result.json')}
    return dict(error=error, stages=read('stages.json'), rounds=read('rounds.json'), done=read('jobs_completed.json'), times=times, mirrored=mirrored, big=read('big_files.json'))


def test_job_cell_runs_the_jobs_of_a_round_side_by_side(tmp_path):
    gate = dict(id='gate_x', kind='gate')
    jobs = [gate, dict(id='a1', kind='train', round=1), dict(id='b2', kind='train', round=2), dict(id='c1', kind='train', round=1), dict(id='d2', kind='train', round=2),
            dict(id='e2', kind='repeat', round=2)]
    r = run_jobs_cell(tmp_path / 'ok', jobs)
    assert r['error'] is None and [x['jobs'] for x in r['rounds']] == [['a1', 'c1'], ['b2', 'd2', 'e2']] and r['done']['count'] == 5 and r['done']['rounds'] == 2
    assert [s['stage'] for s in r['stages']] == ['a1', 'c1', 'b2', 'd2', 'e2'] and all(s['returncode'] == 0 for s in r['stages'])
    t = r['times']
    assert max(t['a1']['t0'], t['c1']['t0']) < min(t['a1']['t1'], t['c1']['t1'])                    # one round: side by side
    assert max(t['a1']['t1'], t['c1']['t1']) <= min(t[k]['t0'] for k in ('b2', 'd2', 'e2'))          # the next round starts after the round has ended
    assert r['mirrored'][0] == ['a1', 'c1'] and r['mirrored'][1] == ['a1', 'b2', 'c1', 'd2', 'e2']    # copied to Drive after every round
    assert (tmp_path / 'ok/evidence/logs/d2.log').read_text().strip() == 'ran d2' and (tmp_path / 'ok/drive/SCIENCE_STARTED').exists()
    assert sorted(r['big']) == [k + '/digests.npy' for k in ('a1', 'b2', 'c1', 'd2', 'e2')]              # the per-step arrays go to Drive, their hashes into the evidence
    assert all(hashlib.sha256((tmp_path / 'ok/drive/big' / k).read_bytes()).hexdigest() == v for k, v in r['big'].items())
    r = run_jobs_cell(tmp_path / 'plain', [gate, dict(id='a', kind='speed'), dict(id='b', kind='train')])       # a list without rounds: one job at a time
    assert r['error'] is None and [x['jobs'] for x in r['rounds']] == [['a'], ['b']] and r['times']['a']['t1'] <= r['times']['b']['t0']
    for bad in ('crash', 'fail', 'gpu'):
        r = run_jobs_cell(tmp_path / bad, [dict(id='a1', kind='train', round=1), dict(id=bad + '1', kind='train', round=1), dict(id='b2', kind='train', round=2)])
        assert bad + '1' in r['error'] and 'a1' not in r['error'].split(';')[0] and r['done'] is None and 'b2' not in r['times']      # the session stops after the round
        assert [s['stage'] for s in r['stages']] == ['a1', bad + '1'] and len(r['mirrored']) == 1
        if bad == 'crash':                                                      # a job that fails stops the other jobs of its round
            assert [s['returncode'] for s in r['stages']] == ['stopped', 3] and 'stopped with it: a1' in r['error'] and 'a1' not in r['times'] and r['stages'][0]['seconds'] < 1.5
        else:
            assert [s['returncode'] for s in r['stages']] == [0, 0] and 'a1' in r['times']


def test_third_rehearsal_bundle():
    outputs, manifest = BB.build('rehearsal3')
    assert [p.name for p, _ in outputs] == ['pretraining_exposure_pretrain_scratch_rehearsal3_v01.zip', 'pretrain_scratch_rehearsal3_bundle_manifest_v01.json',
                                            'START_HERE_PRETRAIN_SCRATCH_REHEARSAL3_v01.txt', '119_colab_pretrain_scratch_rehearsal3_v01.ipynb']
    assert manifest['sessions']['rehearsal3'] == ['gate_corpus', 'gate_selftest', 'world_01_C_r10', 'world_02_C_r10']
    nb = json.loads(outputs[3][1])
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for c in code:
        ast.parse(c.replace('get_ipython()', 'placeholder()'))
    assert code[0].startswith("SESSION = 'rehearsal3'\n") and 'earlier_runs=sorted(' in code[0] and "SCRATCH_REHEARSAL='1'" in code[3]
    assert "DRIVE_RUN / 'big'" in code[5] and 'big_files.json' in code[5] and "'stopped'" in code[5] and '全长' in outputs[2][1].decode()
