"""Tests of the rehearsal bundle builder (scripts/build_tpami_domain_colab_rehearsal_v01.py), in memory (no file is written
into the project): the bundle, notebook, manifest and note; rehearsal names everywhere; the runner's test mode and the
rehearsal worlds in every runner call; the formal domain build unchanged by a rehearsal build in the same process; and,
where torch and the new families are installed, one job run on CPU from the extracted bundle as the notebook calls it.
Run from the project root: python3 -m pytest -q scripts/test_build_tpami_domain_colab_rehearsal_v01.py"""
import ast, hashlib, importlib, io, json, os, subprocess, sys, zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_tpami_domain_colab_rehearsal_v01 as R
import run_tpami_domain_v01 as M

pytestmark = pytest.mark.skipif(not (ROOT / R.WORLDS / 'manifest.json').exists(), reason='GHCN rehearsal worlds not present')
sha = lambda b: hashlib.sha256(b).hexdigest()


@pytest.fixture(scope='module')
def built():
    payload, manifest, notebook, note = R.build()
    return payload, manifest, json.loads(notebook), notebook, note


def code_of(nb):
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def formal_dry_build():
    """The formal domain builder's dry build on the rehearsal worlds, as scripts/test_build_tpami_domain_colab_v01.py."""
    import build_tpami_lr_pilot_colab_v01, build_tpami_main_wiki_colab_v01, build_tpami_domain_colab_v01
    importlib.reload(build_tpami_lr_pilot_colab_v01)
    importlib.reload(build_tpami_main_wiki_colab_v01)
    D = importlib.reload(build_tpami_domain_colab_v01)
    d = json.loads(D.M.DESIGN.read_text())
    d['domains']['ghcn']['worlds'] = R.WORLDS
    d['input_pins']['ghcn'] = None
    saved = D.M.P.TEST_MODE
    D.M.P.TEST_MODE = True
    try:
        return D.build(d, domains=('ghcn',), files=[f for f in D.FILES if not f.endswith('tpami_domain_runs_freeze_record_v01.json')])
    finally:
        D.M.P.TEST_MODE = saved


def test_bundle_holds_the_rehearsal_worlds_and_the_session_files(built):
    payload, manifest, _, _, _ = built
    z = zipfile.ZipFile(io.BytesIO(payload))
    names = z.namelist()
    checks = json.loads(z.read('Pretraining_Exposure_Audit/SOURCE_CHECKSUMS.json'))
    assert sorted(names) == sorted('Pretraining_Exposure_Audit/' + p for p in list(checks) + ['SOURCE_CHECKSUMS.json'])
    assert all(sha(z.read('Pretraining_Exposure_Audit/' + p)) == h == sha((ROOT / p).read_bytes()) for p, h in checks.items())
    worlds = [p for p in checks if p.startswith(R.WORLDS + '/')]
    man = json.loads((ROOT / R.WORLDS / 'manifest.json').read_text())
    assert man['mode'] == 'rehearsal' and sorted(worlds) == sorted([R.WORLDS + '/manifest.json'] + [R.WORLDS + '/' + f for f in man['files']])
    assert not any(p.startswith('data/domains_v01') or 'freeze_record_v01.json' in p and 'tpami_domain_runs' in p for p in checks)
    assert {'scripts/run_tpami_domain_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py',
            'scripts/smoke_real_exposure_cuda_v01.py', 'protocol/tpami_domain_runs_design_v01.json'} <= set(checks)
    assert manifest['zip_sha256'] == sha(payload) and manifest['zip_bytes'] == len(payload) and manifest['files'] == checks
    reh = manifest['rehearsal']
    assert reh['status'] == R.STATUS and reh['worlds'] == R.WORLDS and reh['worlds_manifest_sha256'] == sha((ROOT / R.WORLDS / 'manifest.json').read_bytes())
    assert reh['runner_test_env'] == dict(TPAMI_PILOT_TEST='1', TPAMI_PILOT_TEST_STEPS='2', TPAMI_PILOT_TEST_BATCH='8')
    assert manifest['sessions'] == [R.SESSION] and manifest['design_sha256'] == M.DESIGN_SHA and reh['jobs'] == 86 and reh['runs'] == 85
    assert manifest['builder_sha256'] == sha(Path(R.__file__).read_bytes())


def test_notebook_runs_the_session_in_the_runner_test_mode_on_the_rehearsal_worlds(built):
    _, manifest, nb, raw, _ = built
    codes = code_of(nb)
    for c in codes:
        ast.parse(c)
    assert codes[0].startswith(f"SESSION = {R.SESSION!r}\n") and f"ZIP_NAME, ZIP_SHA = {R.ZIP_NAME!r}, {manifest['zip_sha256']!r}" in codes[0]
    text = '\n'.join(codes)
    assert "RUN_PREFIX = 'tpami_domain_rehearsal_' + SESSION + '_'" in text
    assert ("JOB_ENV = dict(ENV, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TPAMI_PILOT_TEST='1', TPAMI_PILOT_TEST_STEPS='2', "
            "TPAMI_PILOT_TEST_BATCH='8')") in text
    assert f"WORLDS_ARG = ['--worlds', str(PROJECT / '{R.WORLDS}')]" in text
    calls = [l for l in text.splitlines() if 'str(RUNNER)' in l]               # list, adapter gate, jobs
    assert len(calls) == 3 and all('+ WORLDS_ARG' in l and "'--session', SESSION" in l for l in calls)
    assert "supervise('gate_chronos2_two_updates'" in text and "('tpami_domain_rehearsal_chronos2_gate_' + RUN_ID)" in text
    assert "archive = EXPORT / ('tpami_domain_rehearsal_' + SESSION + '_results.tar.xz')" in text
    assert "f'tpami_domain_rehearsal_{SESSION}_results.tar.xz.part{len(parts):02d}'" in text
    assert "print('TPAMI domain rehearsal completed (test mode, not a result):', SESSION, RUN_ID)" in text
    assert "'tpami_domain_' + SESSION" not in raw.decode() and 'TPAMI domain session completed' not in raw.decode()
    assert "ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')" in text and 'TPAMI_PILOT_DEVICE' not in text   # the GPU, as every session (GPU amendment)
    ns = dict(PROJECT=Path('/content/run/bundle/Pretraining_Exposure_Audit'))
    exec(next(l for l in text.splitlines() if l.startswith('WORLDS_ARG = ')), {'str': str}, ns)
    assert ns['WORLDS_ARG'] == ['--worlds', '/content/run/bundle/Pretraining_Exposure_Audit/' + R.WORLDS]


def test_notebook_texts_and_rehearsal_names(built):
    _, manifest, nb, _, note = built
    md = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']
    intro = md[0]
    assert intro.startswith('# TPAMI 新领域彩排（测试模式，不是正式结果）') and '彩排测试' in intro and '不进入任何分析' in intro
    assert f'预计约 {R.minutes_for(85)} 分钟' in intro and 'A100' in intro and f'runs/{R.RUN_PREFIX}{R.SESSION}_…/export/' in intro
    assert 'A100-SXM4-40GB 和 A100-SXM4-80GB 都可以' in intro and 'A100-SXM4-40GB 和 A100-SXM4-80GB 都可以' in note
    assert '## 6. 运行全部 85 个作业（测试模式，每次训练 2 步；每完成一个就回存 Drive）' in md and 'TPAMI domain rehearsal completed' in md[-1]
    assert all(c['id'].startswith(f'tpami-domain-rehearsal-{R.SESSION}-') for c in nb['cells'])
    for name in (R.ZIP_NAME, R.MANIFEST_NAME, R.NOTEBOOK_NAME, R.NOTE_NAME.lower(), R.RUN_PREFIX, R.DIST, R.NOTEBOOK_DIR):
        assert 'rehearsal' in name.lower(), name
    assert nb['metadata']['colab']['name'] == R.NOTEBOOK_NAME and manifest['notebook'] == R.NOTEBOOK_NAME
    assert R.ZIP_NAME in note and f'{R.NOTEBOOK_DIR}/{R.NOTEBOOK_NAME}' in note and manifest['zip_sha256'] in note
    assert 'MyDrive/Pretraining_Exposure_Audit/' in note and 'A100' in note and 'TPAMI domain rehearsal completed' in note
    assert f'runs/{R.RUN_PREFIX}{R.SESSION}_<时间>/export/' in note and '不进入任何分析' in note


def test_runner_accepts_the_rehearsal_worlds_only_in_its_test_mode(monkeypatch):
    d = json.loads(M.DESIGN.read_text())
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='--worlds is accepted only in the pilot test mode'):
        M.job_list(R.SESSION, d, ROOT / R.WORLDS)
    monkeypatch.setattr(M.P, 'TEST_MODE', True)
    jobs = M.job_list(R.SESSION, d, ROOT / R.WORLDS)
    assert len(jobs) == 86 and jobs[0]['id'] == 'gate_moirai2' and jobs[-1]['repeat_of'] == 'train_moirai2_ghcn_world_01_C'
    assert M.STATE['manifest']['mode'] == 'rehearsal' and M.STATE['pins'] is None


def test_rehearsal_build_leaves_the_formal_build_unchanged():
    before = formal_dry_build()
    saved = M.P.TEST_MODE
    R.build()
    assert M.P.TEST_MODE == saved                                               # restored
    after = formal_dry_build()
    assert before[0] == after[0] and before[1] == after[1] and before[2] == after[2]
    assert after[1]['zip_name'] == 'pretraining_exposure_tpami_domain_v01.zip' and all('rehearsal' not in n for n in after[2])
    assert all(b'tpami_domain_rehearsal_' not in nb and b"RUN_PREFIX = 'tpami_domain_' + SESSION + '_'" in nb for nb in after[2].values())


def has_families():
    try:
        import torch, uni2ts  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not has_families(), reason='needs torch and Moirai-2 (uni2ts)')
def test_cpu_job_from_the_extracted_bundle(built, tmp_path):
    """One base evaluation from the extracted bundle, called as the notebook calls the runner (its JOB_ENV values and
    WORLDS_ARG), on CPU (TPAMI_PILOT_DEVICE=cpu) with the cached models offline."""
    payload, manifest, nb, _, _ = built
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        z.extractall(tmp_path / 'bundle')
    project = tmp_path / 'bundle/Pretraining_Exposure_Audit'
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TPAMI_PILOT_DEVICE='cpu', **manifest['rehearsal']['runner_test_env'])
    job = 'F_moirai2_ghcn_world_01'
    cmd = [sys.executable, str(project / 'scripts/run_tpami_domain_v01.py'), '--session', R.SESSION, '--job', job,
           '--out', str(tmp_path / 'out'), '--worlds', str(project / R.WORLDS)]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=1200)
    assert p.returncode == 0, p.stderr[-2000:]
    rec = json.loads((tmp_path / 'out/jobs' / job / 'result.json').read_text())
    assert rec['status'] == 'passed' and rec['test_mode'] is True and rec['worlds_mode'] == 'rehearsal'
    assert rec['worlds_manifest_sha256'] == manifest['rehearsal']['worlds_manifest_sha256'] and rec['design_sha256'] == M.DESIGN_SHA
