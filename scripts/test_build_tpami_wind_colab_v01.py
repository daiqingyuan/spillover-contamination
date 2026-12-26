"""Dry-run test of the wind bundle builder on the 2025 wind rehearsal worlds (no model; the frozen build needs the formal
worlds, the frozen design and the wind prediction archive manifest). Run from the project root:
python3 -m pytest -q scripts/test_build_tpami_wind_colab_v01.py
Before the wind-run freeze the frozen build must be refused; after it, the design, runner and builder must equal the
freeze record (the frozen build itself writes dist/ and notebooks/ and is run by hand)."""
import hashlib, importlib, inspect, io, json, sys, zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
REHEARSAL = 'data/domains_rehearsal_v01/wind_2025/worlds'
RECORD = ROOT / 'protocol/wind_runs_freeze_record_v01.json'
DESIGN = ROOT / 'protocol/wind_runs_design_v01.json'
RUNNER = ROOT / 'scripts/run_tpami_wind_v01.py'
pytestmark = pytest.mark.skipif(not (ROOT / REHEARSAL / 'manifest.json').exists(), reason='no wind rehearsal worlds present')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
DRAFT_RUNNER_LINE = "\nDESIGN_SHA = None   # filled at freezing (protocol/wind_runs_freeze_record_v01.json)\n"
SESSIONS = ['chronos2_wind_a', 'timesfm25_wind_a', 'moirai2_wind_a', 'tirex_wind_a']


def fresh_modules():
    """The builders patch module-level stage texts once; every test starts from freshly loaded modules."""
    import build_tpami_lr_pilot_colab_v01, build_tpami_main_wiki_colab_v01, build_tpami_wind_colab_v01
    importlib.reload(build_tpami_lr_pilot_colab_v01)
    importlib.reload(build_tpami_main_wiki_colab_v01)
    return importlib.reload(build_tpami_wind_colab_v01)


def test_dry_build_on_rehearsal_worlds(monkeypatch):
    D = fresh_modules()
    M = D.M
    monkeypatch.setattr(M.P, 'TEST_MODE', True)
    d = json.loads(M.DESIGN.read_text())
    d['domains']['wind']['worlds'] = REHEARSAL
    d['input_pins']['wind'] = None                     # unpinned rehearsal worlds (after the freeze the design pins the formal ones)
    files = [f for f in D.FILES if not f.endswith('wind_runs_freeze_record_v01.json')]
    payload, manifest, notebooks = D.build(d, files=files)
    names = zipfile.ZipFile(io.BytesIO(payload)).namelist()
    assert any(n.endswith('scripts/run_tpami_wind_v01.py') for n in names) and not any(n.endswith('run_tpami_domain_v01.py') for n in names)
    assert any(n.endswith('wind_2025/worlds/world_08/T/train.npz') for n in names) and any(n.endswith('protocol/wind_design_v01.json') for n in names)
    assert sum(REHEARSAL + '/' in n for n in names) == 162                 # the whole folder: manifest, selection summary and 160 world files
    assert not any('main_wiki' in n or 'usgs' in n or 'ghcn' in n for n in names)
    assert manifest['sessions'] == SESSIONS and manifest['sessions_not_built'] == [] and manifest['zip_name'] == 'pretraining_exposure_tpami_wind_v01.zip'
    assert sorted(notebooks) == [f'{62 + k}_colab_tpami_wind_{s}_v01.ipynb' for k, s in enumerate(SESSIONS)] and D.NOTEBOOK_START == 62
    assert manifest['allowed_gpus'] == list(M.ALLOWED_GPUS) == ['NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB']
    assert manifest['prediction_files'] == [] and not any('gradpred_domain_v01' in n for n in names)        # a dry run holds no prediction file
    assert manifest['label'] == 'non-blind supplementary domain' and manifest['design_sha256'] == M.DESIGN_SHA
    for name, raw in notebooks.items():
        nb = json.loads(raw)
        text = ''.join(''.join(c['source']) for c in nb['cells'])
        session = name.split('_colab_tpami_wind_')[1].rsplit('_v01', 1)[0]
        code0 = next(c for c in nb['cells'] if c['cell_type'] == 'code')
        assert ''.join(code0['source']).startswith(f'SESSION = {session!r}\n')
        assert 'main_wiki' not in text and 'tpami_main' not in text and 'run_tpami_lr_pilot_v01.py' not in text and 'tpami_domain' not in text
        assert "run_tpami_wind_v01.py" in text and "'tpami_wind_' + SESSION + '_'" in text and 'TPAMI wind session completed' in text
        assert "ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')" in text                  # GPU amendment
        assert 'An A100-SXM4-40GB or A100-SXM4-80GB is required' in text and 'A100-SXM4-40GB 和 A100-SXM4-80GB 都可以' in text
        assert "r['environment']['gpu'] != GPU_NAME" in text                                               # a job on another GPU stops the notebook
        assert '非盲补充领域' in ''.join(nb['cells'][0]['source']) and 'world_01..world_08' in ''.join(nb['cells'][0]['source'])
        jobs = M.job_list(session, d)
        assert len(jobs) == (73 if session.startswith('chronos2') else 74) and '运行全部 73 个作业' in text
        assert all(c['id'].startswith(f'tpami-wind-{session}-') for c in nb['cells'])
        assert nb['metadata']['colab']['name'] == name


def test_the_patches_are_those_of_the_station_builder():
    """patch_domain and session_order are the station builder's with the wind names; build differs in its text only."""
    D = fresh_modules()
    import build_tpami_domain_colab_v01 as SD
    assert inspect.getsource(D.session_order) == inspect.getsource(SD.session_order)
    station = inspect.getsource(SD.patch_domain)
    for old, new, n in (('then the domain changes;', 'then the wind changes;', 1), ("'tpami_domain_", "'tpami_wind_", 4),
                        ('run_tpami_domain_v01.py', 'run_tpami_wind_v01.py', 1), ('TPAMI domain session completed', 'TPAMI wind session completed', 1)):
        assert station.count(old) == n, old
        station = station.replace(old, new)
    assert inspect.getsource(D.patch_domain) == station
    assert D.FILES[5:] == SD.FILES[7:] and D.FILES[4] == 'scripts/run_tpami_wind_v01.py' and SD.FILES[6] == 'scripts/run_tpami_domain_v01.py'
    assert D.FAMILY_ORDER == SD.FAMILY_ORDER and D.MB is SD.MB


def test_frozen_build_refuses_without_freeze(monkeypatch):
    D = fresh_modules()
    design = json.loads(DESIGN.read_text())
    if not RECORD.exists():                            # draft: DESIGN_SHA None, design a draft, the frozen build refused
        assert DRAFT_RUNNER_LINE in RUNNER.read_text() and design['status'] == 'draft_not_frozen'
        with pytest.raises(RuntimeError, match='Freeze protocol/wind_runs_design_v01.json'):
            D.main()
        return
    rec = json.loads(RECORD.read_text())               # frozen: the files the build uses equal the freeze record
    assert design['status'].startswith('frozen') and rec['design']['sha256'] == sha(DESIGN)
    assert f"\nDESIGN_SHA = '{rec['design']['sha256']}'  # frozen design" in RUNNER.read_text() and rec['runner_sha256'] == sha(RUNNER)
    assert all(rec['files'][p] == sha(ROOT / p) for p in ('scripts/build_tpami_wind_colab_v01.py', 'scripts/build_tpami_main_wiki_colab_v01.py',
                                                         'scripts/build_tpami_lr_pilot_colab_v01.py') + tuple(D.FILES[2:]) if p in rec['files'])
    assert set(D.FILES[2:]) - {'scripts/run_tpami_wind_v01.py'} <= set(rec['files'])


def test_formal_build_needs_the_prediction_manifest(tmp_path, monkeypatch):
    """protocol/wind_runs_design_v01.json predictions_before_training: the bundle holds the archive manifest of the wind
    domain and is built after the wind emulation sessions; the build refuses without it."""
    D = fresh_modules()
    design = json.loads(DESIGN.read_text())
    assert D.PREDICTION_MANIFESTS == ['evidence/gradpred_domain_v01/wind/ARCHIVE_MANIFEST.json']
    assert D.PREDICTION_MANIFESTS[0] in design['predictions_before_training']['bundle']
    with pytest.raises(RuntimeError, match='after the emulation sessions'):
        D.prediction_files(tmp_path)
    (tmp_path / D.PREDICTION_MANIFESTS[0]).parent.mkdir(parents=True)
    (tmp_path / D.PREDICTION_MANIFESTS[0]).write_text('{}')
    assert D.prediction_files(tmp_path) == D.PREDICTION_MANIFESTS

    def sentinel():
        raise RuntimeError('prediction files requested')
    monkeypatch.setattr(D, 'prediction_files', sentinel)                # a build without explicit files is the formal build
    with pytest.raises(RuntimeError, match='prediction files requested'):
        D.build(json.loads(D.M.DESIGN.read_text()))
    assert not set(D.PREDICTION_MANIFESTS) & set(D.FILES)               # dry runs filter FILES and never hold them


def test_a_dry_build_with_the_prediction_manifest_lists_it(tmp_path, monkeypatch):
    """With the manifest among its files the bundle holds it and the bundle manifest names it (formal build path)."""
    D = fresh_modules()
    M = D.M
    monkeypatch.setattr(M.P, 'TEST_MODE', True)
    path = ROOT / D.PREDICTION_MANIFESTS[0]
    if not path.exists():
        pytest.skip('no wind prediction archive manifest yet')
    d = json.loads(M.DESIGN.read_text())
    d['domains']['wind']['worlds'] = REHEARSAL
    d['input_pins']['wind'] = None
    files = [f for f in D.FILES if not f.endswith('wind_runs_freeze_record_v01.json')] + D.PREDICTION_MANIFESTS
    payload, manifest, _ = D.build(d, files=files)
    assert manifest['prediction_files'] == D.PREDICTION_MANIFESTS and manifest['files'][D.PREDICTION_MANIFESTS[0]] == sha(path)


def test_release_code_equals_the_station_notebooks():
    import build_tpami_domain_colab_v01 as SD
    import build_gradpred_domain_colab_v01 as G
    D = fresh_modules()
    assert D.RELEASE == SD.RELEASE == G.RELEASE and D.FINAL == SD.FINAL == G.FINAL


def test_notebooks_release_the_runtime(monkeypatch):
    """Added 2026-11-16: the runtime is released after the export or after a failed cell, once the records are on Drive
    (the release code of the station notebooks, whose behaviour is tested in scripts/test_build_gradpred_domain_colab_v01.py)."""
    D = fresh_modules()
    M = D.M
    monkeypatch.setattr(M.P, 'TEST_MODE', True)
    d = json.loads(M.DESIGN.read_text())
    d['domains']['wind']['worlds'] = REHEARSAL
    d['input_pins']['wind'] = None
    files = [f for f in D.FILES if not f.endswith('wind_runs_freeze_record_v01.json')]
    _, _, notebooks = D.build(d, files=files)
    assert len(notebooks) == 4
    for name, raw in notebooks.items():
        nb = json.loads(raw)
        codes = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        heads = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']
        assert codes[0].startswith('SESSION = ') and D.RELEASE in codes[0]
        assert codes[0].index(D.RELEASE) < codes[0].index("drive.mount('/content/drive')")      # registered before the cell's own code
        assert codes[-1] == D.FINAL and sum('runtime.unassign()' in c for c in codes) == 1
        install = next(c for c in codes if 'UV_BOOTSTRAP_CODE' in c)
        assert "    if name.startswith('UV_') or name.startswith('TPAMI_PILOT_'): ENV.pop(name)\n" in install
        assert heads[-2] == '## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）' and 'TPAMI wind session completed' in heads[-1]
        assert '回存没有成功，运行时会保持连接' in heads[0] and '运行时会自动断开，重新连接后再点' in heads[0] and '非盲补充领域' in heads[0]
        export = next(i for i, c in enumerate(codes) if "print('TPAMI wind session completed:', SESSION, RUN_ID)" in c)
        assert export == len(codes) - 2                                  # the release runs after the export
        assert all(c['id'].startswith('tpami-wind-') for c in nb['cells'])
