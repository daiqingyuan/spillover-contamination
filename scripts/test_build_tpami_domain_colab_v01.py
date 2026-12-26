"""Dry-run test of the station-domain bundle builder on the GHCN rehearsal worlds (no model; the frozen build needs the
formal worlds and the frozen design). Run from the project root: python3 -m pytest -q scripts/test_build_tpami_domain_colab_v01.py
Before the domain-run freeze the frozen build must be refused; after it, the design, runner and builder must equal the
freeze record (the frozen build itself writes dist/ and notebooks/ and is run by hand)."""
import hashlib, importlib, io, json, sys, zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
REHEARSAL = 'data/domains_rehearsal_v01/ghcn_2020_worlds'
RECORD = ROOT / 'protocol/tpami_domain_runs_freeze_record_v01.json'
DESIGN = ROOT / 'protocol/tpami_domain_runs_design_v01.json'
RUNNER = ROOT / 'scripts/run_tpami_domain_v01.py'
pytestmark = pytest.mark.skipif(not (ROOT / REHEARSAL / 'manifest.json').exists(), reason='GHCN rehearsal worlds not present')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
DRAFT_RUNNER_LINE = "\nDESIGN_SHA = None   # filled at freezing (protocol/tpami_domain_runs_freeze_record_v01.json)\n"


def fresh_modules():
    import build_tpami_lr_pilot_colab_v01, build_tpami_main_wiki_colab_v01, build_tpami_domain_colab_v01
    importlib.reload(build_tpami_lr_pilot_colab_v01)
    importlib.reload(build_tpami_main_wiki_colab_v01)
    return importlib.reload(build_tpami_domain_colab_v01)


def test_dry_build_on_rehearsal_worlds(monkeypatch):
    D = fresh_modules()
    M = D.M
    monkeypatch.setattr(M.P, 'TEST_MODE', True)
    d = json.loads(M.DESIGN.read_text())
    d['domains']['ghcn']['worlds'] = REHEARSAL
    d['input_pins']['ghcn'] = None                     # unpinned rehearsal worlds (after the freeze the design pins the formal ones)
    files = [f for f in D.FILES if not f.endswith('tpami_domain_runs_freeze_record_v01.json')]
    payload, manifest, notebooks = D.build(d, domains=('ghcn',), files=files)
    names = zipfile.ZipFile(io.BytesIO(payload)).namelist()
    assert any(n.endswith('scripts/run_tpami_domain_v01.py') for n in names)
    assert any(n.endswith('ghcn_2020_worlds/world_16/T/train.npz') for n in names)
    assert not any('main_wiki' in n for n in names)
    assert manifest['sessions'] == [f'{f}_ghcn_{g}' for f in D.FAMILY_ORDER for g in ('a', 'b')]
    assert len(notebooks) == 8 and min(notebooks).startswith('40_colab_tpami_domain_chronos2_ghcn_a')   # 28-31 and 32-37 are emulation notebooks
    assert max(notebooks).startswith('47_colab_tpami_domain_tirex_ghcn_b') and D.NOTEBOOK_START == 40
    assert manifest['allowed_gpus'] == list(M.ALLOWED_GPUS) == ['NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB']
    assert manifest['prediction_files'] == [] and not any('gradpred_domain_v01' in n for n in names)        # a dry run holds no prediction file
    for name, raw in notebooks.items():
        nb = json.loads(raw)
        text = ''.join(''.join(c['source']) for c in nb['cells'])
        session = name.split('_colab_tpami_domain_')[1].rsplit('_v01', 1)[0]
        code0 = next(c for c in nb['cells'] if c['cell_type'] == 'code')
        assert ''.join(code0['source']).startswith(f'SESSION = {session!r}\n')
        assert 'main_wiki' not in text and 'tpami_main' not in text and 'run_tpami_lr_pilot_v01.py' not in text
        assert "run_tpami_domain_v01.py" in text and "'tpami_domain_' + SESSION + '_'" in text and 'TPAMI domain session completed' in text
        assert "ALLOWED_GPUS = ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')" in text                  # GPU amendment
        assert 'An A100-SXM4-40GB or A100-SXM4-80GB is required' in text and 'A100-SXM4-40GB 和 A100-SXM4-80GB 都可以' in text
        assert "r['environment']['gpu'] != GPU_NAME" in text                                               # a job on another GPU stops the notebook
        jobs = M.job_list(session, d)
        assert f'运行全部 {sum(j["kind"] != "gate" for j in jobs)} 个作业' in text


def test_frozen_build_refuses_without_freeze(monkeypatch):
    D = fresh_modules()
    design = json.loads(DESIGN.read_text())
    if not RECORD.exists():                            # draft: DESIGN_SHA None, design a draft, the frozen build refused
        assert DRAFT_RUNNER_LINE in RUNNER.read_text() and design['status'] == 'draft_not_frozen'
        with pytest.raises(RuntimeError, match='Freeze'):
            D.main()
        return
    rec = json.loads(RECORD.read_text())               # frozen: the files the build uses equal the freeze record
    assert design['status'] == 'frozen_before_domain_runs' and rec['design']['sha256'] == sha(DESIGN)
    assert f"\nDESIGN_SHA = '{rec['design']['sha256']}'  # frozen design" in RUNNER.read_text() and rec['runner_sha256'] == sha(RUNNER)
    assert all(rec['files'][p] == sha(ROOT / p) for p in ('scripts/build_tpami_domain_colab_v01.py', 'scripts/build_tpami_main_wiki_colab_v01.py',
                                                         'scripts/build_tpami_lr_pilot_colab_v01.py') + tuple(D.FILES[2:]) if p in rec['files'])
    assert set(D.FILES[2:]) - {'scripts/run_tpami_domain_v01.py'} <= set(rec['files'])


def test_formal_build_needs_the_prediction_manifests(tmp_path, monkeypatch):
    """protocol/gradpred_domain_prediction_design_v01.json, order: the bundle holds the archive manifest of both station
    domains and is built after the emulation sessions; the build refuses without them."""
    D = fresh_modules()
    design = json.loads((ROOT / 'protocol/gradpred_domain_prediction_design_v01.json').read_text())
    assert all(p in design['order']['rules'][1] for p in D.PREDICTION_MANIFESTS) and len(D.PREDICTION_MANIFESTS) == 2
    with pytest.raises(RuntimeError, match='after the emulation sessions'):
        D.prediction_files(tmp_path)
    (tmp_path / D.PREDICTION_MANIFESTS[0]).parent.mkdir(parents=True)
    (tmp_path / D.PREDICTION_MANIFESTS[0]).write_text('{}')
    with pytest.raises(RuntimeError, match='missing: ' + D.PREDICTION_MANIFESTS[1]):
        D.prediction_files(tmp_path)
    (tmp_path / D.PREDICTION_MANIFESTS[1]).parent.mkdir(parents=True)
    (tmp_path / D.PREDICTION_MANIFESTS[1]).write_text('{}')
    assert D.prediction_files(tmp_path) == D.PREDICTION_MANIFESTS

    def sentinel():
        raise RuntimeError('prediction files requested')
    monkeypatch.setattr(D, 'prediction_files', sentinel)                # a build without explicit files is the formal build
    with pytest.raises(RuntimeError, match='prediction files requested'):
        D.build(json.loads(D.M.DESIGN.read_text()))
    assert not set(D.PREDICTION_MANIFESTS) & set(D.FILES)               # dry runs filter FILES and never hold them
