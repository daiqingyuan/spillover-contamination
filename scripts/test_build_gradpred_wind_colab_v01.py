"""Tests of the wind bundle builder of the gradient predictions (scripts/build_gradpred_wind_colab_v01.py), dry run on the
2025 wind rehearsal worlds: notebooks 60 and 61 with the wind emulation runner, the release code and input checks of the
station builder and the label of the domain; refusals of the formal build. No model, no GPU."""
from pathlib import Path
import hashlib, importlib, io, json, sys, zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
REHEARSAL = ROOT / 'data/domains_rehearsal_v01/wind_2025/worlds'
pytestmark = pytest.mark.skipif(not (REHEARSAL / 'manifest.json').exists(), reason='no wind rehearsal worlds present')
sha = lambda b: hashlib.sha256(b).hexdigest()


def fresh():
    import build_gradpred_wind_colab_v01 as B
    return importlib.reload(B)


@pytest.fixture(scope='module')
def dry():
    B = fresh()
    return B, B.build(dry_run=True)


def test_dry_run_builds_the_two_wind_sessions(dry):
    B, (payload, manifest, notebooks) = dry
    assert sorted(notebooks) == ['60_colab_gradpred_wind_fast3_wind_v01.ipynb', '61_colab_gradpred_wind_tirex_wind_a_v01.ipynb']
    assert manifest['status'] == 'dry_run_not_for_colab' and manifest['label'] == 'non-blind supplementary domain'
    assert manifest['runner'] == 'scripts/run_gradpred_wind_v01.py' and manifest['sessions'] == ['fast3_wind', 'tirex_wind_a']
    assert [sum(j.startswith('emu_') for j in manifest['jobs'][s]) for s in ('fast3_wind', 'tirex_wind_a')] == [24, 8]
    assert manifest['builder_sha256'] == sha(Path(B.__file__).read_bytes()) and manifest['station_builder']['sha256'] == sha(Path(B.G.__file__).read_bytes())
    assert manifest['worlds'] == dict(wind=B.REHEARSAL_WORLDS) and manifest['worlds_manifest_sha256']['wind'] == sha((REHEARSAL / 'manifest.json').read_bytes())
    names = zipfile.ZipFile(io.BytesIO(payload)).namelist()
    for f in ('scripts/run_gradpred_wind_v01.py', 'scripts/run_tpami_wind_v01.py', 'scripts/run_gradpred_domain_v01.py', 'scripts/gradpred_core_v01a.py',
              'protocol/wind_runs_design_v01.json', 'protocol/gradpred_domain_prediction_design_v01.json', 'wind_2025/worlds/manifest.json'):
        assert any(n.endswith(f) for n in names), f
    assert not any('usgs_2020_worlds' in n or 'ghcn_2020_worlds' in n for n in names)


def test_notebooks_run_the_wind_runner_and_release_the_runtime(dry):
    B, (_, manifest, notebooks) = dry
    G = B.G
    for name, data in notebooks.items():
        text = data.decode()
        nb = json.loads(text)
        codes = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        heads = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']
        session = name.split('_colab_gradpred_wind_')[1].rsplit('_v01', 1)[0]
        assert codes[0].startswith(f"SESSION = {session!r}\nREPEAT = False") and G.RELEASE in codes[0]
        assert codes[0].index(G.RELEASE) < codes[0].index("drive.mount('/content/drive')")
        assert codes[-1] == G.FINAL and sum('runtime.unassign()' in c for c in codes) == 1
        gates = next(c for c in codes if c.startswith('RUNNER = '))
        assert gates.startswith("RUNNER = PROJECT / 'scripts/run_gradpred_wind_v01.py'\n") and G.INPUT_CHECKS in gates
        assert gates.index(G.INPUT_CHECKS) < gates.index("for job in [j for j in JOBS if j['kind'] == 'gate']")
        assert "'scripts/run_gradpred_domain_v01.py'" not in text and "RUN_PREFIX = 'gradpred_domain_' + SESSION + '_'" in text
        install = next(c for c in codes if 'UV_BOOTSTRAP_CODE' in c)
        assert "    if name.startswith('UV_') or name.startswith('TPAMI_PILOT_'): ENV.pop(name)\n" in install
        assert heads[0].startswith('**检验用的空跑') and B.ROLE in heads[0] and '世界 world_01..world_08' in heads[0]
        assert '才开始任何风电训练会话' in heads[-1] and all(c['id'].startswith(f'gradpred-wind-{session}-') for c in nb['cells'])
        assert f'运行全部 {sum(1 for j in manifest["jobs"][session] if j.startswith("emu_"))} 个世界仿真' in text


def test_instructions(dry):
    B, (_, manifest, _) = dry
    assert B.instructions(manifest).startswith('风电梯度预测：检验用的空跑')
    formal = B.instructions(dict(manifest, status='formal'))
    assert formal.startswith('风电梯度预测（补充，非盲）（60–61 号）') and B.ROLE in formal and '登记之后才开始任何风电训练会话' in formal


def test_the_station_runner_reads_the_station_worlds_again(dry):
    import run_gradpred_domain_v01 as GD
    import run_tpami_domain_v01 as D
    assert GD.D is D and GD.P.TEST_MODE is False


def test_formal_build_refuses_before_the_freezes(monkeypatch):
    B = fresh()
    import run_gradpred_domain_v01 as GD
    if B.W.DESIGN_SHA is None:
        with pytest.raises(RuntimeError, match='wind-run design must both be frozen'):
            B.build(dry_run=False)
    monkeypatch.setattr(B.W, 'DESIGN_SHA', 'f' * 64)
    monkeypatch.setattr(B.W, 'design', lambda: dict(status='frozen_for_test', domains=dict(wind=dict(worlds=B.REHEARSAL_WORLDS))))
    monkeypatch.setattr(GD, 'DESIGN_SHA', GD.DESIGN_SHA or 'e' * 64)
    monkeypatch.setattr(GD, 'design', lambda: None)
    monkeypatch.setenv('TPAMI_PILOT_TEST', '1')
    with pytest.raises(RuntimeError, match='outside the test mode; set: TPAMI_PILOT_TEST'):
        B.require_frozen(GD)
    monkeypatch.delenv('TPAMI_PILOT_TEST')
    monkeypatch.setattr(B, 'BUNDLE_FREEZE', 'protocol/no_such_freeze_record.json')
    with pytest.raises(RuntimeError, match='Freeze this builder first'):
        B.require_frozen(GD)


def test_dry_run_is_not_written_into_the_project():
    B = fresh()
    with pytest.raises(RuntimeError, match='not written into the project'):
        B.main(['--dry-run', str(ROOT / 'dist' / 'gradpred_wind_dry')])
