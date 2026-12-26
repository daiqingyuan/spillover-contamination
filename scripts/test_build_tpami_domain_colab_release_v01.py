"""The release of the runtime in the station-domain training notebooks (added 2026-11-16 to the draft builder; the same
release text as the emulation notebooks, whose behaviour is tested in scripts/test_build_gradpred_domain_colab_v01.py)."""
from pathlib import Path
import json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import test_build_tpami_domain_colab_v01 as T


def test_release_code_equals_the_emulation_notebooks():
    import build_gradpred_domain_colab_v01 as G
    import build_tpami_domain_colab_v01 as D
    assert D.RELEASE == G.RELEASE and D.FINAL == G.FINAL


def test_notebooks_release_the_runtime(monkeypatch):
    D = T.fresh_modules()
    M = D.M
    monkeypatch.setattr(M.P, 'TEST_MODE', True)
    d = json.loads(M.DESIGN.read_text())
    d['domains']['ghcn']['worlds'] = T.REHEARSAL
    d['input_pins']['ghcn'] = None
    files = [f for f in D.FILES if not f.endswith('tpami_domain_runs_freeze_record_v01.json')]
    _, manifest, notebooks = D.build(d, domains=('ghcn',), files=files)
    assert len(notebooks) == 8
    for name, data in notebooks.items():
        nb = json.loads(data)
        codes = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        assert D.RELEASE in codes[0] and codes[0].startswith('SESSION = ')
        assert codes[0].index(D.RELEASE) < codes[0].index("drive.mount('/content/drive')")   # registered before the cell's own code
        assert codes[-1] == D.FINAL and sum('runtime.unassign()' in c for c in codes) == 1
        install = next(c for c in codes if 'UV_BOOTSTRAP_CODE' in c)
        assert "    if name.startswith('UV_') or name.startswith('TPAMI_PILOT_'): ENV.pop(name)\n" in install
        heads = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']
        assert heads[-2] == '## 8. 释放运行时（导出完成后自动断开，不再消耗计算单元）' and 'TPAMI domain session completed' in heads[-1]
        assert '运行时自动断开' in heads[0] and 'A100-SXM4-40GB 和 A100-SXM4-80GB 都可以' in heads[0]
        assert '回存没有成功，运行时会保持连接' in heads[0]
        export = next(i for i, c in enumerate(codes) if "print('TPAMI domain session completed:', SESSION, RUN_ID)" in c)
        assert export == len(codes) - 2                                  # the release runs after the export
