"""Tests of the bundle builder of the diagnostic E1b (scripts/build_gradpred_trainmode_colab_v01.py), built in memory before the
freeze (assemble; build() requires the freeze). No model.
Run from the project root: python3 -m pytest -q scripts/test_build_gradpred_trainmode_colab_v01.py"""
from pathlib import Path
import ast, io, json, sys, zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_gradpred_trainmode_colab_v01 as BT

RT = BT.RT


@pytest.fixture(scope='module')
def built():
    d = RT.design()
    outputs, manifest = BT.assemble(d)
    return d, {p.name: data for p, data in outputs}, manifest, outputs


def test_bundle_holds_the_runner_the_core_and_every_pinned_file(built):
    d, names, manifest, outputs = built
    assert manifest['sessions'] == {'chronos2_tm_a': 17, 'chronos2_tm_b': 17} and manifest['design_sha256'] == RT.DESIGN_SHA
    assert manifest['e1_builder_sha256'] == BT.sha((ROOT / 'scripts/build_gradpred_intensity_colab_v01.py').read_bytes())
    with zipfile.ZipFile(io.BytesIO(names[BT.ZIP_NAME])) as z:
        listed = set(z.namelist())
        checks = json.loads(z.read('Pretraining_Exposure_Audit/SOURCE_CHECKSUMS.json'))
    needed = ['scripts/run_gradpred_trainmode_v01.py', 'scripts/gradpred_core_v01b.py', 'protocol/gradpred_trainmode_design_v01.json',
              'scripts/run_gradpred_intensity_v01.py', 'scripts/gradpred_intensity_inputs_v01.py', 'scripts/gradpred_core_v01a.py', 'scripts/gradpred_core_v01.py',
              'protocol/gradpred_intensity_step0_reference_v01.json', 'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py',
              'data/controlled/intensity_wiki_v01/manifest.json'] + BT.pinned(d)
    for p in needed:
        assert 'Pretraining_Exposure_Audit/' + p in listed, p
        assert checks[p] == BT.sha((ROOT / p).read_bytes()), p
    assert set(checks) == set(manifest['files']) and len(listed) == len(checks) + 1
    assert {p.parent.name for p, _ in outputs} == {'dist', 'notebooks'}


def test_notebooks(built):
    d, names, manifest, _ = built
    for k, (session, worlds) in enumerate(RT.SESSIONS.items()):
        name = f'{141 + k}_colab_gradpred_trainmode_{session}_v01.ipynb'
        nb = json.loads(names[name])
        assert manifest['notebooks'][name] == BT.sha(names[name]) and nb['metadata']['colab']['name'] == name
        code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        for src in code:
            ast.parse(src.replace('get_ipython()', 'g()'))
        assert code[0].startswith(f'SESSION = {session!r}\n') and 'def release_runtime' in code[0]
        assert code[-1].strip() == "release_runtime('session completed and exported')"
        text = '\n'.join(code)
        for needle in ("RUN_PREFIX = 'gradpred_trainmode_' + SESSION + '_'\n", "RUNNER = PROJECT / 'scripts/run_gradpred_trainmode_v01.py'\n",
                       "('gradpred_trainmode_chronos2_gate_' + RUN_ID)", "'--check-inputs'", 'TIMEOUTS = dict(chronos2=3600, timesfm25=3600)',
                       "archive = EXPORT / ('gradpred_trainmode_' + SESSION + '_results.tar.xz')", 'NVIDIA A100-SXM4-80GB',
                       "print('Training-mode emulation session completed:', SESSION, RUN_ID)", repr(manifest['zip_sha256'])):
            assert text.count(needle) == 1, needle
        assert 'gradpred_intensity' not in text and 'run_tpami_main_wiki_v01.py' not in text.split('RUNNER = ')[1].split('\n')[0]
        md = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']
        assert md[0].startswith(f'# {141 + k} Chronos-2 训练模式仿真诊断（E1b）：{worlds[0]}–{worlds[-1]}')
        assert f'共 17 个作业' in md[0] and '## 6. 输入核对，然后运行全部 17 个作业（每完成一个就回存 Drive）' in md
        assert f'runs/gradpred_trainmode_{session}_…/export/' in md[-1] and 'Training-mode emulation session completed' in md[-1]
        assert not any(w in '\n'.join(md) for w in ('小时', '分钟', '预计'))
    instructions = names[BT.INSTRUCTIONS_NAME].decode()
    assert '141_colab_gradpred_trainmode_chronos2_tm_a_v01.ipynb' in instructions and '142_colab_gradpred_trainmode_chronos2_tm_b_v01.ipynb' in instructions
    assert not any(w in instructions for w in ('小时', '分钟', '预计'))


def test_build_needs_the_freeze():
    if RT.DESIGN_SHA is None:
        with pytest.raises(RuntimeError, match='Freeze the design'):
            BT.build()
