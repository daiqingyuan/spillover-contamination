"""Tests of the bundle builder of the persistence study. The rehearsal kind is built in memory from the rehearsal inputs in the
project folder (skipped when they are not built); the formal kind needs the freeze. No model."""
import ast, io, json, sys, zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_persistence_wiki_v01 as R
import build_persistence_wiki_colab_v01 as BP


def test_rehearsal_notebooks_and_bundle():
    if not (R.REHEARSAL_INPUTS / 'manifest.json').exists():
        pytest.skip('the rehearsal inputs are not built')
    try:
        outputs, manifest = BP.build('rehearsal')
    finally:
        R.REHEARSAL = False
    names = {p.name: data for p, data in outputs}
    assert manifest['kind'] == 'rehearsal' and manifest['sessions'] == {'chronos2_per_rehearsal': 3, 'timesfm25_per_rehearsal': 4}
    with zipfile.ZipFile(io.BytesIO(names['pretraining_exposure_persistence_wiki_rehearsal_v02.zip'])) as z:
        listed = set(z.namelist())
    for needed in ('scripts/run_persistence_wiki_v01.py', 'scripts/run_tpami_main_wiki_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py',
                   'scripts/controlled_training_cuda_runtime.py', 'scripts/tpami_model_adapters_v01.py', 'protocol/persistence_wiki_design_v01.json',
                   'data/controlled/persistence_wiki_rehearsal_v01/manifest.json', 'data/controlled/persistence_wiki_rehearsal_v01/pilot_01/P/background/train.npz',
                   'data/controlled/persistence_wiki_rehearsal_v01/pilot_01/B/C/schedule.json', 'data/controlled/tpami_lr_pilot_v01/pilot_01/evaluation.npz'):
        assert 'Pretraining_Exposure_Audit/' + needed in listed, needed
    assert not any('/persistence_wiki_v01/' in n for n in listed)
    for name in ('136_colab_persistence_wiki_chronos2_per_rehearsal_v03.ipynb', '137_colab_persistence_wiki_timesfm25_per_rehearsal_v03.ipynb'):
        nb = json.loads(names[name])
        code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        for src in code:
            ast.parse(src.replace('get_ipython()', 'g()'))
        assert code[0].startswith('SESSION = ') and 'def release_runtime' in code[0] and "events.register('post_run_cell'" in code[0]
        assert code[-1].strip() == "release_runtime('session completed and exported')"
        text = '\n'.join(code)
        assert "PERSISTENCE_REHEARSAL='1'" in text and 'run_persistence_wiki_v01.py' in text and "RUN_PREFIX = 'persistence_wiki_' + SESSION + '_v03_'" in text
        assert "recorded_nonfinite = r['status'] == 'nonfinite' and job['kind'] == 'train'\n" in text and 'NVIDIA A100-SXM4-80GB' in text
        assert 'TIMEOUTS = dict(chronos2=3600, timesfm25=1500)' in text and 'Persistence session completed' in text
        assert ('Deliberate failure' in text) == name.startswith('137_')
        intro = ''.join(nb['cells'][0]['source'])
        assert '小时' not in intro and '分钟' not in intro
        assert manifest['notebooks'][name] == BP.sha(names[name])
    instructions = names['START_HERE_PERSISTENCE_WIKI_REHEARSAL_v03.txt'].decode()
    assert '小时' not in instructions and '分钟' not in instructions


def test_formal_build_needs_the_freeze():
    if R.DESIGN_SHA is None:
        try:
            with pytest.raises(RuntimeError):
                BP.build('formal')
        finally:
            R.REHEARSAL = False


def test_formal_bundle():
    if R.DESIGN_SHA is None or R.INPUTS_SHA is None:
        pytest.skip('not frozen')
    try:
        outputs, manifest = BP.build('formal')
    finally:
        R.REHEARSAL = False
    names = {p.name: data for p, data in outputs}
    assert manifest['sessions'] == {'chronos2_per_a': 33, 'chronos2_per_b': 33, 'timesfm25_per_a': 66}
    assert manifest['design_frozen'] is True and manifest['inputs_manifest_sha256'] == R.INPUTS_SHA
    with zipfile.ZipFile(io.BytesIO(names['pretraining_exposure_persistence_wiki_v01.zip'])) as z:
        listed = set(z.namelist())
    assert not any('rehearsal' in n for n in listed)
    for name, data in names.items():
        if name.endswith('.ipynb'):
            code = [''.join(c['source']) for c in json.loads(data)['cells'] if c['cell_type'] == 'code']
            assert 'PERSISTENCE_REHEARSAL' not in '\n'.join(code) and 'Deliberate failure' not in '\n'.join(code)
