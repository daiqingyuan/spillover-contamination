"""Tests of the bundle builder of the exposure-intensity study. The rehearsal kind is built in memory from the rehearsal
inputs in the project folder (skipped when they are not built); the formal kind needs the freeze. No model."""
import ast, io, json, sys, zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_intensity_wiki_v01 as R
import build_intensity_wiki_colab_v01 as BI


def test_rehearsal_notebooks_and_bundle():
    if not (R.REHEARSAL_INPUTS / 'manifest.json').exists():
        pytest.skip('the rehearsal inputs are not built')
    try:
        outputs, manifest = BI.build('rehearsal')
    finally:
        R.REHEARSAL = False
    names = {p.name: data for p, data in outputs}
    assert manifest['kind'] == 'rehearsal' and manifest['sessions'] == {'chronos2_int_rehearsal': 5, 'timesfm25_int_rehearsal': 6}
    with zipfile.ZipFile(io.BytesIO(names['pretraining_exposure_intensity_wiki_rehearsal_v01.zip'])) as z:
        listed = set(z.namelist())
    for needed in ('scripts/run_intensity_wiki_v01.py', 'scripts/run_tpami_main_wiki_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'protocol/intensity_wiki_design_v01.json',
                   'data/controlled/intensity_wiki_rehearsal_v01/manifest.json', 'data/controlled/intensity_wiki_rehearsal_v01/pilot_01/D/C/train.npz',
                   'data/controlled/tpami_lr_pilot_v01/pilot_01/evaluation.npz'):
        assert 'Pretraining_Exposure_Audit/' + needed in listed, needed
    assert not any('/intensity_wiki_v01/' in n for n in listed)
    for name in ('99_colab_intensity_wiki_chronos2_int_rehearsal_v01.ipynb', '100_colab_intensity_wiki_timesfm25_int_rehearsal_v01.ipynb'):
        nb = json.loads(names[name])
        code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        for src in code:
            ast.parse(src.replace('get_ipython()', 'g()'))
        assert code[0].startswith('SESSION = ') and 'def release_runtime' in code[0] and "events.register('post_run_cell'" in code[0]
        assert code[-1].strip() == "release_runtime('session completed and exported')"
        text = '\n'.join(code)
        assert "INTENSITY_REHEARSAL='1'" in text and 'run_intensity_wiki_v01.py' in text and "RUN_PREFIX = 'intensity_wiki_' + SESSION + '_'" in text
        assert "recorded_nonfinite = r['status'] == 'nonfinite' and job['kind'] == 'train'\n" in text and 'NVIDIA A100-SXM4-80GB' in text
        assert 'TIMEOUTS = dict(chronos2=2700, timesfm25=1500)' in text and 'Intensity session completed' in text
        assert ('Deliberate failure' in text) == name.startswith('100_')
        assert manifest['notebooks'][name] == BI.sha(names[name])


def test_formal_build_needs_the_freeze():
    if R.DESIGN_SHA is None:
        try:
            with pytest.raises(RuntimeError):
                BI.build('formal')
        finally:
            R.REHEARSAL = False


def test_main_grid_files_exist():
    files = BI.main_grid_files()
    assert len(files) == len(set(files)) == 3 + 8 * 3 + 8 * 2
    for rel in files:
        assert (ROOT / rel).is_file(), rel


def test_formal_bundle():
    if R.DESIGN_SHA is None or R.INPUTS_SHA is None:
        pytest.skip('not frozen')
    try:
        outputs, manifest = BI.build('formal')
    finally:
        R.REHEARSAL = False
    names = {p.name: data for p, data in outputs}
    assert manifest['sessions'] == {'chronos2_int_a': 81, 'chronos2_int_b': 81, 'chronos2_int_c': 81, 'chronos2_int_d': 81, 'timesfm25_int_a': 162, 'timesfm25_int_b': 162}
    assert manifest['design_frozen'] is True and manifest['inputs_manifest_sha256'] == R.INPUTS_SHA
    assert sorted(n for n in names if n.endswith('.ipynb')) == sorted(f'{93 + k}_colab_intensity_wiki_{s}_v01.ipynb' for k, s in enumerate(manifest['sessions']))
    with zipfile.ZipFile(io.BytesIO(names['pretraining_exposure_intensity_wiki_v01.zip'])) as z:
        listed = set(z.namelist())
    assert sum('/intensity_wiki_v01/' in n for n in listed) == 433 and not any('rehearsal' in n for n in listed)
    for rel in BI.main_grid_files():
        assert 'Pretraining_Exposure_Audit/' + rel in listed
    for name, data in names.items():
        if name.endswith('.ipynb'):
            code = [''.join(c['source']) for c in json.loads(data)['cells'] if c['cell_type'] == 'code']
            assert 'INTENSITY_REHEARSAL' not in '\n'.join(code) and 'Deliberate failure' not in '\n'.join(code)
            assert code[-1].strip() == "release_runtime('session completed and exported')"
