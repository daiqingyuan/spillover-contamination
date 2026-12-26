"""Tests of the bundle and notebook builder of the control pretrained from scratch in the streamflow domain (E8). The records
that a formal stage needs (freeze, registration, decision of the pilot) are replaced by stand-in files inside the project tree
for the duration of a test; no file of the project is written."""
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_pretrain_scratch_colab_v01 as B0
import build_pretrain_scratch_usgs_colab_v01 as BU
import run_pretrain_scratch_usgs_v01 as R

ROOT = BU.ROOT
STAND_INS = ('protocol/pretrain_scratch_freeze_record_v01.json', 'protocol/pretrain_scratch_osf_registration_v01.json', 'protocol/pretrain_scratch_pilot_choice_v01.json')

_spec = importlib.util.spec_from_file_location('check_registered_words_v02', ROOT / 'release/check_registered_words_v02.py')
WORDS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WORDS)


@pytest.fixture()
def formal(monkeypatch):
    """The state after the freeze, the registration and a pilot that passed, with records of the registered control as stand-ins."""
    monkeypatch.setattr(R, 'frozen', lambda d: True)
    monkeypatch.setattr(R, 'require_frozen_files', lambda: {})
    monkeypatch.setattr(R, 'require_registration', lambda: {})
    monkeypatch.setattr(R, 'require_pilot_passed', lambda: {})
    for name, rel in zip(('FREEZE_RECORD', 'REGISTRATION', 'PILOT_DECISION'), STAND_INS):
        monkeypatch.setattr(R, name, ROOT / rel)
    return json.loads(R.DESIGN.read_text())


def cells(nb_bytes):
    nb = json.loads(nb_bytes)
    return nb, [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'], [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']


@pytest.mark.parametrize('stage', ['pilot', 'confirmatory'])
def test_bundle_and_notebooks(formal, stage):
    outputs, manifest = BU.build(stage)
    files = {str(p.relative_to(ROOT)): data for p, data in outputs}
    zip_name = f'dist/pretraining_exposure_pretrain_scratch_usgs_{stage}_v01.zip'
    assert zip_name in files and f'dist/pretrain_scratch_usgs_{stage}_bundle_manifest_v01.json' in files and f'dist/START_HERE_PRETRAIN_SCRATCH_USGS_{stage.upper()}_v01.txt' in files
    with zipfile.ZipFile(io.BytesIO(files[zip_name])) as z:
        names = sorted(n.split('/', 1)[1] for n in z.namelist())
    scripts = sorted('scripts/' + n for n in R.SOURCES)
    assert [n for n in names if n.startswith('scripts/')] == scripts and len(scripts) == 5
    assert 'protocol/pretrain_scratch_usgs_design_v01.json' in names and formal['corpus']['plan'] in names
    assert {'data/controlled/pretrain_scratch_usgs_v01/worlds_v01.npz', 'data/controlled/pretrain_scratch_usgs_v01/manifest.json'} <= set(names)
    assert (STAND_INS[2] in names) == (stage == 'confirmatory') and STAND_INS[0] in names and STAND_INS[1] in names
    assert not any(n.startswith(('evidence/', 'data/domains', 'notebooks/', 'paper/')) for n in names)
    sessions = BU.STAGES[stage]['sessions']
    assert list(manifest['sessions']) == list(sessions) and manifest['stage'] == stage and manifest['design_frozen'] is True
    assert all(manifest['files'][s] == R.file_sha(ROOT / s) for s in scripts)
    notebooks = {n: d for n, d in files.items() if n.startswith('notebooks/')}
    assert sorted(notebooks) == sorted(f'notebooks/{BU.STAGES[stage]["first"] + k}_colab_pretrain_scratch_{s}_v01.ipynb' for k, s in enumerate(sessions))
    for k, s in enumerate(sessions):
        nb, code, text = cells(notebooks[f'notebooks/{BU.STAGES[stage]["first"] + k}_colab_pretrain_scratch_{s}_v01.ipynb'])
        joined = '\n'.join(code)
        assert code[0].startswith(f'SESSION = {s!r}\n') and "RUN_PREFIX = 'pretrain_scratch_' + SESSION + '_'" in code[0] and 'def release_runtime(reason):' in code[0]
        assert 'do not rerun' not in joined and 'the session starts again as a new run' in code[0] and 'earlier_runs=' in code[0]
        assert "RUNNER = PROJECT / 'scripts/run_pretrain_scratch_usgs_v01.py'" in joined and 'run_pretrain_scratch_v01.py' not in joined
        assert manifest['zip_sha256'] in code[0] and "('pretrain_scratch_' + SESSION + '_results.tar.xz')" in joined and BU.DONE in joined
        assert code[-1].strip() == "release_runtime('session completed and exported')" and 'hf_hub_download' in joined and 'A100-SXM4-80GB' in joined
        assert len(manifest['sessions'][s]) == len(R.job_list(s, formal)) and s in text[0]
        for source in code:
            compile(source.replace('get_ipython()', 'get_ipython_placeholder()'), s, 'exec')
        assert WORDS.first_hit('\n'.join(text)) is None
    note = files[f'dist/START_HERE_PRETRAIN_SCRATCH_USGS_{stage.upper()}_v01.txt'].decode()
    assert WORDS.first_hit(note) is None and all(n.split('/')[1] in note for n in notebooks) and zip_name.split('/')[1] in note


def test_the_cells_are_those_of_the_registered_builder(formal):
    BU.patch('pilot', formal)
    B = BU.B
    assert B.JOBS_STAGE == B0.JOBS_STAGE.replace('__JOB_TIMEOUT__', '10800') and B.DOWNLOAD == B0.DOWNLOAD.replace('__CORPUS__', repr(B0.corpus_spec(formal))).replace('__MODE__', '')
    assert B.GATES.replace('run_pretrain_scratch_usgs_v01.py', 'run_pretrain_scratch_v01.py') == B0.GATES
    assert B.HEADINGS[1:] == B0.HEADINGS[1:] and tuple(B.ALLOWED_GPUS) == ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB')


def test_formal_stages_need_the_freeze(monkeypatch):
    if R.DESIGN_SHA is None:
        with pytest.raises(RuntimeError, match='Freeze the design first'):
            BU.build('pilot')
    with pytest.raises(RuntimeError, match='pilot or confirmatory'):
        BU.build('rehearsal')
