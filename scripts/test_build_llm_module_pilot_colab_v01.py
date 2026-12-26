"""Tests of scripts/build_llm_module_pilot_colab_v01.py: the bundles and notebooks are built in memory; no model is run."""
import ast, io, json, os, subprocess, sys, zipfile

import pytest

import build_llm_module_pilot_colab_v01 as L


def worlds_built():
    return (L.ROOT / 'data/llm_module_v01/pilot/worlds/manifest.json').is_file()


def code_cells(nb_bytes):
    nb = json.loads(nb_bytes)
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'], [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']


@pytest.mark.skipif(not worlds_built(), reason='the pilot worlds are not built')
def test_rehearsal_bundle(tmp_path):
    payload, notebooks, manifest, instructions, names = L.build(True)
    d = json.loads((L.ROOT / L.FILES[0]).read_text())
    assert manifest['mode'] == 'rehearsal' and manifest['zip_sha256'] == L.B.sha(payload) and list(notebooks) == ['70_colab_llm_pilot_rehearsal_v01.ipynb']
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names_in = sorted(z.namelist())
        z.extractall(tmp_path)
    project = tmp_path / 'Pretraining_Exposure_Audit'
    wdir = d['worlds']['folder']
    man = json.loads((project / wdir / 'manifest.json').read_text())
    expected = L.FILES + [f'{wdir}/manifest.json'] + [f'{wdir}/{w}/{n}' for w in man['world_keys'] for n in ('world_metadata.json', 'arrays.npz')]
    assert names_in == sorted('Pretraining_Exposure_Audit/' + p for p in expected + ['SOURCE_CHECKSUMS.json']) and not any('texts.json' in n for n in names_in)
    checks = json.loads((project / 'SOURCE_CHECKSUMS.json').read_text())
    assert checks == manifest['files'] and all(L.B.sha((project / p).read_bytes()) == h for p, h in checks.items())
    code, text = code_cells(notebooks['70_colab_llm_pilot_rehearsal_v01.ipynb'])
    assert len(code) == 6 and all(ast.parse(c) is not None for c in code) and '__' not in ''.join(c for c in code if False)
    assert f"ZIP_NAME, ZIP_SHA = '{names['zip']}', '{manifest['zip_sha256']}'" in code[0] and "RUN_PREFIX = 'llm_pilot_rehearsal_v01_'" in code[0]
    assert "'LLM_PILOT_REHEARSAL': '1'" in code[3] and all(d['families'][f]['files'][n][1] in code[3] for f in d['families'] for n in d['families'][f]['files'])
    assert "SESSIONS = ['qwen3_17b_pilot', 'eurollm_17b_pilot', 'granite4_1b_pilot']" in code[4] and 'CONTINUE_AFTER_A_FAILED_GATE, FAILED_GATES = True, []' in code[4]
    assert 'SCIENCE_STARTED' not in ''.join(code[1:]) and 'LLM pilot rehearsal completed:' in code[5] and L.B.TORCH_SHA in code[2]
    assert all(pkg in code[2] for pkg in L.PACKAGES) and '预演' in text[0] and 'LLM pilot rehearsal completed' in text[-1]
    env = dict(os.environ, LLM_PILOT_REHEARSAL='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('LLM_PILOT_TEST', None)
    for session, gate in (('qwen3_17b_pilot', 'gate_qwen3_17b'), ('granite4_1b_pilot', 'gate_granite4_1b')):      # the bundled runner, rehearsal mode
        p = subprocess.run([sys.executable, str(project / 'scripts/run_llm_module_pilot_v01.py'), '--session', session, '--list'], capture_output=True, text=True, env=env)
        assert p.returncode == 0 and [j['id'] for j in json.loads(p.stdout)] == [gate], p.stderr[-800:]
    env = dict(env, LLM_PILOT_TEST='1')                    # the CPU test mode on the bundled worlds: the gate job itself
    p = subprocess.run([sys.executable, str(project / 'scripts/run_llm_module_pilot_v01.py'), '--session', 'eurollm_17b_pilot', '--job', 'gate_eurollm_17b',
                        '--out', str(tmp_path / 'out'), '--worlds', str(project / wdir)], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-800:]
    r = json.loads((tmp_path / 'out/jobs/gate_eurollm_17b/result.json').read_text())
    assert r['gate_passed'] and r['test_mode'] and r['worlds_manifest_sha256'] == manifest['worlds_manifest_sha256']
    assert names['zip'] in instructions and '70_colab_llm_pilot_rehearsal_v01.ipynb' in instructions


@pytest.mark.skipif(not worlds_built(), reason='the pilot worlds are not built')
def test_pilot_bundle_needs_the_frozen_design(monkeypatch):
    if L.R.DESIGN_SHA is None:
        with pytest.raises(RuntimeError, match='not frozen; only the rehearsal bundle'):
            L.build(False)
        return
    payload, notebooks, manifest, instructions, names = L.build(False)
    d = json.loads((L.ROOT / L.FILES[0]).read_text())
    assert manifest['mode'] == 'pilot' and manifest['design_frozen'] and manifest['worlds_manifest_sha256'] == d['input_pins']['worlds_manifest_sha256']
    assert list(notebooks) == [f'{71 + k}_colab_llm_pilot_{f}_pilot_v01.ipynb' for k, f in enumerate(d['families'])]
    for k, f in enumerate(d['families']):
        code, text = code_cells(notebooks[f'{71 + k}_colab_llm_pilot_{f}_pilot_v01.ipynb'])
        assert len(code) == 7 and all(ast.parse(c) is not None for c in code) and f"SESSIONS = ['{f}_pilot']" in code[4]
        assert 'LLM_PILOT_REHEARSAL' not in code[3].split('JOB_ENV')[1] and 'CONTINUE_AFTER_A_FAILED_GATE, FAILED_GATES = False, []' in code[4]
        assert 'SCIENCE_STARTED' in code[5] and "('passed', 'nonfinite') if job['kind'] == 'train' and job.get('stage') == 'A'" in code[5]
        others = [g for g in d['families'] if g != f]
        assert d['families'][f]['revision'] in code[3] and not any(d['families'][g]['revision'] in code[3] for g in others)


def test_notebook_cells_use_only_defined_tokens():
    for cell in (L.SETUP, L.INSTALL, L.DOWNLOAD, L.GATES, L.JOBS_STAGE, L.EXPORT, L.B.GPU):
        tokens = set(__import__('re').findall(r'__[A-Z][A-Z_]*__', cell))
        assert tokens <= {'__ZIP_NAME__', '__ZIP_SHA__', '__ALLOWED_GPUS__', '__UV_BOOTSTRAP_CODE__', '__CREATE_TRAINING_ENV_CODE__', '__TORCH_PIN__', '__TORCH_SHA__',
                          '__PACKAGES__', '__RUN_PREFIX__', '__MODELS__', '__EXTRA_ENV__', '__SESSIONS__', '__CONTINUE__', '__EXPORT_NAME__', '__DONE__'}
    assert "RUN_PREFIX = __RUN_PREFIX__" in L.SETUP and "PY['newfam']" not in L.DOWNLOAD and 'tpami_lr_pilot' not in L.EXPORT and 'tpami_lr_pilot' not in L.SETUP
