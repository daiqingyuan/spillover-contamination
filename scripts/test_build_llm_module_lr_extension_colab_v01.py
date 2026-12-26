"""Tests of scripts/build_llm_module_lr_extension_colab_v01.py: the bundle and the notebooks are built in memory; no model is run."""
import ast, io, json, os, subprocess, sys, zipfile

import pytest

import build_llm_module_lr_extension_colab_v01 as L

P, B = L.P, L.B


def worlds_built():
    return (L.ROOT / 'data/llm_module_v01/pilot/worlds/manifest.json').is_file()


def code_cells(nb_bytes):
    nb = json.loads(nb_bytes)
    return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code'], [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']


def test_main_requires_the_frozen_design(monkeypatch):
    monkeypatch.setattr(L.X, 'DESIGN_SHA', None)
    with pytest.raises(RuntimeError, match='not frozen; no bundle is built'):
        L.build()
    monkeypatch.setattr(L.X, 'DESIGN_SHA', '0' * 64)
    with pytest.raises(RuntimeError, match='not frozen; no bundle is built'):
        L.build()


@pytest.mark.skipif(not worlds_built(), reason='the pilot worlds are not built')
def test_bundle_and_notebooks(tmp_path):
    payload, notebooks, manifest, instructions = L.build(require_frozen=False)
    x, d = (json.loads((L.ROOT / p).read_text()) for p in (L.EXT_DESIGN, L.PILOT_DESIGN))
    assert manifest['mode'] == 'lr_extension' and manifest['zip_sha256'] == B.sha(payload) and manifest['pilot_design_sha256'] == L.R.DESIGN_SHA
    assert list(notebooks) == [f'{74 + k}_colab_llm_lr_extension_{f}_lrx_v01.ipynb' for k, f in enumerate(d['families'])]
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names_in = sorted(z.namelist())
        z.extractall(tmp_path)
    project = tmp_path / 'Pretraining_Exposure_Audit'
    wdir = d['worlds']['folder']
    expected = L.FILES + [f'{wdir}/manifest.json'] + [f'{wdir}/{w}/{n}' for w in ('pilot_01', 'pilot_02') for n in ('world_metadata.json', 'arrays.npz')]
    assert names_in == sorted('Pretraining_Exposure_Audit/' + p for p in expected + ['SOURCE_CHECKSUMS.json']) and not any('texts.json' in n or 'pilot_03' in n for n in names_in)
    checks = json.loads((project / 'SOURCE_CHECKSUMS.json').read_text())
    assert checks == manifest['files'] and all(B.sha((project / p).read_bytes()) == h for p, h in checks.items())
    assert manifest['worlds_manifest_sha256'] == d['input_pins']['worlds_manifest_sha256'] == x['base']['worlds_manifest_sha256']
    pilot_manifest = json.loads((L.ROOT / 'dist/llm_pilot_bundle_manifest_v01.json').read_text())
    pilot_cells = {k: code_cells((L.ROOT / 'notebooks' / k).read_bytes())[0] for k in pilot_manifest['notebooks']}
    for k, f in enumerate(d['families']):
        session = f + '_lrx'
        code, text = code_cells(notebooks[f'{74 + k}_colab_llm_lr_extension_{session}_v01.ipynb'])
        assert len(code) == 7 and all(ast.parse(c) is not None for c in code) and not __import__('re').findall(r'__[A-Z][A-Z_]*__', ''.join(code[i] for i in (0, 1, 3, 4, 5, 6)))
        assert f"ZIP_NAME, ZIP_SHA = '{L.NAMES['zip']}', '{manifest['zip_sha256']}'" in code[0] and f"RUN_PREFIX = 'llm_lrx_{session}_v01_'" in code[0]
        assert f"SESSIONS = ['{session}']" in code[4] and "RUNNER = PROJECT / 'scripts/run_llm_module_lr_extension_v01.py'" in code[4] and 'run_llm_module_pilot_v01.py' not in code[4]
        assert 'CONTINUE_AFTER_A_FAILED_GATE, FAILED_GATES = False, []' in code[4] and 'SCIENCE_STARTED' in code[5] and 'LLM_PILOT_TEST' not in code[3].split('JOB_ENV')[1]
        assert f'LLM learning-rate extension session {session} completed:' in code[6] and f'llm_lrx_{session}_results' in code[6]
        others = [g for g in d['families'] if g != f]
        assert d['families'][f]['revision'] in code[3] and not any(d['families'][g]['revision'] in code[3] for g in others)
        assert '学习率补充' in text[0] and '2026 年' in text[0] and f'{session} completed' in text[-1]
        pilot = pilot_cells[f'{71 + k}_colab_llm_pilot_{f}_pilot_v01.ipynb']          # the cells of the pilot notebook that ran, apart from names
        assert code[1] == pilot[1] and code[2] == pilot[2] and code[3] == pilot[3] and code[5] == pilot[5]
        assert code[4] == pilot[4].replace('run_llm_module_pilot_v01.py', 'run_llm_module_lr_extension_v01.py').replace(f"['{f}_pilot']", f"['{session}']")
    env = dict(os.environ, LLM_PILOT_TEST='1', PYTHONDONTWRITEBYTECODE='1')         # the bundled runners in the CPU test mode on the bundled worlds
    env.pop('LLM_PILOT_REHEARSAL', None)
    runner = str(project / L.EXT_RUNNER)
    p = subprocess.run([sys.executable, runner, '--session', 'qwen3_17b_lrx', '--list', '--worlds', str(project / wdir)], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-800:]
    jobs = json.loads(p.stdout)
    assert len(jobs) == 13 and jobs[0]['id'] == 'gate_qwen3_17b' and {j['kind'] for j in jobs} == {'gate', 'f_eval', 'train'}
    for job_id in ('gate_qwen3_17b', 'f_eval_qwen3_17b_pilot_02', 'train_qwen3_17b_pilot_02_Z_x1'):
        p = subprocess.run([sys.executable, runner, '--session', 'qwen3_17b_lrx', '--job', job_id, '--out', str(tmp_path / 'out'), '--worlds', str(project / wdir)],
                           capture_output=True, text=True, env=env)
        assert p.returncode == 0, p.stderr[-800:]
        r = json.loads((tmp_path / 'out/jobs' / job_id / 'result.json').read_text())
        assert r['status'] == 'passed' and r['test_mode'] and r['worlds_manifest_sha256'] == manifest['worlds_manifest_sha256'] and r['pilot_runner_sha256'] == checks[L.PILOT_RUNNER]
    assert L.NAMES['zip'] in instructions and all(n in instructions for n in notebooks)


def test_the_cells_are_the_cells_of_the_pilot_builder():
    assert L.GATES != P.GATES and L.GATES.replace('run_llm_module_lr_extension_v01.py', 'run_llm_module_pilot_v01.py') == P.GATES
    src = open(L.__file__).read()
    assert 'P.SETUP, B.GPU, P.INSTALL, P.DOWNLOAD, GATES, P.JOBS_STAGE, P.EXPORT' in src and "r'''" not in src         # no cell text of its own
