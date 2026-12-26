"""Tests of scripts/build_llm_module_emulation_rehearsal_colab_v01.py: built in memory; the bundled runner in the CPU test mode."""
import ast, io, json, os, subprocess, sys, zipfile

os.environ['LLM_PILOT_TEST'] = '1'            # set before the pilot runner is imported, so that this file can run first in a process

import pytest

import build_llm_module_emulation_rehearsal_colab_v01 as L

P, B = L.P, L.B
READY = (L.ROOT / 'data/llm_module_v01/pilot/worlds/manifest.json').is_file() and (L.ROOT / L.FILES[-1]).is_file()


@pytest.mark.skipif(not READY, reason='the pilot worlds or the selection of the learning rates are not in this copy of the project')
def test_bundle_notebook_and_bundled_runner(tmp_path):
    payload, notebooks, manifest, instructions = L.build()
    d = json.loads((L.ROOT / L.PILOT_DESIGN).read_text())
    wdir = d['worlds']['folder']
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names_in = sorted(z.namelist())
        z.extractall(tmp_path)
    project = tmp_path / 'Pretraining_Exposure_Audit'
    expected = L.FILES + [f'{wdir}/manifest.json', f'{wdir}/pilot_01/world_metadata.json', f'{wdir}/pilot_01/arrays.npz', 'SOURCE_CHECKSUMS.json']
    assert names_in == sorted('Pretraining_Exposure_Audit/' + p for p in expected) and manifest['zip_sha256'] == B.sha(payload) and manifest['not_evidence'] is True
    checks = json.loads((project / 'SOURCE_CHECKSUMS.json').read_text())
    assert checks == manifest['files'] and all(B.sha((project / p).read_bytes()) == h for p, h in checks.items())
    nb = json.loads(notebooks[L.NOTEBOOK])
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    text = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown']
    assert len(code) == 6 and all(ast.parse(c) is not None for c in code) and not __import__('re').findall(r'__[A-Z][A-Z_]*__', ''.join(code[i] for i in (0, 1, 3, 4, 5)))
    assert f"ZIP_NAME, ZIP_SHA = '{L.NAMES['zip']}', '{manifest['zip_sha256']}'" in code[0] and "RUN_PREFIX = 'llm_emu_rehearsal_v01_'" in code[0]
    assert "SESSIONS = ['qwen3_17b_emu_rehearsal', 'eurollm_17b_emu_rehearsal', 'granite4_1b_emu_rehearsal']" in code[4] and 'CONTINUE_AFTER_A_FAILED_GATE, FAILED_GATES = True, []' in code[4]
    assert f"RUNNER = PROJECT / '{L.RUNNER}'" in code[4] and 'run_llm_module_pilot_v01.py' not in code[4] and 'SCIENCE_STARTED' not in ''.join(code[1:])
    assert 'LLM_PILOT_REHEARSAL' not in code[3].split('JOB_ENV')[1] and all(d['families'][f]['revision'] in code[3] for f in d['families'])
    assert 'LLM emulation rehearsal completed:' in code[5] and '不算证据' in text[0] and 'LLM emulation rehearsal completed' in text[-1]
    pilot_rehearsal = json.loads((L.ROOT / 'notebooks/70_colab_llm_pilot_rehearsal_v01.ipynb').read_text())
    old = [''.join(c['source']) for c in pilot_rehearsal['cells'] if c['cell_type'] == 'code']
    assert code[1] == old[1] and code[2] == old[2] and code[3].split('JOB_ENV')[0] == old[3].split('JOB_ENV')[0]          # the cells that ran in the pilot rehearsal
    env = dict(os.environ, LLM_PILOT_TEST='1', PYTHONDONTWRITEBYTECODE='1')
    env.pop('LLM_PILOT_REHEARSAL', None)
    runner = str(project / L.RUNNER)
    p = subprocess.run([sys.executable, runner, '--session', 'eurollm_17b_emu_rehearsal', '--list', '--worlds', str(project / wdir)], capture_output=True, text=True, env=env)
    assert p.returncode == 0 and [j['id'] for j in json.loads(p.stdout)] == ['emu_rehearsal_eurollm_17b'], p.stderr[-800:]
    p = subprocess.run([sys.executable, runner, '--session', 'eurollm_17b_emu_rehearsal', '--job', 'emu_rehearsal_eurollm_17b', '--out', str(tmp_path / 'out'),
                        '--worlds', str(project / wdir)], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-800:]
    r = json.loads((tmp_path / 'out/jobs/emu_rehearsal_eurollm_17b/result.json').read_text())
    assert r['status'] == 'passed' and r['gate_passed'] and r['test_mode'] and r['lr'] == 1e-07 and r['gate']['step0_identical'] and 'differences' in r['gate']
    assert r['worlds_manifest_sha256'] == manifest['worlds_manifest_sha256'] and L.NAMES['zip'] in instructions and L.NOTEBOOK in instructions
