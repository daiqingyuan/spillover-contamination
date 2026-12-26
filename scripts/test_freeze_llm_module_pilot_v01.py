"""Tests of scripts/freeze_llm_module_pilot_v01.py in a temporary project with a copy of the pilot worlds."""
import json, os, shutil, subprocess, sys

import pytest

import freeze_llm_module_pilot_v01 as F

NOW = '2026-11-12T00:00:00+00:00'
WORLDS = 'data/llm_module_v01/pilot/worlds'


def draft():
    return not (F.ROOT / F.RECORD).exists()


def ready():
    return (F.ROOT / WORLDS / 'manifest.json').is_file()


def project(tmp_path):
    root = tmp_path / 'project'
    for rel in (F.DESIGN, F.RUNNER, F.VERIFIER, F.ANALYSIS, F.SCORER) + F.OTHERS:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(F.ROOT / rel, root / rel)
    shutil.copytree(F.ROOT / WORLDS, root / WORLDS)
    return root


@pytest.mark.skipif(not ready(), reason='the pilot worlds are not built')
def test_freeze_and_the_frozen_runner(tmp_path):
    if not draft():
        rec = json.loads((F.ROOT / F.RECORD).read_text())
        assert rec['design']['sha256'] == F.sha(F.ROOT / F.DESIGN) and rec['runner_sha256'] == F.sha(F.ROOT / F.RUNNER)
        assert rec['verifier_sha256'] == F.sha(F.ROOT / F.VERIFIER) and rec['analysis_sha256'] == F.sha(F.ROOT / F.ANALYSIS)
        return
    root = project(tmp_path)
    rec = F.freeze(root, now=NOW)
    design = json.loads((root / F.DESIGN).read_text())
    assert design['status'] == 'frozen_before_pilot_training' and design['input_pins'] == dict(worlds_manifest_sha256=F.sha(root / WORLDS / 'manifest.json'))
    assert rec['design']['sha256'] == F.sha(root / F.DESIGN) and rec['runner_sha256'] == F.sha(root / F.RUNNER) and rec['worlds']['worlds'] == 8
    assert rec['verifier_sha256'] == F.sha(root / F.VERIFIER) and rec['analysis_sha256'] == F.sha(root / F.ANALYSIS) and rec['scorer_sha256'] == F.sha(root / F.SCORER)
    assert rec['files'] == {p: F.sha(root / p) for p in F.OTHERS} and f"DESIGN_SHA = '{rec['design']['sha256']}'" in (root / F.RUNNER).read_text()
    env = {k: v for k, v in os.environ.items() if k not in ('LLM_PILOT_TEST', 'LLM_PILOT_REHEARSAL')}
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    cmd = [sys.executable, str(root / F.RUNNER), '--session', 'granite4_1b_pilot', '--list']
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-800:]
    jobs = json.loads(p.stdout)
    assert len(jobs) == 1 + 8 + 20 + 1 + 16 and jobs[0]['id'] == 'gate_granite4_1b' and jobs[-1]['id'] == 'train_granite4_1b_pilot_08_Q_sel'
    code = ('import json, build_llm_module_pilot_colab_v01 as L\n'
            'payload, notebooks, manifest, instructions, names = L.build(False)\n'
            'print(manifest["mode"], manifest["design_frozen"], len(notebooks), len(manifest["files"]))')
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, cwd=str(root / 'scripts'))
    assert p.returncode == 0 and p.stdout.split() == ['pilot', 'True', '3', '20'], p.stderr[-800:]
    target = root / WORLDS / 'manifest.json'
    target.write_text(target.read_text() + ' ')
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert p.returncode != 0 and 'worlds manifest differs from the pin' in p.stderr
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(root, now=NOW)


@pytest.mark.skipif(not ready(), reason='the pilot worlds are not built')
def test_refusals(tmp_path):
    if not draft():
        return
    root = project(tmp_path / 'a')
    (root / 'evidence/llm_module_v01/pilot').mkdir(parents=True)
    with pytest.raises(RuntimeError, match='precedes the pilot bundle and every pilot result'):
        F.freeze(root, now=NOW)
    root = project(tmp_path / 'b')
    path = root / WORLDS / 'pilot_03/arrays.npz'
    path.write_bytes(path.read_bytes() + b'0')
    with pytest.raises(RuntimeError, match='world file differs'):
        F.freeze(root, now=NOW)
    root = project(tmp_path / 'c')
    man = json.loads((root / WORLDS / 'manifest.json').read_text())
    (root / WORLDS / 'manifest.json').write_text(json.dumps(dict(man, mode='test')))
    with pytest.raises(RuntimeError, match='not the pilot worlds of the frozen worlds design'):
        F.freeze(root, now=NOW)
    root = project(tmp_path / 'd')
    d = json.loads((root / F.DESIGN).read_text())
    (root / F.DESIGN).write_text(json.dumps(dict(d, status='frozen')))
    with pytest.raises(RuntimeError, match='not a draft'):
        F.freeze(root, now=NOW)
    assert not (root / F.RECORD).exists() and 'DESIGN_SHA = None' in (root / F.RUNNER).read_text()
