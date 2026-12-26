"""Tests of scripts/freeze_llm_module_pilot_worlds_v01.py in a temporary project with a synthetic acquisition."""
import json, shutil, subprocess, sys

import pytest

import freeze_llm_module_pilot_worlds_v01 as F
from test_prepare_llm_module_worlds_v01 import acquisition

NOW = '2026-11-12T00:00:00+00:00'


def draft():
    return not (F.ROOT / F.RECORD).exists()


def project(tmp_path, **kind):
    root = tmp_path / 'project'
    for rel in (F.DESIGN,) + F.SCRIPTS + F.OTHERS:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(F.ROOT / rel, root / rel)
    folder = acquisition(root / 'data/llm_module_v01/pilot/acquisition', **kind)
    report = json.loads((folder / 'report.json').read_text())
    (folder / 'report.json').write_text(json.dumps(dict(report, accepted=dict(pairs=270, background=dict(en=400, de=400)))))
    man = json.loads((folder / 'manifest.json').read_text())
    man['files'] = {n: dict(sha256=F.sha(folder / n)) for n in man['files']}
    (folder / 'manifest.json').write_text(json.dumps(man))
    return root


def test_freeze_and_frozen_scripts(tmp_path):
    if not draft():
        rec = json.loads((F.ROOT / F.RECORD).read_text())
        assert rec['design']['sha256'] == F.sha(F.ROOT / F.DESIGN) and all(F.sha(F.ROOT / rel) == h for rel, h in rec['scripts_sha256'].items())
        return
    root = project(tmp_path)
    rec = F.freeze(root, now=NOW)
    design = json.loads((root / F.DESIGN).read_text())
    folder = root / design['acquisition']['folder']
    assert design['status'] == 'frozen_before_pilot_worlds' and design['acquisition']['manifest_sha256'] == F.sha(folder / 'manifest.json') == rec['acquisition']['manifest_sha256']
    assert rec['design']['sha256'] == F.sha(root / F.DESIGN) and all(F.sha(root / rel) == h for rel, h in rec['scripts_sha256'].items())
    assert all(f"DESIGN_SHA = '{rec['design']['sha256']}'" in (root / rel).read_text() for rel in F.SCRIPTS) and rec['acquisition']['accepted']['pairs'] == 270
    assert rec['files'] == {p: F.sha(root / p) for p in F.OTHERS}
    code = ('import json, numpy as np, prepare_llm_module_worlds_v01 as P, compute_llm_module_similarity_v01 as S\n'
            'from test_prepare_llm_module_worlds_v01 import TOKS\n'
            'd = P.design(); acq = P.ROOT / d["acquisition"]["folder"]\n'
            'embed = lambda texts: np.stack([np.eye(8)[len(t) % 8] for t in texts])\n'
            'sim = S.compute(acq, embed, dict(repo="r"), {})\n'
            '(P.ROOT / d["outputs"]["similarity"]).write_text(json.dumps(sim))\n'
            'man = P.build(acq, P.ROOT / d["outputs"]["similarity"], P.ROOT / "data/llm_module_v01/pilot/worlds", TOKS, {})\n'
            'print(man["mode"], man["design_frozen"], sim["design_frozen"], sim["test"], man["worlds"])')
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=str(root / 'scripts'))
    assert p.returncode == 0 and p.stdout.split() == ['pilot', 'True', 'True', 'False', '4'], p.stderr[-1200:]
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(root, now=NOW)
    (folder / 'manifest.json').write_text((folder / 'manifest.json').read_text() + ' ')        # the pinned manifest changed
    p = subprocess.run([sys.executable, '-c', code.replace('pilot/worlds"', 'pilot/worlds2"')], capture_output=True, text=True, cwd=str(root / 'scripts'))
    assert p.returncode != 0 and 'differs from the pin of the worlds design' in p.stderr


def test_refusals(tmp_path):
    if not draft():
        return
    root = project(tmp_path / 'a', test=True)
    with pytest.raises(RuntimeError, match='not made with the frozen acquisition design, or is a test run'):
        F.freeze(root, now=NOW)
    root = project(tmp_path / 'b')
    folder = root / 'data/llm_module_v01/pilot/acquisition'
    (folder / 'pairs.json').write_text((folder / 'pairs.json').read_text() + ' ')
    with pytest.raises(RuntimeError, match='differs from its manifest'):
        F.freeze(root, now=NOW)
    root = project(tmp_path / 'c')
    (root / 'data/llm_module_v01/pilot/similarity_v01.json').write_text('{}')
    with pytest.raises(RuntimeError, match='precedes the similarity file'):
        F.freeze(root, now=NOW)
    root = project(tmp_path / 'd')
    (root / 'data/llm_module_v01/pilot/acquisition/manifest.json').rename(root / 'data/llm_module_v01/pilot/acquisition/manifest.moved')
    with pytest.raises(RuntimeError, match='not complete'):
        F.freeze(root, now=NOW)
    root = project(tmp_path / 'e')
    d = json.loads((root / F.DESIGN).read_text())
    d['acquisition']['design_sha256'] = '0' * 64
    (root / F.DESIGN).write_text(json.dumps(d))
    with pytest.raises(RuntimeError, match='not the frozen one'):
        F.freeze(root, now=NOW)
    assert not (root / F.RECORD).exists() and all('DESIGN_SHA = None' in (root / rel).read_text() for rel in F.SCRIPTS)
