"""Tests of scripts/freeze_llm_module_pilot_acquisition_v01.py in a temporary copy of the files it freezes."""
import json, shutil, subprocess, sys

import pytest

import freeze_llm_module_pilot_acquisition_v01 as F

NOW = '2026-11-12T00:00:00+00:00'


def project(tmp_path):
    root = tmp_path / 'project'
    for rel in (F.DESIGN, F.SCRIPT) + F.OTHERS:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(F.ROOT / rel, root / rel)
    return root


def draft():
    return not (F.ROOT / F.RECORD).exists()


def test_freeze(tmp_path):
    if not draft():
        rec = json.loads((F.ROOT / F.RECORD).read_text())
        assert rec['design']['sha256'] == F.sha(F.ROOT / F.DESIGN) and rec['acquisition_script_sha256'] == F.sha(F.ROOT / F.SCRIPT)
        return
    root = project(tmp_path)
    before = {p: F.sha(root / p) for p in F.OTHERS}
    rec = F.freeze(root, now=NOW)
    design = json.loads((root / F.DESIGN).read_text())
    assert design['status'] == 'frozen_before_pilot_acquisition' and design['frozen_utc'] == NOW
    assert rec['design']['sha256'] == F.sha(root / F.DESIGN) and rec['acquisition_script_sha256'] == F.sha(root / F.SCRIPT)
    assert rec['files'] == before == {p: F.sha(root / p) for p in F.OTHERS} and json.loads((root / F.RECORD).read_text()) == rec
    assert f"DESIGN_SHA = '{rec['design']['sha256']}'" in (root / F.SCRIPT).read_text()
    code = 'import acquire_llm_module_pilot_v01 as A; d = A.design(); print(A.DESIGN_SHA == A.file_sha(A.DESIGN), d["status"])'
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=str(root / 'scripts'))
    assert p.returncode == 0 and p.stdout.split() == ['True', 'frozen_before_pilot_acquisition'], p.stderr[-800:]
    (root / F.DESIGN).write_text((root / F.DESIGN).read_text() + ' ')
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=str(root / 'scripts'))
    assert p.returncode != 0 and 'differs from the frozen one' in p.stderr
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(root, now=NOW)


def test_refusals(tmp_path):
    if not draft():
        return
    root = project(tmp_path)
    (root / F.DATA).mkdir(parents=True)
    with pytest.raises(RuntimeError, match='pilot data folder exists'):
        F.freeze(root, now=NOW)
    (root / F.DATA).rmdir()
    (root / F.OTHERS[0]).unlink()
    with pytest.raises(RuntimeError, match='Missing files'):
        F.freeze(root, now=NOW)
    root = project(tmp_path / 'b')
    d = json.loads((root / F.DESIGN).read_text())
    (root / F.DESIGN).write_text(json.dumps(dict(d, status='frozen')))
    with pytest.raises(RuntimeError, match='not a draft'):
        F.freeze(root, now=NOW)
    assert not (root / F.RECORD).exists() and 'DESIGN_SHA = None' in (root / F.SCRIPT).read_text()
