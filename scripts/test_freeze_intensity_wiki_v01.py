"""Test of scripts/freeze_intensity_wiki_v01.py on a copy of the files it needs (the project itself is not touched)."""
import json, shutil, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_intensity_wiki_v01 as F

DATA = ('data/controlled/real_exposure_v01', 'data/controlled/wiki_batch2_v01', 'data/controlled/tpami_lr_pilot_v01')
DRAFT_BUILDER = "DESIGN_SHA = None  # SHA-256 of the frozen design; set at the freeze\n"


def unfrozen(text, lines):
    """The text of a script as it was before the freeze (the project may already be frozen when the test runs)."""
    out = []
    for line in text.splitlines(keepends=True):
        hit = [draft for draft in lines if line.startswith(draft.split(' = ')[0] + " = '")]
        out.append(hit[0] if hit else line)
    return ''.join(out)


@pytest.fixture
def copy(tmp_path):
    root = tmp_path / 'project'
    for rel in (F.DESIGN, F.BUILDER, F.RUNNER, F.BUNDLER) + F.BASE + F.OTHERS:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    d = json.loads((root / F.DESIGN).read_text())
    for pin in [d['base'][k] for k in ('main_grid_design', 'main_grid_freeze_record', 'analysis_plan', 'learning_rate_pilot_result')] + list(d['base']['main_grid_results'].values()):
        (root / pin['path']).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / pin['path'], root / pin['path'])
    for rel in DATA:
        shutil.copytree(ROOT / rel, root / rel)
    d.pop('frozen_utc', None)
    d['status'] = 'draft_not_frozen'
    (root / F.DESIGN).write_text(F.dump(d))
    (root / F.BUILDER).write_text(unfrozen((root / F.BUILDER).read_text(), (F.BUILDER_LINE,)))
    (root / F.RUNNER).write_text(unfrozen((root / F.RUNNER).read_text(), F.RUNNER_LINES))
    return root


def test_freeze_writes_consistent_pins(copy):
    rec = F.freeze(copy, now='2026-11-14T00:00:00+00:00')
    d = json.loads((copy / F.DESIGN).read_text())
    assert d['status'] == F.STATUS and d['frozen_utc'] == '2026-11-14T00:00:00+00:00'
    design_sha, runner = F.sha(copy / F.DESIGN), (copy / F.RUNNER).read_text()
    assert rec['design']['sha256'] == design_sha and f"DESIGN_SHA = '{design_sha}'" in runner and f"DESIGN_SHA = '{design_sha}'" in (copy / F.BUILDER).read_text()
    man_sha = F.sha(copy / F.INPUTS / 'manifest.json')
    assert rec['inputs']['manifest_sha256'] == man_sha and f"INPUTS_SHA = '{man_sha}'" in runner and rec['inputs']['files'] == 432
    assert rec['runner']['sha256'] == F.sha(copy / F.RUNNER) and rec['input_builder']['sha256'] == F.sha(copy / F.BUILDER)
    man = json.loads((copy / F.INPUTS / 'manifest.json').read_text())
    assert man['design_frozen'] is True and man['design_sha256'] == design_sha
    listing = subprocess.run([sys.executable, '-B', str(copy / F.RUNNER), '--session', 'timesfm25_int_b', '--list'], capture_output=True, text=True)
    assert listing.returncode == 0 and len(json.loads(listing.stdout)) == 162
    with pytest.raises(RuntimeError):
        F.freeze(copy)


def test_freeze_refuses_when_inputs_exist(copy):
    (copy / F.INPUTS).mkdir(parents=True)
    with pytest.raises(RuntimeError):
        F.freeze(copy)
    assert json.loads((copy / F.DESIGN).read_text())['status'] == 'draft_not_frozen'


def test_freeze_refuses_a_changed_pin(copy):
    d = json.loads((copy / F.DESIGN).read_text())
    p = copy / d['base']['analysis_plan']['path']
    p.write_text(p.read_text() + ' ')
    with pytest.raises(RuntimeError):
        F.freeze(copy)
    assert not (copy / F.RECORD).exists() and not (copy / F.INPUTS).exists()
