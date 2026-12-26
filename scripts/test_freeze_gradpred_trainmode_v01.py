# Public copy (2026-12-23); the original, SHA-256 9d41358610cdb64555790ce7dba0623ea0738502a15be6966463ec4c2e4bec79, is not part of this release.
# Internal remarks are reworded; only such text is changed.
"""Tests of the freeze of the diagnostic E1b (scripts/freeze_gradpred_trainmode_v01.py) on a copy of the recorded files in a
temporary folder, with the design and the runner of the copy as drafts; the import check runs on the project folder (read only).
Run from the project root: python3 -m pytest -q scripts/test_freeze_gradpred_trainmode_v01.py"""
from pathlib import Path
import json, shutil, sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_gradpred_trainmode_v01 as Fz


def draft_design():
    d = json.loads((ROOT / Fz.DESIGN).read_text())
    d.pop('frozen_utc', None)
    d['status'] = 'draft_not_frozen'
    return d


@pytest.fixture
def copy(tmp_path):
    d = draft_design()
    for p in Fz.recorded(d):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / p, tmp_path / p)
    (tmp_path / Fz.DESIGN).write_text(json.dumps(d, indent=1) + '\n')
    runner = (ROOT / Fz.RUNNER).read_text()
    lines = [Fz.PLACEHOLDER if line.startswith('DESIGN_SHA = ') else line for line in runner.splitlines(keepends=True)]
    (tmp_path / Fz.RUNNER).write_text(''.join(lines))
    return tmp_path


def test_the_record_and_the_frozen_design(copy):
    record = Fz.freeze(copy, checks=False)
    d = json.loads((copy / Fz.DESIGN).read_text())
    assert d['status'] == Fz.STATUS and d['frozen_utc'] == record['created_utc'] and record['design_sha256'] == Fz.sha(copy / Fz.DESIGN)
    assert (copy / Fz.RUNNER).read_text().count(Fz.FROZEN_LINE.format(record['design_sha256'])) == 1
    assert list(record['files']) == Fz.recorded(d) and all(record['files'][p] == Fz.sha(copy / p) for p in record['files'])
    assert set(Fz.STUDY) | set(Fz.FROZEN_CODE) | set(Fz.DESIGNS) | set(Fz.DATA) <= set(record['files'])
    assert json.loads((copy / Fz.RECORD).read_text()) == record
    with pytest.raises(RuntimeError, match='exists'):
        Fz.freeze(copy, checks=False)


@pytest.mark.parametrize('later', Fz.LATER)
def test_refused_when_something_of_the_diagnostic_exists(copy, later):
    (copy / later).parent.mkdir(parents=True, exist_ok=True)
    (copy / later).write_text('x')
    with pytest.raises(RuntimeError, match='exists already'):
        Fz.freeze(copy, checks=False)
    assert not (copy / Fz.RECORD).exists()


def test_refused_for_a_frozen_design_or_a_runner_without_the_placeholder(copy):
    runner = (copy / Fz.RUNNER).read_text()
    (copy / Fz.RUNNER).write_text(runner.replace(Fz.PLACEHOLDER, "DESIGN_SHA = '0'\n"))
    with pytest.raises(RuntimeError, match='placeholder'):
        Fz.freeze(copy, checks=False)
    d = draft_design()
    d['status'] = 'frozen_x'
    (copy / Fz.DESIGN).write_text(json.dumps(d))
    with pytest.raises(RuntimeError, match='not the draft'):
        Fz.freeze(copy, checks=False)


def test_refused_for_a_word_that_registered_files_must_not_contain(copy):
    p = copy / 'protocol/GRADPRED_TRAINMODE_DESIGN_DRAFT_v01.md'
    p.write_text(p.read_text() + '\n<a word ' + 'on the list of the check>\n')
    with pytest.raises(RuntimeError, match='contains'):
        Fz.freeze(copy, checks=False)


def test_every_imported_module_is_recorded():
    assert set(Fz.imported(ROOT)) <= set(Fz.recorded(draft_design()))
