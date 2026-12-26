"""Tests of scripts/freeze_prevalence_design_v01.py on a copy of the files it reads (the project itself is never changed):
the freeze writes the design and then the record once; it refuses after a freeze, with a list, a coding output or a
registration record present, with a stale or failing test log, with a script whose code differs from the reviewed one, with
changed reviewed copies or review-case outputs, and with a design that is not the draft; verify_frozen() notices later
changes."""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_design_v01 as FZ

NOW = datetime(2026, 11, 18, 16, 0, tzinfo=timezone.utc)


def write_log(root, summary='61 passed, 12 passed'):
    lines = ['# test log of the copy'] + [f'   {FZ.file_sha(root / p)}  {p}' for p in FZ.TESTED] + summary.split(', ')
    (root / FZ.TEST_LOG).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def project(tmp_path):
    """A copy of the files the freeze reads; the design is the reviewed draft; the test log is written for the copies."""
    root = tmp_path / 'project'
    reviewed = [f'{FZ.REVIEWED}/{n}' for n in FZ.REVIEWED_SHA]
    for p in (FZ.TEXT, FZ.REVIEW_CASES) + FZ.TESTED + tuple(reviewed):
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FZ.ROOT / p, root / p)
    shutil.copy2(FZ.ROOT / f'{FZ.REVIEWED}/prevalence_design_v01.json', root / FZ.DESIGN)
    write_log(root)
    return root


def test_freeze_writes_the_design_then_the_record(tmp_path):
    root = project(tmp_path)
    rec = FZ.freeze(root, now=NOW)
    design = json.loads((root / FZ.DESIGN).read_text(encoding='utf-8'))
    assert (design['status'], design['frozen_utc']) == (FZ.FROZEN_STATUS, NOW.isoformat())
    assert rec['design']['sha256'] == FZ.file_sha(root / FZ.DESIGN)
    assert rec['script']['sha256'] == FZ.file_sha(root / FZ.SCRIPT)
    assert rec['script']['reviewed_sha256'] == FZ.REVIEWED_SHA['prevalence_classify_v01.py']
    assert set(rec['recorded']) >= {FZ.TEST_LOG, FZ.REVIEW_CASES, FZ.CASE_SCRIPT} | set(FZ.TESTS) | set(FZ.OWN)
    assert rec['absent_at_freeze'] == list(FZ.ABSENT) and len(rec['decisions']) == 4 and rec['before_any_list_is_opened']
    stored = json.loads((root / FZ.RECORD).read_text(encoding='utf-8'))
    assert stored == rec
    assert FZ.verify_frozen(root)['created_utc'] == NOW.isoformat()
    with pytest.raises(FZ.FreezeError, match='frozen once'):
        FZ.freeze(root, now=NOW)


@pytest.mark.parametrize('path', FZ.ABSENT)
def test_refused_once_lists_outputs_or_the_registration_exist(tmp_path, path):
    root = project(tmp_path)
    target = root / path
    if target.suffix:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{}')
    else:
        target.mkdir(parents=True)
    with pytest.raises(FZ.FreezeError, match='before any corpus or benchmark list'):
        FZ.freeze(root, now=NOW)
    assert not (root / FZ.RECORD).exists()


def test_refused_with_a_stale_or_failing_test_log(tmp_path):
    root = project(tmp_path)
    with open(root / FZ.CASE_SCRIPT, 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZ.FreezeError):                                 # the case script is no longer the reviewed file
        FZ.freeze(root, now=NOW)
    root = project(tmp_path / 'b')
    with open(root / FZ.OWN[0], 'a', encoding='utf-8') as f:
        f.write('\n')                                                  # changed after the log was written
    with pytest.raises(FZ.FreezeError, match='run the tests again'):
        FZ.freeze(root, now=NOW)
    for summary in ('1 failed, 60 passed', '60 passed, 1 skipped', '1 error', ''):
        root = project(tmp_path / f'c{len(summary)}')
        write_log(root, summary)
        with pytest.raises(FZ.FreezeError, match='passing run'):
            FZ.freeze(root, now=NOW)


def test_the_script_may_differ_from_the_reviewed_one_only_in_its_module_docstring(tmp_path):
    root = project(tmp_path)
    text = (root / FZ.SCRIPT).read_text(encoding='utf-8')
    (root / FZ.SCRIPT).write_text(text.replace('DIVERGENCE_SHARE = 0.5', 'DIVERGENCE_SHARE = 0.4', 1), encoding='utf-8')
    write_log(root)
    with pytest.raises(FZ.FreezeError, match='beyond its module docstring'):
        FZ.freeze(root, now=NOW)
    root = project(tmp_path / 'b')
    text = (root / FZ.SCRIPT).read_text(encoding='utf-8')
    (root / FZ.SCRIPT).write_text(text.replace('Every rule is executable.', 'Every rule is executable and frozen.', 1), encoding='utf-8')
    write_log(root)
    assert FZ.freeze(root, now=NOW)['script']['sha256'] == FZ.file_sha(root / FZ.SCRIPT)


def test_refused_with_changed_reviewed_copies_cases_or_design(tmp_path):
    root = project(tmp_path)
    with open(root / FZ.REVIEWED / 'PREVALENCE_DESIGN_DRAFT_v06.md', 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZ.FreezeError, match='reviewed copies'):
        FZ.freeze(root, now=NOW)
    root = project(tmp_path / 'b')
    cases = json.loads((root / FZ.REVIEW_CASES).read_text(encoding='utf-8'))
    cases['scripts']['current']['sha256'] = '0' * 64
    (root / FZ.REVIEW_CASES).write_text(json.dumps(cases), encoding='utf-8')
    with pytest.raises(FZ.FreezeError, match='review-case outputs'):
        FZ.freeze(root, now=NOW)
    root = project(tmp_path / 'c')
    design = json.loads((root / FZ.DESIGN).read_text(encoding='utf-8'))
    design['status'] = 'frozen'
    (root / FZ.DESIGN).write_text(json.dumps(design), encoding='utf-8')
    with pytest.raises(FZ.FreezeError, match='not the draft'):
        FZ.freeze(root, now=NOW)


def test_verify_frozen_notices_later_changes(tmp_path):
    root = project(tmp_path)
    with pytest.raises(FZ.FreezeError, match='no freeze record'):
        FZ.verify_frozen(root)
    FZ.freeze(root, now=NOW)
    for path in (FZ.TEXT, FZ.SCRIPT, FZ.DESIGN):
        original = (root / path).read_bytes()
        (root / path).write_bytes(original + b'\n')
        with pytest.raises(FZ.FreezeError, match='changed since the freeze'):
            FZ.verify_frozen(root)
        (root / path).write_bytes(original)
    assert FZ.verify_frozen(root)['sha256'] == FZ.file_sha(root / FZ.RECORD)
