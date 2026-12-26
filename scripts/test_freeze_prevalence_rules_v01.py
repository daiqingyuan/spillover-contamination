"""Tests of scripts/freeze_prevalence_rules_v01.py on a copy of the files it reads (the project itself is never changed):
the freeze writes the two texts and then the record once, the texts differing from the reviewed drafts only where stated;
it refuses after a freeze, with any path of ABSENT present, with changed drafts or fixed inputs, with a design that is not
frozen, and with a stale or failing test log; verify_frozen() notices later changes."""
import difflib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_design_v01 as FZD  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402

NOW = datetime(2026, 11, 24, 2, 0, tzinfo=timezone.utc)


def write_log(root, summary='120 passed'):
    lines = ['# test log of the copy'] + [f'   {FZ.file_sha(root / p)}  {p}' for p in FZ.TESTED] + summary.split(', ')
    (root / FZ.TEST_LOG).parent.mkdir(parents=True, exist_ok=True)
    (root / FZ.TEST_LOG).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def project(tmp_path):
    """A copy of the files the freeze reads, with a test log written for the copies."""
    root = tmp_path / 'project'
    design = json.loads((FZ.ROOT / FZD.RECORD).read_text(encoding='utf-8'))
    draft = (FZ.ROOT / FZ.DRAFT).read_text(encoding='utf-8')
    paths = ((FZ.DRAFT, FZ.DRAFT_EN, FZD.RECORD) + FZ.TESTED + tuple(design[k]['path'] for k in ('design', 'script', 'text'))
             + tuple(FZ.fixed_inputs(draft)))
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FZ.ROOT / p, root / p)
    write_log(root)
    return root


def changed_lines(a, b):
    return [line for line in difflib.ndiff(a.splitlines(), b.splitlines()) if line[:1] in '+-']


def test_freeze_writes_the_texts_then_the_record(tmp_path):
    root = project(tmp_path)
    rec = FZ.freeze(root, now=NOW)
    zh, en = (root / FZ.TEXT).read_text(encoding='utf-8'), (root / FZ.TEXT_EN).read_text(encoding='utf-8')
    diff = changed_lines((root / FZ.DRAFT).read_text(encoding='utf-8'), zh)
    assert len([d for d in diff if d.startswith('-')]) == 2 and len([d for d in diff if d.startswith('+')]) == 4
    assert '+ # 普遍性研究补登记（冻结版）：序列级判定的实施规则，以及与文档中泄漏标注的比较' in diff
    assert '+ - 2026-11-24：草稿 v03 审定；规则文本（中文和英文）与实施脚本、测试一起冻结。' in diff
    assert len(changed_lines((root / FZ.DRAFT_EN).read_text(encoding='utf-8'), en)) == 2
    assert rec['text']['sha256'] == FZ.file_sha(root / FZ.TEXT) and rec['text_en']['sha256'] == FZ.file_sha(root / FZ.TEXT_EN)
    assert rec['scripts'] == {p: FZ.file_sha(root / p) for p in FZ.SCRIPTS} and len(rec['inputs']) == 23
    assert set(rec['recorded']) == set(FZ.TESTS + FZ.OWN + (FZ.TEST_LOG,)) and rec['absent_at_freeze'] == list(FZ.ABSENT)
    assert rec['decisions'][-1].startswith('2026-11-24: draft v03 approved')
    assert json.loads((root / FZ.RECORD).read_text(encoding='utf-8')) == rec
    assert FZ.verify_frozen(root)['created_utc'] == NOW.isoformat()
    with pytest.raises(FZ.FreezeError, match='frozen once'):
        FZ.freeze(root, now=NOW)


@pytest.mark.parametrize('path', FZ.ABSENT)
def test_refused_once_registered_opened_compared_or_run(tmp_path, path):
    root = project(tmp_path)
    target = root / path
    if target.suffix == '.json':
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{}', encoding='utf-8')
    else:
        target.mkdir(parents=True)
    with pytest.raises(FZ.FreezeError, match='found'):
        FZ.freeze(root, now=NOW)
    assert not (root / FZ.RECORD).exists() and not (root / FZ.TEXT).exists()


def test_refused_with_changed_drafts_inputs_or_an_unfrozen_design(tmp_path):
    root = project(tmp_path)
    with open(root / FZ.DRAFT_EN, 'a', encoding='utf-8') as f:
        f.write(' ')
    with pytest.raises(FZ.FreezeError, match='differ from the reviewed'):
        FZ.freeze(root, now=NOW)
    root = project(tmp_path / 'b')
    inp = sorted(FZ.fixed_inputs((root / FZ.DRAFT).read_text(encoding='utf-8')))[0]
    with open(root / inp, 'ab') as f:
        f.write(b' ')
    with pytest.raises(FZ.FreezeError, match='Fixed inputs differ'):
        FZ.freeze(root, now=NOW)
    root = project(tmp_path / 'c')
    with open(root / FZD.SCRIPT, 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZD.FreezeError, match='changed since the freeze'):
        FZ.freeze(root, now=NOW)


def test_refused_with_a_stale_or_failing_test_log(tmp_path):
    root = project(tmp_path)
    with open(root / FZ.SCRIPTS[1], 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZ.FreezeError, match='run the tests again'):
        FZ.freeze(root, now=NOW)
    write_log(root, summary='118 passed, 2 failed')
    with pytest.raises(FZ.FreezeError, match='passing run'):
        FZ.freeze(root, now=NOW)
    write_log(root)
    assert FZ.freeze(root, now=NOW)['scripts'][FZ.SCRIPTS[1]] == FZ.file_sha(root / FZ.SCRIPTS[1])


def test_verify_frozen_notices_later_changes(tmp_path):
    root = project(tmp_path)
    FZ.freeze(root, now=NOW)
    with open(root / FZ.SCRIPTS[3], 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZ.FreezeError, match='changed since the freeze'):
        FZ.verify_frozen(root)
    root = project(tmp_path / 'b')
    FZ.freeze(root, now=NOW)
    with open(root / FZ.TEXT_EN, 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZ.FreezeError, match='changed since the freeze'):
        FZ.verify_frozen(root)
