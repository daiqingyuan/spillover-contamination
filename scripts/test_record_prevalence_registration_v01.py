"""Tests of scripts/record_prevalence_registration_v01.py on a copy of the files it reads (the project itself is never
changed): the record is written once after the checks; it refuses with a changed download, a wrong order, an existing list
folder, a URL that is not an OSF registration, and a second time; verify_registered() notices later changes."""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_design_v01 as FZ
import record_prevalence_registration_v01 as RG

NOW = datetime(2026, 11, 18, 17, 0, tzinfo=timezone.utc)
ARGS = dict(url='https://osf.io/abcde', registered_utc='2026-11-18T16:19:39.419846+00:00',
            effective_utc='2026-11-18T16:27:28.004000+00:00', embargo_end='2028-11-30')


def project(tmp_path):
    """A copy of the frozen files and of the package; the downloads are copies of the package."""
    root = tmp_path / 'project'
    for p in RG.FROZEN + (RG.ZIP, RG.README):
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FZ.ROOT / p, root / p)
    down = root / RG.ADDENDUM / 'downloaded'
    down.mkdir()
    shutil.copy2(root / RG.ZIP, down / RG.ZIP_NAME)
    shutil.copy2(root / RG.README, down / 'README.md')
    return root, down


def test_the_record_is_written_once_after_the_checks(tmp_path):
    root, down = project(tmp_path)
    rec = RG.record(root, downloaded=down, now=NOW, **ARGS)
    assert rec['files'] == rec['remote_check']['files'] and set(rec['files']) == set(RG.FROZEN) | {RG.ZIP, RG.README}
    assert rec['freeze_record']['sha256'] == FZ.file_sha(root / FZ.RECORD) and 'anonymous' in rec['second_coder']
    assert json.loads((root / RG.REGISTRATION).read_text(encoding='utf-8')) == rec
    assert RG.verify_registered(root)['url'] == ARGS['url']
    with pytest.raises(FZ.FreezeError, match='exists'):
        RG.record(root, downloaded=down, now=NOW, **ARGS)


def test_refused_with_a_changed_download(tmp_path):
    root, down = project(tmp_path)
    with open(down / 'README.md', 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZ.FreezeError, match='differ from the local files'):
        RG.record(root, downloaded=down, now=NOW, **ARGS)
    assert not (root / RG.REGISTRATION).exists()


@pytest.mark.parametrize('field, value', [('registered_utc', '2026-11-18T15:00:00+00:00'),       # before the freeze
                                          ('effective_utc', '2026-11-18T16:00:00+00:00'),        # before the submission
                                          ('effective_utc', '2026-11-18T18:00:00+00:00'),        # after the check
                                          ('effective_utc', '2026-11-18T16:27:28')])             # no UTC offset
def test_refused_with_a_wrong_order(tmp_path, field, value):
    root, down = project(tmp_path)
    with pytest.raises(FZ.FreezeError):
        RG.record(root, downloaded=down, now=NOW, **dict(ARGS, **{field: value}))


def test_refused_once_lists_exist_or_with_another_url(tmp_path):
    root, down = project(tmp_path)
    (root / 'data/prevalence_v01').mkdir(parents=True)
    with pytest.raises(FZ.FreezeError, match='Lists or outputs exist'):
        RG.record(root, downloaded=down, now=NOW, **ARGS)
    root, down = project(tmp_path / 'b')
    for url in ('https://osf.io/abcd', 'http://osf.io/abcde', 'https://example.org/abcde'):
        with pytest.raises(FZ.FreezeError, match='URL'):
            RG.record(root, downloaded=down, now=NOW, **dict(ARGS, url=url))


def test_verify_registered_notices_later_changes(tmp_path):
    root, down = project(tmp_path)
    RG.record(root, downloaded=down, now=NOW, **ARGS)
    original = (root / RG.README).read_bytes()
    (root / RG.README).write_bytes(original + b'\n')
    with pytest.raises(FZ.FreezeError, match='Registered files changed'):
        RG.verify_registered(root)
    (root / RG.README).write_bytes(original)
    (root / FZ.SCRIPT).write_bytes((root / FZ.SCRIPT).read_bytes() + b'\n')
    with pytest.raises(FZ.FreezeError, match='changed since the freeze'):
        RG.verify_registered(root)
