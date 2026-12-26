"""Tests of the freeze of the single-domain amendment (scripts/freeze_single_domain_amendment_v01.py) and of its registration
record (scripts/record_single_domain_registration_v01.py), in temporary projects holding copies of the scripts, a stand-in
amendment draft, a test log and an equivalence result. Run from the project root."""
import json, shutil, sys, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_domain_set_v01 as AM
import formal_launch_v01 as FL
import freeze_single_domain_amendment_v01 as FA
import record_single_domain_registration_v01 as RR

NOW = datetime(2026, 11, 19, 1, 0, tzinfo=timezone.utc)
T = lambda hours: NOW + timedelta(hours=hours)
iso = lambda hours: T(hours).isoformat()
DRAFT = dict(amendment_id='single_domain_amendment_v01', status='draft_not_frozen', title='stand-in')


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))


def write_log(root):
    lines = ['Tests (stand-in); scripts as tested (SHA-256):'] + [f'   {AM.file_sha(root / p)}  {p}' for p in FA.TESTED]
    (root / FA.TEST_LOG).parent.mkdir(parents=True, exist_ok=True)
    (root / FA.TEST_LOG).write_text('\n'.join(lines + ['== chunk 1', '1 passed']) + '\n')


def write_equivalence(root, passed=True):
    write_json(root / FA.EQUIVALENCE, dict(passed=passed, current={Path(p).name: AM.file_sha(root / p) for p in FA.CHANGED}))


def project(tmp_path):
    root = tmp_path / 'project'
    for p in FA.TESTED:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / p, root / p)
    write_json(root / AM.AMENDMENT, DRAFT)
    write_log(root)
    write_equivalence(root)
    return root


def test_freeze_writes_the_frozen_amendment_and_the_record(tmp_path):
    root = project(tmp_path)
    rec = FA.freeze(root, now=NOW)
    amendment = json.loads((root / AM.AMENDMENT).read_text())
    assert amendment['status'] == FA.FROZEN_STATUS and amendment['frozen_utc'] == rec['created_utc'] == NOW.isoformat()
    assert rec['files'] == {p: AM.file_sha(root / p) for p in (AM.AMENDMENT, AM.MODULE, AM.LAUNCH_SCRIPT, AM.GATE_SCRIPT)}
    assert rec['recorded'] == {p: AM.file_sha(root / p) for p in FA.RECORDED}
    with pytest.raises(RuntimeError, match='not registered'):
        AM.amendment_state(root)                                       # frozen; the registration comes next
    with pytest.raises(RuntimeError, match='found: ' + AM.AMENDMENT_RECORD):
        FA.freeze(root, now=T(1))


@pytest.mark.parametrize('change, message', [
    ('launch_record', 'found'), ('launch_log', 'found'), ('registration', 'found'), ('gate_record', 'found'),
    ('usgs_acquisition', 'found'), ('ghcn_worlds', 'found'), ('not_draft', 'not a draft'), ('missing', 'Missing files'),
    ('script_after_the_log', 'test log does not list'), ('test_after_the_log', 'test log does not list'),
    ('changed_after_equivalence', 'equivalence check'), ('equivalence_failed', 'equivalence check')])
def test_freeze_refuses_and_writes_nothing(tmp_path, change, message):
    root = project(tmp_path)
    if change == 'launch_record':
        FL.launch_record(root, NOW)
    elif change == 'launch_log':
        (root / AM.LAUNCH_LOG).parent.mkdir(parents=True, exist_ok=True)
        (root / AM.LAUNCH_LOG).write_text('')
    elif change == 'registration':
        write_json(root / AM.REGISTRATION, {})
    elif change == 'gate_record':
        write_json(root / AM.GATE_RECORD, {})
    elif change == 'usgs_acquisition':
        (root / 'data/domains_v01/usgs/acquisition/raw').mkdir(parents=True)
    elif change == 'ghcn_worlds':
        (root / 'data/domains_v01/ghcn/worlds').mkdir(parents=True)
    elif change == 'not_draft':
        write_json(root / AM.AMENDMENT, dict(DRAFT, status='frozen_before_formal_station_acquisition'))
    elif change == 'missing':
        (root / FA.CHANGED[2]).rename(root / 'moved.py')
    elif change == 'script_after_the_log':
        with open(root / AM.GATE_SCRIPT, 'a') as f:
            f.write('# changed after the tests\n')
    elif change == 'test_after_the_log':
        with open(root / FA.TESTS[0], 'a') as f:
            f.write('# changed after the tests\n')
    elif change == 'changed_after_equivalence':
        with open(root / FA.CHANGED[0], 'a') as f:
            f.write('# changed after the equivalence check\n')
        write_log(root)                                                # the tests ran again, the equivalence check did not
    elif change == 'equivalence_failed':
        write_equivalence(root, passed=False)
    before = (root / AM.AMENDMENT).read_bytes()
    with pytest.raises(RuntimeError, match=message):
        FA.freeze(root, now=NOW)
    assert not (root / AM.AMENDMENT_RECORD).exists() and (root / AM.AMENDMENT).read_bytes() == before


def registered(tmp_path):
    """A frozen project with its addendum (zip with the amendment and its freeze record, README.md) and a folder of the files
    as downloaded from OSF."""
    root = project(tmp_path)
    FA.freeze(root, now=NOW)
    addendum = root / RR.ADDENDUM
    addendum.mkdir()
    with zipfile.ZipFile(addendum / RR.ZIP_NAME, 'w') as z:
        for p in (AM.AMENDMENT, AM.AMENDMENT_RECORD, AM.MODULE):
            z.writestr(p, (root / p).read_bytes())
    (addendum / 'README.md').write_text('# Addendum (stand-in)\n')
    downloaded = tmp_path / 'downloaded'
    downloaded.mkdir()
    for name in (RR.ZIP_NAME, 'README.md'):
        shutil.copyfile(addendum / name, downloaded / name)
    return root, downloaded


def test_registration_record_is_accepted_and_named_by_the_launch_record(tmp_path):
    root, downloaded = registered(tmp_path)
    rec = RR.record(root, 'https://osf.io/abcde', iso(1), iso(2), downloaded, now=T(3))
    assert rec['files'] == rec['remote_check']['files'] and set(rec['files']) == {AM.AMENDMENT, AM.AMENDMENT_RECORD, RR.ZIP, RR.README}
    AM.amendment_state(root)
    launch = FL.launch_record(root, T(4))
    assert launch['registration']['sha256'] == AM.file_sha(root / AM.REGISTRATION) and AM.in_force(root)


@pytest.mark.parametrize('change, message', [
    ('zip_differs', 'differ from the local files'), ('readme_differs', 'differ from the local files'),
    ('amendment_changed', 'differs from its freeze record'), ('url', 'URL of the OSF registration'),
    ('effective_first', 'Order required'), ('registered_before_freeze', 'Order required'), ('effective_later', 'Order required'),
    ('z_time', 'Not a UTC time'), ('launch_record', 'launch record exists'), ('twice', 'exists')])
def test_registration_record_refuses(tmp_path, change, message):
    root, downloaded = registered(tmp_path)
    args = dict(url='https://osf.io/abcde', registered_utc=iso(1), effective_utc=iso(2))
    if change == 'zip_differs':
        with zipfile.ZipFile(downloaded / RR.ZIP_NAME, 'a') as z:
            z.writestr('extra.txt', 'x')
    elif change == 'readme_differs':
        (downloaded / 'README.md').write_text('# other\n')
    elif change == 'amendment_changed':
        with open(root / AM.AMENDMENT, 'a') as f:
            f.write('\n')
    elif change == 'url':
        args['url'] = 'https://osf.io/AB'
    elif change == 'effective_first':
        args['effective_utc'] = iso(0.5)
    elif change == 'registered_before_freeze':
        args['registered_utc'] = iso(-1)
    elif change == 'effective_later':
        args['effective_utc'] = iso(5)                                  # later than the check at hour 3
    elif change == 'z_time':
        args['registered_utc'] = '2026-11-19T02:00:00Z'
    elif change == 'launch_record':
        FL.launch_record(root, T(0.5))                                  # launched before the registration record: names none
    elif change == 'twice':
        RR.record(root, downloaded=downloaded, now=T(3), **args)
    before = (root / AM.REGISTRATION).read_bytes() if (root / AM.REGISTRATION).exists() else None
    with pytest.raises(RuntimeError, match=message):
        RR.record(root, downloaded=downloaded, now=T(3), **args)
    after = (root / AM.REGISTRATION).read_bytes() if (root / AM.REGISTRATION).exists() else None
    assert after == before
