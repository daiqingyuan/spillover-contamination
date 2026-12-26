"""Tests of scripts/record_prevalence_rules_amendment_b_registration_v01.py on a copy of the files it reads (the project itself
is never changed), with fictitious read-backs: the record is written once and verified; it is refused when an archived file,
a revision, a registered text, the state, the order, the URL, the number of registrations, the package or the amended files
do not match."""
import hashlib
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amend_prevalence_rules_b_v01 as AMB  # noqa: E402
import amend_prevalence_rules_v01 as AM  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_amendment_a_registration_v01 as RA  # noqa: E402
import record_prevalence_rules_amendment_b_registration_v01 as RB  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

# fictitious times after the amendment record
CREATED = datetime.fromisoformat(json.loads((FZ.ROOT / AMB.RECORD).read_text(encoding='utf-8'))['created_utc'])
NOW = CREATED + timedelta(hours=2)


def project(tmp_path):
    root = tmp_path / 'project'
    rec = json.loads((FZ.ROOT / AMB.RECORD).read_text(encoding='utf-8'))
    a = json.loads((FZ.ROOT / AM.RECORD).read_text(encoding='utf-8'))
    paths = ({AMB.RECORD, AM.RECORD, RA.REGISTRATION, REG.REGISTRATION, a['amends']['freeze_record']['path']}
             | set(rec['unchanged']) | set(rec['texts']) | set(rec['as_amended_a']) | set(rec['scripts']) | set(rec['tests'])
             | set(RB.LOCAL))
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FZ.ROOT / p, root / p)
    return root


def readback(root, **change):
    sha = lambda p: hashlib.sha256((root / p).read_bytes()).hexdigest()
    sections = REG.text_sections(root / f'{RB.ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
    rb = dict(url='https://osf.io/abcde', registered_utc=(CREATED + timedelta(hours=1)).isoformat(),
              read_back_utc=(CREATED + timedelta(hours=1, minutes=5)).isoformat(), embargo_end='2028-11-30', state=dict(REG.STATE),
              registration_type='Open-Ended Registration', registrations_in_project=RB.REGISTRATIONS_IN_PROJECT,
              files={n: dict(sha256=sha(p), size=(root / p).stat().st_size, versions=1) for n, p in RB.ARCHIVED.items()},
              text={k: dict(sha256=RB.text_sha(s), chars=len(s)) for k, s in sections.items()},
              source='fictitious read-back', data_access_statement='fictitious statement', metadata=dict(license='fictitious'))
    rb.update(change)
    return rb


def test_record_written_once_and_verified(tmp_path):
    root = project(tmp_path)
    rec = RB.record(root, readback(root), now=NOW)
    assert rec['registration_url'] == 'https://osf.io/abcde' and rec['addendum'] == 'thirteenth'
    assert rec['amends'] == 'https://osf.io/y42m7' and set(rec['amended']) == set(AMB.AMENDED)
    assert set(rec['files']) == set(RB.LOCAL)
    assert RB.verify_registered(root)['url'] == 'https://osf.io/abcde'
    with pytest.raises(FZ.FreezeError, match='exists'):
        RB.record(root, readback(root), now=NOW)
    with open(root / RB.ARCHIVED['README.md'], 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZ.FreezeError, match='Registered files changed'):
        RB.verify_registered(root)


def _wrong(root, case):
    rb = readback(root)
    if case == 'zip':
        rb['files'][RB.ZIP_NAME]['sha256'] = '0' * 64
    elif case == 'revisions':
        rb['files']['README.md']['versions'] = 2
    elif case == 'text':
        rb['text']['summary']['sha256'] = '0' * 64
    elif case == 'state':
        rb['state']['pending_registration_approval'] = True
    elif case == 'order':
        rb['registered_utc'] = (CREATED - timedelta(hours=1)).isoformat()
    elif case == 'url':
        rb['url'] = 'https://osf.io/ABCDE'
    elif case == 'rules_url':
        rb['url'] = 'https://osf.io/9e4ng'
    elif case == 'a_url':
        rb['url'] = 'https://osf.io/y42m7'
    elif case == 'count':
        rb['registrations_in_project'] = 13
    elif case == 'package':
        p = root / f'{RB.ADDENDUM}/MANIFEST.json'
        m = json.loads(p.read_text(encoding='utf-8'))
        m['zip']['sha256'] = '0' * 64
        p.write_text(json.dumps(m), encoding='utf-8')
    elif case == 'amended':
        with open(root / AMB.AMENDED[0], 'a', encoding='utf-8') as f:
            f.write('\n')
    return rb


@pytest.mark.parametrize('case, message', [
    ('zip', 'Archived files differ'), ('revisions', 'more than one revision'), ('text', 'registered texts differ'),
    ('state', 'not read back as approved'), ('order', 'Order required'), ('url', 'URL of the OSF registration'),
    ('rules_url', 'registration of the rules'), ('a_url', 'of amendment A'), ('count', 'registrations in the project'),
    ('package', 'not the one built'), ('amended', 'Changed since amendment B')])
def test_refused(tmp_path, case, message):
    root = project(tmp_path)
    rb = _wrong(root, case)
    with pytest.raises(FZ.FreezeError, match=message):
        RB.record(root, rb, now=NOW)
    assert not (root / RB.REGISTRATION).exists()
