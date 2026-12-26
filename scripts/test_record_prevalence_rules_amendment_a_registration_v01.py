"""Tests of scripts/record_prevalence_rules_amendment_a_registration_v01.py on a copy of the files it reads (the project itself
is never changed), with fictitious read-backs: the record is written once and verified; it is refused when an archived file,
a revision, a registered text, the state, the order, the URL, the number of registrations, the package, the amended files or
the absence of outputs does not match."""
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amend_prevalence_rules_v01 as AM  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_amendment_a_registration_v01 as RA  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

NOW = datetime(2026, 11, 23, 19, 30, tzinfo=timezone.utc)


def project(tmp_path):
    root = tmp_path / 'project'
    rec = json.loads((FZ.ROOT / AM.RECORD).read_text(encoding='utf-8'))
    paths = ({AM.RECORD, rec['amends']['freeze_record']['path'], rec['amends']['registration_record']['path']}
             | set(rec['unchanged']) | set(rec['texts']) | set(rec['as_frozen']) | set(rec['scripts']) | set(RA.LOCAL))
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        src = FZ.ROOT / FZ.EVIDENCE / 'as_amended_a' / Path(p).name                  # amended again by amendment B
        shutil.copy2(src if p in AM.AMENDED and src.exists() else FZ.ROOT / p, root / p)
    return root


def readback(root, **change):
    sha = lambda p: hashlib.sha256((root / p).read_bytes()).hexdigest()
    sections = REG.text_sections(root / f'{RA.ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
    rb = dict(url='https://osf.io/abcde', registered_utc='2026-11-23T19:20:00+00:00',
              read_back_utc='2026-11-23T19:25:00+00:00', embargo_end='2028-11-30', state=dict(REG.STATE),
              registration_type='Open-Ended Registration', registrations_in_project=RA.REGISTRATIONS_IN_PROJECT,
              files={n: dict(sha256=sha(p), size=(root / p).stat().st_size, versions=1) for n, p in RA.ARCHIVED.items()},
              text={k: dict(sha256=RA.text_sha(s), chars=len(s)) for k, s in sections.items()},
              source='fictitious read-back', data_access_statement='fictitious statement', metadata=dict(license='fictitious'))
    rb.update(change)
    return rb


def test_record_written_once_and_verified(tmp_path):
    root = project(tmp_path)
    rec = RA.record(root, readback(root), now=NOW)
    assert rec['registration_url'] == 'https://osf.io/abcde' and rec['addendum'] == 'twelfth'
    assert rec['amends'] == 'https://osf.io/9e4ng' and set(rec['amended']) == set(AM.AMENDED)
    assert set(rec['files']) == set(RA.LOCAL)
    assert RA.verify_registered(root)['url'] == 'https://osf.io/abcde'
    with pytest.raises(FZ.FreezeError, match='exists'):
        RA.record(root, readback(root), now=NOW)
    with open(root / RA.ARCHIVED['README.md'], 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZ.FreezeError, match='Registered files changed'):
        RA.verify_registered(root)


def _wrong(root, case):
    rb = readback(root)
    if case == 'zip':
        rb['files'][RA.ZIP_NAME]['sha256'] = '0' * 64
    elif case == 'revisions':
        rb['files']['README.md']['versions'] = 2
    elif case == 'text':
        rb['text']['summary']['sha256'] = '0' * 64
    elif case == 'state':
        rb['state']['pending_registration_approval'] = True
    elif case == 'order':
        rb['registered_utc'] = '2026-11-23T18:00:00+00:00'
    elif case == 'url':
        rb['url'] = 'https://osf.io/ABCDE'
    elif case == 'rules_url':
        rb['url'] = 'https://osf.io/9e4ng'
    elif case == 'count':
        rb['registrations_in_project'] = 12
    elif case == 'package':
        p = root / f'{RA.ADDENDUM}/MANIFEST.json'
        m = json.loads(p.read_text(encoding='utf-8'))
        m['zip']['sha256'] = '0' * 64
        p.write_text(json.dumps(m), encoding='utf-8')
    elif case == 'amended':
        with open(root / AM.AMENDED[0], 'a', encoding='utf-8') as f:
            f.write('\n')
    elif case == 'outputs':
        (root / AM.OUTPUTS[0]).mkdir(parents=True)
    return rb


@pytest.mark.parametrize('case, message', [
    ('zip', 'Archived files differ'), ('revisions', 'more than one revision'), ('text', 'registered texts differ'),
    ('state', 'not read back as approved'), ('order', 'Order required'), ('url', 'URL of the OSF registration'),
    ('rules_url', 'registration of the rules'), ('count', 'registrations in the project'),
    ('package', 'not the one built'), ('amended', 'Changed since amendment A'), ('outputs', 'Outputs of the run exist')])
def test_refused(tmp_path, case, message):
    root = project(tmp_path)
    rb = _wrong(root, case)
    with pytest.raises(FZ.FreezeError, match=message):
        RA.record(root, rb, now=NOW)
    assert not (root / RA.REGISTRATION).exists()
