"""Tests of scripts/record_prevalence_rules_registration_v01.py on a copy of the files it reads (the project itself is never
changed): the record is written once from a read-back that matches; it is refused with archived files or texts that differ,
a state that is not approved and embargoed, a wrong order of times, an invalid URL, or outputs of the run present;
verify_registered() notices later changes."""
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

NOW = datetime(2026, 11, 23, 17, 40, tzinfo=timezone.utc)


AMENDED = ('scripts/prevalence_engine_v01.py', 'scripts/prevalence_run_v01.py')   # amended later (amendment A); the frozen
                                                                                    # versions are kept in as_frozen/


def project(tmp_path):
    root = tmp_path / 'project'
    rec = json.loads((FZ.ROOT / FZ.RECORD).read_text(encoding='utf-8'))
    paths = (FZ.RECORD, rec['text']['path'], rec['text_en']['path']) + tuple(rec['scripts']) + REG.LOCAL
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        src = FZ.ROOT / FZ.EVIDENCE / 'as_frozen' / Path(p).name if p in AMENDED else FZ.ROOT / p
        shutil.copy2(src, root / p)
    return root


def readback(root, **change):
    sha = lambda p: hashlib.sha256((root / p).read_bytes()).hexdigest()
    sections = REG.text_sections(root / f'{REG.ADDENDUM}/OSF_ADDENDUM_TEXT_en.md')
    rb = dict(url='https://osf.io/abcde', registered_utc='2026-11-23T17:29:18.866966+00:00',
              read_back_utc='2026-11-23T17:33:00+00:00', embargo_end='2028-11-30', state=dict(REG.STATE),
              registration_type='Open-Ended Registration', registrations_in_project=12,
              files={n: dict(sha256=sha(p), versions=1) for n, p in REG.ARCHIVED.items()},
              text={k: dict(sha256=hashlib.sha256(s.encode('utf-8')).hexdigest()) for k, s in sections.items()},
              source='test', data_access_statement='test', metadata={})
    rb.update(change)
    return rb


def test_record_written_once_and_verified(tmp_path):
    root = project(tmp_path)
    rec = REG.record(root, readback(root), now=NOW)
    assert rec['registration_url'] == 'https://osf.io/abcde' and rec['addendum'] == 'eleventh'
    assert set(rec['files']) == set(REG.LOCAL) and len(rec['frozen']) == 6
    assert REG.verify_registered(root)['url'] == 'https://osf.io/abcde'
    with pytest.raises(FZ.FreezeError, match='exists'):
        REG.record(root, readback(root), now=NOW)
    with open(root / FZ.SCRIPTS[0], 'a', encoding='utf-8') as f:
        f.write('\n')
    with pytest.raises(FZ.FreezeError, match='changed since the freeze'):
        REG.verify_registered(root)


def test_refused_when_the_read_back_does_not_match(tmp_path):
    root = project(tmp_path)
    bad_files = readback(root)['files']
    bad_files['README.md'] = dict(sha256='0' * 64, versions=1)
    cases = [dict(files=bad_files), dict(state=dict(REG.STATE, pending_withdrawal=True)),
             dict(registered_utc='2026-11-23T17:00:00+00:00'), dict(read_back_utc='2026-11-23T17:20:00+00:00'),
             dict(url='https://example.org/abcde'), dict(text=dict(readback(root)['text'], summary=dict(sha256='0' * 64)))]
    for change in cases:
        with pytest.raises(FZ.FreezeError):
            REG.record(root, readback(root, **change), now=NOW)
    assert not (root / REG.REGISTRATION).exists()
    (root / REG.OUTPUTS[0]).mkdir(parents=True)
    with pytest.raises(FZ.FreezeError, match='Outputs of the run'):
        REG.record(root, readback(root), now=NOW)
