"""Tests of scripts/amend_prevalence_rules_b_v01.py on a copy of the files it reads (the project itself is never changed):
the record is written once and verified; it is refused when an as-amended-A copy, a text or test of amendment A, a script
not amended or the recomputation does not match, when a script is not amended, or when the test log is stale."""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amend_prevalence_rules_b_v01 as AMB  # noqa: E402
import amend_prevalence_rules_v01 as AM  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_amendment_a_registration_v01 as RA  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

NOW = datetime(2026, 11, 23, 22, 0, tzinfo=timezone.utc)


def project(tmp_path):
    root = tmp_path / 'project'
    a = json.loads((FZ.ROOT / AM.RECORD).read_text(encoding='utf-8'))
    paths = ({FZ.RECORD, REG.REGISTRATION, RA.REGISTRATION, AM.RECORD, AMB.TEXT, AMB.TEXT_EN} | set(a['unchanged'])
             | set(a['texts']) | set(a['tests']) | set(AMB.TESTED)
             | {f'{AMB.AS_AMENDED_A}/{Path(p).name}' for p in AMB.AMENDED + AMB.AMENDED_TESTS})
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FZ.ROOT / p, root / p)
    rec = dict(scripts={p: FZ.file_sha(root / p) for p in AMB.AMENDED}, compared=3, different=0)
    (root / AMB.RECOMPUTE).write_text(json.dumps(rec), encoding='utf-8')
    log = '# fictitious log\n' + ''.join(f'   {FZ.file_sha(root / p)}  {p}\n' for p in AMB.TESTED) + 'PASSED a\n3 passed in 0.10s\n'
    (root / AMB.TEST_LOG).write_text(log, encoding='utf-8')
    return root


def test_amend_b_once_and_verify(tmp_path):
    root = project(tmp_path)
    rec = AMB.amend_b(root, now=NOW)
    assert set(rec['scripts']) == set(AMB.AMENDED) and all(v['amended_a'] != v['amended_b'] for v in rec['scripts'].values())
    assert AMB.verify_amended_b(root)['record'] == AMB.RECORD
    with pytest.raises(FZ.FreezeError, match='exists'):
        AMB.amend_b(root, now=NOW)
    for p in (AMB.AMENDED[0], AMB.TEXT, f'{AMB.AS_AMENDED_A}/prevalence_run_v01.py', 'scripts/prevalence_rules_v01.py', AM.TEXT):
        q = tmp_path / 'saved'
        shutil.copy2(root / p, q)
        with open(root / p, 'a', encoding='utf-8') as f:
            f.write('\n')
        with pytest.raises(FZ.FreezeError, match='Changed since'):
            AMB.verify_amended_b(root)
        shutil.copy2(q, root / p)
    assert AMB.verify_amended_b(root)


def _append(root, p):
    with open(root / p, 'a', encoding='utf-8') as f:
        f.write('\n')


@pytest.mark.parametrize('case, message', [
    ('as_amended_a', 'as-amended-A copies'), ('text_a', 'Changed since amendment A'), ('not_amended', 'Not amended'),
    ('stale_log', 'does not list these files'), ('recompute', 'recomputation'), ('no_registration', 'Not registered'),
    ('record_a', 'not the registered one')])
def test_refused(tmp_path, case, message):
    root = project(tmp_path)
    if case == 'as_amended_a':
        _append(root, f'{AMB.AS_AMENDED_A}/prevalence_engine_v01.py')
    elif case == 'text_a':
        _append(root, AM.TEXT)
    elif case == 'not_amended':
        shutil.copy2(root / f'{AMB.AS_AMENDED_A}/prevalence_run_v01.py', root / 'scripts/prevalence_run_v01.py')
    elif case == 'stale_log':
        _append(root, AMB.NEW_TESTS[0])
    elif case == 'recompute':
        rec = json.loads((root / AMB.RECOMPUTE).read_text(encoding='utf-8'))
        (root / AMB.RECOMPUTE).write_text(json.dumps(dict(rec, different=1)), encoding='utf-8')
    elif case == 'no_registration':
        (root / RA.REGISTRATION).rename(root / 'gone.json')
    elif case == 'record_a':
        _append(root, AM.RECORD)
    with pytest.raises(FZ.FreezeError, match=message):
        AMB.amend_b(root, now=NOW)
    assert not (root / AMB.RECORD).exists()
