"""Tests of scripts/amend_prevalence_rules_v01.py on a copy of the files it reads (the project itself is never changed): the
record is written once and verified; it is refused when an as-frozen copy, a script not amended or a registered file has
changed, when the test log is stale, when outputs of the run exist, without the registration record of the rules, or before
its read-back; verify_amended() notices later changes."""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amend_prevalence_rules_v01 as AM  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

NOW = datetime(2026, 11, 24, 3, 0, tzinfo=timezone.utc)


def project(tmp_path):
    root = tmp_path / 'project'
    fr = json.loads((FZ.ROOT / FZ.RECORD).read_text(encoding='utf-8'))
    reg = json.loads((FZ.ROOT / REG.REGISTRATION).read_text(encoding='utf-8'))
    paths = ({FZ.RECORD, REG.REGISTRATION, fr['text']['path'], fr['text_en']['path'], AM.TEXT, AM.TEXT_EN}
             | set(fr['scripts']) | set(reg['files']) | set(AM.TESTED)
             | {f'{AM.AS_FROZEN}/{Path(p).name}' for p in AM.AMENDED + AM.AMENDED_TESTS})
    for p in paths:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(FZ.ROOT / p, root / p)
    log = '# fictitious log\n' + ''.join(f'   {FZ.file_sha(root / p)}  {p}\n' for p in AM.TESTED) + 'PASSED a\n3 passed in 0.10s\n'
    (root / AM.TEST_LOG).write_text(log, encoding='utf-8')
    return root


def test_amend_once_and_verify(tmp_path):
    root = project(tmp_path)
    rec = AM.amend(root, now=NOW)
    assert set(rec['scripts']) == set(AM.AMENDED) and all(v['frozen'] != v['amended'] for v in rec['scripts'].values())
    assert set(rec['as_frozen']) == {f'{AM.AS_FROZEN}/{Path(p).name}' for p in AM.AMENDED + AM.AMENDED_TESTS}
    assert AM.verify_amended(root)['record'] == AM.RECORD
    with pytest.raises(FZ.FreezeError, match='exists'):
        AM.amend(root, now=NOW)
    for p in (AM.AMENDED[0], AM.TEXT, f'{AM.AS_FROZEN}/prevalence_run_v01.py', 'scripts/prevalence_rules_v01.py'):
        q = tmp_path / 'saved'
        shutil.copy2(root / p, q)
        with open(root / p, 'a', encoding='utf-8') as f:
            f.write('\n')
        with pytest.raises(FZ.FreezeError, match='Changed since'):
            AM.verify_amended(root)
        shutil.copy2(q, root / p)
    assert AM.verify_amended(root)


def _append(root, p):
    with open(root / p, 'a', encoding='utf-8') as f:
        f.write('\n')


@pytest.mark.parametrize('case', ['as_frozen', 'not_amended', 'registered_file', 'stale_log', 'outputs', 'no_registration',
                                  'too_early'])
def test_refused(tmp_path, case):
    root = project(tmp_path)
    now = NOW
    if case == 'as_frozen':
        _append(root, f'{AM.AS_FROZEN}/prevalence_engine_v01.py')
    elif case == 'not_amended':
        _append(root, 'scripts/prevalence_inputs_v01.py')
    elif case == 'registered_file':
        _append(root, 'osf_addendum_prevalence_rules_v01/README.md')
    elif case == 'stale_log':
        _append(root, AM.OWN[0])
    elif case == 'outputs':
        (root / AM.OUTPUTS[0]).mkdir(parents=True)
    elif case == 'no_registration':
        (root / REG.REGISTRATION).unlink()
    elif case == 'too_early':
        now = datetime(2026, 11, 23, 17, 0, tzinfo=timezone.utc)
    with pytest.raises(FZ.FreezeError):
        AM.amend(root, now=now)
    assert not (root / AM.RECORD).exists()
