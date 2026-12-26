"""Tests of the freeze step of the from-scratch pretraining control (draft), on a copy of the files it reads."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_pretrain_scratch_v01 as F


def copy_tree(tmp):
    d = json.loads((F.ROOT / F.DESIGN).read_text())
    files = (F.DESIGN, F.RUNNER, F.TEXT, d['corpus']['plan'], d['worlds']['pack'] + '/manifest.json', d['worlds']['pack'] + '/worlds_v01.npz') + F.SCRIPTS + F.TESTS + F.BASE
    for rel in files:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(F.ROOT / rel, tmp / rel)
    return tmp


def test_freeze_pins_the_design_in_the_runner_and_records_the_files(tmp_path):
    root = copy_tree(tmp_path)
    if json.loads((root / F.DESIGN).read_text())['status'] != 'draft':
        pytest.skip('the project design is frozen already')
    rec = F.freeze(root, now='2026-11-22T00:00:00+00:00')
    d = json.loads((root / F.DESIGN).read_text())
    assert d['status'] == F.STATUS and d['frozen_utc'] == '2026-11-22T00:00:00+00:00' and F.sha(root / F.DESIGN) == rec['design']['sha256']
    runner = (root / F.RUNNER).read_text()
    assert f"DESIGN_SHA = '{rec['design']['sha256']}'" in runner and F.RUNNER_LINE not in runner and F.sha(root / F.RUNNER) == rec['runner']['sha256']
    assert set(rec['scripts']) == set(F.SCRIPTS) and set(rec['tests']) == set(F.TESTS) and rec['corpus']['digest'] == d['corpus']['digest']
    assert json.loads((root / F.RECORD).read_text()) == rec
    with pytest.raises(RuntimeError, match='Already frozen'):
        F.freeze(root)


@pytest.mark.parametrize('case', ['choice', 'registration', 'evidence_session', 'pack', 'plan', 'layout', 'missing'])
def test_freeze_refusals(tmp_path, case):
    root = copy_tree(tmp_path)
    if json.loads((root / F.DESIGN).read_text())['status'] != 'draft':
        pytest.skip('the project design is frozen already')
    d = json.loads((root / F.DESIGN).read_text())
    if case == 'choice':
        (root / 'protocol/pretrain_scratch_pilot_choice_v01.json').write_text('{}')
    elif case == 'registration':
        (root / 'protocol/pretrain_scratch_osf_registration_v01.json').write_text('{}')
    elif case == 'evidence_session':
        (root / 'evidence/pretrain_scratch_v01/sessions').mkdir(parents=True)
        (root / 'evidence/pretrain_scratch_v01/sessions/pilot_r10_verification.json').write_text(json.dumps(dict(evidence=True)))
    elif case == 'pack':
        with open(root / d['worlds']['pack'] / 'worlds_v01.npz', 'ab') as f:
            f.write(b'x')
    elif case == 'plan':
        (root / d['corpus']['plan']).write_text((root / d['corpus']['plan']).read_text() + '\n')
    elif case == 'layout':
        (root / F.DESIGN).write_text(json.dumps(d))
    elif case == 'missing':
        (root / F.TESTS[0]).rename(root / 'gone.py')
    before = (root / F.RUNNER).read_text()
    with pytest.raises(RuntimeError):
        F.freeze(root)
    assert (root / F.RUNNER).read_text() == before and not (root / F.RECORD).exists()


def test_a_rehearsal_record_does_not_block_the_freeze(tmp_path):
    root = copy_tree(tmp_path)
    if json.loads((root / F.DESIGN).read_text())['status'] != 'draft':
        pytest.skip('the project design is frozen already')
    (root / 'evidence/pretrain_scratch_v01/sessions').mkdir(parents=True)
    (root / 'evidence/pretrain_scratch_v01/sessions/rehearsal_verification.json').write_text(json.dumps(dict(evidence=False)))
    rec = F.freeze(root)
    assert list(rec['state_at_freeze']['rehearsal']) == ['evidence/pretrain_scratch_v01/sessions/rehearsal_verification.json']
