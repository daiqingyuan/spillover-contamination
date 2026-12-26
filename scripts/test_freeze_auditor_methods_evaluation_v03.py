"""Tests of scripts/freeze_auditor_methods_evaluation_v03.py on temporary copies of the files it reads (the project's own files
are only read), including the sequence of the two real freezes: this one, then the station-run freeze
(scripts/freeze_tpami_domain_runs_v01.py) on formal-marked copies of the GHCN 2020 rehearsal worlds standing in for both
domains. Run from the project root."""
import json, os, shutil, sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import freeze_auditor_methods_evaluation_v03 as FZ
import evaluate_auditor_methods_v03 as EV
import freeze_tpami_domain_runs_v01 as F

NOW = datetime(2026, 11, 19, 3, 0, tzinfo=timezone.utc)
REHEARSAL = ROOT / 'data/domains_rehearsal_v01/ghcn_2020_worlds'
STATION_READY = (REHEARSAL / 'manifest.json').exists() and (ROOT / 'protocol/ghcn_freeze_record_v01.json').exists()


def record_case(name, payload):
    """Outputs for the review, written to the file named by AUDITOR_BOUNDARY_OUT when it is set (as in the evaluation tests)."""
    path = os.environ.get('AUDITOR_BOUNDARY_OUT')
    if not path:
        return
    p = Path(path)
    data = json.loads(p.read_text()) if p.exists() else {}
    data[name] = EV.clean(payload)
    p.write_text(json.dumps(data, indent=1, sort_keys=True) + '\n')


def write_log(root, summary='30 passed in 20.00s', boundary_sha=None):
    head = ''.join(f'   {FZ.file_sha(root / p)}  {p}\n' for p in FZ.TESTED)
    b = boundary_sha or FZ.file_sha(root / FZ.BOUNDARY)
    (root / FZ.TEST_LOG).write_text('Tests (synthetic); scripts as tested (SHA-256):\n' + head + '== chunk\n   python3 -m pytest\n'
                                    + summary + f'\n   boundary-case outputs: {b}  {FZ.BOUNDARY}\n')


def add_auditor_files(root, cases=FZ.CASES):
    """The protocol (as the draft), the Chinese draft, every tested file, boundary outputs and a passing test log naming them."""
    for p in (FZ.PROTOCOL, FZ.DRAFT) + FZ.TESTED + FZ.EARLIER:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        if not (root / p).exists():
            shutil.copyfile(ROOT / p, root / p)
    proto = json.loads((root / FZ.PROTOCOL).read_text())
    proto['status'] = 'draft_not_frozen'                      # the copy is the draft also after the project's own freeze
    proto.pop('frozen_utc', None)
    (root / FZ.PROTOCOL).write_text(json.dumps(proto, indent=1))
    (root / FZ.EVIDENCE).mkdir(parents=True, exist_ok=True)
    (root / FZ.BOUNDARY).write_text(json.dumps({c: {'case': c} for c in cases}))
    write_log(root)
    return root


def project(tmp_path, cases=FZ.CASES):
    return add_auditor_files(tmp_path / 'root', cases)


def test_freeze_writes_protocol_and_record_once(tmp_path):
    root = project(tmp_path)
    rec = FZ.freeze(root, NOW)
    proto = json.loads((root / FZ.PROTOCOL).read_text())
    assert proto['status'] == FZ.FROZEN_STATUS and proto['frozen_utc'] == NOW.isoformat()
    assert rec['protocol']['sha256'] == FZ.file_sha(root / FZ.PROTOCOL) and rec['script']['sha256'] == FZ.file_sha(ROOT / FZ.SCRIPT)
    assert rec['dependencies'] == {p: FZ.file_sha(ROOT / p) for p in FZ.DEPENDENCIES}     # PLAN_SHA still the draft line
    assert rec['station_run_freeze_at_this_freeze'] is None
    assert set(rec['recorded']) == set(FZ.TESTS + FZ.OWN + (FZ.TEST_LOG, FZ.BOUNDARY, FZ.DRAFT))
    assert rec['earlier_version'] == {p: FZ.file_sha(ROOT / p) for p in FZ.EARLIER}
    assert json.loads((root / FZ.RECORD).read_text()) == rec
    with pytest.raises(FZ.FreezeError, match='frozen once'):
        FZ.freeze(root, NOW)
    assert EV.verify_frozen(root)['created_utc'] == NOW.isoformat()       # the evaluation accepts the record
    (root / FZ.PROTOCOL).write_text((root / FZ.PROTOCOL).read_text() + ' ')
    with pytest.raises(EV.EvaluationError, match='differs from the freeze record'):
        EV.verify_frozen(root)


def test_freeze_requires_a_passing_log_naming_the_boundary_outputs(tmp_path):
    """Boundary case 7: a failed, erroring or skipping run, boundary outputs other than those the passing run wrote, a stale
    script or a missing case each stop the freeze before anything is written."""
    out = {}
    for name, summary in (('failed', '41 passed, 1 failed in 26.00s'), ('error', '41 passed, 1 error in 26.00s'),
                          ('skipped', '40 passed, 2 skipped in 26.00s'), ('no_summary', '')):
        root = project(tmp_path / name)
        write_log(root, summary=summary)
        with pytest.raises(FZ.FreezeError, match='passing run') as e:
            FZ.freeze(root, NOW)
        out[name] = str(e.value)
    root = project(tmp_path / 'boundary')
    (root / FZ.BOUNDARY).write_text(json.dumps({c: {} for c in FZ.CASES}))        # replaced after the run
    with pytest.raises(FZ.FreezeError, match='not the ones the passing test run wrote') as e:
        FZ.freeze(root, NOW)
    out['boundary_replaced'] = str(e.value)
    root = project(tmp_path / 'stale')
    (root / FZ.SCRIPT).write_text((root / FZ.SCRIPT).read_text() + '\n')
    with pytest.raises(FZ.FreezeError, match='test log does not list') as e:
        FZ.freeze(root, NOW)
    out['stale_script'] = str(e.value)
    root = project(tmp_path / 'cases', cases=FZ.CASES[:-1])
    with pytest.raises(FZ.FreezeError, match='lack a case'):
        FZ.freeze(root, NOW)
    root = project(tmp_path / 'draft')
    proto = json.loads((root / FZ.PROTOCOL).read_text())
    (root / FZ.PROTOCOL).write_text(json.dumps(dict(proto, status='frozen_before_station_gradpred_values')))
    with pytest.raises(FZ.FreezeError, match='not the draft'):
        FZ.freeze(root, NOW)
    for p in tmp_path.iterdir():
        assert not (p / 'root' / FZ.RECORD).exists()
    record_case('7_freeze_refusals', out)


@pytest.mark.parametrize('path', FZ.ABSENT)
def test_freeze_refuses_after_station_data_or_outputs(tmp_path, path):
    root = project(tmp_path)
    target = root / path
    if target.suffix == '.json':
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('{}')
    else:
        target.mkdir(parents=True)
    with pytest.raises(FZ.FreezeError, match='found: ' + path):
        FZ.freeze(root, NOW)
    assert json.loads((root / FZ.PROTOCOL).read_text())['status'] == 'draft_not_frozen' and not (root / FZ.RECORD).exists()


def test_evaluation_refuses_changed_imported_modules(tmp_path):
    root = project(tmp_path)
    rec = FZ.freeze(root, NOW)
    bad = dict(rec, dependencies=dict(rec['dependencies'], **{FZ.DEPENDENCIES[0]: '0' * 64}))
    (root / FZ.RECORD).write_text(json.dumps(bad))
    with pytest.raises(EV.EvaluationError, match='Imported modules differ'):
        EV.verify_frozen(root)


# ---------------------------------------------------------------- the two freezes in their formal order

def station_project(tmp_path):
    """Station-run freeze inputs (scripts/test_freeze_tpami_domain_runs_v01.project: rehearsal stand-ins for both domains,
    stand-in Wikipedia evidence), the real station analysis script and the A-D files; the station worlds moved aside, so the
    A-D freeze sees no world of the second attempt, as at its own freeze."""
    import test_freeze_tpami_domain_runs_v01 as FT
    root = FT.project(tmp_path)
    shutil.copyfile(ROOT / F.ANALYSIS, root / F.ANALYSIS)               # PLAN_SHA = None, as the project has it before the freeze
    add_auditor_files(root)
    aside = tmp_path / 'aside'
    moved = [p for p in FZ.ABSENT if (root / p).exists()]
    for p in moved:
        (aside / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(root / p), str(aside / p))
    return root, aside, moved


def restore(root, aside, moved):
    for p in moved:
        shutil.move(str(aside / p), str(root / p))


def station_draft():
    import test_freeze_tpami_domain_runs_v01 as FT
    return FT.draft_state()


@pytest.mark.skipif(not STATION_READY, reason='GHCN rehearsal worlds or station freeze records not present')
def test_auditor_freeze_then_station_freeze(tmp_path):
    """Boundary case 8: the A-D freeze, then the station-run freeze (which fills PLAN_SHA in the station analysis script):
    the A-D check passes; a change of any other line, made after or before the station-run freeze, a PLAN_SHA that is not
    the station record's, or the pre-freeze script (draft PLAN_SHA line) restored next to the station-run freeze record, is
    refused."""
    if not station_draft():                    # after the project's own station-run freeze: its real state is checked instead
        if (ROOT / FZ.RECORD).exists():
            assert EV.verify_frozen(ROOT)['station_run_freeze'] is not None
        return
    root, aside, moved = station_project(tmp_path / 'a')
    ad = FZ.freeze(root, NOW)
    restore(root, aside, moved)
    draft_script = (root / F.ANALYSIS).read_bytes()                            # the script before the station-run freeze
    st = F.freeze(root, now='2026-11-21T00:00:00+00:00')
    filled = (root / F.ANALYSIS).read_text()
    assert f"PLAN_SHA = '{st['plan_sha256']}'  # frozen domain plan\n" in filled and EV.PLAN_DRAFT_LINE not in filled
    ok = EV.verify_frozen(root)
    assert ok['station_run_freeze']['plan_sha256'] == st['plan_sha256']
    assert EV.template_sha(root)[0] == ad['dependencies'][EV.TEMPLATED]
    after = filled.replace('def subset_mean(', 'def subset_mean_changed(', 1)      # another line changed after the station freeze
    (root / F.ANALYSIS).write_text(after)
    with pytest.raises(EV.EvaluationError, match='station-run freeze record') as e_after:
        EV.verify_frozen(root)
    other = filled.replace(st['plan_sha256'], '0' * 64)                        # PLAN_SHA not the station record's
    (root / F.ANALYSIS).write_text(other)
    with pytest.raises(EV.EvaluationError, match='station-run freeze record') as e_plan:
        EV.verify_frozen(root)
    (root / F.ANALYSIS).write_bytes(draft_script)                              # pre-freeze script restored, station record kept
    with pytest.raises(EV.EvaluationError, match='draft PLAN_SHA line') as e_restored:
        EV.verify_frozen(root)
    (root / F.ANALYSIS).write_text(filled)
    EV.verify_frozen(root)
    root2, aside2, moved2 = station_project(tmp_path / 'b')                   # a change between the two freezes
    FZ.freeze(root2, NOW)
    restore(root2, aside2, moved2)
    text = (root2 / F.ANALYSIS).read_text()
    (root2 / F.ANALYSIS).write_text(text.replace('def subset_mean(', 'def subset_mean_changed(', 1))
    F.freeze(root2, now='2026-11-21T00:00:00+00:00')                          # the station freeze pins the changed file
    with pytest.raises(EV.EvaluationError, match='Imported modules differ') as e_before:
        EV.verify_frozen(root2)
    record_case('8_freeze_sequence', dict(
        auditor_freeze=dict(created_utc=ad['created_utc'], protocol=ad['protocol'], script=ad['script'],
                            analysis_template_sha256=ad['dependencies'][EV.TEMPLATED]),
        station_freeze=dict(created_utc=st['created_utc'], plan_sha256=st['plan_sha256'], analysis_script_sha256=st['analysis_script_sha256']),
        check_after_both_freezes=ok, line_changed_after_station_freeze=str(e_after.value), plan_sha_not_the_records=str(e_plan.value),
        draft_script_restored_with_station_record=str(e_restored.value), line_changed_between_the_freezes=str(e_before.value)))


def test_project_state_before_and_after_the_freeze():
    """Before the freeze the project's protocol is the draft and no record exists; after it, the record matches the files."""
    proto = json.loads((ROOT / FZ.PROTOCOL).read_text())
    impl = proto['implementation']                                    # the protocol names the files the freeze reads and writes
    assert impl['test_log'] == FZ.TEST_LOG and impl['boundary_cases'].startswith(FZ.BOUNDARY + ' (') and impl['freeze_record'] == FZ.RECORD
    assert impl['script'] == FZ.SCRIPT and (impl['tests'], impl['freeze_tests']) == FZ.TESTS and impl['freeze_script'] == FZ.OWN[0]
    if not (ROOT / FZ.RECORD).exists():
        assert proto['status'] == 'draft_not_frozen'
    else:
        rec = json.loads((ROOT / FZ.RECORD).read_text())
        assert proto['status'] == FZ.FROZEN_STATUS and rec['protocol']['sha256'] == FZ.file_sha(ROOT / FZ.PROTOCOL)
        assert EV.verify_frozen(ROOT)['created_utc'] == rec['created_utc']
