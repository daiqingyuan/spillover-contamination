"""Tests of the freeze of the rules of the second attempt of the station domains
(scripts/freeze_station_second_attempt_v01.py) and of their registration record
(scripts/record_station_second_attempt_registration_v01.py), in temporary projects: copies of the scripts, the rules of
the project as a draft with the records of the first attempt replaced by stand-in files, a test log, an equivalence
result, a regression log and stand-in evidence. Nothing of the project is written. Run from the project root."""
import hashlib, json, shutil, sys, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_second_attempt_v01 as SA
import second_attempt_start_v01 as START
import freeze_station_second_attempt_v01 as FR
import record_station_second_attempt_registration_v01 as RR

NOW = datetime(2026, 11, 21, 1, 0, tzinfo=timezone.utc)
T = lambda hours: NOW + timedelta(hours=hours)
iso = lambda hours: T(hours).isoformat()
sha = lambda b: hashlib.sha256(b).hexdigest()
URL = 'https://osf.io/abcde'


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def write_json(path, obj):
    write(path, json.dumps(obj, indent=1) + '\n')


def draft_rules(root):
    """The rules of the project as a draft without an open item; the records of the first attempt are stand-in files of
    the temporary project, named with their SHA-256."""
    rules = json.loads((ROOT / SA.RULES).read_text())
    rules['status'] = 'draft_not_frozen'
    rules.pop('frozen_utc', None)
    rules['ghcn']['blind_condition'].pop('to_record', None)
    fa = rules['first_attempt']
    write_json(root / fa['gate_record']['path'], dict(case=fa['gate_record']['case'], stand_in=True))
    write(root / fa['outcome_record']['path'], 'stand-in outcome record\n')
    write_json(root / fa['launch_record']['path'], dict(stand_in=True))
    for k in ('gate_record', 'outcome_record', 'launch_record'):
        fa[k]['sha256'] = SA.file_sha(root / fa[k]['path'])
    for d in SA.DOMAINS:
        for name in fa[d]['files']:
            write(root / f'data/domains_v01/{d}/acquisition/{name}', f'stand-in {d} {name}\n')
            fa[d]['files'][name] = SA.file_sha(root / f'data/domains_v01/{d}/acquisition/{name}')
    return rules


def write_log(root, summary='61 passed in 1.00s'):
    lines = ['Tests (stand-in); scripts as tested (SHA-256):'] + [f'   {SA.file_sha(root / p)}  {p}' for p in FR.TESTED]
    write(root / FR.TEST_LOG, '\n'.join(lines + ['== run 1', summary]) + '\n')


def write_equivalence(root, passed=True):
    write_json(root / FR.EQUIVALENCE, dict(passed=passed, now={Path(p).name: SA.file_sha(root / p) for p in FR.LATER},
                                           before={Path(p).name: SA.file_sha(root / FR.BEFORE / p) for p in FR.LATER}))


def write_regression(root, summary='   128 passed, 2 skipped in 1.00s'):
    lines = ['Regression (stand-in):'] + [f'   {SA.file_sha(root / p)}  {p}' for p in FR.LATER + (SA.MODULE, 'scripts/station_domains_v02.py')]
    write(root / FR.REGRESSION, '\n'.join(lines + ['== chunk 1', summary]) + '\n')


def write_sums(folder):
    files = sorted(p for p in folder.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
    write(folder / 'SHA256SUMS.txt', ''.join(f'{SA.file_sha(p)}  {p.relative_to(folder)}\n' for p in files))


def project(tmp_path):
    root = tmp_path / 'project'
    for p in tuple(SA.PINNED[1:]) + FR.LATER + FR.TESTS + FR.OWN + FR.DRAFTS:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / p, root / p)
    for p in FR.TEXTS:
        write(root / p, 'stand-in text\n')
    rules = draft_rules(root)
    text = json.dumps(rules, indent=1, ensure_ascii=False) + '\n'
    write(root / SA.RULES, text)
    for cited in set(FR.CITED.findall(text)):                       # every evidence path the rules cite exists
        (root / cited).mkdir(parents=True, exist_ok=True) if cited.endswith('/') or '.' not in Path(cited).name else write(root / cited, 'stand-in\n')
    for p in FR.LATER:                                             # the versions before the change: stand-ins
        write(root / FR.BEFORE / p, '# before the change\n' + (ROOT / p).read_text()[:200])
    write_sums(root / FR.BEFORE)
    write(root / FR.REHEARSAL / 'compare.json', '{}\n')
    write_sums(root / FR.REHEARSAL)
    write_log(root); write_equivalence(root); write_regression(root)
    return root


def state(root):
    return {str(p.relative_to(root)): SA.file_sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def test_freeze_writes_the_frozen_rules_and_the_record(tmp_path):
    root = project(tmp_path)
    before = state(root)
    rec = FR.freeze(root, now=NOW)
    rules = json.loads((root / SA.RULES).read_text())
    assert rules['status'] == FR.FROZEN_STATUS and rules['status'].startswith('frozen') and rules['frozen_utc'] == rec['created_utc'] == NOW.isoformat()
    assert rec['record_id'] == FR.RECORD_ID and rec['files'] == {p: SA.file_sha(root / p) for p in SA.PINNED} and len(rec['files']) == 11
    evidence = [p for p in rec['recorded'] if p.startswith(FR.EVIDENCE + '/')]
    assert all(rec['recorded'][p] == SA.file_sha(root / p) for p in rec['recorded'])
    assert set(FR.LATER + FR.DRAFTS + FR.TESTS + FR.OWN + FR.TEXTS) <= set(rec['recorded'])
    assert {FR.TEST_LOG, FR.EQUIVALENCE, FR.REGRESSION, FR.BEFORE + '/SHA256SUMS.txt', FR.REHEARSAL + '/SHA256SUMS.txt'} <= set(evidence)
    assert rec['first_attempt'] == FR.first_attempt_files(rules) and SA.START_RECORD in rec['absent_at_freeze']
    after = state(root)                                                 # nothing else was written or changed
    assert {p for p in after if after[p] != before.get(p)} == {SA.RULES, SA.FREEZE_RECORD}
    with pytest.raises(RuntimeError, match='not registered'):
        SA.rules_state(root)                                            # frozen; the registration comes next
    with pytest.raises(RuntimeError, match='found: ' + SA.FREEZE_RECORD):
        FR.freeze(root, now=T(1))


def change(path, old=None, new=None):
    path = Path(path)
    s = path.read_text()
    if old is None:
        path.write_text(s + '\n# changed\n')
    else:
        assert s.count(old) >= 1, (path, old)
        path.write_text(s.replace(old, new, 1))


def edit_rules(root, fn):
    rules = json.loads((root / SA.RULES).read_text())
    fn(rules)
    write(root / SA.RULES, json.dumps(rules, indent=1, ensure_ascii=False) + '\n')


CASES = {
    'start record': (lambda r: write_json(r / SA.START_RECORD, {}), 'found: ' + SA.START_RECORD),
    'data of the second attempt': (lambda r: (r / FR.SECOND_DATA / 'usgs').mkdir(parents=True), 'found: ' + FR.SECOND_DATA),
    'registration record': (lambda r: write_json(r / SA.REGISTRATION, {}), 'found: ' + SA.REGISTRATION),
    'output of a later step': (lambda r: (r / 'evidence/gradpred_domain_v01/usgs').mkdir(parents=True), 'found: evidence/gradpred_domain_v01/usgs'),
    'run design frozen': (lambda r: write_json(r / 'protocol/tpami_domain_runs_freeze_record_v01.json', {}), 'found: protocol/tpami_domain_runs_freeze_record_v01.json'),
    'missing test file': (lambda r: (r / FR.TESTS[0]).rename(r / (FR.TESTS[0] + '.away')), 'Missing files: ' + FR.TESTS[0]),
    'rules frozen already': (lambda r: edit_rules(r, lambda d: d.update(status='frozen_x')), 'not the draft'),
    'open item': (lambda r: edit_rules(r, lambda d: d['ghcn']['blind_condition'].update(to_record=FR.OPEN + ': the dates')), 'still to be completed'),
    'other pinned files': (lambda r: edit_rules(r, lambda d: d['implementation']['pinned_at_the_freeze'].pop()), 'other pinned files'),
    'cited evidence missing': (lambda r: edit_rules(r, lambda d: d['limits'].append(f'see {FR.EVIDENCE}/not_there/result.json.')), 'cite evidence that does not exist: ' + FR.EVIDENCE + '/not_there/result.json'),
    'first attempt file changed': (lambda r: change(r / 'data/domains_v01/usgs/acquisition/passed_pairs.json'), 'Records of the first attempt differ.*usgs/acquisition/passed_pairs.json'),
    'gate record changed': (lambda r: change(r / SA.GATE_RECORD, '"case": "C"', '"case": "B"'), 'Records of the first attempt differ.*' + SA.GATE_RECORD),
    'calendar entry off by a day': (lambda r: edit_rules(r, lambda d: d['ghcn']['branch_S']['calendar_table']['rule_A_window']['second_attempt'].__setitem__(1, '2026-08-17')), 'Calendar entries.*61 days: rule_A_window'),
    'branch S not applying': (lambda r: edit_rules(r, lambda d: d['ghcn']['branch_S'].update(applies=False)), 'Branch S does not apply'),
    'tested file changed after the log': (lambda r: change(r / 'scripts/acquire_ghcn_v02.py'), 'test log does not list.*scripts/acquire_ghcn_v02.py'),
    'test log with a failure': (lambda r: write_log(r, '1 failed, 60 passed in 1.00s'), 'does not report passing runs only'),
    'test log with a skip': (lambda r: write_log(r, '60 passed, 1 skipped in 1.00s'), 'does not report passing runs only'),
    'test log without a run': (lambda r: write_log(r, 'no summary'), 'does not report passing runs only'),
    'equivalence not passed': (lambda r: write_equivalence(r, passed=False), 'equivalence check has not passed'),
    'before_change differs from its sums': (lambda r: change(r / FR.BEFORE / FR.LATER[0]), 'before_change differ from its SHA256SUMS.txt: ' + FR.LATER[0]),
    'regression log with a failure': (lambda r: write_regression(r, '   1 failed, 127 passed in 1.00s'), 'regression log reports a failure'),
    'rehearsal sums': (lambda r: change(r / FR.REHEARSAL / 'compare.json', '{}', '{"x": 1}'), 'rehearsal of branch S differ.*compare.json'),
}


@pytest.mark.parametrize('case', sorted(CASES))
def test_what_makes_the_freeze_refuse(tmp_path, case):
    root = project(tmp_path)
    mutate, match = CASES[case]
    mutate(root)
    before = state(root)
    with pytest.raises(RuntimeError, match=match):
        FR.freeze(root, now=NOW)
    assert state(root) == before                                        # a refused freeze writes nothing
    assert not (root / SA.FREEZE_RECORD).exists()


def test_later_step_script_changed_after_the_checks(tmp_path):
    """A later-step script changed after the equivalence check and the regression: both are stale, the test log too."""
    root = project(tmp_path)
    change(root / FR.LATER[0])
    with pytest.raises(RuntimeError, match='test log does not list'):
        FR.freeze(root, now=NOW)
    write_log(root)
    with pytest.raises(RuntimeError, match='equivalence check has not passed'):
        FR.freeze(root, now=NOW)
    write_equivalence(root)
    with pytest.raises(RuntimeError, match='regression log does not list.*' + FR.LATER[0]):
        FR.freeze(root, now=NOW)
    write_regression(root)
    FR.freeze(root, now=NOW)


def addendum(root, downloaded=None):
    """Stand-in addendum of the frozen project: the zip with the registered files and README.md, locally and, as the
    copy downloaded from OSF, in another folder."""
    for folder in (root / RR.ADDENDUM,) + ((downloaded,) if downloaded else ()):
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(folder / RR.ZIP_NAME, 'w') as z:
            for p in RR.IN_ZIP:
                z.writestr(zipfile.ZipInfo(p, date_time=(2026, 11, 21, 0, 0, 0)), (root / p).read_bytes())
        (folder / 'README.md').write_text('stand-in README\n')


def frozen(tmp_path):
    root = project(tmp_path)
    FR.freeze(root, now=NOW)
    write_json(root / RR.AUDITOR[0], dict(protocol_id='auditor_methods_evaluation_v03', status='frozen_stand_in'))
    write_json(root / RR.AUDITOR[1], dict(protocol=dict(path=RR.AUDITOR[0], sha256=SA.file_sha(root / RR.AUDITOR[0]))))
    down = tmp_path / 'downloaded'
    addendum(root, down)
    return root, down


def test_registration_record_then_the_start_record(tmp_path):
    root, down = frozen(tmp_path)
    rec = RR.record(root, URL, iso(1), iso(2), down, now=T(3))
    assert rec['record_id'] == RR.RECORD_ID and rec['files'] == rec['remote_check']['files'] and set(rec['files']) == set(RR.IN_ZIP) | {RR.ZIP, RR.README}
    assert rec['files'][SA.RULES] == json.loads((root / SA.FREEZE_RECORD).read_text())['files'][SA.RULES]
    fr, reg = SA.rules_state(root)
    assert reg['url'] == URL and fr['record_id'] == FR.RECORD_ID
    with pytest.raises(RuntimeError, match=SA.REGISTRATION + ' exists'):
        RR.record(root, URL, iso(1), iso(2), down, now=T(3))
    with pytest.raises(RuntimeError, match='has not started'):
        SA.start_state(root)
    with pytest.raises(RuntimeError, match='not later than the remote check'):
        START.start_record(root, now=T(3))
    start = START.start_record(root, now=T(4))                          # the records written by the two scripts are those the start accepts
    assert start['registration']['sha256'] == SA.file_sha(root / SA.REGISTRATION) and start['gate_record']['case'] == 'C'
    assert SA.start_state(root) == start and SA.decisions(root) == dict(usgs=None, ghcn=None)
    with pytest.raises(RuntimeError, match='start record of the second attempt exists'):
        RR.record(root, URL, iso(1), iso(2), down, now=T(5))
    change(root / 'scripts/station_domains_v02.py')                     # a pinned file changed after the freeze: every step refuses
    with pytest.raises(RuntimeError, match='Files differ from the freeze record.*station_domains_v02.py'):
        SA.start_state(root)


def test_what_makes_the_registration_record_refuse(tmp_path):
    root, down = frozen(tmp_path)

    def refused(match, url=URL, registered=iso(1), effective=iso(2), now=T(3), folder=down):
        with pytest.raises((RuntimeError, FileNotFoundError, KeyError), match=match):
            RR.record(root, url, registered, effective, folder, now=now)
        assert not (root / SA.REGISTRATION).exists()

    refused('URL of the OSF registration', url='https://example.org/abcde')
    refused('Order required', registered=iso(-1))                       # submitted before the freeze
    refused('Order required', effective=iso(0.5))                       # effective before submitted
    refused('Order required', now=T(1.5))                               # checked before effective
    other = tmp_path / 'other'; other.mkdir()
    shutil.copyfile(down / RR.ZIP_NAME, other / RR.ZIP_NAME)
    (other / 'README.md').write_text('another README\n')
    refused('downloaded from OSF differ.*README.md', folder=other)
    (other / 'README.md').write_text('stand-in README\n')
    with zipfile.ZipFile(other / RR.ZIP_NAME, 'w') as z:                # the same names, the rules changed by one byte
        for p in RR.IN_ZIP:
            z.writestr(zipfile.ZipInfo(p, date_time=(2026, 11, 21, 0, 0, 0)), (root / p).read_bytes() + (b' ' if p == SA.RULES else b''))
    refused('downloaded from OSF differ.*' + SA.RULES, folder=other)
    text = (root / RR.AUDITOR[0]).read_text()
    (root / RR.AUDITOR[0]).write_text(text + ' ')
    refused('differs from its freeze record')
    (root / RR.AUDITOR[0]).write_text(text)
    change(root / SA.RULES, FR.FROZEN_STATUS, FR.FROZEN_STATUS + '_x')
    refused('rules differ from their freeze record')
    change(root / SA.RULES, FR.FROZEN_STATUS + '_x', FR.FROZEN_STATUS)
    RR.record(root, URL, iso(1), iso(2), down, now=T(3))                # restored: the record is written


def test_the_rules_of_the_project_name_what_the_freeze_checks():
    """The rules as they are in the project: the pinned list, the calendar table and the files of the freeze."""
    rules = json.loads((ROOT / SA.RULES).read_text())
    assert rules['attempt_id'] == FR.RULES_ID and rules['implementation']['pinned_at_the_freeze'] == list(SA.PINNED) and len(SA.PINNED) == 11
    shift = SA.SPEC['ghcn']['shift']
    table = rules['ghcn']['branch_S']['calendar_table']
    assert shift == 61 and all(FR.moved_back(v['registered'], shift) == v['second_attempt'] for v in table.values()) and len(table) >= 16
    assert FR.moved_back(['2026-05-01', '2026-10-16'], 61) == ['2026-03-01', '2026-08-16'] == table['rule_A_window']['second_attempt']
    assert all((ROOT / p).is_file() for p in tuple(SA.PINNED) + FR.LATER + FR.DRAFTS + FR.TESTS + FR.OWN)
    named = FR.first_attempt_files(rules)
    assert len(named) == 3 + 5 + 8 and all(len(h) == 64 for h in named.values())
    assert set(Path(p).name for p in FR.LATER) == {p.name for p in (ROOT / FR.BEFORE / 'scripts').glob('*.py')
                                                    if SA.file_sha(p) != SA.file_sha(ROOT / 'scripts' / p.name)}
