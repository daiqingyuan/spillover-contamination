"""Amendment B of the implementation of the prevalence rules (texts protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_B_v01.md
and _en.md): the 50% flag of pairs compared by position as section 2.4 gives it, and members() and _find_diverging() with
array operations. Amended again:
scripts/prevalence_engine_v01.py, scripts/prevalence_run_v01.py and the test scripts/test_prevalence_engine_v01.py (the
versions of amendment A are kept unchanged in evidence/prevalence_v01/rules_v01/as_amended_a/); new test
scripts/test_prevalence_amendment_b_v01.py; the test of the registration record of amendment A uses the versions of
amendment A.

amend_b(): checks that the rules and amendment A are registered (their registration records exist) and that the amendment
record of A is the registered one; that the frozen texts, the scripts not amended, the texts of A and the tests of A are
unchanged; that the copies in as_amended_a have the SHA-256 of A; that both scripts differ from A; that the texts, the
recomputation record and the test log exist and the log lists every tested file as it is now with passed tests only. Then
it writes the record of amendment B, created exclusively. verify_amended_b(): the record exists and every file it covers
has its SHA-256. scripts/prevalence_run_v01.py runs only when it passes and the registration record of amendment B exists.
Usage (project root): python3 scripts/amend_prevalence_rules_b_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import json, re, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amend_prevalence_rules_v01 as AM  # noqa: E402
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_amendment_a_registration_v01 as RA  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

RECORD = 'protocol/prevalence_rules_amendment_b_record_v01.json'
TEXT = 'protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_B_v01.md'
TEXT_EN = 'protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_B_v01_en.md'
AMENDED = AM.AMENDED
AMENDED_TESTS = ('scripts/test_prevalence_engine_v01.py',)
AS_AMENDED_A = FZ.EVIDENCE + '/as_amended_a'
NEW_TESTS = ('scripts/test_prevalence_amendment_b_v01.py',)
CHANGED_TESTS = ('scripts/test_record_prevalence_rules_amendment_a_registration_v01.py',)
RECOMPUTE = FZ.EVIDENCE + '/RECOMPUTE_AMENDMENT_B_v01.json'
TEST_LOG = FZ.EVIDENCE + '/TESTS_AMENDMENT_B_v01.log'
OWN = ('scripts/amend_prevalence_rules_b_v01.py', 'scripts/test_amend_prevalence_rules_b_v01.py')
OTHER = ('scripts/record_prevalence_rules_amendment_a_registration_v01.py',)
TESTED = AM.TESTED + NEW_TESTS + CHANGED_TESTS + OTHER + OWN
DECISION = ('2026-11-24: for a pair compared by position the 50% flag is 0, as section 2.4 and the frozen identity() give it, '
            'and members() and _find_diverging() of the run are computed with array operations (amendment B); checked '
            'against amendment A and against the frozen classify() on fictitious data and on records of the first run; '
            'registered on OSF as the thirteenth addendum, submitted by the author, before amendment B is installed.')
BEFORE_RUN = [
    'register amendment B on OSF (thirteenth addendum) and write its registration record '
    'protocol/prevalence_rules_amendment_b_registration_record_v01.json',
    'install amendment B; move the records computed with amendment A for the sources with pairs compared by position '
    '(M4_COMP, BOM_WEATHER, CIF2016, M3_COMP) out of the run, compute these sources again from the start, and continue the '
    'first run with amendment B; the records of the other sources are kept',
]
require = FZ.require
file_sha = FZ.file_sha


def amend_b(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), RECORD + ' exists; the amendment is recorded once')
    for p in (REG.REGISTRATION, RA.REGISTRATION):
        require((root / p).is_file(), f'Not registered: {p} is missing')
    ra = json.loads((root / RA.REGISTRATION).read_text(encoding='utf-8'))
    require(file_sha(root / AM.RECORD) == ra['amendment_record']['sha256'], 'The record of amendment A is not the registered one')
    a = json.loads((root / AM.RECORD).read_text(encoding='utf-8'))
    of_a = dict({p: v['amended'] for p, v in a['scripts'].items()}, **{p: v['amended'] for p, v in a['tests'].items()})
    keep = dict(a['unchanged'], **a['texts'], **{p: s for p, s in of_a.items() if p not in AMENDED + AMENDED_TESTS})
    changed = [p for p, s in keep.items() if file_sha(root / p) != s]
    require(not changed, 'Changed since amendment A: ' + ', '.join(changed))
    copies = {p: f'{AS_AMENDED_A}/{Path(p).name}' for p in AMENDED + AMENDED_TESTS}
    wrong = [c for p, c in copies.items() if not (root / c).is_file() or file_sha(root / c) != of_a[p]]
    require(not wrong, 'The as-amended-A copies do not have the SHA-256 of amendment A: ' + ', '.join(wrong))
    same = [p for p in AMENDED + AMENDED_TESTS if file_sha(root / p) == of_a[p]]
    require(not same, 'Not amended: ' + ', '.join(same))
    missing = [p for p in (TEXT, TEXT_EN, RECOMPUTE, TEST_LOG) + TESTED if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    rec = json.loads((root / RECOMPUTE).read_text(encoding='utf-8'))
    require(rec['scripts'] == {p: file_sha(root / p) for p in AMENDED} and rec['different'] == 0 and rec['compared'] > 0
            and rec.get('stopping_series_passes', True), 'The recomputation is not that of these scripts with every record equal')
    log = (root / TEST_LOG).read_text(encoding='utf-8')
    logged = FZ.logged_shas(log)
    stale = [p for p in TESTED if logged.get(p) != file_sha(root / p)]
    require(not stale, 'The test log does not list these files as they are now (run the tests again): ' + ', '.join(stale))
    summaries = [line for line in log.splitlines() if FZ.SUMMARY_LINE.match(line)]
    require(summaries and all('passed' in line and not re.search(r'failed|error|skipped', line) for line in summaries),
            'The test log does not report a passing run (every summary line passed only): ' + ' | '.join(summaries))
    now = now or datetime.now(timezone.utc)
    require(now > datetime.fromisoformat(ra['read_back_utc']), 'The amendment follows the registration of amendment A')
    record = dict(
        record_id='prevalence_rules_amendment_b_record_v01', created_utc=now.isoformat(),
        amends=dict(amendment_a_record=dict(path=AM.RECORD, sha256=file_sha(root / AM.RECORD)),
                    amendment_a_registration=dict(path=RA.REGISTRATION, sha256=file_sha(root / RA.REGISTRATION),
                                                  url=ra['registration_url']),
                    rules_registration=dict(path=REG.REGISTRATION, sha256=file_sha(root / REG.REGISTRATION))),
        texts={p: file_sha(root / p) for p in (TEXT, TEXT_EN)},
        scripts={p: dict(amended_a=of_a[p], amended_b=file_sha(root / p)) for p in AMENDED},
        tests={p: dict(amended_a=of_a[p], amended_b=file_sha(root / p)) for p in AMENDED_TESTS},
        as_amended_a={c: of_a[p] for p, c in copies.items()},
        unchanged=keep,
        recorded={p: file_sha(root / p) for p in NEW_TESTS + CHANGED_TESTS + OTHER + OWN + (RECOMPUTE, TEST_LOG)},
        decision=DECISION, before_the_run=BEFORE_RUN,
        note=('Amendment of the implementation during the first run, before any aggregation of its records; the records of '
              'the sources with pairs compared by position are computed again. Both versions of the amended scripts are kept. verify_amended_b() checks the frozen texts, the scripts not amended, the texts '
              'and tests of amendment A, the amended scripts, the texts of amendment B and the as-amended-A copies.'))
    with open(root / RECORD, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
    return record


def verify_amended_b(root=ROOT):
    """The record of amendment B exists and every file it covers has its SHA-256 (see the module text)."""
    root = Path(root)
    require((root / RECORD).is_file(), 'The prevalence rules have no record of amendment B')
    rec = json.loads((root / RECORD).read_text(encoding='utf-8'))
    expect = dict(rec['unchanged'], **rec['texts'], **rec['as_amended_a'], **{p: v['amended_b'] for p, v in rec['scripts'].items()},
                  **{p: v['amended_b'] for p, v in rec['tests'].items()})
    for k in ('amendment_a_record', 'amendment_a_registration', 'rules_registration'):
        expect[rec['amends'][k]['path']] = rec['amends'][k]['sha256']
    changed = [p for p, s in expect.items() if not (root / p).is_file() or file_sha(root / p) != s]
    require(not changed, 'Changed since amendment B was recorded: ' + ', '.join(changed))
    a = json.loads((root / AM.RECORD).read_text(encoding='utf-8'))
    fr = a['amends']['freeze_record']
    require((root / fr['path']).is_file() and file_sha(root / fr['path']) == fr['sha256'], 'The freeze record changed')
    require(set(rec['scripts']) == set(a['scripts']), 'The record of amendment B does not cover the scripts of amendment A')
    return dict(record=RECORD, sha256=file_sha(root / RECORD), scripts={p: v['amended_b'] for p, v in rec['scripts'].items()})


if __name__ == '__main__':
    rec = amend_b()
    print(json.dumps(dict(record=RECORD, sha256=file_sha(ROOT / RECORD), scripts=rec['scripts'], texts=rec['texts']), indent=1))
