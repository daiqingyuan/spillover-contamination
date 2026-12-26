"""Freeze of the evaluation protocol of the auditor methods A-D, version v03 (protocol/auditor_methods_evaluation_v03.json:
the rules of v02 with the station domain set of the second attempt of the station domains), before any world of the
second attempt and any station-domain GradPred value exists. The freeze of v02 (2026-11-18) stands as it is and is named in
the record. Everything is checked first; the protocol is written at the end (status
frozen_before_station_gradpred_values, frozen_utc) and the freeze record last, created exclusively.

Checks: no freeze record; the protocol is the draft; none of the paths of ABSENT exists (worlds of the second attempt,
station GradPred outputs, station analysis outputs, unit tables and evaluation outputs of either version; the formal
acquisitions of the first attempt exist and are named in the protocol); the test log
lists every file of TESTED with the SHA-256 it has now, its pytest summary lines report passed tests only (no failure, error
or skip), and it names the boundary-case outputs with the SHA-256 they have now; the boundary-case outputs hold every case.
The record (protocol/auditor_methods_evaluation_freeze_record_v03.json): created_utc; protocol and script (path, SHA-256)
and dependencies (the frozen modules the script imports; the station analysis script as its template, its PLAN_SHA line in
the draft form, see evaluate_auditor_methods_v03.template_sha), which scripts/evaluate_auditor_methods_v03.py checks at
every extraction and evaluation; recorded: the SHA-256 at the freeze of the tests, this script, the test log, the
boundary-case outputs and the Chinese draft (a later change of one of them is reported as a deviation with both versions).
Usage (project root): python3 scripts/freeze_auditor_methods_evaluation_v03.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, re, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import evaluate_auditor_methods_v03 as EV

PROTOCOL = 'protocol/auditor_methods_evaluation_v03.json'
RECORD = 'protocol/auditor_methods_evaluation_freeze_record_v03.json'
DRAFT = 'protocol/AUDITOR_METHODS_EVALUATION_DRAFT_v05.md'
PROTOCOL_ID = 'auditor_methods_evaluation_v03'
FROZEN_STATUS = 'frozen_before_station_gradpred_values'
SCRIPT = 'scripts/evaluate_auditor_methods_v03.py'
DEPENDENCIES = EV.DEPENDENCIES
TESTS = ('scripts/test_evaluate_auditor_methods_v03.py', 'scripts/test_freeze_auditor_methods_evaluation_v03.py')
OWN = ('scripts/freeze_auditor_methods_evaluation_v03.py',)
TESTED = (SCRIPT,) + DEPENDENCIES + TESTS + OWN
EVIDENCE = 'evidence/auditor_methods_v03_prefreeze'
TEST_LOG = EVIDENCE + '/TESTS_v01.log'
BOUNDARY = EVIDENCE + '/BOUNDARY_CASES_v01.json'
CASES = ('1_one_effective_world', '2_refused_D', '3_zero_true_effect', '4_formal_reload', '5_cancelling_worlds',
         '6_sidecar_missing_session', '7_freeze_refusals', '8_freeze_sequence')
ABSENT = ('data/domains_v02/usgs/worlds', 'data/domains_v02/ghcn/worlds', 'evidence/gradpred_domain_v01',
          'evidence/tpami_domain_v01/usgs', 'evidence/tpami_domain_v01/ghcn', 'data/auditor_units_v02', 'evidence/auditor_methods_v02',
          'data/auditor_units_v03', 'evidence/auditor_methods_v03')
EARLIER = ('protocol/auditor_methods_evaluation_v02.json', 'protocol/auditor_methods_evaluation_freeze_record_v02.json',
           'scripts/evaluate_auditor_methods_v02.py')       # the version of 2026-11-18, kept as it is and named in the record
LOG_LINE = re.compile(r'^\s+([0-9a-f]{64})  (scripts/\S+)$')
SUMMARY_LINE = re.compile(r'^\d+ (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b')
BOUNDARY_LINE = re.compile(r'^\s+boundary-case outputs: ([0-9a-f]{64})  (\S+)$')


class FreezeError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise FreezeError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def logged_shas(text):
    """The SHA-256 of the scripts as tested, from the header lines of the test log ('   <sha256>  scripts/<name>')."""
    return {m.group(2): m.group(1) for m in map(LOG_LINE.match, text.splitlines()) if m}


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'The protocol is frozen once; the freeze record exists')
    present = [p for p in ABSENT if (root / p).exists()]
    require(not present, 'The protocol is frozen before any station data, GradPred value or evaluation output; found: ' + ', '.join(present))
    missing = [p for p in (PROTOCOL, DRAFT, TEST_LOG, BOUNDARY) + TESTED + EARLIER if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    protocol = json.loads((root / PROTOCOL).read_text())
    require(protocol.get('protocol_id') == PROTOCOL_ID and protocol.get('status') == 'draft_not_frozen', 'The protocol is not the draft')
    log = (root / TEST_LOG).read_text()
    logged = logged_shas(log)
    stale = [p for p in TESTED if logged.get(p) != file_sha(root / p)]
    require(not stale, 'The test log does not list these files as they are now (run the tests again): ' + ', '.join(stale))
    summaries = [l for l in log.splitlines() if SUMMARY_LINE.match(l)]
    require(summaries and all('passed' in l and not re.search(r'failed|error|skipped', l) for l in summaries),
            'The test log does not report a passing run (every summary line passed only): ' + ' | '.join(summaries))
    named = [BOUNDARY_LINE.match(l).groups() for l in log.splitlines() if BOUNDARY_LINE.match(l)]
    require(named == [(file_sha(root / BOUNDARY), BOUNDARY)],
            'The boundary-case outputs are not the ones the passing test run wrote (SHA-256 in the test log)')
    cases = json.loads((root / BOUNDARY).read_text())
    require(all(c in cases for c in CASES), 'The boundary-case outputs lack a case: ' + ', '.join(c for c in CASES if c not in cases))
    template, station = EV.template_sha(root)
    t = (now or datetime.now(timezone.utc)).isoformat()
    protocol.update(status=FROZEN_STATUS, frozen_utc=t)
    text = json.dumps(protocol, indent=1, ensure_ascii=False) + '\n'
    record = dict(record_id='auditor_methods_evaluation_freeze_record_v03', created_utc=t,
                  protocol=dict(path=PROTOCOL, sha256=hashlib.sha256(text.encode()).hexdigest()),
                  script=dict(path=SCRIPT, sha256=file_sha(root / SCRIPT)),
                  dependencies={p: template if p == EV.TEMPLATED else file_sha(root / p) for p in DEPENDENCIES},
                  station_run_freeze_at_this_freeze=station,
                  earlier_version={p: file_sha(root / p) for p in EARLIER},
                  recorded={p: file_sha(root / p) for p in TESTS + OWN + (TEST_LOG, BOUNDARY, DRAFT)},
                  absent_at_freeze=list(ABSENT),
                  note=('Version v03: the rules of v02 (frozen on 2026-11-18, not registered; earlier_version) with the station domain '
                        'set of the second attempt of the station domains. Frozen after the formal acquisitions of the first attempt '
                        'and before any world of the second attempt, station-domain GradPred value, unit table or evaluation output '
                        'existed. The evaluation script checks protocol, script and dependencies at every extraction and '
                        'evaluation; recorded holds the SHA-256 at the freeze of the tests, the freeze script, the test log, the '
                        'boundary-case outputs and the Chinese draft, and a later change of one of them is reported as a '
                        'deviation with both versions. The OSF registration states its own time.'))
    (root / PROTOCOL).write_text(text)
    with open(root / RECORD, 'x') as f:
        f.write(json.dumps(record, indent=1) + '\n')
    require(file_sha(root / PROTOCOL) == record['protocol']['sha256'], 'The protocol written differs from its SHA-256 in the record')
    return record


def main():
    rec = freeze()
    print(json.dumps(dict(record=RECORD, sha256=file_sha(ROOT / RECORD), created_utc=rec['created_utc'],
                          protocol=rec['protocol'], script=rec['script']), indent=1))


if __name__ == '__main__':
    main()
