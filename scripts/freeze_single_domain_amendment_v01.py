"""Freeze of the single-domain amendment (protocol/single_domain_amendment_v01.json), before its OSF registration and before
any formal request of either station domain. Everything is checked first; the amendment is written at the end (status
frozen_before_formal_station_acquisition, frozen_utc), the freeze record last.

Checks: no amendment freeze record, launch record, launch log, registration record or gate record exists, and neither
station domain has a formal acquisition or worlds (data/domains_v01/usgs, data/domains_v01/ghcn); the amendment is a draft;
the test log lists every file of TESTED with the SHA-256 it has now; the equivalence result passed and names the four
changed scripts as they are now.
The record (protocol/single_domain_amendment_freeze_record_v01.json): created_utc; files, the four files every use of
scripts/station_domain_set_v01.py checks (the amendment as written, the module, the launch script, the gate script);
recorded, the SHA-256 at the freeze of the four changed scripts, the tests, the equivalence check, this script, the script
that writes the registration record, the test log and the equivalence result (a later change of one of them is reported
as a deviation with both versions).
Usage (project root): python3 scripts/freeze_single_domain_amendment_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, re, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_domain_set_v01 as AM

require = AM.require
AMENDMENT_ID = 'single_domain_amendment_v01'
FROZEN_STATUS = 'frozen_before_formal_station_acquisition'
EVIDENCE = 'evidence/single_domain_amendment_v01'
TEST_LOG = EVIDENCE + '/TESTS_v03.log'
EQUIVALENCE = EVIDENCE + '/EQUIVALENCE_v02.json'
CHANGED = ('scripts/freeze_tpami_domain_runs_v01.py', 'scripts/build_gradpred_domain_colab_v01.py',
           'scripts/freeze_gradpred_domain_later_v01.py', 'scripts/build_tpami_domain_colab_v01.py')
TESTS = ('scripts/test_single_domain_gate_v01.py', 'scripts/test_single_domain_paths_v01.py',
         'scripts/test_freeze_single_domain_amendment_v01.py')
OWN = ('scripts/check_single_domain_equivalence_v01.py', 'scripts/freeze_single_domain_amendment_v01.py',
       'scripts/record_single_domain_registration_v01.py')
TESTED = (AM.MODULE, AM.GATE_SCRIPT, AM.LAUNCH_SCRIPT) + CHANGED + TESTS + OWN
RECORDED = CHANGED + TESTS + OWN + (TEST_LOG, EQUIVALENCE)
FORMAL = ('data/domains_v01/usgs', 'data/domains_v01/ghcn')
LOG_LINE = re.compile(r'^\s+([0-9a-f]{64})  (scripts/\S+)$')


def logged_shas(text):
    """The SHA-256 of the scripts as tested, from the header lines of the test log ('   <sha256>  scripts/<name>')."""
    return {m.group(2): m.group(1) for m in map(LOG_LINE.match, text.splitlines()) if m}


def freeze(root=ROOT, now=None):
    root = Path(root)
    present = [p for p in (AM.AMENDMENT_RECORD, AM.LAUNCH_RECORD, AM.LAUNCH_LOG, AM.REGISTRATION, AM.GATE_RECORD) + FORMAL
               if (root / p).exists()]
    require(not present, 'The amendment is frozen before its registration and before any formal request; found: ' + ', '.join(present))
    missing = [p for p in (AM.AMENDMENT,) + TESTED + (TEST_LOG, EQUIVALENCE) if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    amendment = json.loads((root / AM.AMENDMENT).read_text())
    require(amendment.get('amendment_id') == AMENDMENT_ID and amendment.get('status') == 'draft_not_frozen', 'The amendment is not a draft')
    logged = logged_shas((root / TEST_LOG).read_text())
    stale = [p for p in TESTED if logged.get(p) != AM.file_sha(root / p)]
    require(not stale, 'The test log does not list these files as they are now (run the tests again): ' + ', '.join(stale))
    eq = json.loads((root / EQUIVALENCE).read_text())
    require(eq.get('passed') is True and eq.get('current') == {Path(p).name: AM.file_sha(root / p) for p in CHANGED},
            'The equivalence check has not passed on the changed scripts as they are now (run it again)')
    t = (now or datetime.now(timezone.utc)).isoformat()
    amendment.update(status=FROZEN_STATUS, frozen_utc=t)
    text = json.dumps(amendment, indent=1, ensure_ascii=False) + '\n'
    files = {AM.AMENDMENT: hashlib.sha256(text.encode()).hexdigest()}
    files.update({p: AM.file_sha(root / p) for p in (AM.MODULE, AM.LAUNCH_SCRIPT, AM.GATE_SCRIPT)})
    record = dict(record_id='single_domain_amendment_freeze_record_v01', created_utc=t, files=files,
                  recorded={p: AM.file_sha(root / p) for p in RECORDED},
                  note=('Frozen before the OSF registration of the amendment and before any formal request of either station domain. '
                        'scripts/station_domain_set_v01.py checks every file of files at each use; recorded holds the SHA-256 at the '
                        'freeze of the changed scripts, the tests and their results, and a later change of one of them is reported '
                        'as a deviation with both versions.'))
    (root / AM.AMENDMENT).write_text(text)
    (root / AM.AMENDMENT_RECORD).write_text(json.dumps(record, indent=1) + '\n')
    require(AM.file_sha(root / AM.AMENDMENT) == files[AM.AMENDMENT], 'The amendment written differs from its SHA-256 in the record')
    return record


def main():
    rec = freeze()
    print(json.dumps(dict(record=AM.AMENDMENT_RECORD, sha256=AM.file_sha(ROOT / AM.AMENDMENT_RECORD), created_utc=rec['created_utc'],
                          files=rec['files']), indent=1))


if __name__ == '__main__':
    main()
