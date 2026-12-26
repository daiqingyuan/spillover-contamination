"""Freeze of the rules of the second attempt of the station domains (protocol/station_second_attempt_v01.json), before
their OSF registration and before any formal step of the second attempt. Everything is checked first; the rules are
written at the end (status frozen_before_any_formal_step_of_the_second_attempt, frozen_utc) and the freeze record last,
created exclusively.

Checks:
  nothing of the second attempt exists: no freeze record, registration record or start record, no folder
    data/domains_v02, no output of a later step of a station domain (station_second_attempt_v01.later_outputs);
  the first attempt is as the rules name it: the outcome record, the launch record, the gate record with its case, and
    every acquisition file of both domains, each with the SHA-256 the rules give;
  the rules are the draft, name the pinned files of station_second_attempt_v01.PINNED, hold no item marked as still to
    be completed, cite no evidence path that does not exist, and their calendar table is the registered calendar moved
    back by the shift the module gives the GHCN domain (also through the frozen date function);
  the test log lists every file of TESTED with the SHA-256 it has now and reports passing runs only (no failure, error
    or skip);
  the equivalence result of the later-step scripts passed on the scripts as they are now against the versions kept in
    before_change, whose SHA256SUMS.txt holds; the regression log lists the same scripts as they are now and reports
    no failure or error;
  the sums of the rehearsal of branch S hold.
The record (protocol/station_second_attempt_freeze_record_v01.json): created_utc; files, the pinned files that every
script of the second attempt checks at each use (station_second_attempt_v01.rules_state): the rules as written and ten
scripts; recorded, the SHA-256 at the freeze of the later-step scripts as changed for the second attempt, the two
drafts they read, the tests, the equivalence check, this script, the script that writes the registration record, the
two texts and every file of evidence/station_second_attempt_v01 (a later change of one of them is reported with both
versions); first_attempt, the records of the first attempt with the SHA-256 found.
Usage (project root): python3 scripts/freeze_station_second_attempt_v01.py
"""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import hashlib, json, re, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import station_second_attempt_v01 as SA
import tpami_domain_common_v01 as C      # frozen date functions

require, file_sha = SA.require, SA.file_sha
RULES_ID = 'station_second_attempt_v01'
RECORD_ID = 'station_second_attempt_freeze_record_v01'
FROZEN_STATUS = 'frozen_before_any_formal_step_of_the_second_attempt'
OPEN = 'TO BE COMPLETED BEFORE THE FREEZE'
SECOND_DATA = 'data/domains_v02'
EVIDENCE = 'evidence/station_second_attempt_v01'
TEST_LOG = EVIDENCE + '/TESTS_v03.log'
EQUIVALENCE = EVIDENCE + '/later_steps/EQUIVALENCE_v01.json'
REGRESSION = EVIDENCE + '/later_steps/REGRESSION_v01.log'
BEFORE = EVIDENCE + '/later_steps/before_change'
REHEARSAL = EVIDENCE + '/branch_s_rehearsal'
LATER = ('scripts/run_tpami_domain_v01.py', 'scripts/freeze_tpami_domain_runs_v01.py', 'scripts/build_gradpred_domain_colab_v01.py',
         'scripts/freeze_gradpred_domain_later_v01.py', 'scripts/score_gradpred_domain_v01.py', 'scripts/analyze_gradpred_domain_v01.py',
         'scripts/build_tpami_domain_colab_v01.py', 'scripts/verify_tpami_domain_session_v01.py', 'scripts/run_tpami_wind_v01.py')
DRAFTS = ('protocol/tpami_domain_runs_design_v01.json', 'protocol/tpami_domain_analysis_plan_v01.json')
TESTS = ('scripts/test_prepare_station_worlds_v02.py', 'scripts/test_ghcn_static_source_v01.py', 'scripts/test_acquire_ghcn_v02.py',
         'scripts/test_second_attempt_usgs_path_v01.py', 'scripts/test_second_attempt_later_steps_v01.py',
         'scripts/test_second_attempt_gap_analysis_v01.py', 'scripts/test_second_attempt_ghcn_checks_v01.py',
         'scripts/test_freeze_station_second_attempt_v01.py')
OWN = ('scripts/check_second_attempt_later_steps_v01.py', 'scripts/freeze_station_second_attempt_v01.py',
       'scripts/record_station_second_attempt_registration_v01.py')
TEXTS = ('protocol/STATION_SECOND_ATTEMPT_DRAFT_v04.md', 'protocol/STATION_FIRST_ATTEMPT_OUTCOME_v01.md')
TESTED = tuple(SA.PINNED[1:]) + LATER + TESTS + OWN
LOG_LINE = re.compile(r'^\s+([0-9a-f]{64})  (scripts/\S+)$')
SUMMARY_LINE = re.compile(r'^\s*\d+ (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b')
SUM_LINE = re.compile(r'^([0-9a-f]{64})  (\S+)$')
CITED = re.compile(re.escape(EVIDENCE) + r'/[A-Za-z0-9_./-]*[A-Za-z0-9_/]')


def logged_shas(text):
    """The SHA-256 of the scripts as tested, from the header lines of a log ('   <sha256>  scripts/<name>')."""
    return {m.group(2): m.group(1) for m in map(LOG_LINE.match, text.splitlines()) if m}


def summaries(text):
    return [l.strip() for l in text.splitlines() if SUMMARY_LINE.match(l)]


def sums_hold(folder):
    """Paths of folder/SHA256SUMS.txt whose file is missing or differs ('<sha256>  <path relative to the folder>')."""
    rows = [SUM_LINE.match(l) for l in (folder / 'SHA256SUMS.txt').read_text().splitlines() if l.strip()]
    require(rows and all(rows), f'{folder.name}/SHA256SUMS.txt holds a line of another form')
    return sorted(m.group(2) for m in rows if not (folder / m.group(2)).is_file() or file_sha(folder / m.group(2)) != m.group(1))


def moved_back(value, days):
    """Every ISO date of a calendar entry moved back by days."""
    if isinstance(value, str):
        return (date.fromisoformat(value) - timedelta(days=days)).isoformat()
    if isinstance(value, list):
        return [moved_back(v, days) for v in value]
    return {k: moved_back(v, days) for k, v in value.items()}


def first_attempt_files(rules):
    """{path: SHA-256} of the records of the first attempt as the rules name them."""
    fa = rules['first_attempt']
    named = {fa[k]['path']: fa[k]['sha256'] for k in ('outcome_record', 'launch_record', 'gate_record')}
    for d in SA.DOMAINS:
        named.update({f'data/domains_v01/{d}/acquisition/{p}': h for p, h in fa[d]['files'].items()})
    return named


def freeze(root=ROOT, now=None):
    root = Path(root)
    present = [p for p in (SA.FREEZE_RECORD, SA.REGISTRATION, SA.START_RECORD, SECOND_DATA) if (root / p).exists()] + SA.later_outputs(root)
    require(not present, 'The rules are frozen before their registration, before any formal step of the second attempt and before any '
                         'later step of a station domain; found: ' + ', '.join(present))
    missing = [p for p in (SA.RULES, TEST_LOG, EQUIVALENCE, REGRESSION, BEFORE + '/SHA256SUMS.txt', REHEARSAL + '/SHA256SUMS.txt')
               + tuple(SA.PINNED) + LATER + DRAFTS + TESTS + OWN + TEXTS if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    text = (root / SA.RULES).read_text()
    rules = json.loads(text)
    require(rules.get('attempt_id') == RULES_ID and rules.get('status') == 'draft_not_frozen', 'The rules are not the draft')
    require(OPEN not in text, 'The rules hold an item still to be completed before the freeze')
    require(rules['implementation']['pinned_at_the_freeze'] == list(SA.PINNED), 'The rules name other pinned files than the module of the second attempt')
    cited = sorted(p for p in set(CITED.findall(text)) if not (root / p).exists())
    require(not cited, 'The rules cite evidence that does not exist: ' + ', '.join(cited))
    # the first attempt as the rules name it
    named = first_attempt_files(rules)
    changed = sorted(p for p, h in named.items() if not (root / p).is_file() or file_sha(root / p) != h)
    require(not changed, 'Records of the first attempt differ from the SHA-256 the rules give: ' + ', '.join(changed))
    SA.gate_of_first_attempt(root)
    # the calendar of branch S
    branch, shift = rules['ghcn']['branch_S'], SA.SPEC['ghcn']['shift']
    require(branch.get('applies') is True and SA.SPEC['usgs']['shift'] == 0, 'Branch S does not apply, or the USGS calendar is shifted')
    table = branch['calendar_table']
    off = sorted(k for k, v in table.items() if moved_back(v['registered'], shift) != v['second_attempt'])
    require(not off, f'Calendar entries that are not the registered dates moved back by {shift} days: ' + ', '.join(off))
    require(C.shift_date(table['screening_cutoff']['registered'], shift) == table['screening_cutoff']['second_attempt'],
            'The frozen date function gives another screening cutoff than the rules')
    # tests
    log = (root / TEST_LOG).read_text()
    logged = logged_shas(log)
    stale = [p for p in TESTED if logged.get(p) != file_sha(root / p)]
    require(not stale, 'The test log does not list these files as they are now (run the tests again): ' + ', '.join(stale))
    runs = summaries(log)
    require(runs and all('passed' in l and not re.search(r'failed|error|skipped', l) for l in runs),
            'The test log does not report passing runs only: ' + ' | '.join(runs))
    # later steps: equivalence with the versions before the change, regression with the second attempt not started
    differ = sums_hold(root / BEFORE)
    require(not differ, 'Files of before_change differ from its SHA256SUMS.txt: ' + ', '.join(differ))
    eq = json.loads((root / EQUIVALENCE).read_text())
    require(eq.get('passed') is True and eq.get('now') == {Path(p).name: file_sha(root / p) for p in LATER}
            and eq.get('before') == {Path(p).name: file_sha(root / BEFORE / p) for p in LATER},
            'The equivalence check has not passed on the later-step scripts as they are now against before_change (run it again)')
    reg = (root / REGRESSION).read_text()
    in_reg = logged_shas(reg)
    stale = [p for p in LATER + (SA.MODULE, 'scripts/station_domains_v02.py') if in_reg.get(p) != file_sha(root / p)]
    require(not stale, 'The regression log does not list these scripts as they are now (run the suites again): ' + ', '.join(stale))
    runs = summaries(reg)
    require(runs and all('passed' in l and not re.search(r'failed|error', l) for l in runs), 'The regression log reports a failure or an error')
    differ = sums_hold(root / REHEARSAL)
    require(not differ, 'Files of the rehearsal of branch S differ from its SHA256SUMS.txt: ' + ', '.join(differ))
    # write: the rules, then the record
    t = (now or datetime.now(timezone.utc)).isoformat()
    rules.update(status=FROZEN_STATUS, frozen_utc=t)
    out = json.dumps(rules, indent=1, ensure_ascii=False) + '\n'
    files = {SA.RULES: hashlib.sha256(out.encode()).hexdigest()}
    files.update({p: file_sha(root / p) for p in SA.PINNED[1:]})
    evidence = sorted(str(p.relative_to(root)) for p in (root / EVIDENCE).rglob('*')
                      if p.is_file() and p.name != '.DS_Store' and '__pycache__' not in p.parts)
    record = dict(record_id=RECORD_ID, created_utc=t, files=files,
                  recorded={p: file_sha(root / p) for p in LATER + DRAFTS + TESTS + OWN + TEXTS + tuple(evidence)},
                  first_attempt=named, absent_at_freeze=[SA.REGISTRATION, SA.START_RECORD, SECOND_DATA] + list(SA.LATER_COMMON)
                  + [p.format(domain=d) for d in SA.DOMAINS for p in SA.LATER_BY_DOMAIN],
                  environment=SA.environment(),
                  note=('Frozen before the OSF registration of these rules, before any formal step of the second attempt and before any '
                        'emulation, training or analysis output of a station domain. scripts/station_second_attempt_v01.py checks every '
                        'file of files at each use; recorded holds the SHA-256 at the freeze of the later-step scripts as changed for the '
                        'second attempt, the drafts they read, the tests and their results, the acceptance evidence and the two texts, and '
                        'a later change of one of them is reported with both versions. The later-step scripts and the two drafts are '
                        'frozen by their own records before their first use.'))
    (root / SA.RULES).write_text(out)
    with open(root / SA.FREEZE_RECORD, 'x') as f:
        f.write(json.dumps(record, indent=1) + '\n')
    require(file_sha(root / SA.RULES) == files[SA.RULES], 'The rules written differ from their SHA-256 in the record')
    return record


def main():
    rec = freeze()
    print(json.dumps(dict(record=SA.FREEZE_RECORD, sha256=file_sha(ROOT / SA.FREEZE_RECORD), created_utc=rec['created_utc'],
                          files=rec['files'], recorded=len(rec['recorded'])), indent=1))


if __name__ == '__main__':
    main()
