"""Amendment A of the frozen implementation of the prevalence rules (registered as the eleventh addendum,
https://osf.io/9e4ng): the similarity of every evaluation series with siblings, which the frozen run computed only for daily
series in category S (texts protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_A_v01.md and _en.md). Amended:
scripts/prevalence_engine_v01.py, scripts/prevalence_run_v01.py and their tests; the frozen versions are kept unchanged in
evidence/prevalence_v01/rules_v01/as_frozen/.

amend(): checks that the rules are registered (their registration record exists) and their frozen texts, the scripts not
amended and the registered OSF files are unchanged; that the as-frozen copies have the frozen SHA-256; that both amended
scripts differ from them; that the amendment texts exist; that no output of the run exists; that the test log lists every
tested file as it is now and reports passed tests only. Then it writes the amendment record, created exclusively.
verify_amended(): the record exists; the frozen texts and the scripts not amended have the frozen SHA-256; the amended
scripts, the amendment texts and the as-frozen copies have the SHA-256 of the record; the registration record of the rules
is unchanged. scripts/prevalence_run_v01.py runs only when it passes and the registration record of amendment A exists.
Usage (project root): python3 scripts/amend_prevalence_rules_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import json, re, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_rules_v01 as FZ  # noqa: E402
import record_prevalence_rules_registration_v01 as REG  # noqa: E402

RECORD = 'protocol/prevalence_rules_amendment_a_record_v01.json'
TEXT = 'protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_A_v01.md'
TEXT_EN = 'protocol/PREVALENCE_CLASSIFICATION_RULES_AMENDMENT_A_v01_en.md'
AMENDED = ('scripts/prevalence_engine_v01.py', 'scripts/prevalence_run_v01.py')
AMENDED_TESTS = ('scripts/test_prevalence_engine_v01.py', 'scripts/test_prevalence_run_v01.py')
AS_FROZEN = FZ.EVIDENCE + '/as_frozen'
TEST_LOG = FZ.EVIDENCE + '/TESTS_AMENDMENT_A_v01.log'
OWN = ('scripts/amend_prevalence_rules_v01.py', 'scripts/test_amend_prevalence_rules_v01.py')
OTHER_TESTS = ('scripts/record_prevalence_rules_registration_v01.py', 'scripts/test_record_prevalence_rules_registration_v01.py')
TESTED = FZ.SCRIPTS + FZ.TESTS + FZ.OWN + OTHER_TESTS + OWN
OUTPUTS = ('evidence/prevalence_v01/classification_v01',)
DECISION = ('2026-11-24: the similarity of every evaluation series with siblings (design question 2 and '
            'statistics.similarity_distribution) is computed before any run on real data (amendment A), and amendment A is '
            'registered on OSF as the twelfth addendum, submitted by the author.')
BEFORE_RUN = [
    'register amendment A on OSF (twelfth addendum) and write its registration record '
    'protocol/prevalence_rules_amendment_a_registration_record_v01.json',
    'run scripts/prevalence_run_v01.py on the round-2 consensus coding',
]
require = FZ.require
file_sha = FZ.file_sha


def _frozen(root):
    rec = json.loads((root / FZ.RECORD).read_text(encoding='utf-8'))
    frozen = dict(rec['scripts'])
    frozen.update({p: rec['recorded'][p] for p in AMENDED_TESTS})
    return rec, frozen


def amend(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), RECORD + ' exists; the amendment is recorded once')
    require((root / REG.REGISTRATION).is_file(), 'The rules are not registered: ' + REG.REGISTRATION + ' is missing')
    fr, frozen = _frozen(root)
    reg = json.loads((root / REG.REGISTRATION).read_text(encoding='utf-8'))
    for key in ('text', 'text_en'):
        require(file_sha(root / fr[key]['path']) == fr[key]['sha256'], f"{fr[key]['path']} has changed since the freeze")
    keep = [p for p in fr['scripts'] if p not in AMENDED]
    changed = [p for p in keep if file_sha(root / p) != fr['scripts'][p]]
    require(not changed, 'Scripts not amended have changed since the freeze: ' + ', '.join(changed))
    changed = [p for p, s in reg['files'].items() if file_sha(root / p) != s]
    require(not changed, 'Registered files have changed: ' + ', '.join(changed))
    copies = {p: f'{AS_FROZEN}/{Path(p).name}' for p in AMENDED + AMENDED_TESTS}
    wrong = [c for p, c in copies.items() if not (root / c).is_file() or file_sha(root / c) != frozen[p]]
    require(not wrong, 'The as-frozen copies do not have the frozen SHA-256: ' + ', '.join(wrong))
    same = [p for p in AMENDED if file_sha(root / p) == frozen[p]]
    require(not same, 'Not amended: ' + ', '.join(same))
    missing = [p for p in (TEXT, TEXT_EN, TEST_LOG) + TESTED if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    present = [p for p in OUTPUTS if (root / p).exists()]
    require(not present, 'Outputs of the run exist: ' + ', '.join(present))
    log = (root / TEST_LOG).read_text(encoding='utf-8')
    logged = FZ.logged_shas(log)
    stale = [p for p in TESTED if logged.get(p) != file_sha(root / p)]
    require(not stale, 'The test log does not list these files as they are now (run the tests again): ' + ', '.join(stale))
    summaries = [line for line in log.splitlines() if FZ.SUMMARY_LINE.match(line)]
    require(summaries and all('passed' in line and not re.search(r'failed|error|skipped', line) for line in summaries),
            'The test log does not report a passing run (every summary line passed only): ' + ' | '.join(summaries))
    now = now or datetime.now(timezone.utc)
    require(now > datetime.fromisoformat(reg['read_back_utc']), 'The amendment follows the registration of the rules')
    record = dict(
        record_id='prevalence_rules_amendment_a_record_v01', created_utc=now.isoformat(),
        amends=dict(freeze_record=dict(path=FZ.RECORD, sha256=file_sha(root / FZ.RECORD)),
                    registration_record=dict(path=REG.REGISTRATION, sha256=file_sha(root / REG.REGISTRATION),
                                             url=reg['registration_url'])),
        texts={p: file_sha(root / p) for p in (TEXT, TEXT_EN)},
        scripts={p: dict(frozen=frozen[p], amended=file_sha(root / p)) for p in AMENDED},
        tests={p: dict(frozen=frozen[p], amended=file_sha(root / p)) for p in AMENDED_TESTS},
        as_frozen={c: frozen[p] for p, c in copies.items()},
        unchanged=dict({fr[k]['path']: fr[k]['sha256'] for k in ('text', 'text_en')}, **{p: fr['scripts'][p] for p in keep}),
        recorded={p: file_sha(root / p) for p in OTHER_TESTS + OWN + (TEST_LOG,)},
        decision=DECISION, before_the_run=BEFORE_RUN,
        note=('Amendment of the frozen implementation, before any identification, classification or similarity computation '
              'on real data. Both versions of the amended scripts are kept. verify_amended() checks the frozen texts, the '
              'scripts not amended, the amended scripts, the amendment texts and the as-frozen copies.'))
    with open(root / RECORD, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
    return record


def verify_amended(root=ROOT):
    """The amendment record exists and every file it covers has its SHA-256 (see the module text)."""
    root = Path(root)
    require((root / RECORD).is_file(), 'The prevalence rules have no record of amendment A')
    rec = json.loads((root / RECORD).read_text(encoding='utf-8'))
    expect = dict(rec['unchanged'], **rec['texts'], **rec['as_frozen'], **{p: v['amended'] for p, v in rec['scripts'].items()})
    expect[rec['amends']['freeze_record']['path']] = rec['amends']['freeze_record']['sha256']
    expect[rec['amends']['registration_record']['path']] = rec['amends']['registration_record']['sha256']
    changed = [p for p, s in expect.items() if not (root / p).is_file() or file_sha(root / p) != s]
    require(not changed, 'Changed since amendment A was recorded: ' + ', '.join(changed))
    fr = json.loads((root / FZ.RECORD).read_text(encoding='utf-8'))
    require(set(fr['scripts']) == set(rec['scripts']) | {p for p in rec['unchanged'] if p.startswith('scripts/')},
            'The amendment record does not cover every frozen script')
    return dict(record=RECORD, sha256=file_sha(root / RECORD), scripts={p: v['amended'] for p, v in rec['scripts'].items()})


if __name__ == '__main__':
    rec = amend()
    print(json.dumps(dict(record=RECORD, sha256=file_sha(ROOT / RECORD), scripts=rec['scripts'], texts=rec['texts']), indent=1))
