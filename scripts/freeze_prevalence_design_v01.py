"""Freeze of the prevalence design (protocol/prevalence_design_v01.json) before any corpus or benchmark list is opened.
Everything is checked first; the design is written at the end (status frozen_before_any_corpus_or_benchmark_list_opened,
frozen_utc) and the freeze record last, created exclusively.

Checks: no freeze record; the design is the draft; none of the paths of ABSENT exists (collected corpus descriptions,
training records and benchmark lists; coding tables and classification outputs; the registration record); the reviewed
copies of draft v06 are kept with their SHA-256; the script differs from the reviewed script only in its module docstring,
and the tests and the case script are the reviewed files; the review-case outputs were made with the reviewed script; the
test log lists every file of TESTED with the SHA-256 it has now, and its pytest summary lines report passed tests only.
The record (protocol/prevalence_design_freeze_record_v01.json): created_utc; the design, the script and the Chinese text
(path, SHA-256), which verify_frozen() checks; the SHA-256 at the freeze of the tests, the case script, this script, the
test log, the review-case outputs and the reviewed copies; the decisions of 2026-11-18; the steps before any list is opened.
Usage (project root): python3 scripts/freeze_prevalence_design_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import ast, hashlib, json, re

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/prevalence_design_v01.json'
RECORD = 'protocol/prevalence_design_freeze_record_v01.json'
TEXT = 'protocol/PREVALENCE_DESIGN_DRAFT_v06.md'
DESIGN_ID = 'prevalence_v01'
DRAFT_STATUS = 'draft, not frozen'
FROZEN_STATUS = 'frozen_before_any_corpus_or_benchmark_list_opened'
SCRIPT = 'scripts/prevalence_classify_v01.py'
TESTS = ('scripts/test_prevalence_classify_v01.py', 'scripts/test_freeze_prevalence_design_v01.py')
CASE_SCRIPT = 'scripts/prevalence_review_cases_v01.py'
OWN = ('scripts/freeze_prevalence_design_v01.py',)
TESTED = (SCRIPT,) + TESTS + (CASE_SCRIPT,) + OWN
EVIDENCE = 'evidence/prevalence_design_v01'
TEST_LOG = EVIDENCE + '/TESTS_FREEZE_v01.log'
REVIEW_CASES = EVIDENCE + '/REVIEW_CASES_v06.json'
REVIEWED = EVIDENCE + '/reviewed_v06'
REVIEWED_SHA = {                                   # draft v06 as reviewed on 2026-11-18
    'prevalence_classify_v01.py': 'e9146d152babf9c90053259e861b37a6f767e16c542e13665385087aceaef3e0',
    'test_prevalence_classify_v01.py': 'f20762c8234b041b4483252d62e28ae0469e4a4ef07a6b6ff4817ef2ea787abf',
    'prevalence_review_cases_v01.py': 'edcb42a7358074ad24d45112ae686006321635a879d32af16d007eb70e027679',
    'PREVALENCE_DESIGN_DRAFT_v06.md': '47015b2fbbdaea0636ee37e96cb36875550d4428842d8fc7adb10a33eb9884bd',
    'prevalence_design_v01.json': '04ea0ffcb8b039e02e3288e56c21b598fd2232f05de978f382ac66d7543c1b96',
}
ABSENT = ('data/prevalence_v01', 'evidence/prevalence_v01', 'protocol/prevalence_registration_record_v01.json')
DECISIONS = [
    '2026-11-18: draft v06 approved after review; the design is finalised and frozen locally.',
    '2026-11-18: coverage records follow the rules as written; when the own data and a metadata coverage record of one copy '
    'are both coded, they must agree.',
    '2026-11-18: the 50% agreement is a flag for the pre-specified sensitivity analysis only; 128 common timestamps, 99% '
    'agreement and 16 distinct values are unchanged.',
    '2026-11-18: the second coder is named before the OSF registration; corpus and benchmark lists are opened only after '
    'the OSF registration.',
]
BEFORE_ANY_LIST = [
    'name the second coder',
    'register this record with the design, the script and the Chinese text on OSF, and write the registration record '
    'protocol/prevalence_registration_record_v01.json',
    'only then collect the corpus descriptions, the training records and the benchmark lists (data/prevalence_v01)',
]
LOG_LINE = re.compile(r'^\s+([0-9a-f]{64})  (scripts/\S+)$')
SUMMARY_LINE = re.compile(r'^\d+ (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b')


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


def code_without_module_docstring(path):
    """The parsed code of a module without its module docstring (function and class docstrings included)."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    body = tree.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        tree.body = body[1:]
    return ast.dump(tree)


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'The design is frozen once; the freeze record exists')
    present = [p for p in ABSENT if (root / p).exists()]
    require(not present, 'The design is frozen before any corpus or benchmark list is collected, coded or classified, and '
                         'before its registration; found: ' + ', '.join(present))
    reviewed = {name: f'{REVIEWED}/{name}' for name in REVIEWED_SHA}
    missing = [p for p in (DESIGN, TEXT, TEST_LOG, REVIEW_CASES) + TESTED + tuple(reviewed.values()) if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    changed = [p for name, p in reviewed.items() if file_sha(root / p) != REVIEWED_SHA[name]]
    require(not changed, 'The reviewed copies of draft v06 differ from their SHA-256: ' + ', '.join(changed))
    require(code_without_module_docstring(root / SCRIPT) == code_without_module_docstring(root / reviewed['prevalence_classify_v01.py']),
            'The script differs from the reviewed script beyond its module docstring')
    for p in TESTS[:1] + (CASE_SCRIPT,):
        require(file_sha(root / p) == REVIEWED_SHA[Path(p).name], f'{p} differs from the reviewed file')
    cases = json.loads((root / REVIEW_CASES).read_text(encoding='utf-8'))
    require(cases.get('scripts', {}).get('current', {}).get('sha256') == REVIEWED_SHA['prevalence_classify_v01.py'],
            'The review-case outputs were not made with the reviewed script')
    design = json.loads((root / DESIGN).read_text(encoding='utf-8'))
    require(design.get('design_id') == DESIGN_ID and design.get('status') == DRAFT_STATUS, 'The design is not the draft')
    log = (root / TEST_LOG).read_text(encoding='utf-8')
    logged = logged_shas(log)
    stale = [p for p in TESTED if logged.get(p) != file_sha(root / p)]
    require(not stale, 'The test log does not list these files as they are now (run the tests again): ' + ', '.join(stale))
    summaries = [line for line in log.splitlines() if SUMMARY_LINE.match(line)]
    require(summaries and all('passed' in line and not re.search(r'failed|error|skipped', line) for line in summaries),
            'The test log does not report a passing run (every summary line passed only): ' + ' | '.join(summaries))
    t = (now or datetime.now(timezone.utc)).isoformat()
    design.update(status=FROZEN_STATUS, frozen_utc=t)
    text = json.dumps(design, ensure_ascii=False, indent=1) + '\n'
    record = dict(
        record_id='prevalence_design_freeze_record_v01', created_utc=t,
        design=dict(path=DESIGN, sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),
                    reviewed_sha256=REVIEWED_SHA['prevalence_design_v01.json'],
                    difference_from_reviewed='status and frozen_utc only'),
        script=dict(path=SCRIPT, sha256=file_sha(root / SCRIPT), reviewed_sha256=REVIEWED_SHA['prevalence_classify_v01.py'],
                    difference_from_reviewed='the status line of the module docstring; the code is identical (checked)'),
        text=dict(path=TEXT, sha256=file_sha(root / TEXT), reviewed_sha256=REVIEWED_SHA['PREVALENCE_DESIGN_DRAFT_v06.md'],
                  difference_from_reviewed='title, opening paragraph and the section of the decisions of 2026-11-18'),
        recorded={p: file_sha(root / p) for p in TESTS + (CASE_SCRIPT,) + OWN + (TEST_LOG, REVIEW_CASES) + tuple(reviewed.values())},
        absent_at_freeze=list(ABSENT),
        decisions=DECISIONS,
        before_any_list_is_opened=BEFORE_ANY_LIST,
        note=('Frozen before any corpus description, training record or benchmark list was opened, coded or classified. '
              'verify_frozen() checks the design, the script and the Chinese text; recorded holds the SHA-256 at the freeze of '
              'the tests, the case script, the freeze script, the test log, the review-case outputs and the reviewed copies of '
              'draft v06, and a later change of one of them is reported as a deviation with both versions. The OSF '
              'registration states its own time.'))
    (root / DESIGN).write_text(text, encoding='utf-8')
    with open(root / RECORD, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
    require(file_sha(root / DESIGN) == record['design']['sha256'], 'The design written differs from its SHA-256 in the record')
    return record


def verify_frozen(root=ROOT):
    """The freeze record exists, and the design, the script and the Chinese text are the frozen files."""
    root = Path(root)
    require((root / RECORD).is_file(), 'The prevalence design has no freeze record')
    rec = json.loads((root / RECORD).read_text(encoding='utf-8'))
    for key in ('design', 'script', 'text'):
        require(file_sha(root / rec[key]['path']) == rec[key]['sha256'], f"{rec[key]['path']} has changed since the freeze")
    design = json.loads((root / DESIGN).read_text(encoding='utf-8'))
    require(design.get('status') == FROZEN_STATUS and design.get('frozen_utc') == rec['created_utc'],
            'The design is not the one frozen by the record')
    return dict(record=RECORD, sha256=file_sha(root / RECORD), created_utc=rec['created_utc'])


def main():
    rec = freeze()
    print(json.dumps(dict(record=RECORD, sha256=file_sha(ROOT / RECORD), created_utc=rec['created_utc'], design=rec['design'],
                          script=rec['script'], text=rec['text']), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
