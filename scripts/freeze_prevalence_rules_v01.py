"""Freeze of the implementation rules of the series-level classification of the prevalence study (an addendum to the
registered design: Chinese text protocol/PREVALENCE_CLASSIFICATION_RULES_v01.md, OSF text in English
protocol/PREVALENCE_CLASSIFICATION_RULES_v01_en.md) with the implementation and its tests, before the addendum is
registered, before the second coder's round-2 table is opened and before any identification or classification on real data.

Checks: no freeze record; none of the paths of ABSENT exists (the registration record of these rules, the comparison and
the consensus of round 2, the returned table of the second coder, the outputs of the run, the fev result files); the
prevalence design is frozen (freeze_prevalence_design_v01.verify_frozen()); the drafts v03 as reviewed have their
SHA-256; every file of the table of fixed inputs (section 8) has the SHA-256 the text gives; the test log lists every
tested file with the SHA-256 it has now and reports passed tests only. The frozen texts are written from the reviewed
drafts with the changes of frozen_texts() only (title, status paragraph, decisions and version notes of the Chinese text;
the first line of the English text), and the record last, created exclusively.
Record (protocol/prevalence_rules_freeze_record_v01.json): created_utc; the two texts and the four scripts (path, SHA-256),
which verify_frozen() checks; the reviewed drafts; the fixed inputs; the frozen design record; the SHA-256 at the freeze of
the tests, this script and the test log; the decisions; the steps before the run.
Usage (project root): python3 scripts/freeze_prevalence_rules_v01.py
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib, json, re, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze_prevalence_design_v01 as FZD  # noqa: E402

RECORD = 'protocol/prevalence_rules_freeze_record_v01.json'
TEXT = 'protocol/PREVALENCE_CLASSIFICATION_RULES_v01.md'
TEXT_EN = 'protocol/PREVALENCE_CLASSIFICATION_RULES_v01_en.md'
DRAFT = 'protocol/PREVALENCE_CLASSIFICATION_RULES_DRAFT_v03.md'
DRAFT_EN = 'protocol/PREVALENCE_CLASSIFICATION_RULES_DRAFT_v03_en.md'
REVIEWED_SHA = {DRAFT: '0f09f60c1ae02256b53273e413dd5631f48da0aefd833b538c1ce70d209728d0',     # draft v03 as reviewed
                DRAFT_EN: '526fed1b9962e4f87be4ebb8c6609283fa25c8ab23333f35193b31c94cdb420b'}
SCRIPTS = ('scripts/prevalence_rules_v01.py', 'scripts/prevalence_engine_v01.py', 'scripts/prevalence_inputs_v01.py',
           'scripts/prevalence_run_v01.py')
TESTS = ('scripts/test_prevalence_rules_v01.py', 'scripts/test_prevalence_engine_v01.py',
         'scripts/test_prevalence_inputs_v01.py', 'scripts/test_prevalence_run_v01.py',
         'scripts/test_freeze_prevalence_rules_v01.py')
OWN = ('scripts/freeze_prevalence_rules_v01.py',)
TESTED = SCRIPTS + TESTS + OWN
EVIDENCE = 'evidence/prevalence_v01/rules_v01'
TEST_LOG = EVIDENCE + '/TESTS_FREEZE_v01.log'
CODING = 'evidence/prevalence_v01/coding_v01'
FEV = 'data/prevalence_v01/raw/github/autogluon__fev/844509e5211292620fbd9d5f24695f1d27da767a'
ABSENT = ('protocol/prevalence_rules_registration_record_v01.json', CODING + '/second_coder_v2.1_returned',
          CODING + '/comparison_round2_v01', CODING + '/consensus_round2_v01', 'evidence/prevalence_v01/classification_v01',
          FEV + '/benchmarks/fev_bench/results')
DECISIONS = [
    '2026-11-23: draft v01 approved; item 4 of section 1.4 (the projection restricted to the daily series each label '
    'applies to) is kept.',
    '{date}: draft v03 approved; the rules (Chinese and English texts) are frozen with the implementation and its tests.',
]
BEFORE_RUN = [
    'register the frozen texts with this record on OSF (submitted by the author) and write the registration record '
    'protocol/prevalence_rules_registration_record_v01.json',
    'open the returned table of the second coder, compare the two round-2 codings, resolve every disagreement and write '
    'the round-2 consensus',
    'retrieve the fev result files and use them only when their git blob SHA equals section 8',
    'run scripts/prevalence_run_v01.py on the consensus (it refuses without the registration record or with changed frozen '
    'files); list the identity conflicts for both coders; recompute the results independently',
]
LOG_LINE = re.compile(r'^\s+([0-9a-f]{64})  (scripts/\S+)$')
SUMMARY_LINE = re.compile(r'^\d+ (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b')
INPUT_ROW = re.compile(r'^\| [^|]+ \| `([^`]+)` \| `([0-9a-f]{64})` \|$')


class FreezeError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise FreezeError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def logged_shas(text):
    return {m.group(2): m.group(1) for m in map(LOG_LINE.match, text.splitlines()) if m}


def fixed_inputs(text):
    """{path: SHA-256} of the table of fixed inputs (section 8) of the Chinese text."""
    return {m.group(1): m.group(2) for m in map(INPUT_ROW.match, text.splitlines()) if m}


def _swap(text, old, new):
    require(text.count(old) == 1, f'The reviewed draft does not hold exactly one: {old[:40]}')
    return text.replace(old, new)


def frozen_texts(draft, draft_en, date):
    """The frozen Chinese and English texts from the reviewed drafts (date: the Perth date of the freeze)."""
    zh = _swap(draft, '# 普遍性研究补登记（草稿 v03）：', '# 普遍性研究补登记（冻结版）：')
    zh = _swap(zh, '状态：草稿。v01 起草并审定于 2026-11-23（珀斯时间），v02 同日补充第 2.4 节和第 7 节，v03 于 2026-11-24 补充实施的'
                   '细节（见文末版本说明）。此时第二轮编码正在进行，第二位编码者的编码表尚未交回、尚未打开；冻结的判定脚本没有在真实'
                   '数据上运行过。',
               f'状态：冻结。v01 起草并审定于 2026-11-23（珀斯时间），v02 同日补充第 2.4 节和第 7 节，v03 于 2026-11-24 补充实施的'
               f'细节；v03 于 {date} 审定，与实施脚本和测试一起冻结（冻结记录 `{RECORD}`）。冻结时第二位编码者的编码表已经交回，'
               f'尚未打开；冻结的判定脚本没有在真实数据上运行过。')
    zh = _swap(zh, '- 2026-11-23：草稿 v01 审定；第 1.4 节第 4 项（只用每条标注所适用的日序列做投影）保留。\n',
               '- 2026-11-23：草稿 v01 审定；第 1.4 节第 4 项（只用每条标注所适用的日序列做投影）保留。\n'
               f'- {date}：草稿 v03 审定；规则文本（中文和英文）与实施脚本、测试一起冻结。\n')
    require(zh.endswith('\n'), 'The reviewed draft ends with a line break')
    zh += f'- 冻结版（{date}）：草稿 v03 的原文，只改了标题、状态说明、第 11 节和本节。\n'
    en = _swap(draft_en, '# Draft v03 of the OSF text (English). Not frozen; for review together with the Chinese draft.',
               f'# OSF text (English) of the frozen rules: draft v03, frozen on {date} with the Chinese text, the '
               f'implementation and its tests.')
    return zh, en


def freeze(root=ROOT, now=None):
    root = Path(root)
    require(not (root / RECORD).exists(), 'The rules are frozen once; the freeze record exists')
    present = [p for p in ABSENT if (root / p).exists()]
    require(not present, 'The rules are frozen before their registration, before the second coder\'s table is opened and '
                         'before any run on real data; found: ' + ', '.join(present))
    for p in (TEXT, TEXT_EN):
        require(not (root / p).exists(), f'{p} exists; the frozen texts are written by the freeze')
    missing = [p for p in (DRAFT, DRAFT_EN, TEST_LOG) + TESTED if not (root / p).is_file()]
    require(not missing, 'Missing files: ' + ', '.join(missing))
    changed = [p for p, s in REVIEWED_SHA.items() if file_sha(root / p) != s]
    require(not changed, 'The drafts differ from the reviewed ones: ' + ', '.join(changed))
    FZD.verify_frozen(root)
    draft = (root / DRAFT).read_text(encoding='utf-8')
    inputs = fixed_inputs(draft)
    require(len(inputs) == 23, f'The table of fixed inputs has {len(inputs)} files, not 23')
    wrong = [p for p, s in inputs.items() if not (root / p).is_file() or file_sha(root / p) != s]
    require(not wrong, 'Fixed inputs differ from section 8: ' + ', '.join(wrong))
    log = (root / TEST_LOG).read_text(encoding='utf-8')
    logged = logged_shas(log)
    stale = [p for p in TESTED if logged.get(p) != file_sha(root / p)]
    require(not stale, 'The test log does not list these files as they are now (run the tests again): ' + ', '.join(stale))
    summaries = [line for line in log.splitlines() if SUMMARY_LINE.match(line)]
    require(summaries and all('passed' in line and not re.search(r'failed|error|skipped', line) for line in summaries),
            'The test log does not report a passing run (every summary line passed only): ' + ' | '.join(summaries))
    now = now or datetime.now(timezone.utc)
    t = now.isoformat()
    date = (now + timedelta(hours=8)).date().isoformat()                 # Perth (UTC+8, no daylight saving)
    zh, en = frozen_texts(draft, (root / DRAFT_EN).read_text(encoding='utf-8'), date)
    sha_text = lambda s: hashlib.sha256(s.encode('utf-8')).hexdigest()
    record = dict(
        record_id='prevalence_rules_freeze_record_v01', created_utc=t,
        text=dict(path=TEXT, sha256=sha_text(zh), reviewed=DRAFT, reviewed_sha256=REVIEWED_SHA[DRAFT],
                  difference_from_reviewed='the title, the status paragraph, section 11 and the version notes'),
        text_en=dict(path=TEXT_EN, sha256=sha_text(en), reviewed=DRAFT_EN, reviewed_sha256=REVIEWED_SHA[DRAFT_EN],
                     difference_from_reviewed='the first line'),
        scripts={p: file_sha(root / p) for p in SCRIPTS},
        design=dict(freeze_record=FZD.RECORD, sha256=file_sha(root / FZD.RECORD), verified='verify_frozen() passed'),
        inputs=inputs,
        recorded={p: file_sha(root / p) for p in TESTS + OWN + (TEST_LOG,)},
        absent_at_freeze=list(ABSENT),
        decisions=[d.format(date=date) for d in DECISIONS],
        before_the_run=BEFORE_RUN,
        note=('Frozen before the registration of these rules, before the returned table of the second coder was opened and '
              'before any identification or classification on real data; an input check on the first coding had read the '
              'data and counted series only (section 10). verify_frozen() checks the two texts and the four scripts; '
              'recorded holds the SHA-256 at the freeze of the tests, this script and the test log, and a later change of '
              'one of them is reported as a deviation with both versions. The OSF registration states its own time.'))
    (root / TEXT).write_text(zh, encoding='utf-8')
    (root / TEXT_EN).write_text(en, encoding='utf-8')
    with open(root / RECORD, 'x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=1) + '\n')
    require(file_sha(root / TEXT) == record['text']['sha256'] and file_sha(root / TEXT_EN) == record['text_en']['sha256'],
            'The texts written differ from their SHA-256 in the record')
    return record


def verify_frozen(root=ROOT):
    """The freeze record exists, and the two texts and the four scripts are the frozen files."""
    root = Path(root)
    require((root / RECORD).is_file(), 'The prevalence rules have no freeze record')
    rec = json.loads((root / RECORD).read_text(encoding='utf-8'))
    for key in ('text', 'text_en'):
        require(file_sha(root / rec[key]['path']) == rec[key]['sha256'], f"{rec[key]['path']} has changed since the freeze")
    for p, s in rec['scripts'].items():
        require(file_sha(root / p) == s, f'{p} has changed since the freeze')
    return rec


if __name__ == '__main__':
    print(json.dumps(freeze(), ensure_ascii=False, indent=1))
