"""Item-by-item check of E4 against the formal run of the language-model module: every replacement of the derivation record
(protocol/llm_strength_derivation_v01.json) is listed again here and checked one by one (its kind, its old and new text, how
often the old text occurs); the derived scripts and tests are the frozen formal files with exactly these replacements and
nothing else; the E4 design differs from the formal design only at the declared paths, the learning rates are ten times the
formal ones, and every job of every session is the formal job with that learning rate."""
import json, os, re

os.environ['LLM_PILOT_TEST'] = '1'

import pytest

import analyze_llm_module_strength_v01 as A4
import build_llm_module_strength_colab_v01 as L4
import compare_llm_module_strength_predictions_v01 as C4
import repack_llm_module_strength_mirror_v01 as K4
import run_llm_module_formal_v01 as X0
import run_llm_module_strength_v01 as X4
import verify_llm_module_strength_session_v01 as Y4

R = X4.R
ROOT = R.ROOT
SPEC = json.loads((ROOT / 'protocol/llm_strength_derivation_v01.json').read_text(encoding='utf-8'))
FORMAL_RECORD = 'protocol/llm_module_formal_freeze_record_v01.json'
STRENGTH_RECORD = ROOT / 'protocol/llm_module_strength_freeze_record_v01.json'
PLACEHOLDER = "DESIGN_SHA = None      # written when the E4 design is frozen\n"
LR = {1e-07: 1e-06, 3e-08: 3e-07, 1e-06: 1e-05}          # formal -> E4 (1e-06 -> 1e-05: a wrong rate in a tampered record of a test)
NUMBERS = {78: 124, 83: 129, 84: 130, 89: 135}
FORMAL_SCRIPTS = ('run_llm_module_formal_v01', 'verify_llm_module_formal_session_v01', 'analyze_llm_module_formal_v01',
                  'compare_llm_module_formal_predictions_v01', 'build_llm_module_formal_colab_v01', 'repack_llm_module_formal_mirror_v01')
FIXED = {'design file': ('protocol/llm_module_formal_design_v01.json', 'protocol/llm_module_strength_design_v01.json'),
         'freeze record': ('protocol/llm_module_formal_freeze_record_v01.json', 'protocol/llm_module_strength_freeze_record_v01.json'),
         'evidence directory': ('evidence/llm_module_v01/formal', 'evidence/llm_strength_v01')}

EXPECTED = {
    'scripts/run_llm_module_strength_v01.py': ('scripts/run_llm_module_formal_v01.py', [
        ('design hash (written by the freeze of E4)', "DESIGN_SHA = '7c630ca4569ffa6496afd274d98af6ce1d5ca89b35572d31f676516859e93ab8'      # frozen formal design (protocol/llm_module_formal_freeze_record_v01.json)\n", 'DESIGN_SHA = None      # written when the E4 design is frozen\n', 1),
        ('design file', 'protocol/llm_module_formal_design_v01.json', 'protocol/llm_module_strength_design_v01.json', 2),
        ('script name', 'run_llm_module_formal_v01', 'run_llm_module_strength_v01', 1),
    ]),
    'scripts/verify_llm_module_strength_session_v01.py': ('scripts/verify_llm_module_formal_session_v01.py', [
        ('design file', 'protocol/llm_module_formal_design_v01.json', 'protocol/llm_module_strength_design_v01.json', 1),
        ('freeze record', 'protocol/llm_module_formal_freeze_record_v01.json', 'protocol/llm_module_strength_freeze_record_v01.json', 1),
        ('evidence directory', 'evidence/llm_module_v01/formal', 'evidence/llm_strength_v01', 1),
        ('script name', 'run_llm_module_formal_v01', 'run_llm_module_strength_v01', 2),
        ('run name', 'llm_formal_', 'llm_strength_', 3),
    ]),
    'scripts/analyze_llm_module_strength_v01.py': ('scripts/analyze_llm_module_formal_v01.py', [
        ('evidence directory', 'evidence/llm_module_v01/formal', 'evidence/llm_strength_v01', 2),
        ('script name', 'run_llm_module_formal_v01', 'run_llm_module_strength_v01', 1),
        ('script name', 'verify_llm_module_formal_session_v01', 'verify_llm_module_strength_session_v01', 1),
        ('run name', 'llm_module_formal_family_result_v01', 'llm_module_strength_family_result_v01', 1),
        ('run name', 'llm_module_formal_module_result_v01', 'llm_module_strength_module_result_v01', 1),
    ]),
    'scripts/compare_llm_module_strength_predictions_v01.py': ('scripts/compare_llm_module_formal_predictions_v01.py', [
        ('evidence directory', 'evidence/llm_module_v01/formal', 'evidence/llm_strength_v01', 1),
        ('script name', 'analyze_llm_module_formal_v01', 'analyze_llm_module_strength_v01', 2),
        ('script name', 'compare_llm_module_formal_predictions_v01', 'compare_llm_module_strength_predictions_v01', 1),
        ('script name', 'run_llm_module_formal_v01', 'run_llm_module_strength_v01', 1),
        ('script name', 'verify_llm_module_formal_session_v01', 'verify_llm_module_strength_session_v01', 1),
        ('run name', 'llm_module_formal_references_v01', 'llm_module_strength_references_v01', 1),
        ('run name', 'llm_module_formal_prediction_archive_v01', 'llm_module_strength_prediction_archive_v01', 1),
        ('run name', 'llm_module_formal_prediction_comparison_v01', 'llm_module_strength_prediction_comparison_v01', 1),
    ]),
    'scripts/build_llm_module_strength_colab_v01.py': ('scripts/build_llm_module_formal_colab_v01.py', [
        ('notebook number', 'NOTEBOOK_START = dict(emu=78, train=84)          # 78-83: the six emulation sessions; 84-89: the six training sessions', 'NOTEBOOK_START = dict(emu=124, train=130)        # 124-129: the six emulation sessions; 130-135: the six training sessions', 1),
        ('notebook text: no durations', '预计 {hours(jobs)} 小时（含安装与下载），期间请保持这个页面开着。', '运行期间请保持这个页面开着。', 2),
        ('notebook text: no durations', '3. 每个预计 {longest} 小时，期间保持页面开着；', '3. 运行期间保持页面开着；', 1),
        ('notebook text: run name', '语言模型模块正式运行', '语言模型模块 E4（学习率乘 10）', 6),
        ('notebook text: run name', '这个 Notebook 是正式运行的一个', '这个 Notebook 是 E4 的一个', 2),
        ('notebook text: run name', '任何正式训练之前', '任何 E4 训练会话之前', 1),
        ('design file', 'protocol/llm_module_formal_design_v01.json', 'protocol/llm_module_strength_design_v01.json', 1),
        ('evidence directory', 'evidence/llm_module_v01/formal', 'evidence/llm_strength_v01', 1),
        ('script name', 'run_llm_module_formal_v01', 'run_llm_module_strength_v01', 2),
        ('script name', 'verify_llm_module_formal_session_v01', 'verify_llm_module_strength_session_v01', 2),
        ('script name', 'compare_llm_module_formal_predictions_v01', 'compare_llm_module_strength_predictions_v01', 1),
        ('script name', 'repack_llm_module_formal_mirror_v01', 'repack_llm_module_strength_mirror_v01', 1),
        ('script name', 'build_llm_module_formal_colab_v01', 'build_llm_module_strength_colab_v01', 1),
        ('run name', 'llm_module_formal_continuation_v01', 'llm_module_strength_continuation_v01', 1),
        ('bundle name', 'START_HERE_LLM_FORMAL_', 'START_HERE_LLM_STRENGTH_', 3),
        ('run name', 'LLM formal session', 'LLM strength session', 3),
        ('run name', 'LLM formal rehearsal', 'LLM strength rehearsal', 3),
        ('run name', 'llm_formal_', 'llm_strength_', 14),
    ]),
    'scripts/repack_llm_module_strength_mirror_v01.py': ('scripts/repack_llm_module_formal_mirror_v01.py', [
        ('script name', 'repack_llm_module_formal_mirror_v01', 'repack_llm_module_strength_mirror_v01', 1),
        ('run name', 'llm_formal_', 'llm_strength_', 3),
    ]),
    'scripts/test_run_llm_module_strength_v01.py': ('scripts/test_run_llm_module_formal_v01.py', [
        ('script name', 'run_llm_module_formal_v01', 'run_llm_module_strength_v01', 2),
        ('run name', 'llm_formal_', 'llm_strength_', 1),
        ('learning rate (tests)', 'dict(qwen3_17b=1e-07, eurollm_17b=1e-07, granite4_1b=3e-08)', 'dict(qwen3_17b=1e-06, eurollm_17b=1e-06, granite4_1b=3e-07)', 1),
        ('learning rate (tests)', "j['lr'] == 3e-08", "j['lr'] == 3e-07", 2),
    ]),
    'scripts/test_verify_llm_module_strength_session_v01.py': ('scripts/test_verify_llm_module_formal_session_v01.py', [
        ('script name', 'verify_llm_module_formal_session_v01', 'verify_llm_module_strength_session_v01', 2),
        ('script name', 'run_llm_module_formal_v01', 'run_llm_module_strength_v01', 1),
        ('run name', 'llm_formal_', 'llm_strength_', 2),
        ('learning rate (tests)', 'update(lr=1e-06)', 'update(lr=1e-05)', 1),
    ]),
    'scripts/test_analyze_llm_module_strength_v01.py': ('scripts/test_analyze_llm_module_formal_v01.py', [
        ('script name', 'analyze_llm_module_formal_v01', 'analyze_llm_module_strength_v01', 2),
    ]),
    'scripts/test_analyze_llm_module_strength_sessions_v01.py': ('scripts/test_analyze_llm_module_formal_sessions_v01.py', [
        ('script name', 'analyze_llm_module_formal_v01', 'analyze_llm_module_strength_v01', 1),
        ('script name', 'verify_llm_module_formal_session_v01', 'verify_llm_module_strength_session_v01', 1),
        ('learning rate (tests)', "result['learning_rate'] == 1e-07", "result['learning_rate'] == 1e-06", 1),
    ]),
    'scripts/test_compare_llm_module_strength_predictions_v01.py': ('scripts/test_compare_llm_module_formal_predictions_v01.py', [
        ('script name', 'compare_llm_module_formal_predictions_v01', 'compare_llm_module_strength_predictions_v01', 2),
        ('script name', 'analyze_llm_module_formal_v01', 'analyze_llm_module_strength_v01', 1),
        ('script name', 'verify_llm_module_formal_session_v01', 'verify_llm_module_strength_session_v01', 1),
    ]),
    'scripts/test_build_llm_module_strength_colab_v01.py': ('scripts/test_build_llm_module_formal_colab_v01.py', [
        ('notebook number', '{78 + k}', '{124 + k}', 2),
        ('notebook number', '{84 + k}', '{130 + k}', 1),
        ('notebook number', "'89_colab_llm_formal_", "'135_colab_llm_formal_", 2),
        ('script name', 'build_llm_module_formal_colab_v01', 'build_llm_module_strength_colab_v01', 2),
        ('script name', 'run_llm_module_formal_v01', 'run_llm_module_strength_v01', 2),
        ('run name', 'llm_module_formal_prediction_archive_v01', 'llm_module_strength_prediction_archive_v01', 1),
        ('run name', 'LLM formal session', 'LLM strength session', 2),
        ('run name', 'LLM formal rehearsal', 'LLM strength rehearsal', 1),
        ('run name', 'llm_formal_', 'llm_strength_', 17),
    ]),
    'scripts/test_repack_llm_module_strength_mirror_v01.py': ('scripts/test_repack_llm_module_formal_mirror_v01.py', [
        ('script name', 'repack_llm_module_formal_mirror_v01', 'repack_llm_module_strength_mirror_v01', 2),
        ('run name', 'llm_formal_', 'llm_strength_', 2),
    ]),
}


ITEMS = [(derived, i) for derived, (_, reps) in EXPECTED.items() for i in range(len(reps))]


def entry(derived):
    return next(e for e in SPEC['files'] if e['derived'] == derived)


def text_before(derived, i):
    """The text of the source after the first i replacements of its entry."""
    source, reps = EXPECTED[derived]
    text = (ROOT / source).read_text(encoding='utf-8')
    for _, old, new, _ in reps[:i]:
        text = text.replace(old, new)
    return text


def numbers(s):
    return [float(x) for x in re.findall(r'\d+e-\d+', s)]


def test_the_record_lists_exactly_these_replacements():
    assert [e['derived'] for e in SPEC['files']] == list(EXPECTED) and set(SPEC['kinds']) >= {k for _, reps in EXPECTED.values() for k, *_ in reps}
    for derived, (source, reps) in EXPECTED.items():
        e = entry(derived)
        assert e['source'] == source and [(r['kind'], r['old'], r['new'], r['count']) for r in e['replacements']] == reps


def test_sources_are_the_frozen_formal_files():
    fr = json.loads((ROOT / FORMAL_RECORD).read_text())
    assert SPEC['formal_freeze_record'] == dict(path=FORMAL_RECORD, sha256=R.file_sha(ROOT / FORMAL_RECORD))
    pinned = {fr['scripts'][k]: fr[k + '_sha256'] for k in fr['scripts'] if k + '_sha256' in fr}
    pinned.update(fr['files'])
    for e in SPEC['files']:
        assert e['source_sha256'] == pinned[e['source']] == R.file_sha(ROOT / e['source']), e['source']


@pytest.mark.parametrize('derived,i', ITEMS, ids=[f'{d.split("/")[-1]}#{i}' for d, i in ITEMS])
def test_one_replacement(derived, i):
    """One replacement: how often its old text occurs where it is applied, and what kind of change it is."""
    source, reps = EXPECTED[derived]
    kind, old, new, count = reps[i]
    assert old != new and text_before(derived, i).count(old) == count and count >= 1
    test_file = derived.startswith('scripts/test_')
    if kind in FIXED:
        assert (old, new) == FIXED[kind]
    elif kind == 'design hash (written by the freeze of E4)':
        assert derived == 'scripts/run_llm_module_strength_v01.py' and old.startswith("DESIGN_SHA = '7c630ca4") and new == PLACEHOLDER
    elif kind == 'script name':
        assert old in FORMAL_SCRIPTS and new == old.replace('_formal_', '_strength_') and (ROOT / f'scripts/{new}.py').is_file()
    elif kind == 'run name':
        assert new == old.replace('formal', 'strength') and 'formal' in old
    elif kind == 'bundle name':
        assert (old, new) == ('START_HERE_LLM_FORMAL_', 'START_HERE_LLM_STRENGTH_')
    elif kind == 'notebook number':
        assert ' '.join(re.sub(r'\d+', lambda m: str(NUMBERS[int(m.group())]), old).split()) == ' '.join(new.split())
    elif kind == 'notebook text: run name':
        assert derived == 'scripts/build_llm_module_strength_colab_v01.py' and '正式' in old and 'E4' in new and '正式' not in new
    elif kind == 'notebook text: no durations':
        assert derived == 'scripts/build_llm_module_strength_colab_v01.py' and '预计' in old and not any(w in new for w in ('预计', '小时', '分钟'))
    elif kind == 'learning rate (tests)':
        assert test_file and numbers(old) and [LR[x] for x in numbers(old)] == numbers(new) and re.sub(r'\d+e-\d+', 'X', old) == re.sub(r'\d+e-\d+', 'X', new)
    else:
        pytest.fail('kind not allowed: ' + kind)


def test_derived_files_are_the_sources_with_the_replacements_and_nothing_else():
    rec = json.loads(STRENGTH_RECORD.read_text()) if STRENGTH_RECORD.is_file() else None
    for derived, (source, reps) in EXPECTED.items():
        text = SPEC['header'].format(source=source) + text_before(derived, len(reps))
        current = (ROOT / derived).read_text(encoding='utf-8')
        if derived == 'scripts/run_llm_module_strength_v01.py' and rec is not None:          # after the freeze: the hash of the frozen E4 design
            assert rec['design']['sha256'] == R.file_sha(X4.DESIGN) == X4.DESIGN_SHA
            text = text.replace(PLACEHOLDER, f"DESIGN_SHA = '{rec['design']['sha256']}'      # frozen E4 design (protocol/llm_module_strength_freeze_record_v01.json)\n")
        assert current == text, derived


def test_no_name_of_the_formal_run_is_left():
    banned = ('llm_formal_', 'evidence/llm_module_v01/formal', 'protocol/llm_module_formal_design', 'protocol/llm_module_formal_freeze_record',
              'START_HERE_LLM_FORMAL', 'LLM formal session', 'LLM formal rehearsal', '语言模型模块正式运行') + FORMAL_SCRIPTS
    for e in SPEC['files']:
        body = (ROOT / e['derived']).read_text(encoding='utf-8').split('\n', 1)[1]          # after the header line, which names the source
        assert not [b for b in banned if b in body], e['derived']
    builder = (ROOT / 'scripts/build_llm_module_strength_colab_v01.py').read_text(encoding='utf-8')
    texts = builder[builder.index('def texts('):builder.index('def cells(')] + builder[builder.index('    listing = '):builder.index('    return payload, notebooks, manifest, instructions')]
    assert not any(w in texts for w in ('预计', '小时', '分钟')) and '正式' not in texts


def diff_paths(a, b, prefix=''):
    out = set()
    for k in set(a) | set(b):
        p = prefix + k
        if k not in a or k not in b:
            out.add(p)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out |= diff_paths(a[k], b[k], p + '.')
        elif a[k] != b[k]:
            out.add(p)
    return out


def test_the_design_differs_only_where_declared():
    formal, e4 = (json.loads((ROOT / p).read_text()) for p in (SPEC['design']['formal'], SPEC['design']['derived']))
    assert diff_paths(formal, e4) == set(SPEC['design']['changes'])
    assert {f: v['learning_rate'] for f, v in e4['families'].items()} == {f: LR[v['learning_rate']] for f, v in formal['families'].items()} == dict(qwen3_17b=1e-06, eurollm_17b=1e-06, granite4_1b=3e-07)
    assert all(v['learning_rate'] == 10 * v['learning_rate_formal'] and v['learning_rate_formal'] == formal['families'][f]['learning_rate'] for f, v in e4['families'].items())
    b = e4['base']
    for key in [k for k in b if k + '_sha256' in b]:
        assert b[key + '_sha256'] is not None and R.file_sha(ROOT / b[key]) == b[key + '_sha256'], key
    assert b['derivation'] == 'protocol/llm_strength_derivation_v01.json' and b['formal_design_sha256'] == R.file_sha(X0.DESIGN) == X0.DESIGN_SHA
    assert e4['status'] in ('draft_not_frozen', 'frozen_before_any_emulation_or_training') and (e4['frozen_utc'] is None) == (e4['status'] == 'draft_not_frozen')


def test_every_job_is_the_formal_job_with_ten_times_the_learning_rate():
    d0, d4 = X0.design(), X4.design()
    man = X4.open_worlds(d4)
    assert X0.open_worlds(d0) == man and len(man['world_keys']) == 16
    assert X4.sessions(d4) == X0.sessions(d0) and len(X4.sessions(d4)) == 12
    lists = [(s, None, None) for s in X0.sessions(d0)] + [('qwen3_17b_emu_a', 'emu_qwen3_17b_world_03_L', 1), ('granite4_1b_train_b', 'f_eval_granite4_1b_world_10', 2)]
    for session, resume, part in lists:
        j0, j4 = X0.job_list(session, d0, man, resume, part), X4.job_list(session, d4, man, resume, part)
        assert len(j0) == len(j4) and len(j0) >= 2
        for a, b in zip(j0, j4):
            if 'lr' in a:
                assert b['lr'] == LR[a['lr']] == d4['families'][a['family']]['learning_rate'] and dict(a, lr=None) == dict(b, lr=None)
            else:
                assert a == b


def test_names_directories_and_numbers():
    assert Y4.EVIDENCE == ROOT / 'evidence/llm_strength_v01' and A4.OUT_ROOT == ROOT / 'evidence/llm_strength_v01/analysis' and C4.ARCHIVE == ROOT / 'evidence/llm_strength_v01/predictions'
    assert C4.ARCHIVE_FILE == 'evidence/llm_strength_v01/predictions/ARCHIVE_MANIFEST.json' == L4.ARCHIVE_FILE and Y4.FREEZE_RECORD == STRENGTH_RECORD
    assert Y4.MANIFESTS == dict(emu=ROOT / 'dist/llm_strength_emulation_bundle_manifest_v01.json', train=ROOT / 'dist/llm_strength_training_bundle_manifest_v01.json')
    assert L4.NOTEBOOK_START == dict(emu=124, train=130) and L4.NAMES['emu']['zip'] == 'pretraining_exposure_llm_strength_emulation_v01.zip'
    assert X4.DESIGN == ROOT / 'protocol/llm_module_strength_design_v01.json' and Y4.RUNNER == 'scripts/run_llm_module_strength_v01.py' and Y4.DESIGN == 'protocol/llm_module_strength_design_v01.json'
    assert K4.RUN_ID.fullmatch('llm_strength_qwen3_17b_emu_a_v01_20261126T000000_000000Z') and not K4.RUN_ID.fullmatch('llm_formal_qwen3_17b_emu_a_v01_20261126T000000_000000Z')
    assert A4.X is X4 and A4.Y is Y4 and C4.A is A4 and L4.X is X4 and L4.Y is Y4 and X4.R is X0.R and X4.E is X0.E          # the frozen pilot runner and emulation module, shared
