"""Simulation tests of the comparison runner (design protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md, section 3).

The tests of the registered runner (scripts/test_hubble_eval_runner_v02.py, design osf.io/c9y82), unchanged except
that they run the comparison runner on models of the comparison design, with two tests added: the model specification
of each of the 17 models, and an 8B model (four weight files) through the runner. Uses fake_lm_eval_v02.py and a test
mapping with the item counts of the real tasks; no model and no network. With --real-harness <python> it also runs the
pinned harness with its dummy model: the whole frozen mapping is checked through the runner (all eight tasks, every
item) and a save failure of the real harness (exit code 0 without output files) is reproduced.

    python -I scripts/test_hubble_comparison_runner_v01.py [--real-harness <python> --task-dir <dir> --mapping <dir>]
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_comparison_common_v01 as C  # noqa: E402
import hubble_comparison_runner_v01 as R  # noqa: E402

ROLE, OTHER = '1b500b_p', '1b500b_s'  # two models of the comparison design in place of the registered P and S

FAKE = HERE / 'fake_lm_eval_v02.py'
RESULTS = []


def make_test_mapping(d):
    """A mapping with the structure and item counts of the real one; documents carry only their key fields."""
    d = Path(d)
    d.mkdir(parents=True)
    configs = {}
    levels = [lv for lv in C.LEVELS for _ in range(C.LEVEL_COUNTS[lv])]
    for task in C.TASK_ORDER:
        t = C.TASKS[task]
        rows = []
        for u, lv in enumerate(levels):
            if t['unit'] == 'item':
                keys = [[10_000 + u, u % 7, lv][:len(C.KEY_FIELDS[t['dataset']]) - 1] + [lv]]
                members = [('item', lv, lv)]
            else:
                keys = [[20_000 + 2 * u, 20_001 + 2 * u, lv], [20_001 + 2 * u, 20_000 + 2 * u, 0]]
                members = [('first', lv, lv), ('second', 0, lv)]
            for key, (member, own, pair) in zip(keys, members):
                i = len(rows)
                doc = dict(zip(C.KEY_FIELDS[t['dataset']], key))
                item_set = ('inserted' if member in ('item', 'first') and pair >= 1 else
                            'never_inserted' if member == 'item' else 'sibling' if pair >= 1 else 'far')
                rows.append(dict(doc_id=i, unit=u, member=member, own_level=own, pair_level=pair, item_set=item_set,
                                 h3b=int(t['dataset'] == 'winogrande-infill' and member == 'first' and pair == 0),
                                 key_json=R.canonical_json(key), doc_hash=R.doc_hash_of(doc),
                                 prompt_hash=hashlib.sha256(f'{task}|prompt|{i}'.encode()).hexdigest(),
                                 target_hash=hashlib.sha256(f'{task}|target|{i}'.encode()).hexdigest()))
        assert len(rows) == t['n']
        with open(d / f'MAPPING_{task}.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        configs[task] = dict(task=task, dataset_kwargs=dict(revision=C.DATASETS[t['dataset']]['revision']),
                             note='test configuration')
    (d / 'TASK_CONFIGS.json').write_text(json.dumps(configs, indent=1))
    files = {p.name: C.sha256_file(p) for p in sorted(d.iterdir())}
    C.write_json_atomic(d / 'MAPPING_MANIFEST.json', dict(description='test mapping', files=files))
    return d


class Env:
    def __init__(self, base, mapping_dir):
        self.base = Path(tempfile.mkdtemp(dir=base))
        self.root, self.work = self.base / 'root', self.base / 'work'
        self.mapping_dir = mapping_dir
        self.mapping = R.load_mapping_with_hash(mapping_dir)
        self.harness = [sys.executable, '-I', '-B', str(FAKE)]
        self.task_dir = self.base / 'task_dir_unused'

    def env(self, fault='', scores=None, token=None):
        e = dict(os.environ, FAKE_LM_EVAL_MAPPING=str(self.mapping_dir), FAKE_LM_EVAL_FAULT=fault)
        for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
            e.pop(name, None)
        if token:
            e['HF_TOKEN'] = token
        if scores:
            e['FAKE_LM_EVAL_SCORES'] = str(scores)
        return e

    def run(self, role=ROLE, task='mmlu_hubble', fault='', spec=None, **kw):
        spec = spec or R.model_spec('hubble', role=role)
        return R.run_pair(self.root, self.work, role, task, spec, self.harness, self.task_dir, self.mapping,
                          env=self.env(fault, kw.pop('scores', None), kw.pop('token', None)), **kw)

    def attempts(self, role=ROLE, task='mmlu_hubble'):
        p = R.pair_dir(self.root, role, task)
        return sorted(x.name for x in p.iterdir()) if p.exists() else []

    def aside(self, role=ROLE, task='mmlu_hubble'):
        p = R.aside_dir(self.root, role, task)
        return sorted(str(x.relative_to(p)) for x in p.rglob('*') if x.parent.parent == p) if p.exists() else []


def test(fn):
    def wrapper(*args):
        t0 = time.monotonic()
        try:
            fn(*args)
            RESULTS.append(dict(test=fn.__name__, passed=True, seconds=round(time.monotonic() - t0, 2)))
            print('PASS', fn.__name__, flush=True)
        except Exception:  # noqa: BLE001
            RESULTS.append(dict(test=fn.__name__, passed=False, error=traceback.format_exc()[-2000:]))
            print('FAIL', fn.__name__, traceback.format_exc(), flush=True)
    wrapper.__name__ = fn.__name__
    return wrapper


def failed_names(out):
    return {c['name'] for c in out.get('failed_criteria', [])}


@test
def test_complete_then_skip(base, mdir):
    e = Env(base, mdir)
    out = e.run()
    assert out['outcome'] == 'complete', out
    names = e.attempts()
    assert len(names) == 2 and names[1] == names[0] + '.manifest.json', names
    m = json.loads((R.pair_dir(e.root, ROLE, 'mmlu_hubble') / names[1]).read_text())
    assert m['status'] == 'complete' and m['exit_code'] == 0 and m['completion_check']['passed']
    assert all(len(v['sha256']) == 64 for v in m['files'].values()) and len(m['files']) == 5, m['files'].keys()
    again = e.run()
    assert again['outcome'] == 'already_done' and again['attempt'] == out['attempt'], again
    assert e.attempts() == names and not e.aside()


@test
def test_all_tasks_and_item_counts(base, mdir):
    e = Env(base, mdir)
    for task in C.TASK_ORDER:
        out = e.run(task=task)
        assert out['outcome'] == 'complete', (task, out)


@test
def test_exit_code_nonzero_then_rerun(base, mdir):
    e = Env(base, mdir)
    out = e.run(fault='exit1')
    assert out['outcome'] == 'failed' and 'exit_code_zero' in failed_names(out), out
    first = out['attempt']
    out2 = e.run()
    assert out2['outcome'] == 'complete' and out2['attempt'] != first
    assert sorted(out2['moved_aside']) == sorted([first, first + '.manifest.json']), out2
    assert len(e.attempts()) == 2


@test
def test_swallowed_save_error_exit_zero(base, mdir):
    e = Env(base, mdir)
    out = e.run(fault='no_files')
    assert out['outcome'] == 'failed' and out['exit_code'] == 0, out
    assert {'one_aggregated_results_file', 'one_per_item_samples_file'} <= failed_names(out), out


@test
def test_output_faults(base, mdir):
    expected = {
        'truncate': {'item_count_in_samples', 'doc_ids_complete_and_unique', 'task_hash'},
        'missing_doc': {'item_count_in_samples', 'doc_ids_complete_and_unique'},
        'duplicate_doc': {'item_count_in_samples', 'items_match_mapping'},
        'wrong_doc_hash': {'items_match_mapping', 'task_hash'},
        'wrong_key': {'items_match_mapping'},
        'wrong_revision': {'task_config_identical', 'dataset_revision'},
        'wrong_model_args': {'model_and_model_args'},
        'wrong_aggregate': {'aggregates_equal_item_means'},
        'wrong_task_hash': {'task_hash'},
        'extra_file': {'no_other_output_files'},
        'nonbinary': {'items_match_mapping'},
        'no_results': {'one_aggregated_results_file'},
        'wrong_batch_size': {'run_settings'},
        'wrong_seed': {'run_settings'},
        'set_limit': {'run_settings'},
        'wrong_version': {'version_and_shots'},
        'wrong_shots': {'version_and_shots'},
        'extra_task': {'only_this_task'},
        'wrong_n_samples': {'item_count_in_results'},
        'wrong_filter': {'items_match_mapping'},
        'doc_altered': {'items_match_mapping'},
        'extra_item': {'item_count_in_samples', 'items_match_mapping'},
    }
    exactly = {'wrong_batch_size', 'wrong_seed', 'set_limit', 'wrong_version', 'wrong_shots', 'extra_task',
               'wrong_n_samples', 'wrong_filter', 'doc_altered', 'wrong_doc_hash', 'wrong_aggregate', 'extra_file',
               'nonbinary'}
    e = Env(base, mdir)
    for fault, names in expected.items():
        out = e.run(fault=fault)
        assert out['outcome'] == 'failed', (fault, out)
        assert names <= failed_names(out), (fault, failed_names(out))
        if fault in exactly:  # the criterion named is the only one that catches this fault
            assert failed_names(out) == names, (fault, failed_names(out))
    out = e.run()
    assert out['outcome'] == 'complete'
    assert len(list(R.aside_dir(e.root, ROLE, 'mmlu_hubble').rglob('*.manifest.json'))) == len(expected)


@test
def test_interruption_kills_runner_and_harness(base, mdir):
    e = Env(base, mdir)
    pidfile = e.base / 'harness.pid'
    cmd = [sys.executable, '-I', '-B', str(HERE / 'hubble_comparison_runner_v01.py'), 'run', '--root', str(e.root), '--work',
           str(e.work), '--role', ROLE, '--task', 'piqa_hubble', '--task-dir', str(e.task_dir), '--mapping',
           str(mdir), '--harness'] + e.harness
    env = e.env(f'pidfile:{pidfile},sleep:60')
    proc = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(300):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.1)
    harness_pid = int(pidfile.read_text())
    os.killpg(proc.pid, signal.SIGKILL)
    os.killpg(os.getpgid(harness_pid), signal.SIGKILL)
    proc.wait()
    assert not R.pair_dir(e.root, ROLE, 'piqa_hubble').exists() or not list(
        R.pair_dir(e.root, ROLE, 'piqa_hubble').glob('*.manifest.json'))
    out = e.run(task='piqa_hubble')
    assert out['outcome'] == 'complete', out


@test
def test_interrupted_during_copy(base, mdir):
    e = Env(base, mdir)
    calls = []

    def dies_after_two(src, dst):
        calls.append(src)
        if len(calls) == 3:
            raise KeyboardInterrupt('runtime stopped during the copy')
        shutil.copyfile(src, dst)
    try:
        e.run(copy_file=dies_after_two)
        raise AssertionError('no interruption')
    except KeyboardInterrupt:
        pass
    names = e.attempts()
    assert len(names) == 1 and not names[0].endswith('.manifest.json'), names
    rep = R.inspect_pair(e.root, ROLE, 'mmlu_hubble', e.mapping, R.model_spec('hubble', role=ROLE))
    assert rep['invalid'] and rep['invalid'][0]['reason'] == 'no manifest'
    out = e.run()
    assert out['outcome'] == 'complete' and out['moved_aside'] == names, out


@test
def test_copy_failure_disk_error(base, mdir):
    e = Env(base, mdir)

    def disk_full(src, dst):
        if Path(src).name.startswith('samples_'):
            Path(dst).write_bytes(Path(src).read_bytes()[:1000])
            raise OSError(28, 'No space left on device')
        shutil.copyfile(src, dst)
    try:
        e.run(copy_file=disk_full)
        raise AssertionError('no failure')
    except OSError:
        pass
    assert not list(R.pair_dir(e.root, ROLE, 'mmlu_hubble').glob('*.manifest.json'))
    out = e.run()
    assert out['outcome'] == 'complete' and len(out['moved_aside']) == 1


@test
def test_readback_differs(base, mdir):
    e = Env(base, mdir)

    def corrupts(src, dst):
        data = Path(src).read_bytes()
        if Path(src).name.startswith('results_'):
            data = data.replace(b'"acc', b'"acx', 1)
        Path(dst).write_bytes(data)
    try:
        e.run(copy_file=corrupts)
        raise AssertionError('no failure')
    except R.SaveError:
        pass
    out = e.run()
    assert out['outcome'] == 'complete' and len(out['moved_aside']) == 1


@test
def test_manifest_write_fails(base, mdir):
    e = Env(base, mdir)

    def fail(dest):
        raise OSError(5, 'Input/output error while writing the manifest')
    try:
        e.run(before_manifest=fail)
        raise AssertionError('no failure')
    except OSError:
        pass
    rep = R.inspect_pair(e.root, ROLE, 'mmlu_hubble', e.mapping, R.model_spec('hubble', role=ROLE))
    assert not rep['valid'] and rep['invalid'][0]['reason'] == 'no manifest'
    out = e.run()
    assert out['outcome'] == 'complete' and len(out['moved_aside']) == 1


@test
def test_tampered_after_completion(base, mdir):
    e = Env(base, mdir)
    first = e.run()['attempt']
    sfile = next((R.pair_dir(e.root, ROLE, 'mmlu_hubble') / first).rglob('samples_*.jsonl'))
    with open(sfile, 'a') as f:
        f.write(' ')
    rep = R.inspect_pair(e.root, ROLE, 'mmlu_hubble', e.mapping, R.model_spec('hubble', role=ROLE))
    assert not rep['valid'] and 'files on disk differ' in rep['invalid'][0]['reason'], rep
    out = e.run()
    assert out['outcome'] == 'complete' and out['attempt'] != first
    assert sorted(out['moved_aside']) == sorted([first, first + '.manifest.json'])


@test
def test_manifest_edited(base, mdir):
    e = Env(base, mdir)
    first = e.run()['attempt']
    mp = R.pair_dir(e.root, ROLE, 'mmlu_hubble') / (first + '.manifest.json')
    m = json.loads(mp.read_text())
    m['files'].pop(sorted(m['files'])[0])
    mp.write_text(json.dumps(m))
    rep = R.inspect_pair(e.root, ROLE, 'mmlu_hubble', e.mapping, R.model_spec('hubble', role=ROLE))
    assert not rep['valid']
    mp.write_text('{"truncated": ')
    rep = R.inspect_pair(e.root, ROLE, 'mmlu_hubble', e.mapping, R.model_spec('hubble', role=ROLE))
    assert rep['invalid'][0]['reason'].startswith('manifest unreadable')
    assert e.run()['outcome'] == 'complete'


@test
def test_stray_entries_moved_aside(base, mdir):
    e = Env(base, mdir)
    p = R.pair_dir(e.root, ROLE, 'mmlu_hubble')
    p.mkdir(parents=True)
    (p / 'leftover.tmp').write_text('x')
    (p / 'attempt_20990101T000000_000000Z_abcdef.manifest.json').write_text('{}')
    out = e.run()
    assert out['outcome'] == 'complete'
    assert sorted(out['moved_aside']) == ['attempt_20990101T000000_000000Z_abcdef.manifest.json', 'leftover.tmp'], out


@test
def test_two_complete_attempts_refused(base, mdir):
    e = Env(base, mdir)
    first = e.run()['attempt']
    p = R.pair_dir(e.root, ROLE, 'mmlu_hubble')
    second = 'attempt_20990101T000000_000000Z_abcdef'
    shutil.copytree(p / first, p / second)
    m = json.loads((p / (first + '.manifest.json')).read_text())
    m['attempt'] = second
    (p / (second + '.manifest.json')).write_text(json.dumps(m))
    try:
        e.run()
        raise AssertionError('accepted two complete attempts')
    except RuntimeError as exc:
        assert 'more than one complete attempt' in str(exc)


@test
def test_timeout(base, mdir):
    e = Env(base, mdir)
    out = e.run(fault='sleep:30', timeout_s=1)
    assert out['outcome'] == 'failed' and out['exit_code'] == 'timeout', out


@test
def test_other_model_not_accepted_on_resume(base, mdir):
    e = Env(base, mdir)
    e.run(role=ROLE)
    rep = R.inspect_pair(e.root, ROLE, 'mmlu_hubble', e.mapping, R.model_spec('hubble', role=OTHER))
    assert not rep['valid'] and 'model or settings differ' in rep['invalid'][0]['reason']


@test
def test_limit_run(base, mdir):
    e = Env(base, mdir)
    spec = R.model_spec('local', path='/content/tiny_model', dtype='bfloat16', limit=8)
    for task in ('popqa_hubble', 'winogrande_hubble_infill'):
        out = e.run(role='TINY', task=task, spec=spec)
        assert out['outcome'] == 'complete', out


@test
def test_scores_reach_the_samples(base, mdir):
    e = Env(base, mdir)
    vals = [float(i % 3 == 0) for i in range(16002)]
    sp = e.base / 'scores.json'
    sp.write_text(json.dumps({'winogrande_hubble_mcq': {'acc': vals, 'acc_mutual_info': vals[::-1]}}))
    out = e.run(task='winogrande_hubble_mcq', scores=sp)
    assert out['outcome'] == 'complete'
    sfile = next((R.pair_dir(e.root, ROLE, 'winogrande_hubble_mcq') / out['attempt']).rglob('samples_*.jsonl'))
    got = [json.loads(line)['acc'] for line in open(sfile)]
    assert got == vals


DROP = object()


@test
def test_malformed_manifests_rejected(base, mdir):
    e = Env(base, mdir)
    first = e.run()['attempt']
    mp = R.pair_dir(e.root, ROLE, 'mmlu_hubble') / (first + '.manifest.json')
    good = json.loads(mp.read_text())
    one = sorted(good['files'])[0]

    def changed(**kw):
        m = json.loads(json.dumps(good))
        for k, v in kw.items():
            if v is DROP:
                m.pop(k)
            else:
                m[k] = v
        return m
    rest = {k: v for k, v in good['files'].items() if k != one}
    variants = {
        'null': None, 'list': [good], 'text': 'complete', 'number': 7, 'empty object': {},
        'files missing': changed(files=DROP), 'files null': changed(files=None), 'status missing': changed(status=DROP),
        'status unknown': changed(status='done'), 'exit code bool': changed(exit_code=True),
        'exit code text': changed(exit_code='0'), 'seconds text': changed(seconds='1'),
        'command not text': changed(command=[1, 2]), 'check null': changed(completion_check=None),
        'criteria malformed': changed(completion_check=dict(passed=True, criteria=[1])),
        'complete with failed check': changed(completion_check=dict(good['completion_check'], passed=False)),
        'complete with exit code 1': changed(exit_code=1),
        'parent in file name': changed(files=dict(rest, **{'../' + one: good['files'][one]})),
        'absolute file name': changed(files=dict(rest, **{'/' + one: good['files'][one]})),
        'file entry malformed': changed(files=dict(rest, **{one: dict(bytes=-1, sha256='x')})),
        'file entry null': changed(files=dict(rest, **{one: None})),
        'runner hash malformed': changed(runner_sha256='abc'),
        'other mapping': changed(mapping_manifest_sha256='0' * 64),
        'other attempt': changed(attempt='attempt_20990101T000000_000000Z_abcdef'),
        'bundle not text': changed(bundle_sha256=5), 'context not object': changed(context=[1]),
    }
    spec = R.model_spec('hubble', role=ROLE)
    for name, m in variants.items():
        mp.write_text(json.dumps(m))
        rep = R.inspect_pair(e.root, ROLE, 'mmlu_hubble', e.mapping, spec)
        assert not rep['valid'] and [x['attempt'] for x in rep['invalid']] == [first], (name, rep)
        assert rep['invalid'][0]['reason'].startswith('manifest'), (name, rep['invalid'][0]['reason'])
    mp.write_text(json.dumps(good))
    assert [x['attempt'] for x in R.inspect_pair(e.root, ROLE, 'mmlu_hubble', e.mapping, spec)['valid']] == [first]
    mp.write_text('null')
    out = e.run()
    assert out['outcome'] == 'complete' and out['attempt'] != first, out
    assert sorted(out['moved_aside']) == sorted([first, first + '.manifest.json']), out


@test
def test_credential_removed_and_attempt_fails(base, mdir):
    e = Env(base, mdir)
    token = 'hf_' + 'Qx7' * 12
    out = e.run(task='piqa_hubble', fault='leak_token', token=token)
    assert out['outcome'] == 'failed' and failed_names(out) == {'no_credential_in_outputs'}, out
    assert token not in json.dumps(out)
    held = [str(p) for p in e.base.rglob('*') if p.is_file() and token.encode() in p.read_bytes()]
    assert not held, held
    adir = R.pair_dir(e.root, ROLE, 'piqa_hubble') / out['attempt']
    err = (adir / 'stderr.log').read_text()
    assert 'HF_TOKEN present' in err and C.CREDENTIAL_PLACEHOLDER.decode() in err, err
    m = json.loads((R.pair_dir(e.root, ROLE, 'piqa_hubble') / (out['attempt'] + '.manifest.json')).read_text())
    assert m['hugging_face_token'] is True and m['status'] == 'failed'
    out = e.run(task='piqa_hubble', token=token)
    assert out['outcome'] == 'complete', out
    adir = R.pair_dir(e.root, ROLE, 'piqa_hubble') / out['attempt']
    assert 'HF_TOKEN present' in (adir / 'stderr.log').read_text()
    out = e.run(task='hellaswag_hubble')
    assert out['outcome'] == 'complete', out
    adir = R.pair_dir(e.root, ROLE, 'hellaswag_hubble') / out['attempt']
    assert 'HF_TOKEN absent' in (adir / 'stderr.log').read_text()
    assert not [str(p) for p in e.base.rglob('*') if p.is_file() and token.encode() in p.read_bytes()]


@test
def test_every_model_spec(base, mdir):
    """Each of the 17 models: its repository at the pinned commit in bfloat16, and the hashes of its weight files."""
    for key in C.ROLE_ORDER:
        m = C.MODELS[key]
        spec = R.model_spec('hubble', role=key)
        assert spec['model_args'] == f"pretrained={m['repo']},revision={m['commit']},dtype=bfloat16", spec
        assert spec['repo'] == m['repo'] and spec['commit'] == m['commit'], spec
        assert sorted(spec['weights_sha256']) == sorted(m['weights']), spec
        assert len(spec['weights_sha256']) == (4 if m['arch'] == '8b' else 1), key
        assert all(len(v) == 64 for v in spec['weights_sha256'].values()), key
        assert R.model_name_from_args(spec['model_args']) == m['repo'], key
    assert len({C.MODELS[k]['commit'] for k in C.ROLE_ORDER}) == len(C.ROLE_ORDER) == 17


@test
def test_8b_model_through_runner(base, mdir):
    """An 8B model completes a pair; its manifest keeps the four weight hashes, and its output is not accepted for
    another 8B model."""
    e = Env(base, mdir)
    out = e.run(role='8b500b_p', task='piqa_hubble')
    assert out['outcome'] == 'complete', out
    mp = R.pair_dir(e.root, '8b500b_p', 'piqa_hubble') / (out['attempt'] + '.manifest.json')
    m = json.loads(mp.read_text())
    assert m['model_spec'] == R.model_spec('hubble', role='8b500b_p'), m['model_spec']
    assert len(m['model_spec']['weights_sha256']) == 4
    rep = R.inspect_pair(e.root, '8b500b_p', 'piqa_hubble', e.mapping, R.model_spec('hubble', role='8b100b_p'))
    assert not rep['valid'] and 'model or settings differ' in rep['invalid'][0]['reason'], rep


HUB_ERRORS = ('Too Many Requests', 'HfHubHTTPError', "couldn't be found on the Hugging Face Hub", 'ConnectionError',
              'Max retries exceeded', 'ReadTimeout')
HUB_WAITS_S = (60, 300)


def hub_error_in(text):
    """A failure of the Hugging Face Hub (rate limit, network), which the harness meets when it loads a test set."""
    return any(e in text for e in HUB_ERRORS)


def real_harness_tests(base, python, task_dir, mapping_dir):
    """The pinned harness with its dummy model, through the runner, against the frozen mapping. A call that fails
    because of the Hub is tried again (at most three attempts, as in a notebook session); any other failure fails."""
    mapping = R.load_mapping_with_hash(mapping_dir)
    harness = [python, '-I', '-B', '-m', 'lm_eval']
    root, work = Path(base) / 'real_root', Path(base) / 'real_work'

    @test
    def test_real_dummy_all_tasks_match_frozen_mapping():
        spec = R.model_spec('dummy', role='DUMMY', device='cpu')
        for task in C.TASK_ORDER:
            for attempt in range(3):
                out = R.run_pair(root, work, 'DUMMY', task, spec, harness, task_dir, mapping)
                if out['outcome'] == 'complete':
                    break
                err = (R.pair_dir(root, 'DUMMY', task) / out['attempt'] / 'stderr.log').read_text(errors='replace')
                assert hub_error_in(err) and attempt < 2, (task, out, err[-1500:])
                time.sleep(HUB_WAITS_S[attempt])

    @test
    def test_real_harness_save_failure_is_caught():
        spec = R.model_spec('dummy', role='DUMMY', device='cpu', limit=20)
        out_dir = Path(base) / 'blocked_output'
        out_dir.write_text('a file where the output directory should be')
        for attempt in range(3):
            local = Path(base) / f'blocked_logs_{attempt}'
            local.mkdir()
            code, _ = R.run_harness(R.build_command(harness, 'mmlu_hubble', task_dir, out_dir, spec), local, 3600)
            log = (local / 'stderr.log').read_text(errors='replace') + (local / 'stdout.log').read_text(
                errors='replace')
            if code == 0 or not hub_error_in(log) or attempt == 2:
                break
            time.sleep(HUB_WAITS_S[attempt])
        chk = R.check_outputs(out_dir, 'mmlu_hubble', spec, mapping, code)
        assert code == 0, code
        assert 'Could not save' in log, log[-2000:]
        assert not chk['passed'] and not next(c for c in chk['criteria']
                                              if c['name'] == 'one_aggregated_results_file')['passed']

    test_real_dummy_all_tasks_match_frozen_mapping()
    test_real_harness_save_failure_is_caught()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real-harness')
    ap.add_argument('--task-dir')
    ap.add_argument('--mapping')
    ap.add_argument('--report')
    a = ap.parse_args()
    base = Path(tempfile.mkdtemp(prefix='runner_tests_'))
    mdir = make_test_mapping(base / 'test_mapping')
    for fn in (test_complete_then_skip, test_all_tasks_and_item_counts, test_exit_code_nonzero_then_rerun,
               test_swallowed_save_error_exit_zero, test_output_faults, test_interruption_kills_runner_and_harness,
               test_interrupted_during_copy, test_copy_failure_disk_error, test_readback_differs,
               test_manifest_write_fails, test_tampered_after_completion, test_manifest_edited,
               test_stray_entries_moved_aside, test_two_complete_attempts_refused, test_timeout,
               test_other_model_not_accepted_on_resume, test_limit_run, test_scores_reach_the_samples,
               test_malformed_manifests_rejected, test_credential_removed_and_attempt_fails,
               test_every_model_spec, test_8b_model_through_runner):
        fn(base, mdir)
    if a.real_harness:
        real_harness_tests(base, a.real_harness, a.task_dir, a.mapping)
    n_fail = sum(not r['passed'] for r in RESULTS)
    summary = dict(suite='runner', tests=len(RESULTS), failed=n_fail, results=RESULTS)
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=1) + '\n')
    shutil.rmtree(base, ignore_errors=True)
    print(f'runner tests: {len(RESULTS) - n_fail} passed, {n_fail} failed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
