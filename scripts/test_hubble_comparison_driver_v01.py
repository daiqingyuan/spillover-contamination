"""Simulation tests of the comparison notebook driver (design protocol/HUBBLE_COMPARISON_EVAL_DESIGN_v03_en.md,
sections 3, 5, 14 and 15), with the stand-in harness and the frozen mapping. They follow the driver tests of the
registered evaluation (scripts/test_hubble_eval_driver_v02.py, design osf.io/c9y82) and cover the order of the models
within each batch, with the environment check of each model recorded before the next model starts (held-out models
shown as passed or not); the capacity pass before the first call of batch 2, with the log-softmax of the pinned harness;
the analysis once all 136 model-task pairs are done, with the code check before the calibration and the calibration
recorded before any held-out item score is exported; the gates (registration address, a passed self-check of this
bundle read back from its report) and the GPU of each batch; the self-check itself, with its steps replaced by stand-ins;
retries within a session and resumption in a new session; recorded results bound to the outputs on storage and to the
bundle; the optional Hugging Face token (accepted only as read-only, never written to any file). The stand-in harness
writes outputs for the test mapping of the runner tests (the item counts of the real tasks, documents with their key
fields only), with synthetic item scores that are the same for every model; the code check, which recomputes the
registered results, reads the frozen mapping. No model, no network, no GPU.

    python -I scripts/test_hubble_comparison_driver_v01.py --python <python of the evaluation environment> [--report <json>]

The python given must have numpy (for the analysis) and the pinned harness installed (its source is read, not run).
"""
import argparse
import contextlib
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_comparison_common_v01 as C  # noqa: E402
import hubble_comparison_colab_v01 as D  # noqa: E402
import test_hubble_comparison_runner_v01 as T  # noqa: E402

RESULTS = []
PROJECT = HERE.parent
FROZEN_MAPPING = PROJECT / C.MAPPING_DIR
TOKEN = 'hf_' + 'Zt9' * 12  # not a real token
URL = 'https://osf.io/abcde'
ANALYSIS_STAGES = ['analysis_01_export_calibration', 'analysis_02_code_check', 'analysis_03_calibrate',
                   'analysis_04_export_held_out', 'analysis_05_held_out', 'analysis_06_report']


def test(fn):
    def wrapper(*args):
        t0 = time.monotonic()
        try:
            fn(*args)
            RESULTS.append(dict(test=fn.__name__, passed=True, seconds=round(time.monotonic() - t0, 2)))
            print('PASS', fn.__name__, round(time.monotonic() - t0, 1), 's', flush=True)
        except Exception:  # noqa: BLE001
            RESULTS.append(dict(test=fn.__name__, passed=False, error=traceback.format_exc()[-3000:]))
            print('FAIL', fn.__name__, traceback.format_exc(), flush=True)
    wrapper.__name__ = fn.__name__
    return wrapper


def make_project(base):
    """A copy of the bundle layout (scripts, lock file, public table, task configuration, registered item scores and
    result) with the test mapping in place of the frozen one."""
    proj = Path(base) / 'project'
    shutil.copytree(PROJECT / 'scripts', proj / 'scripts', ignore=shutil.ignore_patterns('__pycache__'))
    for rel in (C.LOCK_FILE, C.PUBLIC_TABLE, C.TASK_CONFIG_RECORD, C.REGISTERED_SCORES, C.REGISTERED_RESULT):
        (proj / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / rel, proj / rel)
    shutil.copytree(PROJECT / C.TASK_DIR, proj / C.TASK_DIR)
    T.make_test_mapping(proj / C.MAPPING_DIR)
    return proj


def write_fake_scores(path):
    """Synthetic 0/1 item scores for every metric of every task."""
    out = {}
    for task in C.TASK_ORDER:
        t = C.TASKS[task]
        out[task] = {m: [float((7 * i + 3 * k) % 5 < 2) for i in range(t['n'])] for k, m in enumerate(t['metrics'])}
    Path(path).write_text(json.dumps(out))
    return Path(path)


def self_check_report(bundle, run_id):
    """The report of a passed self-check in Colab, as finish_self_check writes it."""
    details = dict(gpu=dict(name='NVIDIA A100-SXM4-40GB', driver='550.54.15', memory_mib=40960,
                            compute_capability='8.0'),
                   gpu_bfloat16_in_environment=dict(device='NVIDIA A100-SXM4-40GB', capability=[8, 0],
                                                    bf16_supported=True, matmul_ok=True),
                   capacity_pass_8b_random_tokens=dict(batch=32, tokens=2048, fits=True, peak_memory_mib=28500,
                                                       gpu_memory_mib=40960))
    details.update({name: dict(tests=n, failed=0) for name, n in D.MIN_TESTS.items()})
    checks = [dict(check=c, passed=True, seconds=1.0, detail=details.get(c, {})) for c in D.REQUIRED_CHECKS]
    return dict(run_id=run_id, mode='self_check', bundle_sha256=bundle, finished_utc=D.utc_now(), passed=True,
                required_checks=list(D.REQUIRED_CHECKS), checks=checks,
                hugging_face_token=dict(provided=False, used=False, permission=None), hubble_models_evaluated=False)


class Ctx:
    def __init__(self, base, python):
        self.base = Path(base)
        self.project = make_project(self.base)
        self.drive = self.base / 'drive'
        self.python = python
        self.bundle = 'b' * 64
        self.scores = write_fake_scores(self.base / 'fake_scores.json')
        self.fetched = []
        self.capacity_calls = []

    def session(self, fault='', bundle=None, token=None, mode='evaluate'):
        s = D.Session(self.project, self.drive, self.base / 'local', mode, bundle or self.bundle, hf_token=token)
        s.py = Path(self.python)
        s.env.update(FAKE_LM_EVAL_MAPPING=str(self.project / C.MAPPING_DIR), FAKE_LM_EVAL_FAULT=fault,
                     FAKE_LM_EVAL_SCORES=str(self.scores))
        real_run = s.run

        def run(name, cmd, timeout, check=True, env=None):
            if name == 'analysis_02_code_check':  # the registered results were computed on the frozen mapping
                cmd = list(cmd)
                cmd[cmd.index('--mapping') + 1] = str(FROZEN_MAPPING)
            return real_run(name, cmd, timeout, check=check, env=env)
        s.run = run
        return s

    def harness(self):
        return [self.python, '-I', '-B', str(self.project / 'scripts' / 'fake_lm_eval_v02.py')]

    def fetch(self, s, role):
        self.fetched.append(role)
        return dict(snapshot=f'/snapshots/{role}')

    def capacity(self, s, role, required=True, snapshot=None):
        self.capacity_calls.append((role, required, snapshot, len(stage_names(s, ('run_',)))))
        return dict(fits=True)

    def mark_self_check(self, bundle=None, change_report=None, change_marker=None, after=None):
        """Write a self-check report and its marker as a passed self-check in Colab does; the change functions alter
        them before they are written, after() alters the files once written."""
        bundle = bundle or self.bundle
        run_id = 'hubble_comparison_self_check_20261219T000000_000000Z_' + os.urandom(2).hex()
        report = self_check_report(bundle, run_id)
        if change_report:
            report = change_report(report)
        rp = self.drive / 'sessions' / run_id / 'SELF_CHECK_REPORT.json'
        rp.parent.mkdir(parents=True, exist_ok=True)
        C.write_json_atomic(rp, report)
        marker = dict(run_id=run_id, bundle_sha256=bundle, finished_utc=D.utc_now(),
                      report=f'sessions/{run_id}/SELF_CHECK_REPORT.json', report_sha256=C.sha256_file(rp))
        if change_marker:
            marker = change_marker(marker)
        mp = self.drive / f'SELF_CHECK_PASSED_{bundle[:16]}.json'
        C.write_json_atomic(mp, marker)
        if after:
            after(rp, mp)
        return rp, mp

    def evaluate(self, s, batch, url=URL, fetch=None):
        return D.evaluate(s, url, batch, harness=self.harness(), fetch=fetch or self.fetch, capacity=self.capacity,
                          sleep=lambda x: None)


def stage_names(s, prefixes):
    return [st['stage'] for st in s.stages if st['stage'].startswith(prefixes)]


def attempts(ctx, role, task):
    p = ctx.drive / 'evaluation' / 'outputs' / role / task
    return sorted(x.name for x in p.iterdir() if x.is_dir()) if p.exists() else []


def binding_of(directory):
    return json.loads((Path(directory) / 'RECORD.json').read_text())['binding']


def move_by_hand(ctx, role, task):
    """Move the single attempt of a pair and its manifest out of the storage, as a person would."""
    p = ctx.drive / 'evaluation' / 'outputs' / role / task
    old = attempts(ctx, role, task)[0]
    aside = ctx.base / 'moved_by_hand' / f'{role}_{task}_{os.urandom(2).hex()}'
    aside.mkdir(parents=True)
    for name in (old, old + '.manifest.json'):
        os.replace(p / name, aside / name)


def files_holding(base, token):
    return [str(p) for p in Path(base).rglob('*') if p.is_file() and token.encode() in p.read_bytes()]


def log_events(s):
    """Record the order of the steps and records of a session."""
    events = []
    real_run, real_write = s.run, s.write

    def run(name, *a, **kw):
        events.append('run:' + name)
        return real_run(name, *a, **kw)

    def write(name, value):
        events.append('write:' + name)
        return real_write(name, value)
    s.run, s.write = run, write
    return events


@test
def test_gates(ctx):
    s = ctx.session()
    try:
        ctx.evaluate(s, 3)
        raise AssertionError('accepted an unknown batch')
    except D.StageFailed as exc:
        assert 'unknown batch' in str(exc), str(exc)
    for url in ('', '   ', 'osf.io/abcde', 'http://example.org', D.EXAMPLE_REGISTRATION_URL,
                D.EXAMPLE_REGISTRATION_URL + '/', 'HTTPS://OSF.IO/XXXXX', 'https://osf.io/', 'https://osf.io/abcd',
                'https://osf.io/abcde/files', 'https://example.org/abcde', 'https://osf.io/abcde?view_only=1',
                'http://osf.io/abcde'):
        try:
            ctx.evaluate(s, 1, url)
            raise AssertionError('accepted the registration address ' + repr(url))
        except D.StageFailed as exc:
            assert 'registration' in str(exc), (url, str(exc))
    for url in ('https://osf.io/abcde', 'https://osf.io/abcde/', 'https://doi.org/10.17605/OSF.IO/ABCDE',
                ' https://osf.io/f8up7 '):
        D.check_registration_url(url)

    def drop(name):
        def f(r):
            r['checks'] = [c for c in r['checks'] if c['check'] != name]
            return r
        return f

    def fail(name):
        def f(r):
            for c in r['checks']:
                if c['check'] == name:
                    c['passed'] = False
            return r
        return f

    def set_detail(name, **kw):
        def f(r):
            for c in r['checks']:
                if c['check'] == name:
                    c['detail'] = dict(c['detail'], **kw)
            return r
        return f

    def tamper(rp, mp):
        rp.write_text(rp.read_text().replace('"passed": true', '"passed": true ', 1))

    cases = {
        'no marker': None,
        'marker null': dict(change_marker=lambda m: None),
        'marker of another bundle': dict(change_marker=lambda m: dict(m, bundle_sha256='c' * 64)),
        'marker without report hash': dict(change_marker=lambda m: {k: v for k, v in m.items() if k != 'report_sha256'}),
        'marker naming another report': dict(change_marker=lambda m: dict(m, report='sessions/x/SELF_CHECK_REPORT.json')),
        'marker of a run of the registered evaluation': dict(
            change_marker=lambda m: dict(m, run_id=m['run_id'].replace('hubble_comparison_', 'hubble_eval_'))),
        'report changed after its marker': dict(after=tamper),
        'report missing': dict(after=lambda rp, mp: rp.unlink()),
        'report null': dict(change_report=lambda r: None),
        'report not passed': dict(change_report=lambda r: dict(r, passed=False)),
        'report of another bundle': dict(change_report=lambda r: dict(r, bundle_sha256='c' * 64)),
        'report of another mode': dict(change_report=lambda r: dict(r, mode='self_check_local')),
        'report with model evaluation': dict(change_report=lambda r: dict(r, hubble_models_evaluated=True)),
        'GPU step missing': dict(change_report=drop('gpu')),
        'bfloat16 step missing': dict(change_report=drop('gpu_bfloat16_in_environment')),
        'model step missing': dict(change_report=drop('model_8b500b_s_pinned_files_and_structure')),
        'held-out model step missing': dict(change_report=drop('model_ir_50_100_pinned_files_and_structure')),
        'format check missing': dict(change_report=drop('format_check_random_model_half_first_8_items')),
        'capacity pass missing': dict(change_report=drop('capacity_pass_8b_random_tokens')),
        'token step failed': dict(change_report=fail('hugging_face_token')),
        'GPU below 8.0': dict(change_report=set_detail('gpu', compute_capability='7.5')),
        'GPU memory below batch 1': dict(change_report=set_detail('gpu', memory_mib=12000)),
        'no bfloat16 matmul': dict(change_report=set_detail('gpu_bfloat16_in_environment', matmul_ok=False)),
        'driver tests not run': dict(change_report=set_detail('simulation_tests_driver', tests=0)),
        'runner tests below their number': dict(change_report=set_detail('simulation_tests_runner', tests=22)),
        'analysis tests failed': dict(change_report=set_detail('simulation_tests_analysis', failed=1)),
        'a step twice': dict(change_report=lambda r: dict(r, checks=r['checks'] + r['checks'][:1])),
    }
    for name, kw in cases.items():
        shutil.rmtree(ctx.drive / 'sessions', ignore_errors=True)
        for p in ctx.drive.glob('SELF_CHECK_PASSED_*.json'):
            p.unlink()
        if kw is not None:
            ctx.mark_self_check(**kw)
        s = ctx.session()
        try:
            ctx.evaluate(s, 1)
            raise AssertionError('evaluated with a self-check that does not qualify: ' + name)
        except D.StageFailed as exc:
            assert 'self-check' in str(exc), (name, str(exc))
    assert not (ctx.drive / 'evaluation' / 'outputs').exists() and not ctx.fetched
    shutil.rmtree(ctx.drive / 'sessions', ignore_errors=True)
    for p in ctx.drive.glob('SELF_CHECK_PASSED_*.json'):
        p.unlink()
    ctx.mark_self_check()
    s = ctx.session()
    gates = D.check_gates(s, URL)
    assert gates['registration'] == URL and gates['report_checks'] == len(D.REQUIRED_CHECKS)


@test
def test_gpu_by_batch(ctx):
    s = ctx.session()
    real = D.subprocess

    def gpu(text):
        return types.SimpleNamespace(run=lambda cmd, **kw: types.SimpleNamespace(stdout=text + '\n', returncode=0))
    one_l4 = 'NVIDIA L4, 550.54.15, 23034, 8.9'
    cases = [(one_l4, {1: None, 2: 'needs an A100'}),
             ('NVIDIA A100-SXM4-40GB, 550.54.15, 40960, 8.0', {1: None, 2: None}),
             ('Tesla T4, 550.54.15, 15360, 7.5', {1: 'compute capability', 2: 'compute capability'}),
             (one_l4 + '\n' + one_l4, {1: 'exactly one GPU', 2: 'exactly one GPU'})]
    try:
        for text, want in cases:
            D.subprocess = gpu(text)
            for batch, words in want.items():
                try:
                    info = D.gpu_check(s, C.MIN_GPU_MEMORY_MIB[batch])
                    assert words is None, (text, batch, info)
                except D.StageFailed as exc:
                    assert words is not None and words in str(exc), (text, batch, str(exc))
    finally:
        D.subprocess = real
    assert C.MIN_GPU_MEMORY_MIB == {1: 15000, 2: 39000}


@test
def test_batch_1_order_and_records(ctx):
    s = ctx.session()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        res = ctx.evaluate(s, 1)
    roles = list(C.BATCHES[1])
    assert ctx.fetched == roles and ctx.capacity_calls == [], (ctx.fetched, ctx.capacity_calls)
    order = stage_names(s, ('run_', 'env_check_', 'analysis_'))
    assert len(order) == 10 * len(roles), order
    for k, role in enumerate(roles):  # each model: its eight pairs, then its environment check, then the next model
        assert order[10 * k:10 * k + 10] == [f'run_{role}_{t}_1' for t in C.TASK_ORDER] + [
            f'env_check_{role}_export', f'env_check_{role}_run'], (role, order[10 * k:10 * k + 10])
        for task in C.TASK_ORDER:
            assert len(attempts(ctx, role, task)) == 1, (role, task)
        target = ctx.drive / 'evaluation' / 'env_check' / role
        b = binding_of(target)
        assert sorted(b['manifests']) == sorted(f'{role}/{t}' for t in C.TASK_ORDER), b
        assert all(v is not None for v in b['manifests'].values())
        assert D.record_state(target, D.env_names(role), b) == 'current'
    text = printed.getvalue()
    for e in res['environment_checks']:
        lines = [x for x in text.splitlines() if x.startswith(f"environment check {e['role']}:")]
        assert len(lines) == 1, (e['role'], lines)
        if e['role'] in C.HELD_OUT:  # passed or not, nothing more
            assert sorted(e) == ['role', 'status'], e
            assert lines[0] in (f"environment check {e['role']}: passed",
                                f"environment check {e['role']}: not passed"), lines
        else:
            assert {'rows_within_half_point', 'cells_within_1_point'} <= set(e), e
    assert [e['role'] for e in res['environment_checks']] == roles
    assert res['report'] is None and not (ctx.drive / 'evaluation' / 'analysis').exists()
    assert 'analysis waits for 32 model-task pairs' in text, text[-2000:]
    index = json.loads((ctx.drive / 'export' / s.run_id / 'export_index.json').read_text())
    assert index['parts'] and all((ctx.drive / 'export' / s.run_id / p['name']).exists() for p in index['parts'])
    err = next((ctx.drive / 'evaluation' / 'outputs' / roles[0] / 'popqa_hubble').rglob('stderr.log')).read_text()
    assert 'HF_TOKEN absent' in err and 'implicit token disabled' in err, err


@test
def test_batch_2_capacity_then_analysis(ctx):
    ctx.fetched.clear()
    gone = ctx.drive / 'evaluation' / 'env_check' / 'half_s'   # an environment check missing when the last pair is done
    shutil.move(str(gone), str(ctx.base / 'env_check_half_s_moved'))
    s = ctx.session()
    events = log_events(s)
    res = ctx.evaluate(s, 2)
    roles = list(C.BATCHES[2])
    assert ctx.fetched == roles, ctx.fetched
    assert ctx.capacity_calls == [(roles[0], True, f'/snapshots/{roles[0]}', 0)], ctx.capacity_calls
    names = [st['stage'] for st in s.stages]
    assert [n for n in names if n.startswith('analysis_')] == ANALYSIS_STAGES, names
    last_pair = max(i for i, n in enumerate(names) if n.startswith(('run_', 'env_check_')))
    assert names.index(ANALYSIS_STAGES[0]) > last_pair, names
    assert names.index('env_check_half_s_run') > names.index(f'env_check_{roles[-1]}_run'), names
    assert D.record_state(gone, D.env_names('half_s'), binding_of(gone)) == 'current'
    cal = json.loads((ctx.drive / 'evaluation' / 'analysis' / 'CALIBRATION.json').read_text())
    assert sorted(cal['environment_checks']) == sorted(r for r in C.ROLE_ORDER if r not in C.HELD_OUT)
    cal = events.index('write:calibration_recorded')
    assert events.index('run:analysis_03_calibrate') < cal < events.index('run:analysis_04_export_held_out'), events
    target = ctx.drive / 'evaluation' / 'analysis'
    cal_sha = C.sha256_file(target / 'CALIBRATION.json')
    rec = json.loads((ctx.drive / 'sessions' / s.run_id / 'calibration_recorded.json').read_text())
    assert rec['calibration_sha256'] == cal_sha
    assert json.loads((target / 'HELDOUT.json').read_text())['calibration_sha256'] == cal_sha
    assert json.loads((target / 'REPORT.json').read_text())['calibration_sha256'] == cal_sha
    assert json.loads((target / 'CODE_CHECK.json').read_text())['status'] == 'passed'
    record = json.loads((target / 'RECORD.json').read_text())
    assert record['calibration_sha256'] == cal_sha and sorted(record['files']) == sorted(D.ANALYSIS_NAMES)
    b = record['binding']
    assert b['bundle_sha256'] == ctx.bundle and len(b['manifests']) == 136
    assert all(v is not None for v in b['manifests'].values())
    assert D.record_state(target, D.ANALYSIS_NAMES, b) == 'current'
    assert res['report'] is not None and 'rules' in res['report']
    for role in roles:
        assert D.record_state(ctx.drive / 'evaluation' / 'env_check' / role, D.env_names(role),
                              binding_of(ctx.drive / 'evaluation' / 'env_check' / role)) == 'current'
    index = json.loads((ctx.drive / 'export' / s.run_id / 'export_index.json').read_text())
    assert index['parts']


@test
def test_resume_skips_done_work(ctx):
    before = {(r, t): attempts(ctx, r, t) for r in C.ROLE_ORDER for t in C.TASK_ORDER}
    ctx.fetched.clear()
    n_cap = len(ctx.capacity_calls)
    for batch in (1, 2):
        s = ctx.session()
        res = ctx.evaluate(s, batch)
        assert not stage_names(s, ('run_', 'env_check_', 'analysis_')), s.stages
        assert res['report'] is not None
    assert ctx.fetched == [] and len(ctx.capacity_calls) == n_cap
    assert before == {(r, t): attempts(ctx, r, t) for r in C.ROLE_ORDER for t in C.TASK_ORDER}


@test
def test_analysis_bound_to_outputs_and_bundle(ctx):
    """An output generated again makes the environment check of its model and the recorded analysis stale; so does
    another bundle for the analysis."""
    res_dir = ctx.drive / 'evaluation' / 'analysis'
    aside = ctx.drive / 'evaluation' / 'moved_aside'
    for role, task in (('ir_0_25', 'piqa_hubble'), ('8b500b_s', 'mmlu_hubble')):
        before = binding_of(res_dir)
        env_before = binding_of(ctx.drive / 'evaluation' / 'env_check' / role)
        move_by_hand(ctx, role, task)
        n_cap = len(ctx.capacity_calls)
        s = ctx.session()
        ctx.evaluate(s, C.MODELS[role]['batch'])
        assert stage_names(s, ('run_',)) == [f'run_{role}_{task}_1'], s.stages
        assert stage_names(s, ('env_check_',)) == [f'env_check_{role}_export', f'env_check_{role}_run'], s.stages
        assert stage_names(s, ('analysis_',)) == ANALYSIS_STAGES, s.stages
        if C.MODELS[role]['batch'] == 2:
            assert ctx.capacity_calls[n_cap:] == [(role, True, f'/snapshots/{role}', 0)], ctx.capacity_calls
        else:
            assert len(ctx.capacity_calls) == n_cap
        key = f'{role}/{task}'
        for b0, b1 in ((before, binding_of(res_dir)),
                       (env_before, binding_of(ctx.drive / 'evaluation' / 'env_check' / role))):
            assert b1['manifests'][key] not in (None, b0['manifests'][key])
            assert {k: v for k, v in b1['manifests'].items() if k != key} == {
                k: v for k, v in b0['manifests'].items() if k != key}
        assert any(binding_of(d) == before for d in aside.glob('analysis_*'))
        assert any(binding_of(d) == env_before for d in aside.glob(f'env_check_{role}_*'))
    assert len(list(aside.glob('analysis_*'))) == 2 and len(list(aside.glob('env_check_*'))) == 2
    other = 'c' * 64
    ctx.mark_self_check(bundle=other)
    s = ctx.session(bundle=other)
    ctx.evaluate(s, 1)
    assert not stage_names(s, ('run_', 'env_check_')) and stage_names(s, ('analysis_',)) == ANALYSIS_STAGES, s.stages
    assert binding_of(res_dir)['bundle_sha256'] == other
    s = ctx.session()
    ctx.evaluate(s, 1)
    assert stage_names(s, ('analysis_',)) == ANALYSIS_STAGES
    s = ctx.session()
    ctx.evaluate(s, 2)
    assert not stage_names(s, ('analysis_',))


@test
def test_changed_record_is_recomputed(ctx):
    res_dir = ctx.drive / 'evaluation' / 'analysis'
    rp = res_dir / 'REPORT.json'
    rp.write_bytes(rp.read_bytes() + b' ')
    n_before = len(list((ctx.drive / 'evaluation' / 'moved_aside').glob('analysis_*')))
    s = ctx.session()
    ctx.evaluate(s, 1)
    assert stage_names(s, ('analysis_',)) == ANALYSIS_STAGES
    assert len(list((ctx.drive / 'evaluation' / 'moved_aside').glob('analysis_*'))) == n_before + 1
    assert D.record_state(res_dir, D.ANALYSIS_NAMES, binding_of(res_dir)) == 'current'
    real = D.current_manifests

    def changed_during_export(sess, roles):
        out = real(sess, roles)
        if list(roles) == list(C.ROLE_ORDER):
            out['k5/popqa_hubble'] = '0' * 64
        return out
    D.current_manifests = changed_during_export
    try:
        s = ctx.session()
        try:
            ctx.evaluate(s, 1)
            raise AssertionError('analysed item scores exported from other manifests than the binding')
        except D.StageFailed as exc:
            assert 'changed while the item scores were exported' in str(exc), str(exc)
    finally:
        D.current_manifests = real
    assert not res_dir.exists()
    s = ctx.session()
    ctx.evaluate(s, 1)
    assert stage_names(s, ('analysis_',)) == ANALYSIS_STAGES
    assert D.record_state(res_dir, D.ANALYSIS_NAMES, binding_of(res_dir)) == 'current'


@test
def test_code_check_stops_the_analysis(ctx):
    """A code check that fails, or that does not pass, stops the analysis before the calibration."""
    res_dir = ctx.drive / 'evaluation' / 'analysis'
    result = ctx.project / C.REGISTERED_RESULT
    good = result.read_bytes()

    def no_calibration(s):
        assert stage_names(s, ('analysis_',)) == ANALYSIS_STAGES[:2], s.stages
        assert not (ctx.drive / 'sessions' / s.run_id / 'calibration_recorded.json').exists()
        assert not res_dir.exists()
    (res_dir / 'REPORT.json').write_bytes((res_dir / 'REPORT.json').read_bytes() + b'\n')
    result.write_bytes(good + b' ')
    try:
        s = ctx.session()
        try:
            ctx.evaluate(s, 1)
            raise AssertionError('the analysis went on with a registered result that differs from its pin')
        except D.StageFailed as exc:
            assert 'analysis_02_code_check' in str(exc), str(exc)
        no_calibration(s)
    finally:
        result.write_bytes(good)
    s = ctx.session()
    real_run = s.run

    def not_passed(name, cmd, *a, **kw):
        out = real_run(name, cmd, *a, **kw)
        if name == 'analysis_02_code_check':
            p = Path(cmd[cmd.index('--out') + 1])
            d = json.loads(p.read_text())
            p.write_text(json.dumps(dict(d, status='not_passed', differences=[dict(path='h1', registered=1.0,
                                                                                   recomputed=2.0)])))
        return out
    s.run = not_passed
    try:
        ctx.evaluate(s, 1)
        raise AssertionError('the analysis went on after a code check that did not pass')
    except D.StageFailed as exc:
        assert 'code check' in str(exc) and 'did not pass' in str(exc), str(exc)
    no_calibration(s)
    s = ctx.session()
    ctx.evaluate(s, 1)
    assert stage_names(s, ('analysis_',)) == ANALYSIS_STAGES
    assert D.record_state(res_dir, D.ANALYSIS_NAMES, binding_of(res_dir)) == 'current'


@test
def test_output_retry(ctx):
    s = ctx.session()
    calls = []

    def flaky(name, cmd, timeout, env=None):
        calls.append(name)
        if len(calls) < 3:
            raise D.StageFailed('429 Too Many Requests')
        return dict(ok=True)
    s.output = flaky
    assert s.output_retry('step', [], 10, sleep=lambda x: None) == dict(ok=True)
    assert calls == ['step_1', 'step_2', 'step_3']
    calls.clear()

    def broken(name, cmd, timeout, env=None):
        calls.append(name)
        raise D.StageFailed('down')
    s.output = broken
    try:
        s.output_retry('step', [], 10, sleep=lambda x: None)
        raise AssertionError('no failure after three attempts')
    except D.StageFailed:
        assert calls == ['step_1', 'step_2', 'step_3']


@test
def test_two_complete_attempts_stop_at_once(ctx):
    role, task = '1b500b_s', 'mmlu_hubble'
    p = ctx.drive / 'evaluation' / 'outputs' / role / task
    first = attempts(ctx, role, task)[0]
    second = 'attempt_20990101T000000_000000Z_abcdef'
    shutil.copytree(p / first, p / second)
    m = json.loads((p / (first + '.manifest.json')).read_text())
    m['attempt'] = second
    (p / (second + '.manifest.json')).write_text(json.dumps(m))
    s = ctx.session()
    try:
        ctx.evaluate(s, 1)
        raise AssertionError('continued with two complete attempts')
    except D.StageFailed as exc:
        assert 'two complete attempts' in str(exc)
    assert stage_names(s, ('run_',)) == [f'run_{role}_{task}_1'], s.stages
    shutil.rmtree(p / second)
    (p / (second + '.manifest.json')).unlink()


def first_model_only(sess, role):
    if role != C.BATCHES[1][0]:
        raise D.StageFailed('the next model is held back for the test')
    return dict(snapshot='/snapshots/' + role)


@test
def test_failures_stop_the_session_then_resume(ctx2):
    role = C.BATCHES[1][0]
    ctx2.mark_self_check()
    s = ctx2.session(fault='exit1')
    try:
        ctx2.evaluate(s, 1)
        raise AssertionError('no stop after three failed attempts')
    except D.StageFailed as exc:
        assert 'did not complete in 3 attempts' in str(exc)
    assert stage_names(s, ('run_',)) == [f'run_{role}_popqa_hubble_{i}' for i in (1, 2, 3)], s.stages
    assert len(attempts(ctx2, role, 'popqa_hubble')) == 1  # the latest failed attempt; earlier ones moved aside
    aside = ctx2.drive / 'evaluation' / 'moved_aside' / role / 'popqa_hubble'
    assert len(list(aside.rglob('*.manifest.json'))) == 2
    assert not (ctx2.drive / 'evaluation' / 'env_check').exists()
    s2 = ctx2.session()
    try:
        ctx2.evaluate(s2, 1, fetch=first_model_only)
        raise AssertionError('the next model was not held back')
    except D.StageFailed as exc:
        assert 'held back' in str(exc), str(exc)
    assert len(list(aside.rglob('*.manifest.json'))) == 3
    assert stage_names(s2, ('run_',)) == [f'run_{role}_{t}_1' for t in C.TASK_ORDER], s2.stages
    target = ctx2.drive / 'evaluation' / 'env_check' / role
    assert D.record_state(target, D.env_names(role), binding_of(target)) == 'current'


@test
def test_environment_check_before_next_model(ctx3):
    first, second = C.BATCHES[1][:2]
    ctx3.mark_self_check()
    s = ctx3.session()
    real = D.env_check_step

    def env_check_fails(sess, role):
        raise D.StageFailed('simulated failure of the environment check of ' + role)
    D.env_check_step = env_check_fails
    try:
        try:
            ctx3.evaluate(s, 1)
            raise AssertionError('continued without an environment check')
        except D.StageFailed as exc:
            assert 'simulated failure' in str(exc)
    finally:
        D.env_check_step = real
    assert stage_names(s, ('run_',)) == [f'run_{first}_{t}_1' for t in C.TASK_ORDER]
    assert not (ctx3.drive / 'evaluation' / 'outputs' / second).exists()
    s2 = ctx3.session()
    try:
        ctx3.evaluate(s2, 1, fetch=first_model_only)
        raise AssertionError('the next model was not held back')
    except D.StageFailed as exc:
        assert 'held back' in str(exc), str(exc)
    assert stage_names(s2, ('run_', 'env_check_')) == [f'env_check_{first}_export', f'env_check_{first}_run']
    assert not (ctx3.drive / 'evaluation' / 'outputs' / second).exists()
    target = ctx3.drive / 'evaluation' / 'env_check' / first
    before = binding_of(target)['manifests']
    move_by_hand(ctx3, first, 'piqa_hubble')
    s3 = ctx3.session()
    try:
        ctx3.evaluate(s3, 1, fetch=first_model_only)
        raise AssertionError('the next model was not held back')
    except D.StageFailed:
        pass
    assert stage_names(s3, ('run_', 'env_check_')) == [f'run_{first}_piqa_hubble_1', f'env_check_{first}_export',
                                                       f'env_check_{first}_run'], s3.stages
    after = binding_of(target)['manifests']
    key = f'{first}/piqa_hubble'
    assert after[key] not in (None, before[key])
    assert {k: v for k, v in after.items() if k != key} == {k: v for k, v in before.items() if k != key}
    assert list((ctx3.drive / 'evaluation' / 'moved_aside').glob(f'env_check_{first}_*'))


@test
def test_token_read_only_and_never_written(ctx4):
    role = C.BATCHES[1][0]
    for bad in ('abc', 'hf_short', 'Bearer ' + TOKEN, TOKEN + '!', ' '):
        try:
            ctx4.session(token=bad)
            raise AssertionError('accepted a malformed token')
        except D.StageFailed as exc:
            assert 'HF_TOKEN' in str(exc) and TOKEN not in str(exc), str(exc)
    s = ctx4.session()
    D.enable_token(s)
    assert 'HF_TOKEN' not in s.env and s.env.get('HF_HUB_DISABLE_IMPLICIT_TOKEN') == '1'
    assert json.loads((ctx4.drive / 'sessions' / s.run_id / 'hugging_face_token.json').read_text())['used'] is False
    s = ctx4.session(token=TOKEN)
    assert 'HF_TOKEN' not in s.env and s.env.get('HF_HUB_DISABLE_IMPLICIT_TOKEN') == '1'
    for perm, words in (('write', 'of type write'), ('fineGrained', 'of type fineGrained'), (None, 'not accepted')):
        try:
            D.enable_token(s, permission=lambda sess, perm=perm: perm)
            raise AssertionError('accepted a token that is not read-only: ' + repr(perm))
        except D.StageFailed as exc:
            assert words in str(exc) and 'Read' in str(exc) and TOKEN not in str(exc), str(exc)
        assert 'HF_TOKEN' not in s.env and s.env.get('HF_HUB_DISABLE_IMPLICIT_TOKEN') == '1'
    seen = []

    def read_only(sess):
        seen.append(sess._token == TOKEN)
        return 'read'
    rec = D.enable_token(s, permission=read_only)
    assert seen == [True] and rec == dict(provided=True, used=True, permission='read')
    assert s.env['HF_TOKEN'] == TOKEN and 'HF_HUB_DISABLE_IMPLICIT_TOKEN' not in s.env
    ctx4.mark_self_check()
    s = ctx4.session(fault='leak_token', token=TOKEN)
    D.enable_token(s, permission=lambda sess: 'read')
    try:
        ctx4.evaluate(s, 1)
        raise AssertionError('continued although the outputs held the token')
    except D.StageFailed as exc:
        assert 'did not complete in 3 attempts' in str(exc) and TOKEN not in str(exc)
    assert stage_names(s, ('run_',)) == [f'run_{role}_popqa_hubble_{i}' for i in (1, 2, 3)]
    out = json.loads((ctx4.drive / 'sessions' / s.run_id / 'pairs' / f'{role}_popqa_hubble.json').read_text())
    assert all({c['name'] for c in o['failed_criteria']} == {'no_credential_in_outputs'} for o in out), out
    assert not files_holding(ctx4.base, TOKEN)
    err = next((ctx4.drive / 'evaluation' / 'outputs' / role / 'popqa_hubble').rglob('stderr.log')).read_text()
    assert 'HF_TOKEN present' in err and C.CREDENTIAL_PLACEHOLDER.decode() in err and 'implicit' not in err, err
    session_text = (ctx4.drive / 'sessions' / s.run_id / 'session.json').read_text()
    assert json.loads(session_text)['hugging_face_token_provided'] is True
    s = ctx4.session(token=TOKEN)
    D.enable_token(s, permission=lambda sess: 'read')
    s.write('probe', dict(note='a record that names the token: ' + TOKEN))
    s.run('probe_log', [ctx4.python, '-I', '-B', '-c', 'import os; print("token " + os.environ["HF_TOKEN"])'], 60)
    s.mirror()
    assert not files_holding(ctx4.base, TOKEN)
    assert C.CREDENTIAL_PLACEHOLDER.decode() in (ctx4.drive / 'sessions' / s.run_id / 'logs' / 'probe_log.log').read_text()
    planted = s.eval_root / 'analysis'
    planted.mkdir(parents=True)
    for name, data in (('NOTE.json', json.dumps(dict(note=TOKEN)).encode()),
                       ('SCORES_k5.csv.gz', gzip.compress(('x,' + TOKEN + '\n').encode(), mtime=0))):
        (planted / name).write_bytes(data)
        try:
            D.export_for_local_check(s)
            raise AssertionError('exported a file that holds the token')
        except D.StageFailed as exc:
            assert 'nothing was exported' in str(exc) and name in str(exc) and TOKEN not in str(exc), str(exc)
        assert not (ctx4.drive / 'export' / s.run_id).exists()
        (planted / name).unlink()
        shutil.rmtree(s.local / 'export', ignore_errors=True)
    assert not files_holding(ctx4.base, TOKEN)


@test
def test_constants_and_capacity_pass_as_harness(ctx):
    """The required steps of the self-check, the numbers of tests, and a capacity pass that computes what the pinned
    harness computes: the log-softmax of the logits in their own dtype (softmax_dtype unset)."""
    req = set(D.REQUIRED_CHECKS)
    assert len(req) == len(D.REQUIRED_CHECKS)
    assert {f'model_{r}_pinned_files_and_structure' for r in C.ROLE_ORDER} <= req
    assert {f'format_check_random_model_{a}_first_8_items' for a in ('1b', 'half', 'double', '8b')} <= req
    assert set(D.GPU_CHECKS) == {'gpu', 'gpu_bfloat16_in_environment', 'capacity_pass_8b_random_tokens'} <= req
    for role in C.ROLE_ORDER:      # the layers and head dimension that the format check assumes
        arch = C.MODELS[role]['arch']
        assert D.structure_as_expected(role, dict(layers=C.LAYERS[arch], head_dim=C.HEAD_DIM[arch]))
        assert not D.structure_as_expected(role, dict(layers=C.LAYERS[arch], head_dim=C.HEAD_DIM[arch] + 1))
        assert not D.structure_as_expected(role, dict(layers=C.LAYERS[arch] + 1, head_dim=C.HEAD_DIM[arch]))
    assert {C.MODELS[r]['arch'] for r in C.ROLE_ORDER} == set(C.LAYERS) == set(C.HEAD_DIM)
    assert "'out of memory'" in D.CAPACITY_CODE and 'raise' in D.CAPACITY_CODE
    assert D.MIN_TESTS == dict(simulation_tests_runner=24, simulation_tests_analysis=23,
                               simulation_tests_driver=len(ALL_TESTS)), D.MIN_TESTS
    assert D.CAPACITY_ROLE == '8b100b_p' and C.MODELS[D.CAPACITY_ROLE]['group'] == 'calibration'
    assert (D.CAPACITY_BATCH, D.CAPACITY_TOKENS) == (int(C.BATCH_SIZE), 2048)
    assert 'F.log_softmax(model(ids).logits, dim=-1, dtype=None)' in D.CAPACITY_CODE
    assert '.float()' not in D.CAPACITY_CODE and 'bfloat16' in D.CAPACITY_CODE
    assert all('softmax_dtype' not in C.model_args(k) for k in C.ROLE_ORDER)
    where = subprocess.run([ctx.python, '-I', '-B', '-c', 'import importlib.util, json; s = importlib.util.find_spec('
                            '"lm_eval"); print(json.dumps(list(s.submodule_search_locations)))'],
                           capture_output=True, text=True, timeout=120, check=True).stdout
    src = (Path(json.loads(where)[0]) / 'models' / 'huggingface.py').read_text()
    assert 'softmax_dtype: Optional[Union[str, torch.dtype]] = None' in src
    assert src.count('dtype=self.softmax_dtype') == 2 and 'multi_logits = F.log_softmax(' in src


@test
def test_self_check_flow(ctx):
    """self_check with its steps replaced by stand-ins: every required step once, the 17 models in order, each removed
    from the local disk after its check, the capacity pass only on a GPU of batch 2 and required to fit, the four
    format checks with the head dimensions of the four architectures, a marker that the gate accepts only for a
    self-check on a GPU."""
    events = []
    snap_dir = ctx.base / 'stand_in_snapshot'
    snap_dir.mkdir(exist_ok=True)
    for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'):
        (snap_dir / name).write_text('{}')

    def fetch_model(s, role, structure=False):
        events.append(('fetch', role, structure))
        return dict(snapshot=str(snap_dir), structure=dict(ok=True), tag_moved=False, ok=True)

    def capacity_pass(s, role, required=True, snapshot=None):
        events.append(('capacity', role, required, snapshot))
        return dict(fits=True, peak_memory_mib=28500)

    freed = {}

    def free_model(s, role):
        events.append(('free', role))
        return freed.get(role, True)

    def pairs(s, root, role, task, **kw):
        events.append(('pair', role, task, kw.get('kind'), kw.get('limit')))
        return dict(outcome='complete')
    def gpu_check(s, min_memory_mib=None):
        events.append(('gpu', min_memory_mib))
        return dict(name='NVIDIA A100-SXM4-40GB', memory_mib=40960, compute_capability='8.0')
    stand_ins = dict(gpu_check=gpu_check,
                     build_environment=lambda s, uv=None: (s.py, dict(python=D.PYTHON_VERSION, freeze=[])),
                     enable_token=lambda s: dict(provided=False, used=False, permission=None),
                     gpu_runtime_check=lambda s: dict(bf16_supported=True, matmul_ok=True, capability=[8, 9]),
                     verify_task_config=lambda s: dict(files=17), verify_datasets=lambda s: dict(sets=6),
                     fetch_model=fetch_model, capacity_pass=capacity_pass, free_model=free_model,
                     run_pair_with_retries=pairs)
    real = {k: getattr(D, k) for k in stand_ins}

    def session(mode, bundle):
        s = ctx.session(mode=mode, bundle=bundle)
        real_run = s.run

        def run(name, cmd, timeout, check=True, env=None):
            if name.startswith('tests_'):
                n = D.MIN_TESTS['simulation_' + name]
                Path(cmd[cmd.index('--report') + 1]).write_text(json.dumps(dict(tests=n, failed=0)))
                events.append(('tests', name))
                return real_run(name, [ctx.python, '-I', '-B', '-c', 'pass'], timeout, check=check, env=env)
            if name.startswith('tiny_model_build_'):
                events.append(('tiny', name, int(cmd[cmd.index('--head-dim') + 1])))
                return real_run(name, [ctx.python, '-I', '-B', '-c', 'pass'], timeout, check=check, env=env)
            return real_run(name, cmd, timeout, check=check, env=env)
        s.run = run
        return s
    for k, v in stand_ins.items():
        setattr(D, k, v)
    try:
        bundle = 'd' * 64
        s = session('self_check', bundle)
        report = D.self_check(s)
        assert report['passed'], [c for c in report['checks'] if not c['passed']]
        names = [c['check'] for c in report['checks']]
        assert sorted(names) == sorted(D.REQUIRED_CHECKS), sorted(set(names) ^ set(D.REQUIRED_CHECKS))
        model_events = [e for e in events if e[0] in ('fetch', 'capacity', 'free')]
        want = []
        for role in C.ROLE_ORDER:
            want += [('fetch', role, True)]
            if role == D.CAPACITY_ROLE:
                want += [('capacity', role, True, str(snap_dir))]
            want += [('free', role)]
        assert model_events == want, model_events
        assert [e[2] for e in events if e[0] == 'tiny'] == [64, 90, 48, 128]
        assert sorted({e[1] for e in events if e[0] == 'pair'}) == sorted(['DUMMY'] + [f'TINY_{a}' for a in
                                                                                     ('1b', 'half', 'double', '8b')])
        assert all(e[4] == 8 for e in events if e[0] == 'pair' and e[1].startswith('TINY_'))
        assert [e[1] for e in events if e[0] == 'tests'] == ['tests_runner', 'tests_analysis', 'tests_driver']
        assert [e for e in events if e[0] == 'gpu'] == [('gpu', C.MIN_GPU_MEMORY_MIB[2])], events  # an A100
        gate = ctx.session(bundle=bundle)
        assert D.read_self_check(gate)['marker']['run_id'] == s.run_id
        events.clear()
        local = 'e' * 64
        s = session('self_check_local', local)
        report = D.self_check(s, check_gpu=False, device='cpu', dtype='float32')
        assert report['passed'] and not [e for e in events if e[0] == 'capacity'], events
        assert not {c['check'] for c in report['checks']} & set(D.GPU_CHECKS)
        try:
            D.read_self_check(ctx.session(bundle=local))
            raise AssertionError('a self-check without a GPU opened the gate')
        except D.StageFailed as exc:
            assert 'self-check' in str(exc), str(exc)
        events.clear()
        freed['half_s'] = False
        other = 'f' * 64
        s = session('self_check', other)
        report = D.self_check(s)
        assert not report['passed']
        assert [e[1] for e in events if e[0] == 'free'][-1] == 'half_s'
        assert not [e for e in events if e[0] == 'fetch' and e[1] == 'double_p'], events
        assert not (ctx.drive / f'SELF_CHECK_PASSED_{other[:16]}.json').exists()
    finally:
        for k, v in real.items():
            setattr(D, k, v)


ALL_TESTS = ('test_gates', 'test_gpu_by_batch', 'test_batch_1_order_and_records', 'test_batch_2_capacity_then_analysis',
             'test_resume_skips_done_work', 'test_analysis_bound_to_outputs_and_bundle',
             'test_changed_record_is_recomputed', 'test_code_check_stops_the_analysis', 'test_output_retry',
             'test_two_complete_attempts_stop_at_once', 'test_constants_and_capacity_pass_as_harness',
             'test_self_check_flow', 'test_failures_stop_the_session_then_resume',
             'test_environment_check_before_next_model', 'test_token_read_only_and_never_written')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--python', required=True)
    ap.add_argument('--report')
    a = ap.parse_args()
    base = Path(tempfile.mkdtemp(prefix='driver_tests_'))
    ctx = Ctx(base / 'a', a.python)
    for fn in (test_gates, test_gpu_by_batch, test_batch_1_order_and_records, test_batch_2_capacity_then_analysis,
               test_resume_skips_done_work, test_analysis_bound_to_outputs_and_bundle,
               test_changed_record_is_recomputed, test_code_check_stops_the_analysis, test_output_retry,
               test_two_complete_attempts_stop_at_once, test_constants_and_capacity_pass_as_harness,
               test_self_check_flow):
        fn(ctx)
    shutil.rmtree(base / 'a', ignore_errors=True)
    for name, fn in (('b', test_failures_stop_the_session_then_resume), ('c', test_environment_check_before_next_model),
                     ('d', test_token_read_only_and_never_written)):
        fn(Ctx(base / name, a.python))
        shutil.rmtree(base / name, ignore_errors=True)
    assert [r['test'] for r in RESULTS] == list(ALL_TESTS)
    n_fail = sum(not r['passed'] for r in RESULTS)
    summary = dict(suite='driver', tests=len(RESULTS), failed=n_fail, results=RESULTS)
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=1) + '\n')
    shutil.rmtree(base, ignore_errors=True)
    print(f'driver tests: {len(RESULTS) - n_fail} passed, {n_fail} failed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
