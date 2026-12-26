"""Simulation tests of the notebook driver (design v04, sections 3, 5, 9 and 10), with the stand-in harness and a test
mapping: the order P, environment check, S, C1, C2, analysis; the gates (registration address, a passed self-check of
this bundle read back from its report, a recorded environment check); retries within a session; resumption in a new
session after failures; a changed record; recorded results bound to the outputs on storage and to the bundle; the
optional Hugging Face token (accepted only as read-only, never written to any file). No model, no network, no GPU.

    python -I scripts/test_hubble_eval_driver_v02.py --python <python of the evaluation environment> [--report <json>]
"""
import argparse
import gzip
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hubble_eval_common_v02 as C  # noqa: E402
import hubble_eval_colab_v02 as D  # noqa: E402
import test_hubble_eval_runner_v02 as T  # noqa: E402

RESULTS = []
PROJECT = HERE.parent
TOKEN = 'hf_' + 'Zt9' * 12  # not a real token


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
    """A copy of the bundle layout with the test mapping in place of the frozen one."""
    proj = Path(base) / 'project'
    shutil.copytree(PROJECT / 'scripts', proj / 'scripts', ignore=shutil.ignore_patterns('__pycache__'))
    for rel in (C.LOCK_FILE, C.PUBLIC_TABLE, C.TASK_CONFIG_RECORD):
        (proj / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / rel, proj / rel)
    shutil.copytree(PROJECT / C.TASK_DIR, proj / C.TASK_DIR)
    T.make_test_mapping(proj / C.MAPPING_DIR)
    return proj


def self_check_report(bundle, run_id):
    """The report of a passed self-check in Colab, as finish_self_check writes it."""
    details = dict(gpu=dict(name='NVIDIA L4', driver='550.54.15', memory_mib=23034, compute_capability='8.9'),
                   gpu_bfloat16_in_environment=dict(device='NVIDIA L4', capability=[8, 9], bf16_supported=True,
                                                    matmul_ok=True))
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
        self.fetched = []

    def session(self, fault='', bundle=None, token=None):
        s = D.Session(self.project, self.drive, self.base / 'local', 'evaluate', bundle or self.bundle, hf_token=token)
        s.py = Path(self.python)
        s.env.update(FAKE_LM_EVAL_MAPPING=str(self.project / C.MAPPING_DIR), FAKE_LM_EVAL_FAULT=fault)
        return s

    def harness(self):
        return [self.python, '-I', '-B', str(self.project / 'scripts' / 'fake_lm_eval_v02.py')]

    def fetch(self, s, role):
        self.fetched.append(role)
        return {}

    def mark_self_check(self, bundle=None, change_report=None, change_marker=None, after=None):
        """Write a self-check report and its marker as a passed self-check in Colab does; the change functions alter
        them before they are written, after() alters the files once written."""
        bundle = bundle or self.bundle
        run_id = 'hubble_eval_self_check_20261218T000000_000000Z_' + os.urandom(2).hex()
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

    def evaluate(self, s, url='https://osf.io/abcde'):
        return D.evaluate(s, url, harness=self.harness(), fetch=self.fetch, sleep=lambda x: None)


def attempts(ctx, role, task):
    p = ctx.drive / 'evaluation' / 'outputs' / role / task
    return sorted(x.name for x in p.iterdir() if x.is_dir()) if p.exists() else []


def files_holding(base, token):
    return [str(p) for p in Path(base).rglob('*') if p.is_file() and token.encode() in p.read_bytes()]


@test
def test_gates(ctx):
    s = ctx.session()
    for url in ('', '   ', 'osf.io/abcde', 'http://example.org', D.EXAMPLE_REGISTRATION_URL,
                D.EXAMPLE_REGISTRATION_URL + '/', 'HTTPS://OSF.IO/XXXXX', 'https://osf.io/', 'https://osf.io/abcd',
                'https://osf.io/abcde/files', 'https://example.org/abcde', 'https://osf.io/abcde?view_only=1',
                'http://osf.io/abcde'):
        try:
            ctx.evaluate(s, url)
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
        'report changed after its marker': dict(after=tamper),
        'report missing': dict(after=lambda rp, mp: rp.unlink()),
        'report null': dict(change_report=lambda r: None),
        'report not passed': dict(change_report=lambda r: dict(r, passed=False)),
        'report of another bundle': dict(change_report=lambda r: dict(r, bundle_sha256='c' * 64)),
        'report of another mode': dict(change_report=lambda r: dict(r, mode='self_check_local')),
        'report with model evaluation': dict(change_report=lambda r: dict(r, hubble_models_evaluated=True)),
        'GPU step missing': dict(change_report=drop('gpu')),
        'bfloat16 step missing': dict(change_report=drop('gpu_bfloat16_in_environment')),
        'model step missing': dict(change_report=drop('model_C2_pinned_files_and_structure')),
        'format check missing': dict(change_report=drop('format_check_random_model_first_8_items')),
        'token step failed': dict(change_report=fail('hugging_face_token')),
        'GPU below 8.0': dict(change_report=set_detail('gpu', compute_capability='7.5')),
        'no bfloat16 matmul': dict(change_report=set_detail('gpu_bfloat16_in_environment', matmul_ok=False)),
        'driver tests not run': dict(change_report=set_detail('simulation_tests_driver', tests=0)),
        'runner tests failed': dict(change_report=set_detail('simulation_tests_runner', failed=1)),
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
            ctx.evaluate(s)
            raise AssertionError('evaluated with a self-check that does not qualify: ' + name)
        except D.StageFailed as exc:
            assert 'self-check' in str(exc), (name, str(exc))
    assert not (ctx.drive / 'evaluation' / 'outputs').exists()
    shutil.rmtree(ctx.drive / 'sessions', ignore_errors=True)
    for p in ctx.drive.glob('SELF_CHECK_PASSED_*.json'):
        p.unlink()
    ctx.mark_self_check()
    s = ctx.session()
    gates = D.check_gates(s, 'https://osf.io/abcde')
    assert gates['registration'] == 'https://osf.io/abcde' and gates['report_checks'] == len(D.REQUIRED_CHECKS)


@test
def test_full_order_and_records(ctx):
    ctx.mark_self_check()
    s = ctx.session()
    res = ctx.evaluate(s)
    order = [st['stage'] for st in s.stages if st['stage'].startswith(('run_', 'env_check', 'analysis'))]
    first_s = next(i for i, n in enumerate(order) if n.startswith('run_S_'))
    env_i = order.index('env_check_run')
    assert all(n.startswith('run_P_') for n in order[:env_i - 1]) and env_i < first_s, order
    assert ctx.fetched == ['P', 'S', 'C1', 'C2']
    for role in C.ROLE_ORDER:
        for task in C.TASK_ORDER:
            assert len(attempts(ctx, role, task)) == 1
    for kind in ('env_check', 'analysis'):
        assert D.recorded(ctx.drive / 'evaluation' / kind, D.RECORD_NAMES[kind])
    env = json.loads((ctx.drive / 'evaluation' / 'env_check' / 'ENV_CHECK.json').read_text())
    assert env['pairs_present'] == sorted(f'P/{t}' for t in C.TASK_ORDER)
    assert len(res['hypotheses']) == 14 and res['k4_reading']['h6_status'] in ('holds', 'not_met', 'not_evaluable')
    rec = json.loads((ctx.drive / 'evaluation' / 'analysis' / 'RECORD.json').read_text())
    assert rec['binding']['bundle_sha256'] == ctx.bundle and len(rec['binding']['manifests']) == 32
    assert all(v is not None for v in rec['binding']['manifests'].values())
    env_rec = json.loads((ctx.drive / 'evaluation' / 'env_check' / 'RECORD.json').read_text())
    assert sorted(env_rec['binding']) == ['manifests'] and len(env_rec['binding']['manifests']) == 8
    index = json.loads((ctx.drive / 'export' / s.run_id / 'export_index.json').read_text())
    assert index['parts'] and all((ctx.drive / 'export' / s.run_id / p['name']).exists() for p in index['parts'])
    assert (ctx.drive / 'sessions' / s.run_id / 'evaluation_end.json').exists()
    err = next((ctx.drive / 'evaluation' / 'outputs' / 'P' / 'popqa_hubble').rglob('stderr.log')).read_text()
    assert 'HF_TOKEN absent' in err and 'implicit token disabled' in err, err


@test
def test_resume_skips_done_work(ctx):
    before = {(r, t): attempts(ctx, r, t) for r in C.ROLE_ORDER for t in C.TASK_ORDER}
    ctx.fetched.clear()
    s = ctx.session()
    ctx.evaluate(s)
    assert not [st for st in s.stages if st['stage'].startswith('run_')]
    assert ctx.fetched == []
    assert before == {(r, t): attempts(ctx, r, t) for r in C.ROLE_ORDER for t in C.TASK_ORDER}
    assert not [st for st in s.stages if st['stage'] in ('env_check_run', 'analysis_run')]


@test
def test_analysis_bound_to_outputs_and_bundle(ctx):
    """An output of S, C1 or C2 generated again makes the recorded analysis stale; so does another bundle."""
    res_dir = ctx.drive / 'evaluation' / 'analysis'
    for role, task in (('S', 'piqa_hubble'), ('C1', 'mmlu_hubble'), ('C2', 'winogrande_hubble_mcq')):
        before = json.loads((res_dir / 'RECORD.json').read_text())['binding']
        p = ctx.drive / 'evaluation' / 'outputs' / role / task
        old = attempts(ctx, role, task)[0]
        aside = ctx.base / 'moved_by_hand' / f'{role}_{task}'
        aside.mkdir(parents=True)
        for name in (old, old + '.manifest.json'):
            os.replace(p / name, aside / name)
        s = ctx.session()
        ctx.evaluate(s)
        stages = [st['stage'] for st in s.stages]
        assert [n for n in stages if n.startswith('run_')] == [f'run_{role}_{task}_1'], stages
        assert 'analysis_run' in stages and 'env_check_run' not in stages, stages
        after = json.loads((res_dir / 'RECORD.json').read_text())['binding']
        key = f'{role}/{task}'
        assert after['manifests'][key] not in (None, before['manifests'][key])
        assert {k: v for k, v in after['manifests'].items() if k != key} == {
            k: v for k, v in before['manifests'].items() if k != key}
        assert any(json.loads((d / 'RECORD.json').read_text())['binding'] == before
                   for d in (ctx.drive / 'evaluation' / 'moved_aside').glob('analysis_*'))
    assert len(list((ctx.drive / 'evaluation' / 'moved_aside').glob('analysis_*'))) == 3
    other = 'c' * 64
    ctx.mark_self_check(bundle=other)
    s = ctx.session(bundle=other)
    ctx.evaluate(s)
    stages = [st['stage'] for st in s.stages]
    assert not [n for n in stages if n.startswith('run_')] and 'analysis_run' in stages, stages
    assert 'env_check_run' not in stages, stages
    assert json.loads((res_dir / 'RECORD.json').read_text())['binding']['bundle_sha256'] == other
    s = ctx.session()
    ctx.evaluate(s)
    assert 'analysis_run' in [st['stage'] for st in s.stages]
    s = ctx.session()
    ctx.evaluate(s)
    assert 'analysis_run' not in [st['stage'] for st in s.stages]


@test
def test_changed_record_is_recomputed(ctx):
    res = ctx.drive / 'evaluation' / 'analysis' / 'RESULT.json'
    res.write_text(res.read_text().replace('"holds"', '"HOLDS"').replace('"not_met"', '"NOT_MET"'))
    n_before = len(list((ctx.drive / 'evaluation' / 'moved_aside').glob('analysis_*')))
    s = ctx.session()
    ctx.evaluate(s)
    assert [st for st in s.stages if st['stage'] == 'analysis_run']
    assert len(list((ctx.drive / 'evaluation' / 'moved_aside').glob('analysis_*'))) == n_before + 1
    assert D.recorded(ctx.drive / 'evaluation' / 'analysis', D.RECORD_NAMES['analysis'])
    real = D.current_manifests

    def changed_during_export(sess, roles):
        out = real(sess, roles)
        if list(roles) == list(C.ROLE_ORDER):
            out['C2/popqa_hubble'] = '0' * 64
        return out
    D.current_manifests = changed_during_export
    try:
        s = ctx.session()
        try:
            ctx.evaluate(s)
            raise AssertionError('analysed item scores exported from other manifests than the binding')
        except D.StageFailed as exc:
            assert 'changed while the item scores were exported' in str(exc), str(exc)
    finally:
        D.current_manifests = real
    assert not (ctx.drive / 'evaluation' / 'analysis').exists()
    s = ctx.session()
    ctx.evaluate(s)
    assert 'analysis_run' in [st['stage'] for st in s.stages]
    assert D.recorded(ctx.drive / 'evaluation' / 'analysis', D.RECORD_NAMES['analysis'])


@test
def test_failures_stop_the_session_then_resume(ctx2):
    ctx2.mark_self_check()
    s = ctx2.session(fault='exit1')
    try:
        ctx2.evaluate(s)
        raise AssertionError('no stop after three failed attempts')
    except D.StageFailed as exc:
        assert 'did not complete in 3 attempts' in str(exc)
    runs = [st for st in s.stages if st['stage'].startswith('run_')]
    assert [st['stage'] for st in runs] == [f'run_P_popqa_hubble_{i}' for i in (1, 2, 3)], runs
    assert len(attempts(ctx2, 'P', 'popqa_hubble')) == 1  # the latest failed attempt; earlier ones moved aside
    aside = ctx2.drive / 'evaluation' / 'moved_aside' / 'P' / 'popqa_hubble'
    assert len(list(aside.rglob('*.manifest.json'))) == 2
    assert not (ctx2.drive / 'evaluation' / 'env_check').exists()
    s2 = ctx2.session()
    ctx2.evaluate(s2)
    assert len(list(aside.rglob('*.manifest.json'))) == 3
    assert D.recorded(ctx2.drive / 'evaluation' / 'analysis', D.RECORD_NAMES['analysis'])


@test
def test_s_waits_for_recorded_environment_check(ctx3):
    ctx3.mark_self_check()
    s = ctx3.session()
    real = D.analysis_step

    def env_check_fails(sess, kind, roles):
        if kind == 'env_check':
            raise D.StageFailed('simulated failure of the environment check')
        return real(sess, kind, roles)
    D.analysis_step = env_check_fails
    try:
        try:
            ctx3.evaluate(s)
            raise AssertionError('continued without an environment check')
        except D.StageFailed:
            pass
    finally:
        D.analysis_step = real
    assert not (ctx3.drive / 'evaluation' / 'outputs' / 'S').exists()

    def hold_back_s(sess, role):
        if role != 'P':
            raise D.StageFailed('S held back for the test')
    s2 = ctx3.session()
    try:
        D.evaluate(s2, 'https://osf.io/abcde', harness=ctx3.harness(), fetch=hold_back_s, sleep=lambda x: None)
        raise AssertionError('S was not held back')
    except D.StageFailed as exc:
        assert 'held back' in str(exc), str(exc)
    order = [st['stage'] for st in s2.stages if st['stage'].startswith(('run_', 'env_check'))]
    assert order == ['env_check_export', 'env_check_run'], order
    assert not (ctx3.drive / 'evaluation' / 'outputs' / 'S').exists()
    rec = ctx3.drive / 'evaluation' / 'env_check' / 'RECORD.json'
    before = json.loads(rec.read_text())['binding']['manifests']
    p = ctx3.drive / 'evaluation' / 'outputs' / 'P' / 'piqa_hubble'
    old = attempts(ctx3, 'P', 'piqa_hubble')[0]
    aside = ctx3.base / 'moved_by_hand'
    aside.mkdir()
    for name in (old, old + '.manifest.json'):
        os.replace(p / name, aside / name)
    s3 = ctx3.session()
    ctx3.evaluate(s3)
    order = [st['stage'] for st in s3.stages if st['stage'].startswith(('run_', 'env_check'))]
    assert order[:3] == ['run_P_piqa_hubble_1', 'env_check_export', 'env_check_run'], order
    assert order[3].startswith('run_S_'), order
    after = json.loads(rec.read_text())['binding']['manifests']
    assert after['P/piqa_hubble'] not in (None, before['P/piqa_hubble'])
    assert {k: v for k, v in after.items() if k != 'P/piqa_hubble'} == {
        k: v for k, v in before.items() if k != 'P/piqa_hubble'}
    assert list((ctx3.drive / 'evaluation' / 'moved_aside').glob('env_check_*'))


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
    p = ctx.drive / 'evaluation' / 'outputs' / 'S' / 'mmlu_hubble'
    first = attempts(ctx, 'S', 'mmlu_hubble')[0]
    second = 'attempt_20990101T000000_000000Z_abcdef'
    shutil.copytree(p / first, p / second)
    m = json.loads((p / (first + '.manifest.json')).read_text())
    m['attempt'] = second
    (p / (second + '.manifest.json')).write_text(json.dumps(m))
    s = ctx.session()
    try:
        ctx.evaluate(s)
        raise AssertionError('continued with two complete attempts')
    except D.StageFailed as exc:
        assert 'two complete attempts' in str(exc)
    assert [st['stage'] for st in s.stages if st['stage'].startswith('run_')] == ['run_S_mmlu_hubble_1']
    shutil.rmtree(p / second)
    (p / (second + '.manifest.json')).unlink()


@test
def test_changed_p_after_environment_check_stops(ctx):
    before = attempts(ctx, 'P', 'mmlu_hubble')
    sfile = next((ctx.drive / 'evaluation' / 'outputs' / 'P' / 'mmlu_hubble').rglob('samples_*.jsonl'))
    with open(sfile, 'a') as f:
        f.write(' ')
    ctx.fetched.clear()
    s = ctx.session()
    try:
        ctx.evaluate(s)
        raise AssertionError('S continued after P changed')
    except D.StageFailed as exc:
        assert 'differ from those of the recorded environment check' in str(exc)
    assert not [st for st in s.stages if st['stage'].startswith(('run_', 'env_check', 'analysis'))], s.stages
    assert ctx.fetched == [] and attempts(ctx, 'P', 'mmlu_hubble') == before
    assert not list((ctx.drive / 'evaluation' / 'moved_aside').glob('P/mmlu_hubble/*'))


@test
def test_token_read_only_and_never_written(ctx4):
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
    for role, words in (('write', 'of type write'), ('fineGrained', 'of type fineGrained'), (None, 'not accepted')):
        try:
            D.enable_token(s, permission=lambda sess, role=role: role)
            raise AssertionError('accepted a token that is not read-only: ' + repr(role))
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
        ctx4.evaluate(s)
        raise AssertionError('continued although the outputs held the token')
    except D.StageFailed as exc:
        assert 'did not complete in 3 attempts' in str(exc) and TOKEN not in str(exc)
    assert [st['stage'] for st in s.stages if st['stage'].startswith('run_')] == [
        f'run_P_popqa_hubble_{i}' for i in (1, 2, 3)]
    out = json.loads((ctx4.drive / 'sessions' / s.run_id / 'pairs' / 'P_popqa_hubble.json').read_text())
    assert all({c['name'] for c in o['failed_criteria']} == {'no_credential_in_outputs'} for o in out), out
    assert not files_holding(ctx4.base, TOKEN)
    err = next((ctx4.drive / 'evaluation' / 'outputs' / 'P' / 'popqa_hubble').rglob('stderr.log')).read_text()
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
                       ('SCORES.csv.gz', gzip.compress(('x,' + TOKEN + '\n').encode(), mtime=0))):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--python', required=True)
    ap.add_argument('--report')
    a = ap.parse_args()
    base = Path(tempfile.mkdtemp(prefix='driver_tests_'))
    ctx = Ctx(base / 'a', a.python)
    for fn in (test_gates, test_full_order_and_records, test_resume_skips_done_work,
               test_analysis_bound_to_outputs_and_bundle, test_changed_record_is_recomputed, test_output_retry,
               test_two_complete_attempts_stop_at_once, test_changed_p_after_environment_check_stops):
        fn(ctx)
    test_failures_stop_the_session_then_resume(Ctx(base / 'b', a.python))
    test_s_waits_for_recorded_environment_check(Ctx(base / 'c', a.python))
    test_token_read_only_and_never_written(Ctx(base / 'd', a.python))
    n_fail = sum(not r['passed'] for r in RESULTS)
    summary = dict(suite='driver', tests=len(RESULTS), failed=n_fail, results=RESULTS)
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=1) + '\n')
    shutil.rmtree(base, ignore_errors=True)
    print(f'driver tests: {len(RESULTS) - n_fail} passed, {n_fail} failed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
