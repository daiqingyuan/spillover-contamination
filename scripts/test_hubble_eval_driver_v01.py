"""Simulation tests of the notebook driver (design v03, sections 3, 5 and 10), with the stand-in harness and a test
mapping: the order P, environment check, S, C1, C2, analysis; the gates (registration address, passed self-check,
recorded environment check); retries within a session; resumption in a new session after failures; a changed record.
No model, no network, no GPU.

    python -I scripts/test_hubble_eval_driver_v01.py --python <python of the evaluation environment> [--report <json>]
"""
import argparse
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
import hubble_eval_common_v01 as C  # noqa: E402
import hubble_eval_colab_v01 as D  # noqa: E402
import test_hubble_eval_runner_v01 as T  # noqa: E402

RESULTS = []
PROJECT = HERE.parent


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
    for rel in (C.LOCK_FILE, C.PUBLIC_TABLE, 'data/hubble_eval_v01/TASK_CONFIG_RECORD.json'):
        (proj / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / rel, proj / rel)
    shutil.copytree(PROJECT / C.TASK_DIR, proj / C.TASK_DIR)
    T.make_test_mapping(proj / C.MAPPING_DIR)
    return proj


class Ctx:
    def __init__(self, base, python):
        self.base = Path(base)
        self.project = make_project(self.base)
        self.drive = self.base / 'drive'
        self.python = python
        self.bundle = 'b' * 64
        self.fetched = []

    def session(self, fault=''):
        s = D.Session(self.project, self.drive, self.base / 'local', 'evaluate', self.bundle)
        s.py = Path(self.python)
        s.env.update(FAKE_LM_EVAL_MAPPING=str(self.project / C.MAPPING_DIR), FAKE_LM_EVAL_FAULT=fault)
        return s

    def harness(self):
        return [self.python, '-I', '-B', str(self.project / 'scripts' / 'fake_lm_eval_v01.py')]

    def fetch(self, s, role):
        self.fetched.append(role)
        return {}

    def mark_self_check(self):
        self.drive.mkdir(parents=True, exist_ok=True)
        C.write_json_atomic(self.drive / f'SELF_CHECK_PASSED_{self.bundle[:16]}.json',
                            dict(run_id='test', bundle_sha256=self.bundle, finished_utc=D.utc_now()))

    def evaluate(self, s, url='https://osf.io/abcde'):
        return D.evaluate(s, url, harness=self.harness(), fetch=self.fetch, sleep=lambda x: None)


def attempts(ctx, role, task):
    p = ctx.drive / 'evaluation' / 'outputs' / role / task
    return sorted(x.name for x in p.iterdir() if x.is_dir()) if p.exists() else []


@test
def test_gates(ctx):
    s = ctx.session()
    for url in ('', 'osf.io/abcde', 'http://example.org'):
        try:
            ctx.evaluate(s, url)
            raise AssertionError('accepted a missing registration address')
        except D.StageFailed as exc:
            assert 'registration' in str(exc)
    try:
        ctx.evaluate(s)
        raise AssertionError('evaluated without a passed self-check')
    except D.StageFailed as exc:
        assert 'self-check' in str(exc)
    assert not (ctx.drive / 'evaluation' / 'outputs').exists()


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
    for kind, name in (('env_check', 'ENV_CHECK.json'), ('analysis', 'RESULT.json')):
        assert D.recorded(ctx.drive / 'evaluation' / kind, ['SCORES.csv.gz', 'SCORES.csv.gz.sources.json', name])
    env = json.loads((ctx.drive / 'evaluation' / 'env_check' / 'ENV_CHECK.json').read_text())
    assert env['pairs_present'] == sorted(f'P/{t}' for t in C.TASK_ORDER)
    assert len(res['hypotheses']) == 14
    index = json.loads((ctx.drive / 'export' / s.run_id / 'export_index.json').read_text())
    assert index['parts'] and all((ctx.drive / 'export' / s.run_id / p['name']).exists() for p in index['parts'])
    assert (ctx.drive / 'sessions' / s.run_id / 'evaluation_end.json').exists()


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
def test_changed_record_is_recomputed(ctx):
    res = ctx.drive / 'evaluation' / 'analysis' / 'RESULT.json'
    res.write_text(res.read_text().replace('"holds"', '"HOLDS"').replace('"not_met"', '"NOT_MET"'))
    s = ctx.session()
    ctx.evaluate(s)
    assert [st for st in s.stages if st['stage'] == 'analysis_run']
    assert list((ctx.drive / 'evaluation' / 'moved_aside').glob('analysis_*'))
    assert D.recorded(ctx.drive / 'evaluation' / 'analysis', ['SCORES.csv.gz', 'SCORES.csv.gz.sources.json',
                                                               'RESULT.json'])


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
    assert D.recorded(ctx2.drive / 'evaluation' / 'analysis', ['SCORES.csv.gz', 'SCORES.csv.gz.sources.json',
                                                                'RESULT.json'])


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
    s2 = ctx3.session()
    ctx3.evaluate(s2)
    order = [st['stage'] for st in s2.stages if st['stage'].startswith(('run_', 'env_check'))]
    assert order[0] == 'env_check_export' and order[1] == 'env_check_run' and order[2].startswith('run_S_'), order


@test
def test_output_retry(ctx):
    s = ctx.session()
    calls = []

    def flaky(name, cmd, timeout):
        calls.append(name)
        if len(calls) < 3:
            raise D.StageFailed('429 Too Many Requests')
        return dict(ok=True)
    s.output = flaky
    assert s.output_retry('step', [], 10, sleep=lambda x: None) == dict(ok=True)
    assert calls == ['step_1', 'step_2', 'step_3']
    calls.clear()

    def broken(name, cmd, timeout):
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
    sfile = next((ctx.drive / 'evaluation' / 'outputs' / 'P' / 'mmlu_hubble').rglob('samples_*.jsonl'))
    with open(sfile, 'a') as f:
        f.write(' ')
    s = ctx.session()
    try:
        ctx.evaluate(s)
        raise AssertionError('S continued after P changed')
    except D.StageFailed as exc:
        assert 'differ from those of the recorded environment check' in str(exc)
    assert [st['stage'] for st in s.stages if st['stage'].startswith('run_')] == ['run_P_mmlu_hubble_1']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--python', required=True)
    ap.add_argument('--report')
    a = ap.parse_args()
    base = Path(tempfile.mkdtemp(prefix='driver_tests_'))
    ctx = Ctx(base / 'a', a.python)
    for fn in (test_gates, test_full_order_and_records, test_resume_skips_done_work,
               test_changed_record_is_recomputed, test_output_retry, test_two_complete_attempts_stop_at_once,
               test_changed_p_after_environment_check_stops):
        fn(ctx)
    test_failures_stop_the_session_then_resume(Ctx(base / 'b', a.python))
    test_s_waits_for_recorded_environment_check(Ctx(base / 'c', a.python))
    n_fail = sum(not r['passed'] for r in RESULTS)
    summary = dict(suite='driver', tests=len(RESULTS), failed=n_fail, results=RESULTS)
    if a.report:
        Path(a.report).write_text(json.dumps(summary, indent=1) + '\n')
    shutil.rmtree(base, ignore_errors=True)
    print(f'driver tests: {len(RESULTS) - n_fail} passed, {n_fail} failed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
