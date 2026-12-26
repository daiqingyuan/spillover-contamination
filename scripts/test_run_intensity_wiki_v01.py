"""Tests of the runner of the exposure-intensity study: job lists and loaders on inputs built from the pinned files (no model).
Run from the project root: python3 -m pytest -q scripts/test_run_intensity_wiki_v01.py"""
import json, shutil, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_intensity_wiki_v01 as G
import run_intensity_wiki_v01 as R

STEPS = dict(B=96, A1=96, A9=144, D=384, D1=384, LP=96, LM=96)
LRS = dict(B=1e-06, A1=1e-06, A9=1e-06, D=1e-06, D1=1e-06, LP=1e-05, LM=1e-07)


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    base = tmp_path_factory.mktemp('runner')
    G.main(['--out', str(base / 'inputs')])
    G.main(['--rehearsal', '--out', str(base / 'rehearsal')])
    return base


@pytest.fixture
def formal(inputs, monkeypatch):
    monkeypatch.setattr(R, 'INPUTS', inputs / 'inputs')
    monkeypatch.setattr(R, 'INPUTS_SHA', None)   # a build of the test, not the pinned inputs
    monkeypatch.setattr(R, 'REHEARSAL', False)
    monkeypatch.setattr(R, 'STATE', {})
    return inputs / 'inputs'


def test_sessions_and_job_lists(formal):
    d = R.design()
    s = R.sessions()
    assert sorted(s) == ['chronos2_int_a', 'chronos2_int_b', 'chronos2_int_c', 'chronos2_int_d', 'timesfm25_int_a', 'timesfm25_int_b']
    assert [w for name in sorted(s) if name.startswith('chronos2') for w in s[name][1]] == list(R.WORLDS)
    assert list(s['timesfm25_int_a'][1]) + list(s['timesfm25_int_b'][1]) == list(R.WORLDS)
    total = 0
    for name, (family, worlds) in s.items():
        jobs = R.job_list(name, d)
        kinds = Counter(j['kind'] for j in jobs)
        gate = 0 if family == 'chronos2' else 1
        assert kinds['gate'] == gate and kinds['base_eval'] == len(worlds) and kinds['train'] == 19 * len(worlds) + 1
        train = [j for j in jobs if j['kind'] == 'train' and 'repeat_of' not in j]
        total += len(train)
        assert all(j['family'] == family and j['steps'] == STEPS[j['condition']] and j['lr'] == LRS[j['condition']] for j in train)
        assert Counter(j['condition'] for j in train) == Counter({c: n * len(worlds) for c, n in dict(B=3, A1=2, A9=3, D=3, D1=2, LP=3, LM=3).items()})
        assert not [j for j in train if j['condition'] in ('A1', 'D1') and j['policy'] == 'C']
        assert {j['input_set'] for j in train if j['condition'] in ('LP', 'LM')} == {'B'}
        first = train[0]
        assert (first['world'], first['condition'], first['policy']) == (worlds[0], 'B', 'C') and jobs[-1]['repeat_of'] == first['id']
        order = [(j['world'], j['condition'], j['policy']) for j in train]
        assert order == sorted(order, key=lambda t: (R.WORLDS.index(t[0]), R.CONDITIONS.index(t[1]), R.POLICIES.index(t[2])))
    assert total == 608


def test_every_training_job_loads(formal, monkeypatch):
    d = R.design()
    man, _ = R.inputs_manifest()
    for session in ('chronos2_int_a', 'chronos2_int_d'):
        for job in [j for j in R.job_list(session, d) if j['kind'] == 'train']:
            monkeypatch.setattr(R, 'STATE', dict(job=job, manifest=man))
            monkeypatch.setattr(R.P, 'STEPS', job['steps'])
            meta, ctx = R.load_world(job['world'])
            frag, batches = R.load_policy(job['world'], meta, job['policy'])
            assert ctx.shape == (192, 128) and len(batches) == job['steps'] and frag.shape[1] == 144
            assert len(frag) == dict(B=256, A1=320, A9=256, D=1024, D1=1088)[job['input_set']]


def test_steps_of_the_execution_code_must_match(formal, monkeypatch):
    d = R.design()
    man, _ = R.inputs_manifest()
    job = next(j for j in R.job_list('chronos2_int_a', d) if j.get('condition') == 'D')
    monkeypatch.setattr(R, 'STATE', dict(job=job, manifest=man))
    meta, _ = R.load_world(job['world'])
    monkeypatch.setattr(R.P, 'STEPS', 96)
    with pytest.raises(RuntimeError):
        R.load_policy(job['world'], meta, job['policy'])


def test_changed_input_is_refused(formal, tmp_path, monkeypatch):
    copy = tmp_path / 'inputs'
    shutil.copytree(formal / 'world_02', copy / 'world_02')
    shutil.copyfile(formal / 'manifest.json', copy / 'manifest.json')
    monkeypatch.setattr(R, 'INPUTS', copy)
    monkeypatch.setattr(R, 'INPUTS_SHA', None)
    d = R.design()
    man, _ = R.inputs_manifest()
    job = next(j for j in R.job_list('chronos2_int_a', d) if j.get('condition') == 'A1' and j['world'] == 'world_02')
    monkeypatch.setattr(R, 'STATE', dict(job=job, manifest=man))
    monkeypatch.setattr(R.P, 'STEPS', job['steps'])
    meta, _ = R.load_world('world_02')
    R.load_policy('world_02', meta, job['policy'])
    target = copy / 'world_02' / 'A1' / job['policy'] / 'schedule.json'
    target.write_text(target.read_text() + ' ')
    with pytest.raises(RuntimeError):
        R.load_policy('world_02', meta, job['policy'])


def test_rehearsal_jobs_and_inputs(inputs, monkeypatch):
    monkeypatch.setattr(R, 'REHEARSAL', True)
    monkeypatch.setattr(R, 'REHEARSAL_INPUTS', inputs / 'rehearsal')
    monkeypatch.setattr(R, 'STATE', {})
    d = R.design()
    assert sorted(R.sessions()) == ['chronos2_int_rehearsal', 'timesfm25_int_rehearsal']
    jobs = R.job_list('timesfm25_int_rehearsal', d)
    assert [j['id'] for j in jobs] == ['gate_timesfm25', 'F_timesfm25_pilot_01', 'train_timesfm25_pilot_01_B_C', 'train_timesfm25_pilot_01_A9_C',
                                      'train_timesfm25_pilot_01_D_C', 'repeat_train_timesfm25_pilot_01_B_C']
    man, _ = R.inputs_manifest()
    for job in [j for j in jobs if j['kind'] == 'train']:
        monkeypatch.setattr(R, 'STATE', dict(job=job, manifest=man))
        monkeypatch.setattr(R.P, 'STEPS', job['steps'])
        meta, ctx = R.load_world('pilot_01')
        frag, batches = R.load_policy('pilot_01', meta, 'C')
        assert len(batches) == job['steps'] and ctx.shape == (192, 128)


def test_nonfinite_of_chronos_is_recognised():
    assert R.nonfinite_chronos(RuntimeError('Nonfinite native Chronos loss before backward'))
    assert R.nonfinite_chronos(RuntimeError('Nonfinite gradient before optimizer: x'))
    assert not R.nonfinite_chronos(RuntimeError('Consumed batch disagrees with schedule at 3: context_hash'))
    assert not R.nonfinite_chronos(TimeoutError('Nonfinite'))


def test_formal_inputs_equal_their_pin():
    if R.INPUTS_SHA is None:
        pytest.skip('not frozen')
    R.REHEARSAL, R.STATE = False, {}
    man, digest = R.inputs_manifest()
    assert digest == R.INPUTS_SHA and man['design_sha256'] == R.DESIGN_SHA and R.design()['status'].startswith('frozen')
    for rel, want in list(man['files'].items())[::37]:
        assert R.file_sha(R.INPUTS / rel) == want


def test_a_formal_job_needs_the_freeze(formal, tmp_path):
    if R.DESIGN_SHA is None and not R.P.TEST_MODE:
        with pytest.raises(RuntimeError):
            R.main(['--session', 'chronos2_int_a', '--job', 'F_chronos2_world_01', '--out', str(tmp_path / 'run')])
