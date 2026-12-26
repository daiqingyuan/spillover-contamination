"""Tests of the runner of the persistence study: job lists, loaders, and the two phases of a training job on the adapter path
with a small stand-in model on the CPU (the real families run only on the GPU; the Colab rehearsal covers them).
Run from the project root: python3 -m pytest -q scripts/test_run_persistence_wiki_v01.py"""
import json, shutil, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prepare_persistence_wiki_v01 as G
import run_persistence_wiki_v01 as R

torch = pytest.importorskip('torch')
import tpami_model_adapters_v01 as A  # noqa: E402


class FakeAdapter:
    """A small model with the interface of tpami_model_adapters_v01.Adapter and fixed initial weights."""
    def __init__(self, device='cpu', eval_batch=8):
        g = torch.Generator().manual_seed(1234)
        self.module = torch.nn.Sequential(torch.nn.Linear(128, 32), torch.nn.Tanh(), torch.nn.Linear(32, 16))
        with torch.no_grad():
            for p in self.module.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
        self.eval_batch = eval_batch

    def parameters(self):
        return self.module.parameters()

    def loss(self, ctx, lab):
        s = ctx.abs().mean(dim=1, keepdim=True) + 1.0
        return ((self.module(ctx / s) - lab / s) ** 2).mean()

    def predict_median(self, contexts):
        x = torch.tensor(np.asarray(contexts, dtype=np.float32))
        s = x.abs().mean(dim=1, keepdim=True) + 1.0
        with torch.no_grad():
            return (self.module(x / s) * s).numpy().astype(np.float32)

    def state_sha256(self):
        return A.state_sha256(self.module)


@pytest.fixture(scope='module')
def inputs(tmp_path_factory):
    base = tmp_path_factory.mktemp('persistence')
    G.main(['--out', str(base / 'inputs')])
    return base / 'inputs'


@pytest.fixture
def formal(inputs, monkeypatch):
    monkeypatch.setattr(R, 'INPUTS', inputs)
    monkeypatch.setattr(R, 'INPUTS_SHA', None)
    monkeypatch.setattr(R, 'REHEARSAL', False)
    monkeypatch.setattr(R, 'STATE', {})
    return inputs


@pytest.fixture
def cpu(formal, monkeypatch):
    monkeypatch.setattr(R.P, 'TEST_MODE', True)
    monkeypatch.setattr(R.P, 'DEVICE', 'cpu')
    monkeypatch.setattr(R.P, 'TEST_STEPS', 96)
    monkeypatch.setattr(R.P, 'TEST_BATCH', 8)
    monkeypatch.setattr(R.P, 'TEST_FORCE_NONFINITE_STEP', -1)
    monkeypatch.setattr(A, 'build', lambda name, device='cpu', eval_batch=8: FakeAdapter(device, eval_batch))
    monkeypatch.setattr(A, 'PINS', dict(A.PINS, timesfm25=dict(test='stand-in model')))
    monkeypatch.setattr(A, 'set_determinism', lambda: None)
    return formal


def test_sessions_and_job_lists(formal):
    d = R.design()
    s = R.sessions()
    assert sorted(s) == ['chronos2_per_a', 'chronos2_per_b', 'timesfm25_per_a']
    assert list(s['chronos2_per_a'][1]) + list(s['chronos2_per_b'][1]) == list(R.WORLDS) == list(s['timesfm25_per_a'][1])
    total = 0
    for name, (family, worlds) in s.items():
        jobs = R.job_list(name, d)
        kinds = Counter(j['kind'] for j in jobs)
        assert kinds['gate'] == (0 if family == 'chronos2' else 1) and kinds['base_eval'] == len(worlds) and kinds['train'] == 3 * len(worlds) + 1
        train = [j for j in jobs if j['kind'] == 'train' and 'repeat_of' not in j]
        total += len(train)
        assert [(j['world'], j['policy']) for j in train] == [(w, p) for w in worlds for p in R.POLICIES]
        assert all(j['lr'] == 1e-06 and j['steps_exposure'] == 96 and j['steps_background'] == 384 and j['keep'] == [128, 256] for j in train)
        assert jobs[-1]['repeat_of'] == train[0]['id']
    assert total == 96


def test_loaders(formal, monkeypatch):
    man, _ = R.inputs_manifest()
    monkeypatch.setattr(R.P, 'STEPS', 96)
    for world in ('world_01', 'world_16'):
        meta, ctx = R.load_world(world)
        assert ctx.shape == (192, 128)
        for pol in R.POLICIES:
            frag, batches = R.load_policy(world, meta, pol)
            assert frag.shape == (256, 144) and len(batches) == 96
        frag, batches = R.load_background(world, meta)
        assert frag.shape == (1024, 144) and len(batches) == 384
        assert np.bincount(np.concatenate(batches), minlength=1024).tolist() == [3] * 1024
    monkeypatch.setattr(R.P, 'STEPS', 384)
    meta, _ = R.load_world('world_01')
    with pytest.raises(RuntimeError):
        R.load_policy('world_01', meta, 'C')


def test_changed_input_is_refused(formal, tmp_path, monkeypatch):
    copy = tmp_path / 'inputs'
    shutil.copytree(formal / 'world_02', copy / 'world_02')
    shutil.copyfile(formal / 'manifest.json', copy / 'manifest.json')
    monkeypatch.setattr(R, 'INPUTS', copy)
    meta, _ = R.load_world('world_02')
    R.load_background('world_02', meta)
    target = copy / 'world_02' / 'P' / 'background' / 'schedule.json'
    target.write_text(target.read_text() + ' ')
    with pytest.raises(RuntimeError):
        R.load_background('world_02', meta)


def run_job(tmp_path, job_id, session='timesfm25_per_a'):
    R.main(['--session', session, '--job', job_id, '--out', str(tmp_path)])
    rec = json.loads((tmp_path / 'jobs' / job_id / 'result.json').read_text())
    preds = {}
    for k in R.CHECKPOINTS:
        f = tmp_path / 'jobs' / job_id / k / 'predictions.npz'
        if f.exists():
            with np.load(f) as z:
                preds[k] = z['median']
    return rec, preds


def test_two_phases_on_the_adapter_path(cpu, tmp_path):
    rec, preds = run_job(tmp_path, 'train_timesfm25_world_03_Z')
    assert rec['status'] == 'passed' and sorted(preds) == list(R.CHECKPOINTS)
    exp, bg, ck = rec['exposure'], rec['background'], rec['checkpoints']
    assert exp['steps_completed'] == 96 and bg['steps_completed'] == 384
    assert bg['initial_state_sha256'] == exp['final_state_sha256'] == ck['k000']['state_sha256']
    assert ck['k384']['state_sha256'] == bg['final_state_sha256'] and [ck[k]['state_sha256'] for k in ('k128', 'k256')] == [bg['kept_state_sha256'][s] for s in ('128', '256')]
    assert len({ck[k]['state_sha256'] for k in R.CHECKPOINTS}) == 4
    assert abs(exp['learning_rates'][0] - 1e-06) < 1e-18 and abs(bg['learning_rates'][0] - 1e-06) < 1e-18
    assert abs(bg['learning_rates'][128] - 1e-06 * (384 - 128) / 384) < 1e-18
    for k in R.CHECKPOINTS:
        assert preds[k].shape == (3, 64, 16) and np.isfinite(preds[k]).all()
    rec2, preds2 = run_job(tmp_path / 'again', 'train_timesfm25_world_03_Z')
    assert all(np.array_equal(preds[k], preds2[k]) for k in R.CHECKPOINTS)
    assert rec2['background']['final_state_sha256'] == bg['final_state_sha256']


def test_exposure_phase_equals_the_frozen_job(cpu, tmp_path, monkeypatch):
    rec, preds = run_job(tmp_path / 'p', 'train_timesfm25_world_05_C')
    job = dict(id='frozen', kind='train', family='timesfm25', world='world_05', policy='C', lr=1e-06)
    man, _ = R.inputs_manifest()
    monkeypatch.setattr(R, 'STATE', dict(job=job, manifest=man))
    monkeypatch.setattr(R.P, 'load_world', R.load_world)
    monkeypatch.setattr(R.P, 'load_policy', R.load_policy)
    monkeypatch.setattr(R.P, 'STEPS', 96)
    out = tmp_path / 'frozen'
    out.mkdir()
    report = {}
    R.P.run_adapter_job(job, out, report)
    with np.load(out / 'predictions.npz') as z:
        assert np.array_equal(z['median'], preds['k000'])
    assert report['final_state_sha256'] == rec['exposure']['final_state_sha256']


def test_background_differs_only_by_start(cpu, tmp_path):
    a, _ = run_job(tmp_path / 'c', 'train_timesfm25_world_07_C')
    b, _ = run_job(tmp_path / 'z', 'train_timesfm25_world_07_Z')
    assert a['background']['intended_batches'] == b['background']['intended_batches']
    assert a['exposure']['final_state_sha256'] != b['exposure']['final_state_sha256']


def test_nonfinite_in_the_background_keeps_earlier_checkpoints(cpu, tmp_path, monkeypatch):
    monkeypatch.setattr(R, 'BACKGROUND_FORCE_NONFINITE_STEP', 200)
    rec, preds = run_job(tmp_path, 'train_timesfm25_world_02_C')
    assert rec['status'] == 'nonfinite' and rec['nonfinite']['phase'] == 'background' and rec['nonfinite']['step'] == 200
    assert sorted(preds) == ['k000', 'k128'] and sorted(rec['checkpoints']) == ['k000', 'k128']


def test_nonfinite_in_the_exposure_ends_the_job(cpu, tmp_path, monkeypatch):
    monkeypatch.setattr(R.P, 'TEST_FORCE_NONFINITE_STEP', 10)
    rec, preds = run_job(tmp_path, 'train_timesfm25_world_02_Z')
    assert rec['status'] == 'nonfinite' and rec['nonfinite']['phase'] == 'exposure' and preds == {} and rec['checkpoints'] == {}


def test_chronos_has_no_cpu_path(cpu, tmp_path):
    with pytest.raises(RuntimeError):
        R.run_chronos_persistence(dict(id='x', kind='train', family='chronos2', world='world_01', policy='C', lr=1e-06), tmp_path, {})


def test_nonfinite_of_chronos_is_recognised():
    assert R.nonfinite_chronos(RuntimeError('Nonfinite native Chronos loss before backward'))
    assert not R.nonfinite_chronos(RuntimeError('Consumed batch disagrees with schedule at 3: context_hash'))


def test_a_formal_job_needs_the_freeze(formal, tmp_path, monkeypatch):
    monkeypatch.setattr(R.P, 'TEST_MODE', False)
    if R.DESIGN_SHA is None:
        with pytest.raises(RuntimeError):
            R.main(['--session', 'chronos2_per_a', '--job', 'F_chronos2_world_01', '--out', str(tmp_path / 'run')])


class _StopAtLedger(Exception):
    pass


def test_chronos_ledger_metadata_has_every_key_the_frozen_runtime_reads(tmp_path):
    """chronos_phase up to the audit ledger with stand-ins for the GPU objects: the metadata of the ledger holds every key that the
    frozen runtime reads from it (controlled_training_cuda_runtime.py), with the start state of the phase as the base state."""
    import re
    keys = set(re.findall(r"\['metadata'\]\['(\w+)'\]", (ROOT / 'scripts/controlled_training_cuda_runtime.py').read_text()))
    assert keys == {'base_initial_state_sha256'}
    seen = {}

    class Model:
        config = {}
        def to(self, **kw): return self
        def load_state_dict(self, sd): pass
        def state_dict(self): return {}
        def parameters(self): return []

    class RT:
        @staticmethod
        def expected_batches(frag, batches): return []
        @staticmethod
        def state_snapshot(model): return dict(sha256='start')
        @staticmethod
        def AuditLedger(path, intended, metadata, deadline_seconds):
            seen.update(metadata)
            raise _StopAtLedger

    env = (type('T', (), dict(float32='float32')), RT, None, None, lambda config: Model())
    frag = np.zeros((16, R.P.C_LEN + R.P.H_LEN), dtype=np.float32)
    with pytest.raises(_StopAtLedger):
        R.chronos_phase(env, Model(), 'start', frag, [list(range(8))], 1, 1e-6, 1, tmp_path, 'background', {128}, 'job', {})
    assert keys <= set(seen) and seen['base_initial_state_sha256'] == 'start' and seen['phase'] == 'background'
