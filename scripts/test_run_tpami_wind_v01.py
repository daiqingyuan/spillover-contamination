"""Tests of the wind runner's job lists and loaders on the 2025 rehearsal worlds (no model).
Run from the project root: python3 -m pytest -q scripts/test_run_tpami_wind_v01.py"""
import hashlib, inspect, json, shutil, sys, types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_domain_v01 as S          # the station runner, from which the loaders are copied
import run_tpami_wind_v01 as M

REHEARSAL = ROOT / 'data/domains_rehearsal_v01/wind_2025/worlds'
pytestmark = pytest.mark.skipif(not (REHEARSAL / 'manifest.json').exists(), reason='no wind rehearsal worlds present')
TEST_LRS = dict(chronos2=1e-06, timesfm25=3e-06, moirai2=1e-05, tirex=1e-06)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def design(monkeypatch):
    d = json.loads(M.DESIGN.read_text())
    d['learning_rates'] = dict(TEST_LRS)
    monkeypatch.setattr(M, 'design', lambda: d)
    monkeypatch.setattr(M.P, 'TEST_MODE', True)
    return d


def formal_copy(tmp_path, design):
    """A formal-marked copy of the rehearsal worlds, pinned by the design."""
    copy = tmp_path / 'worlds'
    shutil.copytree(REHEARSAL, copy)
    man = json.loads((copy / 'manifest.json').read_text())
    man['mode'] = 'formal'
    (copy / 'manifest.json').write_text(json.dumps(man))
    design['domains']['wind']['worlds'] = str(copy)            # absolute path: ROOT / abs == abs
    design['input_pins']['wind'] = dict(manifest_sha256=sha(copy / 'manifest.json'),
                                         world_metadata_sha256={w: sha(copy / w / 'world_metadata.json') for w in M.world_names(man)})
    return copy, man


def test_design_and_sessions():
    d = json.loads(M.DESIGN.read_text())
    assert d['design_id'] == 'wind_runs_design_v01' and list(d['domains']) == ['wind'] == list(M.DOMAINS)
    assert d['policies']['every_world'] == list(M.POLICIES) and d['families'] == list(M.P.FAMILIES)
    assert sorted(M.sessions()) == sorted(f'{f}_wind_a' for f in M.P.FAMILIES) and len(M.sessions()) == 4
    assert all(g in d['gpu'] for g in M.ALLOWED_GPUS) and M.ALLOWED_GPUS == S.ALLOWED_GPUS
    wind = json.loads((ROOT / 'protocol/wind_design_v01.json').read_text())
    assert d['domains']['wind']['design_sha256'] == sha(ROOT / 'protocol/wind_design_v01.json') and M.LABEL in wind['non_blind_label']


def test_loaders_are_copies_of_the_station_runner():
    for name in ('learning_rate', 'world_names', 'world_meta', 'resolve', 'load_world', 'load_policy', 'session_gpu', 'now'):
        assert inspect.getsource(getattr(M, name)) == inspect.getsource(getattr(S, name)), name
    assert M.POLICIES == S.POLICIES and M.GROUP_SIZE == S.GROUP_SIZE and M.P is S.P


def test_session_job_lists(design):
    man = json.loads((REHEARSAL / 'manifest.json').read_text())
    worlds = M.group_worlds(man, 'a')
    assert worlds == M.world_names(man) == tuple(f'world_{i:02d}' for i in range(1, 9))
    with pytest.raises(RuntimeError, match='Unknown world group'):
        M.group_worlds(man, 'b')
    with pytest.raises(RuntimeError, match='Unknown session'):
        M.job_list('moirai2_wind_b', design, REHEARSAL)
    for family in M.P.FAMILIES:
        jobs = M.job_list(f'{family}_wind_a', design, REHEARSAL)
        kinds = Counter(j['kind'] for j in jobs)
        gate = 0 if family == 'chronos2' else 1
        assert kinds['gate'] == gate and kinds['base_eval'] == 8 and len(jobs) == gate + 8 + 8 * 8 + 1 == (73 if family == 'chronos2' else 74)
        assert {j['policy'] for j in jobs if j['kind'] == 'train'} == set(M.POLICIES)
        assert all(j['lr'] == TEST_LRS[family] and j['domain'] == 'wind' for j in jobs if j['kind'] == 'train')
        first = jobs[gate + 8]
        assert jobs[-1]['repeat_of'] == first['id'] == f'train_{family}_wind_world_01_C'
        order = [(j['world'], j['policy']) for j in jobs if j['kind'] == 'train' and 'repeat_of' not in j]
        assert order == [(w, p) for w in worlds for p in M.POLICIES]


def test_every_world_and_policy_loads_and_differs_only_in_probe_slots(design):
    _, man = M.open_domain('wind', design, REHEARSAL)
    assert M.STATE['manifest']['mode'] == 'rehearsal' and M.STATE['pins'] is None
    for w in M.world_names(man):
        meta, ctx = M.load_world(w)
        assert ctx.shape == (192, 128) and ctx.dtype == np.float32
        frags = {}
        for pol in M.world_policies(M.world_meta(w)):
            frag, batches = M.load_policy(w, meta, pol)
            frags[pol] = frag
            assert Counter(i for b in batches for i in b) == Counter({i: 3 for i in range(256)})
        for pol, frag in frags.items():
            diff = np.flatnonzero((frag != frags['C']).any(axis=1))
            assert diff.size == 0 or diff.min() >= 192


def test_formal_mode_needs_pins_and_refuses_changes(design, tmp_path, monkeypatch):
    copy, man = formal_copy(tmp_path, design)
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    pins = design['input_pins']['wind']
    design['input_pins']['wind'] = None                        # unpinned, as in the draft
    with pytest.raises(RuntimeError, match='not pinned'):
        M.open_domain('wind', design)
    design['input_pins']['wind'] = pins
    M.open_domain('wind', design)
    meta, _ = M.load_world('world_02')
    with np.load(copy / 'world_02/Q/train.npz') as z:
        f = z['fragments'].copy()
    f[200, 0] += 1
    np.savez(copy / 'world_02/Q/train.npz', fragments=f)
    with pytest.raises(RuntimeError, match='changed'):
        M.load_policy('world_02', meta, 'Q')
    m2 = json.loads((copy / 'world_03/world_metadata.json').read_text())
    m2['training_seed'] += 1
    (copy / 'world_03/world_metadata.json').write_text(json.dumps(m2))
    with pytest.raises(RuntimeError, match='metadata changed'):
        M.load_world('world_03')
    (copy / 'manifest.json').write_text((copy / 'manifest.json').read_text() + ' ')
    with pytest.raises(RuntimeError, match='manifest changed'):
        M.open_domain('wind', design)


def test_rehearsal_worlds_need_test_mode(design, monkeypatch):
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='test mode'):
        M.open_domain('wind', design, REHEARSAL)


@pytest.mark.parametrize('change,message', [(dict(layout='pairs_24'), 'layout pairs_32'), (dict(worlds=7), 'layout pairs_32'),
                                            (dict(non_blind_label='none'), 'label of the wind domain'), (dict(status='stopped'), 'not built')])
def test_manifest_must_be_the_wind_layout_with_its_label(design, tmp_path, change, message):
    copy = tmp_path / 'worlds'
    copy.mkdir()
    man = json.loads((REHEARSAL / 'manifest.json').read_text())
    man.update(change)
    (copy / 'manifest.json').write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match=message):
        M.open_domain('wind', design, copy)


def test_a_world_with_other_policies_is_refused(design, tmp_path):
    copy = tmp_path / 'worlds'
    shutil.copytree(REHEARSAL, copy)
    m = json.loads((copy / 'world_01/world_metadata.json').read_text())
    m['policies']['C_sd'] = m['policies']['C']
    (copy / 'world_01/world_metadata.json').write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match='World policies differ'):
        M.job_list('moirai2_wind_a', design, copy)


# ---------------------------------------------------------------- GPU rule (protocol/tpami_domains_gpu_amendment_v01.json)

class FakeCuda:
    def __init__(self, name, count=1, available=True):
        self.name, self.count, self.available = name, count, available

    def is_available(self):
        return self.available

    def device_count(self):
        return self.count

    def get_device_name(self, index):
        return self.name


def fake_torch(monkeypatch, name, **kw):
    monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(cuda=FakeCuda(name, **kw)))


def keep_pilot_globals(monkeypatch):
    """main() sets these globals of the execution module; restored after the test."""
    for name in ('REQUIRED_GPU', 'load_world', 'load_policy'):
        monkeypatch.setattr(M.P, name, getattr(M.P, name))


@pytest.fixture
def pinned(design, tmp_path, monkeypatch):
    formal_copy(tmp_path, design)
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    monkeypatch.setattr(M, 'DESIGN_SHA', 'ee' * 32)
    keep_pilot_globals(monkeypatch)


@pytest.mark.parametrize('gpu', ['NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB'])
def test_every_job_kind_binds_the_execution_code_to_the_session_gpu(pinned, design, tmp_path, monkeypatch, gpu):
    am = json.loads((ROOT / 'protocol/tpami_domains_gpu_amendment_v01.json').read_text())
    assert 'wind' in am['applies_to'] and all(g in am['item']['amended_rule'] for g in M.ALLOWED_GPUS)
    fake_torch(monkeypatch, gpu)
    seen = []
    stub = lambda job, out, report: seen.append((job['family'], job['kind'], 'repeat_of' in job, M.P.REQUIRED_GPU))
    monkeypatch.setattr(M.P, 'run_adapter_job', stub)
    monkeypatch.setattr(M.P, 'run_chronos_job', stub)
    expected = []
    for family in ('tirex', 'chronos2'):
        session = f'{family}_wind_a'
        jobs = M.job_list(session, design)
        kinds = [('gate', False)] * (family != 'chronos2') + [('base_eval', False), ('train', False), ('train', True)]
        for kind, repeat in kinds:
            job = next(j for j in jobs if j['kind'] == kind and ('repeat_of' in j) == repeat)
            M.main(['--session', session, '--job', job['id'], '--out', str(tmp_path / f'out_{len(expected)}')])
            rec = json.loads((tmp_path / f'out_{len(expected)}' / 'jobs' / job['id'] / 'result.json').read_text())
            assert rec['status'] == 'passed' and rec['worlds_mode'] == 'formal' and rec['design_sha256'] == 'ee' * 32
            assert rec['worlds_manifest_sha256'] == design['input_pins']['wind']['manifest_sha256'] and rec['runner_sha256'] == sha(M.__file__)
            expected.append((family, kind, repeat, gpu))
    assert seen == expected and len(seen) == 7


def test_another_gpu_fails_the_job_and_is_recorded(pinned, tmp_path, monkeypatch):
    fake_torch(monkeypatch, 'Tesla T4')
    called = []
    monkeypatch.setattr(M.P, 'run_adapter_job', lambda *a: called.append(1))
    with pytest.raises(RuntimeError, match='one of'):
        M.main(['--session', 'moirai2_wind_a', '--job', 'gate_moirai2', '--out', str(tmp_path / 'o')])
    rec = json.loads((tmp_path / 'o/jobs/gate_moirai2/result.json').read_text())
    assert not called and rec['status'] == 'failed' and 'Tesla T4' in rec['error_message']
    assert M.P.REQUIRED_GPU == 'NVIDIA A100-SXM4-40GB'


def test_the_test_mode_leaves_the_gpu_constant_alone(design, tmp_path, monkeypatch):
    keep_pilot_globals(monkeypatch)

    def refuse():
        raise AssertionError('session_gpu is not called in the test mode')
    monkeypatch.setattr(M, 'session_gpu', refuse)
    seen = []
    monkeypatch.setattr(M.P, 'run_adapter_job', lambda job, out, report: seen.append(M.P.REQUIRED_GPU))
    M.main(['--session', 'moirai2_wind_a', '--job', 'gate_moirai2', '--out', str(tmp_path / 'o'), '--worlds', str(REHEARSAL)])
    assert seen == ['NVIDIA A100-SXM4-40GB'] and M.P.REQUIRED_GPU == 'NVIDIA A100-SXM4-40GB'


def test_real_jobs_need_the_frozen_design(design, tmp_path, monkeypatch):
    formal_copy(tmp_path, design)
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    assert M.DESIGN_SHA is None or isinstance(M.DESIGN_SHA, str)
    monkeypatch.setattr(M, 'DESIGN_SHA', None)
    with pytest.raises(RuntimeError, match='not frozen'):
        M.main(['--session', 'moirai2_wind_a', '--job', 'gate_moirai2', '--out', str(tmp_path / 'o')])


def has_families():
    try:
        import torch, timesfm, tirex, uni2ts  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not has_families(), reason='needs torch and the three new families')
@pytest.mark.parametrize('family,job', [('moirai2', 'F_moirai2_wind_world_01'), ('tirex', 'train_tirex_wind_world_08_T')])
def test_cpu_job_on_rehearsal_world(tmp_path, family, job):
    import os, subprocess
    env = dict(os.environ, TPAMI_PILOT_TEST='1', TPAMI_PILOT_DEVICE='cpu', TPAMI_PILOT_TEST_STEPS='2', TPAMI_PILOT_TEST_BATCH='4', HF_HUB_OFFLINE='1')
    cmd = [sys.executable, str(ROOT / 'scripts/run_tpami_wind_v01.py'), '--session', f'{family}_wind_a', '--job', job, '--out', str(tmp_path),
           '--worlds', str(REHEARSAL)]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=1200)
    assert p.returncode == 0, p.stderr[-2000:]
    rec = json.loads((tmp_path / 'jobs' / job / 'result.json').read_text())
    assert rec['status'] == 'passed' and rec['worlds_mode'] == 'rehearsal' and rec['test_mode'] is True
    with np.load(tmp_path / 'jobs' / job / 'predictions.npz') as z:
        assert z['median'].shape == (3, 64, 16) and np.isfinite(z['median']).all()
