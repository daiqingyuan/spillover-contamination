"""Tests of the station-domain runner's job lists and loaders on the 2020 rehearsal worlds (no model).
Run from the project root: python3 -m pytest -q scripts/test_run_tpami_domain_v01.py"""
import hashlib, json, shutil, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_domain_v01 as M

REHEARSAL = {d: ROOT / f'data/domains_rehearsal_v01/{d}_2020_worlds' for d in M.DOMAINS}
PRESENT = [d for d, p in REHEARSAL.items() if (p / 'manifest.json').exists()]
pytestmark = pytest.mark.skipif(not PRESENT, reason='no rehearsal worlds present')
TEST_LRS = dict(chronos2=1e-06, timesfm25=3e-06, moirai2=1e-05, tirex=1e-06)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def design(monkeypatch):
    d = json.loads(M.DESIGN.read_text())
    d['learning_rates'] = dict(TEST_LRS)
    monkeypatch.setattr(M, 'design', lambda: d)
    monkeypatch.setattr(M.P, 'TEST_MODE', True)
    return d


@pytest.mark.parametrize('domain', PRESENT)
def test_session_job_lists(design, domain):
    man = json.loads((REHEARSAL[domain] / 'manifest.json').read_text())
    W, bridge_worlds = man['worlds'], {f'world_{i + 1:02d}' for i in man['bridge_worlds']}
    for g in M.GROUPS:
        worlds = M.group_worlds(man, g)
        for family in M.P.FAMILIES:
            s = f'{family}_{domain}_{g}'
            if not worlds:
                with pytest.raises(RuntimeError, match='no worlds'):
                    M.job_list(s, design, REHEARSAL[domain])
                continue
            jobs = M.job_list(s, design, REHEARSAL[domain])
            kinds = Counter(j['kind'] for j in jobs)
            gate = 0 if family == 'chronos2' else 1
            nb = len(bridge_worlds & set(worlds))
            assert kinds['gate'] == gate and kinds['base_eval'] == len(worlds)
            assert len(jobs) == gate + len(worlds) + 8 * len(worlds) + 3 * nb + 1
            assert {j['world'] for j in jobs if j.get('policy') in M.BRIDGE} == bridge_worlds & set(worlds)
            assert all(j['lr'] == TEST_LRS[family] and j['domain'] == domain for j in jobs if j['kind'] == 'train')
            first = jobs[gate + len(worlds)]
            assert jobs[-1]['repeat_of'] == first['id'] and first['policy'] == 'C' and first['world'] == worlds[0]
    assert W == len(M.world_names(man))


@pytest.mark.parametrize('domain', PRESENT)
def test_every_world_and_policy_loads_and_differs_only_in_probe_slots(design, domain):
    _, man = M.open_domain(domain, design, REHEARSAL[domain])
    for w in M.world_names(man):
        meta, ctx = M.load_world(w)
        assert ctx.shape == (192, 128) and ctx.dtype == np.float32
        frags = {}
        for pol in M.world_policies(M.world_meta(w)):
            frag, batches = M.load_policy(w, meta, pol)
            frags[pol] = frag
            assert Counter(i for b in batches for i in b) == Counter({i: 3 for i in range(256)})
        for pol, frag in frags.items():
            base = frags['C_sd'] if pol in ('Z_sd', 'Q_sd') else frags['C']
            diff = np.flatnonzero((frag != base).any(axis=1))
            assert diff.size == 0 or diff.min() >= 192


def test_formal_mode_needs_pins_and_refuses_changes(design, tmp_path, monkeypatch):
    domain = PRESENT[0]
    copy = tmp_path / 'worlds'
    shutil.copytree(REHEARSAL[domain], copy)
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    design['domains'][domain]['worlds'] = str(copy)            # absolute path: ROOT / abs == abs
    design['input_pins'][domain] = None                        # unpinned, as in the draft (after the freeze the design pins the formal worlds)
    with pytest.raises(RuntimeError, match='not pinned'):
        M.open_domain(domain, design)
    man = json.loads((copy / 'manifest.json').read_text())
    man['mode'] = 'formal'
    (copy / 'manifest.json').write_text(json.dumps(man))
    design['input_pins'][domain] = dict(manifest_sha256=sha(copy / 'manifest.json'),
                                         world_metadata_sha256={w: sha(copy / w / 'world_metadata.json') for w in M.world_names(man)})
    M.open_domain(domain, design)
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
        M.open_domain(domain, design)


def test_rehearsal_worlds_need_test_mode(design, monkeypatch):
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='test mode'):
        M.open_domain(PRESENT[0], design, REHEARSAL[PRESENT[0]])


def has_families():
    try:
        import torch, timesfm, tirex, uni2ts  # noqa: F401
        return True
    except Exception:
        return False


@pytest.mark.skipif(not has_families() or 'ghcn' not in PRESENT, reason='needs torch, the three new families and the GHCN rehearsal worlds')
@pytest.mark.parametrize('family,job', [('moirai2', 'F_moirai2_ghcn_world_01'), ('moirai2', 'train_moirai2_ghcn_world_01_Q_sd'),
                                        ('tirex', 'train_tirex_ghcn_world_12_T')])
def test_cpu_job_on_rehearsal_world(tmp_path, family, job):
    import os, subprocess
    session = f'{family}_ghcn_' + ('a' if int(job.split('world_')[1][:2]) <= 8 else 'b')
    env = dict(os.environ, TPAMI_PILOT_TEST='1', TPAMI_PILOT_DEVICE='cpu', TPAMI_PILOT_TEST_STEPS='2', TPAMI_PILOT_TEST_BATCH='4', HF_HUB_OFFLINE='1')
    cmd = [sys.executable, str(ROOT / 'scripts/run_tpami_domain_v01.py'), '--session', session, '--job', job, '--out', str(tmp_path),
           '--worlds', str(REHEARSAL['ghcn'])]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=1200)
    assert p.returncode == 0, p.stderr[-2000:]
    rec = json.loads((tmp_path / 'jobs' / job / 'result.json').read_text())
    assert rec['status'] == 'passed' and rec['worlds_mode'] == 'rehearsal' and rec['test_mode'] is True
    with np.load(tmp_path / 'jobs' / job / 'predictions.npz') as z:
        assert z['median'].shape == (3, 64, 16) and np.isfinite(z['median']).all()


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
    import types
    monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(cuda=FakeCuda(name, **kw)))


def keep_pilot_globals(monkeypatch):
    """main() sets these globals of the execution module; restored after the test."""
    for name in ('REQUIRED_GPU', 'load_world', 'load_policy'):
        monkeypatch.setattr(M.P, name, getattr(M.P, name))


@pytest.fixture
def pinned(design, tmp_path, monkeypatch):
    """A formal-marked copy of the rehearsal worlds pinned by the design, outside the test mode, with a design hash."""
    domain = PRESENT[0]
    copy = tmp_path / 'worlds'
    shutil.copytree(REHEARSAL[domain], copy)
    man = json.loads((copy / 'manifest.json').read_text())
    man['mode'] = 'formal'
    (copy / 'manifest.json').write_text(json.dumps(man))
    design['domains'][domain]['worlds'] = str(copy)
    design['input_pins'][domain] = dict(manifest_sha256=sha(copy / 'manifest.json'),
                                         world_metadata_sha256={w: sha(copy / w / 'world_metadata.json') for w in M.world_names(man)})
    monkeypatch.setattr(M.P, 'TEST_MODE', False)
    monkeypatch.setattr(M, 'DESIGN_SHA', 'ee' * 32)
    keep_pilot_globals(monkeypatch)
    return domain


def test_session_gpu_accepts_the_two_models_of_the_amendment_only(monkeypatch):
    am = json.loads((ROOT / 'protocol/tpami_domains_gpu_amendment_v01.json').read_text())
    assert len(M.ALLOWED_GPUS) == 2 and all(g in am['item']['amended_rule'] for g in M.ALLOWED_GPUS)
    assert M.P.REQUIRED_GPU == M.ALLOWED_GPUS[0]                       # the constant of the unchanged execution code
    for name in M.ALLOWED_GPUS:
        fake_torch(monkeypatch, name)
        assert M.session_gpu() == name
    for name in ('Tesla T4', 'NVIDIA L4', 'NVIDIA A100-SXM4-40GB ', 'NVIDIA H100 80GB HBM3', 'NVIDIA A100-PCIE-40GB'):
        fake_torch(monkeypatch, name)
        with pytest.raises(RuntimeError, match='one of'):
            M.session_gpu()
    for kw in (dict(count=2), dict(count=0), dict(available=False)):
        fake_torch(monkeypatch, M.ALLOWED_GPUS[0], **kw)
        with pytest.raises(RuntimeError, match='Exactly one CUDA device'):
            M.session_gpu()


@pytest.mark.parametrize('gpu', ['NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB'])
def test_every_job_kind_binds_the_execution_code_to_the_session_gpu(pinned, design, tmp_path, monkeypatch, gpu):
    domain = pinned
    fake_torch(monkeypatch, gpu)
    seen = []
    stub = lambda job, out, report: seen.append((job['family'], job['kind'], 'repeat_of' in job, M.P.REQUIRED_GPU))
    monkeypatch.setattr(M.P, 'run_adapter_job', stub)
    monkeypatch.setattr(M.P, 'run_chronos_job', stub)
    expected = []
    for family in ('moirai2', 'chronos2'):
        session = f'{family}_{domain}_a'
        jobs = M.job_list(session, design)
        kinds = [('gate', False)] * (family != 'chronos2') + [('base_eval', False), ('train', False), ('train', True)]
        for kind, repeat in kinds:
            job = next(j for j in jobs if j['kind'] == kind and ('repeat_of' in j) == repeat)
            M.main(['--session', session, '--job', job['id'], '--out', str(tmp_path / f'out_{len(expected)}')])
            rec = json.loads((tmp_path / f'out_{len(expected)}' / 'jobs' / job['id'] / 'result.json').read_text())
            assert rec['status'] == 'passed' and rec['worlds_mode'] == 'formal' and rec['design_sha256'] == 'ee' * 32
            expected.append((family, kind, repeat, gpu))
    assert seen == expected and len(seen) == 7


def test_another_gpu_fails_the_job_and_is_recorded(pinned, tmp_path, monkeypatch):
    domain = pinned
    fake_torch(monkeypatch, 'Tesla T4')
    called = []
    monkeypatch.setattr(M.P, 'run_adapter_job', lambda *a: called.append(1))
    with pytest.raises(RuntimeError, match='one of'):
        M.main(['--session', f'moirai2_{domain}_a', '--job', 'gate_moirai2', '--out', str(tmp_path / 'o')])
    rec = json.loads((tmp_path / 'o/jobs/gate_moirai2/result.json').read_text())
    assert not called and rec['status'] == 'failed' and 'Tesla T4' in rec['error_message']
    assert M.P.REQUIRED_GPU == 'NVIDIA A100-SXM4-40GB'                  # not set to a model outside the list


def test_the_test_mode_leaves_the_gpu_constant_alone(design, tmp_path, monkeypatch):
    domain = PRESENT[0]
    keep_pilot_globals(monkeypatch)

    def refuse():
        raise AssertionError('session_gpu is not called in the test mode')
    monkeypatch.setattr(M, 'session_gpu', refuse)
    seen = []
    monkeypatch.setattr(M.P, 'run_adapter_job', lambda job, out, report: seen.append(M.P.REQUIRED_GPU))
    M.main(['--session', f'moirai2_{domain}_a', '--job', 'gate_moirai2', '--out', str(tmp_path / 'o'), '--worlds', str(REHEARSAL[domain])])
    assert seen == ['NVIDIA A100-SXM4-40GB'] and M.P.REQUIRED_GPU == 'NVIDIA A100-SXM4-40GB'
