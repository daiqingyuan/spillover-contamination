"""Tests of the wind prediction runner scripts/run_gradpred_wind_v01.py (no released model, CPU).

Run: cd scripts && python3 -m pytest -q test_gradpred_wind_v01.py
The runner calls the frozen station emulation code with the wind loaders; the tests check the sessions and job lists on
the 2025 wind rehearsal worlds, the input checks, one whole emulation job with the toy adapter of test_gradpred_v01.py,
the records, and that the frozen module is as it was after every call.
"""
from pathlib import Path
import copy, hashlib, json, re, sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_gradpred_wind_v01 as GW
import run_tpami_domain_v01 as S
import tpami_model_adapters_v01 as A
import test_gradpred_v01 as T

G, W, P = GW.G, GW.W, GW.P
R = G.R
ROOT = GW.ROOT
REHEARSAL = ROOT / 'data/domains_rehearsal_v01/wind_2025/worlds'
pytestmark = pytest.mark.skipif(not (REHEARSAL / 'manifest.json').exists(), reason='no wind rehearsal worlds present')
WORLDS = [f'world_{i:02d}' for i in range(1, 9)]
ORIGINAL = (G.D, G.run_gate, G.run_emulation)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def frozen_module_is_as_it_was():
    yield
    assert (G.D, G.run_gate, G.run_emulation) == ORIGINAL and G.D is S


@pytest.fixture
def test_mode(monkeypatch):
    monkeypatch.setattr(P, 'TEST_MODE', True)


def test_the_block_swaps_the_loaders_and_restores_them():
    assert G.D is S
    with GW.wind_loaders() as g:
        assert g is G and G.D is W and G.run_gate is not ORIGINAL[1] and G.run_emulation is not ORIGINAL[2]
        assert sorted(G.sessions()) == ['check_wind', 'fast3_wind', 'tirex_wind_a']
    assert (G.D, G.run_gate, G.run_emulation) == ORIGINAL
    with pytest.raises(KeyError):
        with GW.wind_loaders():
            raise KeyError('inside')
    assert (G.D, G.run_gate, G.run_emulation) == ORIGINAL
    assert sorted(G.sessions()) == sorted([f'{k}_{d}' for d in S.DOMAINS for k in ('fast3', 'check')] + [f'tirex_{d}_{g}' for d in S.DOMAINS for g in 'ab'])
    assert all(hasattr(W, name) for name in GW.INTERFACE)
    used = set(re.findall(r'\bD\.(\w+)', Path(G.__file__).read_text()))      # every name the frozen code takes from its module D
    assert used == set(GW.INTERFACE) | {'__file__'}, used ^ set(GW.INTERFACE)


def test_job_lists(test_mode):
    assert sorted(GW.sessions()) == ['check_wind', 'fast3_wind', 'tirex_wind_a']
    fast = GW.job_list('fast3_wind', REHEARSAL)
    assert [j['id'] for j in fast[:5]] == ['gate_moirai2', 'gate_timesfm25'] + [f'emu_{f}_wind_world_01' for f in G.FAST]
    assert [j['id'] for j in fast[5:]] == [f'emu_{f}_wind_{w}' for f in G.FAST for w in WORLDS[1:]] and len(fast) == 26
    assert all(j['mode'] == 'direct' and j['domain'] == 'wind' and j['lr'] == R.design()['learning_rates'][j['family']] for j in fast if j['kind'] == 'emulate')
    assert [j['id'] for j in GW.job_list('tirex_wind_a', REHEARSAL)] == ['gate_tirex'] + [f'emu_tirex_wind_{w}' for w in WORLDS]
    check = GW.job_list('check_wind', REHEARSAL)
    assert [j['id'] for j in check] == ['gate_moirai2', 'gate_timesfm25', 'gate_tirex'] + [f'emu_{f}_wind_world_01' for f in G.FAST + ('tirex',)]
    design = json.loads(W.DESIGN.read_text())['predictions_before_training']
    assert 'fast3_wind' in design['emulation'] and 'tirex_wind_a' in design['emulation'] and 'scripts/run_gradpred_wind_v01.py' in design['emulation']
    for other in ('fast3_ghcn', 'tirex_usgs_a', 'tirex_wind_b', 'fast3'):
        with pytest.raises(RuntimeError, match='Unknown session'):
            GW.job_list(other, REHEARSAL)


def test_check_sessions_and_rehearsal_worlds_need_the_test_mode(monkeypatch):
    monkeypatch.setattr(P, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='only in the pilot test mode'):
        GW.job_list('check_wind', REHEARSAL)
    with pytest.raises(RuntimeError, match='only in the pilot test mode'):
        GW.job_list('fast3_wind', REHEARSAL)
    monkeypatch.setattr(W, 'DESIGN_SHA', None)                # the wind run design before its freeze
    monkeypatch.setattr(W, 'open_domain', lambda *a, **k: (None, dict(worlds=8)))
    with pytest.raises(RuntimeError, match='not frozen'):
        GW.main(['--session', 'fast3_wind', '--job', 'emu_moirai2_wind_world_01', '--out', '/nonexistent'])


def test_world_inputs_and_input_checks_of_every_rehearsal_world(test_mode):
    got = GW.check_inputs('fast3_wind', REHEARSAL)
    assert sorted(got) == WORLDS == sorted(GW.check_inputs('tirex_wind_a', REHEARSAL))
    assert all(set(v) == {'evaluation_sha256', 'training_seed', 'exposed_units', 'intended_batches_sha256'} for v in got.values())
    assert all(v['exposed_units'] == dict(Z=32, Z_complement=32, R=32, Q=16, L=8, S=4, T=2) for v in got.values())
    with GW.wind_loaders():
        G.job_list('fast3_wind', REHEARSAL)
        for w in WORLDS:
            X = G.world_inputs(w)
            assert X['frag_c'].shape == (256, 144) and X['true_frag'].shape == (64, 144) and X['contexts'].shape == (192, 128)
            assert got[w]['intended_batches_sha256'] == G.batch_digests(w) and len(set(got[w]['intended_batches_sha256'].values())) == 8
        meta, _ = W.load_world('world_01')                    # the digests are those of the training records
        for pol, value in got['world_01']['intended_batches_sha256'].items():
            record = json.loads(json.dumps(P.intended_batches(*W.load_policy('world_01', meta, pol))))
            assert len(record) == 96 and value == hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class ToyAdapter(T.Toy):
    def __init__(self):
        super().__init__(1.0, torch.float32)
        self.device, self.eval_batch = torch.device('cpu'), 8

    def _path_median(self, ctx):
        q, mu, sd = self._quantiles(ctx)
        return q[:, T.LEVELS.index(0.5), :] * sd + mu

    def state_sha256(self):
        return A.state_sha256(self.module)


@pytest.fixture
def stand_ins(test_mode, monkeypatch):
    gpu = ['NVIDIA A100-SXM4-80GB']
    for name, value in (('is_available', lambda: True), ('device_count', lambda: 1), ('get_device_name', lambda i=0: gpu[0]),
                        ('manual_seed_all', lambda s: None), ('reset_peak_memory_stats', lambda i=0: None), ('synchronize', lambda *a: None),
                        ('max_memory_allocated', lambda i=0: 123)):
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(P, 'environment', lambda t: dict(gpu=gpu[0], python='x'))
    monkeypatch.setattr(A, 'build', lambda name, device='cpu', eval_batch=8: ToyAdapter())
    d = copy.deepcopy(G.design())
    toy = ToyAdapter(); toy.module.eval()
    d['predictor']['base_state_sha256']['moirai2'] = toy.state_sha256()
    monkeypatch.setattr(G, 'design', lambda: d)
    return gpu


def test_emulation_job_on_a_rehearsal_world(stand_ins, tmp_path):
    args = ['--session', 'fast3_wind', '--out', str(tmp_path), '--worlds', str(REHEARSAL)]
    GW.main(args + ['--job', 'emu_moirai2_wind_world_01'])
    folder = tmp_path / 'jobs/emu_moirai2_wind_world_01'
    r = json.loads((folder / 'result.json').read_text())
    assert r['status'] == 'passed' and r['mode'] == 'direct' and r['test_mode'] is True and r['worlds_mode'] == 'rehearsal'
    assert r['job'] == dict(id='emu_moirai2_wind_world_01', kind='emulate', family='moirai2', domain='wind', world='world_01', lr=1e-05, mode='direct')
    assert r['gpu'] == 'NVIDIA A100-SXM4-80GB' and r['design_sha256'] == G.DESIGN_SHA and r['wiki_design_sha256'] == R.DESIGN_SHA
    assert r['runner_sha256'] == sha(G.__file__) and r['domain_runner_sha256'] == sha(W.__file__) and r['domain_run_design_sha256'] == W.DESIGN_SHA
    assert r['wind_emulation_runner_sha256'] == sha(GW.__file__) and r['label'] == 'non-blind supplementary domain'
    assert r['worlds_manifest_sha256'] == sha(REHEARSAL / 'manifest.json')
    assert r['step0']['gated'] is False and r['backward_calls']['single'] == 130 and r['shared_gradient_tensors'] == 0
    assert r['nonfinite_diagnostics_written_as_null'] == 0 and r['nonfinite_record_values_written_as_null'] == 0
    with GW.wind_loaders():
        G.job_list('fast3_wind', REHEARSAL)
        assert r['intended_batches_sha256'] == G.batch_digests('world_01')
    with np.load(folder / 'emulation.npz') as z:
        arrays = {k: z[k] for k in z.files}
    assert set(arrays) == {'F', 'C', *G.TREATED} and all(v.shape == (3, 64, 16) and v.dtype == np.float32 for v in arrays.values())
    assert not np.array_equal(arrays['C'], arrays['F']) and not np.array_equal(arrays['Z'], arrays['C'])
    info = json.loads((folder / 'emulation_info.json').read_text())
    assert info['mode'] == 'direct' and len(info['control_steps']) == 96 and len(info['pair_info']) == 32
    stand_ins[0] = 'Tesla T4'                               # another GPU model is refused, and the record is stamped all the same
    with pytest.raises(RuntimeError, match='runs on one of'):
        GW.main(args + ['--job', 'emu_moirai2_wind_world_02'])
    failed = json.loads((tmp_path / 'jobs/emu_moirai2_wind_world_02/result.json').read_text())
    assert failed['status'] == 'failed' and failed['label'] == 'non-blind supplementary domain' and 'wind_emulation_runner_sha256' in failed


def test_gate_job_binds_the_gpu_and_is_stamped(monkeypatch, tmp_path):
    """Outside the test mode: a formal-marked, pinned copy of the rehearsal worlds and both designs marked frozen."""
    import shutil
    monkeypatch.setattr(P, 'TEST_MODE', False)
    monkeypatch.setattr(P, 'REQUIRED_GPU', P.REQUIRED_GPU)            # restored after the test
    worlds = tmp_path / 'worlds'
    shutil.copytree(REHEARSAL, worlds)
    man = json.loads((worlds / 'manifest.json').read_text())
    man['mode'] = 'formal'
    (worlds / 'manifest.json').write_text(json.dumps(man))
    d = json.loads(W.DESIGN.read_text())
    d['domains']['wind']['worlds'] = str(worlds)
    d['input_pins']['wind'] = dict(manifest_sha256=sha(worlds / 'manifest.json'),
                                   world_metadata_sha256={w: sha(worlds / w / 'world_metadata.json') for w in WORLDS})
    monkeypatch.setattr(W, 'design', lambda: d)
    monkeypatch.setattr(W, 'DESIGN_SHA', 'ee' * 32)
    seen, gpu = [], ['NVIDIA A100-SXM4-80GB']
    monkeypatch.setattr(P, 'run_adapter_job', lambda job, out, report: seen.append(P.REQUIRED_GPU))
    for name, value in (('is_available', lambda: True), ('device_count', lambda: 1), ('get_device_name', lambda i=0: gpu[0])):
        monkeypatch.setattr(torch.cuda, name, value)
    GW.main(['--session', 'tirex_wind_a', '--job', 'gate_tirex', '--out', str(tmp_path / 'a')])
    r = json.loads((tmp_path / 'a/jobs/gate_tirex/result.json').read_text())
    assert seen == ['NVIDIA A100-SXM4-80GB'] and r['status'] == 'passed' and r['gpu'] == 'NVIDIA A100-SXM4-80GB' and r['test_mode'] is False
    assert r['worlds_mode'] == 'formal' and r['domain_run_design_sha256'] == 'ee' * 32 and r['label'] == 'non-blind supplementary domain'
    assert r['wind_emulation_runner_sha256'] == sha(GW.__file__) and r['worlds_manifest_sha256'] == d['input_pins']['wind']['manifest_sha256']
    got = GW.check_inputs('tirex_wind_a')                   # the input checks of the pinned formal worlds
    assert sorted(got) == WORLDS
    gpu[0] = 'NVIDIA L4'
    with pytest.raises(RuntimeError, match='runs on one of'):
        GW.main(['--session', 'tirex_wind_a', '--job', 'gate_tirex', '--out', str(tmp_path / 'b')])
    (worlds / 'world_05/Q/schedule.json').write_text((worlds / 'world_05/Q/schedule.json').read_text() + ' ')
    with pytest.raises(RuntimeError, match='changed'):
        GW.check_inputs('tirex_wind_a')
