"""Tests of the station-domain prediction runner and its rehearsal bundle (no released model, CPU).

Run: cd scripts && python3 -m pytest -q test_gradpred_domain_v01.py
The Chronos-2 branch of the runner is exercised with a small randomly initialised Chronos-2 (skipped without the chronos
package); the models of the other families are replaced by the toy adapter of test_gradpred_v01.py.
"""
from pathlib import Path
import copy, hashlib, inspect, json, sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_gradpred_domain_v01 as GD
import tpami_model_adapters_v01 as A
import test_gradpred_v01 as T

R, D, P = GD.R, GD.D, GD.P
ROOT = GD.ROOT
REHEARSAL = {dom: ROOT / f'data/domains_rehearsal_v01/{dom}_2020_worlds' for dom in D.DOMAINS}


@pytest.fixture
def test_mode(monkeypatch):
    monkeypatch.setattr(P, 'TEST_MODE', True)


def test_world_inputs_is_the_frozen_function_with_the_domain_loaders():
    assert inspect.getsource(R.world_inputs).replace('M.', 'D.') == inspect.getsource(GD.world_inputs)


def test_job_lists(test_mode):
    assert sorted(GD.sessions()) == sorted([f'{k}_{dom}' for dom in D.DOMAINS for k in ('fast3', 'check')] + [f'tirex_{dom}_{g}' for dom in D.DOMAINS for g in 'ab'])
    for dom in D.DOMAINS:
        fast = GD.job_list(f'fast3_{dom}', REHEARSAL[dom])
        worlds = [f'world_{i:02d}' for i in range(1, 17)]
        assert [j['id'] for j in fast[:5]] == ['gate_moirai2', 'gate_timesfm25'] + [f'emu_{f}_{dom}_world_01' for f in GD.FAST]
        assert [j['id'] for j in fast[5:]] == [f'emu_{f}_{dom}_{w}' for f in GD.FAST for w in worlds[1:]]
        assert all(j['mode'] == 'direct' and j['lr'] == R.design()['learning_rates'][j['family']] for j in fast if j['kind'] == 'emulate')
        a, b = GD.job_list(f'tirex_{dom}_a', REHEARSAL[dom]), GD.job_list(f'tirex_{dom}_b', REHEARSAL[dom])
        assert [j['id'] for j in a] == ['gate_tirex'] + [f'emu_tirex_{dom}_{w}' for w in worlds[:8]]
        assert [j['id'] for j in b] == ['gate_tirex'] + [f'emu_tirex_{dom}_{w}' for w in worlds[8:]]
        check = GD.job_list(f'check_{dom}', REHEARSAL[dom])
        assert [j['id'] for j in check] == ['gate_moirai2', 'gate_timesfm25', 'gate_tirex'] + [f'emu_{f}_{dom}_world_01' for f in GD.FAST + ('tirex',)]


def test_check_sessions_and_rehearsal_worlds_need_the_test_mode(monkeypatch):
    monkeypatch.setattr(P, 'TEST_MODE', False)
    with pytest.raises(RuntimeError, match='only in the pilot test mode'):
        GD.job_list('check_ghcn', REHEARSAL['ghcn'])
    with pytest.raises(RuntimeError, match='only in the pilot test mode'):
        GD.job_list('fast3_ghcn', REHEARSAL['ghcn'])
    with pytest.raises(RuntimeError, match='not frozen'):
        monkeypatch.setattr(D, 'DESIGN_SHA', None)            # the domain run design before its freeze
        monkeypatch.setattr(D, 'open_domain', lambda *a, **k: (None, dict(worlds=16)))
        monkeypatch.setattr(D, 'world_names', lambda man: ('world_01',))
        GD.main(['--session', 'fast3_ghcn', '--job', 'emu_moirai2_ghcn_world_01', '--out', '/nonexistent'])


def test_world_inputs_of_every_rehearsal_world(test_mode):
    for dom in D.DOMAINS:
        GD.job_list(f'fast3_{dom}', REHEARSAL[dom])
        for w in D.world_names(D.STATE['manifest']):
            W = GD.world_inputs(w)
            assert W['frag_c'].shape == (256, 144) and W['true_frag'].shape == (64, 144) and W['contexts'].shape == (192, 128)
            assert {k: int(v.sum()) for k, v in W['masks'].items()} == dict(Z=32, Z_complement=32, R=32, Q=16, L=8, S=4, T=2)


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
    d = copy.deepcopy(GD.design())
    toy = ToyAdapter(); toy.module.eval()
    d['predictor']['base_state_sha256']['moirai2'] = toy.state_sha256()
    monkeypatch.setattr(GD, 'design', lambda: d)
    return gpu


def test_emulation_job_on_a_rehearsal_world(stand_ins, tmp_path):
    args = ['--session', 'fast3_ghcn', '--out', str(tmp_path), '--worlds', str(REHEARSAL['ghcn'])]
    GD.main(args + ['--job', 'emu_moirai2_ghcn_world_01'])
    folder = tmp_path / 'jobs/emu_moirai2_ghcn_world_01'
    r = json.loads((folder / 'result.json').read_text())
    assert r['status'] == 'passed' and r['mode'] == 'direct' and r['test_mode'] is True and r['worlds_mode'] == 'rehearsal'
    assert r['gpu'] == 'NVIDIA A100-SXM4-80GB' and r['design_sha256'] == GD.DESIGN_SHA and r['wiki_design_sha256'] == R.DESIGN_SHA
    assert r['step0']['gated'] is False and r['step0']['loss_logged'] is None and r['additivity']['gated'] is False
    assert r['backward_calls']['single'] == 130 and r['backward_calls']['batch'] > 96 and r['shared_gradient_tensors'] == 0
    assert r['runner_sha256'] == hashlib.sha256(Path(GD.__file__).read_bytes()).hexdigest()
    assert r['intended_batches_sha256'] == GD.batch_digests('world_01')
    assert r['nonfinite_diagnostics_written_as_null'] == 0 and r['nonfinite_record_values_written_as_null'] == 0
    with np.load(folder / 'emulation.npz') as z:
        arrays = {k: z[k] for k in z.files}
    assert set(arrays) == {'F', 'C', *GD.TREATED} and all(v.shape == (3, 64, 16) and v.dtype == np.float32 for v in arrays.values())
    assert not np.array_equal(arrays['C'], arrays['F']) and not np.array_equal(arrays['Z'], arrays['C'])
    info = json.loads((folder / 'emulation_info.json').read_text())
    assert info['mode'] == 'direct' and len(info['control_steps']) == 96 and len(info['pair_info']) == 32
    stand_ins[0] = 'Tesla T4'                               # another GPU model is refused
    with pytest.raises(RuntimeError, match='runs on one of'):
        GD.main(args + ['--job', 'emu_moirai2_ghcn_world_02'])


def test_rehearsal_bundle_on_disk_is_the_one_the_builder_makes():
    import build_gradpred_domain_colab_rehearsal_v01 as BR
    dist = ROOT / BR.DIST
    recorded = json.loads((dist / BR.MANIFEST_NAME).read_text())['files']
    if any(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h for p, h in recorded.items()):
        pytest.skip('sources changed after the rehearsal bundle was built; the bundle on disk is the one that was run')
    payload, manifest, notebooks, note = BR.build()
    assert (dist / BR.ZIP_NAME).read_bytes() == payload
    assert json.loads((dist / BR.MANIFEST_NAME).read_text()) == manifest and (dist / BR.NOTE_NAME).read_text() == note
    for name, data in notebooks.items():
        assert (ROOT / BR.NOTEBOOK_DIR / name).read_bytes() == data
    assert set(manifest['rehearsal']['allowed_gpus']) == set(GD.ALLOWED_GPUS) and manifest['sessions'] == ['check_ghcn', 'check_usgs']


# ---------------------------------------------------------------- added after the review of 2026-11-11

def test_job_lists_with_fewer_worlds(test_mode, monkeypatch):
    for n, a, b in ((12, 8, 4), (9, 8, 1), (8, 8, None), (5, 5, None)):
        monkeypatch.setattr(D, 'open_domain', lambda domain, d=None, worlds_dir=None, n=n: (None, dict(worlds=n)))
        count = lambda session: sum(j['kind'] == 'emulate' for j in GD.job_list(session))
        assert count('fast3_usgs') == 3 * n and count('tirex_usgs_a') == a
        if b is None:
            with pytest.raises(RuntimeError, match='has no worlds'):
                GD.job_list('tirex_usgs_b')
        else:
            assert count('tirex_usgs_b') == b


def test_batch_digests_are_those_of_the_training_records(test_mode):
    GD.job_list('fast3_ghcn', REHEARSAL['ghcn'])
    meta, _ = D.load_world('world_01')
    got = GD.batch_digests('world_01')
    assert sorted(got) == sorted(('C',) + GD.TREATED) and len(set(got.values())) == 8      # every policy exposes another set of units
    for pol, value in got.items():
        record = json.loads(json.dumps(P.intended_batches(*D.load_policy('world_01', meta, pol))))    # as read back from a training record
        assert len(record) == 96 and set(record[0]) == {'step', 'fragment_ids', 'context_hash', 'target_hash'}
        assert value == hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == GD.digest(record)


def test_check_inputs_covers_the_worlds_of_the_session(test_mode):
    got = GD.check_inputs('tirex_usgs_b', REHEARSAL['usgs'])
    assert sorted(got) == [f'world_{i:02d}' for i in range(9, 17)]
    assert all(set(v) == {'evaluation_sha256', 'training_seed', 'exposed_units', 'intended_batches_sha256'} for v in got.values())
    assert got['world_09']['intended_batches_sha256'] == GD.batch_digests('world_09')
    assert got['world_09']['exposed_units'] == dict(Z=32, Z_complement=32, R=32, Q=16, L=8, S=4, T=2)


def test_finite_json_replaces_and_counts():
    n = [0]
    out = GD.finite_json(dict(a=[1.0, float('nan'), (np.float32('inf'), 'x')], b=dict(c=-float('inf'), d=2, e=None, f=True)), n)
    assert out == dict(a=[1.0, None, [None, 'x']], b=dict(c=None, d=2, e=None, f=True)) and n[0] == 3
    json.dumps(out, allow_nan=False)


def test_a_non_finite_diagnostic_is_written_as_null_and_a_non_finite_forecast_fails(stand_ins, tmp_path, monkeypatch):
    import gradpred_core_v01a as GA
    original = GA.emulate_world_direct
    spoil = dict(arrays=False)

    def changed(*a, **k):
        arrays, info = original(*a, **k)
        info['pair_info'][0]['cos_delta'] = float('nan')
        info['row_independence']['coupling'] = float('inf')
        if spoil['arrays']:
            arrays['Z'][0, 0, 0] = np.nan
        return arrays, info

    monkeypatch.setattr(GA, 'emulate_world_direct', changed)
    args = ['--session', 'fast3_ghcn', '--out', str(tmp_path), '--worlds', str(REHEARSAL['ghcn'])]
    GD.main(args + ['--job', 'emu_moirai2_ghcn_world_01'])
    folder = tmp_path / 'jobs/emu_moirai2_ghcn_world_01'
    r, info = json.loads((folder / 'result.json').read_text()), json.loads((folder / 'emulation_info.json').read_text())
    assert r['status'] == 'passed' and r['nonfinite_diagnostics_written_as_null'] == 2 and r['nonfinite_record_values_written_as_null'] == 0
    assert info['pair_info'][0]['cos_delta'] is None and info['row_independence']['coupling'] is None and r['row_independence']['coupling'] is None
    spoil['arrays'] = True
    with pytest.raises(RuntimeError, match='Emulation array malformed'):
        GD.main(args + ['--job', 'emu_moirai2_ghcn_world_02'])
    failed = json.loads((tmp_path / 'jobs/emu_moirai2_ghcn_world_02/result.json').read_text())
    assert failed['status'] == 'failed' and not (tmp_path / 'jobs/emu_moirai2_ghcn_world_02/emulation.npz').exists()


def test_gate_binds_the_gpu_of_the_session_outside_the_test_mode(monkeypatch):
    monkeypatch.setattr(P, 'TEST_MODE', False)
    monkeypatch.setattr(P, 'REQUIRED_GPU', P.REQUIRED_GPU)            # restored after the test
    seen, gpu = [], ['NVIDIA A100-SXM4-80GB']
    monkeypatch.setattr(P, 'run_adapter_job', lambda job, out, report: seen.append(P.REQUIRED_GPU))
    for name, value in (('is_available', lambda: True), ('device_count', lambda: 1), ('get_device_name', lambda i=0: gpu[0])):
        monkeypatch.setattr(torch.cuda, name, value)
    job = dict(id='gate_tirex', kind='gate', family='tirex')
    for name in GD.ALLOWED_GPUS:
        gpu[0], report = name, {}
        GD.run_gate(job, None, report)
        assert seen[-1] == name and report['gpu'] == name
    gpu[0] = 'NVIDIA L4'
    with pytest.raises(RuntimeError, match='runs on one of'):
        GD.run_gate(job, None, {})
    assert seen == list(GD.ALLOWED_GPUS)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    gpu[0] = GD.ALLOWED_GPUS[0]
    with pytest.raises(RuntimeError, match='Exactly one CUDA device'):
        GD.run_gate(job, None, {})


def test_a_changed_design_is_refused_once_pinned(monkeypatch):
    monkeypatch.setattr(GD, 'DESIGN_SHA', '0' * 64)
    with pytest.raises(RuntimeError, match='Frozen prediction design changed'):
        GD.design()
    monkeypatch.setattr(GD, 'DESIGN_SHA', hashlib.sha256(GD.DESIGN.read_bytes()).hexdigest())
    assert GD.design()['design_id'] == 'gradpred_domain_prediction_design_v01'


CHRONOS2_SMALL = dict(
    architectures=['Chronos2Model'],
    chronos_config=dict(context_length=8192, input_patch_size=16, input_patch_stride=16, max_output_patches=64, output_patch_size=16,
                        quantiles=[0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99],
                        time_encoding_scale=8192, use_arcsinh=True, use_reg_token=True),
    chronos_pipeline_class='Chronos2Pipeline', d_ff=128, d_kv=16, d_model=64, dense_act_fn='relu', dropout_rate=0.1, feed_forward_proj='relu',
    initializer_factor=0.05, is_gated_act=False, layer_norm_epsilon=1e-06, model_type='t5', num_heads=4, num_layers=2, pad_token_id=0,
    reg_token_id=1, rope_theta=10000.0, torch_dtype='float32', transformers_version='4.49.0', use_cache=True, vocab_size=2)


def test_emulation_job_of_the_chronos2_branch_with_a_small_random_model(stand_ins, tmp_path, monkeypatch):
    """The released Chronos-2 configuration with a smaller width and depth; random parameters. The branch of the runner
    (gradient adapter, required equivalence of the differentiable path, evaluation mode, base-state check) runs on CPU."""
    pytest.importorskip('chronos')
    import controlled_training_cuda_runtime as rt
    from chronos.chronos2.model import Chronos2Model
    tiny = tmp_path / 'tiny_chronos2'
    tiny.mkdir()
    (tiny / 'config.json').write_text(json.dumps(CHRONOS2_SMALL))
    torch.manual_seed(0)
    Chronos2Model(Chronos2Model.config_class.from_pretrained(str(tiny))).save_pretrained(str(tiny), safe_serialization=True)
    monkeypatch.setattr(P, 'chronos_snapshot', lambda: tiny)
    monkeypatch.setattr(rt, 'verify_source_pins', lambda: dict(note='stand-in'))
    init = R.Chronos2GradAdapter.__init__
    monkeypatch.setattr(R.Chronos2GradAdapter, '__init__', lambda self, snapshot, device='cuda:0', eval_batch=8: init(self, snapshot, 'cpu', eval_batch))
    d = GD.design()                                           # the copy of the stand_ins fixture
    d['predictor']['base_state_sha256']['chronos2'] = rt.state_snapshot(R.Chronos2GradAdapter(tiny).module)['sha256']
    stand_ins[0] = 'NVIDIA A100-SXM4-40GB'
    GD.main(['--session', 'fast3_usgs', '--out', str(tmp_path), '--worlds', str(REHEARSAL['usgs']), '--job', 'emu_chronos2_usgs_world_02'])
    folder = tmp_path / 'jobs/emu_chronos2_usgs_world_02'
    r = json.loads((folder / 'result.json').read_text())
    assert r['status'] == 'passed' and r['mode'] == 'direct' and r['gpu'] == 'NVIDIA A100-SXM4-40GB' and r['versions'] == dict(note='stand-in')
    assert r['training_mode'] is False and r['equivalence']['max_rel'] <= R.design()['emulation']['equivalence']['tolerance']
    assert r['initial_state_sha256'] == d['predictor']['base_state_sha256']['chronos2'] and r['shared_gradient_tensors'] == 0
    assert r['backward_calls']['single'] == 130 and len(r['intended_batches_sha256']) == 8
    with np.load(folder / 'emulation.npz') as z:
        assert set(z.files) == {'F', 'C', *GD.TREATED} and all(z[k].shape == (3, 64, 16) and np.isfinite(z[k]).all() for k in z.files)
