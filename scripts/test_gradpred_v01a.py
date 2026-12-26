"""Tests of amendment A (scripts/gradpred_core_v01a.py, scripts/run_gradpred_wiki_v01a.py, scripts/analyze_gradpred_wiki_v01a.py).

Core: on a network whose loss is a mean of independent per-series terms, direct and composed emulation must give the
same forecasts; on a network whose loss couples the series of a batch, the composition of the frozen core is wrong,
the recorded diagnostics show it, and the direct emulation still converges to real training.
Analysis: synthetic exports of the three sessions (fast3 as frozen, tirex_a1 and tirex_a2 in the amended layout) built
from the trained main-grid forecasts must reproduce every measured cell; a composition above the frozen tolerance is
accepted for an amended job; records of another amendment or layout are refused.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import io, json, sys, tarfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import gradpred_core_v01 as G
import gradpred_core_v01a as GA
import run_gradpred_wiki_v01a as RA
import test_gradpred_v01 as T

torch = T.torch
UNITS, H, FIRST, C = T.UNITS, T.H, T.FIRST, T.C


def run_both(adapter_factory, lr, world, masks, **kw):
    composed = G.emulate_world(adapter_factory(), lr, world['frag_c'], world['batches'], world['true_frag'], masks, world['contexts'])
    direct = GA.emulate_world_direct(adapter_factory(), lr, world['frag_c'], world['batches'], world['true_frag'], masks, world['contexts'], **kw)
    return composed, direct


@pytest.mark.parametrize('loss_scale', [1.0, 40.0])
def test_direct_equals_composed_when_the_loss_is_additive(loss_scale):
    world, masks = T.toy_world(), T.toy_masks()
    (a0, i0), (a1, i1) = run_both(lambda: T.base_model(loss_scale), 2e-6, world, masks)
    assert set(a0) == set(a1) and all(np.array_equal(a0[k], a1[k]) for k in a0)
    assert i1['mode'] == 'direct' and not i1['delta_cache'] and i1['composition']['gated'] is False
    assert i1['composition']['relative_gradient_difference'] < 1e-12 and i1['row_independence']['shape_effect'] < 1e-12 and i1['row_independence']['coupling'] < 1e-12
    names = ['C'] + list(masks)
    patterns = sum(len({tuple(i for i in (f - FIRST for f in ids if f >= FIRST) if z != 'C' and masks[z][i]) for z in names}) for ids in world['batches'])
    assert i1['backward_calls'] == dict(batch=patterns, single=2 * UNITS + 2 * len(i1['composition']['units']))
    for a, b in zip(i0['control_steps'], i1['control_steps']):
        assert a['loss'] == b['loss'] and a['clip'] == pytest.approx(b['clip'], rel=1e-12)
    for z in names:
        assert i0['policies'][z]['displacement_norm'] == pytest.approx(i1['policies'][z]['displacement_norm'], rel=1e-9)
        assert len(i1['policies'][z]['steps']) == 96 and all('loss' in s for s in i1['policies'][z]['steps'])
    one = sum(p.numel() for p in T.base_model(loss_scale).parameters()) * 8
    a2, i2 = GA.emulate_world_direct(T.base_model(loss_scale), 2e-6, world['frag_c'], world['batches'], world['true_frag'], masks, world['contexts'],
                                     state_bytes=6 * one)
    assert len(i2['replay_passes']) == 3 and all(np.array_equal(a1[k], a2[k]) for k in a1)


class Coupled(T.Toy):
    """The toy with a term that depends on the batch as a whole: the squared batch mean of the median forecast."""
    def loss(self, ctx, lab):
        q, mu, sd = self._quantiles(ctx)
        y = ((lab.to(self.dtype) - mu) / sd).unsqueeze(1)
        lv = torch.tensor(T.LEVELS, dtype=self.dtype)[None, :, None]
        pin = torch.maximum(lv * (y - q), (lv - 1) * (y - q)).mean()
        return self.loss_scale * (pin + 3.0 * (q[:, T.LEVELS.index(0.5), :].mean(dim=0) ** 2).mean())


def coupled_model():
    adapter, base = Coupled(1.0), T.base_model(1.0)
    with torch.no_grad():
        for p, q in zip(adapter.parameters(), base.parameters()):
            p.copy_(q)
    return adapter


def test_direct_follows_training_when_the_series_of_a_batch_interact():
    import tpami_model_adapters_v01 as A
    world, masks = T.toy_world(3), dict(Z=T.toy_masks()['Z'])
    lr = 2e-7
    (a0, i0), (a1, i1) = run_both(coupled_model, lr, world, masks)
    assert i1['row_independence']['coupling'] > 1e-4 and i1['composition']['relative_gradient_difference'] > 1e-3
    forecasts = {}
    for name, mask in (('C', np.zeros(UNITS, dtype=np.int8)), ('Z', masks['Z'])):
        frag = world['frag_c'].copy()
        for i in np.flatnonzero(mask):
            frag[FIRST + i] = world['true_frag'][i]
        ft, adapter = torch.tensor(frag), coupled_model()
        A.train_steps(adapter, [(ft[ids, :C], ft[ids, C:]) for ids in world['batches']], lr, 96)
        forecasts[name] = adapter.predict_median(world['contexts']).astype(np.float64).reshape(3, UNITS, H)
    actual = forecasts['Z'] - forecasts['C']
    error = lambda arrays: T.rel(arrays['Z'].astype(np.float64) - arrays['C'], actual)
    assert error(a1) < 0.02 and error(a0) > 3 * error(a1)


class TwoBiases(T.Toy):
    """The toy with two bias vectors that are added to each other before use: autograd returns one gradient tensor
    for both, the case in which in-place arithmetic on a gradient list is applied twice."""
    def __init__(self, loss_scale=1.0, dtype=torch.float64):
        super().__init__(loss_scale, dtype)
        for name in ('b1', 'b2'):
            self.module.register_parameter(name, torch.nn.Parameter(torch.zeros(len(T.LEVELS) * H, dtype=dtype)))

    def _quantiles(self, ctx):
        ctx = ctx.to(self.dtype)
        mu, sd = ctx.mean(1, keepdim=True), ctx.std(1, keepdim=True) + 1e-6
        out = self.module((ctx - mu) / sd) + (self.module.b1 + self.module.b2)
        return out.view(ctx.shape[0], len(T.LEVELS), H), mu, sd


def two_bias_model():
    adapter, base = TwoBiases(1.0), T.base_model(1.0)
    with torch.no_grad():
        for name, q in base.module.named_parameters():      # b1 and b2 stay at zero
            adapter.module.get_parameter(name).copy_(q)
    return adapter


def test_shared_gradient_tensors_do_not_disturb_the_direct_emulation():
    import tpami_model_adapters_v01 as A
    world, masks = T.toy_world(4), dict(Z=T.toy_masks()['Z'])
    lr = 2e-7
    (a0, i0), (a1, i1) = run_both(two_bias_model, lr, world, masks)
    assert i1['shared_gradient_tensors'] == 1
    assert i1['composition']['relative_gradient_difference'] < 1e-12 and i1['composition']['relative_loss_difference'] < 1e-12   # formed out of place
    assert i0['additivity']['relative_gradient_difference'] > 1e-2      # the frozen core's in-place arithmetic counts the shared tensor twice
    forecasts = {}
    for name, mask in (('C', np.zeros(UNITS, dtype=np.int8)), ('Z', masks['Z'])):
        frag = world['frag_c'].copy()
        for i in np.flatnonzero(mask):
            frag[FIRST + i] = world['true_frag'][i]
        ft, adapter = torch.tensor(frag), two_bias_model()
        A.train_steps(adapter, [(ft[ids, :C], ft[ids, C:]) for ids in world['batches']], lr, 96)
        forecasts[name] = adapter.predict_median(world['contexts']).astype(np.float64).reshape(3, UNITS, H)
    actual = forecasts['Z'] - forecasts['C']
    assert T.rel(a1['Z'].astype(np.float64) - a1['C'], actual) < 0.02


def test_amended_job_lists():
    jobs = {s: RA.job_list(s) for s in RA.SESSIONS}
    assert [j['id'] for j in jobs['tirex_a1']] == ['gate_tirex'] + [f'emu_tirex_world_{k:02d}' for k in range(9, 17)]
    assert [j['id'] for j in jobs['tirex_a2']] == ['gate_tirex'] + [f'emu_tirex_world_{k:02d}' for k in range(1, 9)]
    assert all(j['mode'] == 'direct' and j['lr'] == 1e-05 for s in jobs.values() for j in s[1:])


# ---------------------------------------------------------------- analysis under the amendment (synthetic exports)

analysis = pytest.mark.skipif(not (ROOT / 'evidence/tpami_main_wiki_v01/sessions/tirex_new_verification.json').exists(),
                              reason='verified main-grid sessions are not in this checkout')


@pytest.fixture(scope='module')
def kit():
    import analyze_gradpred_wiki_v01a as AZA
    import test_gradpred_analysis_v01 as TA
    A1, AN, M = AZA.A1, AZA.AN, AZA.M
    _, freeze_main = AN.verify_frozen()
    d_main = M.design()
    W = {w: AN.world_inputs(w, d_main) for w in AN.WORLDS}
    trained = {f: A1.main_grid_models(f, d_main, W, freeze_main)[0] for f in A1.FAMILIES}
    return AZA, TA, trained


@pytest.fixture()
def frozen_a(kit, tmp_path, monkeypatch):
    AZA, TA, _ = kit
    A1, X, R = AZA.A1, AZA.X, AZA.R
    am = json.loads(RA.AMENDMENT.read_text())
    monkeypatch.setattr(RA, 'AMENDMENT_SHA', X.file_sha(RA.AMENDMENT))
    monkeypatch.setattr(RA, 'amendment', lambda: dict(am, status='frozen (test)'))
    (tmp_path / 'freeze.json').write_text(json.dumps(dict(design_sha256=R.DESIGN_SHA, created_utc='2026-11-10T00:00:00+00:00',
                                                          files={p: X.file_sha(ROOT / p) for p in TA.FROZEN})))
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(zip_sha256=TA.ZIP_SHA, design_sha256=R.DESIGN_SHA)))
    files_a = ['protocol/gradpred_wiki_design_v01_amendment_a.json', 'scripts/gradpred_core_v01a.py', 'scripts/run_gradpred_wiki_v01a.py',
               'scripts/analyze_gradpred_wiki_v01a.py']
    (tmp_path / 'freeze_a.json').write_text(json.dumps(dict(design_sha256=R.DESIGN_SHA, amendment_sha256=RA.AMENDMENT_SHA,
                                                            created_utc='2026-11-10T12:00:00+00:00', files={p: X.file_sha(ROOT / p) for p in files_a})))
    (tmp_path / 'manifest_a.json').write_text(json.dumps(dict(zip_sha256='cd' * 32, design_sha256=R.DESIGN_SHA, amendment_sha256=RA.AMENDMENT_SHA)))
    monkeypatch.setattr(A1, 'FREEZE', tmp_path / 'freeze.json'); monkeypatch.setattr(A1, 'MANIFEST', tmp_path / 'manifest.json')
    monkeypatch.setattr(AZA, 'FREEZE_A', tmp_path / 'freeze_a.json'); monkeypatch.setattr(AZA, 'MANIFEST_A', tmp_path / 'manifest_a.json')
    return tmp_path


def export_a(kit, folder, session, models, composition=2e-3, edit=None):
    """One amended session in the layout its notebook writes; edit(report, job) changes a job record before packing."""
    AZA, TA, _ = kit
    A1, X, R, M = AZA.A1, AZA.X, AZA.R, AZA.M
    d, jobs = R.design(), RA.job_list(session)
    src = {k: X.file_sha(ROOT / p) for k, p in AZA.SOURCES_A.items()}
    files, t = {}, datetime(2026, 11, 10, 13, 0, 0, tzinfo=timezone.utc)
    for j in jobs:
        r = dict(job=j, session=session, status='passed', design_sha256=R.DESIGN_SHA, amendment_sha256=RA.AMENDMENT_SHA,
                 main_grid_design_sha256=M.DESIGN_SHA, **src, environment=dict(gpu=R.REQUIRED_GPU), started_utc=t.isoformat(),
                 finished_utc=(t + timedelta(seconds=10)).isoformat(), elapsed_seconds=10.0)
        t += timedelta(seconds=11)
        base = f"out/jobs/{j['id']}/"
        if j['kind'] == 'gate':
            r['gate_passed'] = True
        else:
            f, w = j['family'], j['world']
            arrays = {m: models[f][w][m].copy() for m in A1.MODELS}
            buf = io.BytesIO(); np.savez(buf, **arrays)
            ref = d['main_grid_control_step0'][f][w]
            info = (json.dumps(dict(mode='direct', control_steps=[dict(step=k, loss=ref['loss'], grad_norm=1.0, clip=1.0, lr=j['lr']) for k in range(96)],
                                    pair_info=[dict(pair=p, cos_true=0.5, cos_delta=0.4, cos_delta_other_pair=None if p == 0 else 0.1)
                                               for p in range(32)])) + '\n').encode()
            r.update(mode='direct', initial_state_sha256=d['base_state_sha256'][f], training_mode=False, equivalence=dict(max_rel=0.0),
                     additivity=dict(relative_gradient_difference=composition, gated=False), row_independence=dict(shape_effect=1e-3, coupling=1e-8),
                     evaluation_sha256=M.resolve(w)['evaluation'][1],
                     step0=dict(loss_logged=ref['loss'], loss_emulated=ref['loss'], grad_norm_logged=ref['grad_norm'], grad_norm_emulated=ref['grad_norm'], gated=True),
                     emulation=dict(file_sha256=TA.sha(buf.getvalue()), info_sha256=TA.sha(info), array_hashes={k: X.array_hash(v) for k, v in arrays.items()}),
                     replay_passes=[['C']], delta_cache=False, parameter_count=1, peak_cuda_allocated_bytes=1)
            files[base + 'emulation.npz'], files[base + 'emulation_info.json'] = buf.getvalue(), info
        if edit:
            edit(r, j)
        files[base + 'result.json'] = json.dumps(r).encode()
    run_id = f'gradpred_wiki_{session}_20261110T130000_000000Z'
    for name, value in (('run', dict(run_id=run_id, zip_sha256='cd' * 32)), ('gpu', dict(name=R.REQUIRED_GPU)), ('job_list', jobs),
                        ('stages', [dict(stage='04_download_models', returncode=0)]), ('jobs_completed', dict(count=len(jobs) - 1))):
        files[f'evidence/{name}.json'] = json.dumps(value).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', preset=1) as tar:
        for name in sorted(files):
            item = tarfile.TarInfo(name); item.size = len(files[name])
            tar.addfile(item, io.BytesIO(files[name]))
    data = buf.getvalue()
    folder.mkdir()
    name = f'gradpred_wiki_{session}_results.tar.xz.part00'
    (folder / name).write_bytes(data)
    (folder / 'export_index.json').write_text(json.dumps(dict(run_id=run_id, archive_sha256=TA.sha(data), archive_bytes=len(data), gpu=R.REQUIRED_GPU,
                                                              parts=[dict(name=name, bytes=len(data), sha256=TA.sha(data))])))
    return folder


@analysis
def test_amended_analysis_reproduces_the_measured_values(kit, frozen_a):
    AZA, TA, trained = kit
    exports = dict(fast3=TA.export(frozen_a / 'fast3', 'fast3', trained),
                   tirex_a1=export_a(kit, frozen_a / 'a1', 'tirex_a1', trained, composition=0.02),      # above the frozen tolerance: a record only
                   tirex_a2=export_a(kit, frozen_a / 'a2', 'tirex_a2', trained))
    result = AZA.analyze(exports)
    assert result['status'] == 'g0_passed' and result['g0']['spearman'] == pytest.approx(1.0)
    assert len(result['cells']) == 16 and all(c['predicted'] == c['measured'] for c in result['cells'])
    assert sorted(result['sessions']) == ['fast3', 'tirex_a1', 'tirex_a2'] and result['amendment']['sha256'] == RA.AMENDMENT_SHA
    assert result['families']['tirex']['engineering']['additivity_max'] == 0.02
    assert result['sessions']['tirex_a1']['composition_relative_difference']['world_09'] == 0.02
    assert AZA.A1.verify_session.__module__ == 'analyze_gradpred_wiki_v01' and sorted(AZA.R.SESSIONS) == ['fast3', 'tirex']   # restored
    binding = result['base_forecast_binding']['families']
    assert all(binding[f]['bit_identical_worlds'] == 16 and binding[f]['max_relative_l2_difference'] == 0 for f in AZA.A1.FAMILIES)
    assert len(result['criteria_reference']['informative_cells']) == result['g0']['informative_cells'] == 6
    json.dumps(result, allow_nan=False)
    with pytest.raises(RuntimeError, match='Three session exports'):
        AZA.analyze(dict(fast3=exports['fast3'], tirex_a1=exports['tirex_a1']))
    # the forecasts of two worlds exchanged, with consistent records: only the comparison of base forecasts can see it
    swapped = dict(trained, tirex=dict(trained['tirex'], world_01=trained['tirex']['world_02'], world_02=trained['tirex']['world_01']))
    exports['tirex_a2'] = export_a(kit, frozen_a / 'a2_swapped', 'tirex_a2', swapped)
    with pytest.raises(RuntimeError, match='base forecasts do not match the main grid: tirex world_01'):
        AZA.analyze(exports)
    assert AZA.A1.verify_session.__module__ == 'analyze_gradpred_wiki_v01' and sorted(AZA.R.SESSIONS) == ['fast3', 'tirex']


@analysis
def test_amended_session_verification_refuses_other_records(kit, frozen_a):
    AZA, TA, trained = kit
    d, am = AZA.R.design(), RA.amendment()
    t0 = AZA.AN.utc('2026-11-10T12:00:00+00:00')

    def other_amendment(r, j):
        r['amendment_sha256'] = 'ee' * 32

    def composed_mode(r, j):
        if j['kind'] == 'emulate':
            r['mode'] = 'composed'

    def frozen_runner(r, j):
        r['runner_sha256'] = r['frozen_runner_sha256']

    for k, (edit, message) in enumerate(((other_amendment, 'not bound to the frozen design and amendment'), (composed_mode, 'Mode or base state differs'),
                                         (frozen_runner, 'Job ran other sources'))):
        folder = export_a(kit, frozen_a / f'bad{k}', 'tirex_a2', trained, edit=edit)
        with pytest.raises(RuntimeError, match=message):
            AZA.verify_session_a('tirex_a2', folder, d, am, t0)
    good = export_a(kit, frozen_a / 'good', 'tirex_a2', trained)
    summary, got = AZA.verify_session_a('tirex_a2', good, d, am, t0)
    assert summary['jobs'] == 9 and len(got) == 8
    with pytest.raises(RuntimeError, match='before the freeze'):
        AZA.verify_session_a('tirex_a2', good, d, am, AZA.AN.utc('2026-11-10T13:00:30+00:00'))
