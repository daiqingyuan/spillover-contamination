"""Tests of scripts/analyze_gradpred_wiki_v01.py on synthetic session exports.

The exports are built here in the layout the notebooks write (job records, saved forecasts, evidence files, a tar.xz
split in parts). Their "emulated" forecasts are derived from the trained main-grid forecasts, so the right answer is
known: copies of the trained forecasts must reproduce every measured value and pass both criteria; forecasts without
any exposure effect must leave the prediction undefined and fail. Needs the verified main-grid run copies.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib, io, json, sys, tarfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
if not (ROOT / 'evidence/tpami_main_wiki_v01/sessions/tirex_new_verification.json').exists():
    pytest.skip('verified main-grid sessions are not in this checkout', allow_module_level=True)
import analyze_gradpred_wiki_v01 as AZ

R, AN, M, X = AZ.R, AZ.AN, AZ.M, AZ.X
sha = lambda b: hashlib.sha256(b).hexdigest()
ZIP_SHA = 'ab' * 32
FROZEN = ['protocol/gradpred_wiki_design_v01.json', 'scripts/gradpred_core_v01.py', 'scripts/run_gradpred_wiki_v01.py',
          'scripts/analyze_gradpred_wiki_v01.py']


@pytest.fixture(scope='module')
def trained():
    """Trained forecasts of every family through the frozen main-grid verification path."""
    _, freeze_main = AN.verify_frozen()
    d_main = M.design()
    W = {w: AN.world_inputs(w, d_main) for w in AN.WORLDS}
    return {f: AZ.main_grid_models(f, d_main, W, freeze_main)[0] for f in AZ.FAMILIES}


@pytest.fixture()
def frozen(tmp_path, monkeypatch):
    """A freeze record and a bundle manifest for the files as they are now."""
    fr = dict(design_sha256=R.DESIGN_SHA, created_utc='2026-11-10T00:00:00+00:00', files={p: X.file_sha(ROOT / p) for p in FROZEN})
    (tmp_path / 'freeze.json').write_text(json.dumps(fr))
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(zip_sha256=ZIP_SHA, design_sha256=R.DESIGN_SHA)))
    monkeypatch.setattr(AZ, 'FREEZE', tmp_path / 'freeze.json')
    monkeypatch.setattr(AZ, 'MANIFEST', tmp_path / 'manifest.json')
    return tmp_path


def export(folder, session, models, change=None, tamper=None):
    """Write one session export. change(arrays) edits the forecasts before they are hashed; tamper(files, jobs) edits
    the archive members afterwards."""
    d = R.design()
    jobs = R.job_list(session, d)
    src = {k: X.file_sha(ROOT / p) for k, p in AZ.SOURCES.items()}
    files, t = {}, datetime(2026, 11, 10, 1, 0, 0, tzinfo=timezone.utc)
    for j in jobs:
        r = dict(job=j, session=session, status='passed', design_sha256=R.DESIGN_SHA, main_grid_design_sha256=M.DESIGN_SHA, **src,
                 environment=dict(gpu=R.REQUIRED_GPU), started_utc=t.isoformat(), finished_utc=(t + timedelta(seconds=10)).isoformat(),
                 elapsed_seconds=10.0)
        t += timedelta(seconds=11)
        base = f"out/jobs/{j['id']}/"
        if j['kind'] == 'gate':
            r['gate_passed'] = True
        else:
            f, w = j['family'], j['world']
            arrays = {m: models[f][w][m].copy() for m in AZ.MODELS}
            if change:
                change(arrays)
            buf = io.BytesIO(); np.savez(buf, **arrays)
            ref = d['main_grid_control_step0'][f][w]
            info = (json.dumps(dict(control_steps=[dict(step=k, loss=ref['loss'], grad_norm=1.0, clip=1.0, lr=j['lr']) for k in range(96)],
                                    pair_info=[dict(pair=p, cos_true=0.5, cos_delta=0.4, cos_delta_other_pair=None if p == 0 else 0.1)
                                               for p in range(32)])) + '\n').encode()
            r.update(initial_state_sha256=d['base_state_sha256'][f], training_mode=False, equivalence=dict(max_rel=0.0),
                     additivity=dict(relative_gradient_difference=1e-7), evaluation_sha256=M.resolve(w)['evaluation'][1],
                     step0=dict(loss_logged=ref['loss'], loss_emulated=ref['loss'], grad_norm_logged=ref['grad_norm'],
                                grad_norm_emulated=ref['grad_norm'], gated=f in d['emulation']['step0_gate']['families']),
                     emulation=dict(file_sha256=sha(buf.getvalue()), info_sha256=sha(info), array_hashes={k: X.array_hash(v) for k, v in arrays.items()}),
                     replay_passes=[['C']], delta_cache=True, parameter_count=1, peak_cuda_allocated_bytes=1)
            files[base + 'emulation.npz'], files[base + 'emulation_info.json'] = buf.getvalue(), info
        files[base + 'result.json'] = json.dumps(r).encode()
    run_id = f'gradpred_wiki_{session}_20261110T010000_000000Z'
    for name, value in (('run', dict(run_id=run_id, zip_sha256=ZIP_SHA)), ('gpu', dict(name=R.REQUIRED_GPU)), ('job_list', jobs),
                        ('stages', [dict(stage='04_download_models', returncode=0)]),
                        ('jobs_completed', dict(count=sum(j['kind'] != 'gate' for j in jobs)))):
        files[f'evidence/{name}.json'] = json.dumps(value).encode()
    if tamper:
        tamper(files, jobs)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', preset=1) as tar:
        for name in sorted(files):
            item = tarfile.TarInfo(name); item.size = len(files[name])
            tar.addfile(item, io.BytesIO(files[name]))
    data, parts = buf.getvalue(), []
    folder.mkdir()
    for k in range(0, len(data), 3_500_000):
        name = f'gradpred_wiki_{session}_results.tar.xz.part{len(parts):02d}'
        (folder / name).write_bytes(data[k:k + 3_500_000])
        parts.append(dict(name=name, bytes=len(data[k:k + 3_500_000]), sha256=sha(data[k:k + 3_500_000])))
    (folder / 'export_index.json').write_text(json.dumps(dict(run_id=run_id, archive_sha256=sha(data), archive_bytes=len(data), parts=parts,
                                                              gpu=R.REQUIRED_GPU)))
    return folder


def no_effect(arrays):
    for z in R.TREATED:
        arrays[z] = arrays['C'].copy()


def test_copies_of_the_trained_forecasts_reproduce_the_measured_values(trained, frozen):
    exports = {s: export(frozen / s, s, trained) for s in R.SESSIONS}
    result = AZ.analyze(exports)
    g0 = result['g0']
    assert result['status'] == 'g0_passed' and g0['passed'] and g0['spearman'] == pytest.approx(1.0) and g0['undefined_predictions'] == 0
    assert g0['informative_cells'] == g0['within_factor_2'] >= 4
    assert len(result['cells']) == 16 and all(c['predicted'] == c['measured'] and c['predicted_interval'] == c['interval'] for c in result['cells'])
    for family, block in result['families'].items():
        fl, ul = block['forecast_level']['half_saturation'], block['unit_level']['half_saturation']
        assert fl['policy_minus_control']['mean_relative_error'] == 0 and fl['base_forecast_bit_identical_worlds'] == 16
        assert ul['exposed']['all']['pearson'] == pytest.approx(1.0) and ul['sibling']['all']['n'] == 16 * 3 * 32
        assert block['overall']['Q']['lambda_far']['predicted_minus_measured']['point'] == 0
        assert block['control_step_0']['loss_ratio_emulated_over_logged']['mean'] == 1.0
    json.dumps(result, allow_nan=False)
    text = AZ.cells_csv(result['cells'])
    assert len(text.splitlines()) == 17 and text.splitlines()[0].startswith('family,stratum,measured')


def test_forecasts_without_an_exposure_effect_fail_the_gate(trained, frozen):
    exports = {s: export(frozen / s, s, trained, change=no_effect) for s in R.SESSIONS}
    result = AZ.analyze(exports)
    g0 = result['g0']
    assert result['status'] == 'g0_not_passed' and g0['undefined_predictions'] == 16 and g0['spearman'] is None
    assert not g0['rank_criterion_met'] and not g0['calibration_criterion_met'] and g0['within_factor_2'] == 0
    json.dumps(result, allow_nan=False)


def test_criteria_arithmetic():
    cells = [dict(measured=m, predicted=p, interval=iv) for m, p, iv in
             [(0.5, 0.4, (0.2, 0.8)), (0.4, 0.9, (0.1, 0.7)), (0.3, 0.2, (0.1, 0.5))] + [(0.01 * k, 0.012 * k, (-0.1, 0.2)) for k in range(13)]]
    out = AZ.criteria(cells)
    assert out['informative_cells'] == 3 and out['within_factor_2'] == 2 and out['calibration_criterion_met']      # 0.9 / 0.4 > 2
    assert out['spearman'] > 0.9 and out['passed']
    cells[2]['predicted'] = 0.1                                                                                      # 0.1 / 0.3 < 0.5
    assert not AZ.criteria(cells)['calibration_criterion_met']
    assert AZ.average_ranks([3.0, 1.0, 3.0, 2.0]).tolist() == [3.5, 1.0, 3.5, 2.0]
    assert AZ.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_session_verification_refuses_changed_records(trained, frozen):
    d, fr = AZ.verify_frozen()
    small = {f: trained[f] for f in AZ.FAMILIES}

    def other_gpu(files, jobs):
        name = f"out/jobs/{jobs[-1]['id']}/result.json"
        r = json.loads(files[name]); r['environment']['gpu'] = 'NVIDIA A100-SXM4-80GB'; files[name] = json.dumps(r).encode()

    def changed_forecast(files, jobs):
        name = f"out/jobs/{jobs[-1]['id']}/emulation.npz"
        files[name] = files[name][:-1] + bytes([files[name][-1] ^ 1])

    def failed_stage(files, jobs):
        files['evidence/stages.json'] = json.dumps([dict(stage='gate', returncode=1)]).encode()

    for k, (tamper, message) in enumerate(((other_gpu, 'GPU differs'), (changed_forecast, 'Saved emulation changed'), (failed_stage, 'A stage failed'))):
        folder = export(frozen / f'bad{k}', 'tirex', small, tamper=tamper)
        with pytest.raises(RuntimeError, match=message):
            AZ.verify_session('tirex', folder, d, AN.utc(fr['created_utc']))
    good = export(frozen / 'good', 'tirex', small)
    summary, got = AZ.verify_session('tirex', good, d, AN.utc(fr['created_utc']))
    assert summary['jobs'] == 17 and len(got) == 16
    with pytest.raises(RuntimeError, match='before the freeze'):
        AZ.verify_session('tirex', good, d, AN.utc('2026-11-10T01:00:30+00:00'))
