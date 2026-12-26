"""Tests of the stage records and the analysis of the from-scratch pretraining control (draft), on fabricated run copies."""
import datetime
import json
import zlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pretrain_scratch_v01 as A
import pretrain_scratch_data_v01 as D
import run_pretrain_scratch_v01 as R

DESIGN = json.loads(R.DESIGN.read_text())
TWIN = np.arange(64) ^ 1


def forecasts_with_losses(world, losses):
    """Forecasts whose scaled MAE equals `losses` [3, 64]: the target plus a constant offset of loss x scale."""
    w = D.load_pack(R.PACK, world)
    return w['targets'] + (np.asarray(losses)[:, :, None] * w['scale'][None, :, None])


def write_run(evidence, session, worlds, repeats, effect, sib=0.0, far=0.0, placebo=0.0, noise=0.002, model=0.6, seed=0, started=None, **record_fields):
    rng = np.random.default_rng(seed)
    run = evidence / 'run_copies' / ('run_' + session)
    jobs = {}
    for world in worlds:
        mask = D.load_pack(R.PACK, world)['mask']
        base = model + rng.normal(0, 0.01, size=(3, 64)).clip(-0.05, 0.05)
        is_sib = (mask == 0) & (mask[TWIN] == 1)
        is_far = (mask == 0) & (mask[TWIN] == 0)
        q = base + rng.normal(0, noise, size=(3, 64))
        q[0] += effect * mask + sib * is_sib + far * is_far
        c2 = base + rng.normal(0, noise, size=(3, 64))
        c2[0] += placebo * mask
        for arm, loss in (('C', base), ('Q', q), ('C2', c2)):
            job = run / 'out/jobs' / f'{world}_{arm}_r{repeats}'
            job.mkdir(parents=True)
            np.save(job / 'forecasts.npy', forecasts_with_losses(world, loss))
            jobs[job.name] = dict(forecasts_sha256=D.file_sha(job / 'forecasts.npy'))
    (run / 'evidence').mkdir()
    (run / 'evidence/run.json').write_text(json.dumps(dict(started_utc=started or datetime.datetime.now(datetime.timezone.utc).isoformat())))
    record = dict(status='passed_session_export_verification', session=session, evidence=True, run_copy=str(run), run_id=run.name, gpu='NVIDIA A100-SXM4-40GB',
                  stage=DESIGN['sessions'][session]['kind'], design_sha256=R.DESIGN_SHA, verifier_sha256='the verifier', training_jobs=jobs)
    record.update(record_fields)
    (evidence / 'sessions').mkdir(exist_ok=True)
    (evidence / 'sessions' / f'{session}_verification.json').write_text(json.dumps(record))
    return run


def test_unit_losses_of_fabricated_forecasts_are_the_planted_losses(tmp_path):
    losses = np.random.default_rng(1).uniform(0.1, 1.0, size=(3, 64))
    run, v = tmp_path / 'r', dict(training_jobs={})
    for arm in ('C', 'Q', 'C2'):
        (run / 'out/jobs' / f'world_01_{arm}_r10').mkdir(parents=True)
        np.save(run / 'out/jobs' / f'world_01_{arm}_r10' / 'forecasts.npy', forecasts_with_losses('world_01', losses))
        v['training_jobs'][f'world_01_{arm}_r10'] = dict(forecasts_sha256=D.file_sha(run / 'out/jobs' / f'world_01_{arm}_r10' / 'forecasts.npy'))
    x = A.world_losses(run, 'world_01', 10, v)
    assert np.allclose(x['Q'], losses, atol=1e-12) and x['naive'].shape == (3, 64) and x['mask'].sum() == 16
    np.save(run / 'out/jobs/world_01_Q_r10/forecasts.npy', forecasts_with_losses('world_01', losses * 0.9))      # the file changed after the session was verified
    with pytest.raises(RuntimeError, match='differ from the verified session'):
        A.world_losses(run, 'world_01', 10, v)


def test_pilot_sessions_are_read_in_order_and_the_first_pass_is_the_choice(tmp_path):
    ev = tmp_path
    with pytest.raises(RuntimeError):
        A.pilot_result(DESIGN, 10, ev)                                              # no verified session yet
    write_run(ev, 'pilot_r10', D.PILOT_WORLDS, 10, effect=-0.001, noise=0.004)       # too weak
    weak = A.pilot_result(DESIGN, 10, ev, verifier_sha='the verifier')
    assert weak['rule']['passes'] is False and weak['repeats'] == 10 and set(weak['per_world']) == set(D.PILOT_WORLDS) and set(weak['sources']) == set(A.SOURCES)
    with pytest.raises(RuntimeError, match='another verifier'):
        A.pilot_result(DESIGN, 10, ev, verifier_sha='a changed verifier')
    with pytest.raises(RuntimeError):
        A.pilot_result(DESIGN, 100, ev)                                             # the result of r = 10 is not on record
    A.dump(ev / 'pilot' / 'PILOT_r10.json', weak)
    with pytest.raises(RuntimeError):
        A.pilot_result(DESIGN, 1000, ev)                                            # r = 100 comes before r = 1000
    early = write_run(ev, 'pilot_r100', D.PILOT_WORLDS, 100, effect=-0.08, noise=0.002, seed=1, started='2026-01-01T00:00:00+00:00')
    with pytest.raises(RuntimeError, match='started before'):
        A.pilot_result(DESIGN, 100, ev)                                             # the session ran before r = 10 was decided
    (early / 'evidence/run.json').write_text(json.dumps(dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())))
    strong = A.pilot_result(DESIGN, 100, ev)
    assert strong['rule']['passes'] is True and all(strong['rule']['conditions'].values()) and strong['rule']['tau'] == pytest.approx(-0.08, abs=0.003)
    with pytest.raises(RuntimeError):
        A.dump(ev / 'pilot' / 'PILOT_r10.json', weak)                               # a record is written once
    with pytest.raises(RuntimeError):
        A.pilot_result(DESIGN, 30, ev)                                              # not a number of repeats of the design
    record = json.loads((ev / 'sessions' / 'pilot_r100_verification.json').read_text())
    for change in (dict(evidence=False), dict(stage='rehearsal'), dict(design_sha256='another design')):      # a rehearsal record is not evidence; stage and design must fit
        (ev / 'sessions' / 'pilot_r100_verification.json').write_text(json.dumps(dict(record, **change)))
        with pytest.raises(RuntimeError):
            A.pilot_result(DESIGN, 100, ev)


def confirm(ev, **kw):
    for s, spec in DESIGN['sessions'].items():
        if spec['kind'] == 'confirmatory':
            write_run(ev, s, spec['worlds'], 100, seed=zlib.crc32(s.encode()) % 1000, **kw)
    return A.confirmatory_result(DESIGN, dict(repeats=100, size='tiny'), ev)


def test_confirmatory_readings_on_planted_effects(tmp_path):
    res = confirm(tmp_path, effect=-0.10, sib=-0.02, far=0.0)
    assert res['readings'] == dict(R1_exposure='established', R2_siblings='established', R3_far_units='equivalent') and res['interpretable'] is True and res['note'] is None
    assert res['pooled']['tau']['point'] == pytest.approx(-0.10, abs=0.004) and res['pooled']['lambda_sib']['point'] == pytest.approx(0.2, abs=0.05)
    assert res['pooled']['sigma_sib']['interval'][1] < 0 and res['R2'] == dict(reason=None, direction_of_the_difference='established')
    assert res['sensitivity']['tau'] == 2 / 256 and res['sensitivity']['sib_minus_far'] <= 0.05 and set(res['sources']) == set(A.SOURCES)
    assert res['worlds'] == list(D.CONFIRMATORY_WORLDS) and set(res['per_world']) == set(D.CONFIRMATORY_WORLDS) and len(res['sessions']) == 3
    ref = res['continued_training']
    assert list(ref) == ['chronos2', 'timesfm25', 'moirai2', 'tirex'] and all(r['tau'] < 0 and 0 < r['lambda_sib'] < 1 and len(r['sha256']) == 64 for r in ref.values())
    job = tmp_path / 'run_copies/run_confirm_b/out/jobs/world_12_Q_r100/forecasts.npy'                # one forecast file changes after its session was verified
    np.save(job, np.load(job) * 1.01)
    with pytest.raises(RuntimeError, match='differ from the verified session'):
        A.confirmatory_result(DESIGN, dict(repeats=100, size='tiny'), tmp_path)


def test_confirmatory_other_patterns(tmp_path):
    a = confirm(tmp_path / 'a' if (tmp_path / 'a').mkdir() is None else None, effect=-0.10, sib=0.0, far=0.0, noise=0.0)      # without noise: a null difference is exactly 0
    assert a['readings']['R1_exposure'] == 'established' and a['readings']['R2_siblings'] == 'not established'
    b = confirm(tmp_path / 'b' if (tmp_path / 'b').mkdir() is None else None, effect=-0.10, sib=-0.03, far=-0.03, noise=0.0)
    assert b['readings']['R2_siblings'] == 'not established' and b['readings']['R3_far_units'] == 'not equivalent'
    c = confirm(tmp_path / 'c' if (tmp_path / 'c').mkdir() is None else None, effect=-0.10, sib=-0.02, placebo=-0.10)
    assert c['readings'] == dict(R1_exposure='not established', R2_siblings='undetermined', R3_far_units='undetermined')      # R2 and R3 are read only when R1 is established
    assert c['R2'] == dict(reason='R1 not established', direction_of_the_difference='established')
    d = confirm(tmp_path / 'd' if (tmp_path / 'd').mkdir() is None else None, effect=-0.10, sib=-0.02, model=3.0)        # worse than seasonal naive
    assert d['interpretable'] is False and d['competence']['worlds_better'] < 6 and 'not interpreted' in d['note']
    assert d['readings']['R1_exposure'] == 'established'                                                              # still computed and reported
    e = confirm(tmp_path / 'e' if (tmp_path / 'e').mkdir() is None else None, effect=0.20, sib=0.10, far=0.20)       # everything worse, the siblings less so
    assert e['readings'] == dict(R1_exposure='opposite', R2_siblings='undetermined', R3_far_units='undetermined') and e['R2']['direction_of_the_difference'] == 'established'
