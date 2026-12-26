"""Tests of the analysis of the diagnostic E1b (scripts/analyze_gradpred_trainmode_v01.py) without a GPU: the attribution rule;
the scoring of B and LM with the other conditions given as missing models (equal to the full scoring); and the whole analysis
on stand-in exports of the two sessions, built from the verified exports of E1 and from the trained models of the intensity
study, under a stand-in freeze (a copy of the design with a frozen status, a freeze record and a bundle manifest in a
temporary folder): with the forecasts of E1 the training mode equals the evaluation mode (not accounted for), with the trained
forecasts the emulation is exact (accounted for), and altered records are refused.
Run from the project root: python3 -m pytest -q scripts/test_analyze_gradpred_trainmode_v01.py"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib, io, json, math, sys, tarfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_gradpred_trainmode_v01 as A

RT, RI, AW, AE, MA, P = A.RT, A.RI, A.AW, A.AE, A.MA, A.P
sha = lambda b: hashlib.sha256(b).hexdigest()
FREEZE_UTC = '2026-11-26T00:00:00+00:00'
GPUS = dict(chronos2_tm_a='NVIDIA A100-SXM4-40GB', chronos2_tm_b='NVIDIA A100-SXM4-80GB')
ZIP = '5' * 64
HAVE_DATA = (ROOT / 'evidence/intensity_wiki_v01/sessions').is_dir() and (ROOT / 'evidence/gradpred_intensity_v01/exports/chronos2_a').is_dir()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason='verified intensity sessions or E1 exports not present')
E1_RESULT = ROOT / 'evidence/gradpred_intensity_v01/analysis/RESULT.json'


@pytest.mark.parametrize('reading,r_train,r_eval,interval,expected', [
    ('accurate', 1.1, 1.4, None, 'accounted_for'),
    ('intermediate', 1.3, 1.42, [-0.2, -0.05], 'partly_accounted_for'),
    ('inaccurate', 1.6, 1.77, [-0.15, -0.02], 'partly_accounted_for'),
    ('inaccurate', 1.6, 1.77, [-0.15, 0.02], 'not_accounted_for'),            # the interval includes 0
    ('inaccurate', 1.9, 1.77, [0.02, 0.1], 'not_accounted_for'),              # farther from 1
    ('intermediate', 0.75, 1.42, [-0.7, -0.5], 'partly_accounted_for'),       # closer on the log scale, on the other side of 1
    ('inaccurate', 0.6, 1.42, [-0.9, -0.8], 'not_accounted_for'),             # |log 0.6| > |log 1.42|
    ('undefined', None, 1.42, None, 'not_accounted_for'),
    ('inaccurate', -0.5, 1.42, [-0.9, -0.8], 'not_accounted_for')])
def test_attribution(reading, r_train, r_eval, interval, expected):
    assert A.attribution(reading, r_train, r_eval, interval) == expected


def test_log_ratio_drops_undefined_draws():
    v = A.log_values(np.array([2.0, 0.5, 0.0, -1.0, np.nan, np.inf]))
    assert v[0] == pytest.approx(math.log(2)) and v[1] == pytest.approx(math.log(0.5)) and not np.isfinite(v[2:]).any()
    assert MA.summarize_draws(A.log_point(1.0), v)['draws_dropped'] == 4 and A.log_point(-2.0) is None and A.abs_log(1.0) == 0.0


@needs_data
def test_scoring_of_two_conditions_equals_the_full_scoring():
    first, second, d_int = AW.verify_frozen()
    _, preds_m = AW.load_family(d_int, AW.session_records('chronos2', second))
    W = {w: MA.world_inputs(w, A.M.design()) for w in A.WORLDS}
    full = AE.scored('chronos2', preds_m, d_int, W)
    keep = {f'F_chronos2_{w}': preds_m[f'F_chronos2_{w}'] for w in A.WORLDS}
    keep.update({f'train_chronos2_{w}_{c}_{p}': preds_m[f'train_chronos2_{w}_{c}_{p}'] for w in A.WORLDS for c in A.CONDITIONS for p in ('C',) + A.POLICIES})
    sub = A.scored_conditions(keep, d_int, W)
    assert sub == {k: v for k, v in full.items() if k[1] in A.CONDITIONS} and len(sub) == 16 * 2 * len(MA.METRICS) * 2 * len(MA.SCOPES)


# ---------------------------------------------------------------- stand-in exports

@pytest.fixture(scope='module')
def standin(tmp_path_factory):
    if not HAVE_DATA:
        pytest.skip('verified intensity sessions or E1 exports not present')
    root = tmp_path_factory.mktemp('e1b_standin')
    d = json.loads(RT.DESIGN.read_text())
    d['status'] = 'frozen_stand_in'
    design = root / 'design.json'
    design.write_text(json.dumps(d, indent=1) + '\n')
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RT, 'DESIGN', design)
        mp.setattr(RT, 'DESIGN_SHA', P.file_sha(design))
        freeze, manifest = root / 'freeze.json', root / 'manifest.json'
        freeze.write_text(json.dumps(dict(design_sha256=RT.DESIGN_SHA, created_utc=FREEZE_UTC,
                                          files={'scripts/analyze_gradpred_trainmode_v01.py': P.file_sha(ROOT / 'scripts/analyze_gradpred_trainmode_v01.py')})))
        manifest.write_text(json.dumps(dict(zip_sha256=ZIP, design_sha256=RT.DESIGN_SHA)))
        mp.setattr(A, 'FREEZE', freeze)
        mp.setattr(A, 'MANIFEST', manifest)
        mp.setattr(A, 'OUT', root / 'analysis')
        d = RT.design()
        step0 = RI.step0_reference()
        _, _, emu_e = A.e1_evaluation_mode(d, step0)
        first, second, d_int = AW.verify_frozen()
        _, preds_m = AW.load_family(d_int, AW.session_records('chronos2', second))
        checks = {s: RT.check_inputs(s) for s in RT.SESSIONS}
        yield dict(root=root, d=d, step0=step0, emu_e=emu_e, preds_m=preds_m, checks=checks, count=[0])


def make_export(sx, session, source, alter=None):
    """The export folder of one session as the notebook writes it; source 'e1' takes the forecasts of the E1 job of the same
    world and condition, 'trained' the trained models of the intensity study; alter(job, record) may change a job record."""
    d, step0, emu_e, preds_m = sx['d'], sx['step0'], sx['emu_e'], sx['preds_m']
    gpu, jobs, files = GPUS[session], RT.job_list(session, d), {}
    put = lambda name, value: files.__setitem__(name, (json.dumps(value, indent=1) + '\n').encode())
    run_id = f'gradpred_trainmode_{session}_20261127T000000_000000Z'
    put('evidence/run.json', dict(run_id=run_id, zip_sha256=ZIP))
    put('evidence/gpu.json', dict(name=gpu))
    put('evidence/job_list.json', jobs)
    put('evidence/stages.json', [dict(stage='setup', returncode=0), dict(stage='gates', returncode=0)])
    put('evidence/chronos2_gate/result.json', dict(status='passed'))
    put('evidence/input_checks.json', sx['checks'][session])
    put('evidence/jobs_completed.json', dict(count=len(jobs), session=session, nonfinite_jobs=[], finished_utc='2026-11-27T01:00:00+00:00'))
    sources = {k: P.file_sha(ROOT / p) for k, p in A.SOURCES.items()}
    t = datetime(2026, 11, 27, tzinfo=timezone.utc)
    for j in jobs:
        w, c = j['world'], j['condition']
        e1 = emu_e['chronos2', w, c]
        e = e1['report']
        if j['kind'] == 'reproduce' or source == 'e1':
            arrays = {k: v.copy() for k, v in e1['arrays'].items()}
        else:
            arrays = dict(F=preds_m[f'F_chronos2_{w}'], C=preds_m[f'train_chronos2_{w}_{c}_C'], **{p: preds_m[f'train_chronos2_{w}_{c}_{p}'] for p in A.POLICIES})
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        npz = buf.getvalue()
        info = dict(e1['info']) if j['kind'] == 'reproduce' else dict(e1['info'], mode='direct_train_mode', seed=e['training_seed'], dropout_rates=[0.1] * 36,
                                                                      dropout_rate_config=0.1, rng_consumption_equal=True, composition=None)
        info_bytes = (json.dumps(info, indent=1) + '\n').encode()
        ref = step0['values']['chronos2'][w][c if c in ('LP', 'LM') else RI.GI.CONTROL_SET[c]]
        loss_train = ref['loss'] * (1 + 2e-7)
        s0 = dict(reference_job=ref['job'], loss_logged=ref['loss'], loss_eval=e['step0']['loss_emulated'], loss_train=loss_train,
                  loss_ratio_eval=e['step0']['loss_emulated'] / ref['loss'], loss_ratio_train=loss_train / ref['loss'], grad_norm_logged=ref['grad_norm'],
                  grad_norm_eval=e['step0']['grad_norm_emulated'], grad_norm_train=1.1 * e['step0']['grad_norm_emulated'],
                  tolerance=d['emulation']['step0_alignment']['tolerance'], aligned=True, gated=False)
        start, finish = t, t + timedelta(seconds=61)
        t = finish + timedelta(seconds=1)
        r = dict(job=j, session=session, status='passed', started_utc=start.isoformat(), test_mode=False, **sources, design_sha256=RT.DESIGN_SHA,
                 e1_design_sha256=RI.DESIGN_SHA, step0_reference_sha256=RI.STEP0_SHA, gpu=gpu, environment=dict(gpu=gpu), inputs=e['inputs'],
                 training_seed=e['training_seed'], evaluation_sha256=e['evaluation_sha256'], exposed_units=e['exposed_units'],
                 initial_state_sha256=d['base_state_sha256']['chronos2'], equivalence=dict(max_rel=0.0), step0=s0,
                 emulation=dict(file_sha256=sha(npz), info_sha256=sha(info_bytes), array_hashes={k: P.array_hash(v) for k, v in arrays.items()}),
                 mode=info['mode'], displacement_norm={z: v * (1.0 if j['kind'] == 'reproduce' else 0.8) for z, v in e['displacement_norm'].items()},
                 backward_calls=e['backward_calls'], replay_passes=e['replay_passes'],
                 dropout=dict(rates=info.get('dropout_rates'), config=info.get('dropout_rate_config'), rng_consumption_equal=info.get('rng_consumption_equal')),
                 finished_utc=finish.isoformat(), elapsed_seconds=61.0)
        if alter is not None:
            alter(j, r)
        base = f"out/jobs/{j['id']}/"
        files[base + 'emulation.npz'], files[base + 'emulation_info.json'] = npz, info_bytes
        put(base + 'result.json', r)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz') as tar:
        for name in sorted(files):
            ti = tarfile.TarInfo(name)
            ti.size = len(files[name])
            tar.addfile(ti, io.BytesIO(files[name]))
    data = buf.getvalue()
    sx['count'][0] += 1
    folder = sx['root'] / f"export_{sx['count'][0]:02d}_{source}_{session}"
    folder.mkdir()
    parts = []
    for k in range(0, len(data), 3_500_000):
        part = folder / f'gradpred_trainmode_{session}_results.tar.xz.part{len(parts):02d}'
        part.write_bytes(data[k:k + 3_500_000])
        parts.append(dict(name=part.name, bytes=part.stat().st_size, sha256=sha(part.read_bytes())))
    (folder / 'export_index.json').write_text(json.dumps(dict(run_id=run_id, archive_sha256=sha(data), archive_bytes=len(data), parts=parts,
                                                              mirrored_files=0, gpu=gpu)))
    return folder


@pytest.fixture(scope='module')
def results(standin):
    return {source: A.analyze({s: make_export(standin, s, source) for s in RT.SESSIONS}) for source in ('e1', 'trained')}


def test_training_mode_equal_to_evaluation_mode_is_not_accounted_for(results):
    r, e1 = results['e1'], json.loads(E1_RESULT.read_text())['families']['chronos2']['conditions']
    for c in A.CONDITIONS:
        x = r['conditions'][c]
        assert x['training_mode']['r_tau'] == x['evaluation_mode']['r_tau'] == e1[c]['r_tau']
        assert x['log_ratio_to_eval'] == dict(point=0.0, interval=[0.0, 0.0], draws_dropped=0)
        assert x['reading'] == x['evaluation_mode']['reading'] == e1[c]['reading'] and x['attribution'] == 'not_accounted_for'
        assert x['step0']['aligned'] == 16 and x['step0']['eval_loss_against_e1_max_rel'] == 0.0
        assert all(v['min'] == pytest.approx(0.8) and v['max'] == pytest.approx(0.8) for v in x['displacement_relative_to_e1'].values())
        assert all(v['training_mode'] == v['evaluation_mode'] for v in x['strata'].values())
    assert all(all(v['identical'].values()) and v['backward_calls_equal'] for v in r['reproduction'].values())
    assert [v['gpu'] for v in r['reproduction'].values()] == list(GPUS.values())
    ratio = r['tau_ratio_B_over_LM']
    assert ratio['training_mode'] == ratio['evaluation_mode']
    assert ratio['measured']['point'] == pytest.approx(9.81, abs=0.005) and ratio['evaluation_mode']['point'] == pytest.approx(7.85, abs=0.005)
    assert r['records']['generator'] == dict(rng_consumption_equal_jobs=32, jobs=32, dropout_rates=[0.1], dropout_modules=dict(min=36.0, median=36.0, max=36.0),
                                             dropout_rate_config=[0.1])
    assert r['records']['base_forecast_max_rel_against_e1'] == 0.0 and r['records']['backward_calls_equal_to_e1'] == 32
    assert r['summary']['attribution'] == dict(accounted_for=[], partly_accounted_for=[], not_accounted_for=['B', 'LM'])
    assert r['p_values'] is None and [c['condition'] for c in r['cells']] == ['B', 'LM']
    json.dumps(r, allow_nan=False)


def test_trained_forecasts_are_accounted_for(results):
    r = results['trained']
    for c in A.CONDITIONS:
        x = r['conditions'][c]
        assert x['training_mode']['r_tau']['point'] == pytest.approx(1.0, abs=1e-12) and x['training_mode']['d_lambda']['point'] == pytest.approx(0.0, abs=1e-12)
        assert x['reading'] == 'accurate' and x['attribution'] == 'accounted_for'
        assert x['log_ratio_to_eval']['point'] == pytest.approx(-math.log(x['evaluation_mode']['r_tau']['point']), rel=1e-9)
        assert x['log_ratio_to_eval']['interval'][1] < 0
    assert r['tau_ratio_B_over_LM']['training_mode']['point'] == pytest.approx(r['tau_ratio_B_over_LM']['measured']['point'], rel=1e-12)
    assert r['summary']['readings']['accurate'] == ['B', 'LM'] and r['summary']['attribution']['accounted_for'] == ['B', 'LM']
    json.dumps(r, allow_nan=False)


def test_main_writes_once(standin, results):
    exports = [f'{s}={make_export(standin, s, "e1")}' for s in RT.SESSIONS]
    A.main(['--export', exports[0], '--export', exports[1]])
    out = json.loads((A.OUT / 'RESULT.json').read_text())
    assert out['summary'] == results['e1']['summary'] and (A.OUT / 'CELLS.csv').read_text().startswith('condition,reading,attribution,')
    with pytest.raises(RuntimeError, match='Result folder exists'):
        A.main(['--export', exports[0], '--export', exports[1]])


def _seed(j, r):
    if j['id'] == 'emutrain_chronos2_world_02_LM':
        r['training_seed'] += 1


def _aligned(j, r):
    if j['id'] == 'emutrain_chronos2_world_03_B':
        r['step0']['aligned'] = False


def _mode(j, r):
    if j['id'] == 'emutrain_chronos2_world_01_B':
        r['mode'] = 'direct'


def _early(j, r):
    if j['kind'] == 'reproduce':
        r['started_utc'] = '2026-11-25T23:00:00+00:00'


def _gpu(j, r):
    if j['id'] == 'emutrain_chronos2_world_04_LM':
        r['gpu'] = 'NVIDIA A100-SXM4-80GB'


@pytest.mark.parametrize('alter,message', [(_seed, 'Inputs, seed or evaluation set differ'), (_aligned, 'Step-0 record differs'),
                                           (_mode, 'Emulation record differs'), (_early, 'Jobs before the freeze'),
                                           (_gpu, 'A job ran on another GPU model')])
def test_altered_records_are_refused(standin, alter, message):
    exports = {'chronos2_tm_a': make_export(standin, 'chronos2_tm_a', 'e1', alter), 'chronos2_tm_b': make_export(standin, 'chronos2_tm_b', 'e1')}
    with pytest.raises(RuntimeError, match=message):
        A.analyze(exports)


def test_an_export_of_another_session_is_refused(standin):
    a = make_export(standin, 'chronos2_tm_a', 'e1')
    with pytest.raises(RuntimeError, match='Export belongs to another session'):
        A.analyze({'chronos2_tm_a': a, 'chronos2_tm_b': a})
