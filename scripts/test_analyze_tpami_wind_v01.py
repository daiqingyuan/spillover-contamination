"""Tests of scripts/analyze_tpami_wind_v01.py on a formal-marked, pinned copy of the 2025 wind rehearsal worlds with
synthetic job records and a verification record shaped like the real ones (no model, no GPU). Run from the project root.

The copy gets edited target flags (three flagged days on one unit, a unit whose 16 pre-target days are all flagged, a
unit whose post_near target is all flagged) and low-information targets (a pre target, a post_near target and a post_far
target with fewer than four distinct values, written into the arrays and the metadata as the frozen builder would), and
a synthetic Wikipedia RESULT.json / DRAWS.npz per family, pinned by the temporary freeze record. The output is compared
with the frozen scorer, with the station functions called directly and with independent recomputations; tampered or
unpinned inputs, an unfrozen station analysis and an existing output are refused. The station analysis module must be
as it was after every call.
"""
import csv, hashlib, io, json, shutil, sys, zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_wind_v01 as AW
import analyze_tpami_domain_v01 as D
import analyze_tpami_main_wiki_v01 as A
import run_tpami_domain_v01 as SM
import run_tpami_wind_v01 as M
import run_tpami_lr_pilot_v01b as X
import real_exposure_scoring_v01 as B1S
import score_tpami_wiki_v01 as S
import tpami_policies_v01 as TP
import acquire_wind_v01 as ACQ
import prepare_wind_worlds_v01 as WB

REHEARSAL = ROOT / 'data/domains_rehearsal_v01/wind_2025'
pytestmark = pytest.mark.skipif(not (REHEARSAL / 'worlds/manifest.json').exists(), reason='no wind rehearsal worlds present')
FAMILY, MASTER = 'moirai2', 3232593668
FLAG, LOW = 'scaled_mae_flag_masked', 'scaled_mae_lowinfo_masked'
FREEZE_UTC = datetime(2026, 11, 26, 6, 0, tzinfo=timezone.utc)
SESSION = f'{FAMILY}_wind_a'
STATION = (D.M, D.SOURCES, D.VERIFIER)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def savez(path, arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    Path(path).write_bytes(buf.getvalue())


def flag_edits(worlds, man):
    """world_03 (w = 2): days 0, 3, 7 of unit 20's pre target flagged; every pre-target day of the S-exposed unit of
    stratum 0 flagged; every post_near day of the first Q-exposed unit of stratum 3 flagged."""
    m = TP.masks(MASTER, 2)
    edits = dict(partial=20, all_pre=int(np.flatnonzero(m['S'][:16])[0]), all_post_near=48 + int(np.flatnonzero(m['Q'][48:])[0]))
    path = worlds / 'world_03/target_flags.npz'
    with np.load(path) as z:
        f = {k: z[k].copy() for k in z.files}
    f['pre_target'][edits['partial'], [0, 3, 7]] = True
    f['pre_target'][edits['all_pre']] = True
    f['post_near_target'][edits['all_post_near']] = True
    savez(path, f)
    man['files']['world_03/target_flags.npz'] = sha(path)
    return edits


def lowinfo_edits(worlds, man):
    """Low-information targets as the frozen builder records them, added to the three the rehearsal worlds already
    have (world_03: unit 41 post_near; world_04: unit 45 pre and unit 3 post_far). world_07 (w = 6): the pre target of the
    first Q-exposed unit of stratum 1 becomes constant (and the probe-label diagnostic of the world is recomputed with the
    builder's function); world_05: the post_near target of unit 40 keeps three distinct values; world_06: the post_far
    target of unit 7 becomes 0. Arrays, metadata and manifest entries are updated together."""
    unit_q = 16 + int(np.flatnonzero(TP.masks(MASTER, 6)['Q'][16:32])[0])
    cells = dict(world_07=[('pre', unit_q, np.full(16, 3.5, np.float32))],
                 world_05=[('post_near', 40, np.tile(np.array([1.0, 2.0, 3.0], np.float32), 6)[:16])],
                 world_06=[('post_far', 7, np.zeros(16, np.float32))])
    for world, items in cells.items():
        epath, mpath = worlds / world / 'evaluation.npz', worlds / world / 'world_metadata.json'
        with np.load(epath) as z:
            ev = {k: z[k].copy() for k in z.files}
        meta = json.loads(mpath.read_text())
        for period, unit, values in items:
            ev[period + '_target'][unit] = values
            meta['low_information_targets'].append(dict(unit_id=unit, station=meta['units'][unit]['station'], period=period))
        meta['low_information_target_windows'] = len(meta['low_information_targets'])
        savez(epath, ev)
        with np.load(worlds / world / 'C/train.npz') as z:
            value = WB.probe_label_diagnostic(z['fragments'], ev['pre_target'])
        meta['probe_label_max_abs_diff_corr'] = value
        man['probe_label_max_abs_diff_corr'][int(world.split('_')[1]) - 1] = value
        meta['evaluation_sha256'] = man['files'][f'{world}/evaluation.npz'] = sha(epath)
        mpath.write_text(json.dumps(meta))
        man['files'][f'{world}/world_metadata.json'] = sha(mpath)
    return dict(pre=('world_07', unit_q), post_near=('world_05', 40), post_far=('world_06', 7))


def wiki_evidence(root, family):
    """A synthetic Wikipedia RESULT.json and DRAWS.npz with the key set of the frozen Wikipedia analysis main()."""
    folder = root / family
    folder.mkdir(parents=True)
    rng = np.random.default_rng(zlib.crc32(family.encode()))
    keep = {}
    for metric in A.METRICS:
        for group in A.GROUPS:
            for bs in ('all16', 'batch2'):
                keep[f'{metric}__{group}__{bs}__tau'] = rng.normal(-0.02, 0.004, 10000)
    keep['scaled_mae__Z__all16__tau'][[3, 17]] = np.nan
    keep['scaled_mae__Z__all16__tau'][5] = 0.0
    savez(folder / 'DRAWS.npz', dict(sorted(keep.items())))
    wfr = json.loads(A.FREEZE_RECORD.read_text())
    points = {('Z', 'all16'): -0.021, ('Z', 'batch2'): -0.019, ('half_pooled', 'all16'): -0.022, ('half_pooled', 'batch2'): -0.018}
    pooled = {'scaled_mae': {g: {'overall': {bs: {'quantities': {'tau': {'point': points[(g, bs)]}}} for bs in ('all16', 'batch2')}}
                             for g in ('Z', 'half_pooled')}}
    (folder / 'RESULT.json').write_text(json.dumps(dict(status=D.WIKI_STATUS, family=family, analysis_script_sha256=wfr['analysis_script_sha256'],
                                                        plan_sha256=wfr['plan_sha256'], draws_file=dict(path='DRAWS.npz', sha256=sha(folder / 'DRAWS.npz')),
                                                        pooled=pooled)))
    return folder


def write_freeze(env):
    """The temporary wind-run freeze record for the current temporary design and plan."""
    wiki = env['wiki']
    pins = {fam: {k: dict(path=str(wiki / fam / n), sha256=sha(wiki / fam / n)) for k, n in (('result', 'RESULT.json'), ('draws', 'DRAWS.npz'))}
            for fam in X.FAMILIES}
    env['freeze'].write_text(json.dumps(dict(created_utc=FREEZE_UTC.isoformat(), design=dict(sha256=M.DESIGN_SHA), runner_sha256=sha(ROOT / AW.SOURCES[0]),
                                            plan_sha256=AW.PLAN_SHA, analysis_script_sha256=sha(AW.__file__), station_plan_sha256=D.PLAN_SHA,
                                            station_freeze_record=dict(sha256=sha(D.FREEZE_RECORD)),
                                            wikipedia_inputs=pins, files={p: sha(ROOT / p) for p in AW.REQUIRED_FROZEN})))


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    """Formal-marked, pinned copy of the rehearsal worlds (with the edits above); the rehearsal acquisition folder;
    temporary frozen wind design, wind plan and wind-run freeze record; the station plan and analysis marked frozen by a
    temporary station freeze record; synthetic Wikipedia evidence as the default Wikipedia folder."""
    tmp = tmp_path_factory.mktemp('wind')
    worlds = tmp / 'worlds'
    shutil.copytree(REHEARSAL / 'worlds', worlds)
    man = json.loads((worlds / 'manifest.json').read_text())
    d = json.loads(M.DESIGN.read_text())
    edits = dict(flags=flag_edits(worlds, man), low=lowinfo_edits(worlds, man))
    man.update(mode='formal', design_sha256=d['domains']['wind']['design_sha256'])
    (worlds / 'manifest.json').write_text(json.dumps(man))
    acq = REHEARSAL / 'acquisition'
    d['domains']['wind'].update(worlds=str(worlds), acquisition=str(acq))
    d['input_pins']['wind'] = dict(manifest_sha256=sha(worlds / 'manifest.json'),
                                   world_metadata_sha256={w: sha(worlds / w / 'world_metadata.json') for w in M.world_names(man)},
                                   acquisition_sha256={n: sha(acq / n) for n in ('daily.npz', 'passed_pairs.json')})
    design = tmp / 'design.json'
    design.write_text(json.dumps(d))
    plan = json.loads(AW.PLAN.read_text())
    plan['status'] = 'frozen_for_test'
    plan_path = tmp / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    wiki = tmp / 'wiki'
    for fam in X.FAMILIES:
        wiki_evidence(wiki, fam)
    saved = (M.DESIGN, M.DESIGN_SHA, AW.PLAN, AW.PLAN_SHA, AW.FREEZE_RECORD, AW.WIKI_EVIDENCE, AW.SHARED_WINDOW, D.PLAN_SHA, D.FREEZE_RECORD)
    M.DESIGN, M.DESIGN_SHA = design, sha(design)
    AW.PLAN, AW.PLAN_SHA, AW.WIKI_EVIDENCE = plan_path, sha(plan_path), wiki
    AW.SHARED_WINDOW = ('2024-08-26', '2024-12-31')          # the shared window of the 2025 rehearsal
    D.PLAN_SHA = sha(D.PLAN)
    station = tmp / 'station_freeze_record.json'
    station.write_text(json.dumps(dict(analysis_script_sha256=sha(D.__file__), plan_sha256=D.PLAN_SHA)))
    D.FREEZE_RECORD = station
    out = dict(tmp=tmp, worlds=worlds, acq=acq, design=d, wiki=wiki, edits=edits, freeze=tmp / 'freeze_record.json', station=station)
    AW.FREEZE_RECORD = out['freeze']
    write_freeze(out)
    try:
        yield out
    finally:
        M.DESIGN, M.DESIGN_SHA, AW.PLAN, AW.PLAN_SHA, AW.FREEZE_RECORD, AW.WIKI_EVIDENCE, AW.SHARED_WINDOW, D.PLAN_SHA, D.FREEZE_RECORD = saved


@pytest.fixture(autouse=True)
def station_module_is_as_it_was():
    yield
    assert (D.M, D.SOURCES, D.VERIFIER) == STATION and D.M is SM


@pytest.fixture(scope='module')
def dom(env):
    return AW.domain_inputs(M.design())


@pytest.fixture(scope='module')
def W(dom):
    return {w: AW.world_inputs(w, dom) for w in dom['worlds']}


def synth(world, model, wi, family=FAMILY):
    """Synthetic native medians: F noisy, C = F + small noise, a policy moves the control toward the target by
    group-specific shares (exposed most, siblings less, far units least; family-dependent)."""
    T = wi['targets'].astype(np.float64)

    def rng(tag):
        return np.random.default_rng(zlib.crc32(f'{family}|{world}|{tag}'.encode()))
    F = T * (1 + 0.3 * rng('F').standard_normal(T.shape)) + 1.0
    if model == 'F':
        return F.astype(np.float32)
    C = F + 0.02 * (np.abs(T) + 1.0) * rng('C').standard_normal(T.shape)
    if model == 'C':
        return C.astype(np.float32)
    z = wi['masks'][model].astype(int)
    twin = np.arange(64) ^ 1
    f = np.zeros((3, 64, 1))
    share = 0.5 if family == FAMILY else 0.4
    f[0, :, 0] = np.where(z == 1, share, np.where(z[twin] == 1, 0.2, 0.05))
    f[1:, :, 0] = np.where(z == 1, 0.1, 0.02)
    return (C + f * (T - C) + 0.002 * (np.abs(T) + 1.0) * rng(model).standard_normal(T.shape)).astype(np.float32)


def write_session(root, family, W, d, dom, nonfinite=(), gpu=None, label=AW.LABEL, swap=None):
    """The family's session as a verified run copy (RUN/out/jobs/<job>/) plus the wind verifier's record."""
    src = {k: sha(ROOT / k) for k in AW.SOURCES}
    fr = json.loads(AW.FREEZE_RECORD.read_text())
    session = f'{family}_wind_a'
    run_id = f'tpami_wind_{session}_20261128T000000_000000Z'
    run = root / run_id
    gpu = gpu or X.REQUIRED_GPU
    clock = FREEZE_UTC + timedelta(hours=1)
    jobs = M.job_list(session, d)
    order = list(range(len(jobs)))
    if swap:
        order[swap[0]], order[swap[1]] = order[swap[1]], order[swap[0]]
    times = {}
    for k in order:
        times[jobs[k]['id']] = (clock, clock + timedelta(seconds=30))
        clock += timedelta(seconds=40)
    for j in jobs:
        dd = run / 'out' / 'jobs' / j['id']
        dd.mkdir(parents=True)
        r = dict(job=j, session=session, status='passed', design_sha256=M.DESIGN_SHA, runner_sha256=src[AW.SOURCES[0]],
                 execution_core_sha256=src[AW.SOURCES[1]], adapters_sha256=src[AW.SOURCES[2]], test_mode=False,
                 worlds_manifest_sha256=dom['manifest_sha'], worlds_mode=dom['manifest']['mode'],
                 environment=dict(gpu=gpu, nvidia_smi='580.82.07, ' + gpu), elapsed_seconds=30.0,
                 started_utc=times[j['id']][0].isoformat(), finished_utc=times[j['id']][1].isoformat())
        if j['kind'] == 'gate':
            r.update(gate_passed=True, gate_rule='test', selftest=dict(equivalence=dict(max_rel=0.0)))
        else:
            wi = W[j['world']]
            r.update(training_seed=wi['seed'], initial_state_sha256='base_state_' + family)
            model = 'F' if j['kind'] == 'base_eval' else j['policy']
            if j['kind'] == 'train':
                frag, batches = M.load_policy(j['world'], dict(files=wi['files']), j['policy'])
                r.update(intended_batches=X.intended_batches(frag, batches), steps_completed=X.STEPS,
                         final_state_sha256='state_' + j['world'] + '_' + j['policy'])
                if family == 'chronos2':
                    (dd / 'audit.json').write_text(json.dumps(dict(status='passed')))
            if j['id'] in nonfinite:
                r.update(status='nonfinite', nonfinite=dict(stage='loss', step=5, value='nan'))
            else:
                med = synth(j['world'], model, wi, family)
                np.savez(dd / 'predictions.npz', median=med)
                r['predictions'] = dict(file_sha256=sha(dd / 'predictions.npz'), median_array_hash=X.array_hash(med))
        (dd / 'result.json').write_text(json.dumps(r))
    rec = dict(status='passed_session_export_verification', label=label, session=session, domain='wind', run_id=run_id, run_copy=str(run),
               bundle_zip_sha256='bb' * 32, gpu=gpu, driver='580.82.07', jobs_completed_utc=clock.isoformat(), jobs=len(jobs),
               statuses={'passed': len(jobs) - len(nonfinite)}, nonfinite_jobs=list(nonfinite), stages=len(jobs) + 1,
               chronos2_gate=dict(status='passed', clone_final_state_sha256='cc' * 32), design_sha256=M.DESIGN_SHA,
               worlds_manifest_sha256=dom['manifest_sha'], created_utc=clock.isoformat(), archive_sha256='aa' * 32, archive_bytes=1,
               parts=1, extracted_files=1, verifier_sha256=fr['files'][AW.VERIFIER])
    path = root / f'{session}_verification.json'
    path.write_text(json.dumps(rec))
    return path, run


@pytest.fixture(scope='module')
def analysis(env, dom, W, tmp_path_factory):
    """The family's analysis outside the test mode: (result, rows, keep, (record path, run), Block-1 rows)."""
    sess = write_session(tmp_path_factory.mktemp('runs'), FAMILY, W, env['design'], dom)
    result, rows, b1, keep = AW.analyze(FAMILY, sess[0])
    return result, rows, keep, sess, b1


@pytest.fixture(scope='module')
def L(W):
    return {w: {m: AW.losses_of(synth(w, m, wi), wi) for m in ('F',) + TP.POLICIES} for w, wi in W.items()}


def keyed(rows):
    return {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}


def quantity(result, metric, group, q, scope='overall'):
    return result['pooled'][metric][group][scope]['all']['quantities'][q]


# ---------------------------------------------------------------- inputs

def test_inputs_of_every_world(env, dom, W):
    assert dom['stratum_sizes'] == [8, 8, 8, 9] and len(dom['pair_rank']) == 33 and list(dom['worlds']) == [f'world_{i:02d}' for i in range(1, 9)]
    daily = ACQ.Daily.load(env['acq'] / 'daily.npz')
    for world, wi in W.items():
        meta = json.loads((env['worlds'] / world / 'world_metadata.json').read_text())
        assert wi['bridge'] is False and wi['group'] == 'a' and wi['window'] == ['2024-08-26', '2024-12-31'] and not wi['dist'].any()
        shared = np.stack([WB.arr(daily.series(s), *wi['window']) for s in wi['stations']])
        for p in range(32):                                   # the measure of the frozen acquisition code, pair by pair
            assert abs(wi['sim_bin'][p] - ACQ.weekday_removed_diff_corr(shared[2 * p], shared[2 * p + 1])) < 1e-12
            assert wi['pair_index'][2 * p] == wi['pair_index'][2 * p + 1]
        assert np.allclose(np.diag(wi['corr']), 1.0) and np.allclose(wi['corr'], wi['corr'].T)
        assert wi['scale1'].dtype == np.float32 and np.array_equal(wi['scale1'], np.mean(np.abs(np.diff(shared.astype(np.float64), axis=1)), axis=1).astype(np.float32))
        assert list(wi['control_class']) == meta['probe_control_class']
    ranks = sorted({int(g) for wi in W.values() for g in wi['pair_index']})
    assert ranks == list(range(33))                           # every passed pair is in a world of the rehearsal
    low = env['edits']['low']
    assert {(w, int(u), X.PERIODS[int(t)]) for w, wi in W.items() for t, u in zip(*np.nonzero(~wi['valid_low']))} == \
        {(low['pre'][0], low['pre'][1], 'pre'), (low['post_near'][0], 40, 'post_near'), (low['post_far'][0], 7, 'post_far'),
         ('world_03', 41, 'post_near'), ('world_04', 45, 'pre'), ('world_04', 3, 'post_far')}
    assert not W['world_03']['valid'][0, env['edits']['flags']['all_pre']] and W['world_03']['valid'].sum() == 3 * 64 - 2


def test_tampered_inputs_are_refused(env, dom, tmp_path, monkeypatch):
    wi = dict(dom)
    meta_path = env['worlds'] / 'world_02/world_metadata.json'
    original = meta_path.read_text()
    try:
        meta = json.loads(original)
        meta['units'][4]['similarity_weekday_removed'] += 1e-9
        meta['units'][5]['similarity_weekday_removed'] += 1e-9
        meta_path.write_text(json.dumps(meta))
        pins = dict(M.STATE['pins'], world_metadata_sha256=dict(M.STATE['pins']['world_metadata_sha256'], world_02=sha(meta_path)))
        monkeypatch.setitem(M.STATE, 'pins', pins)
        monkeypatch.setitem(M.STATE['manifest']['files'], 'world_02/world_metadata.json', sha(meta_path))
        with pytest.raises(RuntimeError, match='Shared-window measure differs'):
            AW.world_inputs('world_02', wi)
        meta = json.loads(original)
        meta['low_information_targets'].append(dict(unit_id=3, station=meta['units'][3]['station'], period='pre'))
        meta_path.write_text(json.dumps(meta))
        monkeypatch.setitem(M.STATE, 'pins', dict(pins, world_metadata_sha256=dict(pins['world_metadata_sha256'], world_02=sha(meta_path))))
        with pytest.raises(RuntimeError, match='Low-information targets differ'):
            AW.world_inputs('world_02', wi)
        meta = json.loads(original)
        meta['probe_control_class'][9] = 'wind' if meta['probe_control_class'][9] == 'solar' else 'solar'
        meta_path.write_text(json.dumps(meta))
        monkeypatch.setitem(M.STATE, 'pins', dict(pins, world_metadata_sha256=dict(pins['world_metadata_sha256'], world_02=sha(meta_path))))
        with pytest.raises(RuntimeError, match='Control class'):
            AW.world_inputs('world_02', wi)
    finally:
        meta_path.write_text(original)
    monkeypatch.undo()                                        # the pins of the fixture again
    assert AW.world_inputs('world_02', AW.domain_inputs(M.design()))['world'] == 'world_02'
    other = tmp_path / 'acq'
    shutil.copytree(env['acq'], other)
    (other / 'passed_pairs.json').write_text((other / 'passed_pairs.json').read_text() + ' ')
    d = json.loads(json.dumps(env['design']))
    d['domains']['wind']['acquisition'] = str(other)
    with pytest.raises(RuntimeError, match='not the file the worlds were built from'):
        AW.domain_inputs(d)
    d = json.loads(json.dumps(env['design']))
    d['input_pins']['wind']['acquisition_sha256']['daily.npz'] = '0' * 64
    with pytest.raises(RuntimeError, match='differs from its pin'):
        AW.domain_inputs(d)
    AW.domain_inputs(M.design())                              # the loaders point at the pinned worlds again


# ---------------------------------------------------------------- records and metrics

def test_records_equal_the_frozen_scorer(analysis, W, L):
    result, rows, *_ = analysis
    by = keyed(rows)
    assert result['record_count'] == len(rows) == len(by) and all(r['label'] == AW.LABEL and r['batch'] == 'a' for r in rows)
    assert {r['metric'] for r in rows} == set(AW.METRICS) and len(AW.METRICS) == 5
    n = 0
    for world, wi in W.items():
        for metric in ('scaled_mae', 'mae', 'scaled_mae_lag1'):
            for pol in TP.POLICIES[1:]:
                for scope in A.scopes_of(pol, wi['w']):
                    ref = S.record({m: L[world][m][metric] for m in ('F', pol, 'C')}, pol, 'C', wi['masks'][pol], wi['w'], scope)
                    got = by[(world, metric, pol, scope)]
                    assert all(got[k] == v for k, v in ref.items()), (world, metric, pol, scope)
                    n += 1
    assert n == 3 * 8 * (6 * 5 + 3)
    wi = W['world_02']                                        # the lag-1 metric divides by the stored scale
    med = synth('world_02', 'Z', wi)
    assert np.array_equal(L['world_02']['Z']['scaled_mae_lag1'], B1S.native_losses(med, wi['targets'], wi['ev']['scale_lag1_fixed_pre_context'])['scaled_mae'])
    assert result['max_identity_residual'] < 1e-12 and result['composition_identity']['max_residual_by_batch_set']['all'] < 1e-12


def test_low_information_metric(analysis, env, W, L):
    result, rows, *_ = analysis
    by = keyed(rows)
    low = env['edits']['low']
    world, unit = low['pre']
    wi = W[world]
    assert np.isnan(L[world]['Q'][LOW][0, unit]) and np.isfinite(L[world]['Q']['scaled_mae'][0, unit])
    ok = wi['valid_low']
    assert np.array_equal(L[world]['Q'][LOW][ok], L[world]['Q']['scaled_mae'][ok]) and int((~ok).sum()) == 1
    for pol in TP.POLICIES[1:]:                               # the rows are record_subset with the low-information mask
        for scope in A.scopes_of(pol, wi['w']):
            got = by[(world, LOW, pol, scope)]
            in_scope = np.isin(S.STRATA_LAYOUT, S.scope_strata(pol, wi['w'], scope))
            losses = {m: L[world][m]['scaled_mae'] for m in ('F', pol, 'C')}
            if ok[:, in_scope].all():
                ref = S.record(losses, pol, 'C', wi['masks'][pol], wi['w'], scope)
                assert got['unit_periods_left_out'] == 0
            else:
                ref = D.record_subset(losses, pol, 'C', wi['masks'][pol], wi['w'], scope, ok)
                assert got['unit_periods_left_out'] == 1
            assert all(got[k] == v for k, v in ref.items()), (pol, scope)
    q = by[(world, LOW, 'Q', 'stratum_1')]                    # the exposed unit without a loss leaves the exposed mean
    delta = L[world]['Q']['scaled_mae'][0] - L[world]['C']['scaled_mae'][0]
    exposed = np.flatnonzero((wi['masks']['Q'] == 1) & (wi['strata'] == 1))
    assert unit in exposed and q['n_exposed'] == 3 and abs(q['tau'] - delta[[u for u in exposed if u != unit]].mean()) < 1e-12
    assert q['tau'] != by[(world, 'scaled_mae', 'Q', 'stratum_1')]['tau']
    clean = 'world_01'                                        # a world without such a target: the rows equal the scaled-MAE rows
    for pol in ('Z', 'T'):
        a, b = by[(clean, LOW, pol, 'overall')], by[(clean, 'scaled_mae', pol, 'overall')]
        assert all(a[k] == b[k] for k in b if k not in ('metric',))
    assert result['lowinfo_masking']['unit_periods_without_loss'] == 6
    assert result['lowinfo_masking']['per_world'][world] == dict(unit_periods_without_loss=[['pre', unit]])
    assert result['lowinfo_masking']['per_world']['world_01'] == dict(unit_periods_without_loss=[])
    assert quantity(result, LOW, 'Q', 'tau')['point'] != quantity(result, 'scaled_mae', 'Q', 'tau')['point']
    assert quantity(result, LOW, 'Z', 'sigma_T_far')['point'] != quantity(result, 'scaled_mae', 'Z', 'sigma_T_far')['point']   # post_far unit of world_06


def test_flag_masked_metric_is_the_station_metric(analysis, env, W, L):
    result, rows, *_ = analysis
    by = keyed(rows)
    wi = W['world_03']
    station_rows = keyed(D.world_records(FAMILY, 'world_03', wi, L['world_03']))
    for key, ref in station_rows.items():
        assert all(by[key][k] == v or (v != v and by[key][k] != by[key][k]) for k, v in ref.items()), key
    e = env['edits']['flags']
    assert by[('world_03', FLAG, 'S', 'stratum_0')]['tau'] is None and by[('world_03', FLAG, 'S', 'overall')]['unit_periods_left_out'] == 2
    flagged = sum(int(wi_['flags'].sum()) for wi_ in W.values())      # the rehearsal worlds carry flagged days of their own
    assert result['flag_masking']['flagged_target_days'] == flagged >= 3 + 16 + 16
    assert result['flag_masking']['unit_periods_without_loss'] == sum(int((~wi_['valid']).sum()) for wi_ in W.values()) >= 2
    per = result['flag_masking']['per_world']['world_03']                          # the shape of the station result
    assert sorted(per['unit_periods_without_loss']) == sorted([['pre', e['all_pre']], ['post_near', e['all_post_near']]])
    assert per['flagged_target_days'] == {p: int(W['world_03']['flags'][t].sum()) for t, p in enumerate(X.PERIODS)}
    assert sum(sum(v['flagged_target_days'].values()) for v in result['flag_masking']['per_world'].values()) == result['flag_masking']['flagged_target_days']


def test_pooled_points_and_draws(analysis, W, L):
    result, rows, keep, *_ = analysis
    worlds = list(W)
    for pol in ('Q', 'Z'):
        tau = []
        for w in worlds:
            delta = L[w][pol]['scaled_mae'][0] - L[w]['C']['scaled_mae'][0]
            z = W[w]['masks'][pol]
            tau.append(np.mean([delta[(W[w]['strata'] == k) & (z == 1)].mean() for k in range(4)]))
        assert abs(quantity(result, 'scaled_mae', pol, 'tau')['point'] - np.mean(tau)) < 1e-12
        idx = np.random.default_rng(np.random.SeedSequence([MASTER, 40])).integers(0, 8, size=(10000, 8))
        draws = np.asarray(tau)[idx].mean(axis=1)
        assert np.allclose(keep[f'scaled_mae__{pol}__all__tau'], draws, rtol=0, atol=1e-12)
        assert np.allclose(quantity(result, 'scaled_mae', pol, 'tau')['interval'], np.quantile(draws, [0.025, 0.975]), rtol=0, atol=1e-12)
    assert result['bootstrap']['seed_sequence'] == [MASTER, 40] and 'calendar' in result['bootstrap']['reading']
    assert str(keep['label']) == AW.LABEL and all(v.shape == (10000,) for k, v in keep.items() if k != 'label')
    assert set(result['pooled']) == set(AW.METRICS) and set(result['pooled']['scaled_mae']) == set(A.GROUPS)
    assert set(result['T_unexposed_strata']) == set(AW.METRICS) and set(result['saturation_contrasts']) == set(AW.METRICS)


def test_bins_have_no_distance_covariate_and_use_the_shared_window_measure(analysis, W, L):
    result, *_ = analysis
    for metric in AW.METRICS:
        assert set(result['bins'][metric]) == set(A.TREATED)
        for pol, by_set in result['bins'][metric].items():
            assert 'distance_covariate' not in by_set['all'] and ('exposure_mapping_covariate' in by_set['all']) == (pol not in A.HALF)
    worlds, twin = list(W), np.arange(64) ^ 1                 # bin means of the exposed units under Q, by hand
    sums, counts = np.zeros(3), np.zeros(3)
    for w in worlds:
        delta = L[w]['Q']['scaled_mae'][0] - L[w]['C']['scaled_mae'][0]
        for u in np.flatnonzero(W[w]['masks']['Q'] == 1):
            b = A.bin_index(W[w]['sim_bin'][u // 2])
            sums[b] += delta[u]; counts[b] += 1
    bins = result['bins']['scaled_mae']['Q']['all']['bins']
    for b, label in enumerate(A.BINS):
        assert bins[label]['n_exposed'] == counts[b]
        if counts[b]:
            assert abs(bins[label]['tau']['point'] - sums[b] / counts[b]) < 1e-12
    low_bins = result['bins'][LOW]['Q']['all']['bins']        # the low-information view leaves the unit without a loss out
    without = sum(int(((W[w]['masks']['Q'] == 1) & ~W[w]['valid_low'][0]).sum()) for w in worlds)
    assert without >= 1 and sum(low_bins[l]['n_exposed'] for l in A.BINS) == sum(bins[l]['n_exposed'] for l in A.BINS) - without


# ---------------------------------------------------------------- pair-cluster bootstrap

def test_pair_cluster_draws_follow_the_plan_generator(dom):
    sizes = dom['stratum_sizes']
    cm = AW.pair_cluster_index(MASTER, sizes)
    rng = np.random.default_rng(np.random.SeedSequence([MASTER, 42]))
    offsets = [0, 8, 16, 24]
    for b in range(25):
        row = np.zeros(33)
        for s in range(4):
            for j in rng.integers(0, sizes[s], size=sizes[s]):
                row[offsets[s] + j] += 1
        assert np.array_equal(cm[b], row)
    assert cm.shape == (10000, 33) and all(np.array_equal(cm[:, o:o + n].sum(axis=1), np.full(10000, n)) for o, n in zip(offsets, sizes))
    plan = json.loads(AW.PLAN.read_text())['pair_cluster_bootstrap']
    assert 'SeedSequence([3232593668, 42])' in plan['generator'] and 'for s = 0, 1, 2, 3 in turn' in plan['generator']


def test_pair_cluster_bootstrap(analysis, dom, W, L):
    result, *_ = analysis
    worlds = list(W)
    out = result['pair_cluster_bootstrap']
    assert out['pairs'] == dict(P=33, per_stratum=[8, 8, 8, 9], in_a_world=33, rule=out['pairs']['rule']) and out['generator']['seed_sequence'] == [MASTER, 42]
    assert set(out['quantities']) == set(D.SPATIAL_GROUPS) and 'sigma_far' not in out['quantities']['half_pooled']
    cm = AW.pair_cluster_index(MASTER, dom['stratum_sizes'])
    cidx = {w: W[w]['pair_index'] for w in worlds}
    ones = np.ones((1, 33))
    for group in D.SPATIAL_GROUPS:                            # all weights 1: the main point estimates
        got = D.spatial_group(L, W, worlds, group, cidx, np.ones((1, 8)), ones)
        for q, v in got.items():
            main = quantity(result, 'scaled_mae', group, q)['point']
            assert abs(v[0] - main) < 1e-12, (group, q)
            assert out['quantities'][group][q]['point'] == main if q in D.SPATIAL_QUANTITIES else True
    twin = np.arange(64) ^ 1                                  # weighted means by hand for a few draws, policy Q
    draws = D.spatial_group(L, W, worlds, 'Q', cidx, np.ones((10000, 8)), cm)
    for b in (0, 1, 7, 4242, 9999):
        per = dict(tau=[], sigma_sib=[], sigma_far=[])
        for w in worlds:
            wi = W[w]
            delta = L[w]['Q']['scaled_mae'][0] - L[w]['C']['scaled_mae'][0]
            z = wi['masks']['Q']
            weight = cm[b][wi['pair_index']]
            groups = dict(tau=z == 1, sigma_sib=(z == 0) & (z[twin] == 1), sigma_far=(z == 0) & (z[twin] == 0))
            for q, sel in groups.items():
                parts = [np.sum(weight[m] * delta[m]) / weight[m].sum() for k in range(4) for m in [sel & (wi['strata'] == k)] if weight[m].sum() > 0]
                if parts:
                    per[q].append(np.mean(parts))
        tau, sib, far = (np.mean(per[q]) for q in ('tau', 'sigma_sib', 'sigma_far'))
        assert abs(draws['tau'][b] - tau) < 1e-12 and abs(draws['sigma_sib'][b] - sib) < 1e-12 and abs(draws['sigma_far'][b] - far) < 1e-12
        assert abs(draws['sib_minus_far_over_tau'][b] - (sib - far) / tau) < 1e-10
    q = out['quantities']['Q']['lambda_sib']
    ok = np.isfinite(draws['lambda_sib'])
    assert np.allclose(q['interval'], np.quantile(draws['lambda_sib'][ok], [0.025, 0.975]), rtol=0, atol=1e-12) and q['draws_dropped'] == int((~ok).sum())
    assert q['interval'] != quantity(result, 'scaled_mae', 'Q', 'lambda_sib')['interval']      # another source of variation than the worlds


# ---------------------------------------------------------------- control class

def class_tau(world, wi, L, pol, cls, period=0, group='exposed'):
    delta = L[world][pol]['scaled_mae'][period] - L[world]['C']['scaled_mae'][period]
    z, twin = wi['masks'][pol], np.arange(64) ^ 1
    sel = dict(exposed=z == 1, unexposed=z == 0, sib=(z == 0) & (z[twin] == 1), far=(z == 0) & (z[twin] == 0))[group] & (wi['control_class'] == cls)
    strata = S.scope_strata(pol, wi['w'])
    if group in ('sib', 'far') and not all(((wi['strata'] == k) & sel).any() for k in strata) and \
            not all((((wi['strata'] == k) & (sel | (wi['control_class'] != cls))) & dict(sib=(z == 0) & (z[twin] == 1), far=(z == 0) & (z[twin] == 0))[group]).any() for k in strata):
        return None
    parts = [delta[(wi['strata'] == k) & sel].mean() for k in strata if ((wi['strata'] == k) & sel).any()]
    return float(np.mean(parts)) if parts else None


def test_control_class_contrast_and_sensitivity(analysis, W, L):
    result, *_ = analysis
    cc = result['control_class']
    worlds = list(W)
    assert cc['classes'] == ['wind', 'solar'] and set(cc['contrast']['groups']) == set(A.GROUPS) == set(cc['sensitivity']['groups'])
    for pol, q, group, period in (('Z', 'tau', 'exposed', 0), ('Q', 'tau', 'exposed', 0), ('Z', 'sigma_X', 'unexposed', 0), ('Q', 'sigma_T_near', 'exposed', 1),
                                  ('R', 'sigma_XT_far', 'unexposed', 2)):
        values = {c: [v for w in worlds for v in [class_tau(w, W[w], L, pol, c, period, group)] if v is not None] for c in ('wind', 'solar')}
        entry = cc['contrast']['groups'][pol][q]
        for c in ('wind', 'solar'):
            assert abs(entry[c]['point'] - np.mean(values[c])) < 1e-12, (pol, q, c)
        assert abs(entry['wind_minus_solar']['point'] - (np.mean(values['wind']) - np.mean(values['solar']))) < 1e-12
    assert 'sigma_far' not in cc['contrast']['groups']['Z'] and 'sigma_far' in cc['contrast']['groups']['Q']
    idx = np.random.default_rng(np.random.SeedSequence([MASTER, 40])).integers(0, 8, size=(10000, 8))   # the interval uses the main draws
    per = {c: np.array([class_tau(w, W[w], L, 'Z', c) for w in worlds]) for c in ('wind', 'solar')}
    diff = per['wind'][idx].mean(axis=1) - per['solar'][idx].mean(axis=1)
    assert np.allclose(cc['contrast']['groups']['Z']['tau']['wind_minus_solar']['interval'], np.quantile(diff, [0.025, 0.975]), rtol=0, atol=1e-12)
    sens = cc['sensitivity']['groups']                         # the sensitivity is the wind-control side, every quantity and scope
    assert sens['Z']['overall']['quantities']['tau']['point'] == cc['contrast']['groups']['Z']['tau']['wind']['point']
    assert set(sens['Q']) == set(A.SCOPES) | {'unit_counts'} and 'lambda_sib' in sens['Q']['overall']['quantities'] and 'recovery_G' in sens['Q']['overall']['quantities']
    n_wind = sum(int(((W[w]['masks']['Z'] == 1) & (W[w]['control_class'] == 'wind')).sum()) for w in worlds)
    assert sens['Z']['unit_counts']['Z']['n_exposed'] == n_wind and 0 < n_wind < 8 * 32
    assert sens['T']['overall']['quantities']['tau']['draws_dropped'] >= 0 and sens['half_pooled']['unit_counts'].keys() == {'Z', 'Z_complement', 'R'}
    for w in worlds:
        units = cc['counts'][w]['units']
        table = cc['counts'][w]['by_stratum']
        assert [units['wind'][k] for k in range(4)] == [t['wind_units'] for t in table] and [units['solar'][k] for k in range(4)] == [t['solar_units'] for t in table]
        assert all(t['mixed_pairs'] == 0 for t in table)


# ---------------------------------------------------------------- cross-domain, diagnostics, summary

def test_tau_ratio_with_synthetic_wikipedia_draws(analysis, env):
    result, rows, keep, *_ = analysis
    with np.load(env['wiki'] / FAMILY / 'DRAWS.npz') as z:
        wiki = z['scaled_mae__Z__all16__tau']
    r = result['cross_domain']['tau_ratio']['Z']['wikipedia_all16']
    mine = keep['scaled_mae__Z__all__tau']
    assert abs(r['point'] - quantity(result, 'scaled_mae', 'Z', 'tau')['point'] / -0.021) < 1e-15 and r['wikipedia_draws_undefined_or_zero'] == 3
    ratio = mine / np.where(wiki == 0, np.nan, wiki)
    assert np.allclose(keep['scaled_mae__Z__all__tau_over_wikipedia_all16'], ratio, equal_nan=True) and r['draws_dropped'] == 3
    assert set(result['cross_domain']['primary']) == {'Q', 'L', 'S', 'T'} and result['cross_domain']['tau_ratio_inputs']['result']['sha256'] == sha(env['wiki'] / FAMILY / 'RESULT.json')


def test_diagnostics(analysis, env, W):
    result, *_ = analysis
    diag = result['diagnostics']
    man = json.loads((env['worlds'] / 'manifest.json').read_text())
    for i, (world, wi) in enumerate(W.items()):
        with np.load(env['worlds'] / world / 'C/train.npz') as z:
            value = WB.probe_label_diagnostic(z['fragments'], wi['ev']['pre_target'])
        got = diag['reserve_probe_correlation'][world]['max_abs_first_difference_correlation']
        assert abs(got - value) < 1e-12 and abs(got - man['probe_label_max_abs_diff_corr'][i]) < 1e-12
        m = diag['similarity_measures'][world]
        assert len(m) == 32 and all(x['weekday_removed_measure'] == wi['sim_bin'][x['pair_id']] and x['stratification_similarity'] == wi['sim_strat'][x['pair_id']] for x in m)
        zero = diag['zero_day_share'][world]
        assert len(zero['units']) == 64 and all(max(s['train_early_history_eval'], s['train_internal_pre_context_eval']) > 0.1 for s in zero['above_0_1'])
        assert len(zero['above_0_1']) == sum(max(s.values()) > 0.1 for s in wi['zero_day_share'])
    assert sum(v['pairs'] for v in diag['strata_by_measure']['all'].values()) == 8 * 32


def test_result_summary_and_engineering(analysis, env, W):
    result, rows, keep, sess, b1 = analysis
    assert result['status'] == AW.STATUS and result['test_mode'] is False and result['label'] == 'non-blind supplementary domain' and result['confirmatory'] == 'none'
    assert result['domain'] == 'wind' and result['family'] == FAMILY and result['freeze_before_first_job'] is True and result['p_values'] is None
    assert result['worlds']['W'] == 8 and result['worlds']['layout'] == 'pairs_32' and result['worlds']['pinned'] is True and result['worlds']['mode'] == 'formal'
    assert result['batch_sets'] == dict(all=list(W)) and result['sources'] == {k: sha(ROOT / k) for k in AW.SOURCES}
    assert result['acquisition']['daily.npz']['pinned'] is True and result['acquisition']['passed_pairs.json']['sha256'] == sha(env['acq'] / 'passed_pairs.json')
    eng = result['engineering'][SESSION]
    assert eng['jobs'] == 74 and eng['passed'] == 74 and eng['gpus'] == [X.REQUIRED_GPU] and eng['repeats'][0]['bitwise_identical_predictions'] is True
    plan = json.loads(AW.PLAN.read_text())
    items = [k for k in plan['map_of_analysis_preregistered'] if k != 'source']
    assert [k for k in result['analysis_map'] if k != 'not_applicable'] == items and len(items) == 13
    assert result['analysis_map']['not_applicable'] == plan['not_applicable']
    for absent in ('spatial_bootstrap', 'hemispheres', 'control_bridge'):
        assert absent not in result
    assert set(result['block1_analysis']) == {'all'} == set(result['block1_analysis_lag1']) and result['block1_analysis']['all']['worlds_used'] == list(W)
    assert all(r['label'] == AW.LABEL for part in b1.values() for table in part for r in table)
    assert result['station_plan_notes'] == D.PLAN_NOTES and result['station_analysis_script_sha256'] == sha(D.__file__)
    json.dumps(result, allow_nan=False)


def test_nonfinite_jobs_are_left_out(env, dom, W, tmp_path):
    bad = (f'train_{FAMILY}_wind_world_02_Q', f'train_{FAMILY}_wind_world_05_C')
    path, _ = write_session(tmp_path, FAMILY, W, env['design'], dom, nonfinite=bad)
    result, rows, b1, keep = AW.analyze(FAMILY, path)
    by = keyed(rows)
    assert by[('world_02', 'scaled_mae', 'Q', 'overall')]['defined'] is False and by[('world_05', LOW, 'Z', 'overall')]['defined'] is False
    q = result['pooled']['scaled_mae']['Q']['overall']['all']
    assert sorted(q['records_excluded_nonfinite']) == ['world_02', 'world_05'] and q['quantities']['tau']['point'] is not None
    assert result['block1_analysis']['all']['worlds_excluded'] == ['world_05']
    assert result['control_class']['contrast']['groups']['Q']['tau']['wind']['point'] is not None
    assert result['pair_cluster_bootstrap']['quantities']['Q']['tau']['interval'] is not None
    json.dumps(result, allow_nan=False)


# ---------------------------------------------------------------- refusals

def test_refusals(analysis, env, dom, W, tmp_path, monkeypatch):
    _, _, _, (path, run), _ = analysis
    rec = json.loads(path.read_text())

    def record(**changes):
        p = tmp_path / f'rec_{len(list(tmp_path.iterdir()))}.json'
        p.write_text(json.dumps(dict(rec, **changes)))
        return p
    with pytest.raises(RuntimeError, match='label of the domain'):
        AW.analyze(FAMILY, record(label=None))
    with pytest.raises(RuntimeError, match='missing, failed or from another verifier'):
        AW.analyze(FAMILY, record(verifier_sha256=sha(ROOT / D.VERIFIER)))             # a record of the station verifier
    with pytest.raises(RuntimeError, match='missing, failed or from another verifier'):
        AW.analyze(FAMILY, record(domain='ghcn'))
    with pytest.raises(RuntimeError, match='outside the allowed models'):
        AW.analyze(FAMILY, record(gpu='Tesla T4'))
    with pytest.raises(RuntimeError, match='GPU differs from the GPU of the session'):
        AW.analyze(FAMILY, record(gpu='NVIDIA A100-SXM4-80GB'))
    with pytest.raises(RuntimeError, match='missing, failed or from another verifier'):
        AW.analyze('tirex', path)                                                       # the record of another family's session
    swapped, _ = write_session(tmp_path / 'swap', FAMILY, W, env['design'], dom, swap=(10, 11))
    with pytest.raises(RuntimeError, match='not in frozen order'):
        AW.analyze(FAMILY, swapped)
    job = run / 'out/jobs' / f'train_{FAMILY}_wind_world_03_L'
    original = (job / 'result.json').read_text()
    for change, message in ((dict(test_mode=True), 'Test-mode record'), (dict(runner_sha256=sha(ROOT / D.SOURCES[0])), 'Job ran other sources'),
                            (dict(worlds_mode='rehearsal'), 'Job ran other worlds'), (dict(training_seed=1), 'Training seed differs')):
        (job / 'result.json').write_text(json.dumps(dict(json.loads(original), **change)))
        with pytest.raises(RuntimeError, match=message):
            AW.analyze(FAMILY, path)
    (job / 'result.json').write_text(original)
    with pytest.raises(RuntimeError, match='only in the test mode'):
        AW.analyze(FAMILY, path, wiki_dir=env['wiki'] / FAMILY)
    with pytest.raises(RuntimeError, match='only in the pilot test mode'):
        AW.analyze(FAMILY, path, worlds_dir=env['worlds'])
    monkeypatch.setattr(AW, 'SHARED_WINDOW', ('2025-08-26', '2025-12-31'))             # outside the test mode the window is the plan's
    with pytest.raises(RuntimeError, match='Shared window differs from the plan'):
        AW.analyze(FAMILY, path)


def test_the_station_analysis_must_be_frozen(analysis, env, monkeypatch):
    _, _, _, (path, _), _ = analysis
    monkeypatch.setattr(D, 'PLAN_SHA', None)
    with pytest.raises(RuntimeError, match='station analysis plan is not frozen'):
        AW.analyze(FAMILY, path)
    monkeypatch.undo()
    station = json.loads(env['station'].read_text())
    env['station'].write_text(json.dumps(dict(station, analysis_script_sha256='0' * 64)))
    try:
        with pytest.raises(RuntimeError, match='Station analysis differs from the station freeze record'):
            AW.analyze(FAMILY, path)
    finally:
        env['station'].write_text(json.dumps(station))
    fr = json.loads(env['freeze'].read_text())
    try:
        env['freeze'].write_text(json.dumps(dict(fr, station_plan_sha256='0' * 64)))
        with pytest.raises(RuntimeError, match='Station plan differs from the pin'):
            AW.analyze(FAMILY, path)
        env['freeze'].write_text(json.dumps(dict(fr, files={k: v for k, v in fr['files'].items() if k != AW.STATION_ANALYSIS})))
        with pytest.raises(RuntimeError, match='lacks a file the analysis depends on'):
            AW.analyze(FAMILY, path)
        env['freeze'].write_text(json.dumps(dict(fr, analysis_script_sha256='0' * 64)))
        with pytest.raises(RuntimeError, match='Analysis script differs from the freeze record'):
            AW.analyze(FAMILY, path)
    finally:
        env['freeze'].write_text(json.dumps(fr))
    monkeypatch.setattr(AW, 'PLAN_SHA', None)
    with pytest.raises(RuntimeError, match='not frozen'):
        AW.analyze(FAMILY, path)


def test_worlds_must_be_pinned_formal_and_from_the_frozen_design(env, monkeypatch):
    d = json.loads(json.dumps(env['design']))
    man_path = env['worlds'] / 'manifest.json'
    original = man_path.read_text()
    try:
        man = json.loads(original)
        man['design_sha256'] = '7597cfd5c405c6f7b060c3d89ed675a195e780161fecc86d784a15126cfee487'
        man_path.write_text(json.dumps(man))
        d['input_pins']['wind']['manifest_sha256'] = sha(man_path)
        with pytest.raises(RuntimeError, match='not built from the frozen wind design'):
            AW.domain_inputs(d)
    finally:
        man_path.write_text(original)
    d = json.loads(json.dumps(env['design']))
    d['input_pins']['wind'] = None
    with pytest.raises(RuntimeError, match='not pinned'):
        AW.domain_inputs(d)
    monkeypatch.setattr(X, 'TEST_MODE', True)                 # the test mode accepts the rehearsal folders as they are
    monkeypatch.setattr(AW, 'SHARED_WINDOW', ('2025-08-26', '2025-12-31'))
    dom = AW.domain_inputs(json.loads(AW.M.DESIGN.read_text()), REHEARSAL / 'worlds', REHEARSAL / 'acquisition')
    assert dom['manifest']['mode'] == 'rehearsal' and dom['pins'] is None and AW.world_inputs('world_08', dom)['w'] == 7
    assert AW.status_name() == AW.TEST_STATUS
    monkeypatch.undo()
    AW.domain_inputs(M.design())


# ---------------------------------------------------------------- outputs and the cross-family mode

def test_main_writes_outputs_once_and_cross_family(env, dom, W, tmp_path):
    root = tmp_path / 'results'
    for fam in (FAMILY, 'tirex'):
        path, _ = write_session(tmp_path / ('runs_' + fam), fam, W, env['design'], dom)
        AW.main(['--family', fam, '--verification', str(path), '--out-dir', str(root / fam)])
    folder = root / FAMILY
    res = json.loads((folder / 'RESULT.json').read_text())
    assert res['label'] == AW.LABEL and res['draws_file']['sha256'] == sha(folder / 'DRAWS.npz')
    names = {'RESULT.json', 'RECORDS.csv', 'DRAWS.npz', 'BLOCK1_RECORDS.csv', 'BLOCK1_PAIRS.csv', 'BLOCK1_RECORDS_LAG1.csv', 'BLOCK1_PAIRS_LAG1.csv'}
    assert {p.name for p in folder.iterdir()} == names
    for name in names - {'RESULT.json', 'DRAWS.npz'}:         # every table carries the label
        rows = list(csv.DictReader((folder / name).open()))
        assert rows and all(r['label'] == AW.LABEL for r in rows), name
    with np.load(folder / 'DRAWS.npz', allow_pickle=False) as z:
        assert str(z['label']) == AW.LABEL and 'scaled_mae__Z__all__tau_over_wikipedia_batch2' in z.files
    with pytest.raises(RuntimeError, match='runs once'):
        AW.main(['--family', FAMILY, '--verification', str(path), '--out-dir', str(folder)])
    AW.main(['cross-family', '--families', FAMILY, 'tirex', '--metrics', 'scaled_mae', LOW, '--results-root', str(root)])
    cf = json.loads((root / 'CROSS_FAMILY_v01.json').read_text())
    assert cf['label'] == AW.LABEL and cf['domain'] == 'wind' and cf['worlds'] == list(W) and cf['bootstrap']['seed_sequence'] == [MASTER, 40]
    assert all(v['max_relative_point_difference'] <= 1e-12 and v['intervals_identical'] and v['tau_ratio_identical'] for v in cf['consistency_with_family_results'].values())
    d = cf['paired_differences'][f'{FAMILY}-tirex']['scaled_mae']['Q']['lambda_sib']
    other = json.loads((root / 'tirex/RESULT.json').read_text())
    assert abs(d['point'] - (quantity(res, 'scaled_mae', 'Q', 'lambda_sib')['point'] - quantity(other, 'scaled_mae', 'Q', 'lambda_sib')['point'])) < 1e-12
    assert LOW in cf['paired_differences'][f'{FAMILY}-tirex'] and 'wikipedia_all16' in cf['tau_ratio_paired_differences'][f'{FAMILY}-tirex']['Z']
    with pytest.raises(RuntimeError, match='Cross-family output exists'):
        AW.main(['cross-family', '--families', FAMILY, 'tirex', '--results-root', str(root)])
    (root / 'tirex/RECORDS.csv').write_text((root / 'tirex/RECORDS.csv').read_text().replace(AW.LABEL, 'other label', 1))
    with pytest.raises(RuntimeError, match='without the label'):
        AW.cross_family([FAMILY, 'tirex'], results_root=root)


# ---------------------------------------------------------------- the project's own files

def test_constants_match_the_plan_and_the_design():
    plan = json.loads((ROOT / 'protocol/wind_analysis_plan_v01.json').read_text())
    design = json.loads((ROOT / 'protocol/wind_design_v01.json').read_text())
    assert AW.MASTER == design['master_seed'] == 3232593668 and f'SeedSequence([{AW.MASTER}, 40])' in plan['bootstrap']['generator']
    assert AW.PAIR_KEY == 42 and AW.MAIN_KEY == 40 and AW.DRAWS == 10000
    assert set(plan['metrics']) == set(AW.METRICS) and AW.METRICS[-1] == 'scaled_mae_lowinfo_masked' and AW.METRICS[:4] == D.METRICS
    source = (ROOT / 'scripts/analyze_tpami_wind_v01.py').read_text()   # the fixtures replace some module constants while they are active
    assert '2025-08-26..2025-12-31' in plan['metrics']['scaled_mae'] and "\nSHARED_WINDOW = ('2025-08-26', '2025-12-31') " in source
    assert plan['base_plan']['sha256'] == A.PLAN_SHA and plan['analysis_script'].startswith('scripts/analyze_tpami_wind_v01.py')
    assert all(q in plan['control_class']['contrast'] for q in AW.CONTRAST_QUANTITIES if q != 'tau') and 'wind minus solar' in plan['control_class']['contrast']
    assert AW.LABEL in plan['label'] and plan['confirmatory'] == 'none'
    assert set(AW.REQUIRED_FROZEN) >= {AW.VERIFIER, AW.STATION_ANALYSIS, 'scripts/acquire_wind_v01.py', 'scripts/prepare_wind_worlds_v01.py',
                                       'protocol/wind_design_v01.json', 'protocol/tpami_domain_analysis_plan_v01.json'}
    assert all((ROOT / p).is_file() for p in AW.REQUIRED_FROZEN)
    record = json.loads((ROOT / 'protocol/wind_freeze_record_v01.json').read_text())
    assert all(sha(ROOT / p) == record['code_files'][p] for p in AW.WIND_CODE)
    if not (ROOT / 'protocol/wind_runs_freeze_record_v01.json').exists():
        assert source.count('\nPLAN_SHA = None ') == 1 and plan['status'] == 'draft_not_frozen'


def test_wind_names_swaps_and_restores():
    with AW.wind_names():
        assert D.M is M and D.SOURCES == AW.SOURCES and D.VERIFIER == AW.VERIFIER
    assert (D.M, D.SOURCES, D.VERIFIER) == STATION
    with pytest.raises(KeyError):
        with AW.wind_names():
            raise KeyError('inside')
    assert (D.M, D.SOURCES, D.VERIFIER) == STATION
