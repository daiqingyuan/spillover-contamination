"""Tests of the scoring script and the comparison script of the station-domain predictions
(scripts/score_gradpred_domain_v01.py, scripts/analyze_gradpred_domain_v01.py), on the formal-marked copy of the GHCN
2020 rehearsal worlds and the synthetic forecasts of the domain-analysis tests (scripts/test_analyze_tpami_domain_v01.py,
whose fixtures are reused): no model, no GPU, no formal data.

The unit tests check the scoring against the frozen analysis, the records left out, the binding, the choice of jobs and
the reading of runs. The chain tests run the whole procedure for four families: training sessions and their frozen
analyses (RESULT.json), emulation runs of the three sessions of the domain with input checks, the archive written by the
scoring script, the registration, and the comparison. Only the freeze records of the later scripts are stand-ins (their
check is tested in scripts/test_freeze_gradpred_domain_later_v01.py); every other step runs as in a formal run."""
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
import copy, hashlib, io, json, shutil, sys, tarfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from test_analyze_tpami_domain_v01 import env, dom, W, analysis, synth, write_sessions, DOMAIN, FAMILY, FREEZE_UTC, pytestmark  # noqa: F401
import analyze_tpami_domain_v01 as AD
import gradpred_domain_criteria_v01 as C
import run_gradpred_domain_v01 as GD
import score_gradpred_domain_v01 as SC
import analyze_gradpred_domain_v01 as CMP
import freeze_gradpred_domain_later_v01 as FZ

M = AD.M
sha = lambda b: hashlib.sha256(b).hexdigest()


def emu_arrays(W, family=FAMILY):
    return {w: {m: synth(w, m, wi, family) for m in SC.MODELS} for w, wi in W.items()}


def same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and np.allclose(a, b, rtol=0, atol=0))


# ---------------------------------------------------------------- unit tests

def test_scoring_equals_the_frozen_analysis_on_the_same_forecasts(analysis, dom, W):
    result = analysis[0]
    _, pooled, _ = SC.score_family(FAMILY, W, list(dom['worlds']), dom['master'], emu_arrays(W))
    assert set(pooled) == {'half_pooled', 'Q', 'L', 'S', 'T'} and set(pooled['half_pooled']) == set(SC.STRATA) | {'overall'}
    for group, scopes in pooled.items():
        for scope, res in scopes.items():
            ref = result['pooled']['scaled_mae'][group][scope]['all']
            assert set(res['quantities']) == set(ref['quantities'])
            for q, v in res['quantities'].items():
                assert same(v['point'], ref['quantities'][q]['point']) and same(v['interval'], ref['quantities'][q]['interval']), (group, scope, q)
    assert 'lambda_far' not in pooled['half_pooled']['overall']['quantities'] and 'lambda_far' in pooled['Q']['overall']['quantities']


def test_comparison_reproduces_the_measured_values_and_checks_the_binding(analysis, dom, W):
    result = analysis[0]
    fr = json.loads(AD.FREEZE_RECORD.read_text())
    worlds = list(dom['worlds'])
    recs, preds = CMP.training(DOMAIN, FAMILY, result, fr, dom, W, AD.M.design())
    measured = CMP.measured_pool(FAMILY, DOMAIN, worlds, W, dom['master'], preds, result)
    arrays = emu_arrays(W)
    chosen = {(FAMILY, w): dict(record=dict(worlds_manifest_sha256=dom['manifest_sha'], evaluation_sha256=AD.M.resolve(w)['evaluation'][1],
                                              intended_batches_sha256=GD.batch_digests(w)), arrays=arrays[w]) for w in worlds}
    violations, base = CMP.binding(DOMAIN, FAMILY, worlds, chosen, recs, preds, dom)
    assert violations == [] and base['max_relative_l2_difference'] == 0.0 and base['bit_identical_worlds'] == len(worlds)
    pooled, draws, left, _ = CMP.emulated_pool(FAMILY, DOMAIN, worlds, W, dom['master'], chosen, recs)
    assert left == []
    cells, md = [], []
    for k, s in enumerate(SC.STRATA):
        m = result['pooled']['scaled_mae']['half_pooled'][s]['all']['quantities']['lambda_sib']
        assert pooled['half_pooled'][s]['quantities']['lambda_sib']['point'] == m['point']
        assert np.array_equal(draws['half_pooled'][s]['lambda_sib'], measured[1]['half_pooled'][s]['lambda_sib'], equal_nan=True)
        cells.append(dict(family=FAMILY, stratum=k, measured=m['point'], interval=m['interval'], predicted=pooled['half_pooled'][s]['quantities']['lambda_sib']['point']))
        md.append(measured[1]['half_pooled'][s]['lambda_sib'])
    st = C.evaluate(cells, np.stack(md, axis=1))                       # one family: not evaluable, as the design requires
    assert st['statement'] == 'not_evaluable' and st['complete_families'] == [FAMILY]
    w0, w1 = worlds[0], worlds[1]
    bad = dict(chosen)
    bad[FAMILY, w0] = dict(chosen[FAMILY, w0], arrays=dict(arrays[w0], F=arrays[w0]['F'] * np.float32(1.05)))
    rec = dict(chosen[FAMILY, w1]['record'], intended_batches_sha256=dict(chosen[FAMILY, w1]['record']['intended_batches_sha256'], Q='0' * 64))
    bad[FAMILY, w1] = dict(chosen[FAMILY, w1], record=rec)
    v, _ = CMP.binding(DOMAIN, FAMILY, worlds, bad, recs, preds, dom)
    texts = [x['text'] for x in v]
    assert any(x.startswith(f'{FAMILY} {w0}: base forecasts differ') for x in texts) and f'{FAMILY} {w1} Q: batches of the emulation and the training job differ' in texts
    base_v = next(x for x in v if x['kind'] == 'base_differs')
    assert base_v['world'] == w0 and base_v['emulation_array_sha256'] == GD.P.array_hash(bad[FAMILY, w0]['arrays']['F'])
    assert base_v['training_array_sha256'] == GD.P.array_hash(preds[f'F_{FAMILY}_{DOMAIN}_{w0}']) and base_v['id'] == CMP.violation_id(base_v)
    batch_v = next(x for x in v if x['kind'] == 'batches')
    assert (batch_v['policy'], batch_v['emulation']) == ('Q', '0' * 64) and batch_v['training'] == GD.digest(recs[f'train_{FAMILY}_{DOMAIN}_{w1}_Q']['intended_batches'])
    with pytest.raises(RuntimeError, match='differs from RESULT.json'):
        tampered = json.loads(json.dumps(result))
        tampered['pooled']['scaled_mae']['half_pooled']['stratum_2']['all']['quantities']['lambda_sib']['point'] += 1e-6
        CMP.measured_pool(FAMILY, DOMAIN, worlds, W, dom['master'], preds, tampered)


def test_zero_base_forecasts_are_bound_without_division(dom, monkeypatch):
    family, world = 'moirai2', list(dom['worlds'])[0]
    policies = ('C',) + tuple(GD.TREATED)
    recs = {f'train_{family}_{DOMAIN}_{world}_{p}': dict(intended_batches=[]) for p in policies}
    zero = np.zeros((3, 64, 16), dtype=np.float32)
    record = dict(worlds_manifest_sha256=dom['manifest_sha'], evaluation_sha256=AD.M.resolve(world)['evaluation'][1],
                  intended_batches_sha256={p: GD.digest([]) for p in policies})
    for emulated, violated in ((0.0, False), (1.0, True)):
        chosen = {(family, world): dict(record=record, arrays=dict(F=np.full_like(zero, emulated)))}
        v, base = CMP.binding(DOMAIN, family, [world], chosen, recs, {f'F_{family}_{DOMAIN}_{world}': zero}, dom)
        assert bool(v) == violated and json.dumps(base, allow_nan=False)
        assert (base['relative_l2_difference'], base['undefined']) == (({world: 0.0}, {}) if not violated else
                                                                        ({}, {world: 'the training base forecast is zero and the emulated one is not'}))


@pytest.mark.parametrize('nonfinite', ['Z', 'Q', 'C'])
def test_left_out_records_follow_the_measured_ones(dom, W, nonfinite):
    worlds = list(dom['worlds'])
    w = worlds[2]
    recs = {f'train_{FAMILY}_{DOMAIN}_{x}_{p}': dict(status='passed') for x in worlds for p in ('C',) + tuple(GD.TREATED)}
    recs[f'train_{FAMILY}_{DOMAIN}_{w}_{nonfinite}'] = dict(status='nonfinite')
    chosen = {(FAMILY, x): dict(arrays=a) for x, a in emu_arrays(W).items()}
    pooled, draws, left, _ = CMP.emulated_pool(FAMILY, DOMAIN, worlds, W, dom['master'], chosen, recs)
    assert left == ([f'{w}:{nonfinite}'] if nonfinite != 'C' else sorted(f'{w}:{p}' for p in GD.TREATED))
    rows = []
    for x in worlds:                                                  # the measured side: the job without forecasts, as in the analysis
        models = {'F': synth(x, 'F', W[x]), **{p: (None if (x, p) == (w, nonfinite) else synth(x, p, W[x])) for p in ('C',) + tuple(GD.TREATED)}}
        rows += AD.world_records(FAMILY, x, dict(W[x], bridge=False), {m: AD.losses_of(v, W[x]) for m, v in models.items() if v is not None})
    ref, ref_draws = SC.pool({(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}, worlds, W, dom['master'])
    for g, scopes in ref.items():
        for s, res in scopes.items():
            assert pooled[g][s]['records_excluded_nonfinite'] == res['records_excluded_nonfinite']
            for q, v in res['quantities'].items():
                assert same(pooled[g][s]['quantities'][q]['point'], v['point']) and same(pooled[g][s]['quantities'][q]['interval'], v['interval'])
            for q, d in ref_draws[g][s].items():
                assert np.array_equal(draws[g][s][q], d, equal_nan=True), (g, s, q)
    affected = {g for g in SC.SECONDARY_GROUPS if any(x.split(':')[1] in SC.GROUP_POLICIES[g] for x in left)}
    assert affected == (set(SC.SECONDARY_GROUPS) if nonfinite == 'C' else {'half_pooled'} if nonfinite == 'Z' else {'Q'})


def test_deposited_and_recomputed_values(dom, W):
    worlds = list(dom['worlds'])
    _, pooled, _ = SC.score_family(FAMILY, W, worlds, dom['master'], emu_arrays(W))
    cells = [dict(family=FAMILY, stratum=k, emulated_interval=dict(lambda_sib=pooled['half_pooled'][s]['quantities']['lambda_sib']['interval']),
                  **{q: pooled['half_pooled'][s]['quantities'][q]['point'] for q in SC.CELL_QUANTITIES}) for k, s in enumerate(SC.STRATA)]
    secondary = {g: {q: pooled[g]['overall']['quantities'][q] for q in SC.SECONDARY_RATIOS if q in pooled[g]['overall']['quantities']} for g in SC.SECONDARY_GROUPS}
    secondary['Q']['sib_minus_far_over_tau'] = pooled['Q']['overall']['quantities']['sib_minus_far_over_tau']
    pred = dict(cells=cells, secondary={FAMILY: secondary})
    rows = CMP.deposited_and_recomputed(FAMILY, pred, pooled, [])
    assert len(rows) == 12 + sum(len(v) for v in secondary.values()) and all(r['equal'] for r in rows)
    assert {r['quantity']: r['compared'] for r in rows if r['scope'] != 'overall'} == dict(lambda_sib=['interval', 'point'], tau=['point'], sigma_sib=['point'])
    moved = copy.deepcopy(cells); moved[1]['emulated_interval']['lambda_sib'] = [100.0, 200.0]      # the deposited interval of a cell
    with pytest.raises(RuntimeError, match='Recomputed prediction differs from PREDICTIONS.json: moirai2 stratum_1 lambda_sib'):
        CMP.deposited_and_recomputed(FAMILY, dict(pred, cells=moved), pooled, [])
    rows = CMP.deposited_and_recomputed(FAMILY, dict(pred, cells=moved), pooled, [f'{worlds[0]}:Z'])     # records left out: reported
    row = next(r for r in rows if r['scope'] == 'stratum_1' and r['quantity'] == 'lambda_sib')
    assert not row['equal'] and row['deposited']['interval'] == [100.0, 200.0] and row['recomputed']['interval'] == cells[1]['emulated_interval']['lambda_sib']
    with pytest.raises(RuntimeError, match='holds no interval of lambda_sib'):
        CMP.deposited_and_recomputed(FAMILY, dict(pred, cells=[{k: v for k, v in c.items() if k != 'emulated_interval'} for c in cells]), pooled, [])
    undefined = copy.deepcopy(pooled)                                  # tau = 0: lambda_sib undefined on both sides counts as equal
    undefined['half_pooled']['stratum_0']['quantities']['lambda_sib']['point'] = None
    cells0 = copy.deepcopy(cells); cells0[0]['lambda_sib'] = None
    assert all(r['equal'] for r in CMP.deposited_and_recomputed(FAMILY, dict(pred, cells=cells0), undefined, []))
    with pytest.raises(RuntimeError, match='Recomputed prediction differs from PREDICTIONS.json: moirai2 stratum_0 lambda_sib'):
        CMP.deposited_and_recomputed(FAMILY, pred, undefined, [])
    rows = CMP.deposited_and_recomputed(FAMILY, pred, undefined, [f'{worlds[0]}:Z'])    # records left out: both reported
    assert [r['records_left_out'] for r in rows if r['group'] == 'half_pooled'][0] == [f'{worlds[0]}:Z'] and not rows[0]['equal']
    with pytest.raises(RuntimeError, match='Deposited secondary quantities differ'):
        bad = copy.deepcopy(pred); bad['secondary'][FAMILY]['half_pooled']['lambda_far'] = dict(point=0.0, interval=[0.0, 0.0])
        CMP.deposited_and_recomputed(FAMILY, bad, pooled, [])


def test_references_follow_the_design(analysis, dom, W):
    result = analysis[0]
    refs = SC.references(DOMAIN, W, list(dom['worlds']), dom)
    design = GD.design()['comparison']['references']
    sim = result['diagnostics']['strata_by_measure']['all']
    assert len(refs['cells']) == 16
    for c in refs['cells']:
        k, f = c['stratum'], c['family']
        line = design['R3_similarity_line']['lines'][f]
        assert c['R3'] == line['slope'] * sim[f'stratum_{k}']['first_difference_measure']['mean'] + line['intercept']
        assert c['R1'] == design['R1_wikipedia_same_cell']['values'][f][k] and c['R2'] == design['R2_wikipedia_stratum_mean']['values'][k]


def emulation_record(job, session, arrays, info, dom, start):
    w, family = job['world'], job['family']
    buf = io.BytesIO(); np.savez(buf, **arrays); npz = buf.getvalue()
    sources = {k: SC.file_sha(p) for k, p in SC.source_files().items()}
    r = dict(job=job, session=session, status='passed', started_utc=start.isoformat(), finished_utc=(start + timedelta(seconds=4)).isoformat(),
             design_sha256=GD.DESIGN_SHA, wiki_design_sha256=GD.R.DESIGN_SHA, domain_run_design_sha256=M.DESIGN_SHA, test_mode=False,
             worlds_mode='formal', worlds_manifest_sha256=dom['manifest_sha'], gpu='NVIDIA A100-SXM4-80GB',
             initial_state_sha256=GD.design()['predictor']['base_state_sha256'][family], training_mode=False, equivalence=dict(max_rel=0.0),
             evaluation_sha256=M.resolve(w)['evaluation'][1], intended_batches_sha256=GD.batch_digests(w),
             step0=dict(loss_logged=None, loss_emulated=0.5, grad_norm_logged=None, grad_norm_emulated=2.0, gated=False),
             emulation=dict(file_sha256=sha(npz), info_sha256=sha(info), array_hashes={m: GD.P.array_hash(v) for m, v in arrays.items()}), **sources)
    return r, npz


def test_emulation_record_check_and_choice(dom, W, env):
    world = list(dom['worlds'])[0]
    family = 'timesfm25'
    arrays = {m: synth(world, m, W[world], family) for m in SC.MODELS}
    info = b'{"mode": "direct"}'
    pins = dict(manifest=dom['manifest_sha'], evaluation={world: AD.M.resolve(world)['evaluation'][1]}, batches={world: GD.batch_digests(world)})
    base = GD.design()['predictor']['base_state_sha256']
    equivalence = GD.R.design()['emulation']['equivalence']
    sources = {k: SC.file_sha(p) for k, p in SC.source_files().items()}
    job = dict(id=f'emu_{family}_{DOMAIN}_{world}', kind='emulate', family=family, domain=DOMAIN, world=world, lr=0.1, mode='direct')
    r, npz = emulation_record(job, 'fast3_ghcn', arrays, info, dom, FREEZE_UTC)
    got = SC.check_emulation(r, job, {'emulation.npz': npz, 'emulation_info.json': info}, pins, base, equivalence, sources)
    assert all(np.array_equal(got[k], arrays[k]) for k in SC.MODELS)
    for change in (dict(gpu='NVIDIA H100'), dict(test_mode=True), dict(intended_batches_sha256=dict(pins['batches'][world], C='0' * 64)),
                   dict(initial_state_sha256='x'), dict(runner_sha256='0' * 64), dict(wiki_design_sha256='0' * 64)):
        with pytest.raises(RuntimeError):
            SC.check_emulation(dict(r, **change), job, {'emulation.npz': npz, 'emulation_info.json': info}, pins, base, equivalence, sources)
    e = lambda run, t, ok=True: dict(run_id=run, job=job['id'], family=family, world=world, started_utc=t, verified=ok)
    attempts = [e('r2', '2026-11-22T02:00:00+00:00'), e('r1', '2026-11-22T03:00:00+00:00'), e('r0', '2026-11-22T01:00:00+00:00', ok=False)]
    assert SC.choose(attempts)[family, world]['run_id'] == 'r2'
    with pytest.raises(RuntimeError, match='same earliest start: timesfm25'):
        SC.choose(attempts + [e('r3', '2026-11-22T02:00:00+00:00')])


def test_runs_are_read_from_an_export_or_a_mirrored_folder(tmp_path):
    run_id = 'gradpred_domain_fast3_usgs_20261122T010203_123456Z'
    members = {'evidence/run.json': json.dumps(dict(run_id=run_id, zip_sha256='z' * 64)).encode(), 'out/jobs/gate_moirai2/result.json': b'{}'}
    mirror = tmp_path / run_id
    for n, b in members.items():
        (mirror / n).parent.mkdir(parents=True, exist_ok=True); (mirror / n).write_bytes(b)
    assert SC.read_run(mirror)[:2] == (run_id, 'fast3_usgs')

    def export(folder, items):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode='w:xz') as tar:
            for n, b in items:
                ti = tarfile.TarInfo(n); ti.size = len(b); tar.addfile(ti, io.BytesIO(b))
        data = buf.getvalue()
        folder.mkdir()
        part = 'gradpred_domain_fast3_usgs_results.tar.xz.part00'
        (folder / part).write_bytes(data)
        (folder / 'export_index.json').write_text(json.dumps(dict(run_id=run_id, parts=[dict(name=part, bytes=len(data), sha256=sha(data))],
                                                                  archive_bytes=len(data), archive_sha256=sha(data))))
        return folder
    rid, session, files = SC.read_run(export(tmp_path / 'export', members.items()))
    assert (rid, session) == (run_id, 'fast3_usgs') and files == members
    with pytest.raises(RuntimeError, match='Archive member given twice: out/jobs/gate_moirai2/result.json'):
        SC.read_run(export(tmp_path / 'twice', list(members.items()) + [('out/jobs/gate_moirai2/result.json', b'{"x": 1}')]))
    with pytest.raises(RuntimeError, match='Unexpected file under out/'):
        SC.attempts_of(run_id, 'fast3_usgs', dict(members, **{'out/jobs/gate_moirai2/sub/extra.json': b'{}'}))
    bad = tmp_path / 'gradpred_wiki_fast3_20261122T010203_123456Z'
    for n, b in members.items():
        (bad / n).parent.mkdir(parents=True, exist_ok=True)
        (bad / n).write_bytes(b.replace(run_id.encode(), bad.name.encode()))
    with pytest.raises(RuntimeError):
        SC.read_run(bad)


def test_step0_and_alignment():
    worlds = ['world_01', 'world_02']
    layout = np.asarray(AD.S.STRATA_LAYOUT)
    info = dict(pair_info=[dict(pair=p, cos_true=0.5, cos_delta=float(layout[2 * p]), cos_delta_other_pair=None if p == 0 else 0.1) for p in range(32)])
    chosen = {('tirex', w): dict(record=dict(step0=dict(loss_emulated=0.6, grad_norm_emulated=3.0)), info=info) for w in worlds}
    recs = {f'train_tirex_{DOMAIN}_world_01_C': dict(status='passed', losses=[0.5, 0.4], grad_norms_before_clipping=[2.0, 1.0]),
            f'train_tirex_{DOMAIN}_world_02_C': dict(status='nonfinite', losses=[0.5])}
    s0 = CMP.step0('tirex', DOMAIN, worlds, chosen, recs)
    loss = s0['loss_ratio_emulated_over_logged']
    assert (loss['min'], loss['mean'], loss['max'], loss['n'], loss['undefined']) == (1.2, 1.2, 1.2, 1, 0) and s0['grad_norm_ratio_emulated_over_logged']['mean'] == 1.5
    al = CMP.alignment('tirex', worlds, chosen)
    assert [al[f'stratum_{k}']['sibling_cos_delta_mean'] for k in range(4)] == [0.0, 1.0, 2.0, 3.0]
    assert all(al[f'stratum_{k}']['pairs'] == 16 for k in range(4)) and al['stratum_0']['other_pair_cos_delta_mean'] == pytest.approx(0.1)


def test_step0_reports_undefined_ratios_and_does_not_stop():
    """A zero first training loss, zero gradient norm, missing or non-finite values: the ratio is undefined with its reason."""
    worlds = [f'world_0{i}' for i in range(1, 7)]
    s0 = dict(loss_emulated=0.5, grad_norm_emulated=2.0)
    chosen = {('tirex', w): dict(record=dict(step0=dict(s0, loss_emulated=0.0) if w == 'world_02' else s0)) for w in worlds}
    logs = dict(world_01=([0.0, 0.4], [0.0, 1.0]), world_02=([0.0, 0.4], [4.0, 1.0]), world_03=([float('nan'), 0.4], None),
                world_04=([0.25, 0.4], [1.0, 1.0]), world_05=([0.5, 0.4], [float('inf')]), world_06=([1e-320, 0.4], [1.0]))
    recs = {f'train_tirex_{DOMAIN}_{w}_C': dict(status='passed', losses=l, grad_norms_before_clipping=g) for w, (l, g) in logs.items()}
    out = CMP.step0('tirex', DOMAIN, worlds, chosen, recs)
    json.dumps(out, allow_nan=False)
    loss, norm = out['loss_ratio_emulated_over_logged'], out['grad_norm_ratio_emulated_over_logged']
    assert [x['undefined'] for x in loss['worlds']] == ['the logged value is zero', 'both values are zero', 'a value is not finite', None, None,
                                                         'the ratio is not finite']
    assert (loss['n'], loss['undefined'], loss['min'], loss['max']) == (2, 4, 1.0, 2.0) and loss['undefined_by_reason']['the logged value is zero'] == 1
    assert loss['worlds'][2]['logged'] is None and loss['worlds'][0]['logged'] == 0.0 and loss['worlds'][0]['emulated'] == 0.5
    assert [x['undefined'] for x in norm['worlds']] == ['the logged value is zero', None, 'no gradient norm before clipping in the training log', None,
                                                         'a value is not finite', None]
    assert (norm['n'], norm['undefined']) == (3, 3)


# ---------------------------------------------------------------- the whole procedure for four families

@pytest.fixture(scope='module')
def chain(env, dom, W, tmp_path_factory):
    """Training sessions and frozen analyses of the four families; emulation runs of the domain's three sessions;
    stand-in freeze records of the later scripts, bundle manifest and bundle; the archive written by SC.archive; the
    registration. Clock: domain-run freeze T0, builder frozen T0 + 1 min, emulation jobs from T0 + 2 min, archive at
    T0 + 45 min, registration at T0 + 50 min, training sessions from T0 + 55 min (evidence/run.json), their jobs from
    T0 + 1 h."""
    T0 = FREEZE_UTC
    tmp = tmp_path_factory.mktemp('chain')
    mp = pytest.MonkeyPatch()
    try:
        records = {}
        for kind in FZ.KINDS:
            script = ROOT / FZ.STATION['scripts'][kind]
            records[kind] = dict(kind=kind, created_utc=(T0 + timedelta(minutes=1)).isoformat(), script=dict(path=FZ.STATION['scripts'][kind],
                                 sha256=SC.file_sha(script)), prediction_design_sha256=GD.DESIGN_SHA, domain_run_design_sha256=M.DESIGN_SHA, files={})
            (tmp / f'{kind}_freeze.json').write_text(json.dumps(records[kind]))
        mp.setattr(FZ, 'check', lambda kind, config=None, loaded=True: records[kind])
        mp.setattr(FZ, 'check_loaded', lambda record: None)
        for name, value in dict(OUT_ROOT=tmp / 'archive', DOMAIN_FREEZE=AD.FREEZE_RECORD, BUNDLE_MANIFEST=tmp / 'dist' / 'manifest.json',
                                BUNDLE_ZIP=tmp / 'dist' / 'bundle.zip', BUNDLE_FREEZE=tmp / 'bundle_freeze.json', SCORING_FREEZE=tmp / 'scoring_freeze.json',
                                COMPARISON_FREEZE=tmp / 'comparison_freeze.json').items():
            mp.setattr(SC, name, value)
        mp.setattr(CMP, 'COMPARISON_FREEZE', tmp / 'comparison_freeze.json')
        mp.setattr(CMP, 'RESULTS', tmp / 'results')
        mp.setattr(SC, 'now', lambda: (T0 + timedelta(minutes=45)).isoformat())
        mp.setattr(CMP, 'now', lambda: (T0 + timedelta(hours=30)).isoformat())
        (tmp / 'dist').mkdir()
        (tmp / 'dist' / 'bundle.zip').write_bytes(b'synthetic bundle')
        (tmp / 'dist' / 'manifest.json').write_text(json.dumps(dict(
            status='formal', builder_sha256=records['bundle']['script']['sha256'], prediction_design_sha256=GD.DESIGN_SHA,
            domain_run_design_sha256=M.DESIGN_SHA, worlds_manifest_sha256={DOMAIN: dom['manifest_sha']}, zip_sha256=sha(b'synthetic bundle'))))
        for family in SC.FAMILIES:                                       # training sessions and the frozen analysis of each family
            sess = write_sessions(tmp / 'train' / family, family, W, env['design'], dom)
            for _, run in sess:                                          # the session start the notebook writes before its first job
                (run / 'evidence').mkdir(parents=True, exist_ok=True)
                (run / 'evidence' / 'run.json').write_text(json.dumps(dict(run_id=run.name, started_utc=(T0 + timedelta(minutes=55)).isoformat())))
            result = AD.analyze(DOMAIN, family, *[s[0] for s in sess])[0]
            out = tmp / 'results' / DOMAIN / family
            out.mkdir(parents=True)
            (out / 'RESULT.json').write_text(json.dumps(result))
        runs, k = [], 0
        layout = np.asarray(AD.S.STRATA_LAYOUT)
        info = json.dumps(dict(mode='direct', pair_info=[dict(pair=p, cos_true=0.5, cos_delta=0.1 * (1 + int(layout[2 * p])),
                                                              cos_delta_other_pair=None if p == 0 else 0.05) for p in range(32)])).encode()
        for session, spec in sorted(GD.sessions().items()):              # emulation runs of the domain's sessions
            if spec[1] != DOMAIN or spec[2] == 'first':
                continue
            run_id = f'gradpred_domain_{session}_20261120T060200_{len(runs):06d}Z'
            run = tmp / 'emulation' / run_id

            def put(name, data):
                (run / name).parent.mkdir(parents=True, exist_ok=True)
                (run / name).write_bytes(data)
            put('evidence/run.json', json.dumps(dict(run_id=run_id, zip_sha256=sha(b'synthetic bundle'))).encode())
            put('evidence/input_checks.json', json.dumps(GD.check_inputs(session), indent=1).encode())
            for job in GD.job_list(session):
                k += 1
                start = T0 + timedelta(minutes=2, seconds=5 * k)
                r = dict(job=job, session=session, status='passed', started_utc=start.isoformat(), finished_utc=(start + timedelta(seconds=4)).isoformat())
                if job['kind'] == 'emulate':
                    r, npz = emulation_record(job, session, {m: synth(job['world'], m, W[job['world']], job['family']) for m in SC.MODELS}, info, dom, start)
                    put(f'out/jobs/{job["id"]}/emulation.npz', npz)
                    put(f'out/jobs/{job["id"]}/emulation_info.json', info)
                put(f'out/jobs/{job["id"]}/result.json', json.dumps(r).encode())
            runs.append(run)
        manifest = SC.archive(DOMAIN, runs)
        folder = tmp / 'archive' / DOMAIN
        registration = tmp / 'registration.json'
        registration.write_text(json.dumps(dict(url='https://osf.io/abc12', registered_utc=(T0 + timedelta(minutes=50)).isoformat(),
                                                domains={DOMAIN: dict(files={n: SC.file_sha(folder / n) for n in CMP.REGISTERED})})))
        yield SimpleNamespace(tmp=tmp, runs=runs, manifest=manifest, folder=folder, registration=registration, records=records, T0=T0)
    finally:
        mp.undo()


def test_the_archive_holds_every_attempt_and_the_input_checks(chain):
    m = chain.manifest
    assert m['status'] == 'prediction_archive_complete' and m['completeness']['complete_families'] == list(SC.FAMILIES)
    assert len(m['chosen']) == 4 * 16 and all(a['status'] == 'passed' for a in m['attempts'])
    assert [a['started_utc'] for a in m['attempts']] == sorted(a['started_utc'] for a in m['attempts'])
    assert m['bundle']['manifest_sha256'] == SC.file_sha(SC.BUNDLE_MANIFEST) and m['freeze_times']['bundle_builder'] == chain.records['bundle']['created_utc']
    files = {p.relative_to(chain.folder).as_posix() for p in chain.folder.rglob('*') if p.is_file()} - {'ARCHIVE_MANIFEST.json'}
    assert files == set(m['files']) and all(f'attempts/{r.name}/evidence/input_checks.json' in files for r in chain.runs)
    with pytest.raises(RuntimeError, match='folder of this domain is not empty'):
        SC.archive(DOMAIN, chain.runs)
    run = chain.runs[0]
    _, session, files = SC.read_run(run)
    world_pins = dict(manifest=AD.domain_inputs(DOMAIN, M.design())['manifest_sha'], evaluation={}, batches={})
    del files['evidence/input_checks.json']
    with pytest.raises(RuntimeError, match='without input checks'):
        SC.collect(DOMAIN, [(run.name, session, files)], world_pins, chain.T0, sha(b'synthetic bundle'))


def test_the_comparison_on_four_families(chain):
    result = CMP.compare(DOMAIN, chain.registration)
    json.dumps(result, allow_nan=False)
    assert result['status'] == 'comparison_complete' and result['statement']['evaluable'] and result['complete_families'] == list(SC.FAMILIES)
    assert all(c['predicted'] == c['measured'] for c in result['cells']) and len(result['cells']) == 16
    assert all(r['equal'] and not r['records_left_out'] for r in result['deposited_and_recomputed'])
    for family, sec in result['secondary'].items():
        assert 'half_pooled.lambda_far' not in sec and {'Q.lambda_far', 'half_pooled.lambda_sib', 'Q.sib_minus_far_over_tau'} <= set(sec)
        assert all(v['predicted_minus_measured']['point'] == 0.0 for v in sec.values() if v['measured']['point'] is not None)
    d = result['descriptive']
    assert set(d['not_defined']) == {'half_pooled.lambda_far'} and len(d['cells']) == 16 and d['paired_rho'] is not None
    for family, f in d['families'].items():
        assert f['unit_level']['half_saturation']['exposed']['all']['pearson'] == pytest.approx(1.0)
        assert f['forecast_level']['half_saturation']['policy_minus_control']['mean_relative_error'] == 0.0
        assert f['gradient_alignment']['stratum_3']['sibling_cos_delta_mean'] == pytest.approx(0.4)
    o = result['order']
    assert o['registration']['url'] == 'https://osf.io/abc12' and o['first_training_job_started_utc'] > o['registration']['registered_utc']
    sessions = [s for s, spec in M.sessions().items() if spec[1] == DOMAIN]
    assert len(o['training_runs']) == sum(len(r['engineering']) for r in (json.loads((CMP.RESULTS / DOMAIN / f / 'RESULT.json').read_text()) for f in SC.FAMILIES))
    assert all(r['referenced'] and r['session'] in sessions for r in o['training_runs'])
    assert o['first_training_session_started_utc'] == (chain.T0 + timedelta(minutes=55)).isoformat() > o['registration']['registered_utc']
    assert result['binding']['violations'] == [] and result['binding']['explanation'] is None
    assert result['environment']['numpy'] == np.__version__ and set(result['environment']) == {'python', 'numpy', 'platform', 'blas'}
    pred = json.loads((chain.folder / 'PREDICTIONS.json').read_text())
    assert pred['environment'] == result['environment'] and pred['not_defined'] == d['not_defined']


def test_the_comparison_waits_for_the_analyses_and_the_registration(chain, tmp_path):
    path = CMP.RESULTS / DOMAIN / 'chronos2' / 'RESULT.json'
    hidden = tmp_path / 'RESULT.json'
    shutil.move(path, hidden)
    try:
        with pytest.raises(RuntimeError, match='after the frozen analysis of all four families; missing: chronos2'):
            CMP.compare(DOMAIN, chain.registration)
    finally:
        shutil.move(hidden, path)
    first = chain.T0 + timedelta(hours=1)
    train = {f: ({f'train_{f}_job': dict(started_utc=(first + timedelta(minutes=i)).isoformat())}, {}) for i, f in enumerate(SC.FAMILIES)}
    got = CMP.order(DOMAIN, chain.manifest, train, chain.registration)
    assert got['first_training_job_started_utc'] == first.isoformat() and got['registration']['sha256'] == SC.file_sha(chain.registration)
    with pytest.raises(RuntimeError, match='registration record of the archive is required'):
        CMP.order(DOMAIN, chain.manifest, train, None)
    early = {'moirai2': ({'job': dict(started_utc=(chain.T0 + timedelta(minutes=44)).isoformat())}, {})}
    with pytest.raises(RuntimeError, match='started before the archive manifest'):
        CMP.order(DOMAIN, chain.manifest, early, chain.registration)
    reg = json.loads(chain.registration.read_text())
    for change, message in ((dict(registered_utc=(chain.T0 + timedelta(hours=2)).isoformat()), 'precede the first training job'),
                            (dict(registered_utc=(chain.T0 + timedelta(minutes=40)).isoformat()), 'follow the archive manifest'),
                            (dict(domains={DOMAIN: dict(files=dict(reg['domains'][DOMAIN]['files'], **{'PREDICTIONS.json': '0' * 64}))}), 'registered files differ'),
                            (dict(domains={'usgs': reg['domains'][DOMAIN]}), 'registered files differ'),
                            (dict(url=None), 'needs the URL of the OSF registration'), (dict(url='osf.io/abc12'), 'needs the URL'),
                            (dict(url='https://osf.io/'), 'needs the URL'), (dict(url='https://example.org/abc12'), 'needs the URL')):
        bad = tmp_path / 'registration.json'
        bad.write_text(json.dumps(dict(reg, **change)))
        with pytest.raises(RuntimeError, match=message):
            CMP.order(DOMAIN, chain.manifest, train, bad)
    without = tmp_path / 'without_url.json'
    without.write_text(json.dumps({k: v for k, v in reg.items() if k != 'url'}))
    with pytest.raises(RuntimeError, match='needs the URL'):
        CMP.order(DOMAIN, chain.manifest, train, without)
    runs = [dict(run_id='r', session='s', started_utc=(chain.T0 + timedelta(minutes=48)).isoformat(), referenced=False)]
    with pytest.raises(RuntimeError, match='precede the first training job or session'):          # a session before the registration
        CMP.order(DOMAIN, chain.manifest, train, chain.registration, runs)


def test_every_training_run_copy_of_the_domain_is_checked(chain):
    """Run copies of the domain's sessions that no analysis names count; those of other domains or other projects do not."""
    copies = CMP.RESULTS / 'run_copies'
    session = next(s for s, spec in M.sessions().items() if spec[1] == DOMAIN)
    other = next(s for s, spec in M.sessions().items() if spec[1] != DOMAIN)

    def copy_of(name, start, run_id=None):
        (copies / name / 'evidence').mkdir(parents=True)
        (copies / name / 'evidence' / 'run.json').write_text(json.dumps(dict(run_id=run_id or name, started_utc=start.isoformat())))
    try:
        copy_of(f'tpami_domain_{other}_20261120T000000_000000Z', chain.T0)                          # another domain: ignored
        copy_of(f'gradpred_domain_fast3_{DOMAIN}_20261120T000000_000000Z', chain.T0)                # an emulation run: ignored
        late = f'tpami_domain_{session}_20261122T000000_000000Z'
        copy_of(late, chain.T0 + timedelta(hours=3))
        runs = CMP.training_runs(DOMAIN, {f: json.loads((CMP.RESULTS / DOMAIN / f / 'RESULT.json').read_text()) for f in SC.FAMILIES})
        assert [r for r in runs if not r['referenced']] == [dict(run_id=late, session=session, started_utc=(chain.T0 + timedelta(hours=3)).isoformat(),
                                                                  referenced=False)]
        early = f'tpami_domain_{session}_20261120T000000_000000Z'
        copy_of(early, chain.T0 + timedelta(minutes=48))                                           # started before the registration
        with pytest.raises(RuntimeError, match='precede the first training job or session'):
            CMP.compare(DOMAIN, chain.registration)
        (copies / early / 'evidence' / 'run.json').write_text(json.dumps(dict(run_id=late, started_utc=chain.T0.isoformat())))
        with pytest.raises(RuntimeError, match='another identity'):
            CMP.compare(DOMAIN, chain.registration)
    finally:
        shutil.rmtree(copies, ignore_errors=True)


def test_binding_violations_stop_the_comparison_until_explained(chain, monkeypatch, tmp_path):
    real = CMP.training

    def changed(domain, family, *args):
        recs, preds = real(domain, family, *args)
        if family == 'tirex':
            key = f'train_tirex_{DOMAIN}_world_03_Q'
            recs = dict(recs, **{key: dict(recs[key], intended_batches=recs[key]['intended_batches'][:-1])})
        return recs, preds
    monkeypatch.setattr(CMP, 'training', changed)
    try:
        with pytest.raises(RuntimeError, match='1 binding violations'):
            CMP.compare(DOMAIN, chain.registration)
        files = sorted(chain.folder.glob('BINDING_VIOLATION_*.json'))
        recorded = json.loads(files[0].read_text())['violations']
        assert len(files) == 1 and [v['text'] for v in recorded] == ['tirex world_03 Q: batches of the emulation and the training job differ']
        v = recorded[0]
        assert (v['kind'], v['family'], v['world'], v['policy']) == ('batches', 'tirex', 'world_03', 'Q') and v['id'] == CMP.violation_id(v)
        assert v['emulation'] != v['training'] and json.loads(files[0].read_text())['unexplained'] == [v['id']]
        with pytest.raises(RuntimeError, match='explain them first'):
            CMP.compare(DOMAIN, chain.registration)
        explained = tmp_path / 'explained.json'
        explained.write_text(json.dumps(dict(explanation='synthetic', violation_files={files[0].name: '0' * 64}, violation_ids=[v['id']])))
        with pytest.raises(RuntimeError, match='name every violation file'):
            CMP.compare(DOMAIN, chain.registration, explained)
        explained.write_text(json.dumps(dict(explanation='synthetic', violation_files={files[0].name: SC.file_sha(files[0])})))
        with pytest.raises(RuntimeError, match='list the identity of every recorded violation'):
            CMP.compare(DOMAIN, chain.registration, explained)
        explained.write_text(json.dumps(dict(explanation='synthetic', violation_files={files[0].name: SC.file_sha(files[0])}, violation_ids=[v['id']])))
        result = CMP.compare(DOMAIN, chain.registration, explained)
        assert [x['text'] for x in result['binding']['violations']] == ['tirex world_03 Q: batches of the emulation and the training job differ']
        assert result['binding']['explanation']['sha256'] == SC.file_sha(explained) and result['binding']['explanation']['violation_ids'] == [v['id']]

        def other_cut(domain, family, *args):                          # the same display text, another digest of the training batches
            recs, preds = real(domain, family, *args)
            if family == 'tirex':
                key = f'train_tirex_{DOMAIN}_world_03_Q'
                recs = dict(recs, **{key: dict(recs[key], intended_batches=recs[key]['intended_batches'][1:])})
            return recs, preds
        monkeypatch.setattr(CMP, 'training', other_cut)
        with pytest.raises(RuntimeError, match=r'1 binding violations \(1 not explained\)'):
            CMP.compare(DOMAIN, chain.registration, explained)
        assert len(list(chain.folder.glob('BINDING_VIOLATION_*.json'))) == 2
    finally:
        for f in chain.folder.glob('BINDING_VIOLATION_*.json'):
            f.unlink()


def test_base_forecast_violations_are_identified_by_their_values(dom, tmp_path):
    """Two base-forecast differences that print alike are two violations; an explanation of one does not explain the other."""
    family, world = 'moirai2', list(dom['worlds'])[0]
    policies = ('C',) + tuple(GD.TREATED)
    recs = {f'train_{family}_{DOMAIN}_{world}_{p}': dict(intended_batches=[]) for p in policies}
    record = dict(worlds_manifest_sha256=dom['manifest_sha'], evaluation_sha256=AD.M.resolve(world)['evaluation'][1],
                  intended_batches_sha256={p: GD.digest([]) for p in policies})
    base = np.ones((3, 64, 16), dtype=np.float32)

    def bound(value):
        chosen = {(family, world): dict(record=record, arrays=dict(F=np.full_like(base, value)))}
        return CMP.binding(DOMAIN, family, [world], chosen, recs, {f'F_{family}_{DOMAIN}_{world}': base}, dom)[0]
    old, new = bound(1.0201), bound(1.0201004)
    assert len(old) == len(new) == 1 and old[0]['kind'] == new[0]['kind'] == 'base_differs' and old[0]['id'] != new[0]['id']
    assert old[0]['relative_l2_difference'] != new[0]['relative_l2_difference'] and old[0]['emulation_array_sha256'] != new[0]['emulation_array_sha256']
    f = tmp_path / 'BINDING_VIOLATION_x.json'
    f.write_text(json.dumps(dict(violations=old)))
    explained = tmp_path / 'explained.json'
    explained.write_text(json.dumps(dict(explanation='synthetic', violation_files={f.name: SC.file_sha(f)}, violation_ids=[old[0]['id']])))
    known, report = CMP.violations_explained([f], explained)
    assert known == {old[0]['id']} and new[0]['id'] not in known and report['violation_ids'] == [old[0]['id']]
    edited = dict(old[0], relative_l2_difference=0.5)                  # a recorded violation whose fields no longer give its identity
    f.write_text(json.dumps(dict(violations=[edited])))
    explained.write_text(json.dumps(dict(explanation='synthetic', violation_files={f.name: SC.file_sha(f)}, violation_ids=[old[0]['id']])))
    with pytest.raises(RuntimeError, match='lacks its identity'):
        CMP.violations_explained([f], explained)


def test_a_zero_first_training_loss_leaves_the_comparison_complete(chain, monkeypatch):
    real = CMP.training

    def zero(domain, family, *args):                                 # step-0 logs of the controls; the first loss of world_01 is zero
        recs, preds = real(domain, family, *args)
        if family == 'moirai2':
            recs = dict(recs)
            for key in [k for k in recs if k.startswith(f'train_moirai2_{DOMAIN}_') and k.endswith('_C')]:
                first = 0.0 if key == f'train_moirai2_{DOMAIN}_world_01_C' else 0.25
                recs[key] = dict(recs[key], losses=[first, 0.2], grad_norms_before_clipping=[1.0, 1.0])
        return recs, preds
    monkeypatch.setattr(CMP, 'training', zero)
    result = CMP.compare(DOMAIN, chain.registration)
    json.dumps(result, allow_nan=False)
    s0 = result['descriptive']['families']['moirai2']['control_step_0']['loss_ratio_emulated_over_logged']
    assert result['status'] == 'comparison_complete' and result['statement']['evaluable']
    assert s0['undefined_by_reason'] == {'the logged value is zero': 1} and s0['worlds'][0] == dict(
        world='world_01', emulated=s0['worlds'][0]['emulated'], logged=0.0, ratio=None, undefined='the logged value is zero')
    assert s0['undefined'] == 1 and s0['n'] == len(s0['worlds']) - 1 and s0['n'] > 0


def test_jobs_of_an_incomplete_family_are_bound(chain, monkeypatch):
    real_read, real_binding, seen = CMP.read_archive, CMP.binding, {}

    def read(domain):
        man, pred, refs, chosen = real_read(domain)
        chosen = {k: v for k, v in chosen.items() if k != ('timesfm25', 'world_05')}
        pred = dict(pred, complete_families=[f for f in pred['complete_families'] if f != 'timesfm25'])
        return man, pred, refs, chosen

    def spy(domain, family, worlds, *args):
        seen[family] = list(worlds)
        return real_binding(domain, family, worlds, *args)
    monkeypatch.setattr(CMP, 'read_archive', read)
    monkeypatch.setattr(CMP, 'binding', spy)
    result = CMP.compare(DOMAIN, chain.registration)
    assert result['complete_families'] == ['moirai2', 'chronos2', 'tirex'] and result['statement']['evaluable']
    assert len(seen['timesfm25']) == 15 and 'world_05' not in seen['timesfm25'] and len(seen['moirai2']) == 16
    assert all(c['predicted'] is None for c in result['cells'] if c['family'] == 'timesfm25')


def test_formal_scripts_refuse_the_test_mode(monkeypatch):
    monkeypatch.setenv('TPAMI_PILOT_TEST', '1')
    with pytest.raises(RuntimeError, match='outside the test mode; set: TPAMI_PILOT_TEST'):
        SC.verify_frozen()
    with pytest.raises(RuntimeError, match='outside the test mode; set: TPAMI_PILOT_TEST'):
        CMP.verify_frozen()
