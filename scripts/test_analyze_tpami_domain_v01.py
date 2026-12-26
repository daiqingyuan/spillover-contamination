"""Tests of scripts/analyze_tpami_domain_v01.py on a formal-marked, pinned copy of the GHCN 2020 rehearsal worlds with
synthetic job records and verification records shaped like the real ones (no model, no GPU). Run from the project root.

The copy gets edited target flags (three flagged days on one unit, a unit whose 16 pre-target days are all flagged, a
unit whose post_near target is all flagged), synthetic station coordinates (two latitude rows, one per hemisphere, with
gaps that put nearest-unit distances into every distance bin; each pair's members at its recorded distance), pinned by
the temporary design like the worlds, and a synthetic Wikipedia RESULT.json / DRAWS.npz per family with the key set of
the frozen Wikipedia analysis, pinned by the temporary freeze record. The output is compared with the frozen scorer
called directly and with independent recomputations; nonfinite jobs, tampered or unpinned inputs, non-formal or unpinned
worlds outside the test mode, and an existing output are refused. The tests that read the project's own plan and
script check the draft state before the freeze and the freeze record's hashes after it.
"""
import csv, hashlib, io, json, math, shutil, sys, zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_domain_v01 as AD
import analyze_tpami_main_wiki_v01 as A
import run_tpami_domain_v01 as M
import run_tpami_lr_pilot_v01b as X
import real_exposure_scoring_v01 as B1S
import score_tpami_wiki_v01 as S
import tpami_domain_common_v01 as DC
import tpami_policies_v01 as TP

REHEARSAL = ROOT / 'data/domains_rehearsal_v01/ghcn_2020_worlds'
pytestmark = pytest.mark.skipif(not (REHEARSAL / 'manifest.json').exists(), reason='GHCN rehearsal worlds not present')
DOMAIN, FAMILY, MASTER = 'ghcn', 'moirai2', 1475126061
FLAG = 'scaled_mae_flag_masked'
FREEZE_UTC = datetime(2026, 11, 20, 6, 0, tzinfo=timezone.utc)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pins_of(worlds, man, acq):
    return dict(manifest_sha256=sha(worlds / 'manifest.json'),
                world_metadata_sha256={w: sha(worlds / w / 'world_metadata.json') for w in M.world_names(man)},
                candidates_sha256=sha(acq / 'candidates.json'))


def wiki_pins(wiki):
    """wikipedia_inputs as the domain-run freeze writes it, for the synthetic Wikipedia folders."""
    return {fam: {k: dict(path=str(wiki / fam / n), sha256=sha(wiki / fam / n)) for k, n in (('result', 'RESULT.json'), ('draws', 'DRAWS.npz'))}
            for fam in X.FAMILIES}


def project_state():
    """The project's own domain analysis files: (frozen, record). Read from the files, not from the module constants,
    which the fixtures below replace while they are active."""
    record_path = ROOT / 'protocol/tpami_domain_runs_freeze_record_v01.json'
    source = (ROOT / 'scripts/analyze_tpami_domain_v01.py').read_text()
    plan = json.loads((ROOT / 'protocol/tpami_domain_analysis_plan_v01.json').read_text())
    if not record_path.exists():
        assert source.count('\nPLAN_SHA = None ') == 1 and plan['status'] == 'draft_not_frozen'
        return False, None
    return True, json.loads(record_path.read_text())


def assert_frozen_analysis(record):
    """After the freeze: the plan, this analysis script and the PLAN_SHA line equal the freeze record."""
    source = (ROOT / 'scripts/analyze_tpami_domain_v01.py').read_text()
    plan_path = ROOT / 'protocol/tpami_domain_analysis_plan_v01.json'
    assert json.loads(plan_path.read_text())['status'] == 'frozen_before_domain_predictions'
    assert record['plan_sha256'] == sha(plan_path) and record['analysis_script_sha256'] == sha(ROOT / 'scripts/analyze_tpami_domain_v01.py')
    assert source.count(f"\nPLAN_SHA = '{record['plan_sha256']}'  # frozen domain plan\n") == 1 and '\nPLAN_SHA = None ' not in source
    assert all(sha(ROOT / p) == h for p, h in record['files'].items())


def flag_edits(worlds, man):
    """world_03 (w = 2): days 0, 3, 7 of unit 20's pre target flagged; every pre-target day of the S-exposed unit of
    stratum 0 flagged; every post_near day of the first Q-exposed unit of stratum 3 flagged. world_12: two more flagged
    pre-target days (no unit-period without a loss). The manifest entries of the edited files are updated."""
    m = TP.masks(MASTER, 2)
    edits = dict(partial=20, all_pre=int(np.flatnonzero(m['S'][:16])[0]), all_post_near=48 + int(np.flatnonzero(m['Q'][48:])[0]))
    cells = dict(world_03=[('pre_target', edits['partial'], [0, 3, 7]), ('pre_target', edits['all_pre'], list(range(16))),
                           ('post_near_target', edits['all_post_near'], list(range(16)))],
                 world_12=[('pre_target', 40, [2, 9])])
    for world, items in cells.items():
        path = worlds / world / 'target_flags.npz'
        with np.load(path) as z:
            f = {k: z[k].copy() for k in z.files}
        for key, unit, days in items:
            f[key][unit, days] = True
        np.savez(path, **f)
        man['files'][f'{world}/target_flags.npz'] = sha(path)
    return edits


def layout(worlds, man):
    """Synthetic coordinates: in each world the pairs alternate between a northern row (20 N) and a southern row (20 S);
    along a row consecutive pairs are 0.6, 2, 5 or 11 degrees of longitude apart; member 1 lies due north of member 0
    at the pair's recorded distance (so the analysis' pair-distance check holds)."""
    gaps, stations = (0.6, 2.0, 5.0, 11.0), []
    for i in range(1, man['worlds'] + 1):
        units = json.loads((worlds / f'world_{i:02d}' / 'world_metadata.json').read_text())['units']
        for p in range(32):
            k = p // 2
            lon0 = -170.0 + 2.0 * i + sum(gaps[j % 4] for j in range(k))
            lat0 = 20.0 + 0.05 * k if p % 2 == 0 else -20.0 - 0.05 * k
            dlat = math.degrees(float(units[2 * p]['distance_km']) / DC.R_EARTH)
            stations += [dict(id=units[2 * p]['station'], lat=lat0, lon=lon0), dict(id=units[2 * p + 1]['station'], lat=lat0 + dlat, lon=lon0)]
    return stations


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
                if metric == A.PRIMARY:
                    for q in A.KEPT_PRIMARY:
                        if not (q == 'lambda_far' and group in A.HALF + ('half_pooled',)):
                            keep[f'{metric}__{group}__{bs}__{q}'] = rng.normal(0.1, 0.05, 10000)
    keep['scaled_mae__Z__all16__tau'][[3, 17]] = np.nan
    keep['scaled_mae__Z__all16__tau'][5] = 0.0
    keep['scaled_mae__half_pooled__batch2__tau'][11] = 0.0
    buf = io.BytesIO()
    np.savez(buf, **dict(sorted(keep.items())))
    (folder / 'DRAWS.npz').write_bytes(buf.getvalue())
    wfr = json.loads(A.FREEZE_RECORD.read_text())
    points = {('Z', 'all16'): -0.021, ('Z', 'batch2'): -0.019, ('half_pooled', 'all16'): -0.022, ('half_pooled', 'batch2'): -0.018}
    pooled = {'scaled_mae': {g: {'overall': {bs: {'quantities': {'tau': {'point': points[(g, bs)]}}} for bs in ('all16', 'batch2')}}
                             for g in ('Z', 'half_pooled')}}
    (folder / 'RESULT.json').write_text(json.dumps(dict(status=AD.WIKI_STATUS, family=family, analysis_script_sha256=wfr['analysis_script_sha256'],
                                                        plan_sha256=wfr['plan_sha256'], draws_file=dict(path='DRAWS.npz', sha256=sha(folder / 'DRAWS.npz')),
                                                        pooled=pooled)))
    return folder


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    """Formal-marked, pinned copy of the rehearsal worlds and candidates.json; synthetic Wikipedia evidence as the default
    Wikipedia folder; temporary frozen design, plan and domain-run freeze record (with wikipedia_inputs)."""
    tmp = tmp_path_factory.mktemp('domain')
    worlds = tmp / 'worlds'
    shutil.copytree(REHEARSAL, worlds)
    man = json.loads((worlds / 'manifest.json').read_text())
    edits = flag_edits(worlds, man)
    man['mode'] = 'formal'
    (worlds / 'manifest.json').write_text(json.dumps(man))
    acq = tmp / 'acq'
    acq.mkdir()
    stations = layout(worlds, man)
    (acq / 'candidates.json').write_text(json.dumps(dict(stations=stations, pairs=[])))
    d = json.loads(M.DESIGN.read_text())
    d['domains'][DOMAIN].update(worlds=str(worlds), acquisition=str(acq))
    d['input_pins'][DOMAIN] = pins_of(worlds, man, acq)
    design = tmp / 'design.json'
    design.write_text(json.dumps(d))
    plan = json.loads(AD.PLAN.read_text())
    plan['status'] = 'frozen_for_test'
    plan_path = tmp / 'plan.json'
    plan_path.write_text(json.dumps(plan))
    wiki = tmp / 'wiki'
    for fam in X.FAMILIES:
        wiki_evidence(wiki, fam)
    saved = (M.DESIGN, M.DESIGN_SHA, AD.PLAN, AD.PLAN_SHA, AD.FREEZE_RECORD, AD.WIKI_EVIDENCE)
    M.DESIGN, M.DESIGN_SHA = design, sha(design)
    AD.PLAN, AD.PLAN_SHA = plan_path, sha(plan_path)
    fr = tmp / 'freeze_record.json'
    fr.write_text(json.dumps(dict(created_utc=FREEZE_UTC.isoformat(), design=dict(sha256=M.DESIGN_SHA), runner_sha256=sha(ROOT / AD.SOURCES[0]),
                                  plan_sha256=AD.PLAN_SHA, analysis_script_sha256=sha(AD.__file__), wikipedia_inputs=wiki_pins(wiki),
                                  files={p: sha(ROOT / p) for p in AD.REQUIRED_FROZEN})))
    AD.FREEZE_RECORD, AD.WIKI_EVIDENCE = fr, wiki
    try:
        yield dict(tmp=tmp, worlds=worlds, acq=acq, design=d, wiki=wiki, edits=edits, stations={s['id']: s for s in stations})
    finally:
        M.DESIGN, M.DESIGN_SHA, AD.PLAN, AD.PLAN_SHA, AD.FREEZE_RECORD, AD.WIKI_EVIDENCE = saved


@pytest.fixture(scope='module')
def dom(env):
    return AD.domain_inputs(DOMAIN, M.design())


@pytest.fixture(scope='module')
def W(dom):
    return {w: AD.world_inputs(w, dom) for w in dom['worlds']}


def synth(world, model, wi, family=FAMILY):
    """Synthetic native medians: F noisy, C = F + small noise, C_sd = C + small noise, a policy moves its control toward
    the target by group-specific shares (exposed most, siblings less, far units least; family-dependent)."""
    T = wi['targets'].astype(np.float64)

    def rng(tag):
        return np.random.default_rng(zlib.crc32(f'{family}|{world}|{tag}'.encode()))
    F = T * (1 + 0.3 * rng('F').standard_normal(T.shape)) + 1.0
    if model == 'F':
        return F.astype(np.float32)
    C = F + 0.02 * np.abs(T) * rng('C').standard_normal(T.shape)
    if model in ('C', 'C_sd'):
        return (C + (0.01 * np.abs(T) * rng(model).standard_normal(T.shape) if model == 'C_sd' else 0)).astype(np.float32)
    z = wi['masks'][model].astype(int)
    twin = np.arange(64) ^ 1
    f = np.zeros((3, 64, 1))
    share = 0.5 if family == FAMILY else 0.4
    f[0, :, 0] = np.where(z == 1, share, np.where(z[twin] == 1, 0.2, 0.05))
    f[1:, :, 0] = np.where(z == 1, 0.1, 0.02)
    base = C if not model.endswith('_sd') else synth(world, 'C_sd', wi, family).astype(np.float64)
    out = base + f * (T - base) + 0.002 * np.abs(T) * rng(model).standard_normal(T.shape)
    return out.astype(np.float32)


def write_sessions(root, family, W, d, dom, nonfinite=(), swap=None, worlds_dir=None, gpus=None):
    """Every session of the family as a verified run copy (RUN/out/jobs/<job>/ with result.json and predictions.npz) plus
    the domain verifier's record. Returns [(record path, run folder)] in session order."""
    src = {k: sha(ROOT / k) for k in AD.SOURCES}
    fr = json.loads(AD.FREEZE_RECORD.read_text())
    out = []
    for session in AD.session_names(family, DOMAIN, len(W)):
        run_id = f'tpami_domain_{session}_20261121T000000_000000Z'
        run = root / run_id
        gpu = (gpus or {}).get(session, X.REQUIRED_GPU)        # the session's GPU (GPU amendment: one of two models per session)
        clock = FREEZE_UTC + timedelta(hours=1)
        jobs = M.job_list(session, d, worlds_dir)
        order = list(range(len(jobs)))
        if swap and swap[0] == session:
            i, j = swap[1]
            order[i], order[j] = order[j], order[i]
        times = {}
        for k in order:
            times[jobs[k]['id']] = (clock, clock + timedelta(seconds=30))
            clock += timedelta(seconds=40)
        for j in jobs:
            dd = run / 'out' / 'jobs' / j['id']
            dd.mkdir(parents=True)
            r = dict(job=j, session=session, status='passed', design_sha256=M.DESIGN_SHA, runner_sha256=src[AD.SOURCES[0]],
                     execution_core_sha256=src[AD.SOURCES[1]], adapters_sha256=src[AD.SOURCES[2]], test_mode=False,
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
        rec = dict(status='passed_session_export_verification', session=session, domain=DOMAIN, run_id=run_id, run_copy=str(run),
                   bundle_zip_sha256='bb' * 32, gpu=gpu, driver='580.82.07', jobs_completed_utc=clock.isoformat(), jobs=len(jobs),
                   statuses={'passed': len(jobs) - len(nonfinite)}, nonfinite_jobs=list(nonfinite), stages=len(jobs) + 1,
                   chronos2_gate=dict(status='passed', clone_final_state_sha256='cc' * 32), design_sha256=M.DESIGN_SHA,
                   worlds_manifest_sha256=dom['manifest_sha'], created_utc=clock.isoformat(), archive_sha256='aa' * 32, archive_bytes=1,
                   parts=1, extracted_files=1, verifier_sha256=fr['files'][AD.VERIFIER])
        path = root / f'{session}_verification.json'
        path.write_text(json.dumps(rec))
        out.append((path, run))
    return out


@pytest.fixture(scope='module')
def analysis(env, dom, W, tmp_path_factory):
    """The family's analysis outside the test mode: (result, rows, keep, sessions, Block-1 rows)."""
    sess = write_sessions(tmp_path_factory.mktemp('runs'), FAMILY, W, env['design'], dom)
    result, rows, b1, keep = AD.analyze(DOMAIN, FAMILY, sess[0][0], sess[1][0])
    return result, rows, keep, sess, b1


@pytest.fixture(scope='module')
def L(W):
    """The family's losses recomputed from the synthetic medians."""
    out = {}
    for w, wi in W.items():
        models = ('F',) + TP.POLICIES + (AD.BRIDGE if wi['bridge'] else ())
        out[w] = {m: AD.losses_of(synth(w, m, wi), wi) for m in models}
    return out


def keyed(rows):
    return {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}


def native(world, model, wi, metric='scaled_mae'):
    """Losses through the frozen Block-1 loss function (base metrics) or recomputed by hand (flag-masked)."""
    med = synth(world, model, wi)
    if metric in ('scaled_mae', 'mae'):
        return B1S.native_losses(med, wi['targets'], wi['scale7'])[metric]
    if metric == 'scaled_mae_lag1':
        return B1S.native_losses(med, wi['targets'], wi['scale1'])['scaled_mae']
    err = np.abs(med.astype(np.float64) - wi['targets'].astype(np.float64))
    out = np.full((3, 64), np.nan)
    for t in range(3):
        for u in range(64):
            keep = ~wi['flags'][t, u]
            if keep.any():
                out[t, u] = err[t, u][keep].mean() / float(wi['scale7'][u])
    return out


def own_tau(world, pol, wi, strata=range(4), metric='scaled_mae'):
    delta = native(world, pol, wi, metric)[0] - native(world, 'C', wi, metric)[0]
    z = wi['masks'][pol]
    return np.mean([delta[(wi['strata'] == k) & (z == 1)].mean() for k in strata])


# ---------------------------------------------------------------- records, identities, pooling, draws

def test_records_equal_the_frozen_scorer(analysis, W):
    _, rows, _, _, _ = analysis
    by_key = keyed(rows)
    cases = [('world_01', 'scaled_mae', 'Q', 'overall'), ('world_05', 'mae', 'L', 'stratum_2'), ('world_10', 'scaled_mae_lag1', 'T', 'overall'),
             ('world_14', 'scaled_mae', 'T', 'stratum_3'), ('world_16', 'mae', 'Z_complement', 'overall'), ('world_09', 'scaled_mae', 'R', 'stratum_0'),
             ('world_02', 'scaled_mae', 'Q_sd', 'overall'), ('world_04', 'scaled_mae_lag1', 'Z_sd', 'stratum_1'), ('world_12', FLAG, 'S', 'overall'),
             ('world_03', FLAG, 'L', 'stratum_1')]      # flagged days but every unit-period of the scope has a loss: frozen record()
    for world, metric, pol, scope in cases:
        wi = W[world]
        control = 'C_sd' if pol in ('Z_sd', 'Q_sd') else 'C'
        if metric == FLAG:
            losses = {m: AD.flag_masked_loss(synth(world, m, wi), wi) for m in ('F', pol, control)}
        else:
            losses = {m: native(world, m, wi, metric) for m in ('F', pol, control)}
        direct = S.record(losses, pol, control, wi['masks'][pol], wi['w'], scope)
        row = by_key[(world, metric, pol, scope)]
        assert row['defined'] and row['control'] == control and row['batch'] == ('a' if int(world[-2:]) <= 8 else 'b')
        assert all(row[k] == v for k, v in direct.items()), (world, metric, pol, scope)
    assert ('world_05', 'scaled_mae', 'Q_sd', 'overall') not in by_key and ('world_04', FLAG, 'Q_sd', 'overall') in by_key


def test_identities_hold_in_every_record(analysis, W):
    result, rows, _, _, _ = analysis
    defined = [r for r in rows if r['defined']]
    assert len(defined) == len(rows) == result['record_count'] == 16 * 4 * (5 * 6 + 3) + 4 * 4 * 2 * 5
    frozen_form = [r for r in defined if not r.get('unit_periods_left_out')]          # the frozen record()
    assert max(r['max_identity_residual'] for r in frozen_form) <= 1e-12
    assert result['max_identity_residual'] == max(r['max_identity_residual'] for r in defined) <= S.RELATIVE_TOLERANCE   # exact only
    assert result['composition_identity']['max_residual_by_batch_set']['all'] <= 1e-12
    for r in defined:
        if r['tau'] is None or r['sigma_X'] is None:
            continue
        assert abs(r['DE'] - (r['tau'] - r['sigma_X'])) <= 1e-15
        if not r.get('unit_periods_left_out'):           # the frozen form over the whole scope
            pi = r['saturation_in_scope']
            assert abs(r['I'] - (pi * r['tau'] + (1 - pi) * r['sigma_X'])) <= 1e-12 * max(1.0, abs(r['I']))
            if r['sigma_sib'] is not None and r['sigma_far'] is not None:
                share = r['n_sib'] / (r['n_sib'] + r['n_far'])
                assert abs(r['sigma_X'] - (share * r['sigma_sib'] + (1 - share) * r['sigma_far'])) <= 1e-12 * max(1.0, abs(r['sigma_X']))
    # records of record_subset (flag-masked, a unit-period without a loss in scope): the base-plan identity with the kept
    # exposed share is reported; it is part of max_identity_residual only where it is exact (review F3)
    subset = [r for r in defined if r.get('unit_periods_left_out')]
    assert subset and all(r['world'] == 'world_03' and r['metric'] == FLAG for r in subset)
    exact, uneven = [], []
    for r in subset:
        wi = W[r['world']]
        z = wi['masks'][r['policy']]
        kept = np.isin(wi['strata'], r['scope_strata']) & wi['valid'][0]
        assert r['saturation_kept'] == float(z[kept].mean()) and r['n_exposed'] == int((z[kept] == 1).sum())
        assert r['max_identity_residual'] <= S.RELATIVE_TOLERANCE                         # arithmetic check only
        if wi['valid'][0][np.isin(wi['strata'], r['scope_strata'])].all():                  # no pre-period loss left out
            assert r['saturation_kept'] == r['saturation_in_scope']
        if r['tau'] is None or r['sigma_X'] is None:
            assert r['I_identity_residual_kept_share'] is None and r['I_identity_kept_share_exact'] is None
            continue
        control = 'C_sd' if r['policy'] in AD.BRIDGE_TREATED else 'C'
        losses = np.stack([native(r['world'], m, wi, FLAG) for m in (r['policy'], control, 'F')])
        in_scope = np.isin(wi['strata'], r['scope_strata'])[None, :] & wi['valid']
        magnitude = max(1.0, float(np.max(np.abs(losses[:, in_scope]))))
        pk = r['saturation_kept']
        own = abs(r['I'] - (pk * r['tau'] + (1 - pk) * r['sigma_X'])) / magnitude
        assert abs(r['I_identity_residual_kept_share'] - own) <= 1e-15
        shares = {float(z[(wi['strata'] == k) & wi['valid'][0]].mean()) for k in r['scope_strata'] if ((wi['strata'] == k) & wi['valid'][0]).any()}
        assert r['I_identity_kept_share_exact'] is (len(shares) == 1)
        if len(shares) == 1:                             # the same kept share in every stratum: exact, part of the maximum
            assert r['I_identity_residual_kept_share'] <= min(r['max_identity_residual'], S.RELATIVE_TOLERANCE)
            exact.append(r)
        else:                                            # descriptive only: larger than every checked residual
            assert r['I_identity_residual_kept_share'] > r['max_identity_residual']
            uneven.append(r['I_identity_residual_kept_share'])
    s = keyed(rows)[('world_03', FLAG, 'S', 'overall')]  # stratum 0 lost its exposed unit: shares 0, 1/16, 1/16, 1/16
    assert s['saturation_kept'] == 3 / 63 != s['saturation_in_scope'] == 1 / 16 and s['I_identity_kept_share_exact'] is False
    assert exact and uneven and min(uneven) > 1e-12 and s['I_identity_residual_kept_share'] > 1e-6 >= s['max_identity_residual']


def test_kept_share_identity_enters_the_maximum_only_when_exact(W, L, monkeypatch):
    """Review F3 as corrected: with unequal kept shares the base-plan form with saturation_kept is reported (flag False)
    but neither checked against the tolerance nor part of max_identity_residual; with equal shares it is checked with the
    scorer's tolerance and enters max_identity_residual (flag True)."""
    wi = W['world_03']
    u_s = int(np.flatnonzero(~wi['valid'][0])[0])                   # stratum 0 unit without a pre-period loss
    z = wi['masks']['Z']
    even = wi['valid'].copy()                                       # one more pre-period unit of the same Z group left out
    for k in (1, 2, 3):                                             # in strata 1-3: every stratum keeps the same Z share
        even[0, 16 * k + int(np.flatnonzero(z[16 * k:16 * k + 16] == z[u_s])[0])] = False
    checked = []
    real = S._check

    def spy(store, left, right, magnitude):
        checked.append((left, right))
        real(store, left, right, magnitude)
    monkeypatch.setattr(S, '_check', spy)
    cases = (('S', 'overall', wi['valid'], False), ('Q', 'overall', wi['valid'], False),
             ('Z', 'stratum_0', wi['valid'], True), ('Z', 'overall', even, True))
    for pol, scope, keep, exact in cases:
        checked.clear()
        r = AD.record_subset({m: L['world_03'][m][FLAG] for m in ('F', pol, 'C')}, pol, 'C', wi['masks'][pol], wi['w'], scope, keep)
        form = (r['I'], r['saturation_kept'] * r['tau'] + (1 - r['saturation_kept']) * r['sigma_X'])
        assert r['I_identity_kept_share_exact'] is exact and r['max_identity_residual'] <= S.RELATIVE_TOLERANCE, (pol, scope)
        assert (form in checked) is exact, (pol, scope)              # checked (and in the maximum) only when exact
        assert r['saturation_kept'] != r['saturation_in_scope']      # a pre-period unit was left out in every case
        if exact:
            assert r['I_identity_residual_kept_share'] <= r['max_identity_residual']
        else:
            assert r['I_identity_residual_kept_share'] > 1e3 * S.RELATIVE_TOLERANCE


def test_pooled_points_equal_direct_computation(analysis, W):
    result = analysis[0]
    worlds = list(W)
    pq = result['pooled']
    q = pq['scaled_mae']['Q']['overall']['all']['quantities']
    assert abs(q['tau']['point'] - np.mean([own_tau(w, 'Q', W[w]) for w in worlds])) < 1e-12
    assert q['tau']['interval'][0] <= q['tau']['point'] <= q['tau']['interval'][1]
    assert q['tau']['point'] < 0 and q['sigma_sib']['point'] < q['sigma_far']['point'] < 0   # synthetic structure
    taus, fars = [], []
    for w in worlds:
        wi = W[w]
        z, twin = wi['masks']['S'], np.arange(64) ^ 1
        delta = native(w, 'S', wi)[0] - native(w, 'C', wi)[0]
        taus.append(own_tau(w, 'S', wi))
        fars.append(np.mean([delta[(wi['strata'] == k) & (z == 0) & (z[twin] == 0)].mean() for k in range(4)]))
    assert abs(pq['scaled_mae']['S']['overall']['all']['quantities']['lambda_far']['point'] - np.mean(fars) / np.mean(taus)) < 1e-12
    half = [own_tau(w, p, W[w]) for w in worlds for p in A.HALF]
    assert len(half) == 48 and abs(pq['scaled_mae']['half_pooled']['overall']['all']['quantities']['tau']['point'] - np.mean(half)) < 1e-12
    assert abs(pq['mae']['L']['stratum_2']['all']['quantities']['tau']['point'] - np.mean([own_tau(w, 'L', W[w], [2], 'mae') for w in worlds])) < 1e-12
    lag1 = pq['scaled_mae_lag1']['Z']['overall']['all']['quantities']['tau']['point']
    assert abs(lag1 - np.mean([own_tau(w, 'Z', W[w], metric='scaled_mae_lag1') for w in worlds])) < 1e-12
    rec = pq['scaled_mae']['Q']['overall']['all']['quantities']
    assert abs(rec['recovery_G']['point'] - rec['Ghat']['point'] / rec['tau']['point']) < 1e-12
    flag_r = pq[FLAG]['R']['overall']['all']['quantities']['tau']['point']   # R: the all-flagged pre unit may be exposed or not
    vals = []
    for w in worlds:
        wi = W[w]
        delta = native(w, 'R', wi, FLAG)[0] - native(w, 'C', wi, FLAG)[0]
        z = wi['masks']['R']
        vals.append(np.mean([np.nanmean(delta[(wi['strata'] == k) & (z == 1)]) for k in range(4)]))
    assert abs(flag_r - np.mean(vals)) < 1e-12
    c = result['saturation_contrasts']['scaled_mae']['all']['lambda_far[S]-lambda_far[Q]']
    assert abs(c['point'] - (pq['scaled_mae']['S']['overall']['all']['quantities']['lambda_far']['point']
                             - pq['scaled_mae']['Q']['overall']['all']['quantities']['lambda_far']['point'])) < 1e-12
    assert set(result['pooled']) == set(AD.METRICS) and set(result['batch_sets']) == {'all'}


def test_bootstrap_draws_follow_the_plan_generator(analysis, W):
    result, rows, keep, _, _ = analysis
    by_key = keyed(rows)
    worlds = list(W)
    index = AD.bootstrap_index(MASTER, 16)
    rng = np.random.default_rng(np.random.SeedSequence([1475126061, 40]))
    draws = rng.integers(0, 16, size=(10000, 16))
    assert set(index) == {'all'} and np.array_equal(index['all'], draws)
    sums, counts, _, excluded, partial = AD.group_arrays(by_key, 'Q', 'overall', 'mae', ['sigma_far'], worlds, {w: W[w]['w'] for w in worlds})
    assert excluded == [] and partial == {}
    for b in range(3):
        drawn = [worlds[i] for i in draws[b]]
        manual = np.mean([by_key[(w, 'scaled_mae', 'L', 'overall')]['tau'] for w in drawn])
        assert abs(keep['scaled_mae__L__all__tau'][b] - manual) < 1e-12
        fars = [by_key[(w, 'mae', 'Q', 'overall')]['sigma_far'] for w in drawn]
        assert abs(A.pooled_draws(sums, counts[:, :, 0], draws[b:b + 1])[0, 0] - np.mean(fars)) < 1e-12
    assert result['bootstrap']['seed_sequence'] == [MASTER, 40] and result['bootstrap']['draws'] == 10000
    lam = result['pooled']['scaled_mae']['S']['overall']['all']['quantities']['lambda_sib']
    assert lam['interval'] == [float(x) for x in np.quantile(keep['scaled_mae__S__all__lambda_sib'], [0.025, 0.975])]


def test_T_uses_t_strata_of_the_local_index(analysis, W, env):
    result, rows, _, _, _ = analysis
    by_key = keyed(rows)
    worlds = list(W)
    local = {w: W[w]['w'] for w in worlds}
    assert [local[w] for w in worlds] == list(range(16))
    _, counts, _, _, _ = AD.group_arrays(by_key, 'T', 'overall', 'scaled_mae', ['tau'], worlds, local)
    for i, w in enumerate(worlds):
        meta = json.loads((env['worlds'] / w / 'world_metadata.json').read_text())
        assert meta['local_index'] == i and meta['t_strata'] == list(TP.t_strata(i))
        assert [k for k in range(4) if counts[i, k, 0] == 1] == list(TP.t_strata(i)) and counts[i].sum() == 2
    per, unexp = {k: [] for k in range(4)}, {k: [] for k in range(4)}
    for w in worlds:
        wi = W[w]
        delta = native(w, 'T', wi)[0] - native(w, 'C', wi)[0]
        for k in range(4):
            if k in TP.t_strata(local[w]):
                per[k].append(own_tau(w, 'T', wi, strata=[k]))
            else:
                unexp[k].append(delta[16 * k:16 * k + 16].mean())
    assert all(len(v) == 8 for v in per.values()) and all(len(v) == 8 for v in unexp.values())
    tau_t = np.mean([np.mean(v) for v in per.values()])
    assert abs(result['pooled']['scaled_mae']['T']['overall']['all']['quantities']['tau']['point'] - tau_t) < 1e-12
    u = result['T_unexposed_strata']['scaled_mae']['all']
    assert abs(u['mean_change_unexposed_strata']['point'] - np.mean([np.mean(v) for v in unexp.values()])) < 1e-12
    assert abs(u['ratio_to_tau_T']['point'] - np.mean([np.mean(v) for v in unexp.values()]) / tau_t) < 1e-10


def test_control_bridge_is_same_date_minus_previous_year(analysis, W):
    result, rows, _, _, _ = analysis
    by_key = keyed(rows)
    bridge_worlds = [w for w in W if W[w]['bridge']]
    assert bridge_worlds == ['world_01', 'world_02', 'world_03', 'world_04'] == result['worlds']['bridge_worlds']
    for metric in AD.METRICS:
        for main, bridge in (('Q', 'Q_sd'), ('Z', 'Z_sd')):
            br = result['control_bridge'][metric][f'{main}_vs_{bridge}']
            assert br['n_worlds'] == 4
            for w in bridge_worlds:
                a, b = by_key[(w, metric, main, 'overall')], by_key[(w, metric, bridge, 'overall')]
                assert a['control'] == 'C' and b['control'] == 'C_sd'
                for q, v in br['per_world'][w].items():
                    assert v['same_date'] == b[q] and v['previous_year'] == a[q] and v['difference'] == b[q] - a[q]
            assert br['mean_over_worlds']['tau']['difference'] == A.fmean([br['per_world'][w]['tau']['difference'] for w in bridge_worlds])
    wi = W['world_02']
    direct = S.record({m: native('world_02', m, wi) for m in ('F', 'Z_sd', 'C_sd')}, 'Z_sd', 'C_sd', wi['masks']['Z'], wi['w'])
    assert by_key[('world_02', 'scaled_mae', 'Z_sd', 'overall')]['tau'] == direct['tau'] != by_key[('world_02', 'scaled_mae', 'Z', 'overall')]['tau']
    assert np.array_equal(wi['masks']['Z_sd'], wi['masks']['Z']) and not wi['masks']['C_sd'].any()


# ---------------------------------------------------------------- flag masking

def test_flag_masking_drops_flagged_days_and_unit_periods(analysis, W, env):
    result, rows, _, _, _ = analysis
    by_key = keyed(rows)
    e, wi = env['edits'], W['world_03']
    u_p, u_s, u_q = e['partial'], e['all_pre'], e['all_post_near']
    days = [d for d in range(16) if d not in (0, 3, 7)]
    for model in ('F', 'C', 'S', 'Q', 'Q_sd'):
        med = synth('world_03', model, wi)
        got = AD.flag_masked_loss(med, wi)
        err = np.abs(med.astype(np.float64) - wi['targets'].astype(np.float64))
        assert abs(got[0, u_p] - err[0, u_p, days].mean() / float(wi['scale7'][u_p])) <= 1e-15 * abs(got[0, u_p])
        assert np.isnan(got[0, u_s]) and np.isnan(got[1, u_q]) and int(np.isnan(got).sum()) == 2   # the same unit-periods for every model
        plain = B1S.native_losses(med, wi['targets'], wi['scale7'])['scaled_mae']
        clean = ~wi['flags'].any(axis=2)
        assert np.array_equal(got[clean], plain[clean])                     # bit for bit where no day is flagged
    assert np.array_equal(~wi['valid'], np.isin(np.arange(3)[:, None] * 64 + np.arange(64), [u_s, 64 + u_q]))
    # S exposes one unit per stratum: its stratum-0 unit has no pre-period loss, so stratum 0 leaves tau
    z = wi['masks']['S']
    assert z[u_s] == 1 and u_s < 16
    delta = native('world_03', 'S', wi, FLAG)[0] - native('world_03', 'C', wi, FLAG)[0]
    r = by_key[('world_03', FLAG, 'S', 'overall')]
    assert r['unit_periods_left_out'] == 2 and r['n_exposed'] == 3          # both unit-periods lie in the overall scope
    assert abs(r['tau'] - np.mean([delta[(wi['strata'] == k) & (z == 1)].mean() for k in (1, 2, 3)])) < 1e-12
    assert abs(r['sigma_X'] - np.mean([np.nanmean(delta[(wi['strata'] == k) & (z == 0)]) for k in range(4)])) < 1e-12
    r0 = by_key[('world_03', FLAG, 'S', 'stratum_0')]
    assert r0['tau'] is None and r0['lambda_sib'] is None and r0['sigma_sib'] is not None and r0['unit_periods_left_out'] == 1
    pooled0 = result['pooled'][FLAG]['S']['stratum_0']['all']
    assert pooled0['quantity_left_out_of_records']['tau'] == ['world_03']
    others = [own_tau(w, 'S', W[w], [0], FLAG) for w in W if w != 'world_03']
    assert abs(pooled0['quantities']['tau']['point'] - np.mean(others)) < 1e-12
    # Q: the post_near target of an exposed stratum-3 unit is all flagged; sigma_T_near drops it, tau keeps it
    zq = wi['masks']['Q']
    dq = native('world_03', 'Q', wi, FLAG) - native('world_03', 'C', wi, FLAG)
    rq = by_key[('world_03', FLAG, 'Q', 'overall')]
    assert zq[u_q] == 1 and rq['unit_periods_left_out'] == 2 and rq['n_exposed'] == 16
    assert abs(rq['sigma_T_near'] - np.mean([np.nanmean(dq[1][(wi['strata'] == k) & (zq == 1)]) for k in range(4)])) < 1e-12
    assert abs(rq['tau'] - np.mean([np.nanmean(dq[0][(wi['strata'] == k) & (zq == 1)]) for k in range(4)])) < 1e-12
    assert by_key[('world_03', FLAG, 'Q', 'stratum_3')]['unit_periods_left_out'] == 1
    assert by_key[('world_03', FLAG, 'Q', 'stratum_1')]['unit_periods_left_out'] == 0
    # the base metrics are untouched by flags
    plain = {m: native('world_03', m, wi) for m in ('F', 'S', 'C')}
    assert by_key[('world_03', 'scaled_mae', 'S', 'overall')]['tau'] == S.record(plain, 'S', 'C', z, wi['w'])['tau']
    # unit-level quantities leave the unit out: T unexposed strata of world_03 (T strata 2, 3) and the S bins
    assert TP.t_strata(2) == (2, 3)
    assert sum(v['n_exposed'] for v in result['bins'][FLAG]['S']['all']['bins'].values()) == 16 * 4 - 1
    assert sum(v['n_exposed'] for v in result['bins']['scaled_mae']['S']['all']['bins'].values()) == 16 * 4
    unexp = {k: [] for k in range(4)}
    for w in W:
        x = W[w]
        dt = native(w, 'T', x, FLAG)[0] - native(w, 'C', x, FLAG)[0]
        for k in range(4):
            if k not in TP.t_strata(x['w']):
                unexp[k].append(np.nanmean(dt[16 * k:16 * k + 16]))
    got = result['T_unexposed_strata'][FLAG]['all']['mean_change_unexposed_strata']['point']
    assert abs(got - np.mean([np.mean(v) for v in unexp.values()])) < 1e-12
    fm = result['flag_masking']
    assert fm['unit_periods_without_loss'] == 2 and fm['per_world']['world_03']['unit_periods_without_loss'] == [['pre', u_s], ['post_near', u_q]]
    assert fm['flagged_target_days'] == 7 + 3 + 16 + 16 + 2


def test_record_subset_equals_the_frozen_record_when_nothing_is_left_out(W):
    wi = W['world_07']
    losses = {m: native('world_07', m, wi) for m in ('F', 'C', 'Q', 'T', 'Z')}
    keep = np.ones((3, 64), dtype=bool)
    for pol, scope in (('Q', 'overall'), ('Q', 'stratum_1'), ('T', 'overall'), ('Z', 'overall')):
        if pol == 'T' and scope != 'overall':
            continue
        a = S.record(losses, pol, 'C', wi['masks'][pol], wi['w'], scope)
        b = AD.record_subset(losses, pol, 'C', wi['masks'][pol], wi['w'], scope, keep)
        assert list(a) + ['saturation_kept', 'I_identity_residual_kept_share', 'I_identity_kept_share_exact'] == list(b)
        assert all(a[k] == b[k] for k in a if k not in ('max_identity_residual', 'composition_identity_residual'))
        assert b['saturation_kept'] == b['saturation_in_scope'] and b['I_identity_kept_share_exact'] is True
        assert b['I_identity_residual_kept_share'] <= b['max_identity_residual'] <= 1e-12


def test_domain_similarity_mirrors_the_frozen_measure(W):
    pc = W['world_05']['ev']['pre_context']
    assert np.array_equal(AD.unit_vectors(np.abs(pc), np.log1p), A.unit_vectors(np.abs(pc)))
    assert np.array_equal(AD.diff_unit_vectors(np.abs(pc[:, :16]), np.log1p), A.diff_log_unit_vectors(np.abs(pc[:, :16])))

    def scalar(x, y):   # weekday-removed first-difference correlation of raw values (GHCN)
        vs = []
        for s in (x, y):
            a = s.astype(np.float64)
            a = np.array([a[i] - np.mean(a[i % 7::7]) for i in range(128)])
            vs.append(np.diff(a))
        return float(np.corrcoef(vs[0], vs[1])[0, 1])
    wi = W['world_11']
    for p in (0, 9, 30):
        assert abs(wi['sim_bin'][p] - scalar(wi['ev']['pre_context'][2 * p], wi['ev']['pre_context'][2 * p + 1])) < 1e-10
    usgs = AD.TRANSFORMS['usgs'](np.array([-3.0, 0.0, 9.0]))
    assert np.array_equal(usgs, np.log1p([0.0, 0.0, 9.0]))


# ---------------------------------------------------------------- distance covariate, spatial bootstrap, hemispheres

def test_distance_bins_against_a_hand_computed_haversine(analysis, W, env):
    result = analysis[0]
    assert DC.R_EARTH == 6371.0088
    assert abs(DC.haversine(0.0, 0.0, 1.0, 0.0) - 6371.0088 * math.pi / 180) < 1e-9 and abs(DC.haversine(0.0, 0.0, 1.0, 0.0) - 111.19508) < 1e-5
    assert [AD.distance_bin(x) for x in (0.0, 99.999, 100.0, 299.9, 300.0, 999.0, 1000.0, 5000.0)] == [0, 0, 1, 1, 2, 2, 3, 3]
    wi = dict(W['world_05'])                       # units on the equator, 0.5 degree apart
    lon = 0.5 * np.arange(64)
    wi['dist'] = np.array([[DC.haversine(lon[i], 0.0, lon[j], 0.0) for j in range(64)] for i in range(64)])
    step = 6371.0088 * math.pi / 360
    got = AD.far_distances({'world_05': wi}, 'L')['world_05']
    z, twin = wi['masks']['L'], np.arange(64) ^ 1
    exposed = np.flatnonzero(z == 1)
    want = [(u, step * min(abs(u - j) for j in exposed)) for u in range(64) if z[u] == 0 and z[twin[u]] == 0]
    assert [u for u, _ in got] == [u for u, _ in want] and len(got) == 48
    assert max(abs(a - b) for (_, a), (_, b) in zip(got, want)) < 1e-9
    # integration: independent great-circle distances (chord of unit vectors) from the station coordinates
    st = env['stations']
    n_far, sums = np.zeros(4), np.zeros(4)
    for w in W:
        x = W[w]
        v = np.array([[math.cos(math.radians(st[s]['lat'])) * math.cos(math.radians(st[s]['lon'])),
                       math.cos(math.radians(st[s]['lat'])) * math.sin(math.radians(st[s]['lon'])), math.sin(math.radians(st[s]['lat']))]
                      for s in x['stations']])
        km = 2 * 6371.0088 * np.arcsin(np.minimum(1.0, np.linalg.norm(v[:, None] - v[None], axis=2) / 2))
        assert np.abs(km - x['dist']).max() < 1e-6
        z = x['masks']['L']
        delta = native(w, 'L', x)[0] - native(w, 'C', x)[0]
        exposed = np.flatnonzero(z == 1)
        for u in range(64):
            if z[u] == 0 and z[twin[u]] == 0:
                b = int(np.searchsorted([100.0, 300.0, 1000.0], km[u, exposed].min(), side='right'))
                n_far[b] += 1; sums[b] += delta[u]
    res = result['bins']['scaled_mae']['L']['all']['distance_covariate']
    assert res['edges_km'] == [100.0, 300.0, 1000.0] and (n_far > 0).all()
    for b, label in enumerate(AD.DISTANCE_BINS):
        assert res['bins'][label]['n_far'] == n_far[b]
        assert abs(res['bins'][label]['sigma_far']['point'] - sums[b] / n_far[b]) < 1e-12
    tau_l = result['pooled']['scaled_mae']['L']['overall']['all']['quantities']['tau']['point']
    assert abs(res['bins'][AD.DISTANCE_BINS[3]]['sigma_far_over_pooled_tau']['point'] - sums[3] / n_far[3] / tau_l) < 1e-12
    assert 'distance_covariate' not in result['bins']['scaled_mae']['Z']['all']
    assert 'distance_covariate' in result['bins'][FLAG]['T']['all']


def test_usgs_clusters_transform_and_huc8_rule(env, monkeypatch):
    """The USGS paths on the GHCN copy with synthetic huc8 codes: HUC2 clusters, log1p after clipping at 0, the huc8 rule."""
    dom = AD.domain_inputs(DOMAIN, M.design())          # the runner loaders point at the formal copy again
    stations = {}
    for i, w in enumerate(dom['worlds']):
        units = json.loads((env['worlds'] / w / 'world_metadata.json').read_text())['units']
        for p in range(32):
            for u in units[2 * p:2 * p + 2]:
                stations[u['station']] = dict(env['stations'][u['station']], huc8=f'{1 + (i + p) % 18:02d}{p:06d}')
    dom_u = dict(dom, domain='usgs', transform=AD.TRANSFORMS['usgs'], stations=stations)
    monkeypatch.setitem(M.STATE, 'domain', 'usgs')
    wi = AD.world_inputs('world_05', dom_u)
    assert wi['cluster'] == [stations[s]['huc8'][:2] for s in wi['stations']]
    labels, cidx = AD.spatial_clusters({'world_05': wi}, ['world_05'])
    assert labels == sorted(set(wi['cluster'])) and [labels[i] for i in cidx['world_05']] == wi['cluster']
    pc = wi['ev']['pre_context'].astype(np.float64)
    assert (pc < 0).any()                                  # temperatures below 0 exercise the clipping
    for p in (1, 12, 27):
        vs = []
        for x in (pc[2 * p], pc[2 * p + 1]):
            a = np.log1p(np.clip(x, 0.0, None))
            vs.append(np.diff(np.array([a[i] - np.mean(a[i % 7::7]) for i in range(128)])))
        want = 0.0 if min(np.var(vs[0]), np.var(vs[1])) == 0 else float(np.corrcoef(vs[0], vs[1])[0, 1])
        assert abs(wi['sim_bin'][p] - want) < 1e-10
    first, second = (u['station'] for u in json.loads((env['worlds'] / 'world_05/world_metadata.json').read_text())['units'][:2])
    dom_u['stations'] = dict(stations, **{first: dict(stations[first], huc8='99999999')})
    with pytest.raises(RuntimeError, match='different huc8'):
        AD.world_inputs('world_05', dom_u)
    dom_u['stations'] = dict(stations, **{s: dict(stations[s], huc8='0101') for s in (first, second)})
    with pytest.raises(RuntimeError, match='8-digit huc8'):
        AD.world_inputs('world_05', dom_u)
    monkeypatch.setitem(M.STATE, 'domain', 'ghcn')
    with pytest.raises(RuntimeError, match='point at other worlds'):
        AD.world_inputs('world_05', dom_u)


def weighted_world_value(delta, members, strata, weight, scope):
    """Brute force: within each stratum the weighted mean over the members, strata without weight left out, equal weights."""
    parts = [np.sum(weight[m] * delta[m]) / np.sum(weight[m]) for m in (members & (strata == k) for k in scope) if np.sum(weight[m]) > 0]
    return np.mean(parts) if parts else None


def test_spatial_bootstrap(analysis, W, L):
    result = analysis[0]
    worlds = list(W)
    labels, cidx = AD.spatial_clusters(W, worlds)
    assert labels == sorted({(math.floor(W[w]['lat'][u] / 5), math.floor(W[w]['lon'][u] / 5)) for w in worlds for u in range(64)})
    K = len(labels)
    wm, cm = AD.spatial_index(MASTER, 16, K)
    rng = np.random.default_rng(np.random.SeedSequence([MASTER, 41]))
    for b in range(4):
        wd, cd = rng.integers(0, 16, size=16), rng.integers(0, K, size=K)
        assert np.array_equal(wm[b], np.bincount(wd, minlength=16)) and np.array_equal(cm[b], np.bincount(cd, minlength=K))
    for group in AD.SPATIAL_GROUPS:            # all weights 1: the main point estimates
        got = AD.spatial_group(L, W, worlds, group, cidx, np.ones((1, 16)), np.ones((1, K)))
        main = result['pooled']['scaled_mae'][group]['overall']['all']['quantities']
        for q in AD.SPATIAL_QUANTITIES:
            if q in got:
                assert abs(got[q][0] - main[q]['point']) <= 1e-12 * max(1.0, abs(main[q]['point'])), (group, q)
    twin = np.arange(64) ^ 1
    for b in (0, 7):                            # one draw by brute force: Q (one column) and T (stratum columns)
        num_q = den_q = 0.0
        tcol = {k: [0.0, 0.0] for k in range(4)}
        for i, w in enumerate(worlds):
            x = W[w]
            weight = cm[b][cidx[w]]
            dq = L[w]['Q']['scaled_mae'][0] - L[w]['C']['scaled_mae'][0]
            v = weighted_world_value(dq, (x['masks']['Q'] == 0) & (x['masks']['Q'][twin] == 0), x['strata'], weight, range(4))
            if v is not None:
                num_q += wm[b, i] * v; den_q += wm[b, i]
            dt = L[w]['T']['scaled_mae'][0] - L[w]['C']['scaled_mae'][0]
            for k in TP.t_strata(x['w']):
                v = weighted_world_value(dt, x['masks']['T'] == 1, x['strata'], weight, [k])
                if v is not None:
                    tcol[k][0] += wm[b, i] * v; tcol[k][1] += wm[b, i]
        got_q = AD.spatial_group(L, W, worlds, 'Q', cidx, wm[b:b + 1], cm[b:b + 1])
        assert abs(got_q['sigma_far'][0] - num_q / den_q) < 1e-12
        got_t = AD.spatial_group(L, W, worlds, 'T', cidx, wm[b:b + 1], cm[b:b + 1])['tau'][0]
        want_t = np.mean([s / c for s, c in tcol.values()]) if all(c > 0 for _, c in tcol.values()) else np.nan
        assert (np.isnan(got_t) and np.isnan(want_t)) or abs(got_t - want_t) < 1e-12
    full = AD.spatial_group(L, W, worlds, 'L', cidx, wm, cm)
    sp = result['spatial_bootstrap']
    main = result['pooled']['scaled_mae']['L']['overall']['all']['quantities']
    assert sp['quantities']['L']['lambda_far'] == A.summarize_draws(main['lambda_far']['point'], full['lambda_far'])
    assert sp['clusters']['K'] == K and sum(sp['clusters']['evaluation_units']) == 16 * 64 and sp['generator']['seed_sequence'] == [MASTER, 41]
    assert sp['quantities']['T']['tau']['draws_dropped'] > 0 and set(sp['quantities']['half_pooled']) == {'tau', 'sigma_sib', 'lambda_sib'}
    # (sigma_sib - sigma_far)/tau: pooled sigma_sib minus pooled sigma_far over pooled tau, as the main pooled quantities
    # (review F4); T by brute force in 60 draws, where the pooled per-world difference often differs
    n = 60
    got = AD.spatial_group(L, W, worlds, 'T', cidx, wm[:n], cm[:n])['sib_minus_far_over_tau']
    groups = dict(tau=lambda z: z == 1, sib=lambda z: (z == 0) & (z[twin] == 1), far=lambda z: (z == 0) & (z[twin] == 0))
    differ = 0
    for b in range(n):
        cols = {q: [[0.0, 0.0] for _ in range(4)] for q in ('tau', 'sib', 'far', 'diff')}
        for i, w in enumerate(worlds):
            x = W[w]
            dt = L[w]['T']['scaled_mae'][0] - L[w]['C']['scaled_mae'][0]
            for k in TP.t_strata(x['w']):
                v = {q: weighted_world_value(dt, sel(x['masks']['T']), x['strata'], cm[b][cidx[w]], [k]) for q, sel in groups.items()}
                v['diff'] = None if v['sib'] is None or v['far'] is None else v['sib'] - v['far']
                for q, value in v.items():
                    if value is not None:
                        cols[q][k][0] += wm[b, i] * value; cols[q][k][1] += wm[b, i]
        pooled = {q: np.mean([s / c for s, c in cs]) if all(c > 0 for _, c in cs) else np.nan for q, cs in cols.items()}
        ratio = lambda a, t: a / t if np.isfinite(a) and np.isfinite(t) and t != 0 else np.nan
        want, per_world = ratio(pooled['sib'] - pooled['far'], pooled['tau']), ratio(pooled['diff'], pooled['tau'])
        assert (np.isnan(got[b]) and np.isnan(want)) or abs(got[b] - want) < 1e-12, b
        differ += not ((np.isnan(want) and np.isnan(per_world)) or abs(want - per_world) < 1e-12)
    assert differ > 0                                # the two readings differ here, so the definition matters
    full_t = AD.spatial_group(L, W, worlds, 'T', cidx, wm, cm)
    main_t = result['pooled']['scaled_mae']['T']['overall']['all']['quantities']
    assert sp['quantities']['T']['sib_minus_far_over_tau'] == A.summarize_draws(main_t['sib_minus_far_over_tau']['point'],
                                                                               full_t['sib_minus_far_over_tau'])
    assert np.array_equal(full_t['sib_minus_far'], full_t['sigma_sib'] - full_t['sigma_far'], equal_nan=True)


def test_hemispheres_on_a_two_hemisphere_layout(analysis, W):
    result = analysis[0]
    hs = result['hemispheres']
    h = hs['hemispheres']
    for w in W:
        x = W[w]
        assert x['hemisphere'] == ['north' if (u // 2) % 2 == 0 else 'south' for u in range(64)]
    assert h['north']['pairs'] == h['south']['pairs'] == 16 * 16
    assert h['north']['worlds'] == h['south']['worlds'] == 16 and h['south']['pairs_per_world'] == {w: 16 for w in W}   # review F10
    assert hs['status'] == 'descriptive' and 'no minimum count' in hs['undefined']
    differ = 0
    for hemi in ('north', 'south'):
        vals, sibs, fars, counts, tcols = [], [], [], 0, {k: dict(tau=[], sib=[], far=[], diff=[]) for k in range(4)}
        twin = np.arange(64) ^ 1
        for w in W:
            x = W[w]
            inside = np.array([s == hemi for s in x['hemisphere']])
            delta = native(w, 'Q', x)[0] - native(w, 'C', x)[0]
            z = x['masks']['Q']
            parts = [delta[(x['strata'] == k) & (z == 1) & inside].mean() for k in range(4) if ((x['strata'] == k) & (z == 1) & inside).any()]
            if parts:
                vals.append(np.mean(parts))
            sib = (z == 0) & (z[twin] == 1) & inside
            sparts = [delta[(x['strata'] == k) & sib].mean() for k in range(4) if ((x['strata'] == k) & sib).any()]
            if sparts:
                sibs.append(np.mean(sparts))
            far = (z == 0) & (z[twin] == 0) & inside
            fparts = [delta[(x['strata'] == k) & far].mean() for k in range(4) if ((x['strata'] == k) & far).any()]
            if fparts:
                fars.append(np.mean(fparts))
            counts += int(((z == 1) & inside).sum())
            dt = native(w, 'T', x)[0] - native(w, 'C', x)[0]
            zt = x['masks']['T']
            for k in TP.t_strata(x['w']):
                sel = {q: (x['strata'] == k) & m & inside for q, m in (('tau', zt == 1), ('sib', (zt == 0) & (zt[twin] == 1)),
                                                                      ('far', (zt == 0) & (zt[twin] == 0)))}
                v = {q: dt[m].mean() for q, m in sel.items() if m.any()}
                for q, value in v.items():
                    tcols[k][q].append(value)
                if 'sib' in v and 'far' in v:
                    tcols[k]['diff'].append(v['sib'] - v['far'])
        q = h[hemi]['groups']['Q']
        assert abs(q['quantities']['tau']['point'] - np.mean(vals)) < 1e-12
        assert abs(q['quantities']['lambda_far']['point'] - np.mean(fars) / np.mean(vals)) < 1e-12
        assert abs(q['quantities']['sib_minus_far_over_tau']['point'] - (np.mean(sibs) - np.mean(fars)) / np.mean(vals)) < 1e-12
        assert q['unit_counts']['Q']['n_exposed'] == counts
        tq = h[hemi]['groups']['T']['quantities']
        pooled = {name: np.mean([np.mean(c[name]) for c in tcols.values()]) if all(c[name] for c in tcols.values()) else None
                  for name in ('tau', 'sib', 'far', 'diff')}
        if pooled['tau'] is not None:
            assert abs(tq['tau']['point'] - pooled['tau']) < 1e-12
        else:
            assert tq['tau']['point'] is None                          # a T stratum without a unit of the hemisphere
        want = None if None in (pooled['tau'], pooled['sib'], pooled['far']) else (pooled['sib'] - pooled['far']) / pooled['tau']
        per_world = None if None in (pooled['tau'], pooled['diff']) else pooled['diff'] / pooled['tau']
        got = tq['sib_minus_far_over_tau']['point']                     # pooled minus pooled over pooled tau (review F4)
        assert (got is None and want is None) or abs(got - want) < 1e-12
        differ += (want is None) != (per_world is None) or (want is not None and abs(want - per_world) > 1e-12)
    assert differ > 0                                                  # the pooled per-world difference would differ here
    total = h['north']['groups']['Q']['unit_counts']['Q']['n_exposed'] + h['south']['groups']['Q']['unit_counts']['Q']['n_exposed']
    assert total == 16 * 16 and set(h['south']['groups']) == set(AD.SPATIAL_GROUPS)


def test_hemisphere_counts_and_undefined_quantities(analysis, W, L):
    """Review F10: the split is descriptive and carries its counts; a hemisphere without the needed units leaves the
    quantity undefined, whatever the counts (no minimum)."""
    worlds = list(W)
    local = {w: W[w]['w'] for w in worlds}
    index = AD.bootstrap_index(MASTER, 16)
    north = {w: dict(W[w], hemisphere=['north'] * 64) if w in worlds[:12] else W[w] for w in worlds}   # 4 worlds keep both
    out = AD.hemispheres(L, north, worlds, local, index)
    h = out['hemispheres']
    assert h['south']['worlds'] == 4 and h['south']['pairs'] == 4 * 16 and h['north']['worlds'] == 16 and h['north']['pairs'] == 12 * 32 + 4 * 16
    assert h['south']['pairs_per_world'] == {w: 0 if w in worlds[:12] else 16 for w in worlds}
    q = h['south']['groups']['Q']
    assert q['unit_counts']['Q']['worlds_with_tau'] == 4 and q['quantities']['tau']['point'] is not None
    assert sum(1 for x in q['quantities'].values() if x['point'] is None) == 0
    allnorth = {w: dict(W[w], hemisphere=['north'] * 64) for w in worlds}
    s = AD.hemispheres(L, allnorth, worlds, local, index)['hemispheres']['south']
    assert s['pairs'] == s['worlds'] == 0
    for group, res in s['groups'].items():
        assert all(x['point'] is None and x['interval'] is None for x in res['quantities'].values()), group
    plan = json.loads((ROOT / 'protocol/tpami_domain_analysis_plan_v01.json').read_text())
    assert plan['hemispheres']['status'].startswith('descriptive') and 'pairs and worlds per hemisphere' in plan['hemispheres']['status']
    assert 'no minimum count' in plan['hemispheres']['status']
    assert 'pooled sigma_sib minus the pooled sigma_far' in plan['hemispheres']['quantities']
    sq = plan['spatial_bootstrap']['quantities']                     # review round 2, N1: exact for both metrics
    assert 'the pooled sigma_sib minus the pooled sigma_far, divided by the pooled tau' in sq
    assert 'for scaled MAE this equals the main pooled quantity' in sq and 'flag-masked metric keep the frozen per-record' in sq
    assert 'spatial bootstrap and the hemispheres use (notes 3 and 4)' in AD.PLAN_NOTES[0] and 'per-record difference (note 1)' in AD.PLAN_NOTES[2]
    assert 'which the main pools of the flag-masked metric keep, note 1' in AD.PLAN_NOTES[3]


def test_tau_ratio_with_synthetic_wikipedia_draws(analysis, env):
    result, _, keep, _, _ = analysis
    folder = env['wiki'] / FAMILY
    with np.load(folder / 'DRAWS.npz') as z:
        assert len(z.files) == 3 * 8 * 2 + (8 + 4 + 5 * 8) * 2       # the key set of the frozen Wikipedia analysis
        wiki = {(g, bs): z[f'scaled_mae__{g}__{bs}__tau'].copy() for g in ('Z', 'half_pooled') for bs in ('all16', 'batch2')}
    points = json.loads((folder / 'RESULT.json').read_text())['pooled']['scaled_mae']
    tr = result['cross_domain']['tau_ratio']
    for g in ('Z', 'half_pooled'):
        dom_point = result['pooled']['scaled_mae'][g]['overall']['all']['quantities']['tau']['point']
        for bs in ('all16', 'batch2'):
            r = tr[g][f'wikipedia_{bs}']
            wp = points[g]['overall'][bs]['quantities']['tau']['point']
            assert r['point'] == dom_point / wp and r['wikipedia_tau_point'] == wp and r['domain_tau_point'] == dom_point
            wd = wiki[(g, bs)]
            bad = ~np.isfinite(wd) | (wd == 0)
            with np.errstate(invalid='ignore', divide='ignore'):
                want = keep[f'scaled_mae__{g}__all__tau'] / wd
            got = keep[f'scaled_mae__{g}__all__tau_over_wikipedia_{bs}']
            assert np.array_equal(np.isnan(got), bad) and np.array_equal(got[~bad], want[~bad])
            assert r['wikipedia_draws_undefined_or_zero'] == r['draws_dropped'] == int(bad.sum())
            assert r['interval'] == [float(x) for x in np.quantile(want[~bad], [0.025, 0.975])]
    assert tr['Z']['wikipedia_all16']['draws_dropped'] == 3 and tr['half_pooled']['wikipedia_batch2']['draws_dropped'] == 1
    prim = result['cross_domain']['primary']
    assert set(prim) == {'Q', 'L', 'S', 'T'} and prim['L']['sib_minus_far'] == result['pooled']['scaled_mae']['L']['overall']['all']['quantities']['sib_minus_far']
    assert result['cross_domain']['tau_ratio_inputs']['draws']['sha256'] == sha(folder / 'DRAWS.npz')


# ---------------------------------------------------------------- engineering, refusals, outputs

def test_result_summary_and_engineering(analysis, W):
    result, rows, keep, _, _ = analysis
    assert result['status'] == AD.STATUS and result['test_mode'] is False and result['freeze_before_first_job']
    assert set(result['engineering']) == {f'{FAMILY}_{DOMAIN}_a', f'{FAMILY}_{DOMAIN}_b'}
    eng = result['engineering'][f'{FAMILY}_{DOMAIN}_a']
    assert eng['jobs'] == 1 + 8 + 8 * 8 + 3 * 4 + 1 and eng['repeats'][0]['bitwise_identical_predictions'] and eng['gates'][f'gate_{FAMILY}']['passed']
    assert result['engineering'][f'{FAMILY}_{DOMAIN}_b']['jobs'] == 1 + 8 + 8 * 8 + 1
    probe = result['diagnostics']['reserve_probe_correlation']
    assert set(probe['world_02']) == {'C', 'C_sd'} and set(probe['world_09']) == {'C'}
    assert 0 <= probe['world_02']['C']['max_abs_first_difference_correlation'] <= 1 + 1e-12
    assert result['diagnostics']['strata_by_measure']['all']['stratum_0']['pairs'] == 128
    assert result['plan_notes'] == AD.PLAN_NOTES and result['stations']['stations'] == 1024
    json.dumps(result, allow_nan=False)


def test_nonfinite_jobs_are_left_out(env, dom, W, tmp_path):
    bad = (f'train_{FAMILY}_{DOMAIN}_world_10_Q', f'train_{FAMILY}_{DOMAIN}_world_12_R', f'train_{FAMILY}_{DOMAIN}_world_14_T',
           f'train_{FAMILY}_{DOMAIN}_world_02_Q_sd')
    sess = write_sessions(tmp_path, FAMILY, W, env['design'], dom, nonfinite=bad)
    result, rows, b1, keep = AD.analyze(DOMAIN, FAMILY, sess[0][0], sess[1][0])
    for label in ('block1_analysis', 'block1_analysis_lag1'):         # R is a Block-1 policy; Q and T are not
        assert result[label]['all']['worlds_excluded'] == ['world_12'] and len(result[label]['all']['worlds_used']) == 15
        assert {r['world'] for r in b1[label][0]} == {int(w[-2:]) for w in W if w != 'world_12'}
    q = result['pooled']['scaled_mae']['Q']['overall']['all']
    assert q['records_excluded_nonfinite'] == ['world_10']
    h = result['pooled']['scaled_mae']['half_pooled']['overall']['all']
    assert h['records_excluded_nonfinite'] == ['world_12:R']
    vals = [own_tau(w, p, W[w]) for w in W for p in A.HALF if not (w == 'world_12' and p == 'R')]
    assert len(vals) == 47 and abs(h['quantities']['tau']['point'] - np.mean(vals)) < 1e-12
    assert result['T_unexposed_strata']['scaled_mae']['all']['worlds_excluded_nonfinite'] == ['world_14']
    assert result['bins']['scaled_mae']['Q']['all']['worlds_excluded_nonfinite'] == ['world_10']
    assert result['control_bridge']['scaled_mae']['Q_vs_Q_sd']['n_worlds'] == 3 and result['control_bridge']['mae']['Z_vs_Z_sd']['n_worlds'] == 4
    assert result['hemispheres']['hemispheres']['south']['groups']['Q']['records_excluded_nonfinite'] == ['world_10']
    nf = [n['job'] for s in result['engineering'].values() for n in s['nonfinite']]
    assert sorted(nf) == sorted(bad)
    assert np.isfinite(result['spatial_bootstrap']['quantities']['Q']['tau']['interval']).all()


def test_eight_worlds_one_session_chronos2(env, tmp_path, monkeypatch):
    """W <= 8: one session (a) and draws of shape (10000, 8); the Chronos-2 path (no adapter gate, audit.json required)."""
    copy = tmp_path / 'worlds8'
    shutil.copytree(env['worlds'], copy)
    for i in range(9, 17):
        shutil.rmtree(copy / f'world_{i:02d}')
    man = json.loads((copy / 'manifest.json').read_text())
    man.update(worlds=8, files={k: v for k, v in man['files'].items() if int(k[6:8]) <= 8})
    (copy / 'manifest.json').write_text(json.dumps(man))
    d = json.loads(json.dumps(env['design']))
    d['domains'][DOMAIN]['worlds'] = str(copy)
    d['input_pins'][DOMAIN] = pins_of(copy, man, env['acq'])
    monkeypatch.setattr(M, 'design', lambda: d)
    dom8 = AD.domain_inputs(DOMAIN, d)
    W8 = {w: AD.world_inputs(w, dom8) for w in dom8['worlds']}
    sess = write_sessions(tmp_path / 'runs', 'chronos2', W8, d, dom8)
    assert len(sess) == 1
    with pytest.raises(RuntimeError, match='One verification record per session'):
        AD.analyze(DOMAIN, 'chronos2', sess[0][0], sess[0][0])
    result, rows, b1, keep = AD.analyze(DOMAIN, 'chronos2', sess[0][0])
    assert result['block1_analysis']['all']['worlds_used'] == [f'world_{i:02d}' for i in range(1, 9)]
    assert result['cross_domain']['tau_ratio_inputs']['result']['sha256'] == sha(env['wiki'] / 'chronos2/RESULT.json')
    eng = result['engineering']
    assert list(eng) == ['chronos2_ghcn_a'] and eng['chronos2_ghcn_a']['gates'] == {} and eng['chronos2_ghcn_a']['jobs'] == 8 + 8 * 8 + 3 * 4 + 1
    assert result['batch_sets']['all'] == [f'world_{i:02d}' for i in range(1, 9)] and result['worlds']['W'] == 8
    draws = np.random.default_rng(np.random.SeedSequence([MASTER, 40])).integers(0, 8, size=(10000, 8))
    assert np.array_equal(AD.bootstrap_index(MASTER, 8)['all'], draws)
    by_key = keyed(rows)
    for b in (0, 1):
        manual = np.mean([by_key[(f'world_{i + 1:02d}', 'scaled_mae', 'L', 'overall')]['tau'] for i in draws[b]])
        assert abs(keep['scaled_mae__L__all__tau'][b] - manual) < 1e-12
    per = {k: [by_key[(w, 'scaled_mae', 'T', f'stratum_{k}')]['tau'] for w in W8 if k in TP.t_strata(W8[w]['w'])] for k in range(4)}
    assert all(len(v) == 4 for v in per.values())
    assert abs(result['pooled']['scaled_mae']['T']['overall']['all']['quantities']['tau']['point'] - np.mean([np.mean(v) for v in per.values()])) < 1e-12
    (sess[0][1] / 'out/jobs/train_chronos2_ghcn_world_03_Q/audit.json').unlink()
    with pytest.raises(RuntimeError, match='audit missing'):
        AD.analyze(DOMAIN, 'chronos2', sess[0][0])


def test_worlds_must_be_pinned_and_formal_outside_the_test_mode(env, tmp_path, monkeypatch):
    copy = tmp_path / 'rehearsal_worlds'
    shutil.copytree(REHEARSAL, copy)
    man = json.loads((copy / 'manifest.json').read_text())
    assert man['mode'] == 'rehearsal'
    d = json.loads(json.dumps(env['design']))
    d['domains'][DOMAIN]['worlds'] = str(copy)
    d['input_pins'][DOMAIN] = None
    monkeypatch.setattr(M, 'design', lambda: d)
    with pytest.raises(RuntimeError, match='not pinned'):
        AD.analyze(DOMAIN, FAMILY, tmp_path / 'a.json', tmp_path / 'b.json')
    d['input_pins'][DOMAIN] = pins_of(copy, man, env['acq'])
    with pytest.raises(RuntimeError, match='Only formal worlds'):
        AD.analyze(DOMAIN, FAMILY, tmp_path / 'a.json', tmp_path / 'b.json')
    with pytest.raises(RuntimeError, match='only in the pilot test mode'):
        AD.analyze(DOMAIN, FAMILY, tmp_path / 'a.json', tmp_path / 'b.json', worlds_dir=copy)
    d['domains'][DOMAIN]['worlds'] = env['design']['domains'][DOMAIN]['worlds']
    d['input_pins'][DOMAIN] = env['design']['input_pins'][DOMAIN]
    with pytest.raises(RuntimeError, match='--acquisition is accepted only'):
        AD.analyze(DOMAIN, FAMILY, tmp_path / 'a.json', tmp_path / 'b.json', acquisition_dir=env['acq'])
    # the test mode accepts the unpinned rehearsal worlds and an unpinned Wikipedia folder; job records must name the
    # worlds (mode and manifest)
    args = dict(wiki_dir=env['wiki'] / FAMILY)
    d['domains'][DOMAIN]['worlds'] = str(copy)
    d['input_pins'][DOMAIN] = None
    monkeypatch.setattr(X, 'TEST_MODE', True)
    dom_r = AD.domain_inputs(DOMAIN, d, copy)
    assert dom_r['manifest']['mode'] == 'rehearsal' and dom_r['pins'] is None and dom_r['candidates']['pinned'] is False
    Wr = {w: AD.world_inputs(w, dom_r) for w in dom_r['worlds']}
    sess = write_sessions(tmp_path / 'runs', FAMILY, Wr, d, dom_r, worlds_dir=copy)
    result, rows, b1, keep = AD.analyze(DOMAIN, FAMILY, sess[0][0], sess[1][0], worlds_dir=copy, **args)
    assert result['status'] == AD.TEST_STATUS and result['test_mode'] is True and result['worlds']['mode'] == 'rehearsal'
    assert not result['worlds']['pinned'] and result['flag_masking']['unit_periods_without_loss'] == 0
    job = sess[0][1] / 'out/jobs' / f'train_{FAMILY}_{DOMAIN}_world_05_L' / 'result.json'
    r = json.loads(job.read_text())
    r['worlds_mode'] = 'formal'
    job.write_text(json.dumps(r))
    with pytest.raises(RuntimeError, match='Job ran other worlds'):
        AD.analyze(DOMAIN, FAMILY, sess[0][0], sess[1][0], worlds_dir=copy, **args)
    with pytest.raises(RuntimeError, match='explicit --out-dir'):
        AD.main(['--domain', DOMAIN, '--family', FAMILY, '--verification-a', str(sess[0][0]), '--verification-b', str(sess[1][0])])


def test_refusals(analysis, env, dom, W, tmp_path):
    _, _, _, sess, _ = analysis
    (rec_a, run_a), (rec_b, _) = sess
    base = json.loads(rec_a.read_text())
    counter = [0]

    def copy_with(fn):
        counter[0] += 1
        dest = tmp_path / f'c{counter[0]}'
        dest.mkdir()
        new_run = dest / run_a.name
        shutil.copytree(run_a, new_run)
        fn(new_run)
        p = dest / 'ver.json'
        p.write_text(json.dumps(dict(base, run_copy=str(new_run))))
        return p

    def tamper_pred(rdir):
        p = rdir / 'out/jobs' / f'train_{FAMILY}_{DOMAIN}_world_02_S' / 'predictions.npz'
        med = np.load(p)['median']
        med[0, 0, 0] += 1.0
        np.savez(p, median=med)
    with pytest.raises(RuntimeError, match='Predictions changed'):
        AD.analyze(DOMAIN, FAMILY, copy_with(tamper_pred), rec_b)

    def other_worlds(rdir):
        r = rdir / 'out/jobs' / f'F_{FAMILY}_{DOMAIN}_world_03' / 'result.json'
        x = json.loads(r.read_text())
        x['worlds_manifest_sha256'] = '0' * 64
        r.write_text(json.dumps(x))
    with pytest.raises(RuntimeError, match='Job ran other worlds'):
        AD.analyze(DOMAIN, FAMILY, copy_with(other_worlds), rec_b)

    def out_of_order(rdir):
        a, b = (rdir / 'out/jobs' / f'train_{FAMILY}_{DOMAIN}_world_01_{p}' / 'result.json' for p in ('Q', 'L'))
        x, y = json.loads(a.read_text()), json.loads(b.read_text())
        for k in ('started_utc', 'finished_utc'):
            x[k], y[k] = y[k], x[k]
        a.write_text(json.dumps(x)); b.write_text(json.dumps(y))
    with pytest.raises(RuntimeError, match='not in frozen order'):
        AD.analyze(DOMAIN, FAMILY, copy_with(out_of_order), rec_b)

    def tamper_batches(rdir):
        r = rdir / 'out/jobs' / f'train_{FAMILY}_{DOMAIN}_world_04_Q_sd' / 'result.json'
        x = json.loads(r.read_text())
        x['intended_batches'][0]['fragment_ids'][0] += 1
        r.write_text(json.dumps(x))
    with pytest.raises(RuntimeError, match='Intended batches differ'):
        AD.analyze(DOMAIN, FAMILY, copy_with(tamper_batches), rec_b)
    foreign = tmp_path / 'foreign.json'
    foreign.write_text(json.dumps(dict(base, worlds_manifest_sha256='0' * 64)))
    with pytest.raises(RuntimeError, match='verification record'):
        AD.analyze(DOMAIN, FAMILY, foreign, rec_b)
    with pytest.raises(RuntimeError, match='One verification record per session'):
        AD.analyze(DOMAIN, FAMILY, rec_a, None)
    original = AD.FREEZE_RECORD.read_text()
    fr = json.loads(original)
    fr['files']['scripts/tpami_policies_v01.py'] = '0' * 64
    AD.FREEZE_RECORD.write_text(json.dumps(fr))
    try:
        with pytest.raises(RuntimeError, match='Frozen files changed'):
            AD.analyze(DOMAIN, FAMILY, rec_a, rec_b)
        AD.FREEZE_RECORD.write_text(json.dumps(dict(json.loads(original), analysis_script_sha256='0' * 64)))
        with pytest.raises(RuntimeError, match='Analysis script differs'):
            AD.analyze(DOMAIN, FAMILY, rec_a, rec_b)
    finally:
        AD.FREEZE_RECORD.write_text(original)
    saved = AD.PLAN_SHA
    AD.PLAN_SHA = None
    try:
        with pytest.raises(RuntimeError, match='not frozen'):
            AD.analyze(DOMAIN, FAMILY, rec_a, rec_b)
    finally:
        AD.PLAN_SHA = saved


def test_candidates_json_is_pinned_outside_the_test_mode(analysis, env, monkeypatch):
    """Review F1: a pair moved 25 degrees east keeps its pair distance, so only the pin of candidates.json refuses it."""
    result, _, _, sess, _ = analysis
    (rec_a, _), (rec_b, _) = sess
    assert result['stations']['pinned'] and result['stations']['sha256'] == env['design']['input_pins'][DOMAIN]['candidates_sha256']
    cand = env['acq'] / 'candidates.json'
    text = cand.read_text()
    first, second = (u['station'] for u in json.loads((env['worlds'] / 'world_05/world_metadata.json').read_text())['units'][:2])
    moved = json.loads(text)
    for s in moved['stations']:
        if s['id'] in (first, second):
            s['lon'] += 25.0
    cand.write_text(json.dumps(moved))
    try:
        with pytest.raises(RuntimeError, match='candidates.json differs from its pin'):
            AD.analyze(DOMAIN, FAMILY, rec_a, rec_b)
        monkeypatch.setattr(X, 'TEST_MODE', True)                   # the test mode relaxes the pin, nothing else
        dom_t = AD.domain_inputs(DOMAIN, M.design())
        assert not dom_t['candidates']['pinned']
        wi = AD.world_inputs('world_05', dom_t)                      # every other check passes: the distance is unchanged
        assert wi['lon'][0] == env['stations'][first]['lon'] + 25.0 and wi['pair_km'][0] == float(
            json.loads((env['worlds'] / 'world_05/world_metadata.json').read_text())['units'][0]['distance_km'])
        st = json.loads(text)
        st['stations'][0]['lat'] += 0.01                             # the pair distance check still applies
        cand.write_text(json.dumps(st))
        with pytest.raises(RuntimeError, match='Pair distance from candidates.json differs'):
            AD.analyze(DOMAIN, FAMILY, rec_a, rec_b)
    finally:
        cand.write_text(text)
    monkeypatch.setattr(X, 'TEST_MODE', False)
    d = json.loads(json.dumps(env['design']))
    d['input_pins'][DOMAIN].pop('candidates_sha256')                # a design frozen without the pin is refused as well
    monkeypatch.setattr(M, 'design', lambda: d)
    with pytest.raises(RuntimeError, match='candidates.json differs from its pin'):
        AD.domain_inputs(DOMAIN, d)


def test_wikipedia_inputs_are_pinned_outside_the_test_mode(analysis, env, tmp_path, monkeypatch):
    """Review F5: outside the test mode the default Wikipedia folder must equal wikipedia_inputs of the freeze record and
    --wiki-evidence is refused; the test mode keeps accepting a folder (its content checks still apply)."""
    result, _, _, sess, _ = analysis
    (rec_a, _), (rec_b, _) = sess
    pins = json.loads(AD.FREEZE_RECORD.read_text())['wikipedia_inputs'][FAMILY]
    assert {k: v['sha256'] for k, v in result['cross_domain']['tau_ratio_inputs'].items()} == {k: v['sha256'] for k, v in pins.items()}
    with pytest.raises(RuntimeError, match='--wiki-evidence is accepted only in the test mode'):
        AD.analyze(DOMAIN, FAMILY, rec_a, rec_b, wiki_dir=env['wiki'] / FAMILY)
    with pytest.raises(RuntimeError, match='--wiki-evidence is accepted only in the test mode'):
        AD.main(['--domain', DOMAIN, '--family', FAMILY, '--verification-a', str(rec_a), '--verification-b', str(rec_b),
                 '--out-dir', str(tmp_path / 'out'), '--wiki-evidence', str(env['wiki'] / FAMILY)])
    other = tmp_path / 'wiki_other'                                  # a consistent Wikipedia result, but not the pinned one
    shutil.copytree(env['wiki'], other)
    with np.load(other / FAMILY / 'DRAWS.npz') as z:
        arrays = {k: z[k].copy() for k in z.files}
    arrays['scaled_mae__Z__all16__tau'][0] += 1.0
    np.savez(other / FAMILY / 'DRAWS.npz', **arrays)
    res = json.loads((other / FAMILY / 'RESULT.json').read_text())
    res['draws_file']['sha256'] = sha(other / FAMILY / 'DRAWS.npz')
    (other / FAMILY / 'RESULT.json').write_text(json.dumps(res))
    monkeypatch.setattr(AD, 'WIKI_EVIDENCE', other)
    with pytest.raises(RuntimeError, match='differs from the domain-run freeze record'):
        AD.analyze(DOMAIN, FAMILY, rec_a, rec_b)
    monkeypatch.setattr(AD, 'WIKI_EVIDENCE', env['wiki'])
    original = AD.FREEZE_RECORD.read_text()
    fr = json.loads(original)
    fr['wikipedia_inputs'].pop(FAMILY)
    AD.FREEZE_RECORD.write_text(json.dumps(fr))
    try:
        with pytest.raises(RuntimeError, match='differs from the domain-run freeze record'):
            AD.analyze(DOMAIN, FAMILY, rec_a, rec_b)
    finally:
        AD.FREEZE_RECORD.write_text(original)
    bad = tmp_path / 'wiki_bad'                                      # test mode: --wiki-evidence, content still checked
    shutil.copytree(other, bad)
    np.savez(bad / FAMILY / 'DRAWS.npz', **dict(arrays, scaled_mae__Z__batch2__tau=arrays['scaled_mae__Z__batch2__tau'] + 1.0))
    monkeypatch.setattr(X, 'TEST_MODE', True)
    with pytest.raises(RuntimeError, match='Wikipedia DRAWS.npz differs from its result'):
        AD.analyze(DOMAIN, FAMILY, rec_a, rec_b, wiki_dir=bad / FAMILY)
    draws, points, provenance = AD.wikipedia_tau(FAMILY, other / FAMILY, json.loads(A.FREEZE_RECORD.read_text()))
    assert provenance['draws']['sha256'] == sha(other / FAMILY / 'DRAWS.npz') != pins['draws']['sha256']


def test_wikipedia_runner_is_checked(env, tmp_path, monkeypatch):
    """Review F6: the frozen Wikipedia analysis imports scripts/run_tpami_main_wiki_v01.py; it must be in the domain-run
    freeze record and equal runner_sha256 of the Wikipedia freeze record."""
    assert 'scripts/run_tpami_main_wiki_v01.py' in AD.REQUIRED_FROZEN and Path(A.M.__file__).resolve() == ROOT / A.SOURCES[0]
    plan, fr, wiki = AD.verify_frozen()
    assert wiki['runner_sha256'] == sha(ROOT / 'scripts/run_tpami_main_wiki_v01.py') == fr['files']['scripts/run_tpami_main_wiki_v01.py']
    record = tmp_path / 'wiki_freeze_record.json'
    record.write_text(json.dumps(dict(wiki, runner_sha256='0' * 64)))
    monkeypatch.setattr(A, 'FREEZE_RECORD', record)
    with pytest.raises(RuntimeError, match='Wikipedia runner imported by the frozen Wikipedia analysis differs'):
        AD.verify_frozen()
    monkeypatch.undo()
    original = AD.FREEZE_RECORD.read_text()
    x = json.loads(original)
    x['files'].pop('scripts/run_tpami_main_wiki_v01.py')
    AD.FREEZE_RECORD.write_text(json.dumps(x))
    try:
        with pytest.raises(RuntimeError, match='lacks a file the analysis depends on'):
            AD.verify_frozen()
    finally:
        AD.FREEZE_RECORD.write_text(original)


def test_help_shows_the_cross_family_mode(capsys):
    """Review F9: --help names the cross-family mode."""
    with pytest.raises(SystemExit) as e:
        AD.main(['--help'])
    out = capsys.readouterr().out
    assert e.value.code == 0 and 'cross-family --domain {usgs,ghcn} --families F1 F2' in ' '.join(out.split())
    with pytest.raises(SystemExit):
        AD.main(['cross-family', '--help'])
    assert '--families' in capsys.readouterr().out


def test_main_writes_outputs_once_and_cross_family(env, dom, W, tmp_path):
    root = tmp_path / 'evidence'
    for fam in ('moirai2', 'tirex'):
        sess = write_sessions(tmp_path / f'runs_{fam}', fam, W, env['design'], dom)
        args = ['--domain', DOMAIN, '--family', fam, '--verification-a', str(sess[0][0]), '--verification-b', str(sess[1][0]),
                '--out-dir', str(root / DOMAIN / fam)]
        AD.main(args)
    out = root / DOMAIN / 'moirai2'
    result = json.loads((out / 'RESULT.json').read_text())
    assert result['draws_file']['sha256'] == sha(out / 'DRAWS.npz') and (out / 'RECORDS.csv').exists()
    names = {f['path'] for t in result['block1_files'].values() for f in t.values()}         # review F2: the Block-1 tables
    assert names == {'BLOCK1_RECORDS.csv', 'BLOCK1_PAIRS.csv', 'BLOCK1_RECORDS_LAG1.csv', 'BLOCK1_PAIRS_LAG1.csv'}
    assert all(sha(out / f['path']) == f['sha256'] for t in result['block1_files'].values() for f in t.values())
    with (out / 'BLOCK1_RECORDS_LAG1.csv').open() as f:
        rows_lag1 = list(csv.DictReader(f))
    with (out / 'BLOCK1_PAIRS.csv').open() as f:
        pairs = list(csv.DictReader(f))
    assert len(rows_lag1) == 16 * 5 * 4 and {r['metric'] for r in rows_lag1} == {'scaled_mae_lag1'}
    assert len(pairs) == 16 * 2 * 5 * 2 and {r['metric'] for r in pairs} == {'scaled_mae', 'mae'}
    assert result['block1_analysis']['all']['summary']['independent_units'] == 16
    with np.load(out / 'DRAWS.npz') as z:
        assert len(z.files) == 4 * 8 + (8 + 4 + 5 * 8) + 2 * 2 and z['scaled_mae_flag_masked__T__all__tau'].shape == (10000,)
        assert 'scaled_mae__S__all__lambda_far' in z.files and 'mae__S__all__lambda_far' not in z.files
        assert 'scaled_mae__half_pooled__all__tau_over_wikipedia_batch2' in z.files
    with pytest.raises(RuntimeError, match='runs once'):
        AD.main(args)
    AD.main(['cross-family', '--domain', DOMAIN, '--families', 'moirai2', 'tirex', '--results-root', str(root)])
    cf = json.loads((root / DOMAIN / 'CROSS_FAMILY_v01.json').read_text())
    assert cf['consistency_with_family_results']['moirai2']['max_relative_point_difference'] <= 1e-12
    r2 = json.loads((root / DOMAIN / 'tirex' / 'RESULT.json').read_text())
    d = cf['paired_differences']['moirai2-tirex']['scaled_mae']['Q']['lambda_far']
    p1 = result['pooled']['scaled_mae']['Q']['overall']['all']['quantities']['lambda_far']['point']
    p2 = r2['pooled']['scaled_mae']['Q']['overall']['all']['quantities']['lambda_far']['point']
    assert d['point'] == p1 - p2 and d['interval'] is not None
    with np.load(out / 'DRAWS.npz') as z1, np.load(root / DOMAIN / 'tirex' / 'DRAWS.npz') as z2:
        diff = z1['scaled_mae__Q__all__lambda_far'] - z2['scaled_mae__Q__all__lambda_far']
        assert d['interval'] == [float(x) for x in np.quantile(diff[np.isfinite(diff)], [0.025, 0.975])]
        rd = z1['scaled_mae__Z__all__tau_over_wikipedia_all16'] - z2['scaled_mae__Z__all__tau_over_wikipedia_all16']
    t = cf['tau_ratio_paired_differences']['moirai2-tirex']['Z']['wikipedia_all16']
    assert t['draws_dropped'] == int((~np.isfinite(rd)).sum()) and t['interval'] == [float(x) for x in np.quantile(rd[np.isfinite(rd)], [0.025, 0.975])]
    assert cf['tau_ratio']['tirex']['Z']['wikipedia_batch2'] == r2['cross_domain']['tau_ratio']['Z']['wikipedia_batch2']
    assert cf['paired_differences']['moirai2-tirex']['scaled_mae']['Q']['lambda_sib']['point'] != 0
    with pytest.raises(RuntimeError, match='output exists'):
        AD.main(['cross-family', '--domain', DOMAIN, '--families', 'moirai2', 'tirex', '--results-root', str(root)])
    (root / DOMAIN / 'CROSS_FAMILY_v01.json').unlink()
    original = AD.FREEZE_RECORD.read_text()                          # review F5: the cross-family mode uses only pinned inputs
    fr = json.loads(original)
    fr['wikipedia_inputs']['tirex']['draws']['sha256'] = '0' * 64
    AD.FREEZE_RECORD.write_text(json.dumps(fr))
    try:
        with pytest.raises(RuntimeError, match='not those of the domain-run freeze record: tirex'):
            AD.main(['cross-family', '--domain', DOMAIN, '--families', 'moirai2', 'tirex', '--results-root', str(root)])
    finally:
        AD.FREEZE_RECORD.write_text(original)
    assert not (root / DOMAIN / 'CROSS_FAMILY_v01.json').exists()
    res2 = root / DOMAIN / 'tirex' / 'RESULT.json'
    x = json.loads(res2.read_text())
    x['pooled']['scaled_mae']['Q']['overall']['all']['quantities']['tau']['point'] += 1e-6
    res2.write_text(json.dumps(x))
    with pytest.raises(RuntimeError, match='differ from RESULT.json'):
        AD.main(['cross-family', '--domain', DOMAIN, '--families', 'moirai2', 'tirex', '--results-root', str(root)])


def test_constants_match_the_plan():
    plan = json.loads((ROOT / 'protocol/tpami_domain_analysis_plan_v01.json').read_text())
    assert 'SeedSequence([domain master_seed, 40])' in plan['bootstrap']['generator'] and AD.MAIN_KEY == 40
    assert f"USGS {AD.MASTER_SEEDS['usgs']}, GHCN {AD.MASTER_SEEDS['ghcn']}" in plan['bootstrap']['generator']
    for dom in ('usgs', 'ghcn'):
        assert json.loads((ROOT / f'protocol/{dom}_design_v01.json').read_text())['master_seed'] == AD.MASTER_SEEDS[dom]
    assert 'size=(10000, W)' in plan['bootstrap']['draws'] and AD.DRAWS == 10000
    assert 'SeedSequence([domain master_seed, 41])' in plan['spatial_bootstrap']['generator'] and AD.SPATIAL_KEY == 41
    assert plan['distance_covariate']['bins'] == '< 100, 100-300, 300-1000, >= 1000 km (lower edges inclusive)' and AD.DISTANCE_EDGES == (100.0, 300.0, 1000.0)
    assert '6371.0088' in plan['distance_covariate']['definition'] and DC.R_EARTH == 6371.0088
    assert plan['batch_sets'].startswith("one batch set per domain, named 'all'") and AD.BATCH_SETS == ('all',)
    assert plan['base_plan']['sha256'] == A.PLAN_SHA and AD.FLAG in plan['metrics']['flagged_target_masking']
    assert plan['spatial_bootstrap']['quantities'].startswith('tau, sigma_sib, sigma_far, lambda_sib, lambda_far and (sigma_sib - sigma_far)/tau for Q, L, S, T and half_pooled')
    assert 'Z vs Z_sd and Q vs Q_sd' in plan['control_bridge']['comparisons'] and AD.BRIDGE_TREATED == ('Z_sd', 'Q_sd')
    assert 'for Z and half_pooled' in plan['cross_domain']['tau_ratio'] and AD.TAU_RATIO_GROUPS == ('Z', 'half_pooled')
    assert 'all16 and batch2' in plan['cross_domain']['tau_ratio'] and AD.WIKI_BATCH_SETS == ('all16', 'batch2')
    for name in ('pooled_draws', 'pooled_point', 'summarize_draws', 'ratio_values', 'ratio_point', 'block1_analysis'):
        assert name in plan['analysis_script'] and not hasattr(AD, name)      # used from the frozen module, not redefined
    assert plan['not_applicable'] == ['cross_session_reproduction (Chronos-2 on the Wikipedia Block-1 worlds only)']
    assert "batch set 'all'" in plan['block1_analysis'] and 'block1_analysis_lag1' in plan['block1_analysis']
    assert 'saturation_kept' in plan['metrics']['flagged_target_masking'] and 'wikipedia_inputs' in plan['cross_domain']['tau_ratio']
    assert 'is not part of max_identity_residual' in plan['metrics']['flagged_target_masking']
    assert 'I_identity_kept_share_exact' in AD.PLAN_NOTES[0] and 'stays out of max_identity_residual' in AD.PLAN_NOTES[0]
    for text in (plan['metrics']['flagged_target_masking'], AD.PLAN_NOTES[0]):     # review round 2, N3: scale of the residual
        assert 'divided by max(1, the largest absolute loss of the three models' in text and 'max(|I|, |tau|, |sigma_X|)' in text
    frozen, record = project_state()
    if not frozen:                                                           # draft: PLAN_SHA filled once at freezing
        assert Path(AD.__file__).read_text().count('\nPLAN_SHA = None ') == 1
    else:                                                                    # frozen: the hashes of the freeze record
        assert_frozen_analysis(record)


@pytest.mark.skipif(not (ROOT / 'scripts/freeze_tpami_domain_runs_v01.py').exists(), reason='domain freeze script not present')
def test_consistent_with_the_domain_freeze_script(tmp_path):
    """The freeze script pins every file the analysis requires, writes PLAN_SHA into this script, names its record and
    writes wikipedia_inputs in the form the analysis reads."""
    import freeze_tpami_domain_runs_v01 as F
    assert F.ANALYSIS == 'scripts/analyze_tpami_domain_v01.py' and F.PLAN == 'protocol/tpami_domain_analysis_plan_v01.json'
    assert F.RUNNER == AD.SOURCES[0] and f"FREEZE_RECORD = ROOT / '{F.RECORD}'" in Path(AD.__file__).read_text()
    assert set(AD.REQUIRED_FROZEN) <= set(F.OTHERS) and 'scripts/test_analyze_tpami_domain_v01.py' in F.OTHERS
    assert f"WIKI_EVIDENCE = ROOT / '{F.WIKI_EVIDENCE}'" in Path(AD.__file__).read_text() and F.WIKI_STATUS == AD.WIKI_STATUS
    frozen, record = project_state()
    if not frozen:
        frozen_text = F.replace_line(Path(AD.__file__).read_text(), 'PLAN_SHA = None', "PLAN_SHA = 'ab'  # frozen domain plan\n", F.ANALYSIS)
        assert frozen_text.count("\nPLAN_SHA = 'ab'  # frozen domain plan\n") == 1 and 'PLAN_SHA = None' not in frozen_text.split('PLAN = ROOT')[1]
    else:
        assert_frozen_analysis(record)
        assert set(record['wikipedia_inputs']) == set(X.FAMILIES)
    for domain in ('usgs', 'ghcn'):
        rec = json.loads((ROOT / f'protocol/{domain}_freeze_record_v01.json').read_text())
        assert rec['code_files'][AD.DOMAIN_COMMON] == sha(ROOT / AD.DOMAIN_COMMON) and f'protocol/{domain}_freeze_record_v01.json' in F.OTHERS
    assert F.WIKI_RECORD == A.FREEZE_RECORD.relative_to(ROOT).as_posix()
    wrec = json.loads(A.FREEZE_RECORD.read_text())
    (tmp_path / F.WIKI_RECORD).parent.mkdir(parents=True)
    shutil.copyfile(A.FREEZE_RECORD, tmp_path / F.WIKI_RECORD)
    for fam in X.FAMILIES:                                               # producer and reader of wikipedia_inputs agree
        folder = tmp_path / F.WIKI_EVIDENCE / fam
        folder.mkdir(parents=True)
        (folder / 'DRAWS.npz').write_bytes(fam.encode())
        (folder / 'RESULT.json').write_text(json.dumps(dict(status=F.WIKI_STATUS, family=fam, analysis_script_sha256=wrec['analysis_script_sha256'],
                                                            plan_sha256=wrec['plan_sha256'], draws_file=dict(sha256=sha(folder / 'DRAWS.npz')))))
    pins = F.wikipedia_pins(tmp_path, X.FAMILIES)
    files = {fam: {k: dict(sha256=sha(tmp_path / F.WIKI_EVIDENCE / fam / n)) for k, n in (('result', 'RESULT.json'), ('draws', 'DRAWS.npz'))}
             for fam in X.FAMILIES}
    assert all(AD.wiki_pinned(dict(wikipedia_inputs=pins), fam, files[fam]) for fam in X.FAMILIES)
    assert not AD.wiki_pinned(dict(wikipedia_inputs=pins), 'tirex', files['moirai2'])


def test_block1_summary_is_the_frozen_block1_analysis(analysis, W, L):
    """Review F2: the base plan's Block-1 summary on the batch set 'all' (scaled MAE and the lag-1 run), equal to the frozen
    Block-1 scorer called directly on the family's losses."""
    result, _, _, _, b1 = analysis
    records, pairs, rec1, pairs1 = [], [], [], []
    for w in W:
        masks = {k: W[w]['masks'][k] for k in B1S.POLICIES}
        r, p = B1S.world_records(int(w[-2:]), {'scaled_mae': {k: L[w][k]['scaled_mae'] for k in B1S.MODELS},
                                               'mae': {k: L[w][k]['mae'] for k in B1S.MODELS}}, masks, W[w]['strata'])
        records += r; pairs += p
        r, p = B1S.world_records(int(w[-2:]), {'scaled_mae': {k: L[w][k]['scaled_mae_lag1'] for k in B1S.MODELS},
                                               'mae': {k: L[w][k]['mae'] for k in B1S.MODELS}}, masks, W[w]['strata'])
        rec1 += r; pairs1 += p
    main = result['block1_analysis']['all']
    assert set(result['block1_analysis']) == set(result['block1_analysis_lag1']) == {'all'}
    assert main['worlds_used'] == list(W) and main['worlds_excluded'] == [] and main['scaled_mae_slot_holds'] == 'scaled_mae'
    assert main['summary'] == B1S.summarize(records, pairs) and b1['block1_analysis'] == (records, pairs)
    lag1 = result['block1_analysis_lag1']['all']['summary']
    direct = B1S.summarize(rec1, pairs1)
    assert lag1['primary_metric'] == 'scaled_mae_lag1' and set(lag1['estimands']) == {'scaled_mae_lag1'}
    assert lag1['estimands']['scaled_mae_lag1'] == direct['estimands']['scaled_mae'] and lag1['lambdas']['scaled_mae_lag1'] == direct['lambdas']['scaled_mae']
    assert {r['metric'] for r in b1['block1_analysis_lag1'][0]} == {'scaled_mae_lag1'} and len(b1['block1_analysis_lag1'][1]) == 16 * 5 * 2
    assert result['analysis_map']['not_applicable'] == ['cross_session_reproduction (Chronos-2 on the Wikipedia Block-1 worlds only)']
    assert 'block1_preregistered_items_per_family' in result['analysis_map']


def test_tertile_edges_follow_the_frozen_bin_index(analysis, W):
    """Review F11: a covariate equal to an edge goes to the bin above it (frozen bin_index); T has 28 far units per world,
    so with 16 worlds (N - 1) % 3 == 0 and the tertile edges are order statistics."""
    result = analysis[0]
    plan = json.loads((ROOT / 'protocol/tpami_domain_analysis_plan_v01.json').read_text())
    text = plan['exposure_mapping_covariate']
    assert 'a value equal to an edge going to the bin above it' in text and 'r < e1, e1 <= r < e2, r >= e2' in text
    assert '0.3 <= r < 0.6' in text and 'order statistics' in text
    assert [A.bin_index(x) for x in (0.2999, 0.3, 0.5999, 0.6)] == [0, 1, 1, 2]
    cov = A.far_covariates(W, 'T')
    values = np.sort([r for w in W for _, r in cov[w]])
    assert len(values) == 16 * 28 and (len(values) - 1) % 3 == 0
    res = result['bins']['scaled_mae']['T']['all']['exposure_mapping_covariate']
    e1, e2 = res['tertile_edges']
    m = (len(values) - 1) // 3
    assert e1 == values[m] and e2 == values[2 * m]                   # the edges are covariates of units
    assert A.bin_index(e1, (e1, e2)) == 1 and A.bin_index(e2, (e1, e2)) == 2
    lower_inclusive = [int((values < e1).sum()), int(((values >= e1) & (values < e2)).sum()), int((values >= e2).sum())]
    upper_inclusive = [int((values <= e1).sum()), int(((values > e1) & (values <= e2)).sum()), int((values > e2).sum())]
    assert [res['tertiles'][t]['n_far'] for t in A.TERTILES] == lower_inclusive != upper_inclusive


def test_gpu_rule_of_the_amendment(env, dom, W, tmp_path):
    """protocol/tpami_domains_gpu_amendment_v01.json: the sessions of a family and domain may run on different models of
    the two allowed ones, which is reported per session; every job names the GPU of its session's verification record;
    a session on another model is refused."""
    a, b = AD.session_names(FAMILY, DOMAIN, len(W))
    g40, g80 = M.ALLOWED_GPUS
    assert (g40, g80) == ('NVIDIA A100-SXM4-40GB', 'NVIDIA A100-SXM4-80GB') and X.REQUIRED_GPU == g40
    sess = write_sessions(tmp_path / 'mixed', FAMILY, W, env['design'], dom, gpus={b: g80})
    result, _, _, _ = AD.analyze(DOMAIN, FAMILY, sess[0][0], sess[1][0])
    assert result['engineering'][a]['gpus'] == [g40] and result['engineering'][b]['gpus'] == [g80]
    assert result['status'] == AD.STATUS
    r = sess[1][1] / 'out/jobs' / f'train_{FAMILY}_{DOMAIN}_world_11_S' / 'result.json'
    x = json.loads(r.read_text())
    x['environment']['gpu'] = g40                                   # an allowed model, but not the one of its session
    r.write_text(json.dumps(x))
    with pytest.raises(RuntimeError, match='GPU differs from the GPU of the session: train_'):
        AD.analyze(DOMAIN, FAMILY, sess[0][0], sess[1][0])
    other = write_sessions(tmp_path / 'other', FAMILY, W, env['design'], dom, gpus={a: 'Tesla T4'})
    with pytest.raises(RuntimeError, match='outside the allowed models'):
        AD.analyze(DOMAIN, FAMILY, other[0][0], other[1][0])
