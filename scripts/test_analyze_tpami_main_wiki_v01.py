"""Tests of scripts/analyze_tpami_main_wiki_v01.py on the real frozen world inputs with synthetic job records.

Synthetic medians with a known structure (exposed units improve most, siblings less, far units least) are written as
complete, verified session folders for one new family. The output is compared with independent recomputations
(pooled tau by ratio of means and by the T stratum rule, half pooling with a partial exclusion, a per-stratum pool,
lag-1 losses, lambda_far, the T unexposed-strata quantity, bootstrap draws, the similarity measure, a similarity bin,
the covariate tertiles and slope, the control bridge, the frozen Block-1 summary, a contrast); nonfinite jobs, tampered
inputs, jobs out of order, a foreign verification record, changed frozen files and an existing output are refused.
"""
import hashlib, json, shutil, sys, zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_main_wiki_v01 as A
import run_tpami_main_wiki_v01 as M
import run_tpami_lr_pilot_v01b as X
import real_exposure_scoring_v01 as B1S
import tpami_policies_v01 as TP

FAMILY = 'timesfm25'
FREEZE_UTC = datetime(2026, 11, 7, 6, 0, tzinfo=timezone.utc)
PLAN_FILE = ROOT / 'protocol/tpami_analysis_plan_v01.json'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope='module')
def frozen(tmp_path_factory):
    """Temporary frozen design, plan and freeze record (the real files stay drafts until the freeze)."""
    tmp = tmp_path_factory.mktemp('frozen')
    d = json.loads(M.DESIGN.read_text())
    d['learning_rates'].update(timesfm25=1e-06, moirai2=1e-05, tirex=1e-05)
    design = tmp / 'design.json'; design.write_text(json.dumps(d))
    plan = json.loads(PLAN_FILE.read_text()); plan['status'] = 'frozen_for_test'
    plan['scorer']['sha256'] = sha(ROOT / 'scripts/score_tpami_wiki_v01.py')
    plan_path = tmp / 'plan.json'; plan_path.write_text(json.dumps(plan))
    saved = (M.DESIGN, M.DESIGN_SHA, A.PLAN, A.PLAN_SHA, A.SCORER_SHA, A.FREEZE_RECORD)
    M.DESIGN, M.DESIGN_SHA = design, sha(design)
    A.PLAN, A.PLAN_SHA, A.SCORER_SHA = plan_path, sha(plan_path), plan['scorer']['sha256']
    files = {p: sha(ROOT / p) for p in A.REQUIRED_FROZEN}
    fr = tmp / 'freeze_record.json'
    fr.write_text(json.dumps(dict(created_utc=FREEZE_UTC.isoformat(), design=dict(sha256=M.DESIGN_SHA), runner_sha256=sha(ROOT / A.SOURCES[0]),
                                  plan_sha256=A.PLAN_SHA, scorer_sha256=A.SCORER_SHA, analysis_script_sha256=sha(A.__file__), files=files)))
    A.FREEZE_RECORD = fr
    yield d
    M.DESIGN, M.DESIGN_SHA, A.PLAN, A.PLAN_SHA, A.SCORER_SHA, A.FREEZE_RECORD = saved


@pytest.fixture(scope='module')
def W(frozen):
    return {w: A.world_inputs(w, frozen) for w in A.WORLDS}


def synth(world, model, wi):
    """Synthetic native medians: F noisy, C = F + small noise, policy = C moved toward the target by group-specific shares."""
    T = wi['targets'].astype(np.float64)
    def rng(tag):
        return np.random.default_rng(zlib.crc32(f'{world}|{tag}'.encode()))
    F = T * (1 + 0.3 * rng('F').standard_normal(T.shape)) + 1.0
    if model == 'F':
        return F.astype(np.float32)
    C = F + 0.02 * np.abs(T) * rng('C').standard_normal(T.shape)
    if model in ('C', 'C_py'):
        return (C + (0.01 * np.abs(T) * rng(model).standard_normal(T.shape) if model == 'C_py' else 0)).astype(np.float32)
    z = wi['masks'][model].astype(int); twin = np.arange(64) ^ 1
    f = np.zeros((3, 64, 1))
    f[0, :, 0] = np.where(z == 1, 0.5, np.where(z[twin] == 1, 0.2, 0.05))
    f[1:, :, 0] = np.where(z == 1, 0.1, 0.02)
    base = C if not model.endswith('_py') else synth(world, 'C_py', wi).astype(np.float64)
    out = base + f * (T - base) + 0.002 * np.abs(T) * rng(model).standard_normal(T.shape)
    return out.astype(np.float32)


def write_sessions(root, family, W, d, nonfinite=(), swap=None, completed_early=False):
    """Both sessions of a family as verified run copies: RUN/out/jobs/<job>/ plus the verifier's record per session.
    Returns {group: (verification record path, run copy path)}."""
    src = {k: sha(ROOT / k) for k in A.SOURCES}
    fr = json.loads(A.FREEZE_RECORD.read_text())
    out = {}
    for group in ('old', 'new'):
        session = f'{family}_{group}'
        run_id = f'tpami_main_wiki_{session}_20261108T000000_000000Z'
        run = root / run_id
        clock = FREEZE_UTC + timedelta(hours=1)
        jobs = M.job_list(session, d)
        order = list(range(len(jobs)))
        if swap and swap[0] == session:
            i, j = swap[1]; order[i], order[j] = order[j], order[i]
        times = {}
        for k in order:
            times[jobs[k]['id']] = (clock, clock + timedelta(seconds=30)); clock += timedelta(seconds=40)
        for j in jobs:
            dd = run / 'out' / 'jobs' / j['id']; dd.mkdir(parents=True)
            r = dict(job=j, session=session, status='passed', design_sha256=M.DESIGN_SHA, runner_sha256=src[A.SOURCES[0]],
                     execution_core_sha256=src[A.SOURCES[1]], adapters_sha256=src[A.SOURCES[2]], test_mode=False,
                     environment=dict(gpu=X.REQUIRED_GPU, nvidia_smi='580.82.07, NVIDIA A100-SXM4-40GB'), elapsed_seconds=30.0,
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
                    med = synth(j['world'], model, wi)
                    np.savez(dd / 'predictions.npz', median=med)
                    r['predictions'] = dict(file_sha256=sha(dd / 'predictions.npz'), median_array_hash=X.array_hash(med))
            (dd / 'result.json').write_text(json.dumps(r))
        completed = clock - timedelta(seconds=25 if completed_early else 0)
        rec = dict(status='passed_session_export_verification', session=session, run_id=run_id, run_copy=str(run),
                   jobs_completed_utc=completed.isoformat(),
                   verifier_sha256=fr['files'][A.VERIFIER], design_sha256=M.DESIGN_SHA, archive_sha256='aa' * 32,
                   bundle_zip_sha256='bb' * 32, chronos2_gate=dict(status='passed', clone_final_state_sha256='cc' * 32))
        path = root / f'{session}_verification.json'; path.write_text(json.dumps(rec))
        out[group] = (path, run)
    return out


@pytest.fixture(scope='module')
def analysis(frozen, W, tmp_path_factory):
    sess = write_sessions(tmp_path_factory.mktemp('runs'), FAMILY, W, frozen)
    return A.analyze(FAMILY, sess['old'][0], sess['new'][0]), sess


def own_losses(world, model, wi, metric='scaled_mae'):
    med = synth(world, model, wi).astype(np.float64)
    mae = np.abs(med - wi['targets'].astype(np.float64)).mean(axis=2)
    if metric == 'mae':
        return mae
    if metric == 'scaled_mae_lag1':
        pc = wi['ev']['pre_context'].astype(np.float64)
        return mae / np.mean(np.abs(np.diff(pc, axis=1)), axis=1).astype(np.float32).astype(np.float64)[None, :]
    return mae / wi['scale7'].astype(np.float64)[None, :]


def own_tau(world, pol, wi, strata=range(4), metric='scaled_mae'):
    delta = own_losses(world, pol, wi, metric)[0] - own_losses(world, 'C', wi, metric)[0]
    z = wi['masks'][pol]
    return np.mean([delta[(wi['strata'] == k) & (z == 1)].mean() for k in strata])


def test_pooled_tau_lag1_and_lambda_far_match_independent_arithmetic(analysis, W):
    (result, rows, b1, keep), _ = analysis
    q = result['pooled']['scaled_mae']['Q']['overall']['batch2']['quantities']
    assert abs(q['tau']['point'] - np.mean([own_tau(w, 'Q', W[w]) for w in M.NEW])) < 1e-12
    lag1 = result['pooled']['scaled_mae_lag1']['Z']['overall']['all16']['quantities']['tau']['point']
    assert abs(lag1 - np.mean([own_tau(w, 'Z', W[w], metric='scaled_mae_lag1') for w in A.WORLDS])) < 1e-12
    s = result['pooled']['scaled_mae']['S']['overall']['batch2']['quantities']
    taus, fars = [], []
    for w in M.NEW:
        wi = W[w]; z = wi['masks']['S']; twin = np.arange(64) ^ 1
        delta = own_losses(w, 'S', wi)[0] - own_losses(w, 'C', wi)[0]
        far = (z == 0) & (z[twin] == 0)
        taus.append(own_tau(w, 'S', wi)); fars.append(np.mean([delta[(wi['strata'] == k) & far].mean() for k in range(4)]))
    assert abs(s['lambda_far']['point'] - np.mean(fars) / np.mean(taus)) < 1e-12
    assert q['tau']['interval'][0] <= q['tau']['point'] <= q['tau']['interval'][1]
    assert q['tau']['point'] < 0 and q['sigma_sib']['point'] < q['sigma_far']['point'] < 0   # synthetic structure
    st = result['pooled']['mae']['L']['stratum_2']['block1']['quantities']['tau']['point']
    assert abs(st - np.mean([own_tau(w, 'L', W[w], strata=[2], metric='mae') for w in M.OLD])) < 1e-12
    rec = result['pooled']['scaled_mae']['Q']['overall']['all16']['quantities']
    assert abs(rec['recovery_G']['point'] - rec['Ghat']['point'] / rec['tau']['point']) < 1e-12


def test_T_stratum_rule_and_unexposed_strata(analysis, W):
    (result, *_), _ = analysis
    got = result['pooled']['scaled_mae']['T']['overall']['batch2']['quantities']['tau']['point']
    per, unexp = {k: [] for k in range(4)}, {k: [] for k in range(4)}
    for w in M.NEW:
        wi = W[w]
        delta = own_losses(w, 'T', wi)[0] - own_losses(w, 'C', wi)[0]
        for k in range(4):
            if k in TP.t_strata(wi['w']):
                per[k].append(own_tau(w, 'T', wi, strata=[k]))
            else:
                unexp[k].append(delta[16 * k:16 * k + 16].mean())
    assert all(len(v) == 4 for v in per.values()) and all(len(v) == 4 for v in unexp.values())
    tau_t = np.mean([np.mean(v) for v in per.values()])
    assert abs(got - tau_t) < 1e-12
    u = result['T_unexposed_strata']['scaled_mae']['batch2']
    assert abs(u['mean_change_unexposed_strata']['point'] - np.mean([np.mean(v) for v in unexp.values()])) < 1e-12
    assert abs(u['ratio_to_tau_T']['point'] - np.mean([np.mean(v) for v in unexp.values()]) / tau_t) < 1e-10
    assert u['worlds_excluded_nonfinite'] == []


def test_bootstrap_draws_contrast_and_kept_draws(analysis, W):
    (result, rows, b1, keep), _ = analysis
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    sums, counts, abs_sums, excl = A.group_arrays(by_key, 'L', 'overall', 'scaled_mae', ['tau'])
    index = A.bootstrap_index()
    rng = np.random.default_rng(np.random.SeedSequence([2420474105, 40]))
    old = rng.integers(0, 8, size=(10000, 8)); new = rng.integers(0, 8, size=(10000, 8))
    assert np.array_equal(index['block1'], old) and np.array_equal(index['batch2'], new + 8)
    draws = A.pooled_draws(sums, counts, index['all16'][:3])
    for b in range(3):
        worlds = [M.OLD[i] for i in old[b]] + [M.NEW[i] for i in new[b]]
        manual = np.mean([by_key[(w, 'scaled_mae', 'L', 'overall')]['tau'] for w in worlds])
        assert abs(draws[b, 0] - manual) < 1e-12 and abs(keep['scaled_mae__L__all16__tau'][b] - manual) < 1e-12
    assert excl == []
    c = result['saturation_contrasts']['scaled_mae']['batch2']['lambda_far[S]-lambda_far[Q]']
    pq = result['pooled']['scaled_mae']
    assert abs(c['point'] - (pq['S']['overall']['batch2']['quantities']['lambda_far']['point']
                             - pq['Q']['overall']['batch2']['quantities']['lambda_far']['point'])) < 1e-12


def test_similarity_bins_and_covariate(analysis, W):
    (result, *_), _ = analysis
    wi = W['world_11']
    def scalar(x, y):
        vs = []
        for s in (x, y):
            a = np.log1p(s.astype(np.float64))
            a = np.array([a[i] - np.mean(a[i % 7::7]) for i in range(128)])
            vs.append(np.diff(a))
        return float(np.corrcoef(vs[0], vs[1])[0, 1])
    pc = wi['ev']['pre_context']
    for p in (0, 7, 19, 31):
        assert abs(wi['sim_bin'][p] - scalar(pc[2 * p], pc[2 * p + 1])) < 1e-10
    assert abs(wi['corr'][3, 40] - scalar(pc[3], pc[40])) < 1e-10
    sums = cnt = 0.0
    for w in M.NEW:
        x = W[w]; z = x['masks']['Q']
        delta = own_losses(w, 'Q', x)[0] - own_losses(w, 'C', x)[0]
        for u in np.flatnonzero(z == 1):
            if x['sim_bin'][u // 2] >= 0.6:
                sums += delta[u]; cnt += 1
    row = result['bins']['scaled_mae']['Q']['batch2']['bins']['r>=0.6']
    assert row['n_exposed'] == cnt and (cnt == 0 or abs(row['tau']['point'] - sums / cnt) < 1e-12)
    twin = np.arange(64) ^ 1   # covariate: tertile edges, a tertile mean and the slope, recomputed by brute force
    rs, ds, sxy, sxx = [], [], 0.0, 0.0
    for w in M.NEW:
        x = W[w]; z = x['masks']['L']
        delta = own_losses(w, 'L', x)[0] - own_losses(w, 'C', x)[0]
        exposed = np.flatnonzero(z == 1)
        rw, dw = [], []
        for u in range(64):
            if z[u] == 0 and z[twin[u]] == 0:
                rw.append(max(x['corr'][u, j] for j in exposed)); dw.append(delta[u])
        rw, dw = np.array(rw), np.array(dw)
        sxy += ((rw - rw.mean()) * (dw - dw.mean())).sum(); sxx += ((rw - rw.mean()) ** 2).sum()
        rs += list(rw); ds += list(dw)
    rs, ds = np.array(rs), np.array(ds)
    cov = result['bins']['scaled_mae']['L']['batch2']['exposure_mapping_covariate']
    edges = np.quantile(rs, [1 / 3, 2 / 3])
    assert np.allclose(cov['tertile_edges'], edges, rtol=0, atol=1e-15)
    top = rs >= edges[1]
    assert cov['tertiles']['upper_third']['n_far'] == top.sum() and abs(cov['tertiles']['upper_third']['sigma_far']['point'] - ds[top].mean()) < 1e-12
    slope = sxy / sxx
    assert abs(cov['within_world_slope']['far_change_per_unit_covariate']['point'] - slope) < 1e-9 * max(1, abs(slope))
    assert sum(v['n_far'] for v in cov['fixed_bins'].values()) == len(rs)


def test_bridge_block1_summary_and_engineering(analysis, W):
    (result, rows, b1, keep), _ = analysis
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    br = result['control_bridge']['scaled_mae_lag1']['Q_vs_Q_py']
    for w in M.BRIDGE_WORLDS:
        a, b = by_key[(w, 'scaled_mae_lag1', 'Q', 'overall')], by_key[(w, 'scaled_mae_lag1', 'Q_py', 'overall')]
        assert br['per_world'][w]['sigma_far']['difference'] == a['sigma_far'] - b['sigma_far']
    assert br['n_worlds'] == 4
    for bs in A.BATCH_SETS:
        summ = result['block1_analysis'][bs]['summary']
        summ1 = result['block1_analysis_lag1'][bs]['summary']
        for pol in ('Z', 'L'):
            assert abs(summ['estimands']['mae']['overall'][pol]['tau']['mean'] - result['pooled']['mae'][pol]['overall'][bs]['quantities']['tau']['point']) < 1e-12
            assert abs(summ1['estimands']['scaled_mae_lag1']['overall'][pol]['tau']['mean']
                       - result['pooled']['scaled_mae_lag1'][pol]['overall'][bs]['quantities']['tau']['point']) < 1e-12
        assert result['block1_analysis'][bs]['worlds_excluded'] == []
    r, p = b1['block1_analysis']; r1, p1 = b1['block1_analysis_lag1']
    assert len(r) == 16 * 4 * 2 * 5 and len(p) == 16 * 2 * 2 * 5 and {x['metric'] for x in r1} == {'scaled_mae_lag1'} and len(r1) == 16 * 4 * 5
    eng = result['engineering'][f'{FAMILY}_old']
    assert eng['repeats'][0]['bitwise_identical_predictions'] and eng['gates'][f'gate_{FAMILY}']['passed'] and result['freeze_before_first_job']
    assert result['composition_identity']['max_residual_by_batch_set']['batch2'] <= 1e-12
    json.dumps(result, allow_nan=False)


def test_half_pooled_partial_exclusion_and_nonfinite(frozen, W, tmp_path):
    bad = (f'train_{FAMILY}_world_10_Q', f'train_{FAMILY}_world_03_L', f'train_{FAMILY}_world_12_R', f'train_{FAMILY}_world_14_T')
    sess = write_sessions(tmp_path, FAMILY, W, frozen, nonfinite=bad)
    result, rows, b1, keep = A.analyze(FAMILY, sess['old'][0], sess['new'][0])
    q = result['pooled']['scaled_mae']['Q']['overall']
    assert q['batch2']['records_excluded_nonfinite'] == ['world_10'] and q['block1']['records_excluded_nonfinite'] == []
    h = result['pooled']['scaled_mae']['half_pooled']['overall']['batch2']
    assert h['records_excluded_nonfinite'] == ['world_12:R']
    vals = [own_tau(w, p, W[w]) for w in M.NEW for p in A.HALF if not (w == 'world_12' and p == 'R')]
    assert len(vals) == 23 and abs(h['quantities']['tau']['point'] - np.mean(vals)) < 1e-12
    assert result['block1_analysis']['block1']['worlds_excluded'] == ['world_03']
    assert result['block1_analysis']['batch2']['worlds_excluded'] == ['world_12']
    assert result['T_unexposed_strata']['scaled_mae']['batch2']['worlds_excluded_nonfinite'] == ['world_14']
    assert [n['job'] for n in result['engineering'][f'{FAMILY}_new']['nonfinite']] == [bad[0], bad[2], bad[3]]
    assert result['bins']['scaled_mae']['Q']['batch2']['worlds_excluded_nonfinite'] == ['world_10']


def test_refusals(analysis, frozen, W, tmp_path):
    _, sess = analysis
    rec_path, run = sess['old']
    rec_old = json.loads(rec_path.read_text())
    counter = [0]

    def copy_with(fn):
        counter[0] += 1
        dest = tmp_path / f'c{counter[0]}'; dest.mkdir()
        new_run = dest / run.name
        shutil.copytree(run, new_run)
        fn(new_run)
        p = dest / 'ver.json'; p.write_text(json.dumps(dict(rec_old, run_copy=str(new_run))))
        return p, new_run

    def tamper_pred(rdir):
        p = rdir / 'out/jobs' / f'train_{FAMILY}_world_02_S' / 'predictions.npz'
        med = np.load(p)['median']; med[0, 0, 0] += 1.0; np.savez(p, median=med)
    with pytest.raises(RuntimeError, match='Predictions changed'):
        A.analyze(FAMILY, copy_with(tamper_pred)[0], sess['new'][0])

    def tamper_batches(rdir):
        r = rdir / 'out/jobs' / f'train_{FAMILY}_world_04_T' / 'result.json'
        x = json.loads(r.read_text()); x['intended_batches'][0]['fragment_ids'][0] += 1; r.write_text(json.dumps(x))
    with pytest.raises(RuntimeError, match='Intended batches differ'):
        A.analyze(FAMILY, copy_with(tamper_batches)[0], sess['new'][0])

    def ds_store(rdir):
        (rdir / 'out/jobs/.DS_Store').write_text('x')
    _, ds_run = copy_with(ds_store)
    A.verify_session(f'{FAMILY}_old', ds_run / 'out', frozen, W, FREEZE_UTC, A.utc(rec_old['jobs_completed_utc']))   # dot-files are ignored
    swapped = write_sessions(tmp_path / 'swap', FAMILY, W, frozen, swap=(f'{FAMILY}_old', (5, 6)))
    with pytest.raises(RuntimeError, match='not in frozen order'):
        A.analyze(FAMILY, swapped['old'][0], swapped['new'][0])
    early = write_sessions(tmp_path / 'early', FAMILY, W, frozen, completed_early=True)
    with pytest.raises(RuntimeError, match='outside the verified run'):
        A.analyze(FAMILY, early['old'][0], early['new'][0])
    foreign = tmp_path / 'foreign.json'
    foreign.write_text(json.dumps(dict(rec_old, verifier_sha256='0' * 64)))
    with pytest.raises(RuntimeError, match='verification record'):
        A.analyze(FAMILY, foreign, sess['new'][0])
    saved = A.SCORER_SHA
    A.SCORER_SHA = '0' * 64
    try:
        with pytest.raises(RuntimeError, match='Frozen scorer changed'):
            A.analyze(FAMILY, rec_path, sess['new'][0])
    finally:
        A.SCORER_SHA = saved
    original = A.FREEZE_RECORD.read_text()
    fr = json.loads(original); fr['files']['scripts/tpami_policies_v01.py'] = '0' * 64
    A.FREEZE_RECORD.write_text(json.dumps(fr))
    try:
        with pytest.raises(RuntimeError, match='Frozen files changed'):
            A.analyze(FAMILY, rec_path, sess['new'][0])
    finally:
        A.FREEZE_RECORD.write_text(original)


def test_main_writes_outputs_once(analysis, tmp_path):
    _, sess = analysis
    out = tmp_path / 'out'
    args = ['--family', FAMILY, '--old-verification', str(sess['old'][0]), '--new-verification', str(sess['new'][0]), '--out-dir', str(out)]
    A.main(args)
    result = json.loads((out / 'RESULT.json').read_text())
    assert result['draws_file']['sha256'] == sha(out / 'DRAWS.npz')
    with np.load(out / 'DRAWS.npz') as z:
        assert len(z.files) == 3 * 8 * 2 + (8 + 4 + 5 * 8) * 2 and z['scaled_mae__T__all16__tau'].shape == (10000,)
        assert 'scaled_mae__S__batch2__lambda_far' in z.files and 'mae__S__batch2__lambda_far' not in z.files
    assert all((out / n).exists() for n in ('RECORDS.csv', 'BLOCK1_RECORDS.csv', 'BLOCK1_PAIRS.csv', 'BLOCK1_RECORDS_LAG1.csv', 'BLOCK1_PAIRS_LAG1.csv'))
    with pytest.raises(RuntimeError, match='runs once'):
        A.main(args)


def test_constants_match_the_plan():
    plan = json.loads(PLAN_FILE.read_text())
    assert 'SeedSequence([2420474105, 40])' in plan['bootstrap']['generator'] and A.BOOT_KEY == (2420474105, 40)
    assert 'size=(10000, 8)' in plan['bootstrap']['draws'] and A.DRAWS == 10000
    assert plan['similarity_bins']['bins'] == 'r < 0.3, 0.3 <= r < 0.6, r >= 0.6' and A.BINS == ('r<0.3', '0.3<=r<0.6', 'r>=0.6')
    for name, _, _ in A.CONTRASTS:
        assert name in plan['saturation_contrasts']['contrasts']
    assert 'tertiles' in plan['exposure_mapping_covariate']['bins']
    assert all(k in plan['recovery_fractions']['quantities'] for k in A.RATIOS if k.startswith('recovery_'))


def test_cross_session_reproduction(frozen, W, tmp_path):
    """Chronos-2: identical predictions give zero differences, a different one does not; a perturbed Block-1 file is
    refused by its record."""
    preds, items = {}, {}
    runs = tmp_path / 'runs'
    for w in M.OLD:
        wi = W[w]
        preds[f'F_chronos2_{w}'] = synth(w, 'F', wi)
        rec = {}
        for pol in M.world_policies(w):
            preds[f'train_chronos2_{w}_{pol}'] = synth(w, pol, wi)
        for model in B1S.MODELS:
            path = runs / 'run_x' / 'scientific' / w / 'evaluation' / model / 'predictions.npz'
            path.parent.mkdir(parents=True)
            np.savez(path, median=synth(w, model, wi) if not (w == 'world_02' and model == 'L') else synth(w, 'R', wi))
            rec[model] = dict(bytes=path.stat().st_size, sha256=sha(path))
        items[w] = dict(run_id='run_x', predictions=rec)
    scores = tmp_path / 'scores.json'
    scores.write_text(json.dumps(dict(scorer_sha256=sha(ROOT / 'scripts/real_exposure_scoring_v01.py'), inputs=items)))
    saved = A.BLOCK1_SCORES_SHA
    A.BLOCK1_SCORES_SHA = sha(scores)
    try:
        out = A.cross_session('chronos2', W, preds, scores, runs)
        assert all(out[w]['predictions'][m]['bitwise_identical'] for w in M.OLD for m in B1S.MODELS if (w, m) != ('world_02', 'L'))
        assert not out['world_02']['predictions']['L']['bitwise_identical'] and out['world_02']['estimands']['scaled_mae']['L']['tau']['difference'] != 0
        assert all(v['difference'] == 0.0 for w in M.OLD for m in A.METRICS for pol in ('Z', 'R')
                   for v in out[w]['estimands'][m][pol].values())
        np.savez(runs / 'run_x/scientific/world_05/evaluation/R/predictions.npz', median=synth('world_05', 'F', W['world_05']))
        with pytest.raises(RuntimeError, match='Block-1 prediction differs'):
            A.cross_session('chronos2', W, preds, scores, runs)
    finally:
        A.BLOCK1_SCORES_SHA = saved


def test_chronos2_end_to_end(frozen, W, tmp_path):
    """The Chronos-2 path: no gate job, audit.json required, cross-session reproduction against Block-1 files."""
    sess = write_sessions(tmp_path / 'runs', 'chronos2', W, frozen)
    items, runs = {}, tmp_path / 'b1runs'
    for w in M.OLD:
        rec = {}
        for model in B1S.MODELS:
            path = runs / 'run_b1' / 'scientific' / w / 'evaluation' / model / 'predictions.npz'
            path.parent.mkdir(parents=True)
            np.savez(path, median=synth(w, model, W[w]))
            rec[model] = dict(bytes=path.stat().st_size, sha256=sha(path))
        items[w] = dict(run_id='run_b1', predictions=rec)
    scores = tmp_path / 'scores.json'
    scores.write_text(json.dumps(dict(scorer_sha256=sha(ROOT / 'scripts/real_exposure_scoring_v01.py'), inputs=items)))
    saved = A.BLOCK1_SCORES_SHA
    A.BLOCK1_SCORES_SHA = sha(scores)
    try:
        with pytest.raises(RuntimeError, match='needs the Block-1 scores'):
            A.analyze('chronos2', sess['old'][0], sess['new'][0])
        result, rows, b1, keep = A.analyze('chronos2', sess['old'][0], sess['new'][0], scores, runs)
        assert result['engineering']['chronos2_old']['gates'] == {} and result['engineering']['chronos2_new']['jobs'] == 85
        cs = result['cross_session_reproduction']
        assert all(cs[w]['predictions'][m]['bitwise_identical'] for w in M.OLD for m in B1S.MODELS)
        json.dumps(result, allow_nan=False)
        (sess['old'][1] / 'out/jobs/train_chronos2_world_03_Q/audit.json').unlink()
        with pytest.raises(RuntimeError, match='audit missing'):
            A.analyze('chronos2', sess['old'][0], sess['new'][0], scores, runs)
    finally:
        A.BLOCK1_SCORES_SHA = saved
