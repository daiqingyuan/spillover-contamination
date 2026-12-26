"""Frozen analysis of the TPAMI main grid, Wikipedia domain; one model family per invocation.

Plan: protocol/tpami_analysis_plan_v01.json, frozen together with this script and the per-world scorer
(scripts/score_tpami_wiki_v01.py) before any batch-2 or Block-1-extension prediction exists; the freeze record
protocol/tpami_main_wiki_freeze_record_v01.json holds their SHA-256 values and those of every other frozen file. The
preregistered list is protocol/wiki_batch2_design_v01.json analysis_preregistered; the runs follow
protocol/tpami_main_wiki_design_v01.json.

Runs once per family, after both of its sessions (<family>_old: world_01..08 with the Q/S/T extension; <family>_new:
world_09..16 with the control bridge on world_09..12) are exported and verified by the frozen session verifier
(scripts/verify_tpami_main_wiki_session_v01.py, which checks the run identity, bundle, GPU, job list, stages and the
Chronos-2 two-update gate). Its two records are the inputs; the run folders are taken from them. Every frozen file is
checked against the freeze record, then every job record of both sessions is checked (identity, sources, GPU, status,
frozen order and timing, training seed, intended batch hashes recomputed from the pinned policy files, prediction file
hashes) before any prediction is decoded. Then, for scaled MAE with the frozen lag-7 scale (primary), raw MAE
(secondary) and scaled MAE with the lag-1 scale (sensitivity):
  1. per-world records for every treated policy and scope (score_tpami_wiki_v01.record);
  2. the Block-1 analysis of the family (real_exposure_scoring_v01.world_records and summarize) on each batch set, also
     with the lag-1 scale;
  3. pooled ratios of means with world-level bootstrap intervals (T by its stratum rule, plus its unexposed-strata
     quantity; Z, Z_complement and R also pooled together), recovery fractions, and paired saturation contrasts;
  4. similarity bins and the exposure-mapping covariate (unit level, with the same bootstrap draws);
  5. control bridge (world_09..12), cross-session reproduction (Chronos-2 only), diagnostics, engineering summary.
Batch sets: batch2 (world_09..16), block1 (world_01..08), all16; analysis_map in the output names the confirmatory batch
set of each preregistered item. Descriptive only: intervals describe resampling over worlds conditional on the calendar;
no p-values. DRAWS.npz keeps the per-draw pooled tau for the cross-domain ratio.

Usage: python3 analyze_tpami_main_wiki_v01.py --family FAMILY --old-verification REC --new-verification REC --out-dir DIR
           [--block1-scores evidence/real_exposure_v01_scores/REAL_EXPOSURE_SCORES_v01.json
            --block1-runs evidence/real_exposure_v01_run_copies]       (both required for chronos2)
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, csv, hashlib, io, json, math, platform, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_tpami_main_wiki_v01 as M      # sessions, frozen job lists, frozen input resolution
import run_tpami_lr_pilot_v01b as X      # execution core: hashes, intended batches, constants
import real_exposure_scoring_v01 as B1S
import score_tpami_wiki_v01 as S
import tpami_policies_v01 as TP

PLAN = ROOT / 'protocol/tpami_analysis_plan_v01.json'
PLAN_SHA = '584cd066cbc46f388c2f3cc9c7497d6629478f97c2f145d6a8850798ec692189'  # frozen plan
SCORER_SHA = 'e6f2250593e933d1cd2d3b0525d18407bf07e8f7c81780005a28f8e38620ee92'  # frozen scorer
FREEZE_RECORD = ROOT / 'protocol/tpami_main_wiki_freeze_record_v01.json'
BLOCK1_SCORES_SHA = '1a517ff11df59c778e06a300d292f13cd9639a0e2580d977e952463c7a216a94'
SOURCES = ('scripts/run_tpami_main_wiki_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py')
VERIFIER = 'scripts/verify_tpami_main_wiki_session_v01.py'
REQUIRED_FROZEN = SOURCES[1:] + (VERIFIER, 'scripts/real_exposure_scoring_v01.py', 'scripts/tpami_policies_v01.py',
                                 'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py')
METRICS = ('scaled_mae', 'mae', 'scaled_mae_lag1')
PRIMARY = 'scaled_mae'
TREATED = S.TREATED
HALF = ('Z', 'Z_complement', 'R')
BRIDGE = ('Z_py', 'Q_py')
GROUPS = TREATED + ('half_pooled',)
SATURATION = dict({p: TP.SATURATION[p] for p in TREATED}, half_pooled=0.5)
BATCH_OF = dict({w: 'block1' for w in M.OLD}, **{w: 'batch2' for w in M.NEW})
WORLDS = M.OLD + M.NEW
BATCH_SETS = ('batch2', 'block1', 'all16')
SCOPES = ('overall', 'stratum_0', 'stratum_1', 'stratum_2', 'stratum_3')
MEANS = ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'sib_minus_far', 'DE', 'I',
         'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far',
         'Ghat', 'That_near', 'That_far', 'Theta_near', 'Theta_far')
RATIOS = dict(lambda_X=('sigma_X', 'tau'), lambda_sib=('sigma_sib', 'tau'), lambda_far=('sigma_far', 'tau'),
              sib_minus_far_over_tau=('sib_minus_far', 'tau'), lambda_T_near=('sigma_T_near', 'tau'),
              lambda_T_far=('sigma_T_far', 'tau'), lambda_XT_near=('sigma_XT_near', 'tau'), lambda_XT_far=('sigma_XT_far', 'tau'),
              recovery_G=('Ghat', 'tau'), recovery_T_near=('That_near', 'tau'), recovery_T_far=('That_far', 'tau'),
              recovery_Theta_near=('Theta_near', 'tau'), recovery_Theta_far=('Theta_far', 'tau'))
CONTRASTS = ([(f'lambda_sib[{p}]-lambda_sib[half_pooled]', ('lambda_sib', p), ('lambda_sib', 'half_pooled')) for p in ('Q', 'L', 'S', 'T')]
             + [(f'lambda_far[{p}]-lambda_far[Q]', ('lambda_far', p), ('lambda_far', 'Q')) for p in ('L', 'S', 'T')]
             + [(f'lambda_T_near[{g}]-lambda_T_far[{g}]', ('lambda_T_near', g), ('lambda_T_far', g)) for g in GROUPS])
BINS = ('r<0.3', '0.3<=r<0.6', 'r>=0.6')
TERTILES = ('lower_third', 'middle_third', 'upper_third')
DRAWS, BOOT_KEY = 10000, (2420474105, 40)
KEPT_PRIMARY = ('lambda_sib', 'lambda_far', 'recovery_G', 'recovery_T_near', 'recovery_T_far', 'recovery_Theta_near', 'recovery_Theta_far')
CHECK_TOL = 1e-12


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def now():
    return datetime.now(timezone.utc).isoformat()


def fmean(values):
    values = [float(v) for v in values]
    return math.fsum(values) / len(values)


def max_or_none(values):
    values = [v for v in values if v is not None]
    return max(values) if values else None


def rel(path):
    path = Path(path).absolute()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def num(x):
    """JSON value of a float that may be NaN (undefined)."""
    return None if x is None or not math.isfinite(float(x)) else float(x)


def utc(text):
    t = datetime.fromisoformat(text)
    require(t.tzinfo is not None, 'Timestamp without time zone: ' + text)
    return t


# ---------------------------------------------------------------- freeze, inputs, similarity

def verify_frozen():
    """The design, plan, scorer, this script and every file of the freeze record are the frozen versions."""
    require(M.DESIGN_SHA is not None and PLAN_SHA is not None and SCORER_SHA is not None, 'Design, plan or scorer not frozen')
    require(X.file_sha(PLAN) == PLAN_SHA, 'Frozen analysis plan changed')
    require(X.file_sha(ROOT / 'scripts/score_tpami_wiki_v01.py') == SCORER_SHA, 'Frozen scorer changed')
    plan = json.loads(PLAN.read_text())
    require(plan['status'].startswith('frozen') and plan['scorer'].get('sha256') == SCORER_SHA, 'Plan is not frozen with this scorer')
    fr = json.loads(FREEZE_RECORD.read_text())
    require(fr['plan_sha256'] == PLAN_SHA and fr['scorer_sha256'] == SCORER_SHA
            and fr['analysis_script_sha256'] == X.file_sha(Path(__file__)), 'Analysis script differs from the freeze record')
    require(fr['design']['sha256'] == M.DESIGN_SHA and fr['runner_sha256'] == X.file_sha(ROOT / SOURCES[0]),
            'Design or runner differs from the freeze record')
    require(all(p in fr['files'] for p in REQUIRED_FROZEN), 'Freeze record lacks a file the analysis depends on')
    missing = [p for p in fr['files'] if not (ROOT / p).is_file()]
    require(not missing, 'Frozen files missing: ' + ', '.join(missing))
    changed = [p for p, h in fr['files'].items() if X.file_sha(ROOT / p) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    return plan, fr


def unit_vectors(pre_context):
    """Plan similarity_bins.measure (Wikipedia): log1p, minus each weekday's mean within the 128-day pre context, first
    differences, centred and scaled to unit norm (a zero vector when the variance is 0). The Pearson correlation of two
    units is the dot product of their vectors (0 if either variance is 0)."""
    a = np.log1p(np.asarray(pre_context, dtype=np.float64))
    require(a.shape == (64, 128) and np.isfinite(a).all(), 'Pre contexts malformed')
    a = a.copy()
    for d in range(7):
        a[:, d::7] -= a[:, d::7].mean(axis=1, keepdims=True)
    u = np.diff(a, axis=1)
    u -= u.mean(axis=1, keepdims=True)
    norm = np.sqrt((u * u).sum(axis=1))
    return np.where(norm[:, None] > 0, u / np.where(norm > 0, norm, 1.0)[:, None], 0.0)


def bin_index(r, edges=(0.3, 0.6)):
    return 0 if r < edges[0] else (1 if r < edges[1] else 2)


def diff_log_unit_vectors(windows):
    u = np.diff(np.log1p(np.asarray(windows, dtype=np.float64)), axis=1)
    u -= u.mean(axis=1, keepdims=True)
    norm = np.sqrt((u * u).sum(axis=1))
    return np.where(norm[:, None] > 0, u / np.where(norm > 0, norm, 1.0)[:, None], 0.0)


def world_inputs(world, d):
    """Frozen evaluation arrays, masks, scales and similarity measures of one world, each checked against its pin."""
    r = M.resolve(world, d)
    path, digest = r['evaluation']
    require(X.file_sha(path) == digest, 'Evaluation arrays changed: ' + world)
    with np.load(path, allow_pickle=False) as z:
        ev = {k: z[k].copy() for k in z.files}
    n = int(world.split('_')[1])
    if n <= 8:
        meta = json.loads((M.EXT / world / 'world_metadata.json').read_text())   # pinned through resolve
        meta1 = json.loads((M.B1 / world / 'world_metadata.json').read_text())
        apath, adigest, units = M.EXT / world / 'assignments_tpami.npz', meta['assignments_tpami_sha256'], meta1['units']
        require(X.file_sha(M.B1 / world / 'assignments.npz') == meta1['assignments_sha256'], 'Block-1 assignments changed: ' + world)
        with np.load(M.B1 / world / 'assignments.npz', allow_pickle=False) as z:
            b1masks = {k: z[k].astype(np.int8) for k in z.files}
    else:
        meta = json.loads((M.B2 / world / 'world_metadata.json').read_text())
        apath, adigest, units = M.B2 / world / 'assignments.npz', meta['assignments_sha256'], meta['units']
        b1masks = None
    require(X.file_sha(apath) == adigest, 'Assignments changed: ' + world)
    with np.load(apath, allow_pickle=False) as z:
        masks = {k: z[k].astype(np.int8) for k in z.files}
    require(set(masks) == set(TP.POLICIES), 'Policy set of the assignments differs: ' + world)
    w = int(meta['local_index'])
    require(w == (n - 1 if n <= 8 else n - 9) and list(meta['t_strata']) == list(TP.t_strata(w)), 'World index or T strata differ: ' + world)
    reference = TP.masks(int(meta['master_seed']), w)
    require(all(np.array_equal(masks[p], reference[p]) for p in TP.POLICIES), 'Masks differ from the frozen policy rule: ' + world)
    if b1masks is not None:
        require(all(np.array_equal(masks[p], b1masks[p]) for p in B1S.POLICIES), 'Extension masks differ from Block 1: ' + world)
    if world in M.BRIDGE_WORLDS:
        masks.update(C_py=masks['C'], Z_py=masks['Z'], Q_py=masks['Q'])
    masks = S.validate_masks(masks, w)
    require([u['unit_id'] for u in units] == list(range(64)) and [u['pair_id'] for u in units] == [i // 2 for i in range(64)],
            'Unit layout differs: ' + world)
    strata = B1S.validate_strata(np.array([u['stratum'] for u in units], dtype=np.int64))
    targets = np.stack([ev[p + '_target'] for p in X.PERIODS])
    pc = ev['pre_context'].astype(np.float64)
    lag1 = np.mean(np.abs(np.diff(pc, axis=1)), axis=1).astype(np.float32)
    U = unit_vectors(ev['pre_context'])
    R = U @ U.T
    return dict(world=world, w=w, batch=BATCH_OF[world], ev=ev, targets=targets, scale7=ev['scale_lag7_fixed_pre_context'],
                scale1=lag1, masks=masks, strata=strata, files=r['files'], seed=r['training_seed'], corr=R,
                sim_log=[float(units[2 * p]['similarity']) for p in range(32)],
                sim_bin=[float(R[2 * p, 2 * p + 1]) for p in range(32)])


# ---------------------------------------------------------------- session verification records and job records

def session_run(session, record_path, fr):
    """The frozen verifier's record of one session; returns the run folder it extracted and the record."""
    rec = json.loads(Path(record_path).read_text())
    require(rec['status'] == 'passed_session_export_verification' and rec['session'] == session
            and rec['verifier_sha256'] == fr['files'][VERIFIER] and rec['design_sha256'] == M.DESIGN_SHA,
            'Session verification record missing, failed or from another verifier: ' + session)
    p = Path(rec['run_copy'])
    run = p if p.is_absolute() else ROOT / p
    require(run.name == rec['run_id'] and (run / 'out/jobs').is_dir(), 'Verified run folder not found: ' + session)
    require(isinstance(rec.get('jobs_completed_utc'), str), 'Verification record lacks the completion time: ' + session)
    return run / 'out', rec


def verify_session(session, run, d, W, freeze_utc, completed_utc):
    """Pass 1 checks every job record without decoding a prediction; pass 2 decodes and checks the medians."""
    family = M.sessions()[session][0]
    jobs = M.job_list(session, d)
    run = Path(run)
    found = sorted(p.name for p in (run / 'jobs').iterdir() if not p.name.startswith('.'))
    require(found == sorted(j['id'] for j in jobs), session + ': job folders differ from the frozen job list')
    src = {k: X.file_sha(ROOT / k) for k in SOURCES}
    recs, previous_finish = {}, None
    for j in jobs:
        dd = run / 'jobs' / j['id']
        r = json.loads((dd / 'result.json').read_text())
        require(r['job'] == j and r['session'] == session and r['design_sha256'] == M.DESIGN_SHA,
                'Job record not bound to the frozen design: ' + j['id'])
        require(r['runner_sha256'] == src[SOURCES[0]] and r['execution_core_sha256'] == src[SOURCES[1]]
                and r['adapters_sha256'] == src[SOURCES[2]], 'Job ran other sources: ' + j['id'])
        require(r.get('test_mode') in (None, False), 'Test-mode record: ' + j['id'])
        require((r.get('environment') or {}).get('gpu') == X.REQUIRED_GPU, 'GPU differs: ' + j['id'])
        start, finish = utc(r['started_utc']), utc(r['finished_utc'])
        require(start < finish and (previous_finish is None or previous_finish <= start), 'Jobs not in frozen order or overlapping: ' + j['id'])
        require(start > freeze_utc and finish <= completed_utc, 'Job outside the verified run (before the freeze or after completion): ' + j['id'])
        previous_finish = finish
        may_be_nonfinite = j['kind'] == 'train' and family != 'chronos2'
        require(r['status'] == 'passed' or (may_be_nonfinite and r['status'] == 'nonfinite'), f"{j['id']}: status {r['status']}")
        if j['kind'] == 'gate':
            require(r.get('gate_passed') is True and isinstance(r.get('selftest'), dict), 'Gate did not pass: ' + j['id'])
        else:
            require(r['training_seed'] == W[j['world']]['seed'], 'Training seed differs: ' + j['id'])
            require(isinstance(r.get('initial_state_sha256'), str), 'Initial state missing: ' + j['id'])
            if j['kind'] == 'train':
                frag, batches = M.load_policy(j['world'], dict(files=W[j['world']]['files']), j['policy'])
                require(r['intended_batches'] == X.intended_batches(frag, batches), 'Intended batches differ from the frozen inputs: ' + j['id'])
            if r['status'] == 'passed':
                require(X.file_sha(dd / 'predictions.npz') == r['predictions']['file_sha256'], 'Predictions changed: ' + j['id'])
                if j['kind'] == 'train':
                    require(r.get('steps_completed') == X.STEPS and r['final_state_sha256'] != r['initial_state_sha256'],
                            'Training incomplete or without effect: ' + j['id'])
                    if family == 'chronos2':
                        require((dd / 'audit.json').is_file() and json.loads((dd / 'audit.json').read_text()).get('status') == 'passed',
                                'Chronos-2 audit missing or not passed: ' + j['id'])
            else:
                require(not (dd / 'predictions.npz').exists() and r['nonfinite']['stage'] in ('loss', 'gradient', 'prediction'),
                        'Inconsistent nonfinite record: ' + j['id'])
        recs[j['id']] = r
    preds = {}
    for j in jobs:
        r, median = recs[j['id']], None
        if j['kind'] != 'gate' and r['status'] == 'passed':
            with np.load(run / 'jobs' / j['id'] / 'predictions.npz', allow_pickle=False) as z:
                require(set(z.files) == {'median'}, 'Unexpected prediction fields: ' + j['id'])
                median = z['median'].copy()
            require(median.dtype == np.float32 and median.shape == (3, 64, X.H_LEN) and np.isfinite(median).all()
                    and X.array_hash(median) == r['predictions']['median_array_hash'], 'Saved native predictions malformed: ' + j['id'])
        preds[j['id']] = median
    return jobs, recs, preds


def driver_of(rec):
    probe = rec.get('cuda_device_probe') or {}
    if probe.get('driver_versions'):
        return ','.join(probe['driver_versions'])
    smi = (rec.get('environment') or {}).get('nvidia_smi') or ''
    return smi.split(',')[0].strip() if smi else None


def engineering(session, jobs, recs, preds, verification):
    out = dict(session=session, run_id=verification['run_id'], archive_sha256=verification['archive_sha256'],
               bundle_zip_sha256=verification['bundle_zip_sha256'], chronos2_gate=verification['chronos2_gate'],
               jobs=len(jobs), passed=sum(r['status'] == 'passed' for r in recs.values()),
               nonfinite=[dict(job=k, **r['nonfinite']) for k, r in recs.items() if r['status'] == 'nonfinite'],
               gpus=sorted({r['environment']['gpu'] for r in recs.values()}),
               drivers=sorted({driver_of(r) for r in recs.values()} - {None}),
               first_job_started_utc=min(r['started_utc'] for r in recs.values()),
               last_job_finished_utc=max(r['finished_utc'] for r in recs.values()),
               elapsed_seconds=math.fsum(r['elapsed_seconds'] for r in recs.values()),
               peak_cuda_allocated_bytes_max=max((r.get('peak_cuda_allocated_bytes') or 0) for r in recs.values()))
    states = sorted({r['initial_state_sha256'] for r in recs.values() if r['job']['kind'] != 'gate'})
    require(len(states) == 1, session + ': jobs started from different initial states')
    out['initial_state_sha256'] = states[0]
    out['gates'] = {j['id']: dict(passed=recs[j['id']]['gate_passed'], rule=recs[j['id']].get('gate_rule'),
                                  equivalence_max_rel=recs[j['id']]['selftest'].get('equivalence', {}).get('max_rel'))
                    for j in jobs if j['kind'] == 'gate'}
    repeats = []
    for j in jobs:
        if 'repeat_of' not in j:
            continue
        a, b = recs[j['id']], recs[j['repeat_of']]
        rep = dict(job=j['id'], original=j['repeat_of'], statuses=[b['status'], a['status']])
        if preds[j['id']] is not None and preds[j['repeat_of']] is not None:
            diff = np.abs(preds[j['id']].astype(np.float64) - preds[j['repeat_of']].astype(np.float64))
            rep.update(bitwise_identical_predictions=bool(np.array_equal(preds[j['id']], preds[j['repeat_of']])),
                       max_abs_prediction_difference=float(diff.max()),
                       final_state_equal=a.get('final_state_sha256') == b.get('final_state_sha256'))
        repeats.append(rep)
    out['repeats'] = repeats
    return out


# ---------------------------------------------------------------- losses and per-world records

def losses_of(median, wi):
    a = B1S.native_losses(median, wi['targets'], wi['scale7'])
    b = B1S.native_losses(median, wi['targets'], wi['scale1'])
    return dict(scaled_mae=a['scaled_mae'], mae=a['mae'], scaled_mae_lag1=b['scaled_mae'])


def world_models(family, world, preds):
    """Native medians of one world's models (F, the eight policies, the bridge models); None where the job is nonfinite."""
    out = {'F': preds[f'F_{family}_{world}']}
    for pol in M.world_policies(world):
        out[pol] = preds[f'train_{family}_{world}_{pol}']
    return out


def scopes_of(policy, w):
    main = S.BRIDGE.get(policy, policy)
    return ('overall',) + tuple(f'stratum_{k}' for k in S.scope_strata(main, w))


def world_records(family, world, wi, L):
    rows = []
    for metric in METRICS:
        for pol in TREATED + (BRIDGE if world in M.BRIDGE_WORLDS else ()):
            control = 'C_py' if pol in BRIDGE else 'C'
            needed = ('F', pol, control)
            missing = [m for m in needed if m not in L]
            for scope in scopes_of(pol, wi['w']):
                base = dict(family=family, world=world, batch=wi['batch'], metric=metric)
                if missing:
                    rows.append(dict(base, policy=pol, control=control, scope=scope, defined=False, missing_models=missing))
                    continue
                rec = S.record({m: L[m][metric] for m in needed}, pol, control, wi['masks'][pol], wi['w'], scope)
                sib_far = None if rec['sigma_sib'] is None or rec['sigma_far'] is None else rec['sigma_sib'] - rec['sigma_far']
                rows.append(dict(base, defined=True, sib_minus_far=sib_far, **rec))
    return rows


def block1_analysis(world_list, W, L, primary_key='scaled_mae'):
    """The Block-1 preregistered analysis of this family (frozen Block-1 scorer) on the worlds where F and the five
    Block-1 policies are all finite. primary_key 'scaled_mae_lag1' runs the lag-1 sensitivity: the frozen scorer's
    'scaled_mae' slot then holds the lag-1 scaled MAE (relabelled in the returned rows)."""
    used = [w for w in world_list if all(m in L[w] for m in B1S.MODELS)]
    records, pairs = [], []
    for w in used:
        r, p = B1S.world_records(int(w.split('_')[1]),
                                 {'scaled_mae': {k: L[w][k][primary_key] for k in B1S.MODELS}, 'mae': {k: L[w][k]['mae'] for k in B1S.MODELS}},
                                 {k: W[w]['masks'][k] for k in B1S.POLICIES}, W[w]['strata'])
        records += r
        pairs += p
    summary = B1S.summarize(records, pairs) if used else None
    if primary_key != 'scaled_mae':
        for row in records + pairs:
            if row['metric'] == 'scaled_mae':
                row['metric'] = primary_key
        records = [r for r in records if r['metric'] == primary_key]   # the raw-MAE rows duplicate the primary run
        pairs = [r for r in pairs if r['metric'] == primary_key]
        if summary is not None:
            for k in ('estimands', 'lambdas', 'saturation', 'captured_shares'):
                summary[k] = {primary_key: summary[k]['scaled_mae']}
            summary['primary_metric'] = primary_key
            summary['identity_checks_note'] = 'identity_checks span the lag-1 and the raw-MAE runs'
    return dict(worlds_used=used, worlds_excluded=[w for w in world_list if w not in used], summary=summary,
                scaled_mae_slot_holds=primary_key), records, pairs


# ---------------------------------------------------------------- pooling and bootstrap

def bootstrap_index():
    """Plan bootstrap: draws_old then draws_new from one generator; positions refer to WORLDS (old 0..7, new 8..15)."""
    rng = np.random.default_rng(np.random.SeedSequence(list(BOOT_KEY)))
    old = rng.integers(0, 8, size=(DRAWS, 8))
    new = rng.integers(0, 8, size=(DRAWS, 8)) + 8
    return dict(block1=old, batch2=new, all16=np.concatenate([old, new], axis=1))


def batch_positions(batch_set):
    return dict(block1=list(range(8)), batch2=list(range(8, 16)), all16=list(range(16)))[batch_set]


def pooled_draws(sums, counts, index):
    """sums: (16, K, Q), counts: (16, K); index: (B, m) positions. Per column k: the sum over the selected worlds (with
    multiplicity) divided by their count; columns weighted equally. NaN where a column has no world (B, Q)."""
    s = sums[index].sum(axis=1)
    c = counts[index].sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = s / np.where(c > 0, c, 1)[..., None]
    m[c == 0] = np.nan
    return m.mean(axis=1)


def pooled_point(sums, counts, positions):
    """Point estimate with fsum arithmetic (each world once); None where a column has no world."""
    K, Q = sums.shape[1], sums.shape[2]
    out = []
    for q in range(Q):
        cols = []
        for k in range(K):
            sel = [i for i in positions if counts[i, k] > 0]
            if not sel:
                cols = None
                break
            cols.append(math.fsum(float(sums[i, k, q]) for i in sel) / math.fsum(float(counts[i, k]) for i in sel))
        out.append(None if cols is None else math.fsum(cols) / K)
    return out


def summarize_draws(point, values):
    """Interval from the defined draws (numpy.quantile, linear) and the number of dropped draws."""
    ok = np.isfinite(values)
    interval = [float(x) for x in np.quantile(values[ok], [0.025, 0.975])] if ok.any() else None
    return dict(point=num(point), interval=interval, draws_dropped=int((~ok).sum()))


def ratio_values(numer, denom):
    with np.errstate(invalid='ignore', divide='ignore'):
        out = numer / denom
    out[~np.isfinite(numer) | ~np.isfinite(denom) | (denom == 0)] = np.nan
    return out


def ratio_point(numer, denom):
    return None if numer is None or denom is None or denom == 0 else numer / denom


def group_arrays(rows_by_key, group, scope, metric, quantities):
    """Per-world sums (16, K, Q), counts (16, K) and absolute sums (16, K, Q) of one policy group's records. Non-T
    policies have one column; T pooled overall has four columns (one per stratum, from its per-stratum records);
    half_pooled sums the records of Z, Z_complement and R. An undefined record (nonfinite job) contributes nothing and
    is listed (half_pooled: as world:policy)."""
    pols = HALF if group == 'half_pooled' else (group,)
    K = 4 if (group == 'T' and scope == 'overall') else 1
    sums = np.zeros((16, K, len(quantities))); abs_sums = np.zeros_like(sums); counts = np.zeros((16, K))
    excluded = set()
    for i, world in enumerate(WORLDS):
        for pol in pols:
            if group == 'T' and scope == 'overall':
                keys = [(world, metric, pol, f'stratum_{k}', k) for k in TP.t_strata(i % 8)]   # local index of the world
            else:
                keys = [(world, metric, pol, scope, 0)]
            for world_, metric_, pol_, scope_, col in keys:
                rec = rows_by_key.get((world_, metric_, pol_, scope_))
                if rec is None:
                    continue           # stratum outside the policy's scope in this world
                if not rec['defined']:
                    excluded.add(world if group != 'half_pooled' else f'{world}:{pol}')
                    continue
                vals = [rec[q] for q in quantities]
                require(all(v is not None for v in vals), f'Undefined quantity in a defined record: {world} {pol} {scope}')
                sums[i, col] += vals
                abs_sums[i, col] += np.abs(vals)
                counts[i, col] += 1
    return sums, counts, abs_sums, sorted(excluded)


def pooled_group(rows_by_key, group, scope, metric, index):
    """Pooled means and ratios of one group for every batch set, with bootstrap intervals; also returns the per-draw
    mean and ratio arrays of each batch set (contrasts, DRAWS.npz)."""
    quantities = [q for q in MEANS if not (group in HALF + ('half_pooled',) and q in ('sigma_far', 'sib_minus_far'))]
    ratios = {k: v for k, v in RATIOS.items() if v[0] in quantities}
    sums, counts, abs_sums, excluded = group_arrays(rows_by_key, group, scope, metric, quantities)
    out, draws_out = {}, {}
    for bs in BATCH_SETS:
        pos = batch_positions(bs)
        point = dict(zip(quantities, pooled_point(sums, counts, pos)))
        ident = pooled_draws(sums, counts, np.array([pos]))[0]
        n = float(counts[pos].sum())
        for qi, q in enumerate(quantities):   # vectorized identity draw equals the fsum point estimate
            if point[q] is None:
                require(not np.isfinite(ident[qi]), 'Pooling arithmetic differs')
            else:
                scale = max(1.0, float(abs_sums[pos, :, qi].sum()) / max(n, 1.0))   # mean absolute summand
                require(abs(ident[qi] - point[q]) <= CHECK_TOL * scale, 'Pooling arithmetic differs')
        draws = pooled_draws(sums, counts, index[bs])
        res = {q: summarize_draws(point[q], draws[:, qi]) for qi, q in enumerate(quantities)}
        kept = {q: draws[:, qi] for qi, q in enumerate(quantities)}
        for name, (a, b) in ratios.items():
            ia, ib = quantities.index(a), quantities.index(b)
            values = ratio_values(draws[:, ia], draws[:, ib])
            res[name] = summarize_draws(ratio_point(point[a], point[b]), values)
            kept[name] = values
        ex = [e for e in excluded if WORLDS.index(e.split(':')[0]) in pos]
        out[bs] = dict(n_worlds=len(pos), records_excluded_nonfinite=ex, quantities=res)
        draws_out[bs] = kept
    return out, (sums, counts, quantities), draws_out


def contrasts(pooled_metric, draws_metric):
    """Plan saturation_contrasts: differences of pooled ratios between groups (or near minus far within a group); each
    draw uses the same bootstrap draw for both terms."""
    out = {}
    for bs in BATCH_SETS:
        out[bs] = {}
        for name, (qa, ga), (qb, gb) in CONTRASTS:
            pa = pooled_metric[ga]['overall'][bs]['quantities'].get(qa)
            pb = pooled_metric[gb]['overall'][bs]['quantities'].get(qb)
            if pa is None or pb is None:
                continue
            point = None if pa['point'] is None or pb['point'] is None else pa['point'] - pb['point']
            out[bs][name] = summarize_draws(point, draws_metric[ga][bs][qa] - draws_metric[gb][bs][qb])
    return out


def t_unexposed_quantity(L, W, metric, index, tau_arrays):
    """Plan T_policy.unexposed_strata_quantity: per world the mean change (T minus C, pre period) of all units in each of
    its two unexposed strata; per stratum averaged over the worlds where it is unexposed; strata weighted equally;
    reported with its ratio to the pooled tau(T) and the worlds left out."""
    sums = np.zeros((16, 4, 1)); counts = np.zeros((16, 4))
    excluded = []
    for i, world in enumerate(WORLDS):
        if 'T' not in L[world] or 'C' not in L[world]:
            excluded.append(world)
            continue
        delta = L[world]['T'][metric][0] - L[world]['C'][metric][0]
        for k in range(4):
            if k not in TP.t_strata(W[world]['w']):
                sums[i, k, 0] = fmean(delta[16 * k:16 * k + 16]); counts[i, k] = 1
    tsums, tcounts, tq = tau_arrays
    it = tq.index('tau')
    out = {}
    for bs in BATCH_SETS:
        pos = batch_positions(bs)
        u_point = pooled_point(sums, counts, pos)[0]
        t_point = pooled_point(tsums[:, :, [it]], tcounts, pos)[0]
        u_draws = pooled_draws(sums, counts, index[bs])[:, 0]
        t_draws = pooled_draws(tsums[:, :, [it]], tcounts, index[bs])[:, 0]
        out[bs] = dict(worlds_excluded_nonfinite=[w for w in excluded if WORLDS.index(w) in pos],
                       mean_change_unexposed_strata=summarize_draws(u_point, u_draws),
                       ratio_to_tau_T=summarize_draws(ratio_point(u_point, t_point), ratio_values(u_draws, t_draws)))
    return out


# ---------------------------------------------------------------- unit-level bins and the exposure-mapping covariate

def far_covariates(W, policy):
    """Per world: (unit, covariate) of the far units in the policy's scope; covariate = largest signed first-difference
    correlation (plan measure) with any exposed non-sibling unit of the same world. Inputs only (no outcomes)."""
    out = {}
    twin = np.arange(64) ^ 1
    for world, wi in W.items():
        z = wi['masks'][policy]
        scope = np.isin(wi['strata'], S.scope_strata(policy, wi['w']))
        exposed = np.flatnonzero(z == 1)
        out[world] = [(int(u), max(float(wi['corr'][u, j]) for j in exposed if j != twin[u]))
                      for u in np.flatnonzero(scope) if z[u] == 0 and z[twin[u]] == 0]
    return out


def tertile_edges(cov, positions):
    values = [r for i in positions for _, r in cov[WORLDS[i]]]
    return [float(x) for x in np.quantile(values, [1 / 3, 2 / 3])] if values else None


def unit_sums(L, W, policy, metric, cov, cov_edges):
    """Per world: sums and counts over units by similarity bin and group (exposed, sibling, far); far units by covariate
    bin (fixed bins and tertiles); and the moments for the far-unit slope on the covariate. T uses its two exposed strata."""
    sim = np.zeros((16, 3, 3)); simc = np.zeros((16, 3, 3))
    fixed = np.zeros((16, 3)); fixedc = np.zeros((16, 3)); terc = np.zeros((16, 3)); ters = np.zeros((16, 3))
    mom = np.zeros((16, 5))   # n, sum r, sum d, sum r^2, sum r*d
    excluded = []
    twin = np.arange(64) ^ 1
    for i, world in enumerate(WORLDS):
        wi = W[world]
        if not all(m in L[world] for m in ('C', policy)):
            excluded.append(world)
            continue
        delta = L[world][policy][metric][0] - L[world]['C'][metric][0]
        z = wi['masks'][policy]
        scope = np.isin(wi['strata'], S.scope_strata(policy, wi['w']))
        for u in np.flatnonzero(scope):
            b = bin_index(wi['sim_bin'][u // 2])
            g = 0 if z[u] == 1 else (1 if z[twin[u]] == 1 else 2)
            sim[i, b, g] += delta[u]; simc[i, b, g] += 1
        for u, r in cov[world]:
            d = float(delta[u])
            fb = bin_index(r)
            fixed[i, fb] += d; fixedc[i, fb] += 1
            tb = bin_index(r, cov_edges)
            ters[i, tb] += d; terc[i, tb] += 1
            mom[i] += (1.0, r, d, r * r, r * d)
    return dict(sim=sim, simc=simc, fixed=fixed, fixedc=fixedc, ters=ters, terc=terc, mom=mom), excluded


def unit_means(s, c, index):
    """Unit-level means over the selected worlds (index: positions (m,) or draws (B, m)); NaN where the count is 0."""
    if index.ndim == 1:
        ss, cc = s[index].sum(axis=0), c[index].sum(axis=0)
    else:
        ss, cc = s[index].sum(axis=1), c[index].sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = ss / np.where(cc > 0, cc, 1)
    m[cc == 0] = np.nan
    return m, cc


def within_moments(mom):
    """Per world: centred cross-product and centred square of (covariate, far-unit change) from the summed moments."""
    n, sr, sd, srr, srd = (mom[:, k] for k in range(5))
    safe = np.where(n > 0, n, 1)
    return np.stack([np.where(n > 0, srd - sr * sd / safe, 0.0), np.where(n > 0, srr - sr * sr / safe, 0.0)], axis=1)


def within_slope(wm):
    """Within-world least-squares slope: sum of the worlds' centred cross-products over the sum of their centred squares
    (worlds with multiplicity); NaN when the denominator is not positive."""
    sxy, sxx = wm[..., 0], wm[..., 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        out = sxy / sxx
    return np.where(sxx > 0, out, np.nan)


def bins_report(L, W, policy, metric, index, tau_arrays):
    """Plan similarity_bins and exposure_mapping_covariate for one policy and metric, every batch set."""
    cov = far_covariates(W, policy)
    tsums, tcounts, tq = tau_arrays
    it = tq.index('tau')
    out = {}
    for bs in BATCH_SETS:
        pos = np.array(batch_positions(bs))
        edges = tertile_edges(cov, pos) if policy not in HALF else None
        u, excluded = unit_sums(L, W, policy, metric, cov, edges or (0.3, 0.6))
        di = index[bs]
        pm, pc = unit_means(u['sim'], u['simc'], pos)
        dm, _ = unit_means(u['sim'], u['simc'], di)
        t_point = pooled_point(tsums[:, :, [it]], tcounts, list(pos))[0]
        t_draws = pooled_draws(tsums[:, :, [it]], tcounts, di)[:, 0]
        rows = {}
        for b, label in enumerate(BINS):
            tau_b, sib_b, far_b = (num(pm[b, g]) for g in range(3))
            row = dict(n_exposed=int(pc[b, 0]), n_sib=int(pc[b, 1]), n_far=int(pc[b, 2]),
                       tau=summarize_draws(tau_b, dm[:, b, 0]), sigma_sib=summarize_draws(sib_b, dm[:, b, 1]),
                       lambda_sib=summarize_draws(ratio_point(sib_b, tau_b), ratio_values(dm[:, b, 1], dm[:, b, 0])))
            if policy not in HALF:
                row['sigma_far'] = summarize_draws(far_b, dm[:, b, 2])
                row['lambda_far'] = summarize_draws(ratio_point(far_b, tau_b), ratio_values(dm[:, b, 2], dm[:, b, 0]))
                row['sib_minus_far'] = summarize_draws(None if sib_b is None or far_b is None else sib_b - far_b, dm[:, b, 1] - dm[:, b, 2])
            rows[label] = row
        res = dict(worlds_excluded_nonfinite=[w for w in excluded if WORLDS.index(w) in pos], bins=rows)
        if policy not in HALF:
            covr = {}
            for kind, s_key, c_key, labels in (('fixed_bins', 'fixed', 'fixedc', BINS), ('tertiles', 'ters', 'terc', TERTILES)):
                pmean, pcount = unit_means(u[s_key], u[c_key], pos)
                dmean, _ = unit_means(u[s_key], u[c_key], di)
                covr[kind] = {lab: dict(n_far=int(pcount[b]), sigma_far=summarize_draws(num(pmean[b]), dmean[:, b]),
                                        sigma_far_over_pooled_tau=summarize_draws(ratio_point(num(pmean[b]), t_point),
                                                                                  ratio_values(dmean[:, b], t_draws)))
                              for b, lab in enumerate(labels)}
            covr['tertile_edges'] = edges
            wm = within_moments(u['mom'])
            sp = within_slope(wm[pos].sum(axis=0))
            sd = within_slope(wm[di].sum(axis=1))
            covr['within_world_slope'] = dict(far_change_per_unit_covariate=summarize_draws(num(sp), sd),
                                 over_pooled_tau=summarize_draws(ratio_point(num(sp), t_point), ratio_values(sd, t_draws)))
            res['exposure_mapping_covariate'] = covr
        out[bs] = res
    return out


# ---------------------------------------------------------------- bridge, cross-session, diagnostics

def control_bridge(rows_by_key):
    out = {}
    spec = dict(Z=('Z_py', ('tau', 'sigma_sib', 'DE', 'sigma_T_near', 'sigma_T_far')),
                Q=('Q_py', ('tau', 'sigma_sib', 'sigma_far', 'sib_minus_far', 'DE', 'sigma_T_near', 'sigma_T_far')))
    for metric in METRICS:
        out[metric] = {}
        for main, (bridge, qs) in spec.items():
            per_world = {}
            for world in M.BRIDGE_WORLDS:
                a, b = rows_by_key[(world, metric, main, 'overall')], rows_by_key[(world, metric, bridge, 'overall')]
                if not (a['defined'] and b['defined']):
                    per_world[world] = None
                    continue
                per_world[world] = {q: dict(same_date=a[q], previous_year=b[q], difference=a[q] - b[q]) for q in qs}
            defined = [v for v in per_world.values() if v is not None]
            mean = {q: dict(same_date=fmean([v[q]['same_date'] for v in defined]), previous_year=fmean([v[q]['previous_year'] for v in defined]),
                            difference=fmean([v[q]['difference'] for v in defined])) for q in qs} if defined else None
            out[metric][f'{main}_vs_{bridge}'] = dict(per_world=per_world, mean_over_worlds=mean, n_worlds=len(defined))
    return out


def cross_session(family, W, preds, block1_scores, block1_runs):
    """Chronos-2: TPAMI-session predictions of F, C, Z, Z_complement, R, L on world_01..08 against Block 1."""
    if family != 'chronos2':
        return None
    require(block1_scores is not None and block1_runs is not None, 'Chronos-2 needs the Block-1 scores and run copies')
    require(X.file_sha(block1_scores) == BLOCK1_SCORES_SHA, 'Block-1 score file differs from its pin')
    scores = json.loads(Path(block1_scores).read_text())
    require(scores['scorer_sha256'] == X.file_sha(ROOT / 'scripts/real_exposure_scoring_v01.py'), 'Block-1 scorer changed since Block 1')
    out = {}
    for world in M.OLD:
        item = scores['inputs'][world]
        wi = W[world]
        mine = world_models(family, world, preds)
        theirs, comp = {}, {}
        for model in B1S.MODELS:
            path = Path(block1_runs) / item['run_id'] / 'scientific' / world / 'evaluation' / model / 'predictions.npz'
            rec = item['predictions'][model]
            require(path.stat().st_size == rec['bytes'] and X.file_sha(path) == rec['sha256'], 'Block-1 prediction differs from its record: ' + str(path))
            with np.load(path, allow_pickle=False) as z:
                require(set(z.files) == {'median'}, 'Unexpected Block-1 prediction fields')
                theirs[model] = z['median'].copy()
            a, b = mine[model].astype(np.float64), theirs[model].astype(np.float64)
            comp[model] = {per: dict(max_abs_difference=float(np.abs(a[t] - b[t]).max()), rms_difference=float(np.sqrt(np.mean((a[t] - b[t]) ** 2))))
                           for t, per in enumerate(X.PERIODS)}
            comp[model]['bitwise_identical'] = bool(np.array_equal(mine[model], theirs[model]))
        La = {m: losses_of(mine[m], wi) for m in B1S.MODELS}
        Lb = {m: losses_of(theirs[m], wi) for m in B1S.MODELS}
        est = {}
        for metric in METRICS:
            est[metric] = {}
            for pol in B1S.TREATED:
                ra = S.record({k: La[k][metric] for k in ('F', pol, 'C')}, pol, 'C', wi['masks'][pol], wi['w'])
                rb = S.record({k: Lb[k][metric] for k in ('F', pol, 'C')}, pol, 'C', wi['masks'][pol], wi['w'])
                est[metric][pol] = {q: dict(tpami=ra[q], block1=rb[q], difference=ra[q] - rb[q]) for q in ('tau', 'sigma_X', 'DE', 'I')}
        out[world] = dict(block1_run_id=item['run_id'], predictions=comp, estimands=est)
    return out


def diagnostics(W):
    probe = {}
    for world, wi in W.items():
        targets = diff_log_unit_vectors(wi['ev']['pre_target'])
        row = {}
        for pol in ('C', 'C_py') if world in M.BRIDGE_WORLDS else ('C',):
            frag, _ = M.load_policy(world, dict(files=wi['files']), pol)
            labels = diff_log_unit_vectors(frag[192:256, X.C_LEN:])
            c = np.abs(labels @ targets.T)
            i, j = np.unravel_index(int(np.argmax(c)), c.shape)
            row[pol] = dict(max_abs_first_difference_log1p_correlation=float(c[i, j]), probe_slot=int(i), evaluation_unit=int(j))
        probe[world] = row
    measures = {world: [dict(pair_id=p, stratum=int(wi['strata'][2 * p]), log1p_correlation=wi['sim_log'][p],
                             first_difference_measure=wi['sim_bin'][p], bin=BINS[bin_index(wi['sim_bin'][p])]) for p in range(32)]
                for world, wi in W.items()}
    strata = {}
    for bs in BATCH_SETS:
        ws = [WORLDS[i] for i in batch_positions(bs)]
        strata[bs] = {}
        for k in range(4):
            a = [m['log1p_correlation'] for w in ws for m in measures[w] if m['stratum'] == k]
            b = [m['first_difference_measure'] for w in ws for m in measures[w] if m['stratum'] == k]
            strata[bs][f'stratum_{k}'] = dict(pairs=len(a), log1p_correlation=dict(min=min(a), mean=fmean(a), max=max(a)),
                                              first_difference_measure=dict(min=min(b), mean=fmean(b), max=max(b)),
                                              bin_counts={BINS[i]: sum(bin_index(x) == i for x in b) for i in range(3)})
    return dict(reserve_probe_correlation=probe, similarity_measures=measures, strata_by_measure=strata)


ANALYSIS_MAP = {
    'block1_preregistered_items_per_family': dict(output='block1_analysis; lag-1: block1_analysis_lag1', batch_sets='each (all16 secondary)'),
    'sigma_sib_sigma_far_lambda_sib_lambda_far': dict(output='pooled.<metric>.<group>.<scope>.<batch_set>.quantities', confirmatory='batch2'),
    'composition_identity': dict(output='composition_identity; per record composition_identity_residual in RECORDS.csv', confirmatory='batch2'),
    'saturation_dependence': dict(output='pooled (groups by global saturation) and saturation_contrasts', confirmatory='batch2'),
    'T_scoring_and_unexposed_strata': dict(output='pooled.<metric>.T and T_unexposed_strata', confirmatory='batch2'),
    'cross_domain_primary': dict(output='pooled sib_minus_far and sib_minus_far_over_tau (Q, L, S, T); tau per group over all16, per-draw values in DRAWS.npz',
                                 batch_set_for_tau_ratio='all16'),
    'recovery_fractions': dict(output='pooled recovery_G, recovery_T_near, recovery_T_far, recovery_Theta_near, recovery_Theta_far', batch_sets='each'),
    'similarity_bins_and_covariate': dict(output='bins (exposure_mapping_covariate inside each policy)', batch_sets='each'),
    'control_bridge': dict(output='control_bridge', worlds='world_09..12'),
    'cross_session_reproduction': dict(output='cross_session_reproduction', family='chronos2'),
    'lag1_sensitivity': dict(output="metric 'scaled_mae_lag1' in every table; block1_analysis_lag1"),
    'diagnostics': dict(output='diagnostics'),
}


# ---------------------------------------------------------------- main analysis

def analyze(family, old_verification, new_verification, block1_scores=None, block1_runs=None):
    plan, freeze = verify_frozen()
    freeze_utc = utc(freeze['created_utc'])
    d = M.design()
    require(family in X.FAMILIES and isinstance(d['learning_rates'][family], float), 'Family without a frozen learning rate')
    W = {w: world_inputs(w, d) for w in WORLDS}
    sessions, preds = {}, {}
    for session, ver in ((f'{family}_old', old_verification), (f'{family}_new', new_verification)):
        run, vrec = session_run(session, ver, freeze)
        jobs, recs, pr = verify_session(session, run, d, W, freeze_utc, utc(vrec['jobs_completed_utc']))
        sessions[session] = engineering(session, jobs, recs, pr, vrec)
        sessions[session]['verification_record'] = dict(path=rel(ver), sha256=X.file_sha(ver))
        preds.update(pr)
    require(len({e['initial_state_sha256'] for e in sessions.values()}) == 1, 'The two sessions started from different initial states')
    L = {}
    for world in WORLDS:
        L[world] = {m: losses_of(p, W[world]) for m, p in world_models(family, world, preds).items() if p is not None}
    rows = [r for world in WORLDS for r in world_records(family, world, W[world], L[world])]
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows), 'Duplicate record key')
    index = bootstrap_index()
    pooled, t_extra, bins, contrast, keep = {}, {}, {}, {}, {}
    for metric in METRICS:
        pooled[metric], bins[metric], draws_metric = {}, {}, {}
        for group in GROUPS:
            pooled[metric][group] = {}
            for scope in SCOPES:
                res, arrays, dr = pooled_group(by_key, group, scope, metric, index)
                pooled[metric][group][scope] = res
                if scope == 'overall':
                    draws_metric[group] = dr
                    for bs in ('all16', 'batch2'):
                        keep[f'{metric}__{group}__{bs}__tau'] = dr[bs]['tau']
                        if metric == PRIMARY:
                            for q in KEPT_PRIMARY:
                                if q in dr[bs]:
                                    keep[f'{metric}__{group}__{bs}__{q}'] = dr[bs][q]
                    if group == 'T':
                        t_extra[metric] = t_unexposed_quantity(L, W, metric, index, arrays)
                    if group in TREATED:
                        bins[metric][group] = bins_report(L, W, group, metric, index, arrays)
        contrast[metric] = contrasts(pooled[metric], draws_metric)
    block1, b1_rows = {}, {}
    for label, key in (('block1_analysis', 'scaled_mae'), ('block1_analysis_lag1', 'scaled_mae_lag1')):
        block1[label] = {}
        for bs in BATCH_SETS:
            res, r, p = block1_analysis([WORLDS[i] for i in batch_positions(bs)], W, L, key)
            block1[label][bs] = res
            if bs == 'all16':
                b1_rows[label] = (r, p)
    defined = [r for r in rows if r['defined']]
    comp = {bs: max_or_none(r['composition_identity_residual'] for r in defined if WORLDS.index(r['world']) in batch_positions(bs))
            for bs in BATCH_SETS}
    result = dict(
        status='passed_tpami_main_wiki_descriptive_analysis', family=family, created_utc=now(),
        plan_sha256=PLAN_SHA, scorer_sha256=SCORER_SHA, analysis_script_sha256=X.file_sha(Path(__file__)),
        freeze_record=dict(path=rel(FREEZE_RECORD), sha256=X.file_sha(FREEZE_RECORD), created_utc=freeze['created_utc']),
        freeze_before_first_job=all(utc(e['first_job_started_utc']) > freeze_utc for e in sessions.values()),
        design_sha256=M.DESIGN_SHA, learning_rate=d['learning_rates'][family],
        sources={k: X.file_sha(ROOT / k) for k in SOURCES}, input_manifests=d['input_manifests'],
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        stratum_upper_bounds=dict(block1=M.verified_manifest(M.B1, d['input_manifests']['block1'])['similarity_stratum_upper_bounds'],
                                  batch2=M.verified_manifest(M.B2, d['input_manifests']['batch2'])['similarity_stratum_upper_bounds']),
        metrics=dict(primary='scaled_mae (frozen lag-7 scale)', secondary='mae', sensitivity='scaled_mae_lag1 (mean absolute first difference over pre_context)'),
        batch_sets=dict(batch2=list(M.NEW), block1=list(M.OLD), all16=list(WORLDS)), analysis_map=ANALYSIS_MAP,
        bootstrap=dict(seed_sequence=list(BOOT_KEY), draws=DRAWS, interval='numpy.quantile [0.025, 0.975], linear'),
        saturation=SATURATION, engineering=sessions,
        record_count=len(rows), defined_record_count=len(defined),
        max_identity_residual=max_or_none(r['max_identity_residual'] for r in defined),
        composition_identity=dict(max_residual_by_batch_set=comp, tolerance=S.RELATIVE_TOLERANCE),
        pooled=pooled, saturation_contrasts=contrast, T_unexposed_strata=t_extra, bins=bins, **block1,
        control_bridge=control_bridge(by_key), cross_session_reproduction=cross_session(family, W, preds, block1_scores, block1_runs),
        diagnostics=diagnostics(W), p_values=None,
        interpretation=d['interpretation'])
    return result, rows, b1_rows, keep


def csv_text(rows):
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
    wr.writeheader()
    for r in rows:
        wr.writerow({k: ('' if r.get(k) is None else (json.dumps(r[k]) if isinstance(r.get(k), (list, dict)) else r[k])) for k in fields})
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', required=True, choices=X.FAMILIES)
    ap.add_argument('--old-verification', type=Path, required=True)
    ap.add_argument('--new-verification', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--block1-scores', type=Path)
    ap.add_argument('--block1-runs', type=Path)
    a = ap.parse_args(argv)
    require(not a.out_dir.exists(), 'The analysis runs once; output folder exists')
    result, rows, b1, keep = analyze(a.family, a.old_verification, a.new_verification, a.block1_scores, a.block1_runs)
    buf = io.BytesIO()
    np.savez(buf, **dict(sorted(keep.items())))
    draws_bytes = buf.getvalue()
    result['draws_file'] = dict(path='DRAWS.npz', sha256=hashlib.sha256(draws_bytes).hexdigest(),
                                keys=('<metric>__<group>__<batch_set>__<quantity>: per-draw pooled values (overall scope, batch sets all16 and '
                                      'batch2): tau for every metric; lambda_sib, lambda_far and the recovery fractions for scaled_mae'))
    a.out_dir.mkdir(parents=True)
    (a.out_dir / 'DRAWS.npz').write_bytes(draws_bytes)
    (a.out_dir / 'RESULT.json').write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    (a.out_dir / 'RECORDS.csv').write_text(csv_text(rows))
    for label, suffix in (('block1_analysis', ''), ('block1_analysis_lag1', '_LAG1')):
        r, p = b1[label]
        (a.out_dir / f'BLOCK1_RECORDS{suffix}.csv').write_text(csv_text(r))
        (a.out_dir / f'BLOCK1_PAIRS{suffix}.csv').write_text(csv_text(p))
    print(json.dumps(dict(family=a.family, records=result['record_count'], out=str(a.out_dir))))


if __name__ == '__main__':
    main()
