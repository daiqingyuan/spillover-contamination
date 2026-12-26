"""Analysis of the same-date control in every station world (E2; design protocol/station_same_date_design_v01.json, analysis).

One family of one station domain per call. The registered domain sessions of the family are read and checked by the functions
of the registered analysis (scripts/analyze_tpami_domain_v01.py, used unchanged: world inputs, session checks, losses, the
per-world records of the frozen scorer, pooling, world bootstrap, spatial bootstrap, distance bins). They give the base
forecasts F and the previous-year policies of every world and the same-date policies of the bridge worlds. The session of this
study gives C_sd, Z_sd and Q_sd of the new worlds; its job records are checked against the frozen job list, the frozen inputs
and the saved forecasts (new_session).
World sets (design analysis.world_sets): primary (every world with the same-date control), new_worlds, sensitivity (primary
without the new worlds with more than 16 replaced slots). Per set and loss: the quantities of Q_sd and Z_sd against C_sd and of
Q and Z against C, each policy alone, and their paired differences on the worlds where the records of both controls are defined
for the family, from the same resampled worlds. World draws: the registered draw matrix when the set is the registered set of
worlds of the domain, otherwise SeedSequence([master_seed, 60, s]); world x cluster draws: the registered generator or
SeedSequence([master_seed, 61, s]) (s: 0 primary, 1 new_worlds, 2 sensitivity; 9 for the dry run on the bridge worlds).
For the primary loss also the intervals under the world x cluster bootstrap, far spillover by the registered distance bins,
and the readings of the design (near spillover present, far spillover lower), not read where a tau they divide by has an
interval that includes 0. Recorded without a gate: how the reproduction job, the base forecasts and the repeat of the session
compare with their reference forecasts (identical, or the largest relative difference).
The previous-year side of the primary set, when it is the registered set, must give the registered pooled values of Q.
Usage: python3 scripts/analyze_station_same_date_v01.py --domain DOMAIN --family FAMILY       (after both freezes and the session)
       python3 scripts/analyze_station_same_date_v01.py --dry-run                              (bridge worlds only; not a result)
       python3 scripts/analyze_station_same_date_v01.py --summary DOMAIN                       (the domain statement over the families)
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, csv, io, json, platform, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_domain_v01 as DA
import run_station_same_date_v01 as R
import verify_station_same_date_session_v01 as V

A, M, X, S = DA.A, DA.M, DA.X, DA.S
PRIMARY, DRAWS = DA.PRIMARY, DA.DRAWS
SELF = 'scripts/analyze_station_same_date_v01.py'
VERIFIER = 'scripts/verify_station_same_date_session_v01.py'
FREEZE1 = ROOT / 'protocol/station_same_date_freeze_record_v01.json'
FREEZE2 = ROOT / 'protocol/station_same_date_analysis_freeze_record_v01.json'
REGISTRATION = ROOT / 'protocol/station_same_date_registration_record_v01.json'
OUT, DRY = V.EVIDENCE / 'analysis', V.EVIDENCE / 'dry_run'
STATUS, DRY_STATUS = 'passed_station_same_date_analysis', 'dry_run_on_the_bridge_worlds_not_a_result'
PAIRS = dict(Q='Q_sd', Z='Z_sd')                 # previous-year policy -> same-date policy; controls C and C_sd
CONTROL = dict(Q='C', Z='C', Q_sd='C_sd', Z_sd='C_sd')
WORLD_KEY, CLUSTER_KEY = 60, 61
SET_INDEX = dict(primary=0, new_worlds=1, sensitivity=2, bridge=9)
MAX_REPLACED = 16
HALF_Q = [q for q in DA.MEANS if q not in ('sigma_far', 'sib_minus_far')] + ['bG']
QUARTER_Q = list(DA.MEANS)
QUARTER_OUT = ('tau', 'lambda_sib', 'lambda_far', 'sib_minus_far_over_tau')
HALF_OUT = ('tau', 'lambda_X', 'DE_over_tau', 'recovery_G', 'bG_over_tau')
NOT_READ = 'not_read_no_detectable_exposure_effect'
require = DA.require


def now():
    return datetime.now(timezone.utc).isoformat()


def relative(path):
    root, path = ROOT.resolve(), Path(path).resolve()
    return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)


def rel(a, b):
    """Largest absolute difference over the largest absolute value of the reference."""
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))) / max(float(np.max(np.abs(b))), 1e-300))


# ---------------------------------------------------------------- inputs

def registered(domain, family):
    """The registered domain sessions of the family, checked as the registered analysis checks them."""
    plan, freeze, _ = DA.verify_frozen()
    d = M.design()
    dom = DA.domain_inputs(domain, d)
    worlds = list(dom['worlds'])
    Wd = {w: DA.world_inputs(w, dom) for w in worlds}
    preds, sessions = {}, {}
    for session in DA.session_names(family, domain, len(worlds)):
        ver = DA.OUT_ROOT / 'sessions' / f'{session}_verification.json'
        run, vrec = DA.session_run(session, domain, ver, freeze, dom)
        _, _, pr = DA.verify_session(session, run, d, Wd, dom, A.utc(freeze['created_utc']), A.utc(vrec['jobs_completed_utc']), vrec['gpu'])
        preds.update(pr)
        sessions[session] = dict(run_id=vrec['run_id'], gpu=vrec['gpu'], verification_record_sha256=X.file_sha(ver))
    result = DA.OUT_ROOT / domain / family / 'RESULT.json'
    return dict(domain=domain, family=family, dom=dom, worlds=worlds, Wd=Wd, preds=preds, sessions=sessions,
                bridge=[w for w in worlds if Wd[w]['bridge']], result=json.loads(result.read_text()), result_sha256=X.file_sha(result))


def frozen_state():
    """(design, first freeze record, second freeze record, registration record) of this study, each checked."""
    d = R.design()
    require(R.DESIGN_SHA is not None and all(R.INPUTS_SHA.values()), 'The design of the same-date control is not frozen')
    fr1, fr2, reg = (json.loads(p.read_text()) for p in (FREEZE1, FREEZE2, REGISTRATION))
    require(fr1['design']['sha256'] == R.DESIGN_SHA and fr1['inputs_manifest_sha256'] == dict(R.INPUTS_SHA), 'The first freeze record names another design or other inputs')
    require(fr2['first_freeze_record_sha256'] == X.file_sha(FREEZE1) and fr2['files'][SELF] == X.file_sha(ROOT / SELF)
            and fr2['files'][VERIFIER] == X.file_sha(ROOT / VERIFIER), 'The analysis freeze record names other files')
    require(all(X.file_sha(ROOT / p) == h for p, h in list(fr1['files'].items()) + list(fr2['files'].items())), 'A frozen file changed')
    require(reg['freeze_records']['first']['sha256'] == X.file_sha(FREEZE1) and reg['freeze_records']['second']['sha256'] == X.file_sha(FREEZE2),
            'The registration record names other freeze records')
    return d, fr1, fr2, reg


def new_session(reg, d, fr2, registration):
    """The session of this study for the family and domain: its verification record, every job record against the frozen job
    list, the frozen inputs and the saved forecasts. Returns (forecasts by job, record of the session)."""
    domain, family = reg['domain'], reg['family']
    session = f'{family}_{domain}_sd'
    path = V.EVIDENCE / 'sessions' / f'{session}_verification.json'
    ver = json.loads(path.read_text())
    require(ver['status'] == V.STATUS and ver['session'] == session and ver['verifier_sha256'] == fr2['files'][VERIFIER]
            and ver['design_sha256'] == R.DESIGN_SHA and ver['inputs_manifest_sha256'] == R.INPUTS_SHA[domain],
            'Session verification record missing, failed or from another verifier: ' + session)
    require(V.utc(ver['registered_utc']) == V.utc(registration['verifier_registered_utc']), 'The session was verified against another registration time: ' + session)
    run = Path(ver['run_copy'])
    run = (run if run.is_absolute() else ROOT / run) / 'out'
    require(run.parent.name == ver['run_id'] and (run / 'jobs').is_dir(), 'Verified run folder not found: ' + session)
    jobs = R.job_list(session, d)
    require(sorted(p.name for p in (run / 'jobs').iterdir() if not p.name.startswith('.')) == sorted(j['id'] for j in jobs), 'Job folders differ from the frozen job list')
    sources = {k: X.file_sha(ROOT / p) for k, p in V.SOURCES.items()}
    preds, statuses = {}, {}
    for j in jobs:
        dd = run / 'jobs' / j['id']
        r = json.loads((dd / 'result.json').read_text())
        require(r['job'] == j and r['session'] == session and r['design_sha256'] == R.DESIGN_SHA and r.get('test_mode') is False
                and all(r[k] == v for k, v in sources.items()) and (r.get('environment') or {}).get('gpu') == ver['gpu'], 'Job record differs: ' + j['id'])
        may_be_nonfinite = j['kind'] == 'train' and family != 'chronos2'
        require(r['status'] == 'passed' or (may_be_nonfinite and r['status'] == 'nonfinite'), f"{j['id']}: status {r['status']}")
        statuses[j['id']] = r['status']
        if j['kind'] == 'gate':
            continue
        meta, _ = R.load_world(j['world'])
        require(r['training_seed'] == reg['Wd'][j['world']]['seed'] == meta['training_seed'], 'Training seed differs: ' + j['id'])
        if j['kind'] == 'train':
            frag, batches = (M.load_policy if j['world'] == R.REPRO_WORLD else R.load_policy)(j['world'], meta, j['policy'])
            require(r['intended_batches'] == X.intended_batches(frag, batches), 'Intended batches differ from the frozen inputs: ' + j['id'])
        median = None
        if r['status'] == 'passed':
            require(X.file_sha(dd / 'predictions.npz') == r['predictions']['file_sha256'], 'Predictions changed: ' + j['id'])
            if j['kind'] == 'train':
                require(r.get('steps_completed') == X.STEPS and r['final_state_sha256'] != r['initial_state_sha256'], 'Training incomplete or without effect: ' + j['id'])
            with np.load(dd / 'predictions.npz', allow_pickle=False) as z:
                require(set(z.files) == {'median'}, 'Unexpected prediction fields: ' + j['id'])
                median = z['median'].copy()
            require(median.dtype == np.float32 and median.shape == (3, 64, X.H_LEN) and np.isfinite(median).all()
                    and X.array_hash(median) == r['predictions']['median_array_hash'], 'Saved forecasts malformed: ' + j['id'])
        preds[j['id']] = median

    def against(job, ref_job, ref):
        a = preds[job]
        if a is None or ref is None:
            return dict(reference=ref_job, compared=False)
        same = bool(np.array_equal(a, ref))
        return dict(reference=ref_job, compared=True, identical=same, max_relative_difference=0.0 if same else rel(a, ref))
    comparisons = {}
    for j in jobs:
        if 'reproduces' in j or j['kind'] == 'base_eval':
            ref_job = j.get('reproduces', j['id'])
            comparisons[j['id']] = against(j['id'], ref_job, reg['preds'][ref_job])
        elif 'repeat_of' in j:
            comparisons[j['id']] = against(j['id'], j['repeat_of'], preds[j['repeat_of']])
    record = dict(session=session, run_id=ver['run_id'], gpu=ver['gpu'], registered_gpus=sorted({s['gpu'] for s in reg['sessions'].values()}),
                  verification_record=dict(path=relative(path), sha256=X.file_sha(path)), jobs=len(jobs),
                  nonfinite_jobs=sorted(k for k, v in statuses.items() if v == 'nonfinite'), comparisons=comparisons)
    return preds, record


def same_date_worlds(reg, d, inputs_dir=None):
    """World inputs with the same-date masks for every world that has the control, and the replaced slots of the new worlds."""
    domain = reg['domain']
    idir, man = R.open_inputs(domain, d, inputs_dir)
    Wx, replaced = {}, {}
    for w in reg['bridge']:
        Wx[w] = reg['Wd'][w]
    for w in man['world_keys']:
        wi = reg['Wd'][w]
        with np.load(idir / w / 'assignments.npz', allow_pickle=False) as z:
            masks = {k: z[k].astype(np.int8) for k in z.files}
        require(all(np.array_equal(masks[k], wi['masks'][k]) for k in wi['masks']) and not masks['C_sd'].any()
                and np.array_equal(masks['Z_sd'], masks['Z']) and np.array_equal(masks['Q_sd'], masks['Q']), 'Masks of the same-date inputs differ: ' + w)
        meta = json.loads((idir / w / 'world_metadata.json').read_text())
        require(meta['evaluation_sha256'] == man['files'][f'{w}/evaluation.npz'] == reg['dom']['manifest']['files'][f'{w}/evaluation.npz'], 'Evaluation arrays differ: ' + w)
        Wx[w] = dict(wi, bridge=True, masks=masks)
        replaced[w] = int(meta['replaced_slots'])
    return Wx, replaced, [x['world_key'] for x in man['excluded_worlds']]


# ---------------------------------------------------------------- records, pooling and differences

def losses(reg, Wx, preds):
    """{world: {model: losses}} of F, the previous-year policies and the same-date policies; a model without forecasts is absent."""
    family, domain = reg['family'], reg['domain']
    out = {}
    for w, wi in Wx.items():
        models = DA.world_models(family, domain, w, wi, preds)
        out[w] = {m: DA.losses_of(p, wi) for m, p in models.items() if p is not None}
    return out


def records(reg, Wx, L, worlds):
    rows = [r for w in worlds for r in DA.world_records(reg['family'], w, Wx[w], L[w]) if r['policy'] in CONTROL and r['scope'] == 'overall']
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows) == len(worlds) * len(DA.METRICS) * len(CONTROL), 'Records missing or duplicated')
    return rows, by_key


def paired(by_key, worlds, metric):
    """The records with a world left out of a pair on both sides when its record under either control is undefined."""
    view, left_out = dict(by_key), {}
    for py, sd in PAIRS.items():
        for w in worlds:
            a, b = by_key[(w, metric, py, 'overall')], by_key[(w, metric, sd, 'overall')]
            if not (a['defined'] and b['defined']):
                left_out.setdefault(py, []).append(w)
                for pol, rec in ((py, a), (sd, b)):
                    view[(w, metric, pol, 'overall')] = dict(rec, defined=False, missing_models=rec.get('missing_models', ['record of the other control']))
    return view, left_out


def world_draws(dom, worlds, s):
    n = len(worlds)
    if list(worlds) == list(dom['worlds']):
        return DA.bootstrap_index(dom['master'], n)['all'], [dom['master'], DA.MAIN_KEY]
    rng = np.random.default_rng(np.random.SeedSequence([dom['master'], WORLD_KEY, s]))
    return rng.integers(0, n, size=(DRAWS, n)), [dom['master'], WORLD_KEY, s]


def cluster_draws(dom, worlds, n_clusters, s):
    n = len(worlds)
    if list(worlds) == list(dom['worlds']):
        return DA.spatial_index(dom['master'], n, n_clusters), [dom['master'], DA.SPATIAL_KEY]
    rng = np.random.default_rng(np.random.SeedSequence([dom['master'], CLUSTER_KEY, s]))
    wm, cm = np.zeros((DRAWS, n)), np.zeros((DRAWS, n_clusters))
    for b in range(DRAWS):
        wm[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
        cm[b] = np.bincount(rng.integers(0, n_clusters, size=n_clusters), minlength=n_clusters)
    return (wm, cm), [dom['master'], CLUSTER_KEY, s]


def pooled(view, group, metric, index, worlds, local):
    """(summary, arrays, draws) of one policy; DE/tau and b_G/tau are added to the ratios of the registered analysis."""
    half = group in ('Z', 'Z_sd')
    res, arrays, dr = DA.pooled_group(view, group, 'overall', metric, dict(all=index), worlds, local, HALF_Q if half else QUARTER_Q)
    res, dr = res['all'], dr['all']
    q = res['quantities']
    if half:
        for name, numer in (('DE_over_tau', 'DE'), ('bG_over_tau', 'bG')):
            dr[name] = A.ratio_values(dr[numer], dr['tau'])
            q[name] = A.summarize_draws(A.ratio_point(q[numer]['point'], q['tau']['point']), dr[name])
    return res, arrays, dr


def difference(a, da, b, db, name, ratio=False):
    """Same-date (a) against previous-year (b): the difference, or the ratio, of a quantity with its draws."""
    pa, pb = a['quantities'][name]['point'], b['quantities'][name]['point']
    if ratio:
        return A.summarize_draws(A.ratio_point(pa, pb), A.ratio_values(da[name], db[name]))
    return A.summarize_draws(None if pa is None or pb is None else pa - pb, da[name] - db[name])


def analyze_set(name, reg, Wx, L, by_key, worlds, replaced):
    """Every quantity of one world set."""
    dom = reg['dom']
    local = {w: Wx[w]['w'] for w in worlds}
    index, key = world_draws(dom, worlds, SET_INDEX[name])
    out = dict(worlds=list(worlds), n_worlds=len(worlds), world_draws=dict(seed_sequence=key, draws=DRAWS), metrics={}, left_out_of_pairs={})
    kept = {}
    for metric in DA.METRICS:
        view, left = paired(by_key, worlds, metric)
        out['left_out_of_pairs'][metric] = left
        block = {}
        for py, sd in PAIRS.items():
            half = py == 'Z'
            names = HALF_OUT if half else QUARTER_OUT
            a, arr_a, da = pooled(view, sd, metric, index, worlds, local)
            b, arr_b, db = pooled(view, py, metric, index, worlds, local)
            diffs = dict(tau_ratio=difference(a, da, b, db, 'tau', ratio=True), **{q: difference(a, da, b, db, q) for q in names if q != 'tau'})
            if not half:
                diffs['lambda_far_ratio'] = difference(a, da, b, db, 'lambda_far', ratio=True)
            block['half_saturation' if half else 'quarter_saturation'] = dict(
                same_date=dict(policy=sd, control='C_sd', records=a['n_worlds'] - len(a['records_excluded_nonfinite']), quantities={q: a['quantities'][q] for q in names}),
                previous_year=dict(policy=py, control='C', records=b['n_worlds'] - len(b['records_excluded_nonfinite']), quantities={q: b['quantities'][q] for q in names}),
                same_date_minus_previous_year=diffs)
            kept[metric, py] = (arr_a, arr_b, view)
        out['metrics'][metric] = block
    # primary loss: world x cluster intervals and distance bins of Q_sd and Q
    arr_sd, arr_py, view = kept[PRIMARY, 'Q']
    ok = [w for w in worlds if view[(w, PRIMARY, 'Q', 'overall')]['defined']]
    L_py = {w: (L[w] if w in ok else {}) for w in worlds}
    L_sd = {w: (dict(F=L[w]['F'], Q=L[w]['Q_sd'], C=L[w]['C_sd']) if w in ok else {}) for w in worlds}
    Ws = {w: Wx[w] for w in worlds}
    labels, cidx = DA.spatial_clusters(Ws, worlds)
    (wm, cm), ckey = cluster_draws(dom, worlds, len(labels), SET_INDEX[name])
    s_sd, s_py = (DA.spatial_group(Lx, Ws, worlds, 'Q', cidx, wm, cm) for Lx in (L_sd, L_py))
    q = out['metrics'][PRIMARY]['quarter_saturation']
    point = lambda side, n: q[side]['quantities'][n]['point']
    out['world_and_cluster'] = dict(
        clusters=dict(rule='HUC2' if reg['domain'] == 'usgs' else '5-degree cells', K=len(labels)), draws=dict(seed_sequence=ckey, draws=DRAWS),
        same_date={n: A.summarize_draws(point('same_date', n), s_sd[n]) for n in QUARTER_OUT},
        previous_year={n: A.summarize_draws(point('previous_year', n), s_py[n]) for n in QUARTER_OUT},
        same_date_minus_previous_year={n: A.summarize_draws(q['same_date_minus_previous_year'][n]['point'], s_sd[n] - s_py[n]) for n in QUARTER_OUT if n != 'tau'})
    bins = lambda Lx, arrays: DA.bins_report(Lx, Ws, worlds, 'Q', PRIMARY, dict(all=index), arrays)['all']['distance_covariate']
    out['far_units_by_distance'] = dict(same_date=bins(L_sd, arr_sd), previous_year=bins(L_py, arr_py))
    out['per_world'] = [dict(world=w, role='new world' if w in replaced else 'bridge world', replaced_slots=replaced.get(w, 0),
                             **{f'{pol}.{qn}': (by_key[(w, PRIMARY, pol, 'overall')].get(qn) if by_key[(w, PRIMARY, pol, 'overall')]['defined'] else None)
                                for pol in CONTROL for qn in (('tau', 'sigma_sib', 'sigma_far') if pol.startswith('Q') else ('tau', 'sigma_X', 'DE', 'Ghat', 'bG'))})
                        for w in worlds]
    return out


def includes_zero(x):
    return x['interval'] is None or x['interval'][0] <= 0 <= x['interval'][1]


def readings(primary):
    """The readings of the design on the primary set, primary loss."""
    q = primary['metrics'][PRIMARY]['quarter_saturation']
    tau_sd, tau_py = q['same_date']['quantities']['tau'], q['previous_year']['quantities']['tau']
    near = q['same_date']['quantities']['sib_minus_far_over_tau']
    cluster = primary['world_and_cluster']['same_date']['sib_minus_far_over_tau']
    if includes_zero(tau_sd):
        near_reading = NOT_READ
    elif near['point'] is not None and near['point'] > 0 and near['interval'][0] > 0:
        near_reading = 'present' if cluster['interval'] is not None and cluster['interval'][0] > 0 else 'present_under_world_resampling_only'
    else:
        near_reading = 'not_present'
    far = q['same_date_minus_previous_year']['lambda_far']
    if includes_zero(tau_sd) or includes_zero(tau_py):
        far_reading = NOT_READ
    else:
        far_reading = 'lower' if far['interval'] is not None and far['interval'][1] < 0 else 'not_lower'
    return dict(near_spillover=dict(reading=near_reading, quantity=near, world_and_cluster=cluster),
                far_spillover=dict(reading=far_reading, difference=far, remaining=q['same_date']['quantities']['lambda_far'],
                                   ratio=q['same_date_minus_previous_year']['lambda_far_ratio']),
                half_saturation=primary['metrics'][PRIMARY]['half_saturation'])


def world_sets(reg, new, replaced):
    primary = [w for w in reg['worlds'] if w in reg['bridge'] or w in new]
    return dict(primary=primary, new_worlds=[w for w in primary if w in new],
                sensitivity=[w for w in primary if replaced.get(w, 0) <= MAX_REPLACED])


def registered_check(reg, primary):
    """When the primary set is the registered set of worlds, its previous-year side of Q must be the registered pooled Q."""
    if primary['worlds'] != reg['worlds']:
        return dict(applies=False)
    theirs = reg['result']['pooled'][PRIMARY]['Q']['overall']['all']['quantities']
    mine = primary['metrics'][PRIMARY]['quarter_saturation']['previous_year']
    same = mine['records'] == len(reg['worlds']) and all(mine['quantities'][k] == theirs[k] for k in QUARTER_OUT)
    spatial = reg['result']['spatial_bootstrap']['quantities']['Q']
    same_spatial = all(primary['world_and_cluster']['previous_year'][k] == spatial[k] for k in QUARTER_OUT)
    require(not same or same_spatial, 'The world x cluster intervals of Q differ from the registered ones')
    return dict(applies=True, pooled_Q_equal=bool(same), world_and_cluster_equal=bool(same_spatial),
                note='equal unless a world is left out of the pair Q, Q_sd for this family')


# ---------------------------------------------------------------- runs

def analyze(domain, family):
    d, fr1, fr2, registration = frozen_state()
    reg = registered(domain, family)
    Wx, replaced, excluded = same_date_worlds(reg, d)
    new_preds, session = new_session(reg, d, fr2, registration)
    new = [w for w in Wx if w not in reg['bridge']]
    preds = dict(reg['preds'])
    preds.update({k: v for k, v in new_preds.items() if k.startswith('train_')})     # base forecasts F: those of the registered sessions
    L = losses(reg, Wx, preds)
    sets = world_sets(reg, new, replaced)
    rows, by_key = records(reg, Wx, L, sets['primary'])
    result = dict(status=STATUS, domain=domain, family=family, created_utc=now(), design_sha256=R.DESIGN_SHA,
                  freeze_records=dict(first=X.file_sha(FREEZE1), second=X.file_sha(FREEZE2)), registration=registration['registration_url'],
                  analysis_script_sha256=X.file_sha(ROOT / SELF), registered_analysis=dict(result_sha256=reg['result_sha256'], sessions=reg['sessions']),
                  session=session, worlds_left_out_at_the_build=excluded, replaced_slots=replaced, primary_loss=PRIMARY,
                  sets={name: analyze_set(name, reg, Wx, L, by_key, worlds, replaced) for name, worlds in sets.items()},
                  p_values=None, environment=dict(python=platform.python_version(), numpy=np.__version__))
    result['readings'] = readings(result['sets']['primary'])
    result['registered_values'] = registered_check(reg, result['sets']['primary'])
    return result, rows


def dry_run():
    """The code paths on the bridge worlds of every family and domain, from the registered sessions only. The per-world values
    must be those of control_bridge in the registered results. Not a result."""
    out = dict(status=DRY_STATUS, created_utc=now(), analysis_script_sha256=X.file_sha(ROOT / SELF), design_sha256=X.file_sha(R.DESIGN), cells={})
    for domain in R.DOMAINS:
        for family in X.FAMILIES:
            reg = registered(domain, family)
            Wx = {w: reg['Wd'][w] for w in reg['bridge']}
            L = losses(reg, Wx, reg['preds'])
            rows, by_key = records(reg, Wx, L, reg['bridge'])
            res = analyze_set('bridge', reg, Wx, L, by_key, reg['bridge'], {})
            worst = 0.0
            for pair, pol in (('Q_vs_Q_sd', 'Q'), ('Z_vs_Z_sd', 'Z')):
                theirs = reg['result']['control_bridge'][PRIMARY][pair]['per_world']
                for w in reg['bridge']:
                    for qn, v in theirs[w].items():
                        mine = (by_key[(w, PRIMARY, PAIRS[pol], 'overall')][qn], by_key[(w, PRIMARY, pol, 'overall')][qn])
                        worst = max(worst, abs(mine[0] - v['same_date']), abs(mine[1] - v['previous_year']))
            require(worst <= 1e-12, f'Per-world values differ from the registered control bridge: {domain} {family}')
            out['cells'][f'{domain}.{family}'] = dict(worlds=reg['bridge'], largest_difference_from_registered_control_bridge=worst,
                                                      readings=readings(res), set=res)
    return out


def summary(domain):
    """Domain statement of the design: the families whose near spillover is present under the same-date control (k of 4)."""
    cells = {}
    for family in X.FAMILIES:
        r = json.loads((OUT / domain / family / 'RESULT.json').read_text())
        require(r['status'] == STATUS and r['analysis_script_sha256'] == X.file_sha(ROOT / SELF), 'Not a result of this script: ' + family)
        cells[family] = dict(near_spillover=r['readings']['near_spillover']['reading'], far_spillover=r['readings']['far_spillover']['reading'])
    present = [f for f, c in cells.items() if c['near_spillover'].startswith('present')]
    lower = [f for f, c in cells.items() if c['far_spillover'] == 'lower']
    k = len(present)
    statement = 'present in all four families' if k == 4 else 'not present' if k == 0 else f'present in {k} of four families'
    return dict(domain=domain, created_utc=now(), families=cells, near_spillover_under_the_same_date_control=statement, families_present=present,
                under_world_resampling_only=[f for f in present if cells[f]['near_spillover'].endswith('only')],
                far_spillover_lower_in=lower)


def csv_text(rows):
    fields = sorted({k for r in rows for k in r})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    return buf.getvalue()


def write_once(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x') as f:
        f.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', choices=R.DOMAINS)
    ap.add_argument('--family', choices=X.FAMILIES)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--summary', choices=R.DOMAINS)
    a = ap.parse_args(argv)
    require(not X.TEST_MODE, 'The analysis does not run in the test mode')
    if a.dry_run:
        out = dry_run()
        write_once(DRY / 'analysis_dry_run_v01.json', json.dumps(out, indent=1) + '\n')
        print(json.dumps({k: dict(largest_difference=v['largest_difference_from_registered_control_bridge'],
                                  near=v['readings']['near_spillover']['reading'], far=v['readings']['far_spillover']['reading']) for k, v in out['cells'].items()}, indent=1))
        return
    if a.summary:
        out = summary(a.summary)
        write_once(OUT / a.summary / 'DOMAIN_STATEMENT.json', json.dumps(out, indent=1) + '\n')
        print(json.dumps(out, indent=1))
        return
    require(a.domain is not None and a.family is not None, '--domain and --family are required')
    result, rows = analyze(a.domain, a.family)
    out = OUT / a.domain / a.family
    require(not out.exists(), 'Output exists: ' + str(out))
    write_once(out / 'RECORDS.csv', csv_text(rows))
    write_once(out / 'RESULT.json', json.dumps(result, indent=1) + '\n')
    print(json.dumps(dict(domain=a.domain, family=a.family, readings={k: v.get('reading') for k, v in result['readings'].items() if 'reading' in v},
                          registered_values=result['registered_values'], session=result['session']['comparisons']), indent=1))


if __name__ == '__main__':
    main()
