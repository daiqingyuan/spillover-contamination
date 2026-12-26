"""Evaluation of the auditor methods A-D on the TPAMI time-series units (protocol/auditor_methods_evaluation_v03.json).
Version v03: scripts/evaluate_auditor_methods_v02.py (frozen locally on 2026-11-18, not registered) with the source of the
station domain set replaced by scripts/station_domains_v02.evaluation_domains, for the second attempt of the station
domains (protocol/station_second_attempt_v01.json); its outputs, unit tables and freeze record carry v03 in their names.
Every method, formula, threshold, holdout, reading and seed is that of v02; the two scripts differ in these names, in
DEPENDENCIES, in domains_in_force and in this paragraph only (a test compares them).
Draft; frozen with the protocol before any station-domain GradPred value is viewed.

  --extract --domain D --family F   the unit table of one family x domain: per world the pre-period scaled MAE of F, C and the
        policy models Z, Z_complement, R, Q, L, S, the masks and the frozen similarity matrix, read from the verified
        session exports through the frozen analysis modules (Wikipedia: analyze_tpami_main_wiki_v01; stations:
        analyze_tpami_domain_v01) and checked record by record against the RECORDS.csv of that family and domain;
        written once to data/auditor_units_v03/<domain>/<family>.npz with a sidecar <family>.json.
  --evaluate                        the four methods on the unit tables of Wikipedia and the station domains that continue
        (scripts/station_domains_v02.evaluation_domains; second attempt: the admitted ones), every fold, policy group and
        audit size of the protocol; written once to evidence/auditor_methods_v03/ (RESULT.json, PER_WORLD.csv).

A held-out unit reaches the method functions as visible(unit): the losses of F and of the policy models, the masks, the
strata and the similarity. The control losses (C), and tau, sigma_X and beta_G computed from them, reach the scoring
functions only, after the methods have returned. Calibration units are seen whole.

Group means are the frozen scorer's (S.group_mean: within-stratum fsum means, the four strata weighted equally). A
unit-pooled quantity is the mean over the unit's records (world x policy of the group) and a ratio is a ratio of pooled
means, as in the frozen analyses (A.pooled_point, A.pooled_draws).
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse, csv, hashlib, io, json, math, re, sys

import numpy as np

import analyze_tpami_main_wiki_v01 as A   # frozen Wikipedia analysis: bin_index, pooled_draws and the loaders
import score_tpami_wiki_v01 as S          # frozen per-world scorer: strata layout, twins, group means
import tpami_policies_v01 as TP

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_REL = 'protocol/auditor_methods_evaluation_v03.json'
RECORD_REL = 'protocol/auditor_methods_evaluation_freeze_record_v03.json'
SCRIPT_REL = 'scripts/evaluate_auditor_methods_v03.py'
PROTOCOL = ROOT / PROTOCOL_REL
FREEZE_RECORD = ROOT / RECORD_REL
UNITS_ROOT = ROOT / 'data/auditor_units_v03'
DEPENDENCIES = ('scripts/analyze_tpami_main_wiki_v01.py', 'scripts/score_tpami_wiki_v01.py', 'scripts/tpami_policies_v01.py',
                'scripts/analyze_tpami_domain_v01.py', 'scripts/station_domains_v02.py', 'scripts/station_second_attempt_v01.py',
                'scripts/station_domain_set_v01.py')   # imported; pinned by the freeze record
TEMPLATED = 'scripts/analyze_tpami_domain_v01.py'   # pinned as a template: the station-run freeze fills its PLAN_SHA line
STATION_RECORD = 'protocol/tpami_domain_runs_freeze_record_v01.json'
STATION_PLAN = 'protocol/tpami_domain_analysis_plan_v01.json'
PLAN_DRAFT_LINE = "PLAN_SHA = None      # written when the domain plan is frozen (protocol/tpami_domain_runs_freeze_record_v01.json)\n"
PLAN_FROZEN_LINE = re.compile(r"PLAN_SHA = '([0-9a-f]{64})'  # frozen domain plan\n\Z")   # as scripts/freeze_tpami_domain_runs_v01.py writes it
OUT_DIR = ROOT / 'evidence/auditor_methods_v03'
EVIDENCE = dict(wikipedia=ROOT / 'evidence/tpami_main_wiki_v01', usgs=ROOT / 'evidence/tpami_domain_v01/usgs',
                ghcn=ROOT / 'evidence/tpami_domain_v01/ghcn')     # <root>/<family>/RESULT.json and RECORDS.csv
STATUS = dict(wikipedia='passed_tpami_main_wiki_descriptive_analysis', usgs='passed_tpami_domain_descriptive_analysis',
              ghcn='passed_tpami_domain_descriptive_analysis')
UNIT_STATUS = 'auditor_unit_table_checked_against_records'
RESULT_STATUS = 'auditor_methods_evaluation'
TEST_MODE = False            # set by the tests only: relaxes the freeze check and allows other folders and domain sets
DOMAINS_OVERRIDE = None      # test mode only: the domains evaluated

FAMILIES = ('chronos2', 'timesfm25', 'moirai2', 'tirex')
DOMAINS = ('wikipedia', 'usgs', 'ghcn')
STATIONS = ('usgs', 'ghcn')
POLICIES = ('Z', 'Z_complement', 'R', 'Q', 'L', 'S')
MODELS = ('F', 'C') + POLICIES
METRIC = 'scaled_mae'                                       # frozen primary metric, overall scope, pre period
GROUPS = dict(Z=('Z',), Q=('Q',), half_pooled=('Z', 'Z_complement', 'R'))
CD_GROUPS = ('Z', 'Q', 'half_pooled')                      # C, D: primary, secondary, multiple-trainings supplement
B_POLICIES = ('Q', 'L', 'S')                               # B: Q primary
BINS = A.BINS                                              # pair similarity r < 0.3, 0.3 <= r < 0.6, r >= 0.6 (A.bin_index)
STRATA = (0, 1, 2, 3)
CONTROL_R = 0.3              # B: control = far unit whose largest similarity to an exposed unit of its world is below this
MIN_CONTROLS = 8             # B: a world answers with at least this many controls and a control in every stratum
MIN_SUPPORT = 16             # C: a calibration unit supports a bin with at least this many exposed and sibling units
MIN_CALIBRATION = 2          # C: supporting calibration units per needed bin, and units with a transferred ratio
C_REFUSE = 1.0               # C refuses at lambda_hi >= 1
D_REFUSE = 0.5               # D refuses at lambda_hi >= 0.5
DEGRADATION = 0.05           # D: a family degrades when |error_D| > |error_uncorrected| + 0.05
MIN_FAMILIES_D = 3           # D: a domain reading needs at least three answering families
MAX_REFUSALS_C = 1           # C: a domain reading allows at most one refusing family
MIN_WORLDS = 2               # a judgment that rests on a world-bootstrap interval needs at least two distinct worlds
DRAWS = 10000
KEY = 20261118               # bootstrap keys: worlds SeedSequence([KEY, 47, domain]); pairs [KEY, 48, domain, world position, group]
WORLD_KEY, PAIR_KEY = 47, 48
DOMAIN_CODE = dict(wikipedia=0, usgs=1, ghcn=2)
GROUP_CODE = dict(Z=0, Q=1, half_pooled=2)
REL_TOL = 1e-12


class EvaluationError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise EvaluationError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def num(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def fmean(values):
    values = [float(v) for v in values]
    require(values, 'Mean of nothing')
    return math.fsum(values) / len(values)


def gm(vector, select):
    """The frozen scorer's group mean over all four strata."""
    return S.group_mean(vector, select, STRATA)


def split(z):
    """Exposed, unexposed, sibling (unexposed with an exposed twin) and far (unexposed with an unexposed twin) units."""
    z = np.asarray(z)
    E, U = z == 1, z == 0
    return E, U, U & (z[S.TWIN] == 1), U & (z[S.TWIN] == 0)


def unit_bins(sim_bin):
    """Similarity bin of every unit: the bin of its pair's frozen similarity (A.bin_index)."""
    return np.array([A.bin_index(float(sim_bin[u // 2])) for u in range(64)], dtype=np.int64)


def composition(z, bins):
    """Counts (7,): exposed units per bin, sibling units per bin, far units."""
    E, _, sib, far = split(z)
    return np.array([int((E & (bins == b)).sum()) for b in range(3)] + [int((sib & (bins == b)).sum()) for b in range(3)]
                    + [int(far.sum())], dtype=np.int64)


def interval(values):
    """[2.5%, 97.5%] (numpy.quantile, linear) of the finite draws and the number of dropped draws."""
    ok = np.isfinite(values)
    return ([float(x) for x in np.quantile(values[ok], [0.025, 0.975])] if ok.any() else None), int((~ok).sum())


def ivl(values):
    """A reported interval: [2.5%, 97.5%] of the finite draws, with the numbers of valid and dropped draws."""
    iv, dropped = interval(values)
    return dict(interval=iv, draws_valid=int(len(values)) - dropped, draws_dropped=dropped)


def ratio(a, b):
    """a / b; None when either is undefined or b is 0 (a true effect of exactly zero leaves relative quantities undefined)."""
    if a is None or b is None:
        return None
    a, b = float(a), float(b)
    if b == 0.0 or not (math.isfinite(a) and math.isfinite(b)):
        return None
    return a / b


def corners(g, lam_lo, lam_hi):
    vals = [gg / (1.0 - ll) for gg in g for ll in (lam_lo, lam_hi)]
    return [min(vals), max(vals)]


# ---------------------------------------------------------------- unit tables

def validate_unit(u):
    W = len(u['worlds'])
    require(W >= 1 and len(set(u['worlds'])) == W, 'Unit without worlds or with repeated worlds')
    require(u['local'].shape == (W,) and u['strata'].shape == (W, 64) and (u['strata'] == S.STRATA_LAYOUT).all(),
            'World indices or strata malformed')
    for i in range(W):
        S.validate_masks({p: u['masks'][p][i] for p in POLICIES}, int(u['local'][i]))
    require(u['corr'].shape == (W, 64, 64) and np.isfinite(u['corr']).all()
            and np.abs(u['corr'] - u['corr'].transpose(0, 2, 1)).max() <= 1e-12, 'Similarity matrices malformed')
    pairs = np.arange(32)
    require(u['sim_bin'].shape == (W, 32) and np.array_equal(u['sim_bin'], u['corr'][:, 2 * pairs, 2 * pairs + 1]),
            'Pair similarity differs from the similarity matrix')
    for m in MODELS:
        v = u['loss'][m]
        require(v.shape == (W, 64), 'Loss array malformed: ' + m)
        fin = np.isfinite(v)
        require((fin.all(axis=1) | (~fin).all(axis=1)).all(), 'A model is partly missing in a world: ' + m)
    return u


def visible(u):
    """The held-out unit as an auditor sees it: everything but the control losses."""
    return dict(u, loss={m: v for m, v in u['loss'].items() if m != 'C'})


def inclusion(u):
    """Worlds that enter the evaluation of a policy: F, C and the policy model finite (jobs that ran to the end)."""
    ok = {m: np.isfinite(u['loss'][m]).all(axis=1) for m in MODELS}
    return {p: ok['F'] & ok['C'] & ok[p] for p in POLICIES}


def records_of(inc, group):
    W = len(inc['Z'])
    return [(i, p) for i in range(W) for p in GROUPS[group] if inc[p][i]]


def unit_arrays(u):
    return dict(worlds=np.array(u['worlds']), local=u['local'], strata=u['strata'],
                masks=np.stack([u['masks'][p] for p in POLICIES], axis=1), corr=u['corr'], sim_bin=u['sim_bin'],
                loss=np.stack([u['loss'][m] for m in MODELS], axis=1))


def unit_from_arrays(z, family, domain):
    return validate_unit(dict(family=family, domain=domain, worlds=[str(w) for w in z['worlds']],
                              local=z['local'].astype(np.int64), strata=z['strata'].astype(np.int64),
                              masks={p: z['masks'][:, k].astype(np.int8) for k, p in enumerate(POLICIES)},
                              corr=z['corr'].astype(np.float64), sim_bin=z['sim_bin'].astype(np.float64),
                              loss={m: z['loss'][:, k].astype(np.float64) for k, m in enumerate(MODELS)}))


def unit_paths(units_root, domain, family):
    return Path(units_root) / domain / f'{family}.npz', Path(units_root) / domain / f'{family}.json'


def load_unit(units_root, domain, family):
    npz, side = unit_paths(units_root, domain, family)
    require(npz.is_file() and side.is_file(), f'Unit table missing: {domain}/{family}')
    meta = json.loads(side.read_text())
    require(meta['status'] == UNIT_STATUS and meta['domain'] == domain and meta['family'] == family, 'Unit sidecar differs')
    require(file_sha(npz) == meta['unit_sha256'], f'Unit table changed: {domain}/{family}')
    sources = [(k, meta.get(k)) for k in ('analysis_result', 'records_csv')]
    sources += [('verification record ' + v['session'], v) for v in meta.get('verification_records', [])]
    if not TEST_MODE:
        require(all(v for _, v in sources) and meta.get('verification_records'), f'Unit sidecar without its sources: {domain}/{family}')
        require(meta.get('script_sha256') == file_sha(__file__), f'Unit table extracted by another version of this script: {domain}/{family}')
    for k, v in sources:                    # every source named by the sidecar, as at the extraction
        if v:
            path = Path(v['path'])
            path = path if path.is_absolute() else ROOT / path
            require(path.is_file() and file_sha(path) == v['sha256'], f'{k} changed since the extraction: {domain}/{family}')
    if meta.get('analysis_result'):         # the sidecar lists exactly the sessions of the (checked) analysis result
        path = Path(meta['analysis_result']['path'])
        res = json.loads((path if path.is_absolute() else ROOT / path).read_text())
        expected = sorted((s, e['verification_record']['path'], e['verification_record']['sha256']) for s, e in res['engineering'].items())
        listed = sorted((v['session'], v['path'], v['sha256']) for v in meta.get('verification_records', []))
        require(listed == expected, f'Unit sidecar does not list exactly the sessions of its RESULT.json: {domain}/{family}')
    with np.load(npz, allow_pickle=False) as z:
        u = unit_from_arrays(z, family, domain)
    require(u['worlds'] == meta['worlds'], 'Unit worlds differ from the sidecar')
    return u, dict(path=A.rel(npz), sha256=meta['unit_sha256'], sidecar=dict(path=A.rel(side), sha256=file_sha(side)))


# ---------------------------------------------------------------- extraction from the verified exports

def _verification(result, session):
    vr = result['engineering'][session]['verification_record']
    path = Path(vr['path'])
    path = path if path.is_absolute() else ROOT / path
    require(file_sha(path) == vr['sha256'], 'Verification record changed: ' + session)
    return path


def load_wikipedia(family, result):
    """The frozen analysis' own steps: frozen inputs, world inputs, both sessions verified, losses of every model."""
    plan, freeze = A.verify_frozen()
    freeze_utc = A.utc(freeze['created_utc'])
    d = A.M.design()
    W = {w: A.world_inputs(w, d) for w in A.WORLDS}
    preds = {}
    for session in (f'{family}_old', f'{family}_new'):
        run, vrec = A.session_run(session, _verification(result, session), freeze)
        jobs, recs, pr = A.verify_session(session, run, d, W, freeze_utc, A.utc(vrec['jobs_completed_utc']))
        preds.update(pr)
    L = {w: {m: A.losses_of(p, W[w]) for m, p in A.world_models(family, w, preds).items() if p is not None} for w in A.WORLDS}
    return list(A.WORLDS), W, L


def load_station(domain, family, result):
    """The frozen station analysis' own steps (analyze_tpami_domain_v01.analyze up to the losses)."""
    import analyze_tpami_domain_v01 as DA
    plan, freeze, wiki_freeze = DA.verify_frozen()
    freeze_utc = A.utc(freeze['created_utc'])
    d = DA.M.design()
    dom = DA.domain_inputs(domain, d)
    worlds = list(dom['worlds'])
    W = {w: DA.world_inputs(w, dom) for w in worlds}
    preds = {}
    for session in DA.session_names(family, domain, len(worlds)):
        run, vrec = DA.session_run(session, domain, _verification(result, session), freeze, dom)
        jobs, recs, pr = DA.verify_session(session, run, d, W, dom, freeze_utc, A.utc(vrec['jobs_completed_utc']), vrec['gpu'])
        preds.update(pr)
    L = {w: {m: DA.losses_of(p, W[w]) for m, p in DA.world_models(family, domain, w, W[w], preds).items() if p is not None}
         for w in worlds}
    return worlds, W, L


def build_unit(family, domain, worlds, W, L):
    n = len(worlds)
    loss = {m: np.full((n, 64), np.nan) for m in MODELS}
    for i, w in enumerate(worlds):
        for m in MODELS:
            if m in L[w]:
                v = np.asarray(L[w][m][METRIC], dtype=np.float64)[0]
                require(v.shape == (64,) and np.isfinite(v).all(), f'Pre-period loss not finite: {w} {m}')
                loss[m][i] = v
    return validate_unit(dict(
        family=family, domain=domain, worlds=list(worlds), local=np.array([int(W[w]['w']) for w in worlds], dtype=np.int64),
        strata=np.stack([np.asarray(W[w]['strata'], dtype=np.int64) for w in worlds]),
        masks={p: np.stack([np.asarray(W[w]['masks'][p], dtype=np.int8) for w in worlds]) for p in POLICIES},
        corr=np.stack([np.asarray(W[w]['corr'], dtype=np.float64) for w in worlds]),
        sim_bin=np.array([W[w]['sim_bin'] for w in worlds], dtype=np.float64), loss=loss))


def record_values(u, i, p):
    """Per-world quantities of the frozen scorer's record (pre period, overall scope) from the unit table; uses C."""
    z = u['masks'][p][i]
    Y, Y0, F = u['loss'][p][i], u['loss']['C'][i], u['loss']['F'][i]
    E, U, sib, far = split(z)
    delta, D, Phi = Y - Y0, Y - F, Y0 - F
    tau, sX = gm(delta, E), gm(delta, U)
    G, bG = gm(D, E) - gm(D, U), gm(Phi, E) - gm(Phi, U)
    magnitude = max(float(np.max(np.abs(np.stack([Y, Y0, F])))), 1.0)
    require(abs((G - bG) - (tau - sX)) <= REL_TOL * magnitude, 'Identity Ghat - beta_G = tau - sigma_X failed')
    return dict(tau=tau, sigma_X=sX, Ghat=G, bG=bG, sigma_sib=S.optional_mean(delta, sib, STRATA),
                sigma_far=S.optional_mean(delta, far, STRATA), n_exposed=int(E.sum()), n_sib=int(sib.sum()), n_far=int(far.sum()))


CHECKED = ('tau', 'sigma_X', 'Ghat', 'bG', 'sigma_sib', 'sigma_far', 'n_exposed', 'n_sib', 'n_far')


def parse_records(text):
    import analyze_tpami_domain_v01 as DA
    return [DA.parse_row(r) for r in csv.DictReader(io.StringIO(text))]


def cross_check(u, rows):
    """Every policy record of every world (metric scaled_mae, scope overall) against the unit table: defined exactly when
    F, C and the policy model are finite, and every checked quantity equal within REL_TOL."""
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    inc, worst, n = inclusion(u), 0.0, 0
    for i, w in enumerate(u['worlds']):
        for p in POLICIES:
            r = by_key.get((w, METRIC, p, 'overall'))
            require(r is not None, f'Record missing: {w} {p}')
            require(bool(r['defined']) == bool(inc[p][i]), f'Record defined differently from the unit table: {w} {p}')
            if not inc[p][i]:
                continue
            mine = record_values(u, i, p)
            for q in CHECKED:
                a, b = mine[q], r.get(q)
                require((a is None) == (b is None), f'Record quantity defined differently: {w} {p} {q}')
                if a is None:
                    continue
                dev = abs(float(a) - float(b)) / max(1.0, abs(float(b)))
                require(dev <= REL_TOL, f'Record quantity differs: {w} {p} {q}')
                worst, n = max(worst, dev), n + 1
    return dict(values_checked=n, max_relative_difference=worst)


def extract(domain, family, units_root=None):
    require(domain in DOMAINS and family in FAMILIES, 'Unknown domain or family')
    units_root = Path(units_root) if units_root is not None else UNITS_ROOT
    require(units_root == UNITS_ROOT or TEST_MODE, 'Another units folder is accepted only in the test mode')
    frozen = verify_frozen()                 # unit tables are read with the frozen script (None in the test mode)
    npz, side = unit_paths(units_root, domain, family)
    require(not npz.exists() and not side.exists(), 'The unit table is written once; it exists: ' + str(npz))
    res_path, rec_path = EVIDENCE[domain] / family / 'RESULT.json', EVIDENCE[domain] / family / 'RECORDS.csv'
    result = json.loads(res_path.read_text())
    require(result['status'] == STATUS[domain] and result['family'] == family and result.get('domain', 'wikipedia') == domain,
            'Analysis output of another status, family or domain')
    worlds, W, L = load_wikipedia(family, result) if domain == 'wikipedia' else load_station(domain, family, result)
    u = build_unit(family, domain, worlds, W, L)
    rec_text = rec_path.read_text()
    check = cross_check(u, parse_records(rec_text))
    buf = io.BytesIO()
    np.savez(buf, **unit_arrays(u))
    data = buf.getvalue()
    inc = inclusion(u)
    meta = dict(status=UNIT_STATUS, test_mode=bool(TEST_MODE), domain=domain, family=family, created_utc=now(),
                script_sha256=file_sha(__file__), unit_sha256=hashlib.sha256(data).hexdigest(), worlds=u['worlds'],
                W=len(u['worlds']), metric=METRIC, period='pre', models=list(MODELS), policies=list(POLICIES),
                worlds_included={p: int(inc[p].sum()) for p in POLICIES},
                analysis_result=dict(path=A.rel(res_path), sha256=file_sha(res_path)),
                records_csv=dict(path=A.rel(rec_path), sha256=hashlib.sha256(rec_text.encode()).hexdigest()),
                verification_records=[dict(session=s, path=e['verification_record']['path'], sha256=e['verification_record']['sha256'])
                                      for s, e in result['engineering'].items()],
                check_against_records=check, freeze_record=frozen)
    npz.parent.mkdir(parents=True, exist_ok=True)
    with open(npz, 'xb') as f:
        f.write(data)
    with open(side, 'x') as f:
        f.write(json.dumps(meta, indent=1) + '\n')
    return meta


# ---------------------------------------------------------------- calibration (units seen whole)

def calibration(u, group):
    """Unit-level means pooled over the unit's records of the group: delta of the exposed and of the sibling units per
    similarity bin, of the far units overall; support per bin; the pooled lambda_X = sigma_X / tau (ratio of means)."""
    inc = inclusion(u)
    vals = dict(E=[[] for _ in range(3)], sib=[[] for _ in range(3)], far=[])
    taus, sXs = [], []
    for i, p in records_of(inc, group):
        z = u['masks'][p][i]
        delta = u['loss'][p][i] - u['loss']['C'][i]
        bins = unit_bins(u['sim_bin'][i])
        E, U, sib, far = split(z)
        for b in range(3):
            vals['E'][b].extend(delta[E & (bins == b)])
            vals['sib'][b].extend(delta[sib & (bins == b)])
        vals['far'].extend(delta[far])
        taus.append(gm(delta, E))
        sXs.append(gm(delta, U))
    mean = lambda v: math.fsum(float(x) for x in v) / len(v) if v else None
    nE, nS = [len(v) for v in vals['E']], [len(v) for v in vals['sib']]
    tau_m = mean(taus) if taus else None
    lam = None if not taus or tau_m == 0 else mean(sXs) / tau_m
    return dict(records=len(taus), tau=[mean(v) for v in vals['E']], sib=[mean(v) for v in vals['sib']], far=mean(vals['far']),
                n_exposed=nE, n_sib=nS, n_far=len(vals['far']),
                support=np.array([nE[b] >= MIN_SUPPORT and nS[b] >= MIN_SUPPORT for b in range(3)]), lambda_X=num(lam))


def transfer(cal, comp, need):
    """lambda-hat of one calibration unit for held-out counts comp (..., 7): the sibling means and the far mean weighted
    by the held-out sibling and far counts over the exposed means weighted by the held-out exposed counts; needed bins only."""
    comp = np.asarray(comp, dtype=np.float64)
    nE, nS, nF = comp[..., 0:3], comp[..., 3:6], comp[..., 6]
    t = np.array([cal['tau'][b] if need[b] else 0.0 for b in range(3)])
    s = np.array([cal['sib'][b] if need[b] else 0.0 for b in range(3)])
    f = cal['far'] if cal['far'] is not None else 0.0
    with np.errstate(invalid='ignore', divide='ignore'):
        lam = (((nS * s).sum(axis=-1) + nF * f) / (nS.sum(axis=-1) + nF)) / ((nE * t).sum(axis=-1) / nE.sum(axis=-1))
    return lam


def cd_core(g, gi, comp, cals, n_worlds=None):
    """C on one audit (unit-pooled, with its number of distinct worlds, or one world): support, transferred ratios,
    interval, refusals and the two baselines."""
    comp = np.asarray(comp)
    need = (comp[0:3] > 0) | (comp[3:6] > 0)
    support = {BINS[b]: int(sum(bool(c['support'][b]) for _, c in cals)) for b in range(3) if need[b]}
    lam = {}
    for name, c in cals:
        ok = all(c['support'][b] for b in range(3) if need[b]) and (comp[6] == 0 or c['far'] is not None)
        v = float(transfer(c, comp, need)) if ok else None
        lam[name] = v if v is not None and math.isfinite(v) else None
    usable = [v for v in lam.values() if v is not None]
    reasons = [f'bin {k}: {n} supporting calibration units' for k, n in support.items() if n < MIN_CALIBRATION]
    if len(usable) < MIN_CALIBRATION:
        reasons.append(f'{len(usable)} calibration units with a transferred ratio')
    lo, hi = (min(usable), max(usable)) if usable else (None, None)
    if hi is not None and hi >= C_REFUSE:
        reasons.append('lambda_hi >= 1')
    if gi is None:
        reasons.append('no interval for Ghat')
    if n_worlds is not None and n_worlds < MIN_WORLDS:
        reasons.append(f'{n_worlds} world(s) for the world bootstrap (at least {MIN_WORLDS})')
    lx = [c['lambda_X'] for _, c in cals if c['lambda_X'] is not None]
    b_ok = gi is not None and len(lx) >= MIN_CALIBRATION and max(lx) < C_REFUSE
    return dict(Ghat=g, Ghat_interval=gi, composition=[int(x) for x in comp], needed_bins=[BINS[b] for b in range(3) if need[b]],
                support=support, lambda_c=lam, lambda_lo=lo, lambda_hi=hi, refused=bool(reasons), reasons=reasons,
                interval=None if reasons else corners(gi, lo, hi), baseline_a=gi,
                baseline_b_lambda=[min(lx), max(lx)] if lx else None, baseline_b=corners(gi, min(lx), max(lx)) if b_ok else None,
                _need=need)


def d_core(c, unit_pooled):
    """D from the output of C: tau-hat = Ghat / (1 - mean lambda-hat); refusals; baselines."""
    reasons = ['C refused'] if c['refused'] else []
    if c['lambda_hi'] is not None and c['lambda_hi'] >= D_REFUSE:
        reasons.append('lambda_hi >= 0.5')
    gi = c['Ghat_interval']
    if unit_pooled and gi is not None and gi[0] <= 0.0 <= gi[1]:
        reasons.append('Ghat interval contains 0')
    usable = [v for v in c['lambda_c'].values() if v is not None]
    lam = fmean(usable) if usable else None
    lx = [v for v in c['_lambda_X'] if v is not None]
    lxm = fmean(lx) if lx else None
    return dict(refused=bool(reasons), reasons=reasons, lambda_bar=lam,
                tau_hat=c['Ghat'] / (1.0 - lam) if not reasons and lam is not None and lam < 1.0 else None,   # none when D refuses
                baseline_a=c['Ghat'], baseline_b_lambda=lxm,
                baseline_b=c['Ghat'] / (1.0 - lxm) if lxm is not None and lxm < 1.0 else None)


# ---------------------------------------------------------------- the methods (visible inputs only)

def ghat(vu, i, p):
    z = vu['masks'][p][i]
    D = vu['loss'][p][i] - vu['loss']['F'][i]
    return gm(D, z == 1) - gm(D, z == 0)


def method_C(vu, inc, group, cals, index):
    """Unit-pooled C: Ghat over the unit's records, its world-bootstrap interval, the held-out composition summed over the
    records, then cd_core. Keeps the per-world arrays for the bootstrap of D."""
    W = len(vu['worlds'])
    recs = records_of(inc, group)
    require(recs, 'No world of the unit has the models of the group')
    G = {r: ghat(vu, *r) for r in recs}
    sums, counts, comp_w = np.zeros((W, 1, 1)), np.zeros((W, 1)), np.zeros((W, 7), dtype=np.int64)
    for (i, p), v in G.items():
        sums[i, 0, 0] += v
        counts[i, 0] += 1
        comp_w[i] += composition(vu['masks'][p][i], unit_bins(vu['sim_bin'][i]))
    gd = ivl(A.pooled_draws(sums, counts, index)[:, 0])
    n_worlds = len({i for i, _ in recs})
    c = cd_core(fmean(G.values()), gd['interval'], comp_w.sum(axis=0), cals, n_worlds)
    c.update(records=len(recs), worlds=n_worlds, Ghat_interval_draws=dict(valid=gd['draws_valid'], dropped=gd['draws_dropped']),
             _arrays=(sums, counts, comp_w), _index=index,
             _cals=[(n, cal) for n, cal in cals if c['lambda_c'][n] is not None], _lambda_X=[cal['lambda_X'] for _, cal in cals])
    return c


def method_D(c):
    return d_core(c, unit_pooled=True)


def d_draws(c, d):
    """Per world-bootstrap draw: Ghat, tau-hat_D (the held-out composition of the draw; calibration means fixed) and the
    no-similarity correction (baseline b)."""
    sums, counts, comp_w = c['_arrays']
    index = c['_index']
    G = A.pooled_draws(sums, counts, index)[:, 0]
    comp = comp_w[index].sum(axis=1)
    lams = [transfer(cal, comp, c['_need']) for _, cal in c['_cals']]
    tau_hat = G / (1.0 - np.mean(lams, axis=0)) if lams else np.full(G.shape, np.nan)
    lb = d['baseline_b_lambda']
    return dict(Ghat=G, tau_hat=tau_hat, baseline_b=G / (1.0 - lb) if lb is not None and lb < 1.0 else np.full(G.shape, np.nan))


def controls(z, corr):
    """B's control units of one world: far units whose largest similarity to an exposed non-sibling unit is below CONTROL_R
    (the frozen far covariate, A.far_covariates)."""
    E, _, _, far = split(z)
    exposed = np.flatnonzero(E)
    K = np.zeros(64, dtype=bool)
    for u in np.flatnonzero(far):
        K[u] = max(float(corr[u, j]) for j in exposed if j != S.TWIN[u]) < CONTROL_R
    return K


def method_B(vu, inc_p, p):
    """Per world: controls, answer (at least MIN_CONTROLS controls and one in every stratum), Ghat_B = g(D, E) - g(D, K) and
    the baseline Ghat on the same world. The unit answers when at least half of its worlds answer."""
    require(p in B_POLICIES, 'B needs a policy with far units: ' + p)
    rows = []
    for i in range(len(vu['worlds'])):
        if not inc_p[i]:
            continue
        z = vu['masks'][p][i]
        D = vu['loss'][p][i] - vu['loss']['F'][i]
        K = controls(z, vu['corr'][i])
        per = [int((K & (S.STRATA_LAYOUT == k)).sum()) for k in STRATA]
        ans = int(K.sum()) >= MIN_CONTROLS and min(per) >= 1
        G = gm(D, z == 1) - gm(D, z == 0)
        rows.append(dict(i=i, world=vu['worlds'][i], controls=int(K.sum()), controls_per_stratum=per, answered=ans,
                         Ghat_B=gm(D, z == 1) - gm(D, K) if ans else None, Ghat=G))
    n_ans = sum(r['answered'] for r in rows)
    return dict(policy=p, worlds=rows, worlds_included=len(rows), worlds_answering=n_ans,
                refused=len(rows) == 0 or 2 * n_ans < len(rows))


def method_A(vu, inc_a):
    """Per world: the complementary comparison Ghat_pair = (1/2)[g(Y_Z - Y_Zc, E) - g(Y_Z - Y_Zc, U)] (groups by the Z mask;
    no reference model) and the baseline Ghat_Z of the single training."""
    rows = []
    for i in range(len(vu['worlds'])):
        if not inc_a[i]:
            continue
        z = vu['masks']['Z'][i]
        d = vu['loss']['Z'][i] - vu['loss']['Z_complement'][i]
        rows.append(dict(i=i, world=vu['worlds'][i], Ghat_pair=0.5 * (gm(d, z == 1) - gm(d, z == 0)), Ghat_Z=ghat(vu, i, 'Z')))
    return dict(worlds=rows)


# ---------------------------------------------------------------- per-world audits (one training)

def pair_layout(z):
    """Per stratum: exposed and sibling member of each selected pair, pair ids of the unselected pairs (pair order)."""
    out = []
    for s in STRATA:
        e, sib, uns = [], [], []
        for q in range(8 * s, 8 * s + 8):
            a, b = 2 * q, 2 * q + 1
            if z[a] + z[b] == 1:
                e.append(a if z[a] == 1 else b)
                sib.append(b if z[a] == 1 else a)
            else:
                uns.append(q)
        out.append((np.array(e, dtype=np.int64), np.array(sib, dtype=np.int64), np.array(uns, dtype=np.int64)))
    return out


def pair_positions(domain, position, group, layouts):
    """Stratified pair bootstrap of one world (its position in the domain's world list): per stratum, positions drawn with
    replacement among the selected pairs and among the unselected pairs, shared by the policies of the group and by the
    four families."""
    sizes = [(len(l[0]), len(l[2])) for l in layouts[0]]
    require(all([(len(l[0]), len(l[2])) for l in lay] == sizes for lay in layouts), 'Policies of a group with different pair layouts')
    rng = np.random.default_rng(np.random.SeedSequence([KEY, PAIR_KEY, DOMAIN_CODE[domain], int(position), GROUP_CODE[group]]))
    return [(rng.integers(0, ns, size=(DRAWS, ns)) if ns else None, rng.integers(0, nu, size=(DRAWS, nu)) if nu else None)
            for ns, nu in sizes]


def ghat_pair_draws(D, layout, positions):
    e_means, u_means = [], []
    for (e, sib, uns), (ps, pu) in zip(layout, positions):
        n = len(e) + 2 * len(uns)
        e_means.append(D[e[ps]].mean(axis=1))
        u = D[sib[ps]].sum(axis=1)
        if pu is not None:
            u = u + D[2 * uns[pu]].sum(axis=1) + D[2 * uns[pu] + 1].sum(axis=1)
        u_means.append(u / n)
    return np.mean(e_means, axis=0) - np.mean(u_means, axis=0)


def world_ghat(vu, inc, group, domain):
    """Per world of the unit: Ghat (mean over the group's records of the world), its pair-bootstrap interval and the
    composition."""
    out = {}
    for i in range(len(vu['worlds'])):
        pols = [p for p in GROUPS[group] if inc[p][i]]
        if not pols:
            continue
        lays = [pair_layout(vu['masks'][p][i]) for p in pols]
        pos = pair_positions(domain, i, group, lays)
        draws = np.mean([ghat_pair_draws(vu['loss'][p][i] - vu['loss']['F'][i], lay, pos) for p, lay in zip(pols, lays)], axis=0)
        bins = unit_bins(vu['sim_bin'][i])
        out[i] = dict(Ghat=fmean([ghat(vu, i, p) for p in pols]), interval=interval(draws)[0],
                      comp=np.sum([composition(vu['masks'][p][i], bins) for p in pols], axis=0))
    return out


def per_world_cd(wg, cals):
    out = {}
    for i, g in wg.items():
        c = cd_core(g['Ghat'], g['interval'], g['comp'], cals)
        c['_lambda_X'] = [cal['lambda_X'] for _, cal in cals]
        out[i] = (c, d_core(c, unit_pooled=False))
    return out


# ---------------------------------------------------------------- truth and scoring (after the methods return)

def pooled_truth(u, inc, group, index):
    recs = records_of(inc, group)
    vals = {r: record_values(u, *r) for r in recs}
    W, Q = len(u['worlds']), ('tau', 'sigma_X', 'bG', 'Ghat')
    sums, counts = np.zeros((W, 1, len(Q))), np.zeros((W, 1))
    per_world = {}
    for (i, p), v in vals.items():
        sums[i, 0] += [v[q] for q in Q]
        counts[i, 0] += 1
        per_world.setdefault(i, []).append(v['tau'])
    point = {q: fmean(v[q] for v in vals.values()) for q in Q}
    draws = A.pooled_draws(sums, counts, index)
    point['lambda_X'] = point['sigma_X'] / point['tau'] if point['tau'] != 0 else None
    return dict(point=point, draws={q: draws[:, k] for k, q in enumerate(Q)}, tau_world={i: fmean(t) for i, t in per_world.items()})


def rel_err(est, tau):
    return None if est is None or tau == 0 else (est - tau) / abs(tau)


def err_draws(est, tau):
    with np.errstate(invalid='ignore', divide='ignore'):
        out = (est - tau) / np.abs(tau)
    out[~np.isfinite(out)] = np.nan
    return out


def score_C(c, t):
    """Coverage needs no division and stays defined when tau is 0; the relative width is undefined then."""
    tau = t['point']['tau']
    cov = lambda iv: None if iv is None else bool(iv[0] <= tau <= iv[1])
    width = lambda iv: None if iv is None else ratio(iv[1] - iv[0], abs(tau))
    return dict(tau=tau, answered=not c['refused'], covered=cov(c['interval']), relative_width=width(c['interval']),
                baseline_a_covered=cov(c['baseline_a']), baseline_a_relative_width=width(c['baseline_a']),
                baseline_b_covered=cov(c['baseline_b']), baseline_b_relative_width=width(c['baseline_b']))


def score_D(d, c, t):
    """Errors of D and of its baselines: signed on the loss scale (estimate - tau), absolute (its size) and relative
    ((estimate - tau)/|tau|, undefined with every interval of it when tau is 0). When D refuses, its estimate, errors and
    error intervals stay empty. When D answers: the per-draw errors (same world draws for estimate and truth) and the signed
    after-scoring decomposition tau-hat - tau = (tau*lambda-bar - sigma_X)/(1 - lambda-bar) + beta_G/(1 - lambda-bar),
    i.e. tau(lambda-bar - lambda_X)/(1 - lambda-bar) + beta_G/(1 - lambda-bar)."""
    p = t['point']
    tau = p['tau']
    dd = d_draws(c, d)
    td = t['draws']['tau']
    draws = dict(D=np.full(td.shape, np.nan), a=err_draws(dd['Ghat'], td), b=err_draws(dd['baseline_b'], td))
    signed = lambda est: None if est is None else est - tau
    size = lambda est: None if est is None else abs(est - tau)
    out = dict(tau=tau, lambda_X=p['lambda_X'], beta_G=p['bG'], answered=not d['refused'], error=None, error_signed=None, error_abs=None,
               error_baseline_a=rel_err(d['baseline_a'], tau), error_signed_baseline_a=signed(d['baseline_a']),
               error_abs_baseline_a=size(d['baseline_a']), error_baseline_b=rel_err(d['baseline_b'], tau),
               error_signed_baseline_b=signed(d['baseline_b']), error_abs_baseline_b=size(d['baseline_b']),
               error_interval_baseline_a=ivl(draws['a']) if tau != 0 else None)
    if d['refused'] or d['tau_hat'] is None:
        return out, draws
    lam = d['lambda_bar']
    t1 = (tau * lam - p['sigma_X']) / (1.0 - lam)
    t2 = p['bG'] / (1.0 - lam)
    require(abs(t1 + t2 - (d['tau_hat'] - tau)) <= 1e-9 * max(1.0, abs(tau), abs(d['tau_hat'])), 'Error decomposition failed')
    draws['D'] = err_draws(dd['tau_hat'], td)
    out.update(error_signed=signed(d['tau_hat']), error_abs=size(d['tau_hat']), error=rel_err(d['tau_hat'], tau),
               error_signed_from_lambda_transfer=t1, error_signed_from_background=t2,
               error_from_lambda_transfer=ratio(t1, abs(tau)), error_from_background=ratio(t2, abs(tau)))
    out['relative_error_defined'] = out['error'] is not None and out['error_baseline_a'] is not None
    out['error_interval'] = ivl(draws['D']) if out['relative_error_defined'] else None
    if out['relative_error_defined']:
        out['degradation'] = abs(out['error']) - abs(out['error_baseline_a'])
        out['degraded'] = out['degradation'] > DEGRADATION
        out['abs_error_difference'] = ivl(np.abs(draws['D']) - np.abs(draws['a']))
    return out, draws


def score_B(b, u, inc_p, index):
    """B and its baseline on the same answering worlds: pooled Ghat_B, Ghat and tau; signed, absolute and relative errors
    (relative undefined, with its interval, when tau is 0); with at least MIN_WORLDS answering worlds and defined relative
    errors, the world bootstrap of |error_B| - |error_baseline|. A family reduces the bias when B answers, both relative
    errors are defined, |error_B| < |error_baseline| and the upper end of that interval is below 0."""
    rows = [r for r in b['worlds'] if r['answered']]
    out = dict(refused=b['refused'], worlds_included=b['worlds_included'], worlds_answering=b['worlds_answering'],
               reduces_bias=False, abs_error_difference=None)
    if not rows:
        out['note'] = 'no answering world'
        return out, None
    W = len(u['worlds'])
    tau_w = {r['i']: record_values(u, r['i'], b['policy'])['tau'] for r in rows}
    gb, g, tau = (fmean(v) for v in ([r['Ghat_B'] for r in rows], [r['Ghat'] for r in rows], list(tau_w.values())))
    out.update(Ghat_B=gb, Ghat=g, tau=tau, error_signed_B=gb - tau, error_abs_B=abs(gb - tau), error_signed_baseline=g - tau,
               error_abs_baseline=abs(g - tau), error_B=rel_err(gb, tau), error_baseline=rel_err(g, tau))
    out['relative_error_defined'] = out['error_B'] is not None and out['error_baseline'] is not None
    if len(rows) < MIN_WORLDS:
        out['interval_reading'] = f'not evaluable: {len(rows)} answering world (at least {MIN_WORLDS})'
    elif out['relative_error_defined']:
        sums, counts = np.zeros((W, 1, 3)), np.zeros((W, 1))
        for r in rows:
            sums[r['i'], 0] = (r['Ghat_B'], r['Ghat'], tau_w[r['i']])
            counts[r['i'], 0] = 1
        dr = A.pooled_draws(sums, counts, index)
        out['abs_error_difference'] = ivl(np.abs(err_draws(dr[:, 0], dr[:, 2])) - np.abs(err_draws(dr[:, 1], dr[:, 2])))
    di = out['abs_error_difference']['interval'] if out['abs_error_difference'] else None
    out['reduces_bias'] = bool(not b['refused'] and out['relative_error_defined'] and abs(out['error_B']) < abs(out['error_baseline'])
                               and di is not None and di[1] < 0)
    scale = abs(fmean(record_values(u, i, b['policy'])['tau'] for i in range(W) if inc_p[i]))
    per_world = [dict(world=r['world'], controls=r['controls'], error_signed_B=r['Ghat_B'] - tau_w[r['i']],
                      error_abs_B=abs(r['Ghat_B'] - tau_w[r['i']]), error_signed_baseline=r['Ghat'] - tau_w[r['i']],
                      error_abs_baseline=abs(r['Ghat'] - tau_w[r['i']]), error_B=ratio(r['Ghat_B'] - tau_w[r['i']], scale),
                      error_baseline=ratio(r['Ghat'] - tau_w[r['i']], scale)) for r in rows]
    return out, per_world


def score_A(a, u, index):
    """Recovery Ghat_pair / tau_pair (undefined, with its interval, when the pooled tau_pair is 0; interval with at least
    MIN_WORLDS worlds), sign agreement per world (a world with tau_pair = 0 has no sign and counts as not agreeing), signed,
    absolute and relative errors (relative over the pooled |tau_pair| and |tau_Z|, undefined with their intervals when that
    is 0)."""
    rows = a['worlds']
    if not rows:
        return dict(worlds=0, all_signs_agree=False, note='no world with Z and Z_complement'), None
    W = len(u['worlds'])
    sums, counts, signs, per = np.zeros((W, 1, 4)), np.zeros((W, 1)), [], []
    for r in rows:
        vz, vc = record_values(u, r['i'], 'Z'), record_values(u, r['i'], 'Z_complement')
        tp, sxp = 0.5 * (vz['tau'] + vc['tau']), 0.5 * (vz['sigma_X'] + vc['sigma_X'])
        mag = max(1.0, abs(tp), abs(r['Ghat_pair']))
        require(abs((r['Ghat_pair'] - tp) + sxp) <= 1e-12 * mag, 'Complementary identity Ghat_pair - tau_pair = -sigma_X_pair failed')
        sums[r['i'], 0] = (r['Ghat_pair'], tp, r['Ghat_Z'], vz['tau'])
        counts[r['i'], 0] = 1
        signs.append(bool(tp != 0 and np.sign(r['Ghat_pair']) == np.sign(tp)))
        per.append((r['world'], r['Ghat_pair'], tp, r['Ghat_Z'], vz['tau']))
    p = [fmean(x[k] for x in per) for k in (1, 2, 3, 4)]
    errA = [ratio(x[1] - x[2], abs(p[1])) for x in per]
    errZ = [ratio(x[3] - x[4], abs(p[3])) for x in per]
    defined = all(e is not None for e in errA + errZ)
    out = dict(worlds=len(rows), Ghat_pair=p[0], tau_pair=p[1], recovery=ratio(p[0], p[1]), recovery_interval=None,
               worlds_sign_agree=int(sum(signs)), all_signs_agree=bool(all(signs)), Ghat_Z=p[2], tau_Z=p[3],
               error_signed_pair=p[0] - p[1], error_abs_pair=abs(p[0] - p[1]), error_signed_single_Z=p[2] - p[3],
               error_abs_single_Z=abs(p[2] - p[3]), relative_error_defined=defined,
               mean_abs_error_pair=fmean(abs(e) for e in errA) if defined else None,
               mean_abs_error_single_Z=fmean(abs(e) for e in errZ) if defined else None, abs_error_difference=None)
    if len(rows) < MIN_WORLDS:
        out['interval_reading'] = f'not evaluable: {len(rows)} world (at least {MIN_WORLDS})'
    else:
        dr = A.pooled_draws(sums, counts, index)
        if out['recovery'] is not None:
            with np.errstate(invalid='ignore', divide='ignore'):
                out['recovery_interval'] = ivl(dr[:, 0] / dr[:, 1])
        if defined:
            diff = np.full(W, np.nan)          # per world |error_pair| - |error_single_Z|; NaN for worlds left out
            for r, e, f in zip(rows, errA, errZ):
                diff[r['i']] = abs(e) - abs(f)
            dd = diff[index]
            ok = np.isfinite(dd)
            with np.errstate(invalid='ignore', divide='ignore'):
                out['abs_error_difference'] = ivl(np.where(ok, dd, 0.0).sum(axis=1) / ok.sum(axis=1))
    per_world = [dict(world=x[0], Ghat_pair=x[1], tau_pair=x[2], error_signed_pair=x[1] - x[2], error_abs_pair=abs(x[1] - x[2]),
                      error_pair=e, Ghat_Z=x[3], tau_Z=x[4], error_signed_single_Z=x[3] - x[4], error_abs_single_Z=abs(x[3] - x[4]),
                      error_single_Z=f) for x, e, f in zip(per, errA, errZ)]
    return out, per_world


def summarize_per_world(pw, u, inc, group, t):
    """Per-world C and D of one held-out unit. Relative errors and widths are over the unit-pooled |tau| (undefined when it
    is 0); coverage and absolute errors stay defined. A refusing D gives no estimate and no error."""
    scale = abs(t['point']['tau'])
    rows, cover, width, eD, eA, eB, refC, refD, undefined = [], [], [], [], [], [], 0, 0, 0
    for i, (c, d) in sorted(pw.items()):
        tau = t['tau_world'][i]
        covd = None if c['interval'] is None else bool(c['interval'][0] <= tau <= c['interval'][1])
        refC += c['refused']
        refD += d['refused']
        if not c['refused']:
            cover.append(covd)
            w = ratio(c['interval'][1] - c['interval'][0], scale)
            if w is not None:
                width.append(w)
        answered = not d['refused'] and d['tau_hat'] is not None
        row = dict(world=u['worlds'][i], tau=tau, Ghat=c['Ghat'], C_refused=c['refused'], C_reasons=c['reasons'], C_interval=c['interval'],
                   C_covered=covd, D_refused=d['refused'], D_reasons=d['reasons'], tau_hat=d['tau_hat'] if answered else None,
                   error_signed_D=d['tau_hat'] - tau if answered else None, error_abs_D=abs(d['tau_hat'] - tau) if answered else None,
                   error_D=ratio(d['tau_hat'] - tau, scale) if answered else None, error_signed_baseline_a=c['Ghat'] - tau,
                   error_abs_baseline_a=abs(c['Ghat'] - tau), error_baseline_a=ratio(c['Ghat'] - tau, scale),
                   error_baseline_b=None if d['baseline_b'] is None else ratio(d['baseline_b'] - tau, scale))
        if answered:
            if row['error_D'] is None or row['error_baseline_a'] is None:
                undefined += 1
            else:
                eD.append(row['error_D']); eA.append(row['error_baseline_a']); eB.append(row['error_baseline_b'])
        rows.append(row)
    n = len(rows)
    return dict(worlds=n, C_refused=refC, C_answering=n - refC, C_covered=int(sum(bool(x) for x in cover)),
                C_coverage_among_answering=(sum(bool(x) for x in cover) / len(cover)) if cover else None,
                C_coverage_refusal_as_miss=(sum(bool(x) for x in cover) / n) if n else None,
                C_mean_relative_width=fmean(width) if width else None, D_refused=refD, D_answering=n - refD,
                D_relative_error_undefined=undefined, D_mean_abs_error=fmean(abs(x) for x in eD) if eD else None,
                D_mean_abs_error_baseline_a=fmean(abs(x) for x in eA) if eA else None,
                D_mean_abs_error_baseline_b=fmean(abs(x) for x in eB) if eB and all(x is not None for x in eB) else None,
                D_worlds_degraded=int(sum(abs(x) > abs(y) + DEGRADATION for x, y in zip(eD, eA)))), rows


# ---------------------------------------------------------------- folds, readings, evaluation

def fold_list(domains):
    units = [(f, d) for d in domains for f in FAMILIES]
    out = [dict(kind='domain', name=d, held=[(f, d) for f in FAMILIES], cal=[v for v in units if v[1] != d],
                role='confirmatory' if d in STATIONS else 'exploratory') for d in domains]
    out += [dict(kind='unit', name=f'{f}:{d}', held=[(f, d)], cal=[v for v in units if v != (f, d)], role='descriptive') for f, d in units]
    out += [dict(kind='family', name=f, held=[(f, d) for d in domains], cal=[v for v in units if v[0] != f], role='descriptive')
            for f in FAMILIES]
    out += [dict(kind='same_family', name=f'{f}:{d}', held=[(f, d)], cal=[(f, e) for e in domains if e != d], role='descriptive')
            for f, d in units]
    return out


def world_index(domain, n_worlds):
    rng = np.random.default_rng(np.random.SeedSequence([KEY, WORLD_KEY, DOMAIN_CODE[domain]]))
    return rng.integers(0, n_worlds, size=(DRAWS, n_worlds))


def name_of(unit):
    return f'{unit[0]}:{unit[1]}'


def clean(x):
    """JSON form: private keys (leading underscore) dropped, numpy values converted, non-finite floats as null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items() if not str(k).startswith('_')}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return num(x)
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    return x


def fold_summary(res):
    """Counts over the held-out units of one fold and group (unit-pooled audits). D separates refusals from answers whose
    relative error is undefined (tau = 0)."""
    ev = [r for r in res.values() if 'C_method' in r]
    ans_c = [r for r in ev if not r['C_method']['refused']]
    ans_d = [r for r in ev if r['D']['answered']]
    dfn = [r for r in ans_d if r['D'].get('relative_error_defined')]
    return dict(units=len(res), not_evaluable=len(res) - len(ev), C_refused=len(ev) - len(ans_c),
                C_covered=sum(bool(r['C']['covered']) for r in ans_c), D_refused=len(ev) - len(ans_d), D_answering=len(ans_d),
                D_relative_error_undefined=len(ans_d) - len(dfn),
                D_mean_abs_error=fmean(abs(r['D']['error']) for r in dfn) if dfn else None,
                D_mean_abs_error_uncorrected=fmean(abs(r['D']['error_baseline_a']) for r in dfn) if dfn else None,
                D_degraded=sum(bool(r['D'].get('degraded')) for r in dfn))


def domain_reading(domain, A_res, B_res, CD_res, D_draws_by_family):
    """The readings fixed in the protocol for one held-out station domain (whole-domain fold, Z, unit-pooled; B with Q).
    D: a family that answers with an undefined relative error (tau = 0) is listed apart and is neither averaged nor counted
    toward the three answering families."""
    a = dict(established=all(A_res[f]['all_signs_agree'] and A_res[f]['worlds'] > 0 for f in FAMILIES),
             recovery={f: dict(point=A_res[f].get('recovery'), interval=A_res[f].get('recovery_interval')) for f in FAMILIES})
    b = dict(families_reducing_bias=[f for f in FAMILIES if B_res[f].get('reduces_bias')],
             interval_not_evaluable=[f for f in FAMILIES if B_res[f].get('interval_reading')],
             relative_error_undefined=[f for f in FAMILIES if B_res[f].get('relative_error_defined') is False])
    k = len(b['families_reducing_bias'])
    b['statement'] = f'{k} / 4 model families reduce the bias'
    ev = {f: 'C_method' in CD_res[f] for f in FAMILIES}          # a unit without a world of the group is not evaluable
    cres = {f: CD_res[f]['C'] for f in FAMILIES if ev[f]}
    ref_c = [f for f in FAMILIES if not ev[f] or CD_res[f]['C_method']['refused']]
    ans_c = [f for f in FAMILIES if f not in ref_c]
    c = dict(refusing=ref_c, covered={f: cres[f]['covered'] for f in ans_c},
             established=bool(ans_c) and all(cres[f]['covered'] for f in ans_c) and len(ref_c) <= MAX_REFUSALS_C,
             relative_width={f: cres[f]['relative_width'] for f in ans_c})
    answered = [f for f in FAMILIES if ev[f] and CD_res[f]['D']['answered']]
    ans_d = [f for f in answered if CD_res[f]['D'].get('relative_error_defined')]
    dres = dict(answering=ans_d, answering_relative_error_undefined=[f for f in answered if f not in ans_d],
                refusing={f: (CD_res[f]['D_method']['reasons'] if ev[f] else ['not evaluable']) for f in FAMILIES if f not in answered})
    if ans_d:
        mD = fmean(abs(CD_res[f]['D']['error']) for f in ans_d)
        mA = fmean(abs(CD_res[f]['D']['error_baseline_a']) for f in ans_d)
        diff = ivl(np.mean([np.abs(D_draws_by_family[f]['D']) - np.abs(D_draws_by_family[f]['a']) for f in ans_d], axis=0))
        worst = max(CD_res[f]['D']['degradation'] for f in ans_d)
        di = diff['interval']
        dres.update(mean_abs_error=mD, mean_abs_error_uncorrected=mA, difference=mD - mA, difference_interval=diff,
                    max_degradation=worst, degraded=[f for f in ans_d if CD_res[f]['D']['degraded']],
                    established=len(ans_d) >= MIN_FAMILIES_D and mD < mA and di is not None and di[1] < 0 and worst <= DEGRADATION)
    else:
        dres['established'] = False
    return dict(domain=domain, A=a, B=b, C=c, D=dres)


def domains_in_force():
    """Wikipedia and the station domains of the evaluation (scripts/station_domains_v02.evaluation_domains). Until the
    second attempt of the station domains has started: those that continue under the single-domain rule (both when the
    amendment is not in force; by the checked gate record when it is; none in cases C and both_stopped). Once it has
    started: every station domain must be decided, admitted or stopped, otherwise the evaluation does not run; the
    admitted ones enter, and without one the evaluation is descriptive on Wikipedia only. A record that fails its checks
    refuses."""
    if TEST_MODE and DOMAINS_OVERRIDE is not None:
        return tuple(DOMAINS_OVERRIDE), dict(test_override=True)
    import station_domains_v02 as DS
    cont, rule = DS.evaluation_domains(ROOT)
    return ('wikipedia',) + tuple(d for d in STATIONS if d in cont), rule


def template_sha(root):
    """SHA-256 of the station analysis script with its PLAN_SHA line in the draft form, and the station-run freeze that filled
    the line (None while it is the draft). The station-run freeze replaces that one line (scripts/freeze_tpami_domain_runs_v01.py).
    The draft line is accepted only while no station-run freeze record exists; once the record exists the line must be filled
    with the plan SHA-256 of the record, whose analysis_script_sha256 must be the file as it is and whose plan must be the plan
    file as it is."""
    root = Path(root)
    text = (root / TEMPLATED).read_bytes().decode('utf-8')
    lines = text.splitlines(keepends=True)
    hits = [i for i, l in enumerate(lines) if l.startswith('PLAN_SHA = ')]
    require(len(hits) == 1, 'Expected one PLAN_SHA line in ' + TEMPLATED)
    station = None
    frozen_station = (root / STATION_RECORD).is_file()
    if lines[hits[0]] == PLAN_DRAFT_LINE:      # the draft line only while no station-run freeze record exists
        require(not frozen_station, 'The station-run freeze record exists but the station analysis script has the draft PLAN_SHA line')
    else:
        m = PLAN_FROZEN_LINE.match(lines[hits[0]])
        require(m is not None, 'PLAN_SHA line of an unexpected form in ' + TEMPLATED)
        require(frozen_station, 'PLAN_SHA filled without a station-run freeze record')
        rec = json.loads((root / STATION_RECORD).read_text())
        require(rec['plan_sha256'] == m.group(1) == file_sha(root / STATION_PLAN) and rec['analysis_script_sha256'] == file_sha(root / TEMPLATED),
                'Station analysis script or plan differs from the station-run freeze record')
        lines[hits[0]] = PLAN_DRAFT_LINE
        station = dict(path=STATION_RECORD, sha256=file_sha(root / STATION_RECORD), plan_sha256=m.group(1))
    return hashlib.sha256(''.join(lines).encode('utf-8')).hexdigest(), station


def verify_frozen(root=None):
    """The frozen protocol JSON, this script and the frozen modules it imports equal the freeze record; the station analysis
    script equals its template once its PLAN_SHA line is put back in the draft form (template_sha). Skipped in the test mode
    unless a root is given."""
    if TEST_MODE and root is None:
        return None
    root = Path(root) if root is not None else ROOT
    record = root / RECORD_REL
    require(record.is_file(), 'The evaluation protocol is not frozen: ' + RECORD_REL)
    fr = json.loads(record.read_text())
    require(fr['protocol']['sha256'] == file_sha(root / PROTOCOL_REL) and fr['script']['sha256'] == file_sha(root / SCRIPT_REL),
            'Protocol or evaluation script differs from the freeze record')
    require(json.loads((root / PROTOCOL_REL).read_text())['status'].startswith('frozen'), 'The protocol is not frozen')
    deps = fr.get('dependencies', {})
    tsha, station = template_sha(root)
    current = {p: tsha if p == TEMPLATED else file_sha(root / p) for p in DEPENDENCIES}
    changed = [p for p in DEPENDENCIES if deps.get(p) != current[p]]
    require(not changed, 'Imported modules differ from the freeze record: ' + ', '.join(changed))
    return dict(path=RECORD_REL, sha256=file_sha(record), created_utc=fr['created_utc'], station_run_freeze=station)


def evaluate(units_root=None, out_dir=None):
    units_root = Path(units_root) if units_root is not None else UNITS_ROOT
    out_dir = Path(out_dir) if out_dir is not None else OUT_DIR
    require((units_root == UNITS_ROOT and out_dir == OUT_DIR) or TEST_MODE, 'Other folders are accepted only in the test mode')
    require(not out_dir.exists(), 'The evaluation runs once; the output folder exists: ' + str(out_dir))
    frozen = verify_frozen()
    domains, rule = domains_in_force()
    units, provenance = {}, {}
    for d in domains:
        for f in FAMILIES:
            units[(f, d)], provenance[name_of((f, d))] = load_unit(units_root, d, f)
        require(len({tuple(units[(f, d)]['worlds']) for f in FAMILIES}) == 1, 'Families of a domain with different worlds: ' + d)
    index = {d: world_index(d, len(units[(FAMILIES[0], d)]['worlds'])) for d in domains}
    inc = {k: inclusion(u) for k, u in units.items()}
    for k, u in units.items():
        provenance[name_of(k)]['worlds_included'] = {p: int(inc[k][p].sum()) for p in POLICIES}

    per_world_rows = []
    # A and B: no calibration
    A_out, B_out = {}, {p: {} for p in B_POLICIES}
    for d in domains:
        A_out[d] = {}
        for f in FAMILIES:
            u, i_ = units[(f, d)], inc[(f, d)]
            inc_a = i_['Z'] & i_['Z_complement']
            res, pw = score_A(method_A(visible(u), inc_a), u, index[d])
            A_out[d][f] = res
            per_world_rows += [dict(section='A', fold='', group='Z+Z_complement', family=f, domain=d, **r) for r in (pw or [])]
            for p in B_POLICIES:
                b = method_B(visible(u), i_[p], p)
                res, pw = score_B(b, u, i_[p], index[d])
                B_out[p].setdefault(d, {})[f] = dict(res, worlds=[{k: v for k, v in r.items() if k != 'i'} for r in b['worlds']])
                per_world_rows += [dict(section='B', fold='', group=p, family=f, domain=d, **r) for r in (pw or [])]
    # C and D: calibration units seen whole; held-out units through visible()
    cal_cache = {(k, g): calibration(u, g) for k, u in units.items() for g in CD_GROUPS}
    wg_cache = {(k, g): world_ghat(visible(u), inc[k], g, k[1]) for k, u in units.items() for g in CD_GROUPS}
    CD_out, readings, draws_for_readings = {}, {}, {}
    for fold in fold_list(domains):
        for g in CD_GROUPS:
            cals = [(name_of(c), cal_cache[(c, g)]) for c in fold['cal']]
            res = {}
            for k in fold['held']:
                u = units[k]
                if not records_of(inc[k], g):
                    res[name_of(k)] = dict(not_evaluable='no world with the models of the group')
                    continue
                vu = visible(u)
                c = method_C(vu, inc[k], g, cals, index[k[1]])
                dm = method_D(c)
                pw = per_world_cd(wg_cache[(k, g)], cals)
                t = pooled_truth(u, inc[k], g, index[k[1]])
                sd, dd = score_D(dm, c, t)
                summ, rows = summarize_per_world(pw, u, inc[k], g, t)
                res[name_of(k)] = dict(C_method=c, C=score_C(c, t), D_method=dm, D=sd, per_world=summ)
                per_world_rows += [dict(section='C/D', fold=f"{fold['kind']}:{fold['name']}", group=g, family=k[0], domain=k[1], **r)
                                   for r in rows]
                if fold['kind'] == 'domain' and g == 'Z':
                    draws_for_readings[k] = dd
            CD_out.setdefault(fold['kind'], {}).setdefault(fold['name'], dict(role=fold['role'], calibration=[name_of(c) for c in fold['cal']],
                                                                                groups={}, summary={}))
            CD_out[fold['kind']][fold['name']]['groups'][g] = res
            CD_out[fold['kind']][fold['name']]['summary'][g] = fold_summary(res)
    for d in domains:
        if d not in STATIONS:
            continue
        cd = {f: CD_out['domain'][d]['groups']['Z'][name_of((f, d))] for f in FAMILIES}
        readings[d] = domain_reading(d, A_out[d], B_out['Q'][d], cd, {f: draws_for_readings[(f, d)] for f in FAMILIES
                                                                     if (f, d) in draws_for_readings})
    result = dict(status=RESULT_STATUS + ('_test_mode' if TEST_MODE else ''), test_mode=bool(TEST_MODE), created_utc=now(),
                  protocol=dict(path=A.rel(PROTOCOL), sha256=file_sha(PROTOCOL) if PROTOCOL.is_file() else None),
                  script_sha256=file_sha(__file__), freeze_record=frozen, domains=list(domains), station_rule=rule,
                  constants=dict(control_r=CONTROL_R, min_controls=MIN_CONTROLS, min_support=MIN_SUPPORT, min_calibration=MIN_CALIBRATION,
                                 c_refuse=C_REFUSE, d_refuse=D_REFUSE, degradation=DEGRADATION, min_families_d=MIN_FAMILIES_D,
                                 max_refusals_c=MAX_REFUSALS_C, draws=DRAWS, world_seed=[KEY, WORLD_KEY, 'domain code'],
                                 pair_seed=[KEY, PAIR_KEY, 'domain code', 'world position', 'group code'], domain_code=DOMAIN_CODE,
                                 group_code=GROUP_CODE, bins=list(BINS)),
                  units=provenance, A=A_out, B=B_out, CD=CD_out, readings=readings)
    out_dir.mkdir(parents=True)
    (out_dir / 'RESULT.json').write_text(json.dumps(clean(result), indent=1, allow_nan=False) + '\n')
    (out_dir / 'PER_WORLD.csv').write_text(A.csv_text([clean(r) for r in per_world_rows]))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--extract', action='store_true')
    ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--domain', choices=DOMAINS)
    ap.add_argument('--family', choices=FAMILIES)
    ap.add_argument('--units-root', type=Path, help='test mode only')
    ap.add_argument('--out-dir', type=Path, help='test mode only')
    a = ap.parse_args(argv)
    require(a.extract != a.evaluate, 'Give exactly one of --extract and --evaluate')
    if a.extract:
        require(a.domain is not None and a.family is not None, '--extract needs --domain and --family')
        meta = extract(a.domain, a.family, a.units_root)
        print(json.dumps(dict(domain=a.domain, family=a.family, W=meta['W'], checked=meta['check_against_records'])))
    else:
        res = evaluate(a.units_root, a.out_dir)
        print(json.dumps(dict(status=res['status'], domains=res['domains'])))


if __name__ == '__main__':
    main()
