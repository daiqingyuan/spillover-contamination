"""Analysis of the TPAMI station domains (USGS daily streamflow, GHCN-Daily TMAX); one model family and domain per
invocation, plus a cross-family mode. Frozen-to-be: PLAN_SHA is written when the plan is frozen.

Plan: protocol/tpami_domain_analysis_plan_v01.json, to be frozen together with protocol/tpami_domain_runs_design_v01.json,
the domain runner and verifier and this script (protocol/tpami_domain_runs_freeze_record_v01.json). The plan applies the
frozen Wikipedia plan protocol/tpami_analysis_plan_v01.json to each station domain and adds the domain items: one batch
set 'all' of the domain's W worlds, the domain bootstrap key, the flag-masked metric, the C_sd control bridge, the
distance covariate, the world x cluster (spatial) bootstrap, GHCN hemispheres, the cross-domain quantities including the
ratio of tau to Wikipedia, and paired cross-family differences within a domain.

Reuse. The frozen per-world scorer (scripts/score_tpami_wiki_v01.py: record, validate_masks) is called unchanged, and so
are the pure helpers of the frozen Wikipedia analysis (scripts/analyze_tpami_main_wiki_v01.py): pooled_draws, pooled_point,
summarize_draws, ratio_values, ratio_point, unit_means, within_moments, within_slope, far_covariates, bin_index,
scopes_of, losses_of, block1_analysis, engineering (with driver_of), csv_text, fmean, num, utc, rel, max_or_none and its
constants (MEANS, RATIOS, CONTRASTS, BINS, TERTILES, SCOPES, GROUPS, KEPT_PRIMARY, DRAWS, CHECK_TOL). Every function that
depends on the Wikipedia layout (16 worlds in two batches of 8, i % 8 local indices, Block-1 paths, the batch sets block1,
batch2, all16, the C_py bridge) is mirrored here with the frozen arithmetic; its docstring names the frozen function and
what changed. The domain runner's own loaders (scripts/run_tpami_domain_v01.py: open_domain, world_meta, resolve,
load_policy, job_list) bind every world file to the pinned manifest exactly as for the runs.

Inputs: the domain verifier's records (scripts/verify_tpami_domain_session_v01.py) of the family's sessions
<family>_<domain>_a and, when W > 8, <family>_<domain>_b; the pinned formal worlds of the domain; the station coordinates
(and USGS huc8) of candidates.json of the formal acquisition, pinned by the domain-run design (input_pins); the family's
Wikipedia RESULT.json and DRAWS.npz of the frozen Wikipedia analysis (cross-domain tau ratio), pinned by the domain-run
freeze record (wikipedia_inputs). Outside the test mode the worlds must be pinned by the domain-run design and formal (as
the runner), and candidates.json and the Wikipedia files must equal their pins; TPAMI_PILOT_TEST=1 relaxes only these
rules (and accepts --worlds, --acquisition, --wiki-evidence), and the result is then marked as a test-mode result. Every
other check (freeze record, verification records, job records, prediction hashes) applies in both modes.
GPU (protocol/tpami_domains_gpu_amendment_v01.json): the GPU of a session is the one of its verification record and must
be one of the two allowed models; every job record of the session must name that GPU. The sessions of a family and
domain may have run on different models of the two; engineering.<session>.gpus reports the model of each session.

Outputs: evidence/tpami_domain_v01/<domain>/<family>/RESULT.json (with analysis_map), RECORDS.csv, DRAWS.npz and the
Block-1 tables BLOCK1_RECORDS.csv, BLOCK1_PAIRS.csv, BLOCK1_RECORDS_LAG1.csv, BLOCK1_PAIRS_LAG1.csv (listed in RESULT.json);
the cross-family mode writes evidence/tpami_domain_v01/<domain>/CROSS_FAMILY_v01.json. Descriptive only (no p-values).
Ambiguities of the plan and the literal readings taken are listed in PLAN_NOTES (also copied into every output).

Usage: python3 analyze_tpami_domain_v01.py --domain {usgs,ghcn} --family FAMILY --verification-a REC [--verification-b REC]
           [--out-dir DIR] [--worlds DIR --acquisition DIR --wiki-evidence DIR (test mode only)]
       python3 analyze_tpami_domain_v01.py cross-family --domain {usgs,ghcn} --families F1 F2 [...] [--metrics M ...] [--out FILE]
"""
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import argparse, csv, hashlib, io, json, math, platform, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_main_wiki_v01 as A   # frozen Wikipedia analysis: pure helpers and constants, used unchanged
import run_tpami_domain_v01 as M          # domain runner: sessions, frozen job lists, pinned world loaders, world rule
import run_tpami_lr_pilot_v01b as X       # execution core: hashes, intended batches, constants, TEST_MODE
import real_exposure_scoring_v01 as B1S
import score_tpami_wiki_v01 as S          # frozen per-world scorer
import tpami_domain_common_v01 as DC      # haversine, R = 6371.0088 km (the domains' pairing distance)
import tpami_policies_v01 as TP

PLAN = ROOT / 'protocol/tpami_domain_analysis_plan_v01.json'
PLAN_SHA = 'ed549f75f6fccc68f7f07fbf539029b683b04bd30f44750398b3039742438d96'  # frozen domain plan
FREEZE_RECORD = ROOT / 'protocol/tpami_domain_runs_freeze_record_v01.json'
SOURCES = ('scripts/run_tpami_domain_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py')
VERIFIER = 'scripts/verify_tpami_domain_session_v01.py'
REQUIRED_FROZEN = SOURCES[1:] + (VERIFIER, 'scripts/analyze_tpami_main_wiki_v01.py', 'scripts/run_tpami_main_wiki_v01.py',
                                 'scripts/score_tpami_wiki_v01.py', 'scripts/real_exposure_scoring_v01.py', 'scripts/tpami_policies_v01.py',
                                 'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py',
                                 'protocol/tpami_analysis_plan_v01.json', 'protocol/usgs_design_v01.json', 'protocol/usgs_freeze_record_v01.json',
                                 'protocol/ghcn_design_v01.json', 'protocol/ghcn_freeze_record_v01.json')
DOMAIN_COMMON = 'scripts/tpami_domain_common_v01.py'   # pinned by the code_files of the station freeze records
OUT_ROOT = ROOT / 'evidence/tpami_domain_v01'
WIKI_EVIDENCE = ROOT / 'evidence/tpami_main_wiki_v01'
STATUS = 'passed_tpami_domain_descriptive_analysis'
TEST_STATUS = 'test_mode_tpami_domain_analysis_not_a_result'
WIKI_STATUS = 'passed_tpami_main_wiki_descriptive_analysis'
MASTER_SEEDS = dict(usgs=527245142, ghcn=1475126061)        # plan bootstrap.generator (frozen domain designs)
MAIN_KEY, SPATIAL_KEY = 40, 41
DRAWS = A.DRAWS
FLAG = 'scaled_mae_flag_masked'
METRICS = A.METRICS + (FLAG,)
PRIMARY = A.PRIMARY
TREATED, HALF, GROUPS = A.TREATED, A.HALF, A.GROUPS
BRIDGE = ('C_sd', 'Z_sd', 'Q_sd')
BRIDGE_TREATED = ('Z_sd', 'Q_sd')
BATCH_SETS = ('all',)
SCOPES, MEANS, RATIOS, CONTRASTS = A.SCOPES, A.MEANS, A.RATIOS, A.CONTRASTS
BINS, TERTILES, KEPT_PRIMARY = A.BINS, A.TERTILES, A.KEPT_PRIMARY
DISTANCE_EDGES = (100.0, 300.0, 1000.0)
DISTANCE_BINS = ('d<100km', '100<=d<300km', '300<=d<1000km', 'd>=1000km')
SPATIAL_GROUPS = ('Q', 'L', 'S', 'T', 'half_pooled')
SPATIAL_QUANTITIES = ('tau', 'sigma_sib', 'sigma_far', 'lambda_sib', 'lambda_far', 'sib_minus_far_over_tau')
HEMISPHERES = ('north', 'south')
TAU_RATIO_GROUPS = ('Z', 'half_pooled')
WIKI_BATCH_SETS = ('all16', 'batch2')
COMPARED = ('lambda_sib', 'lambda_far', 'lambda_T_near', 'lambda_T_far', 'recovery_G', 'recovery_T_near', 'recovery_T_far',
            'recovery_Theta_near', 'recovery_Theta_far')
TRANSFORMS = dict(usgs=lambda a: np.log1p(np.clip(a, 0.0, None)),   # plan similarity_bins: log1p after clipping at 0
                  ghcn=lambda a: a)                                  # raw TMAX
TEXT_FIELDS = {'family', 'world', 'batch', 'metric', 'policy', 'control', 'scope'}
BLOCK1_RUNS = (('block1_analysis', PRIMARY, ''), ('block1_analysis_lag1', 'scaled_mae_lag1', '_LAG1'))   # base plan block1_analysis

PLAN_NOTES = [
    "metrics.flagged_target_masking: the frozen record() cannot leave a single unit and period out of its means. A record "
    "whose scope holds a unit and period without a loss (16 flagged target days) is computed by record_subset, a mirror of "
    "record() with the same fsum arithmetic over the unit-periods that have a loss: a stratum without such a unit of the "
    "required group is left out of the equal-weight average (base plan per_world_estimands.means; sigma_sib and sigma_far "
    "keep the structural rule of the scorer's optional_mean, None when a stratum of the scope has no such unit at all, "
    "and otherwise also leave out a stratum whose such units all lack a loss); every other record of this metric is the "
    "frozen record() on the flag-masked losses. Such a record reports saturation_kept, the exposed share among the units of "
    "the scope that keep a pre-period loss (saturation_in_scope stays the design share; the two are equal when no "
    "pre-period loss is left out; n_exposed, n_sib and n_far count the kept units), and the relative residual of the "
    "base-plan identity I = pi*tau + (1-pi)*sigma_X with pi = saturation_kept (I_identity_residual_kept_share) with "
    "I_identity_kept_share_exact. The flag is True when every stratum of the scope keeps the same exposed share (always in "
    "a single-stratum scope): the form is then exact, is checked with the scorer's tolerance and enters "
    "max_identity_residual. It is False when the left-out units change the strata's shares unequally: the residual then "
    "measures that departure, not an arithmetic error, is reported as a descriptive column only and stays out of "
    "max_identity_residual, which (per record and in the result) covers exact identities only and stays at rounding "
    "level. Both are None when tau or sigma_X is undefined. Like every identity residual of the scorer, the residual is the "
    "absolute difference divided by max(1, the largest absolute loss of the three models over the kept unit-periods of the "
    "scope), so it reads smaller than the departure relative to the estimands (review inputs, W = 16: largest 1.2e-3 for "
    "moirai2 and 1.7e-3 for tirex, i.e. 0.76% and 1.0% of max(|I|, |tau|, |sigma_X|)). The per-stratum form, with each "
    "stratum's own kept share, holds exactly and is checked with the scorer's tolerance. A quantity that exclusions "
    "leave undefined in a record is pooled over the records where it is defined (per-quantity counts) and the records are "
    "listed (quantity_left_out_of_records); sib_minus_far stays the frozen per-record field, pooled over the records that "
    "define both sigma_sib and sigma_far, so in the main pools of this metric it can differ from the pooled sigma_sib minus "
    "the pooled sigma_far that the spatial bootstrap and the hemispheres use (notes 3 and 4).",
    "metrics: the flag-masked metric is carried through every table like the lag-1 metric of the base plan "
    "(metrics.sensitivity_scope): records, pools, contrasts, T unexposed strata, bins, covariates, the bridge and DRAWS.npz; "
    "not through the Block-1 summary (note 11). In the unit-level quantities (bins, covariates, T unexposed strata) a unit "
    "without a pre-period loss is left out.",
    "spatial_bootstrap: a record quantity whose group has weight 0 in every stratum of its scope is undefined in that "
    "draw; each pooled quantity uses the drawn worlds whose record defines it (with multiplicity); a draw with a column "
    "(T stratum) without any defined record is dropped and counted. (sigma_sib - sigma_far)/tau is in every draw the pooled "
    "sigma_sib minus the pooled sigma_far, divided by the pooled tau (plan spatial_bootstrap.quantities); for scaled MAE "
    "this equals the main pooled quantity, as every defined record defines sigma_sib and sigma_far and the frozen pooled "
    "per-record difference equals it, while the main pools of the flag-masked metric keep the per-record difference "
    "(note 1); a draw in which one of the three is undefined or tau is 0 is dropped for the ratio. "
    "The vectorized weighted means use numpy sums, not fsum; with all weights 1 they equal the main point estimates to "
    "about 1e-15 (tested).",
    "hemispheres: descriptive (plan hemispheres.status); computed for scaled MAE and the spatial_bootstrap quantities "
    "(plan hemispheres.quantities), (sigma_sib - sigma_far)/tau as in note 3 (pooled sigma_sib minus pooled sigma_far, over "
    "the pooled tau; the hemisphere records leave units out, so this can differ from pooling the per-record difference, "
    "which the main pools of the flag-masked metric keep, note 1); the records are record_subset on the units of the "
    "hemisphere for all three periods; a world without "
    "units of the required group in a hemisphere contributes nothing to that quantity, and a quantity without any such "
    "unit is undefined (no minimum count); reported with the pairs and worlds of each hemisphere (pairs, worlds, "
    "pairs_per_world) and the unit counts, the pre-period units of each group in scope.",
    "control_bridge: the frozen control_bridge keyed '<main>_vs_<bridge>' with the same-date records as main; here the main "
    "Z and Q records use previous-year reserves, so difference = (Z_sd or Q_sd vs C_sd) minus (Z or Q vs C), as the plan "
    "states; keys 'Z_vs_Z_sd' and 'Q_vs_Q_sd'; computed for every metric, as the frozen script does for its metrics; a "
    "world enters the mean only when every reported quantity is defined in both records.",
    "distance_covariate: computed for the policies with far units (Q, L, S, T) and every metric, like the base covariate; "
    "the exposed units are those of the whole world (as far_covariates); distances from DC.haversine "
    "(R = 6371.0088 km); a far unit whose nearest distance lies exactly on an edge falls into the upper bin.",
    "cross_domain.tau_ratio: DRAWS.npz holds only draws, so the Wikipedia point estimates come from the RESULT.json next "
    "to it, which must be the frozen Wikipedia analysis of the same family and name DRAWS.npz by its SHA-256; outside the "
    "test mode both files are those of evidence/tpami_main_wiki_v01/<family>/ and must equal the SHA-256 that the "
    "domain-run freeze recorded (wikipedia_inputs of its record), and --wiki-evidence is refused; draws in which the "
    "Wikipedia tau is undefined or 0 are counted (wikipedia_draws_undefined_or_zero), and draws_dropped also counts draws "
    "with an undefined domain tau. Scaled MAE only, as the plan states.",
    "cross_family: the base plan does not list the compared quantities; the script compares lambda_sib, lambda_far, "
    "lambda_T_near, lambda_T_far and the recovery fractions (as scripts/cross_family_tpami_main_wiki_v01.py) and the tau "
    "ratio to Wikipedia (named in the interpretation sentence), scaled MAE by default; outside the test mode the Wikipedia "
    "inputs named in each family's result must be the pinned ones (note 7).",
    "integrity: the domain-run freeze record does not exist yet; the script expects the keys that "
    "scripts/freeze_tpami_domain_runs_v01.py writes (created_utc, design.sha256, runner_sha256, plan_sha256, "
    "analysis_script_sha256, files, wikipedia_inputs) and every file of REQUIRED_FROZEN in files (a subset of that "
    "script's list, tested), among them scripts/run_tpami_main_wiki_v01.py, which the frozen Wikipedia analysis imports and "
    "which must also equal runner_sha256 of the Wikipedia freeze record; scripts/tpami_domain_common_v01.py (haversine) is "
    "not in that list and is checked against the code_files of the domain's station freeze record instead. candidates.json "
    "is written after the domain designs were frozen; the domain-run freeze pins its SHA-256 in the design "
    "(input_pins.<domain>.candidates_sha256), which outside the test mode it must equal, and in both modes every evaluation "
    "pair's haversine distance from its coordinates must equal the distance_km of the pinned world metadata (1e-6 km) and "
    "USGS pairs must share their huc8.",
    "records: the field 'batch' holds the session group of the world ('a': world_01..08, 'b': world_09..W).",
    "block1_analysis: the frozen block1_analysis of scripts/analyze_tpami_main_wiki_v01.py runs unchanged on the batch set "
    "'all' for the metrics the base plan uses: scaled MAE (block1_analysis; the Block-1 scorer adds raw MAE) and the lag-1 "
    "scale (block1_analysis_lag1, relabelled as the base plan states); the flag-masked metric does not enter it, because "
    "the frozen Block-1 scorer requires a finite loss for every unit and period. Worlds in which F or one of C, Z, "
    "Z_complement, R, L is nonfinite are left out and listed; the scorer numbers the worlds by the NN of world_NN. Records "
    "and pairs are written to BLOCK1_RECORDS.csv, BLOCK1_PAIRS.csv, BLOCK1_RECORDS_LAG1.csv and BLOCK1_PAIRS_LAG1.csv, "
    "listed in RESULT.json (block1_files) with their SHA-256.",
]


require = A.require


def now():
    return datetime.now(timezone.utc).isoformat()


def status_name():
    return TEST_STATUS if X.TEST_MODE else STATUS


def label_text(c):
    return c if isinstance(c, str) else f'{c[0]},{c[1]}'


# ---------------------------------------------------------------- freeze, domain inputs, similarity

def verify_frozen():
    """Mirror of the frozen verify_frozen: the domain-run design, this plan and script and every file of the domain-run
    freeze record are the frozen versions. Added: the base plan, the frozen scorer, the frozen Wikipedia analysis (whose
    helpers are imported) and the Wikipedia runner that analysis imports must equal their Wikipedia freeze record."""
    require(M.DESIGN_SHA is not None and PLAN_SHA is not None, 'Domain-run design or domain analysis plan not frozen')
    require(X.file_sha(PLAN) == PLAN_SHA, 'Frozen domain analysis plan changed')
    plan = json.loads(PLAN.read_text())
    require(plan['status'].startswith('frozen'), 'The domain analysis plan is not frozen')
    require(plan['base_plan']['sha256'] == A.PLAN_SHA and X.file_sha(A.PLAN) == A.PLAN_SHA, 'Base plan differs from the frozen Wikipedia plan')
    require(X.file_sha(ROOT / 'scripts/score_tpami_wiki_v01.py') == A.SCORER_SHA, 'Frozen scorer changed')
    wiki = json.loads(A.FREEZE_RECORD.read_text())
    require(wiki['analysis_script_sha256'] == X.file_sha(Path(A.__file__)) and wiki['scorer_sha256'] == A.SCORER_SHA
            and wiki['plan_sha256'] == A.PLAN_SHA, 'Frozen Wikipedia analysis differs from its freeze record')
    require(wiki['runner_sha256'] == X.file_sha(Path(A.M.__file__)),
            'Wikipedia runner imported by the frozen Wikipedia analysis differs from its freeze record')
    fr = json.loads(FREEZE_RECORD.read_text())
    require(fr['plan_sha256'] == PLAN_SHA and fr['analysis_script_sha256'] == X.file_sha(Path(__file__)),
            'Analysis script differs from the freeze record')
    require(fr['design']['sha256'] == M.DESIGN_SHA and fr['runner_sha256'] == X.file_sha(ROOT / SOURCES[0]),
            'Design or runner differs from the freeze record')
    require(all(p in fr['files'] for p in REQUIRED_FROZEN), 'Freeze record lacks a file the analysis depends on')
    missing = [p for p in fr['files'] if not (ROOT / p).is_file()]
    require(not missing, 'Frozen files missing: ' + ', '.join(missing))
    changed = [p for p, h in fr['files'].items() if X.file_sha(ROOT / p) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    return plan, fr, wiki


def domain_inputs(domain, d, worlds_dir=None, acquisition_dir=None):
    """The domain's worlds under the runner's rule (M.open_domain: pinned by the design, manifest unchanged and formal,
    unless the test mode is on), its frozen design (master seed) and the stations of candidates.json, which outside the
    test mode must equal the design's pin (input_pins.<domain>.candidates_sha256)."""
    require(domain in M.DOMAINS, 'Unknown domain')
    wdir, man = M.open_domain(domain, d, worlds_dir)
    pins = M.STATE['pins']
    require(X.TEST_MODE or (pins is not None and man['mode'] == 'formal'), 'Only pinned formal worlds outside the test mode')
    spec = d['domains'][domain]
    dpath, rpath = ROOT / spec['design'], ROOT / spec['freeze_record']
    design, record = json.loads(dpath.read_text()), json.loads(rpath.read_text())
    require(X.file_sha(dpath) == record['design']['sha256'], 'Domain design differs from its freeze record')
    require(X.file_sha(ROOT / DOMAIN_COMMON) == record['code_files'][DOMAIN_COMMON], 'Haversine code differs from the domain freeze record')
    require(design['master_seed'] == MASTER_SEEDS[domain], 'Domain master seed differs from the plan')
    require(acquisition_dir is None or X.TEST_MODE, '--acquisition is accepted only in the test mode')
    acq = Path(acquisition_dir) if acquisition_dir is not None else ROOT / spec['acquisition']
    cpath = acq / 'candidates.json'
    require(cpath.is_file(), 'No candidates.json in the acquisition folder: ' + str(acq))
    csha = X.file_sha(cpath)
    pinned = pins is not None and pins.get('candidates_sha256') == csha
    require(X.TEST_MODE or pinned, 'candidates.json differs from its pin in the domain-run design: ' + str(cpath))
    cand = json.loads(cpath.read_text())
    stations = {s['id']: s for s in cand['stations']}
    require(len(stations) == len(cand['stations']), 'Duplicate station in candidates.json')
    worlds = M.world_names(man)
    require(1 <= len(worlds) <= 16, 'World count outside 1..16')
    return dict(domain=domain, dir=Path(wdir), manifest=man, manifest_sha=X.file_sha(Path(wdir) / 'manifest.json'), pins=pins,
                worlds=worlds, master=int(design['master_seed']), stations=stations, transform=TRANSFORMS[domain],
                design=dict(path=A.rel(dpath), sha256=X.file_sha(dpath)),
                candidates=dict(path=A.rel(cpath), sha256=csha, stations=len(stations), pinned=pinned))


def unit_vectors(pre_context, transform):
    """Mirror of the frozen unit_vectors (plan similarity_bins.measure) with step (1), log1p, replaced by the domain
    transform (USGS log1p after clipping at 0, GHCN raw values); weekday removal, first differences, centring and
    scaling unchanged. The Pearson correlation of two units is the dot product of their vectors."""
    a = transform(np.asarray(pre_context, dtype=np.float64))
    require(a.shape == (64, 128) and np.isfinite(a).all(), 'Pre contexts malformed')
    a = a.copy()
    for d in range(7):
        a[:, d::7] -= a[:, d::7].mean(axis=1, keepdims=True)
    u = np.diff(a, axis=1)
    u -= u.mean(axis=1, keepdims=True)
    norm = np.sqrt((u * u).sum(axis=1))
    return np.where(norm[:, None] > 0, u / np.where(norm > 0, norm, 1.0)[:, None], 0.0)


def diff_unit_vectors(windows, transform):
    """Mirror of the frozen diff_log_unit_vectors with log1p replaced by the domain transform (plan diagnostics)."""
    u = np.diff(transform(np.asarray(windows, dtype=np.float64)), axis=1)
    u -= u.mean(axis=1, keepdims=True)
    norm = np.sqrt((u * u).sum(axis=1))
    return np.where(norm[:, None] > 0, u / np.where(norm > 0, norm, 1.0)[:, None], 0.0)


def cluster_of(domain, station):
    """Plan spatial_bootstrap.clusters: USGS HUC2 (first two digits of huc8); GHCN (floor(lat / 5), floor(lon / 5))."""
    if domain == 'usgs':
        huc8 = str(station.get('huc8') or '')
        require(len(huc8) == 8 and huc8.isdigit(), 'Station without an 8-digit huc8: ' + str(station.get('id')))
        return huc8[:2]
    return (math.floor(float(station['lat']) / 5), math.floor(float(station['lon']) / 5))


def world_inputs(world, dom):
    """Mirror of the frozen world_inputs for a domain world. Changed: files resolved and pinned by the domain runner's
    loaders (metadata pinned by the design, evaluation and policy files by the manifest, assignments and target flags
    checked against the manifest), the local index is world_NN -> NN - 1 for every world (no batch offset), the masks are
    checked against TP.masks(domain master seed, local index), the main masks with S.validate_masks and the bridge masks
    as the plan states (C_sd all zero, Z_sd = Z, Q_sd = Q), similarity with the domain transform. Added: target flags,
    station coordinates bound to the pinned pair distances, distances, clusters and hemispheres."""
    wdir, man, domain = dom['dir'], dom['manifest'], dom['domain']
    require(Path(M.STATE['worlds_dir']) == wdir and M.STATE['domain'] == domain, 'The runner loaders point at other worlds')
    r = M.resolve(world)
    meta = M.world_meta(world)
    path, digest = r['evaluation']
    require(X.file_sha(path) == digest, 'Evaluation arrays changed: ' + world)
    with np.load(path, allow_pickle=False) as z:
        ev = {k: z[k].copy() for k in z.files}
    n = int(world.split('_')[1])
    w = n - 1
    require(int(meta['local_index']) == w and list(meta['t_strata']) == list(TP.t_strata(w)), 'World index or T strata differ: ' + world)
    require(int(meta['master_seed']) == dom['master'], 'World built with another master seed: ' + world)
    apath = wdir / world / 'assignments.npz'
    require(man['files'].get(f'{world}/assignments.npz') == meta['assignments_sha256'] == X.file_sha(apath), 'Assignments changed: ' + world)
    with np.load(apath, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    pols = M.world_policies(meta)
    require(set(raw) == set(pols), 'Policy set of the assignments differs: ' + world)
    reference = TP.masks(dom['master'], w)
    require(all(np.array_equal(raw[p], reference[p]) for p in TP.POLICIES), 'Masks differ from the frozen policy rule: ' + world)
    masks = S.validate_masks({p: raw[p] for p in TP.POLICIES}, w)
    bridge = bool(meta.get('bridge'))
    if bridge:
        bm = {k: np.asarray(raw[k]) for k in BRIDGE}
        require(all(v.shape == (64,) and np.isin(v, [0, 1]).all() for v in bm.values()) and not bm['C_sd'].any()
                and np.array_equal(bm['Z_sd'], masks['Z']) and np.array_equal(bm['Q_sd'], masks['Q']),
                'Bridge masks must be C_sd = 0, Z_sd = Z, Q_sd = Q: ' + world)
        masks.update({k: v.astype(np.int8) for k, v in bm.items()})
    frel = f'{world}/target_flags.npz'
    fpath = wdir / frel
    require(frel in man['files'] and fpath.is_file() and X.file_sha(fpath) == man['files'][frel], 'Target flags missing or changed: ' + world)
    with np.load(fpath, allow_pickle=False) as z:
        flags = np.stack([z[p + '_target'] for p in X.PERIODS])
    require(flags.dtype == bool and flags.shape == (3, 64, X.H_LEN), 'Target flags malformed: ' + world)
    units = meta['units']
    require([u['unit_id'] for u in units] == list(range(64)) and [u['pair_id'] for u in units] == [i // 2 for i in range(64)],
            'Unit layout differs: ' + world)
    strata = B1S.validate_strata(np.array([u['stratum'] for u in units], dtype=np.int64))
    ids = [u['station'] for u in units]
    missing = [s for s in ids if s not in dom['stations']]
    require(not missing, f'Stations without coordinates in candidates.json ({world}): ' + ', '.join(missing[:3]))
    st = [dom['stations'][s] for s in ids]
    lat = np.array([float(s['lat']) for s in st])
    lon = np.array([float(s['lon']) for s in st])
    pair_km = []
    for p in range(32):
        a, b = 2 * p, 2 * p + 1
        km = DC.haversine(lon[a], lat[a], lon[b], lat[b])
        stored = float(units[a]['distance_km'])
        require(float(units[b]['distance_km']) == stored and abs(km - stored) <= 1e-6 * max(1.0, stored),
                'Pair distance from candidates.json differs from the world: ' + world)
        if domain == 'usgs':
            require(st[a].get('huc8') == st[b].get('huc8'), 'USGS pair members in different huc8: ' + world)
        pair_km.append(stored)
    dist = np.array([[DC.haversine(lon[i], lat[i], lon[j], lat[j]) for j in range(64)] for i in range(64)])
    hemi = ['north' if (lat[2 * (u // 2)] + lat[2 * (u // 2) + 1]) / 2 >= 0 else 'south' for u in range(64)]
    targets = np.stack([ev[p + '_target'] for p in X.PERIODS])
    pc = ev['pre_context'].astype(np.float64)
    lag1 = np.mean(np.abs(np.diff(pc, axis=1)), axis=1).astype(np.float32)
    U = unit_vectors(ev['pre_context'], dom['transform'])
    R = U @ U.T
    return dict(world=world, w=w, group='a' if n <= M.GROUP_SIZE else 'b', bridge=bridge, ev=ev, targets=targets,
                scale7=ev['scale_lag7_fixed_pre_context'], scale1=lag1, flags=flags, valid=~flags.all(axis=2), masks=masks,
                strata=strata, files=r['files'], seed=r['training_seed'], corr=R,
                sim_strat=[float(units[2 * p]['similarity']) for p in range(32)], sim_bin=[float(R[2 * p, 2 * p + 1]) for p in range(32)],
                stations=ids, lat=lat, lon=lon, pair_km=pair_km, dist=dist, hemisphere=hemi,
                cluster=[cluster_of(domain, s) for s in st])


def valid_of(wi, metric):
    """Unit-periods with a loss: all for the base metrics; for the flag-masked metric those with an unflagged target day."""
    return wi['valid'] if metric == FLAG else np.ones((3, 64), dtype=bool)


# ---------------------------------------------------------------- session verification records and job records

def session_names(family, domain, n_worlds):
    return [f'{family}_{domain}_a'] + ([f'{family}_{domain}_b'] if n_worlds > M.GROUP_SIZE else [])


def session_run(session, domain, record_path, fr, dom):
    """Mirror of the frozen session_run for the domain verifier's record. Added: the record's domain and worlds manifest
    SHA-256 must be those analysed."""
    rec = json.loads(Path(record_path).read_text())
    require(rec['status'] == 'passed_session_export_verification' and rec['session'] == session and rec.get('domain') == domain
            and rec['verifier_sha256'] == fr['files'][VERIFIER] and rec['design_sha256'] == M.DESIGN_SHA
            and rec.get('worlds_manifest_sha256') == dom['manifest_sha'],
            'Session verification record missing, failed or from another verifier: ' + session)
    p = Path(rec['run_copy'])
    run = p if p.is_absolute() else ROOT / p
    require(run.name == rec['run_id'] and (run / 'out/jobs').is_dir(), 'Verified run folder not found: ' + session)
    require(isinstance(rec.get('jobs_completed_utc'), str), 'Verification record lacks the completion time: ' + session)
    require(rec.get('gpu') in M.ALLOWED_GPUS, 'Session ran on a GPU outside the allowed models: ' + session)
    return run / 'out', rec


def verify_session(session, run, d, Wd, dom, freeze_utc, completed_utc, gpu, worlds_dir=None):
    """Mirror of the frozen verify_session with the domain runner's job list and loaders. Added: every job record's
    worlds_manifest_sha256 equals the analysed manifest (the design's pin outside the test mode) and its worlds_mode the
    manifest's mode ('formal' outside the test mode). Changed by the GPU amendment: every job record names the GPU of its
    session (gpu, from the session's verification record) instead of the single model of the main grid. Pass 1 checks
    every job record without decoding a prediction; pass 2 decodes and checks the medians."""
    family = M.sessions()[session][0]
    jobs = M.job_list(session, d, worlds_dir)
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
        require(r.get('worlds_manifest_sha256') == dom['manifest_sha'] and r.get('worlds_mode') == dom['manifest']['mode'],
                'Job ran other worlds: ' + j['id'])
        require(r.get('test_mode') in (None, False), 'Test-mode record: ' + j['id'])
        require((r.get('environment') or {}).get('gpu') == gpu, 'GPU differs from the GPU of the session: ' + j['id'])
        start, finish = A.utc(r['started_utc']), A.utc(r['finished_utc'])
        require(start < finish and (previous_finish is None or previous_finish <= start), 'Jobs not in frozen order or overlapping: ' + j['id'])
        require(start > freeze_utc and finish <= completed_utc, 'Job outside the verified run (before the freeze or after completion): ' + j['id'])
        previous_finish = finish
        may_be_nonfinite = j['kind'] == 'train' and family != 'chronos2'
        require(r['status'] == 'passed' or (may_be_nonfinite and r['status'] == 'nonfinite'), f"{j['id']}: status {r['status']}")
        if j['kind'] == 'gate':
            require(r.get('gate_passed') is True and isinstance(r.get('selftest'), dict), 'Gate did not pass: ' + j['id'])
        else:
            require(r['training_seed'] == Wd[j['world']]['seed'], 'Training seed differs: ' + j['id'])
            require(isinstance(r.get('initial_state_sha256'), str), 'Initial state missing: ' + j['id'])
            if j['kind'] == 'train':
                frag, batches = M.load_policy(j['world'], dict(files=Wd[j['world']]['files']), j['policy'])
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


# ---------------------------------------------------------------- losses and per-world records

def flag_masked_loss(median, wi):
    """Plan metrics.flagged_target_masking: per unit and period the mean absolute error over the target days without a
    flag, divided by the frozen lag-7 scale (float64 arithmetic on the native float32 arrays, as B1S.native_losses, which
    has validated the arrays in losses_of); NaN (no loss) for a unit and period whose 16 target days are all flagged.
    Without flags this is the frozen scaled MAE bit for bit (same summation tree, zeros only where days are masked)."""
    err = np.abs(np.asarray(median).astype(np.float64) - wi['targets'].astype(np.float64))
    keep = ~wi['flags']
    n = keep.sum(axis=2)
    with np.errstate(invalid='ignore', divide='ignore'):
        mae = np.where(keep, err, 0.0).sum(axis=2) / n
    mae[n == 0] = np.nan
    return mae / wi['scale7'].astype(np.float64)[None, :]


def losses_of(median, wi):
    """The frozen losses_of (scaled MAE, raw MAE, lag-1 scaled MAE) plus the flag-masked scaled MAE."""
    out = A.losses_of(median, wi)
    out[FLAG] = flag_masked_loss(median, wi)
    return out


def world_models(family, domain, world, wi, preds):
    """Mirror of the frozen world_models with the domain job ids and the world's bridge flag (C_sd, Z_sd, Q_sd)."""
    out = {'F': preds[f'F_{family}_{domain}_{world}']}
    for pol in TP.POLICIES + (BRIDGE if wi['bridge'] else ()):
        out[pol] = preds[f'train_{family}_{domain}_{world}_{pol}']
    return out


def subset_mean(vector, select, strata):
    """S.group_mean over the selected units only: within each stratum the frozen fsum mean (S._mean) of its selected units,
    the strata weighted equally; a stratum without a selected unit is left out (base plan per_world_estimands.means);
    None when no stratum is left. With every unit of every stratum selected it is S.group_mean."""
    parts = []
    for k in strata:
        values = vector[(S.STRATA_LAYOUT == k) & select]
        if values.size:
            parts.append(S._mean(values))
    return math.fsum(parts) / len(parts) if parts else None


def record_subset(losses, policy, control, mask, w, scope, keep):
    """Mirror of S.record over the unit-periods with keep[t, u] (flag masking: those with a loss; hemispheres: the units
    of one hemisphere). Changed: every group mean is subset_mean over the kept units of its period (a stratum without
    such units is left out; a quantity without any stratum is None); sigma_sib and sigma_far keep the structural rule of
    S.optional_mean; the identities that hold for any subset are checked as in S.record; I = pi*tau + (1-pi)*sigma_X,
    which needs the same exposed share in every stratum, is checked within each stratum with its own kept exposed share;
    the composition identity uses the kept counts; n_exposed, n_sib and n_far count the kept units of the pre period.
    Added: saturation_kept, the exposed share among the kept pre-period units of the scope (saturation_in_scope when none
    is left out), and the relative residual of the base-plan form I = pi*tau + (1-pi)*sigma_X with pi = saturation_kept
    (I_identity_residual_kept_share) with I_identity_kept_share_exact: True when every stratum keeps the same exposed
    share, where the form is exact, is checked with the scorer's tolerance and enters max_identity_residual; False
    otherwise, where the residual is descriptive (the departure the left-out units cause) and stays out of
    max_identity_residual; both None when tau or sigma_X is undefined."""
    strata = S.scope_strata(S.BRIDGE.get(policy, policy), w, scope)
    selected = np.isin(S.STRATA_LAYOUT, strata)
    Y, Y0, F = losses[policy], losses[control], losses['F']
    delta, D, Phi = Y - Y0, Y - F, Y0 - F
    used = keep & selected[None, :]
    stacked = np.stack([Y, Y0, F])[:, used]
    magnitude = max(float(np.max(np.abs(stacked))), 1.0) if stacked.size else 1.0
    exposed, unexposed = mask == 1, mask == 0
    sib, far = unexposed & (mask[S.TWIN] == 1), unexposed & (mask[S.TWIN] == 0)

    def g(array, t, sel):
        return subset_mean(array[t], sel & keep[t], strata)

    def diff(a, b):
        return None if a is None or b is None else a - b

    def check(store, terms, left, right):
        if all(t is not None for t in terms):
            S._check(store, left(), right(), magnitude)

    structural = lambda sel: all(((S.STRATA_LAYOUT == k) & sel).any() for k in strata)
    pi = float(mask[selected].mean())
    pi_kept = float(mask[used[0]].mean()) if used[0].any() else None
    tau, sX = g(delta, 0, exposed), g(delta, 0, unexposed)
    De, Du, Pe, Pu = g(D, 0, exposed), g(D, 0, unexposed), g(Phi, 0, exposed), g(Phi, 0, unexposed)
    G_obs, bG = diff(De, Du), diff(Pe, Pu)
    I = subset_mean(delta[0], keep[0], strata)
    out = dict(policy=policy, control=control, scope=scope, scope_strata=list(strata), saturation_in_scope=pi,
               tau=tau, sigma_X=sX, DE=diff(tau, sX), I=I, Ghat=G_obs, bG=bG,
               sigma_sib=g(delta, 0, sib) if structural(sib) else None, sigma_far=g(delta, 0, far) if structural(far) else None,
               n_exposed=int((exposed & used[0]).sum()), n_sib=int((sib & used[0]).sum()), n_far=int((far & used[0]).sum()))
    res = []
    check(res, (G_obs, tau, sX, bG), lambda: G_obs - tau, lambda: -sX + bG)
    check(res, (G_obs, tau, sX, bG), lambda: G_obs, lambda: (tau - sX) + bG)
    for k in strata:                 # I = pi*tau + (1-pi)*sigma_X within each stratum, with its kept exposed share
        in_k = (S.STRATA_LAYOUT == k) & keep[0]
        if in_k.any():
            e, u = in_k & exposed, in_k & unexposed
            ne, nu = int(e.sum()), int(u.sum())
            parts = (ne * S._mean(delta[0][e]) if ne else 0.0) + (nu * S._mean(delta[0][u]) if nu else 0.0)
            S._check(res, S._mean(delta[0][in_k]), parts / (ne + nu), magnitude)
    kept_res = kept_exact = None     # the base-plan form with the kept exposed share (exact when every stratum keeps it)
    if pi_kept is not None and tau is not None and sX is not None:
        shares = {float(mask[(S.STRATA_LAYOUT == k) & keep[0]].mean()) for k in strata if ((S.STRATA_LAYOUT == k) & keep[0]).any()}
        kept_exact = len(shares) == 1
        if kept_exact:               # an identity: checked with the scorer's tolerance, part of max_identity_residual
            S._check(res, I, pi_kept * tau + (1 - pi_kept) * sX, magnitude)
            kept_res = res[-1]
        else:                        # inexact by construction: descriptive only, kept out of max_identity_residual
            kept_res = abs(I - (pi_kept * tau + (1 - pi_kept) * sX)) / max(1.0, magnitude)
    for name, t in S.POSTS.items():
        sT, sXT = g(delta, t, exposed), g(delta, t, unexposed)
        Dte, Dtu, Pte, Ptu = g(D, t, exposed), g(D, t, unexposed), g(Phi, t, exposed), g(Phi, t, unexposed)
        T_obs, bT = diff(De, Dte), diff(Pe, Pte)
        Theta, bTheta = diff(diff(De, Du), diff(Dte, Dtu)), diff(diff(Pe, Pu), diff(Pte, Ptu))
        out.update({'sigma_T_' + name: sT, 'sigma_XT_' + name: sXT, 'That_' + name: T_obs, 'bT_' + name: bT,
                    'Theta_' + name: Theta, 'bTheta_' + name: bTheta})
        check(res, (T_obs, tau, sT, bT), lambda: T_obs - tau, lambda: -sT + bT)
        check(res, (Theta, tau, sX, sT, sXT, bTheta), lambda: Theta - tau, lambda: -sX - sT + sXT + bTheta)
    ratio = lambda x: None if x is None or tau is None else B1S._ratio(x, tau)
    for name, key in B1S.LAMBDAS.items():
        out['lambda_' + name] = ratio(out[key])
    for key in ('sigma_sib', 'sigma_far'):
        out['lambda_' + key.split('_')[1]] = ratio(out[key])
    for name, key in B1S.CAPTURED.items():
        out['captured_' + name] = ratio(out[key])
    comp = []
    if out['sigma_sib'] is not None and out['sigma_far'] is not None:
        for k in strata:
            in_k = (S.STRATA_LAYOUT == k) & keep[0]
            n_s, n_f = int((sib & in_k).sum()), int((far & in_k).sum())
            if n_s + n_f == 0:
                continue
            wk = n_s / (n_s + n_f)
            right = (wk * S._mean(delta[0][sib & in_k]) if n_s else 0.0) + ((1 - wk) * S._mean(delta[0][far & in_k]) if n_f else 0.0)
            S._check(comp, S._mean(delta[0][unexposed & in_k]), right, magnitude)
    elif out['sigma_sib'] is not None and sX is not None:
        S._check(comp, out['sigma_sib'], sX, magnitude)
    out['composition_identity_residual'] = max(comp) if comp else None
    out['max_identity_residual'] = max(res + comp) if res + comp else None
    out.update(saturation_kept=pi_kept, I_identity_residual_kept_share=kept_res, I_identity_kept_share_exact=kept_exact)
    return out


def world_records(family, world, wi, L):
    """Mirror of the frozen world_records. Changed: the domain metrics (with the flag-masked one), the bridge policies
    Z_sd and Q_sd against C_sd on bridge worlds, 'batch' = the world's session group. A flag-masked record whose scope
    holds a unit-period without a loss is record_subset (PLAN_NOTES); every other record is the frozen S.record."""
    rows = []
    for metric in METRICS:
        keep = wi['valid'] if metric == FLAG else None
        for pol in TREATED + (BRIDGE_TREATED if wi['bridge'] else ()):
            control = 'C_sd' if pol in BRIDGE_TREATED else 'C'
            needed = ('F', pol, control)
            missing = [m for m in needed if m not in L]
            for scope in A.scopes_of(pol, wi['w']):
                base = dict(family=family, world=world, batch=wi['group'], metric=metric)
                if missing:
                    rows.append(dict(base, policy=pol, control=control, scope=scope, defined=False, missing_models=missing))
                    continue
                losses = {m: L[m][metric] for m in needed}
                in_scope = np.isin(S.STRATA_LAYOUT, S.scope_strata(S.BRIDGE.get(pol, pol), wi['w'], scope))
                if keep is None or keep[:, in_scope].all():
                    rec = S.record(losses, pol, control, wi['masks'][pol], wi['w'], scope)
                else:
                    rec = record_subset(losses, pol, control, wi['masks'][pol], wi['w'], scope, keep)
                extra = {} if keep is None else dict(unit_periods_left_out=int((~keep[:, in_scope]).sum()))
                sib_far = None if rec['sigma_sib'] is None or rec['sigma_far'] is None else rec['sigma_sib'] - rec['sigma_far']
                rows.append(dict(base, defined=True, sib_minus_far=sib_far, **rec, **extra))
    return rows


# ---------------------------------------------------------------- pooling and bootstrap

def bootstrap_index(master, n_worlds):
    """Mirror of the frozen bootstrap_index (plan bootstrap): rng = default_rng(SeedSequence([domain master seed, 40]));
    draws = rng.integers(0, W, size=(10000, W)); positions refer to the domain's worlds in key order; one batch set 'all'."""
    rng = np.random.default_rng(np.random.SeedSequence([master, MAIN_KEY]))
    return dict(all=rng.integers(0, n_worlds, size=(DRAWS, n_worlds)))


def batch_positions(batch_set, n_worlds):
    """Mirror of the frozen batch_positions: the one batch set 'all' holds every world."""
    return dict(all=list(range(n_worlds)))[batch_set]


def group_arrays(rows_by_key, group, scope, metric, quantities, worlds, local):
    """Mirror of the frozen group_arrays. Changed: W worlds (positions 0..W-1 in key order) instead of 16; T columns from
    t_strata of the world's local index (the frozen code used i % 8, the Wikipedia local index); counts are kept per
    quantity, (W, K, Q), so that a quantity left undefined in a defined record (record_subset) contributes nothing to that
    quantity only; such records are returned in partial."""
    pols = HALF if group == 'half_pooled' else (group,)
    K = 4 if (group == 'T' and scope == 'overall') else 1
    sums = np.zeros((len(worlds), K, len(quantities))); abs_sums = np.zeros_like(sums); counts = np.zeros_like(sums)
    excluded, partial = set(), {}
    for i, world in enumerate(worlds):
        for pol in pols:
            if group == 'T' and scope == 'overall':
                keys = [(world, metric, pol, f'stratum_{k}', k) for k in TP.t_strata(local[world])]   # the world's local index
            else:
                keys = [(world, metric, pol, scope, 0)]
            for world_, metric_, pol_, scope_, col in keys:
                rec = rows_by_key.get((world_, metric_, pol_, scope_))
                if rec is None:
                    continue           # stratum outside the policy's scope in this world
                label = world if group != 'half_pooled' else f'{world}:{pol}'
                if not rec['defined']:
                    excluded.add(label)
                    continue
                for qi, q in enumerate(quantities):
                    v = rec[q]
                    if v is None:
                        require((rec.get('unit_periods_left_out') or 0) > 0, f'Undefined quantity in a defined record: {world} {pol} {scope}')
                        partial.setdefault(q, set()).add(label)
                        continue
                    sums[i, col, qi] += v
                    abs_sums[i, col, qi] += abs(v)
                    counts[i, col, qi] += 1
    return sums, counts, abs_sums, sorted(excluded), {q: sorted(v) for q, v in partial.items()}


def pooled_group(rows_by_key, group, scope, metric, index, worlds, local, quantities=None):
    """Mirror of the frozen pooled_group for the batch set 'all'. Changed: per-quantity counts (group_arrays); when every
    quantity has the same counts (always outside record_subset) the frozen arithmetic is used as is (one pooled_point and
    one pooled_draws call over all quantities), otherwise each quantity is pooled with its own counts; quantities may be
    given (hemispheres). The vectorized identity draw must equal the fsum point estimate, as in the frozen function."""
    if quantities is None:
        quantities = [q for q in MEANS if not (group in HALF + ('half_pooled',) and q in ('sigma_far', 'sib_minus_far'))]
    ratios = {k: v for k, v in RATIOS.items() if v[0] in quantities}
    sums, counts, abs_sums, excluded, partial = group_arrays(rows_by_key, group, scope, metric, quantities, worlds, local)
    out, draws_out = {}, {}
    for bs in BATCH_SETS:
        pos = batch_positions(bs, len(worlds))
        idx = index[bs]
        if all(np.array_equal(counts[:, :, 0], counts[:, :, qi]) for qi in range(len(quantities))):
            pts = A.pooled_point(sums, counts[:, :, 0], pos)
            ident = A.pooled_draws(sums, counts[:, :, 0], np.array([pos]))[0]
            draws = A.pooled_draws(sums, counts[:, :, 0], idx)
        else:
            pts, ident, draws = [], np.empty(len(quantities)), np.empty((idx.shape[0], len(quantities)))
            for qi in range(len(quantities)):
                s, c = sums[:, :, [qi]], counts[:, :, qi]
                pts.append(A.pooled_point(s, c, pos)[0])
                ident[qi] = A.pooled_draws(s, c, np.array([pos]))[0, 0]
                draws[:, qi] = A.pooled_draws(s, c, idx)[:, 0]
        point = dict(zip(quantities, pts))
        for qi, q in enumerate(quantities):   # vectorized identity draw equals the fsum point estimate
            n = float(counts[pos, :, qi].sum())
            if point[q] is None:
                require(not np.isfinite(ident[qi]), 'Pooling arithmetic differs')
            else:
                scale = max(1.0, float(abs_sums[pos, :, qi].sum()) / max(n, 1.0))   # mean absolute summand
                require(abs(ident[qi] - point[q]) <= A.CHECK_TOL * scale, 'Pooling arithmetic differs')
        res = {q: A.summarize_draws(point[q], draws[:, qi]) for qi, q in enumerate(quantities)}
        kept = {q: draws[:, qi] for qi, q in enumerate(quantities)}
        for name, (a, b) in ratios.items():
            ia, ib = quantities.index(a), quantities.index(b)
            values = A.ratio_values(draws[:, ia], draws[:, ib])
            res[name] = A.summarize_draws(A.ratio_point(point[a], point[b]), values)
            kept[name] = values
        ex = [e for e in excluded if worlds.index(e.split(':')[0]) in pos]
        out[bs] = dict(n_worlds=len(pos), records_excluded_nonfinite=ex, quantities=res)
        if partial:
            out[bs]['quantity_left_out_of_records'] = {q: [e for e in v if worlds.index(e.split(':')[0]) in pos] for q, v in partial.items()}
        draws_out[bs] = kept
    return out, (sums, counts, quantities), draws_out


def contrasts(pooled_metric, draws_metric):
    """Mirror of the frozen contrasts (plan saturation_contrasts) for the batch set 'all'."""
    out = {}
    for bs in BATCH_SETS:
        out[bs] = {}
        for name, (qa, ga), (qb, gb) in CONTRASTS:
            pa = pooled_metric[ga]['overall'][bs]['quantities'].get(qa)
            pb = pooled_metric[gb]['overall'][bs]['quantities'].get(qb)
            if pa is None or pb is None:
                continue
            point = None if pa['point'] is None or pb['point'] is None else pa['point'] - pb['point']
            out[bs][name] = A.summarize_draws(point, draws_metric[ga][bs][qa] - draws_metric[gb][bs][qb])
    return out


def tau_columns(tau_arrays):
    """The pooled-tau arrays of a group as (sums (W, K, 1), counts (W, K)) for pooled_point and pooled_draws."""
    sums, counts, quantities = tau_arrays
    it = quantities.index('tau')
    return sums[:, :, [it]], counts[:, :, it]


def t_unexposed_quantity(L, Wd, worlds, metric, index, tau_arrays):
    """Mirror of the frozen t_unexposed_quantity (plan T_policy.unexposed_strata_quantity) for the batch set 'all'.
    Changed: W worlds; under flag masking a unit without a pre-period loss is left out of its stratum's mean, and a
    stratum without any unit with a loss is left out for that world."""
    sums = np.zeros((len(worlds), 4, 1)); counts = np.zeros((len(worlds), 4))
    excluded = []
    for i, world in enumerate(worlds):
        if 'T' not in L[world] or 'C' not in L[world]:
            excluded.append(world)
            continue
        delta = L[world]['T'][metric][0] - L[world]['C'][metric][0]
        has = valid_of(Wd[world], metric)[0]
        for k in range(4):
            if k not in TP.t_strata(Wd[world]['w']):
                sel = has[16 * k:16 * k + 16]
                if sel.any():
                    sums[i, k, 0] = A.fmean(delta[16 * k:16 * k + 16][sel]); counts[i, k] = 1
    ts, tc = tau_columns(tau_arrays)
    out = {}
    for bs in BATCH_SETS:
        pos = batch_positions(bs, len(worlds))
        u_point = A.pooled_point(sums, counts, pos)[0]
        t_point = A.pooled_point(ts, tc, pos)[0]
        u_draws = A.pooled_draws(sums, counts, index[bs])[:, 0]
        t_draws = A.pooled_draws(ts, tc, index[bs])[:, 0]
        out[bs] = dict(worlds_excluded_nonfinite=[w for w in excluded if worlds.index(w) in pos],
                       mean_change_unexposed_strata=A.summarize_draws(u_point, u_draws),
                       ratio_to_tau_T=A.summarize_draws(A.ratio_point(u_point, t_point), A.ratio_values(u_draws, t_draws)))
    return out


# ---------------------------------------------------------------- unit-level bins, covariates, distance covariate

def far_distances(Wd, policy):
    """Plan distance_covariate: per world (unit, km) of the far units in the policy's scope (T: its two exposed strata);
    km = great-circle distance (DC.haversine, R = 6371.0088 km) to the nearest exposed non-sibling unit of the same world.
    Inputs only (no outcomes); the same unit selection as the frozen far_covariates."""
    out = {}
    twin = np.arange(64) ^ 1
    for world, wi in Wd.items():
        z = wi['masks'][policy]
        scope = np.isin(wi['strata'], S.scope_strata(policy, wi['w']))
        exposed = np.flatnonzero(z == 1)
        out[world] = [(int(u), min(float(wi['dist'][u, j]) for j in exposed if j != twin[u]))
                      for u in np.flatnonzero(scope) if z[u] == 0 and z[twin[u]] == 0]
    return out


def distance_bin(km):
    """Bins < 100, 100-300, 300-1000, >= 1000 km, lower edges inclusive."""
    return int(sum(km >= e for e in DISTANCE_EDGES))


def tertile_edges(cov, positions, worlds):
    """Mirror of the frozen tertile_edges with the domain's world list."""
    values = [r for i in positions for _, r in cov[worlds[i]]]
    return [float(x) for x in np.quantile(values, [1 / 3, 2 / 3])] if values else None


def unit_sums(L, Wd, worlds, policy, metric, cov, cov_edges, dcov):
    """Mirror of the frozen unit_sums. Changed: W worlds; units without a pre-period loss (flag masking) are left out.
    Added: sums and counts of the far units by distance bin."""
    n = len(worlds)
    sim = np.zeros((n, 3, 3)); simc = np.zeros((n, 3, 3))
    fixed = np.zeros((n, 3)); fixedc = np.zeros((n, 3)); terc = np.zeros((n, 3)); ters = np.zeros((n, 3))
    dsum = np.zeros((n, 4)); dcnt = np.zeros((n, 4))
    mom = np.zeros((n, 5))   # n, sum r, sum d, sum r^2, sum r*d
    excluded = []
    twin = np.arange(64) ^ 1
    for i, world in enumerate(worlds):
        wi = Wd[world]
        if not all(m in L[world] for m in ('C', policy)):
            excluded.append(world)
            continue
        delta = L[world][policy][metric][0] - L[world]['C'][metric][0]
        has = valid_of(wi, metric)[0]
        z = wi['masks'][policy]
        scope = np.isin(wi['strata'], S.scope_strata(policy, wi['w']))
        for u in np.flatnonzero(scope & has):
            b = A.bin_index(wi['sim_bin'][u // 2])
            g = 0 if z[u] == 1 else (1 if z[twin[u]] == 1 else 2)
            sim[i, b, g] += delta[u]; simc[i, b, g] += 1
        for u, r in cov[world]:
            if not has[u]:
                continue
            d = float(delta[u])
            fb = A.bin_index(r)
            fixed[i, fb] += d; fixedc[i, fb] += 1
            tb = A.bin_index(r, cov_edges)
            ters[i, tb] += d; terc[i, tb] += 1
            mom[i] += (1.0, r, d, r * r, r * d)
        for u, km in dcov[world]:
            if has[u]:
                b = distance_bin(km)
                dsum[i, b] += float(delta[u]); dcnt[i, b] += 1
    return dict(sim=sim, simc=simc, fixed=fixed, fixedc=fixedc, ters=ters, terc=terc, mom=mom, dsum=dsum, dcnt=dcnt), excluded


def bins_report(L, Wd, worlds, policy, metric, index, tau_arrays):
    """Mirror of the frozen bins_report (plan similarity_bins, exposure_mapping_covariate with the domain transform) for
    the batch set 'all'. Added for Q, L, S, T: the distance covariate (sigma_far per distance bin, its count and its ratio
    to the pooled tau of the policy, T by its stratum rule; bootstrap with the shared draws)."""
    cov = A.far_covariates(Wd, policy)
    dcov = far_distances(Wd, policy)
    ts, tc = tau_columns(tau_arrays)
    out = {}
    for bs in BATCH_SETS:
        pos = np.array(batch_positions(bs, len(worlds)))
        edges = tertile_edges(cov, pos, worlds) if policy not in HALF else None
        u, excluded = unit_sums(L, Wd, worlds, policy, metric, cov, edges or (0.3, 0.6), dcov)
        di = index[bs]
        pm, pc = A.unit_means(u['sim'], u['simc'], pos)
        dm, _ = A.unit_means(u['sim'], u['simc'], di)
        t_point = A.pooled_point(ts, tc, list(pos))[0]
        t_draws = A.pooled_draws(ts, tc, di)[:, 0]
        rows = {}
        for b, label in enumerate(BINS):
            tau_b, sib_b, far_b = (A.num(pm[b, g]) for g in range(3))
            row = dict(n_exposed=int(pc[b, 0]), n_sib=int(pc[b, 1]), n_far=int(pc[b, 2]),
                       tau=A.summarize_draws(tau_b, dm[:, b, 0]), sigma_sib=A.summarize_draws(sib_b, dm[:, b, 1]),
                       lambda_sib=A.summarize_draws(A.ratio_point(sib_b, tau_b), A.ratio_values(dm[:, b, 1], dm[:, b, 0])))
            if policy not in HALF:
                row['sigma_far'] = A.summarize_draws(far_b, dm[:, b, 2])
                row['lambda_far'] = A.summarize_draws(A.ratio_point(far_b, tau_b), A.ratio_values(dm[:, b, 2], dm[:, b, 0]))
                row['sib_minus_far'] = A.summarize_draws(None if sib_b is None or far_b is None else sib_b - far_b, dm[:, b, 1] - dm[:, b, 2])
            rows[label] = row
        res = dict(worlds_excluded_nonfinite=[w for w in excluded if worlds.index(w) in pos], bins=rows)
        if policy not in HALF:
            covr = {}
            for kind, s_key, c_key, labels in (('fixed_bins', 'fixed', 'fixedc', BINS), ('tertiles', 'ters', 'terc', TERTILES)):
                pmean, pcount = A.unit_means(u[s_key], u[c_key], pos)
                dmean, _ = A.unit_means(u[s_key], u[c_key], di)
                covr[kind] = {lab: dict(n_far=int(pcount[b]), sigma_far=A.summarize_draws(A.num(pmean[b]), dmean[:, b]),
                                        sigma_far_over_pooled_tau=A.summarize_draws(A.ratio_point(A.num(pmean[b]), t_point),
                                                                                    A.ratio_values(dmean[:, b], t_draws)))
                              for b, lab in enumerate(labels)}
            covr['tertile_edges'] = edges
            wm = A.within_moments(u['mom'])
            sp = A.within_slope(wm[pos].sum(axis=0))
            sd = A.within_slope(wm[di].sum(axis=1))
            covr['within_world_slope'] = dict(far_change_per_unit_covariate=A.summarize_draws(A.num(sp), sd),
                                              over_pooled_tau=A.summarize_draws(A.ratio_point(A.num(sp), t_point), A.ratio_values(sd, t_draws)))
            res['exposure_mapping_covariate'] = covr
            pmean, pcount = A.unit_means(u['dsum'], u['dcnt'], pos)
            dmean, _ = A.unit_means(u['dsum'], u['dcnt'], di)
            res['distance_covariate'] = dict(
                edges_km=list(DISTANCE_EDGES),
                bins={lab: dict(n_far=int(pcount[b]), sigma_far=A.summarize_draws(A.num(pmean[b]), dmean[:, b]),
                                sigma_far_over_pooled_tau=A.summarize_draws(A.ratio_point(A.num(pmean[b]), t_point),
                                                                            A.ratio_values(dmean[:, b], t_draws)))
                      for b, lab in enumerate(DISTANCE_BINS)})
        out[bs] = res
    return out


# ---------------------------------------------------------------- spatial bootstrap and hemispheres

def spatial_index(master, n_worlds, n_clusters):
    """Plan spatial_bootstrap.generator: rng = default_rng(SeedSequence([master_seed, 41])); for each of the 10,000 draws
    first the world draw rng.integers(0, W, size=W), then the cluster draw rng.integers(0, K, size=K), both returned as
    multiplicities ((B, W) and (B, K))."""
    rng = np.random.default_rng(np.random.SeedSequence([master, SPATIAL_KEY]))
    wm, cm = np.zeros((DRAWS, n_worlds)), np.zeros((DRAWS, n_clusters))
    for b in range(DRAWS):
        wm[b] = np.bincount(rng.integers(0, n_worlds, size=n_worlds), minlength=n_worlds)
        cm[b] = np.bincount(rng.integers(0, n_clusters, size=n_clusters), minlength=n_clusters)
    return wm, cm


def spatial_pool(vals, wm):
    """Mirror of pooled_draws for record values that change with the draw. vals: (B, W, P, C) record values (NaN:
    undefined or no record); wm: (B, W) world multiplicities. Per column the multiplicity-weighted sum of the defined
    values over the multiplicity-weighted number of defined records, columns weighted equally; NaN when a column has
    no defined record in the draw."""
    defined = np.isfinite(vals)
    s = np.where(defined, vals, 0.0).sum(axis=2)
    c = defined.sum(axis=2).astype(np.float64)
    ss, cc = np.einsum('bw,bwc->bc', wm, s), np.einsum('bw,bwc->bc', wm, c)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = ss / np.where(cc > 0, cc, 1.0)
    m[cc == 0] = np.nan
    return m.mean(axis=1)


def spatial_group(L, Wd, worlds, group, cidx, wm, cm):
    """Plan spatial_bootstrap.weights for one group (scaled MAE, overall scope): per draw every within-stratum mean of the
    scorer (tau, sigma_sib, sigma_far) becomes the weighted mean over the same units with weight = multiplicity of the
    unit's cluster (cm: (B, K)); a stratum whose units of the group all have weight 0 is left out of the equal-weight
    average over strata (T: one column per stratum of t_strata); the world records are pooled with the world
    multiplicities (wm: (B, W)) by spatial_pool; sib_minus_far is the pooled sigma_sib minus the pooled sigma_far, as for
    the main pooled quantities (plan spatial_bootstrap.quantities); ratios as RATIOS. Returns per-draw arrays."""
    pols = HALF if group == 'half_pooled' else (group,)
    qs = ('tau', 'sigma_sib') if group == 'half_pooled' else ('tau', 'sigma_sib', 'sigma_far')
    B, K = cm.shape
    ncol = 4 if group == 'T' else 1
    twin = np.arange(64) ^ 1
    numer, denom, slots = [], [], []
    for i, world in enumerate(worlds):
        wi = Wd[world]
        for p, pol in enumerate(pols):
            if not all(m in L[world] for m in ('F', pol, 'C')):
                continue          # nonfinite job: the record is undefined
            delta = L[world][pol][PRIMARY][0] - L[world]['C'][PRIMARY][0]
            z = wi['masks'][pol]
            sel = dict(tau=z == 1, sigma_sib=(z == 0) & (z[twin] == 1), sigma_far=(z == 0) & (z[twin] == 0))
            strata = S.scope_strata(pol, wi['w'])
            for q in qs:
                if not all(((wi['strata'] == k) & sel[q]).any() for k in strata):
                    continue      # structurally undefined (S.optional_mean)
                for k in strata:
                    m = (wi['strata'] == k) & sel[q]
                    numer.append(np.bincount(cidx[world][m], weights=delta[m], minlength=K))
                    denom.append(np.bincount(cidx[world][m], minlength=K).astype(np.float64))
                    slots.append((i, p, k, q))
    vals = {q: np.full((B, len(worlds), len(pols), ncol), np.nan) for q in qs}
    if slots:
        num, den = cm @ np.stack(numer, axis=1), cm @ np.stack(denom, axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            means = num / np.where(den > 0, den, 1.0)
        means[den == 0] = np.nan
        if group == 'T':
            for j, (i, p, k, q) in enumerate(slots):
                vals[q][:, i, p, k] = means[:, j]
        else:
            acc = {}
            for j, (i, p, k, q) in enumerate(slots):
                s, c = acc.setdefault((i, p, q), (np.zeros(B), np.zeros(B)))
                ok = np.isfinite(means[:, j])
                s += np.where(ok, means[:, j], 0.0)
                c += ok
            for (i, p, q), (s, c) in acc.items():
                with np.errstate(invalid='ignore', divide='ignore'):
                    vals[q][:, i, p, 0] = np.where(c > 0, s / np.where(c > 0, c, 1.0), np.nan)
    out = {q: spatial_pool(v, wm) for q, v in vals.items()}
    if 'sigma_far' in out:
        out['sib_minus_far'] = out['sigma_sib'] - out['sigma_far']   # pooled minus pooled (NaN where either is undefined)
    for name, (a, b) in RATIOS.items():
        if a in out and b in out:
            out[name] = A.ratio_values(out[a], out[b])
    return out


def spatial_clusters(Wd, worlds):
    """Sorted labels of the clusters that hold an evaluation unit of any world, and per world the cluster index of each unit."""
    labels = sorted({c for w in worlds for c in Wd[w]['cluster']})
    position = {c: i for i, c in enumerate(labels)}
    return labels, {w: np.array([position[c] for c in Wd[w]['cluster']], dtype=np.int64) for w in worlds}


def spatial_bootstrap(L, Wd, worlds, domain, master, pooled):
    """Plan spatial_bootstrap (sensitivity): intervals from the world x cluster draws; points are the main estimates."""
    labels, cidx = spatial_clusters(Wd, worlds)
    wm, cm = spatial_index(master, len(worlds), len(labels))
    out = {}
    for group in SPATIAL_GROUPS:
        draws = spatial_group(L, Wd, worlds, group, cidx, wm, cm)
        main = pooled[PRIMARY][group]['overall']['all']['quantities']
        out[group] = {q: A.summarize_draws(main[q]['point'], draws[q]) for q in SPATIAL_QUANTITIES if q in draws}
    units = np.bincount(np.concatenate([cidx[w] for w in worlds]), minlength=len(labels))
    return dict(status='sensitivity', metric=PRIMARY, scope='overall',
                clusters=dict(rule='HUC2 (first two digits of huc8)' if domain == 'usgs' else '5-degree cells (floor(lat / 5), floor(lon / 5))',
                              K=len(labels), labels=[label_text(c) for c in labels], evaluation_units=[int(x) for x in units]),
                generator=dict(seed_sequence=[master, SPATIAL_KEY], draws=DRAWS,
                               order='per draw: world draw rng.integers(0, W, size=W), then cluster draw rng.integers(0, K, size=K)'),
                point='main point estimates (all weights 1)', quantities=out)


def hemispheres(L, Wd, worlds, local, index):
    """Plan hemispheres (GHCN, descriptive): the records of every world recomputed with only the units of one hemisphere
    (a pair belongs to the hemisphere of the mean latitude of its two stations, north if >= 0) by record_subset; strata
    without units of the required group are left out; pooled (pooled_group) and bootstrapped with the main draws; scaled
    MAE; the spatial_bootstrap quantities, (sigma_sib - sigma_far)/tau as the pooled sigma_sib minus the pooled sigma_far
    over the pooled tau; reported with the pairs and worlds of each hemisphere and the unit counts; a quantity without
    the units it needs is undefined (no minimum count)."""
    out = {}
    for h in HEMISPHERES:
        rows, per_world = {}, {}
        for world in worlds:
            wi = Wd[world]
            inside = np.array([x == h for x in wi['hemisphere']])
            per_world[world] = int(inside[0::2].sum())
            keep = np.broadcast_to(inside, (3, 64))
            for pol in ('Q', 'L', 'S', 'T') + HALF:
                scopes = ('overall',) + (tuple(f'stratum_{k}' for k in TP.t_strata(wi['w'])) if pol == 'T' else ())
                for scope in scopes:
                    key = (world, PRIMARY, pol, scope)
                    if not all(m in L[world] for m in ('F', pol, 'C')):
                        rows[key] = dict(defined=False)
                        continue
                    in_scope = np.isin(S.STRATA_LAYOUT, S.scope_strata(pol, wi['w'], scope))
                    rec = record_subset({m: L[world][m][PRIMARY] for m in ('F', pol, 'C')}, pol, 'C', wi['masks'][pol], wi['w'], scope, keep)
                    sib_far = None if rec['sigma_sib'] is None or rec['sigma_far'] is None else rec['sigma_sib'] - rec['sigma_far']
                    rows[key] = dict(defined=True, sib_minus_far=sib_far, unit_periods_left_out=int((~keep[:, in_scope]).sum()), **rec)
        groups = {}
        for group in SPATIAL_GROUPS:
            qs = ['tau', 'sigma_sib'] + ([] if group == 'half_pooled' else ['sigma_far'])
            res, _, dr = pooled_group(rows, group, 'overall', PRIMARY, index, worlds, local, quantities=qs)
            r, d = res['all'], dr['all']
            quantities = dict(r['quantities'])
            if 'sigma_far' in qs:            # pooled sigma_sib minus pooled sigma_far, over the pooled tau
                p = {q: quantities[q]['point'] for q in qs}
                diff = None if p['sigma_sib'] is None or p['sigma_far'] is None else p['sigma_sib'] - p['sigma_far']
                quantities['sib_minus_far_over_tau'] = A.summarize_draws(A.ratio_point(diff, p['tau']),
                                                                         A.ratio_values(d['sigma_sib'] - d['sigma_far'], d['tau']))
            pols = HALF if group == 'half_pooled' else (group,)
            counts = {pol: dict(n_exposed=sum(rows[(w, PRIMARY, pol, 'overall')].get('n_exposed', 0) for w in worlds),
                                n_sib=sum(rows[(w, PRIMARY, pol, 'overall')].get('n_sib', 0) for w in worlds),
                                n_far=sum(rows[(w, PRIMARY, pol, 'overall')].get('n_far', 0) for w in worlds),
                                worlds_with_tau=sum(1 for w in worlds if rows[(w, PRIMARY, pol, 'overall')].get('tau') is not None))
                      for pol in pols}
            groups[group] = dict(quantities={q: quantities[q] for q in SPATIAL_QUANTITIES if q in quantities},
                                 unit_counts=counts, records_excluded_nonfinite=r['records_excluded_nonfinite'],
                                 quantity_left_out_of_records=r.get('quantity_left_out_of_records', {}))
        out[h] = dict(pairs=sum(per_world.values()), worlds=sum(1 for n in per_world.values() if n), pairs_per_world=per_world,
                      groups=groups)
    return dict(status='descriptive', rule='a pair belongs to the hemisphere of the mean latitude of its two stations, north if >= 0',
                metric=PRIMARY, scope='overall', bootstrap='main draws (key 40)',
                undefined='a quantity is undefined where a hemisphere lacks the units it needs; no minimum count', hemispheres=out)


# ---------------------------------------------------------------- bridge, cross-domain, diagnostics

def control_bridge(rows_by_key, bridge_worlds):
    """Mirror of the frozen control_bridge (plan control_bridge). Changed: comparisons Z vs Z_sd and Q vs Q_sd with
    controls C and C_sd on the domain's bridge worlds; difference = same-date (Z_sd or Q_sd vs C_sd) minus previous-year
    (Z or Q vs C), i.e. the bridge record minus the main record (the reverse of the Wikipedia order, where the main
    records were the same-date ones); every metric of the domain."""
    out = {}
    spec = dict(Z=('Z_sd', ('tau', 'sigma_sib', 'DE', 'sigma_T_near', 'sigma_T_far')),
                Q=('Q_sd', ('tau', 'sigma_sib', 'sigma_far', 'sib_minus_far', 'DE', 'sigma_T_near', 'sigma_T_far')))
    for metric in METRICS:
        out[metric] = {}
        for main, (bridge, qs) in spec.items():
            per_world = {}
            for world in bridge_worlds:
                a, b = rows_by_key[(world, metric, main, 'overall')], rows_by_key[(world, metric, bridge, 'overall')]
                if not (a['defined'] and b['defined']) or any(a[q] is None or b[q] is None for q in qs):
                    per_world[world] = None
                    continue
                per_world[world] = {q: dict(same_date=b[q], previous_year=a[q], difference=b[q] - a[q]) for q in qs}
            defined = [v for v in per_world.values() if v is not None]
            mean = {q: dict(same_date=A.fmean([v[q]['same_date'] for v in defined]), previous_year=A.fmean([v[q]['previous_year'] for v in defined]),
                            difference=A.fmean([v[q]['difference'] for v in defined])) for q in qs} if defined else None
            out[metric][f'{main}_vs_{bridge}'] = dict(per_world=per_world, mean_over_worlds=mean, n_worlds=len(defined),
                                                      difference='same-date (bridge, control C_sd) minus previous-year (main, control C)')
    return out


def wiki_pinned(fr, family, files):
    """Whether the family's Wikipedia RESULT.json and DRAWS.npz (files: result and draws, each with sha256) equal
    wikipedia_inputs of the domain-run freeze record fr."""
    pin = (fr.get('wikipedia_inputs') or {}).get(family) or {}
    return all((pin.get(k) or {}).get('sha256') == files[k]['sha256'] for k in ('result', 'draws'))


def wikipedia_tau(family, wiki_dir, wiki_freeze, fr=None):
    """The family's Wikipedia per-draw pooled tau (DRAWS.npz of the frozen Wikipedia analysis, keys
    scaled_mae__<group>__<batch_set>__tau, batch sets all16 and batch2) and its point estimates (RESULT.json next to
    it). With the domain-run freeze record fr (outside the test mode) both files must equal its wikipedia_inputs. The
    result must come from the frozen Wikipedia analysis of this family, and DRAWS.npz must be the file it names."""
    wiki_dir = Path(wiki_dir)
    rpath, dpath = wiki_dir / 'RESULT.json', wiki_dir / 'DRAWS.npz'
    require(rpath.is_file() and dpath.is_file(), 'Wikipedia RESULT.json or DRAWS.npz missing: ' + str(wiki_dir))
    provenance = dict(result=dict(path=A.rel(rpath), sha256=X.file_sha(rpath)), draws=dict(path=A.rel(dpath), sha256=X.file_sha(dpath)))
    require(fr is None or wiki_pinned(fr, family, provenance),
            'Wikipedia RESULT.json or DRAWS.npz differs from the domain-run freeze record (wikipedia_inputs): ' + family)
    res = json.loads(rpath.read_text())
    require(res.get('status') == WIKI_STATUS and res.get('family') == family and res.get('analysis_script_sha256') == wiki_freeze['analysis_script_sha256']
            and res.get('plan_sha256') == wiki_freeze['plan_sha256'], 'Wikipedia result not from the frozen Wikipedia analysis of this family')
    require(X.file_sha(dpath) == res['draws_file']['sha256'], 'Wikipedia DRAWS.npz differs from its result')
    draws, points = {}, {}
    with np.load(dpath, allow_pickle=False) as z:
        for g in TAU_RATIO_GROUPS:
            for bs in WIKI_BATCH_SETS:
                key = f'{PRIMARY}__{g}__{bs}__tau'
                require(key in z.files and z[key].shape == (DRAWS,), 'Wikipedia per-draw tau missing: ' + key)
                draws[(g, bs)] = z[key].astype(np.float64)
                points[(g, bs)] = res['pooled'][PRIMARY][g]['overall'][bs]['quantities']['tau']['point']
    return draws, points, provenance


def tau_ratio_values(domain_point, domain_draws, wiki_point, wiki_draws):
    """Plan cross_domain.tau_ratio for one group and Wikipedia batch set: draw b of the domain over draw b of Wikipedia;
    point = ratio of the two point estimates; draws with an undefined or zero Wikipedia tau are dropped and counted."""
    values = A.ratio_values(domain_draws, wiki_draws)
    bad = ~np.isfinite(wiki_draws) | (wiki_draws == 0)
    return dict(A.summarize_draws(A.ratio_point(domain_point, wiki_point), values), domain_tau_point=A.num(domain_point),
                wikipedia_tau_point=A.num(wiki_point), wikipedia_draws_undefined_or_zero=int(bad.sum())), values


def cross_domain(plan, pooled, keep, wiki):
    """Plan cross_domain: the primary quantities (pooled sib_minus_far and its ratio to tau for Q, L, S, T; scaled MAE,
    overall) and the tau ratio to Wikipedia (Z, half_pooled; Wikipedia batch sets all16 and batch2). The per-draw tau
    ratios are added to DRAWS.npz (keep)."""
    draws_w, points_w, provenance = wiki
    primary = {g: {q: pooled[PRIMARY][g]['overall']['all']['quantities'][q] for q in ('sib_minus_far', 'sib_minus_far_over_tau')}
               for g in ('Q', 'L', 'S', 'T')}
    ratio = {}
    for g in TAU_RATIO_GROUPS:
        ratio[g] = {}
        for bs in WIKI_BATCH_SETS:
            res, values = tau_ratio_values(pooled[PRIMARY][g]['overall']['all']['quantities']['tau']['point'], keep[f'{PRIMARY}__{g}__all__tau'],
                                           points_w[(g, bs)], draws_w[(g, bs)])
            ratio[g][f'wikipedia_{bs}'] = res
            keep[f'{PRIMARY}__{g}__all__tau_over_wikipedia_{bs}'] = values
    return dict(primary=primary, tau_ratio=ratio, tau_ratio_inputs=provenance, interpretation=plan['cross_domain']['interpretation'])


def diagnostics(Wd, worlds, transform):
    """Mirror of the frozen diagnostics. Changed: first differences of the domain transform (plan
    diagnostics.reserve_probe_correlation), C_sd on the bridge worlds, the stratification similarity of the world metadata
    next to the weekday-removed first-difference measure, the batch set 'all'."""
    probe = {}
    for world in worlds:
        wi = Wd[world]
        targets = diff_unit_vectors(wi['ev']['pre_target'], transform)
        row = {}
        for pol in ('C', 'C_sd') if wi['bridge'] else ('C',):
            frag, _ = M.load_policy(world, dict(files=wi['files']), pol)
            labels = diff_unit_vectors(frag[192:256, X.C_LEN:], transform)
            c = np.abs(labels @ targets.T)
            i, j = np.unravel_index(int(np.argmax(c)), c.shape)
            row[pol] = dict(max_abs_first_difference_correlation=float(c[i, j]), probe_slot=int(i), evaluation_unit=int(j))
        probe[world] = row
    measures = {world: [dict(pair_id=p, stratum=int(Wd[world]['strata'][2 * p]), stratification_similarity=Wd[world]['sim_strat'][p],
                             first_difference_measure=Wd[world]['sim_bin'][p], bin=BINS[A.bin_index(Wd[world]['sim_bin'][p])],
                             distance_km=Wd[world]['pair_km'][p]) for p in range(32)]
                for world in worlds}
    strata = {}
    for bs in BATCH_SETS:
        ws = [worlds[i] for i in batch_positions(bs, len(worlds))]
        strata[bs] = {}
        for k in range(4):
            a = [m['stratification_similarity'] for w in ws for m in measures[w] if m['stratum'] == k]
            b = [m['first_difference_measure'] for w in ws for m in measures[w] if m['stratum'] == k]
            strata[bs][f'stratum_{k}'] = dict(pairs=len(a), stratification_similarity=dict(min=min(a), mean=A.fmean(a), max=max(a)),
                                              first_difference_measure=dict(min=min(b), mean=A.fmean(b), max=max(b)),
                                              bin_counts={BINS[i]: sum(A.bin_index(x) == i for x in b) for i in range(3)})
    return dict(reserve_probe_correlation=probe, similarity_measures=measures, strata_by_measure=strata)


ANALYSIS_MAP = {
    'base_plan_items_per_family_and_domain': dict(output='pooled, saturation_contrasts, T_unexposed_strata, bins, control_bridge, diagnostics',
                                                  batch_set='all', confirmatory='all worlds of the domain'),
    'block1_preregistered_items_per_family': dict(output='block1_analysis; lag-1: block1_analysis_lag1; tables in block1_files',
                                                  batch_set='all'),
    'sigma_sib_sigma_far_lambda_sib_lambda_far': dict(output='pooled.<metric>.<group>.<scope>.all.quantities', confirmatory='all'),
    'composition_identity': dict(output='composition_identity; per record composition_identity_residual in RECORDS.csv', confirmatory='all'),
    'saturation_dependence': dict(output='pooled (groups by global saturation) and saturation_contrasts', confirmatory='all'),
    'T_scoring_and_unexposed_strata': dict(output='pooled.<metric>.T and T_unexposed_strata', confirmatory='all'),
    'recovery_fractions': dict(output='pooled recovery_G, recovery_T_near, recovery_T_far, recovery_Theta_near, recovery_Theta_far', batch_set='all'),
    'similarity_bins_and_covariate': dict(output='bins.<metric>.<policy>.all (exposure_mapping_covariate inside each policy)', transform='domain'),
    'distance_covariate': dict(output='bins.<metric>.<policy>.all.distance_covariate (Q, L, S, T)'),
    'flagged_target_masking': dict(output="metric 'scaled_mae_flag_masked' in every table; flag_masking"),
    'lag1_sensitivity': dict(output="metric 'scaled_mae_lag1' in every table; block1_analysis_lag1"),
    'spatial_bootstrap': dict(output='spatial_bootstrap', status='sensitivity'),
    'hemispheres': dict(output='hemispheres', domain='ghcn'),
    'control_bridge': dict(output='control_bridge', worlds='bridge worlds (world metadata bridge = true)'),
    'cross_domain_primary': dict(output='cross_domain.primary (scaled_mae, overall; values of pooled)'),
    'cross_domain_tau_ratio': dict(output='cross_domain.tau_ratio (Z and half_pooled over Wikipedia all16 and batch2); per-draw values in DRAWS.npz'),
    'cross_family': dict(output='evidence/tpami_domain_v01/<domain>/CROSS_FAMILY_v01.json (cross-family mode of this script)'),
    'diagnostics': dict(output='diagnostics'),
}


# ---------------------------------------------------------------- main analysis

def analyze(domain, family, verification_a, verification_b=None, worlds_dir=None, acquisition_dir=None, wiki_dir=None):
    """Mirror of the frozen analyze for one family and domain. Returns (result, rows, Block-1 rows, keep)."""
    plan, freeze, wiki_freeze = verify_frozen()
    freeze_utc = A.utc(freeze['created_utc'])
    d = M.design()
    require(family in X.FAMILIES and isinstance(d['learning_rates'][family], float), 'Family without a frozen learning rate')
    dom = domain_inputs(domain, d, worlds_dir, acquisition_dir)
    worlds = list(dom['worlds'])
    Wd = {w: world_inputs(w, dom) for w in worlds}
    local = {w: Wd[w]['w'] for w in worlds}
    require(wiki_dir is None or X.TEST_MODE, '--wiki-evidence is accepted only in the test mode')
    wiki = wikipedia_tau(family, wiki_dir if wiki_dir is not None else WIKI_EVIDENCE / family, wiki_freeze,
                         None if X.TEST_MODE else freeze)
    names = session_names(family, domain, len(worlds))
    require((verification_b is not None) == (len(names) == 2),
            f'One verification record per session of the family and domain is required: {", ".join(names)}')
    sessions, preds = {}, {}
    for session, ver in zip(names, (verification_a, verification_b)):
        run, vrec = session_run(session, domain, ver, freeze, dom)
        jobs, recs, pr = verify_session(session, run, d, Wd, dom, freeze_utc, A.utc(vrec['jobs_completed_utc']), vrec['gpu'], worlds_dir)
        sessions[session] = A.engineering(session, jobs, recs, pr, vrec)
        sessions[session]['verification_record'] = dict(path=A.rel(ver), sha256=X.file_sha(ver))
        preds.update(pr)
    require(len({e['initial_state_sha256'] for e in sessions.values()}) == 1, 'The sessions started from different initial states')
    L = {}
    for world in worlds:
        L[world] = {m: losses_of(p, Wd[world]) for m, p in world_models(family, domain, world, Wd[world], preds).items() if p is not None}
    rows = [r for world in worlds for r in world_records(family, world, Wd[world], L[world])]
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows), 'Duplicate record key')
    index = bootstrap_index(dom['master'], len(worlds))
    pooled, t_extra, bins, contrast, keep = {}, {}, {}, {}, {}
    for metric in METRICS:
        pooled[metric], bins[metric], draws_metric = {}, {}, {}
        for group in GROUPS:
            pooled[metric][group] = {}
            for scope in SCOPES:
                res, arrays, dr = pooled_group(by_key, group, scope, metric, index, worlds, local)
                pooled[metric][group][scope] = res
                if scope == 'overall':
                    draws_metric[group] = dr
                    keep[f'{metric}__{group}__all__tau'] = dr['all']['tau']
                    if metric == PRIMARY:
                        for q in KEPT_PRIMARY:
                            if q in dr['all']:
                                keep[f'{metric}__{group}__all__{q}'] = dr['all'][q]
                    if group == 'T':
                        t_extra[metric] = t_unexposed_quantity(L, Wd, worlds, metric, index, arrays)
                    if group in TREATED:
                        bins[metric][group] = bins_report(L, Wd, worlds, group, metric, index, arrays)
        contrast[metric] = contrasts(pooled[metric], draws_metric)
    block1, b1_rows = {}, {}
    for label, key, _ in BLOCK1_RUNS:          # the frozen Block-1 summary (plan block1_analysis), batch set 'all'
        block1[label] = {}
        for bs in BATCH_SETS:
            res, r, p = A.block1_analysis([worlds[i] for i in batch_positions(bs, len(worlds))], Wd, L, key)
            block1[label][bs] = res
            b1_rows[label] = (r, p)
    defined = [r for r in rows if r['defined']]
    comp = {bs: A.max_or_none(r['composition_identity_residual'] for r in defined) for bs in BATCH_SETS}
    bridge_worlds = [w for w in worlds if Wd[w]['bridge']]
    flag_summary = dict(rule=plan['metrics']['flagged_target_masking'],
                        flagged_target_days=int(sum(int(Wd[w]['flags'].sum()) for w in worlds)),
                        unit_periods_without_loss=int(sum(int((~Wd[w]['valid']).sum()) for w in worlds)),
                        per_world={w: dict(flagged_target_days={p: int(Wd[w]['flags'][t].sum()) for t, p in enumerate(X.PERIODS)},
                                           unit_periods_without_loss=[[X.PERIODS[int(t)], int(u)] for t, u in zip(*np.nonzero(~Wd[w]['valid']))])
                                   for w in worlds})
    result = dict(
        status=status_name(), test_mode=bool(X.TEST_MODE), domain=domain, family=family, created_utc=now(),
        plan_sha256=PLAN_SHA, base_plan_sha256=A.PLAN_SHA, scorer_sha256=A.SCORER_SHA,
        wikipedia_analysis_script_sha256=X.file_sha(Path(A.__file__)), analysis_script_sha256=X.file_sha(Path(__file__)),
        freeze_record=dict(path=A.rel(FREEZE_RECORD), sha256=X.file_sha(FREEZE_RECORD), created_utc=freeze['created_utc']),
        freeze_before_first_job=all(A.utc(e['first_job_started_utc']) > freeze_utc for e in sessions.values()),
        design_sha256=M.DESIGN_SHA, learning_rate=d['learning_rates'][family],
        sources={k: X.file_sha(ROOT / k) for k in SOURCES},
        worlds=dict(path=A.rel(dom['dir']), manifest_sha256=dom['manifest_sha'], mode=dom['manifest']['mode'], pinned=dom['pins'] is not None,
                    W=len(worlds), bridge_worlds=bridge_worlds),
        domain_design=dict(dom['design'], master_seed=dom['master']), stations=dom['candidates'],
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        stratum_upper_bounds=dom['manifest'].get('similarity_stratum_upper_bounds'),
        metrics=dict(primary='scaled_mae (frozen lag-7 scale)', secondary='mae', sensitivity='scaled_mae_lag1 (mean absolute first difference over pre_context)',
                     flag_masked=FLAG + ' (preregistered sensitivity: flagged target days masked for every model alike)'),
        batch_sets=dict(all=list(worlds)), analysis_map=dict(ANALYSIS_MAP, not_applicable=plan.get('not_applicable')),
        bootstrap=dict(seed_sequence=[dom['master'], MAIN_KEY], draws=DRAWS, interval='numpy.quantile [0.025, 0.975], linear'),
        saturation=A.SATURATION, engineering=sessions,
        record_count=len(rows), defined_record_count=len(defined),
        max_identity_residual=A.max_or_none(r['max_identity_residual'] for r in defined),
        composition_identity=dict(max_residual_by_batch_set=comp, tolerance=S.RELATIVE_TOLERANCE),
        flag_masking=flag_summary, pooled=pooled, saturation_contrasts=contrast, T_unexposed_strata=t_extra, bins=bins, **block1,
        control_bridge=control_bridge(by_key, bridge_worlds),
        spatial_bootstrap=spatial_bootstrap(L, Wd, worlds, domain, dom['master'], pooled),
        hemispheres=hemispheres(L, Wd, worlds, local, index) if domain == 'ghcn' else None,
        cross_domain=cross_domain(plan, pooled, keep, wiki),
        diagnostics=diagnostics(Wd, worlds, dom['transform']), p_values=None, plan_notes=PLAN_NOTES,
        interpretation=plan['interpretation'])
    return result, rows, b1_rows, keep


def write_outputs(out_dir, result, rows, b1, keep):
    """RESULT.json, RECORDS.csv, DRAWS.npz and the Block-1 tables as the frozen main writes them (BLOCK1_RECORDS.csv,
    BLOCK1_PAIRS.csv and their _LAG1 versions), the latter listed in RESULT.json (block1_files) with their SHA-256."""
    buf = io.BytesIO()
    np.savez(buf, **dict(sorted(keep.items())))
    draws_bytes = buf.getvalue()
    result['draws_file'] = dict(path='DRAWS.npz', sha256=hashlib.sha256(draws_bytes).hexdigest(),
                                keys=('<metric>__<group>__all__<quantity>: per-draw pooled values (overall scope): tau for every metric; '
                                      'lambda_sib, lambda_far and the recovery fractions for scaled_mae; tau_over_wikipedia_<all16|batch2> '
                                      'for Z and half_pooled (scaled_mae)'))
    tables = {}
    for label, _, suffix in BLOCK1_RUNS:
        r, p = b1[label]
        tables[label] = {kind: (f'BLOCK1_{kind.upper()}{suffix}.csv', A.csv_text(x).encode()) for kind, x in (('records', r), ('pairs', p))}
    result['block1_files'] = {label: {kind: dict(path=name, sha256=hashlib.sha256(data).hexdigest()) for kind, (name, data) in t.items()}
                              for label, t in tables.items()}
    out_dir.mkdir(parents=True)
    (out_dir / 'DRAWS.npz').write_bytes(draws_bytes)
    (out_dir / 'RESULT.json').write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    (out_dir / 'RECORDS.csv').write_text(A.csv_text(rows))
    for t in tables.values():
        for name, data in t.values():
            (out_dir / name).write_bytes(data)


# ---------------------------------------------------------------- cross-family mode

def parse_row(row):
    """A RECORDS.csv row with its types restored (as scripts/cross_family_tpami_main_wiki_v01.py parse)."""
    out = {}
    for k, v in row.items():
        if k in TEXT_FIELDS:
            out[k] = v
        elif v == '':
            out[k] = None
        elif v in ('True', 'False'):
            out[k] = v == 'True'
        elif v.startswith('['):
            out[k] = json.loads(v)
        else:
            out[k] = float(v)
    return out


def resolved(path_text):
    p = Path(path_text)
    return p if p.is_absolute() else ROOT / p


def family_outputs(domain, family, results_root):
    folder = Path(results_root) / domain / family
    res = json.loads((folder / 'RESULT.json').read_text())
    require(res.get('status') == status_name() and res.get('domain') == domain and res.get('family') == family, 'Result not usable: ' + family)
    require(res['analysis_script_sha256'] == X.file_sha(Path(__file__)) and res['plan_sha256'] == PLAN_SHA,
            'The analysis script or plan changed since the family was analysed: ' + family)
    require(X.file_sha(folder / 'DRAWS.npz') == res['draws_file']['sha256'], 'DRAWS.npz differs from its result: ' + family)
    path = folder / 'RECORDS.csv'
    rows = [parse_row(r) for r in csv.DictReader(path.open())]
    require(all(r['family'] == family for r in rows), 'RECORDS.csv of another family: ' + family)
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows), 'Duplicate record key in RECORDS.csv: ' + family)
    return res, by_key, dict(records_sha256=X.file_sha(path), result_sha256=X.file_sha(folder / 'RESULT.json'),
                             draws_sha256=res['draws_file']['sha256'], analysis_script_sha256=res['analysis_script_sha256'],
                             plan_sha256=res['plan_sha256'])


def cross_family(domain, families, metrics=(PRIMARY,), results_root=OUT_ROOT):
    """Plan cross_family: paired differences between families within a domain, recomputed from the families'
    RECORDS.csv with the shared domain draws (as scripts/cross_family_tpami_main_wiki_v01.py for Wikipedia). Every pooled
    point and interval recomputed from RECORDS.csv must equal the family's RESULT.json first; the tau ratio to Wikipedia
    is recomputed from the domain draws and the Wikipedia draws named in each family's result, which outside the test
    mode must be those pinned by the domain-run freeze record."""
    _, fr, _ = verify_frozen()
    require(len(families) >= 2 and len(set(families)) == len(families), 'At least two different families')
    require(all(m in METRICS for m in metrics), 'Unknown metric')
    worlds, data = None, {}
    for fam in families:
        res, rows, src = family_outputs(domain, fam, results_root)
        w = list(res['batch_sets']['all'])
        require(worlds is None or w == worlds, 'The families were analysed on different worlds')
        require(res['bootstrap']['seed_sequence'] == [MASTER_SEEDS[domain], MAIN_KEY], 'Bootstrap key differs: ' + fam)
        worlds = w
        data[fam] = (res, rows, src)
    index = bootstrap_index(MASTER_SEEDS[domain], len(worlds))
    local = {w: int(w.split('_')[1]) - 1 for w in worlds}
    pooled, draws, checks, ratios, ratio_draws = {}, {}, {}, {}, {}
    for fam, (res, rows, src) in data.items():
        pooled[fam], draws[fam], worst = {}, {}, 0.0
        for metric in sorted(set(metrics) | {PRIMARY}):
            pooled[fam][metric], draws[fam][metric] = {}, {}
            for g in GROUPS:
                out, _, dr = pooled_group(rows, g, 'overall', metric, index, worlds, local)
                pooled[fam][metric][g], draws[fam][metric][g] = out['all'], dr['all']
                theirs = res['pooled'][metric][g]['overall']['all']['quantities']
                for q, v in out['all']['quantities'].items():
                    p, t = v['point'], theirs[q]['point']
                    require((p is None) == (t is None), f'Definedness differs: {fam} {metric} {g} {q}')
                    if p is not None:
                        worst = max(worst, abs(p - t) / max(1.0, abs(t)))
                    require(v['interval'] == theirs[q]['interval'], f'Interval differs: {fam} {metric} {g} {q}')
        require(worst <= 1e-12, f'Pooled points recomputed from RECORDS.csv differ from RESULT.json ({fam}: {worst})')
        inputs = res['cross_domain']['tau_ratio_inputs']
        require(X.TEST_MODE or wiki_pinned(fr, fam, inputs), 'Wikipedia inputs of the tau ratio are not those of the domain-run freeze record: ' + fam)
        rpath, dpath = resolved(inputs['result']['path']), resolved(inputs['draws']['path'])
        require(X.file_sha(rpath) == inputs['result']['sha256'] and X.file_sha(dpath) == inputs['draws']['sha256'],
                'Wikipedia inputs of the tau ratio changed: ' + fam)
        wiki = json.loads(rpath.read_text())
        ratios[fam], ratio_draws[fam] = {}, {}
        with np.load(dpath, allow_pickle=False) as z:
            for g in TAU_RATIO_GROUPS:
                for bs in WIKI_BATCH_SETS:
                    summary, values = tau_ratio_values(pooled[fam][PRIMARY][g]['quantities']['tau']['point'], draws[fam][PRIMARY][g]['tau'],
                                                       wiki['pooled'][PRIMARY][g]['overall'][bs]['quantities']['tau']['point'],
                                                       z[f'{PRIMARY}__{g}__{bs}__tau'].astype(np.float64))
                    theirs = res['cross_domain']['tau_ratio'][g][f'wikipedia_{bs}']
                    require(summary['point'] == theirs['point'] and summary['interval'] == theirs['interval'], f'Tau ratio differs: {fam} {g} {bs}')
                    ratios[fam][(g, bs)], ratio_draws[fam][(g, bs)] = summary, values
        checks[fam] = dict(max_relative_point_difference=worst, intervals_identical=True, tau_ratio_identical=True)
    diffs, ratio_diffs = {}, {}
    for f1, f2 in combinations(families, 2):
        key = f'{f1}-{f2}'
        diffs[key] = {}
        for metric in metrics:
            diffs[key][metric] = {}
            for g in GROUPS:
                d = {}
                for q in COMPARED:
                    q1, q2 = pooled[f1][metric][g]['quantities'].get(q), pooled[f2][metric][g]['quantities'].get(q)
                    if q1 is None or q2 is None:
                        continue
                    point = None if q1['point'] is None or q2['point'] is None else q1['point'] - q2['point']
                    d[q] = A.summarize_draws(point, draws[f1][metric][g][q] - draws[f2][metric][g][q])
                diffs[key][metric][g] = d
        ratio_diffs[key] = {g: {f'wikipedia_{bs}': A.summarize_draws(
            None if ratios[f1][(g, bs)]['point'] is None or ratios[f2][(g, bs)]['point'] is None
            else ratios[f1][(g, bs)]['point'] - ratios[f2][(g, bs)]['point'], ratio_draws[f1][(g, bs)] - ratio_draws[f2][(g, bs)])
            for bs in WIKI_BATCH_SETS} for g in TAU_RATIO_GROUPS}
    summary = {fam: {metric: {g: {q: pooled[fam][metric][g]['quantities'][q] for q in ('tau',) + COMPARED if q in pooled[fam][metric][g]['quantities']}
                              for g in GROUPS} for metric in metrics} for fam in families}
    return dict(analysis=f'TPAMI station domain {domain}, cross-family comparison', status=status_name(), domain=domain,
                created_utc=now(), families=list(families), metrics=list(metrics), batch_set='all', worlds=worlds,
                script_sha256=X.file_sha(Path(__file__)), plan_sha256=PLAN_SHA, sources={f: v[2] for f, v in data.items()},
                consistency_with_family_results=checks,
                bootstrap=dict(seed_sequence=[MASTER_SEEDS[domain], MAIN_KEY], draws=DRAWS,
                               pairing='same draw matrix for every family of the domain (plan bootstrap.use)'),
                note=('tau is set by the learning-rate calibration and is listed for reference only; differences are first family minus second; '
                      'the tau ratio pairs draw b of the domain with draw b of Wikipedia for each family'),
                family_summary=summary, paired_differences=diffs,
                tau_ratio={fam: {g: {f'wikipedia_{bs}': ratios[fam][(g, bs)] for bs in WIKI_BATCH_SETS} for g in TAU_RATIO_GROUPS} for fam in families},
                tau_ratio_paired_differences=ratio_diffs, plan_notes=PLAN_NOTES)


def main_cross_family(argv=None):
    ap = argparse.ArgumentParser(prog='analyze_tpami_domain_v01.py cross-family')
    ap.add_argument('--domain', required=True, choices=M.DOMAINS)
    ap.add_argument('--families', nargs='+', required=True, choices=X.FAMILIES)
    ap.add_argument('--metrics', nargs='+', default=[PRIMARY], choices=METRICS)
    ap.add_argument('--results-root', type=Path, default=OUT_ROOT)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    out = a.out or a.results_root / a.domain / 'CROSS_FAMILY_v01.json'
    require(not out.exists(), 'Cross-family output exists: ' + str(out))
    result = cross_family(a.domain, a.families, a.metrics, a.results_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    print(json.dumps(dict(domain=a.domain, families=a.families, checks=result['consistency_with_family_results'], out=str(out))))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['cross-family']:
        return main_cross_family(argv[1:])
    ap = argparse.ArgumentParser(
        epilog=('cross-family mode: analyze_tpami_domain_v01.py cross-family --domain {usgs,ghcn} --families F1 F2 [...] '
                '[--metrics M ...] [--results-root DIR] [--out FILE] (paired differences between families within a domain, '
                'from their analysed results; options: analyze_tpami_domain_v01.py cross-family --help)'))
    ap.add_argument('--domain', required=True, choices=M.DOMAINS)
    ap.add_argument('--family', required=True, choices=X.FAMILIES)
    ap.add_argument('--verification-a', type=Path, required=True)
    ap.add_argument('--verification-b', type=Path)
    ap.add_argument('--out-dir', type=Path)
    ap.add_argument('--wiki-evidence', type=Path, help="test mode only: a folder with the family's Wikipedia RESULT.json and DRAWS.npz "
                                                       "(otherwise evidence/tpami_main_wiki_v01/<family>, pinned by the domain-run freeze record)")
    ap.add_argument('--worlds', type=Path, help='test mode only: a worlds folder')
    ap.add_argument('--acquisition', type=Path, help='test mode only: an acquisition folder with candidates.json')
    a = ap.parse_args(argv)
    require(a.out_dir is not None or not X.TEST_MODE, 'The test mode needs an explicit --out-dir')
    out_dir = a.out_dir or OUT_ROOT / a.domain / a.family
    require(not out_dir.exists(), 'The analysis runs once; output folder exists')
    result, rows, b1, keep = analyze(a.domain, a.family, a.verification_a, a.verification_b, a.worlds, a.acquisition, a.wiki_evidence)
    write_outputs(out_dir, result, rows, b1, keep)
    print(json.dumps(dict(domain=a.domain, family=a.family, status=result['status'], records=result['record_count'], out=str(out_dir))))


if __name__ == '__main__':
    main()
