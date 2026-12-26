"""Analysis of the wind domain (AEMO semi-scheduled wind stations, daily mean MW; non-blind supplementary domain): one model
family per invocation, plus a cross-family mode. Frozen-to-be: PLAN_SHA is written when the wind plan is frozen.

Plan: protocol/wind_analysis_plan_v01.json, to be frozen together with protocol/wind_runs_design_v01.json, the wind
runner and verifier and this script (protocol/wind_runs_freeze_record_v01.json), after the run design of the station
domains is frozen. The plan applies the frozen Wikipedia plan protocol/tpami_analysis_plan_v01.json to the wind domain
with the items of analysis_preregistered of the frozen wind design; its last section maps each item to a section.

Reuse. The frozen per-world scorer (scripts/score_tpami_wiki_v01.py), the pure helpers and block1_analysis of the frozen
Wikipedia analysis (scripts/analyze_tpami_main_wiki_v01.py) and the functions of the station analysis
(scripts/analyze_tpami_domain_v01.py, frozen with the station runs) that do not depend on the station inputs are called
unchanged: losses (with the flag-masked metric), record_subset, world_records, bootstrap_index, pooled_group, contrasts,
t_unexposed_quantity, bins_report, spatial_group (as the weighted pooling of the pair-cluster bootstrap), wikipedia_tau,
cross_domain, write_outputs. Two station functions check the sessions and job records, session_run and verify_session;
they read the runner through the station module's names M, SOURCES and VERIFIER, and inside the block wind_names() these
names are the wind runner, the wind sources and the wind verifier (restored afterwards), so the checks are the same.
Written here: the wind inputs (stored scales, shared-window measure from the stored daily means, pair ranks, control
class, low-information targets), the low-information metric, the pair-cluster bootstrap draws, the control-class
sensitivity and contrast, the diagnostics, and the cross-family mode (a mirror of the station one).
The low-information metric is the flag-masked metric with another mask: it is computed by the station functions with the
low-information mask in the place of the flag mask (lowinfo_view) and relabelled. The station bins_report also reports a
distance covariate; it is called with a zero distance matrix and that part of its output is removed (not_applicable).

Inputs: the wind verifier's record of the family's session <family>_wind_a; the pinned formal wind worlds; daily.npz and
passed_pairs.json of the formal acquisition (the files the worlds manifest names, pinned by the wind-run design); the
family's Wikipedia RESULT.json and DRAWS.npz, pinned by the wind-run freeze record. Outside the test mode the worlds must
be pinned, formal and built from the frozen wind design, and their shared window must be the one of the plan;
TPAMI_PILOT_TEST=1 relaxes only these rules (and accepts --worlds, --acquisition, --wiki-evidence), and the result is then
marked as a test-mode result.

Outputs: evidence/tpami_domain_v01/wind/<family>/RESULT.json, RECORDS.csv, DRAWS.npz and the Block-1 tables; the
cross-family mode writes evidence/tpami_domain_v01/wind/CROSS_FAMILY_v01.json. Every output carries the label of the
domain. Descriptive only (no p-values). The intervals of the world bootstrap describe calendar variation (plan
worlds_are_not_independent).

Usage: python3 analyze_tpami_wind_v01.py --family FAMILY --verification REC [--out-dir DIR]
           [--worlds DIR --acquisition DIR --wiki-evidence DIR (test mode only)]
       python3 analyze_tpami_wind_v01.py cross-family --families F1 F2 [...] [--metrics M ...] [--out FILE]
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import argparse, csv, json, platform, sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_tpami_main_wiki_v01 as A   # frozen Wikipedia analysis: pure helpers and constants, used unchanged
import analyze_tpami_domain_v01 as D      # station analysis: the functions that do not depend on the station inputs
import run_tpami_wind_v01 as M            # wind runner: sessions, frozen job lists, pinned world loaders
import run_tpami_lr_pilot_v01b as X       # execution core: hashes, intended batches, constants, TEST_MODE
import real_exposure_scoring_v01 as B1S
import score_tpami_wiki_v01 as S          # frozen per-world scorer
import tpami_policies_v01 as TP
import acquire_wind_v01 as AW             # frozen wind acquisition: Daily (the stored daily means)
import prepare_wind_worlds_v01 as WB      # frozen wind world builder: strata, lag_scales, arr

PLAN = ROOT / 'protocol/wind_analysis_plan_v01.json'
PLAN_SHA = None      # written when the wind plan is frozen (protocol/wind_runs_freeze_record_v01.json)
FREEZE_RECORD = ROOT / 'protocol/wind_runs_freeze_record_v01.json'
SOURCES = ('scripts/run_tpami_wind_v01.py', 'scripts/run_tpami_lr_pilot_v01b.py', 'scripts/tpami_model_adapters_v01.py')
VERIFIER = 'scripts/verify_tpami_wind_session_v01.py'
STATION_ANALYSIS = 'scripts/analyze_tpami_domain_v01.py'
# The wind acquisition and world-building code and the modules they load; pinned by the wind freeze record (code_files).
WIND_CODE = ('scripts/acquire_wind_v01.py', 'scripts/prepare_wind_worlds_v01.py', 'scripts/acquire_usgs_v01.py',
             'scripts/tpami_wiki_worlds_v01.py', 'scripts/prepare_real_exposure_v01.py', 'scripts/acquire_real_exposure_v01.py')
REQUIRED_FROZEN = SOURCES[1:] + (VERIFIER, STATION_ANALYSIS, 'scripts/run_tpami_domain_v01.py', 'scripts/tpami_domain_common_v01.py',
                                 'scripts/analyze_tpami_main_wiki_v01.py', 'scripts/run_tpami_main_wiki_v01.py',
                                 'scripts/score_tpami_wiki_v01.py', 'scripts/real_exposure_scoring_v01.py', 'scripts/tpami_policies_v01.py',
                                 'scripts/controlled_training_cuda_runtime.py', 'scripts/smoke_real_exposure_cuda_v01.py') + WIND_CODE + (
                                 'protocol/tpami_analysis_plan_v01.json', 'protocol/tpami_domain_analysis_plan_v01.json',
                                 'protocol/wind_design_v01.json', 'protocol/wind_freeze_record_v01.json',
                                 'protocol/tpami_main_wiki_freeze_record_v01.json')
OUT_ROOT = ROOT / 'evidence/tpami_domain_v01/wind'
WIKI_EVIDENCE = ROOT / 'evidence/tpami_main_wiki_v01'
STATUS = 'passed_tpami_wind_descriptive_analysis'
TEST_STATUS = 'test_mode_tpami_wind_analysis_not_a_result'
DOMAIN = 'wind'
LABEL = M.LABEL
MASTER = 3232593668                       # master seed of the frozen wind design
MAIN_KEY, PAIR_KEY = D.MAIN_KEY, 42       # plan bootstrap (key 40) and pair_cluster_bootstrap (key 42)
SHARED_WINDOW = ('2025-08-26', '2025-12-31')   # plan metrics and similarity_bins: the same window in all eight worlds
DRAWS = A.DRAWS
FLAG = D.FLAG
LOWINFO = 'scaled_mae_lowinfo_masked'
METRICS = D.METRICS + (LOWINFO,)
PRIMARY = A.PRIMARY
TREATED, HALF, GROUPS, SCOPES = A.TREATED, A.HALF, A.GROUPS, A.SCOPES
CLASSES = ('wind', 'solar')
CONTRAST_QUANTITIES = ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'sigma_T_near', 'sigma_T_far', 'sigma_XT_near', 'sigma_XT_far')
IDENTITY = lambda a: a                    # the wind measures use the raw daily mean MW (no transform)
TEXT_FIELDS = D.TEXT_FIELDS | {'label'}

PLAN_NOTES = [
    "station functions: every function taken from scripts/analyze_tpami_domain_v01.py is called unchanged; its plan notes "
    "on the flag-masked metric (record_subset, saturation_kept, the kept-share identity, quantities left out of records) "
    "and on the weighted pooling (spatial_bootstrap) apply here word for word and are copied below (station_plan_notes).",
    "metrics.scaled_mae_lag1: the lag-1 scale is the stored scale_lag1_fixed_pre_context of evaluation.npz. The analysis "
    "recomputes both stored scales of every world from the stored float32 daily means over the shared window with the "
    "frozen builder function lag_scales and requires exact equality; for world_01 the pre context must equal the shared "
    "window.",
    "metrics.scaled_mae_lowinfo_masked: computed by the station functions for the flag-masked metric with the "
    "low-information mask in the place of the flag mask (a unit and period of low_information_targets has no loss), "
    "then relabelled; unlike the flag-masked metric no single day is left out, so a unit and period either keeps its "
    "scaled MAE or has none. The mask of world_metadata.json must equal the rule applied to the target arrays (fewer "
    "than 4 distinct values among the 16 float32 target days). Carried through every table like the flag-masked metric; "
    "not through the Block-1 summary.",
    "similarity_bins and exposure_mapping_covariate: the 64 units of a world get the frozen measure (station "
    "unit_vectors with the identity transform) over the shared window, read from the stored daily means with the frozen "
    "builder function arr; the pair values must agree within 1e-12 with similarity_weekday_removed of the world metadata.",
    "pair_cluster_bootstrap: the weighted records and their pooling are the station spatial_group with the pair in the "
    "place of the spatial cluster and every world kept once (world multiplicity 1 in every draw); the draws follow the "
    "plan (key 42; for each draw the strata in turn). Scaled MAE, overall scope.",
    "control_class.sensitivity: the records of every world are record_subset on the units of the pairs with wind "
    "controls (all three periods), pooled by pooled_group with the main draws; scaled MAE; every group, the overall scope "
    "and the four strata. control_class.contrast: for each class the records on its units, each quantity pooled by "
    "pooled_group over the worlds whose record defines it (T by its stratum columns); point = wind minus solar; a draw in "
    "which either is undefined is dropped and counted; sigma_far is not defined for Z, Z_complement, R and half_pooled.",
    "bins: the station bins_report is called with a zero distance matrix and its distance_covariate output is removed "
    "(not_applicable: no coordinates in this domain).",
    "cross_family: a mirror of the station cross-family mode with the wind draws and the wind results.",
    "integrity: the wind-run freeze record does not exist yet; the script expects the keys that the wind freeze script "
    "writes (created_utc, design.sha256, runner_sha256, plan_sha256, analysis_script_sha256, station_plan_sha256, files, "
    "wikipedia_inputs) and every file of REQUIRED_FROZEN in files. The station analysis must be frozen and equal its own "
    "freeze record. The acquisition and builder code must equal code_files of the wind freeze record.",
    "records: the field 'batch' is 'a' for every world (one session); every row carries the label of the domain.",
]

require = A.require


def now():
    return datetime.now(timezone.utc).isoformat()


def status_name():
    return TEST_STATUS if X.TEST_MODE else STATUS


@contextmanager
def wind_names():
    """Inside this block the station functions session_run and verify_session read the wind runner, sources and verifier."""
    saved = D.M, D.SOURCES, D.VERIFIER
    D.M, D.SOURCES, D.VERIFIER = M, SOURCES, VERIFIER
    try:
        yield
    finally:
        D.M, D.SOURCES, D.VERIFIER = saved


# ---------------------------------------------------------------- freeze and inputs

def verify_frozen():
    """Mirror of the station verify_frozen for the wind files. Added: the station analysis script and plan, whose
    functions are imported, must be frozen and equal the station freeze record, and the station plan must be the one the
    wind-run freeze record pins."""
    require(M.DESIGN_SHA is not None and PLAN_SHA is not None, 'Wind-run design or wind analysis plan not frozen')
    require(X.file_sha(PLAN) == PLAN_SHA, 'Frozen wind analysis plan changed')
    plan = json.loads(PLAN.read_text())
    require(plan['status'].startswith('frozen'), 'The wind analysis plan is not frozen')
    require(plan['base_plan']['sha256'] == A.PLAN_SHA and X.file_sha(A.PLAN) == A.PLAN_SHA, 'Base plan differs from the frozen Wikipedia plan')
    require(X.file_sha(ROOT / 'scripts/score_tpami_wiki_v01.py') == A.SCORER_SHA, 'Frozen scorer changed')
    wiki = json.loads(A.FREEZE_RECORD.read_text())
    require(wiki['analysis_script_sha256'] == X.file_sha(Path(A.__file__)) and wiki['scorer_sha256'] == A.SCORER_SHA
            and wiki['plan_sha256'] == A.PLAN_SHA, 'Frozen Wikipedia analysis differs from its freeze record')
    require(wiki['runner_sha256'] == X.file_sha(Path(A.M.__file__)),
            'Wikipedia runner imported by the frozen Wikipedia analysis differs from its freeze record')
    require(D.PLAN_SHA is not None and X.file_sha(D.PLAN) == D.PLAN_SHA, 'The station analysis plan is not frozen or changed')
    station = json.loads(D.FREEZE_RECORD.read_text())
    require(station['analysis_script_sha256'] == X.file_sha(Path(D.__file__)) and station['plan_sha256'] == D.PLAN_SHA,
            'Station analysis differs from the station freeze record')
    fr = json.loads(FREEZE_RECORD.read_text())
    require(fr['plan_sha256'] == PLAN_SHA and fr['analysis_script_sha256'] == X.file_sha(Path(__file__)),
            'Analysis script differs from the freeze record')
    require(fr['design']['sha256'] == M.DESIGN_SHA and fr['runner_sha256'] == X.file_sha(ROOT / SOURCES[0]),
            'Design or runner differs from the freeze record')
    require(fr.get('station_plan_sha256') == D.PLAN_SHA, 'Station plan differs from the pin of the wind-run freeze record')
    require((fr.get('station_freeze_record') or {}).get('sha256') == X.file_sha(D.FREEZE_RECORD),
            'Station freeze record differs from the pin of the wind-run freeze record')
    require(all(p in fr['files'] for p in REQUIRED_FROZEN), 'Freeze record lacks a file the analysis depends on')
    missing = [p for p in fr['files'] if not (ROOT / p).is_file()]
    require(not missing, 'Frozen files missing: ' + ', '.join(missing))
    changed = [p for p, h in fr['files'].items() if X.file_sha(ROOT / p) != h]
    require(not changed, 'Frozen files changed: ' + ', '.join(changed))
    return plan, fr, wiki


def domain_inputs(d, worlds_dir=None, acquisition_dir=None):
    """The wind worlds under the runner's rule (M.open_domain: pinned by the design, manifest unchanged and formal, unless
    the test mode is on), the frozen wind design, and the two acquisition files the analysis reads: daily.npz (stored
    daily means) and passed_pairs.json (rank order of the pairs). Both must be the files the worlds manifest names, and
    outside the test mode equal the pins of the wind-run design (input_pins.wind.acquisition_sha256); the worlds must then
    have been built from the frozen wind design."""
    wdir, man = M.open_domain(DOMAIN, d, worlds_dir)
    pins = M.STATE['pins']
    require(X.TEST_MODE or (pins is not None and man['mode'] == 'formal'), 'Only pinned formal worlds outside the test mode')
    spec = d['domains'][DOMAIN]
    dpath, rpath = ROOT / spec['design'], ROOT / spec['freeze_record']
    design, record = json.loads(dpath.read_text()), json.loads(rpath.read_text())
    require(X.file_sha(dpath) == record['design']['sha256'] == spec['design_sha256'], 'Wind design differs from its freeze record')
    require(all(X.file_sha(ROOT / p) == record['code_files'][p] for p in WIND_CODE), 'Wind acquisition or builder code differs from the wind freeze record')
    require(int(design['master_seed']) == MASTER, 'Wind master seed differs from the plan')
    require(X.TEST_MODE or man.get('design_sha256') == spec['design_sha256'], 'The worlds were not built from the frozen wind design')
    require(acquisition_dir is None or X.TEST_MODE, '--acquisition is accepted only in the test mode')
    acq = Path(acquisition_dir) if acquisition_dir is not None else ROOT / spec['acquisition']
    files = {}
    for name in ('daily.npz', 'passed_pairs.json'):
        path = acq / name
        require(path.is_file(), f'No {name} in the acquisition folder: {acq}')
        digest = X.file_sha(path)
        require((man.get('acquisition') or {}).get('files', {}).get(name) == digest, f'{name} is not the file the worlds were built from: {path}')
        pinned = pins is not None and (pins.get('acquisition_sha256') or {}).get(name) == digest
        require(X.TEST_MODE or pinned, f'{name} differs from its pin in the wind-run design: {path}')
        files[name] = dict(path=A.rel(path), sha256=digest, pinned=pinned)
    daily = AW.Daily.load(acq / 'daily.npz')
    passed = json.loads((acq / 'passed_pairs.json').read_text())
    require(isinstance(passed, list) and len(passed) == int(man['P']) and len({int(p['order']) for p in passed}) == len(passed),
            'passed_pairs.json does not hold the P pairs of the worlds manifest')
    st = WB.strata(passed)                 # the rank order of the frozen world builder
    sizes = [len(block) for block in st]
    require([int(s['size']) for s in man['strata']] == sizes, 'Stratum sizes differ from the worlds manifest')
    rank, g = {}, 0
    for s, block in enumerate(st):
        for p in block:
            rank[int(p['order'])] = (g, s, tuple(p['pair']), p['r'])
            g += 1
    worlds = M.world_names(man)
    return dict(domain=DOMAIN, dir=Path(wdir), manifest=man, manifest_sha=X.file_sha(Path(wdir) / 'manifest.json'), pins=pins,
                worlds=worlds, master=MASTER, daily=daily, pair_rank=rank, stratum_sizes=sizes,
                design=dict(path=A.rel(dpath), sha256=X.file_sha(dpath)), acquisition=files)


def world_inputs(world, dom):
    """Mirror of the station world_inputs for a wind world. Changed: the wind runner's loaders; no bridge; no station
    coordinates; both scales are the stored ones and must equal lag_scales of the shared-window daily means; the
    similarity measure over the shared window (identity transform). Added: the shared window, the rank of every pair
    among the P pairs, the control class of every unit, the low-information mask, the zero-day shares."""
    wdir, man = dom['dir'], dom['manifest']
    require(Path(M.STATE['worlds_dir']) == wdir and M.STATE['domain'] == DOMAIN, 'The runner loaders point at other worlds')
    r = M.resolve(world)
    meta = M.world_meta(world)
    path, digest = r['evaluation']
    require(X.file_sha(path) == digest, 'Evaluation arrays changed: ' + world)
    with np.load(path, allow_pickle=False) as z:
        ev = {k: z[k].copy() for k in z.files}
    n = int(world.split('_')[1])
    w = n - 1
    require(int(meta['local_index']) == w and list(meta['t_strata']) == list(TP.t_strata(w)), 'World index or T strata differ: ' + world)
    require(int(meta['master_seed']) == dom['master'] and meta.get('layout') == M.LAYOUT and not meta.get('vacated_units'),
            'World built with another master seed or layout: ' + world)
    apath = wdir / world / 'assignments.npz'
    require(man['files'].get(f'{world}/assignments.npz') == meta['assignments_sha256'] == X.file_sha(apath), 'Assignments changed: ' + world)
    with np.load(apath, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    require(set(raw) == set(M.world_policies(meta)), 'Policy set of the assignments differs: ' + world)
    reference = TP.masks(dom['master'], w)
    require(all(np.array_equal(raw[p], reference[p]) for p in TP.POLICIES), 'Masks differ from the frozen policy rule: ' + world)
    masks = S.validate_masks({p: raw[p] for p in TP.POLICIES}, w)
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
    window = tuple(meta['scale_window'])
    require(X.TEST_MODE or window == SHARED_WINDOW, 'Shared window differs from the plan: ' + world)
    shared = np.stack([WB.arr(dom['daily'].series(u['station']), *window) for u in units])
    require(shared.shape == (64, X.C_LEN) and shared.dtype == np.float32, 'The shared window does not hold 128 stored daily means: ' + world)
    s7, s1 = WB.lag_scales(shared)
    require(np.array_equal(s7, ev['scale_lag7_fixed_pre_context']) and np.array_equal(s1, ev['scale_lag1_fixed_pre_context']),
            'Stored scales differ from the shared-window daily means: ' + world)
    require(w != 0 or np.array_equal(ev['pre_context'], shared), 'The pre context of world_01 is not the shared window')
    U = D.unit_vectors(shared, IDENTITY)
    R = U @ U.T
    pair_index, measure, stored = [], [], []
    for p in range(32):
        a, b = units[2 * p], units[2 * p + 1]
        g, s, pair, r_passed = dom['pair_rank'][int(a['formation_order'])]
        require(int(b['formation_order']) == int(a['formation_order']) and pair == (a['station'], b['station']) and s == int(strata[2 * p]),
                f'Pair {p} of {world} is not the pair of its rank among the passed pairs')
        require(b['similarity'] == a['similarity'] and b['similarity_weekday_removed'] == a['similarity_weekday_removed'],
                'Pair members carry different similarity values: ' + world)
        require(a['similarity'] == r_passed, f'Stratification similarity of pair {p} of {world} is not the r of its pair among the passed pairs')
        pair_index += [g, g]
        measure.append(float(R[2 * p, 2 * p + 1]))
        stored.append(float(a['similarity_weekday_removed']))
    require(max(abs(x - y) for x, y in zip(measure, stored)) <= 1e-12, 'Shared-window measure differs from the world metadata: ' + world)
    cls = list(meta['probe_control_class'])
    require(len(cls) == 64 and set(cls) <= set(CLASSES) and all(cls[2 * p] == cls[2 * p + 1] for p in range(32)),
            'Control class is not one of wind and solar for both members of every pair: ' + world)
    probe = {int(f['row']): f.get('cls') for f in meta['fragments']}
    require(all(probe.get(192 + i) == cls[i] for i in range(64)), 'Control class differs from the class of the control fragment of the probe slot: ' + world)
    table = [dict(stratum=k, wind_units=sum(c == 'wind' and int(strata[i]) == k for i, c in enumerate(cls)),
                  solar_units=sum(c == 'solar' and int(strata[i]) == k for i, c in enumerate(cls))) for k in range(4)]
    require([{f: int(t[f]) for f in ('stratum', 'wind_units', 'solar_units', 'wind_pairs', 'solar_pairs', 'mixed_pairs')}
             for t in meta['control_class_by_stratum']]
            == [dict(t, wind_pairs=t['wind_units'] // 2, solar_pairs=t['solar_units'] // 2, mixed_pairs=0) for t in table],
            'The class table of the world metadata differs from the control classes: ' + world)
    valid_low = np.ones((3, 64), dtype=bool)
    for e in meta['low_information_targets']:
        u = int(e['unit_id'])
        require(units[u]['station'] == e['station'] and e['period'] in X.PERIODS, 'Low-information entry malformed: ' + world)
        valid_low[X.PERIODS.index(e['period']), u] = False
    distinct = np.array([[len(set(ev[p + '_target'][u].tolist())) for u in range(64)] for p in X.PERIODS])
    require(np.array_equal(distinct < 4, ~valid_low) and int((~valid_low).sum()) == len(meta['low_information_targets']),
            'Low-information targets differ from the target arrays: ' + world)
    targets = np.stack([ev[p + '_target'] for p in X.PERIODS])
    return dict(world=world, w=w, group='a', bridge=False, ev=ev, targets=targets, scale7=ev['scale_lag7_fixed_pre_context'],
                scale1=ev['scale_lag1_fixed_pre_context'], flags=flags, valid=~flags.all(axis=2), valid_low=valid_low, masks=masks,
                strata=strata, files=r['files'], seed=r['training_seed'], corr=R, dist=np.zeros((64, 64)),
                sim_strat=[float(units[2 * p]['similarity']) for p in range(32)], sim_bin=measure, sim_stored=stored,
                level_corr=[units[2 * p].get('level_correlation') for p in range(32)], stations=[u['station'] for u in units],
                pair_index=np.array(pair_index, dtype=np.int64), control_class=np.array(cls), window=list(window),
                class_table=meta['control_class_by_stratum'], zero_day_share=[u['zero_day_share'] for u in units],
                probe_corr=float(meta['probe_label_max_abs_diff_corr']))


# ---------------------------------------------------------------- losses and records

def losses_of(median, wi):
    """The station losses_of (scaled MAE with the stored lag-7 scale, raw MAE, lag-1 scaled MAE with the stored lag-1
    scale, flag-masked scaled MAE) plus the low-information metric: the scaled MAE, without a loss (NaN) for a unit and
    period of low_information_targets."""
    out = D.losses_of(median, wi)
    low = out[PRIMARY].copy()
    low[~wi['valid_low']] = np.nan
    out[LOWINFO] = low
    return out


def lowinfo_view(L, Wd):
    """The low-information metric presented to the station functions as their flag-masked metric: per world the loss
    dictionaries with the low-information losses under the flag key, and the world inputs with the low-information mask
    as the mask of unit-periods with a loss. Nothing else differs."""
    Lv = {w: {m: dict(v, **{FLAG: v[LOWINFO]}) for m, v in models.items()} for w, models in L.items()}
    Wv = {w: dict(wi, valid=wi['valid_low']) for w, wi in Wd.items()}
    return Lv, Wv


def world_records(family, world, wi, L):
    """The station world_records for scaled MAE, raw MAE, the lag-1 metric and the flag-masked metric, plus the rows of
    the low-information metric: the station function on the low-information view, its flag-masked rows relabelled.
    Every row carries the label of the domain."""
    rows = D.world_records(family, world, wi, L)
    Lv, Wv = lowinfo_view({world: L}, {world: wi})
    low = [dict(r, metric=LOWINFO) for r in D.world_records(family, world, Wv[world], Lv[world]) if r['metric'] == FLAG]
    return [dict(r, label=LABEL) for r in rows + low]


def bins_report(L, Wd, worlds, policy, metric, index, tau_arrays):
    """The station bins_report (similarity bins and exposure-mapping covariate) without its distance covariate."""
    out = D.bins_report(L, Wd, worlds, policy, metric, index, tau_arrays)
    for res in out.values():
        res.pop('distance_covariate', None)
    return out


# ---------------------------------------------------------------- pair-cluster bootstrap

def pair_cluster_index(master, sizes):
    """Plan pair_cluster_bootstrap.generator: rng = default_rng(SeedSequence([master_seed, 42])); for each of the 10,000
    draws, for s = 0, 1, 2, 3 in turn, rng.integers(0, P_s, size=P_s) over the pairs of stratum s in rank order. Returned
    as multiplicities (B, P), the pairs in rank order (stratum 0 first)."""
    rng = np.random.default_rng(np.random.SeedSequence([master, PAIR_KEY]))
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(int)
    cm = np.zeros((DRAWS, int(sum(sizes))))
    for b in range(DRAWS):
        for s, n in enumerate(sizes):
            cm[b, offsets[s]:offsets[s] + n] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    return cm


def pair_cluster_bootstrap(L, Wd, worlds, dom, pooled):
    """Plan pair_cluster_bootstrap (sensitivity for variation over pairs): intervals from the pair draws with every
    world kept once; the weighted records and their pooling are the station spatial_group; points are the main ones."""
    sizes = dom['stratum_sizes']
    cm = pair_cluster_index(dom['master'], sizes)
    wm = np.ones((DRAWS, len(worlds)))
    cidx = {w: Wd[w]['pair_index'] for w in worlds}
    out = {}
    for group in D.SPATIAL_GROUPS:
        draws = D.spatial_group(L, Wd, worlds, group, cidx, wm, cm)
        main = pooled[PRIMARY][group]['overall']['all']['quantities']
        out[group] = {q: A.summarize_draws(main[q]['point'], draws[q]) for q in D.SPATIAL_QUANTITIES if q in draws}
    in_worlds = sorted({int(g) for w in worlds for g in Wd[w]['pair_index']})
    return dict(status='sensitivity', metric=PRIMARY, scope='overall',
                pairs=dict(P=int(sum(sizes)), per_stratum=list(sizes), in_a_world=len(in_worlds),
                           rule='rank order of scripts/prepare_wind_worlds_v01.py strata on passed_pairs.json'),
                generator=dict(seed_sequence=[dom['master'], PAIR_KEY], draws=DRAWS,
                               order='per draw, for s = 0..3 in turn: rng.integers(0, P_s, size=P_s)'),
                weights='a unit weighs the number of times its pair was drawn; every world is kept once',
                point='main point estimates (all weights 1)', quantities=out)


# ---------------------------------------------------------------- control class

def class_rows(L, Wd, worlds, cls):
    """The scaled-MAE records of every world recomputed on the units whose probe-slot control fragment has the class cls
    (both members of a pair share it), all three periods, by the station record_subset."""
    rows = {}
    for world in worlds:
        wi = Wd[world]
        keep = np.broadcast_to(wi['control_class'] == cls, (3, 64))
        for pol in TREATED:
            for scope in A.scopes_of(pol, wi['w']):
                key = (world, PRIMARY, pol, scope)
                if not all(m in L[world] for m in ('F', pol, 'C')):
                    rows[key] = dict(defined=False)
                    continue
                in_scope = np.isin(S.STRATA_LAYOUT, S.scope_strata(pol, wi['w'], scope))
                rec = D.record_subset({m: L[world][m][PRIMARY] for m in ('F', pol, 'C')}, pol, 'C', wi['masks'][pol], wi['w'], scope, keep)
                sib_far = None if rec['sigma_sib'] is None or rec['sigma_far'] is None else rec['sigma_sib'] - rec['sigma_far']
                rows[key] = dict(defined=True, sib_minus_far=sib_far, unit_periods_left_out=int((~keep[:, in_scope]).sum()), **rec)
    return rows


def control_class(L, Wd, worlds, local, index):
    """Plan control_class: the sensitivity (every estimand on the pairs with wind controls) and the contrast (tau and
    every sigma on the wind-control units minus the same on the solar-control units), with the counts."""
    rows = {c: class_rows(L, Wd, worlds, c) for c in CLASSES}
    sensitivity = {}
    for group in GROUPS:
        sensitivity[group] = {}
        pols = HALF if group == 'half_pooled' else (group,)
        for scope in SCOPES:
            res, _, _ = D.pooled_group(rows['wind'], group, scope, PRIMARY, index, worlds, local)
            sensitivity[group][scope] = res['all']
        sensitivity[group]['unit_counts'] = {
            pol: dict(n_exposed=sum(rows['wind'][(w, PRIMARY, pol, 'overall')].get('n_exposed', 0) for w in worlds),
                      n_sib=sum(rows['wind'][(w, PRIMARY, pol, 'overall')].get('n_sib', 0) for w in worlds),
                      n_far=sum(rows['wind'][(w, PRIMARY, pol, 'overall')].get('n_far', 0) for w in worlds),
                      worlds_with_tau=sum(1 for w in worlds if rows['wind'][(w, PRIMARY, pol, 'overall')].get('tau') is not None))
            for pol in pols}
    contrast = {}
    for group in GROUPS:
        qs = [q for q in CONTRAST_QUANTITIES if not (q == 'sigma_far' and group in HALF + ('half_pooled',))]
        per = {c: D.pooled_group(rows[c], group, 'overall', PRIMARY, index, worlds, local, quantities=qs) for c in CLASSES}
        contrast[group] = {}
        for q in qs:
            pw, ps = (per[c][0]['all']['quantities'][q] for c in CLASSES)
            dw, ds = (per[c][2]['all'][q] for c in CLASSES)
            point = None if pw['point'] is None or ps['point'] is None else pw['point'] - ps['point']
            contrast[group][q] = dict(wind=pw, solar=ps, wind_minus_solar=A.summarize_draws(point, dw - ds))
    counts = {}
    for world in worlds:
        wi = Wd[world]
        counts[world] = dict(by_stratum=wi['class_table'],
                             units={c: [int(((wi['control_class'] == c) & (wi['strata'] == k)).sum()) for k in range(4)] for c in CLASSES})
    return dict(metric=PRIMARY, classes=list(CLASSES), bootstrap='main draws (key 40): calendar variation',
                rule='the class of the control fragment in the probe slot of a unit (world_metadata.json probe_control_class)',
                sensitivity=dict(status='sensitivity; S and T descriptive', kept='units of the pairs with wind controls', groups=sensitivity),
                contrast=dict(difference='wind minus solar', scope='overall', groups=contrast), counts=counts)


# ---------------------------------------------------------------- diagnostics

def diagnostics(Wd, worlds, dom):
    """Plan diagnostics: the probe-label correlation of every world (it must reproduce the worlds manifest), the three
    similarity measures of every pair, and the zero-day shares of the history fragments."""
    listed = dom['manifest']['probe_label_max_abs_diff_corr']
    probe, measures, zero = {}, {}, {}
    for i, world in enumerate(worlds):
        wi = Wd[world]
        frag, _ = M.load_policy(world, dict(files=wi['files']), 'C')
        labels = D.diff_unit_vectors(frag[192:256, X.C_LEN:], IDENTITY)
        targets = D.diff_unit_vectors(wi['ev']['pre_target'], IDENTITY)
        c = np.abs(labels @ targets.T)
        a, b = np.unravel_index(int(np.argmax(c)), c.shape)
        value = float(c[a, b])
        require(abs(value - float(listed[i])) <= 1e-12 and abs(value - wi['probe_corr']) <= 1e-12,
                'Probe-label diagnostic differs from the worlds manifest: ' + world)
        probe[world] = dict(max_abs_first_difference_correlation=value, probe_slot=int(a), evaluation_unit=int(b))
        measures[world] = [dict(pair_id=p, stratum=int(wi['strata'][2 * p]), stations=[wi['stations'][2 * p], wi['stations'][2 * p + 1]],
                                stratification_similarity=wi['sim_strat'][p], level_correlation=wi['level_corr'][p],
                                weekday_removed_measure=wi['sim_bin'][p], bin=A.BINS[A.bin_index(wi['sim_bin'][p])],
                                control_class=str(wi['control_class'][2 * p])) for p in range(32)]
        shares = [dict(unit=u, station=wi['stations'][u], **wi['zero_day_share'][u]) for u in range(64)]
        zero[world] = dict(units=shares, above_0_1=[s for s in shares if max(s['train_early_history_eval'], s['train_internal_pre_context_eval']) > 0.1])
    strata = {}
    for k in range(4):
        a = [m['stratification_similarity'] for w in worlds for m in measures[w] if m['stratum'] == k]
        b = [m['weekday_removed_measure'] for w in worlds for m in measures[w] if m['stratum'] == k]
        strata[f'stratum_{k}'] = dict(pairs=len(a), stratification_similarity=dict(min=min(a), mean=A.fmean(a), max=max(a)),
                                      weekday_removed_measure=dict(min=min(b), mean=A.fmean(b), max=max(b)),
                                      bin_counts={A.BINS[i]: sum(A.bin_index(x) == i for x in b) for i in range(3)})
    return dict(reserve_probe_correlation=probe, similarity_measures=measures, strata_by_measure=dict(all=strata), zero_day_share=zero)


ANALYSIS_MAP = {
    '0_base_list_per_family_eight_worlds_one_set': dict(output='pooled, saturation_contrasts, T_unexposed_strata, block1_analysis, block1_analysis_lag1; cross-family mode',
                                                       batch_set='all', confirmatory='none'),
    '1_exposure_mapping_covariate': dict(output='bins.<metric>.<policy>.all.exposure_mapping_covariate (Q, L, S, T)'),
    '2_uncertainty': dict(output='pooled intervals (calendar variation), pair_cluster_bootstrap, cross_domain.tau_ratio'),
    '3_cross_domain_quantities': dict(output='cross_domain.primary and bins (fixed similarity bins)'),
    '4_scale_window': dict(output="metrics 'scaled_mae' and 'scaled_mae_lag1' (stored scales over the shared window); scale_checks"),
    '5_similarity_bins_and_exposure_mapping': dict(output='bins.<metric>.<policy>.all'),
    '6_probe_label_diagnostic': dict(output='diagnostics.reserve_probe_correlation'),
    '7_masked_target_days': dict(output="metric 'scaled_mae_flag_masked' in every table; flag_masking"),
    '8_control_class_sensitivity': dict(output='control_class.sensitivity'),
    '9_low_information_targets': dict(output="metric 'scaled_mae_lowinfo_masked' in every table; lowinfo_masking"),
    '10_pair_cluster_bootstrap': dict(output='pair_cluster_bootstrap'),
    '11_control_class_contrast': dict(output='control_class.contrast'),
    '12_zero_day_diagnostic': dict(output='diagnostics.zero_day_share'),
}


# ---------------------------------------------------------------- main analysis

def mask_summary(Wd, worlds, key, days=None):
    """The masking summary in the shape of the station result (flag_masking); days = the key of the flagged target days."""
    per_world = {w: dict(unit_periods_without_loss=[[X.PERIODS[int(t)], int(u)] for t, u in zip(*np.nonzero(~Wd[w][key]))]) for w in worlds}
    if days is not None:
        for w in worlds:
            per_world[w] = dict(flagged_target_days={p: int(Wd[w][days][t].sum()) for t, p in enumerate(X.PERIODS)}, **per_world[w])
    return dict(unit_periods_without_loss=int(sum(int((~Wd[w][key]).sum()) for w in worlds)), per_world=per_world)


def analyze(family, verification, worlds_dir=None, acquisition_dir=None, wiki_dir=None):
    """Mirror of the station analyze for one family on the eight wind worlds. Returns (result, rows, Block-1 rows, keep)."""
    plan, freeze, wiki_freeze = verify_frozen()
    freeze_utc = A.utc(freeze['created_utc'])
    d = M.design()
    require(family in X.FAMILIES and isinstance(d['learning_rates'][family], float), 'Family without a frozen learning rate')
    dom = domain_inputs(d, worlds_dir, acquisition_dir)
    worlds = list(dom['worlds'])
    Wd = {w: world_inputs(w, dom) for w in worlds}
    require(len({tuple(Wd[w]['window']) for w in worlds}) == 1, 'The worlds use different shared windows')
    local = {w: Wd[w]['w'] for w in worlds}
    require(wiki_dir is None or X.TEST_MODE, '--wiki-evidence is accepted only in the test mode')
    wiki = D.wikipedia_tau(family, wiki_dir if wiki_dir is not None else WIKI_EVIDENCE / family, wiki_freeze,
                           None if X.TEST_MODE else freeze)
    session = f'{family}_{DOMAIN}_a'
    with wind_names():
        run, vrec = D.session_run(session, DOMAIN, verification, freeze, dom)
        require(vrec.get('label') == LABEL, 'The verification record does not carry the label of the domain')
        jobs, recs, preds = D.verify_session(session, run, d, Wd, dom, freeze_utc, A.utc(vrec['jobs_completed_utc']), vrec['gpu'], worlds_dir)
    sessions = {session: A.engineering(session, jobs, recs, preds, vrec)}
    sessions[session]['verification_record'] = dict(path=A.rel(verification), sha256=X.file_sha(verification))
    L = {}
    for world in worlds:
        L[world] = {m: losses_of(p, Wd[world]) for m, p in D.world_models(family, DOMAIN, world, Wd[world], preds).items() if p is not None}
    Lv, Wv = lowinfo_view(L, Wd)
    rows = [r for world in worlds for r in world_records(family, world, Wd[world], L[world])]
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows), 'Duplicate record key')
    index = D.bootstrap_index(dom['master'], len(worlds))
    pooled, t_extra, bins, contrast, keep = {}, {}, {}, {}, {}
    for metric in METRICS:
        Lx, Wx, key = (Lv, Wv, FLAG) if metric == LOWINFO else (L, Wd, metric)   # the low-information metric through its view
        pooled[metric], bins[metric], draws_metric = {}, {}, {}
        for group in GROUPS:
            pooled[metric][group] = {}
            for scope in SCOPES:
                res, arrays, dr = D.pooled_group(by_key, group, scope, metric, index, worlds, local)
                pooled[metric][group][scope] = res
                if scope == 'overall':
                    draws_metric[group] = dr
                    keep[f'{metric}__{group}__all__tau'] = dr['all']['tau']
                    if metric == PRIMARY:
                        for q in A.KEPT_PRIMARY:
                            if q in dr['all']:
                                keep[f'{metric}__{group}__all__{q}'] = dr['all'][q]
                    if group == 'T':
                        t_extra[metric] = D.t_unexposed_quantity(Lx, Wx, worlds, key, index, arrays)
                    if group in TREATED:
                        bins[metric][group] = bins_report(Lx, Wx, worlds, group, key, index, arrays)
        contrast[metric] = D.contrasts(pooled[metric], draws_metric)
    block1, b1_rows = {}, {}
    for label, key, _ in D.BLOCK1_RUNS:        # the frozen Block-1 summary (plan block1_analysis), batch set 'all'
        res, r, p = A.block1_analysis(worlds, Wd, L, key)
        block1[label] = dict(all=res)
        b1_rows[label] = ([dict(x, label=LABEL) for x in r], [dict(x, label=LABEL) for x in p])
    defined = [r for r in rows if r['defined']]
    flag_summary = dict(rule=plan['metrics'][FLAG], flagged_target_days=int(sum(int(Wd[w]['flags'].sum()) for w in worlds)),
                        **mask_summary(Wd, worlds, 'valid', days='flags'))
    low_summary = dict(rule=plan['metrics'][LOWINFO], **mask_summary(Wd, worlds, 'valid_low'))
    keep['label'] = np.array(LABEL)
    result = dict(
        status=status_name(), test_mode=bool(X.TEST_MODE), label=LABEL, confirmatory='none', domain=DOMAIN, family=family, created_utc=now(),
        plan_sha256=PLAN_SHA, base_plan_sha256=A.PLAN_SHA, station_plan_sha256=D.PLAN_SHA, scorer_sha256=A.SCORER_SHA,
        wikipedia_analysis_script_sha256=X.file_sha(Path(A.__file__)), station_analysis_script_sha256=X.file_sha(Path(D.__file__)),
        analysis_script_sha256=X.file_sha(Path(__file__)),
        freeze_record=dict(path=A.rel(FREEZE_RECORD), sha256=X.file_sha(FREEZE_RECORD), created_utc=freeze['created_utc']),
        freeze_before_first_job=all(A.utc(e['first_job_started_utc']) > freeze_utc for e in sessions.values()),
        design_sha256=M.DESIGN_SHA, learning_rate=d['learning_rates'][family],
        sources={k: X.file_sha(ROOT / k) for k in SOURCES},
        worlds=dict(path=A.rel(dom['dir']), manifest_sha256=dom['manifest_sha'], mode=dom['manifest']['mode'], pinned=dom['pins'] is not None,
                    W=len(worlds), layout=dom['manifest']['layout'], P=int(dom['manifest']['P']), stratum_sizes=dom['stratum_sizes']),
        domain_design=dict(dom['design'], master_seed=dom['master']), acquisition=dom['acquisition'],
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        metrics=dict(primary='scaled_mae (stored lag-7 scale over the shared window)', secondary='mae',
                     sensitivity='scaled_mae_lag1 (stored lag-1 scale over the shared window)',
                     flag_masked=FLAG + ' (preregistered sensitivity: flagged target days masked for every model alike)',
                     lowinfo_masked=LOWINFO + ' (preregistered sensitivity: low-information target windows without a loss for every model alike)'),
        scale_checks=dict(shared_window=Wd[worlds[0]]['window'], stored_scales_equal_recomputed_in_every_world=True,
                          pre_context_of_world_01_is_the_shared_window=True, measure_agrees_with_metadata_within=1e-12),
        batch_sets=dict(all=list(worlds)), analysis_map=dict(ANALYSIS_MAP, not_applicable=plan.get('not_applicable')),
        bootstrap=dict(seed_sequence=[dom['master'], MAIN_KEY], draws=DRAWS, interval='numpy.quantile [0.025, 0.975], linear',
                       reading=plan['bootstrap']['reading']),
        saturation=A.SATURATION, engineering=sessions,
        record_count=len(rows), defined_record_count=len(defined),
        max_identity_residual=A.max_or_none(r['max_identity_residual'] for r in defined),
        composition_identity=dict(max_residual_by_batch_set=dict(all=A.max_or_none(r['composition_identity_residual'] for r in defined)),
                                  tolerance=S.RELATIVE_TOLERANCE),
        flag_masking=flag_summary, lowinfo_masking=low_summary, pooled=pooled, saturation_contrasts=contrast, T_unexposed_strata=t_extra,
        bins=bins, **block1,
        pair_cluster_bootstrap=pair_cluster_bootstrap(L, Wd, worlds, dom, pooled),
        control_class=control_class(L, Wd, worlds, local, index),
        cross_domain=D.cross_domain(plan, pooled, keep, wiki),
        diagnostics=diagnostics(Wd, worlds, dom), p_values=None, plan_notes=PLAN_NOTES, station_plan_notes=D.PLAN_NOTES,
        interpretation=plan['interpretation'])
    return result, rows, b1_rows, keep


# ---------------------------------------------------------------- cross-family mode

def parse_row(row):
    """A RECORDS.csv row with its types restored (the station parse_row; the label column is text)."""
    row = dict(row)
    label = row.pop('label', None)
    out = D.parse_row(row)
    out['label'] = label
    return out


def family_outputs(family, results_root):
    folder = Path(results_root) / family
    res = json.loads((folder / 'RESULT.json').read_text())
    require(res.get('status') == status_name() and res.get('domain') == DOMAIN and res.get('family') == family and res.get('label') == LABEL,
            'Result not usable: ' + family)
    require(res['analysis_script_sha256'] == X.file_sha(Path(__file__)) and res['plan_sha256'] == PLAN_SHA,
            'The analysis script or plan changed since the family was analysed: ' + family)
    require(X.file_sha(folder / 'DRAWS.npz') == res['draws_file']['sha256'], 'DRAWS.npz differs from its result: ' + family)
    path = folder / 'RECORDS.csv'
    rows = [parse_row(r) for r in csv.DictReader(path.open())]
    require(all(r['family'] == family and r['label'] == LABEL for r in rows), 'RECORDS.csv of another family or without the label: ' + family)
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    require(len(by_key) == len(rows), 'Duplicate record key in RECORDS.csv: ' + family)
    return res, by_key, dict(records_sha256=X.file_sha(path), result_sha256=X.file_sha(folder / 'RESULT.json'),
                             draws_sha256=res['draws_file']['sha256'], analysis_script_sha256=res['analysis_script_sha256'],
                             plan_sha256=res['plan_sha256'])


def cross_family(families, metrics=(PRIMARY,), results_root=OUT_ROOT):
    """Mirror of the station cross_family (plan cross_family) for the wind results: paired differences between families,
    recomputed from the families' RECORDS.csv with the shared wind draws. Every pooled point and interval recomputed from
    RECORDS.csv must equal the family's RESULT.json first; the tau ratio to Wikipedia is recomputed from the wind draws
    and the Wikipedia draws named in each family's result, which outside the test mode must be those pinned by the
    wind-run freeze record."""
    _, fr, _ = verify_frozen()
    require(len(families) >= 2 and len(set(families)) == len(families), 'At least two different families')
    require(all(m in METRICS for m in metrics), 'Unknown metric')
    worlds, data = None, {}
    for fam in families:
        res, rows, src = family_outputs(fam, results_root)
        w = list(res['batch_sets']['all'])
        require(worlds is None or w == worlds, 'The families were analysed on different worlds')
        require(res['bootstrap']['seed_sequence'] == [MASTER, MAIN_KEY], 'Bootstrap key differs: ' + fam)
        worlds = w
        data[fam] = (res, rows, src)
    index = D.bootstrap_index(MASTER, len(worlds))
    local = {w: int(w.split('_')[1]) - 1 for w in worlds}
    pooled, draws, checks, ratios, ratio_draws = {}, {}, {}, {}, {}
    for fam, (res, rows, src) in data.items():
        pooled[fam], draws[fam], worst = {}, {}, 0.0
        for metric in sorted(set(metrics) | {PRIMARY}):
            pooled[fam][metric], draws[fam][metric] = {}, {}
            for g in GROUPS:
                out, _, dr = D.pooled_group(rows, g, 'overall', metric, index, worlds, local)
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
        require(X.TEST_MODE or D.wiki_pinned(fr, fam, inputs), 'Wikipedia inputs of the tau ratio are not those of the wind-run freeze record: ' + fam)
        rpath, dpath = D.resolved(inputs['result']['path']), D.resolved(inputs['draws']['path'])
        require(X.file_sha(rpath) == inputs['result']['sha256'] and X.file_sha(dpath) == inputs['draws']['sha256'],
                'Wikipedia inputs of the tau ratio changed: ' + fam)
        wiki = json.loads(rpath.read_text())
        ratios[fam], ratio_draws[fam] = {}, {}
        with np.load(dpath, allow_pickle=False) as z:
            for g in D.TAU_RATIO_GROUPS:
                for bs in D.WIKI_BATCH_SETS:
                    summary, values = D.tau_ratio_values(pooled[fam][PRIMARY][g]['quantities']['tau']['point'], draws[fam][PRIMARY][g]['tau'],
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
                dd = {}
                for q in D.COMPARED:
                    q1, q2 = pooled[f1][metric][g]['quantities'].get(q), pooled[f2][metric][g]['quantities'].get(q)
                    if q1 is None or q2 is None:
                        continue
                    point = None if q1['point'] is None or q2['point'] is None else q1['point'] - q2['point']
                    dd[q] = A.summarize_draws(point, draws[f1][metric][g][q] - draws[f2][metric][g][q])
                diffs[key][metric][g] = dd
        ratio_diffs[key] = {g: {f'wikipedia_{bs}': A.summarize_draws(
            None if ratios[f1][(g, bs)]['point'] is None or ratios[f2][(g, bs)]['point'] is None
            else ratios[f1][(g, bs)]['point'] - ratios[f2][(g, bs)]['point'], ratio_draws[f1][(g, bs)] - ratio_draws[f2][(g, bs)])
            for bs in D.WIKI_BATCH_SETS} for g in D.TAU_RATIO_GROUPS}
    summary = {fam: {metric: {g: {q: pooled[fam][metric][g]['quantities'][q] for q in ('tau',) + D.COMPARED if q in pooled[fam][metric][g]['quantities']}
                              for g in GROUPS} for metric in metrics} for fam in families}
    return dict(analysis='TPAMI wind domain, cross-family comparison', status=status_name(), label=LABEL, domain=DOMAIN,
                created_utc=now(), families=list(families), metrics=list(metrics), batch_set='all', worlds=worlds,
                script_sha256=X.file_sha(Path(__file__)), plan_sha256=PLAN_SHA, sources={f: v[2] for f, v in data.items()},
                consistency_with_family_results=checks,
                bootstrap=dict(seed_sequence=[MASTER, MAIN_KEY], draws=DRAWS,
                               pairing='same draw matrix for every family (plan bootstrap.use); intervals describe calendar variation'),
                note=('tau is set by the learning-rate calibration and is listed for reference only; differences are first family minus second; '
                      'the tau ratio pairs draw b of the wind domain with draw b of Wikipedia for each family'),
                family_summary=summary, paired_differences=diffs,
                tau_ratio={fam: {g: {f'wikipedia_{bs}': ratios[fam][(g, bs)] for bs in D.WIKI_BATCH_SETS} for g in D.TAU_RATIO_GROUPS} for fam in families},
                tau_ratio_paired_differences=ratio_diffs, plan_notes=PLAN_NOTES)


def main_cross_family(argv=None):
    ap = argparse.ArgumentParser(prog='analyze_tpami_wind_v01.py cross-family')
    ap.add_argument('--families', nargs='+', required=True, choices=X.FAMILIES)
    ap.add_argument('--metrics', nargs='+', default=[PRIMARY], choices=METRICS)
    ap.add_argument('--results-root', type=Path, default=OUT_ROOT)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    out = a.out or a.results_root / 'CROSS_FAMILY_v01.json'
    require(not out.exists(), 'Cross-family output exists: ' + str(out))
    result = cross_family(a.families, a.metrics, a.results_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    print(json.dumps(dict(domain=DOMAIN, label=LABEL, families=a.families, checks=result['consistency_with_family_results'], out=str(out))))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['cross-family']:
        return main_cross_family(argv[1:])
    ap = argparse.ArgumentParser(
        epilog=('cross-family mode: analyze_tpami_wind_v01.py cross-family --families F1 F2 [...] [--metrics M ...] '
                '[--results-root DIR] [--out FILE] (paired differences between families, from their analysed results)'))
    ap.add_argument('--family', required=True, choices=X.FAMILIES)
    ap.add_argument('--verification', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path)
    ap.add_argument('--wiki-evidence', type=Path, help="test mode only: a folder with the family's Wikipedia RESULT.json and DRAWS.npz")
    ap.add_argument('--worlds', type=Path, help='test mode only: a worlds folder')
    ap.add_argument('--acquisition', type=Path, help='test mode only: the acquisition folder of those worlds (daily.npz, passed_pairs.json)')
    a = ap.parse_args(argv)
    require(a.out_dir is not None or not X.TEST_MODE, 'The test mode needs an explicit --out-dir')
    out_dir = a.out_dir or OUT_ROOT / a.family
    require(not out_dir.exists(), 'The analysis runs once; output folder exists')
    result, rows, b1, keep = analyze(a.family, a.verification, a.worlds, a.acquisition, a.wiki_evidence)
    D.write_outputs(out_dir, result, rows, b1, keep)
    print(json.dumps(dict(domain=DOMAIN, label=LABEL, family=a.family, status=result['status'], records=result['record_count'], out=str(out_dir))))


if __name__ == '__main__':
    main()
