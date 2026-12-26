# E4 copy of scripts/analyze_llm_module_formal_v01.py (the formal run of the language-model module with ten times the learning rates). Every difference from scripts/analyze_llm_module_formal_v01.py is listed in protocol/llm_strength_derivation_v01.json and checked by scripts/test_llm_strength_derivation_v01.py.
"""Analysis of the formal run of the language-model module. Draft; frozen with the formal design.

--family F --kind train    the measured quantities of a family from its verified training sessions (parts a and b)
--family F --kind emu      the same computation on the losses of the emulated models: the predictions of the family
--summary                  the reading rules R1, R2, R3 of every family (training results) and the count per rule
Each output is written once: evidence/llm_strength_v01/analysis/<kind>/<family>/RESULT.json and RECORDS.csv,
evidence/llm_strength_v01/analysis/MODULE_RESULT.json.

Per world and policy the quantities are those of the frozen scorer of the main grid (scripts/score_tpami_wiki_v01.py,
first period only; the unit loss is given three times in the place of the three periods): tau, sigma_X, sigma_sib,
sigma_far, DE = tau - sigma_X, I, Ghat. Pooling is done by the functions of the frozen main analysis
(scripts/analyze_tpami_main_wiki_v01.py: pooled_group, pooled_draws, pooled_point, summarize_draws), called with the worlds,
quantities and ratios of this module in the place of its own: ratios of means over the worlds, strata weighted equally,
T by its stratum rule, Z, Z_complement and R also pooled together (half_pooled), an undefined record (non-finite job) left
out and listed. Intervals: world bootstrap default_rng(SeedSequence([master_seed, 40])).integers(0, W, (10000, W)),
numpy.quantile [0.025, 0.975]. Fixed similarity bins: unit level, pooled over the worlds without stratum weights,
recomputed in every draw; computed for the target coverage (the measure of the strata) and, with the same edges, for the
second similarity measure of the worlds (the cosine between the two targets). The primary loss decides the rules; the two
other losses are reported in the same tables.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse, csv, json

import numpy as np

import analyze_tpami_main_wiki_v01 as MA
import run_llm_module_strength_v01 as X
import score_tpami_wiki_v01 as S
import tpami_policies_v01 as TP
import verify_llm_module_strength_session_v01 as Y

R = X.R
ROOT = R.ROOT
FREEZE_RECORD = Y.FREEZE_RECORD
OUT_ROOT = Y.EVIDENCE / 'analysis'
LOSSES = ('loss_target', 'loss_all', 'loss_target_per_char')
PRIMARY = 'loss_target'
TREATED = ('Z', 'Z_complement', 'R', 'Q', 'L', 'S', 'T')
HALF = ('Z', 'Z_complement', 'R')
GROUPS = TREATED + ('half_pooled',)
SCOPES = ('overall', 'stratum_0', 'stratum_1', 'stratum_2', 'stratum_3')
MEANS = ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'sib_minus_far', 'DE', 'I', 'Ghat')
RATIOS = dict(lambda_X=('sigma_X', 'tau'), lambda_sib=('sigma_sib', 'tau'), lambda_far=('sigma_far', 'tau'), sib_minus_far_over_tau=('sib_minus_far', 'tau'),
              recovery_G=('Ghat', 'tau'), direct_share=('DE', 'tau'))
BIN_EDGES = (0.5, 0.6, 0.7, 0.8)
BINS = ('<0.5', '0.5-0.6', '0.6-0.7', '0.7-0.8', '>=0.8')
BIN_QUANTITIES = ('tau', 'sigma_sib', 'sigma_far')
DRAWS, BOOT_KEY, SET = 10000, 40, 'formal'
require = R.require


@contextmanager
def main_analysis(world_keys):
    """The pooling functions of the frozen main analysis with the worlds, quantities and ratios of this module."""
    values = dict(WORLDS=tuple(world_keys), BATCH_SETS=(SET,), batch_positions=lambda batch_set: list(range(len(world_keys))), MEANS=MEANS, RATIOS=RATIOS, HALF=HALF)
    saved = {k: getattr(MA, k) for k in values}
    try:
        for k, v in values.items():
            setattr(MA, k, v)
        yield MA
    finally:
        for k, v in saved.items():
            setattr(MA, k, v)


def bootstrap_index(master_seed, W):
    return np.random.default_rng(np.random.SeedSequence([int(master_seed), BOOT_KEY])).integers(0, W, size=(DRAWS, W))


def scopes_of(policy, w):
    return ('overall',) + tuple(f'stratum_{k}' for k in S.scope_strata(policy, w))


def world_records(family, world, w, masks, losses):
    """Rows of one world: every treated policy against C, every loss and scope. losses: {model: {loss: array of 64} or None}."""
    three = lambda v: np.stack([v, v, v])
    rows = []
    for metric in LOSSES:
        for pol in TREATED:
            missing = [m for m in ('F', pol, 'C') if losses.get(m) is None]
            for scope in scopes_of(pol, w):
                base = dict(family=family, world=world, metric=metric, policy=pol, control='C', scope=scope)
                if missing:
                    rows.append(dict(base, defined=False, missing_models=missing))
                    continue
                rec = S.record({m: three(losses[m][metric]) for m in ('F', pol, 'C')}, pol, 'C', np.asarray(masks[pol], dtype=np.int64), w, scope)
                keep = {k: rec[k] for k in ('tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'DE', 'I', 'Ghat', 'bG', 'saturation_in_scope', 'n_exposed', 'n_sib', 'n_far', 'max_identity_residual')}
                keep['sib_minus_far'] = None if rec['sigma_sib'] is None or rec['sigma_far'] is None else rec['sigma_sib'] - rec['sigma_far']
                rows.append(dict(base, defined=True, **keep))
    return rows


def bin_arrays(world_keys, masks, losses, coverage, strata):
    """Per world, group, bin and quantity: sums and counts of Y(policy) - Y(C) over the exposed units (tau), the unexposed
    units whose sibling is exposed (sigma_sib) and the unexposed units whose sibling is unexposed (sigma_far); primary loss."""
    W = len(world_keys)
    sums = {g: np.zeros((W, len(BINS), len(BIN_QUANTITIES))) for g in GROUPS}
    counts = {g: np.zeros((W, len(BINS), len(BIN_QUANTITIES))) for g in GROUPS}
    excluded = {g: [] for g in GROUPS}
    for i, world in enumerate(world_keys):
        bins = np.digitize(coverage[world], BIN_EDGES)
        for pol in TREATED:
            L = losses[world]
            if any(L.get(m) is None for m in (pol, 'C')):
                for g in (pol,) + (('half_pooled',) if pol in HALF else ()):
                    excluded[g].append(world if g == pol else f'{world}:{pol}')
                continue
            delta, mask = L[pol][PRIMARY] - L['C'][PRIMARY], np.asarray(masks[world][pol])
            scope = np.isin(strata[world], TP.t_strata(i)) if pol == 'T' else np.ones(64, dtype=bool)
            groups = (mask == 1, (mask == 0) & (mask[S.TWIN] == 1), (mask == 0) & (mask[S.TWIN] == 0))
            for g in (pol,) + (('half_pooled',) if pol in HALF else ()):
                for q, sel in enumerate(groups):
                    for b in range(len(BINS)):
                        pick = sel & scope & (bins == b)
                        sums[g][i, b, q] += float(delta[pick].sum())
                        counts[g][i, b, q] += int(pick.sum())
    return sums, counts, excluded


def pooled_bins(sums, counts, index):
    """{bin: quantities}: unit-level means and the ratios to tau, with the interval over the draws in which they are defined."""
    out = {}
    for b, name in enumerate(BINS):
        point, draws = {}, {}
        for q, quantity in enumerate(BIN_QUANTITIES):
            s, c = float(sums[:, b, q].sum()), float(counts[:, b, q].sum())
            point[quantity] = s / c if c > 0 else None
            ds, dc = sums[index][:, :, b, q].sum(axis=1), counts[index][:, :, b, q].sum(axis=1)
            with np.errstate(invalid='ignore', divide='ignore'):
                draws[quantity] = np.where(dc > 0, ds / np.where(dc > 0, dc, 1), np.nan)
        res = {quantity: MA.summarize_draws(point[quantity], draws[quantity]) for quantity in BIN_QUANTITIES}
        for ratio, numer in (('lambda_sib', 'sigma_sib'), ('lambda_far', 'sigma_far')):
            res[ratio] = MA.summarize_draws(MA.ratio_point(point[numer], point['tau']), MA.ratio_values(draws[numer].copy(), draws['tau'].copy()))
        res['units'] = {quantity: int(counts[:, b, q].sum()) for q, quantity in enumerate(BIN_QUANTITIES)}
        out[name] = res
    return out


def result_from_losses(family, world_keys, masks, losses, coverage, strata, master_seed, cell_draws=None, cosine=None):
    """The pooled quantities of one family. masks[world][policy], losses[world][model] = {loss: array} or None,
    coverage[world] and strata[world] = arrays over the 64 units. Returns (result parts, world rows)."""
    W = len(world_keys)
    index = bootstrap_index(master_seed, W)
    rows = [r for i, world in enumerate(world_keys) for r in world_records(family, world, i, masks[world], losses[world])]
    by_key = {(r['world'], r['metric'], r['policy'], r['scope']): r for r in rows}
    pooled, kept = {}, {}
    with main_analysis(world_keys) as ma:
        for metric in LOSSES:
            pooled[metric] = {}
            for group in GROUPS:
                pooled[metric][group] = {}
                for scope in SCOPES:
                    out, _, draws = ma.pooled_group(by_key, group, scope, metric, {SET: index})
                    pooled[metric][group][scope] = out[SET]
                    kept[(metric, group, scope)] = draws[SET]
    rules = {}
    for metric in LOSSES:
        q = pooled[metric]['Q']
        r1, r2 = q['overall']['quantities']['sib_minus_far_over_tau'], pooled[metric]['half_pooled']['overall']['quantities']['recovery_G']
        top, bottom = q['stratum_3']['quantities']['lambda_sib'], q['stratum_0']['quantities']['lambda_sib']
        diff = MA.summarize_draws(None if top['point'] is None or bottom['point'] is None else top['point'] - bottom['point'],
                                  kept[(metric, 'Q', 'stratum_3')]['lambda_sib'] - kept[(metric, 'Q', 'stratum_0')]['lambda_sib'])
        above = lambda v, x: bool(v['interval'] is not None and v['draws_dropped'] == 0 and v['interval'][0] > x)
        below = lambda v, x: bool(v['interval'] is not None and v['draws_dropped'] == 0 and v['interval'][1] < x)
        rules[metric] = dict(R1=dict(quantity='(sigma_sib - sigma_far) / tau at Q', value=r1, passed=above(r1, 0.0)),
                             R2=dict(quantity='Ghat / tau, half_pooled', value=r2, passed=below(r2, 1.0)),
                             R3=dict(quantity='lambda_sib at Q, stratum_3 minus stratum_0', value=diff, passed=above(diff, 0.0)))
    if cell_draws is not None:                              # the cells of the prediction comparison: lambda_sib, half_pooled, per stratum, primary loss (draws by stratum)
        cell_draws.update({k: kept[(PRIMARY, 'half_pooled', f'stratum_{k}')]['lambda_sib'] for k in range(4)})
    sums, counts, excluded = bin_arrays(world_keys, masks, losses, coverage, strata)
    bins = {g: dict(records_excluded_nonfinite=excluded[g], bins=pooled_bins(sums[g], counts[g], index)) for g in GROUPS}
    residual = max((r['max_identity_residual'] for r in rows if r['defined']), default=None)
    second = {}
    if cosine is not None:                                  # the same bins with the second similarity measure of the worlds
        s2, c2, e2 = bin_arrays(world_keys, masks, losses, cosine, strata)
        second['similarity_bins_target_cosine'] = dict(measure='target_cosine', edges=list(BIN_EDGES), loss=PRIMARY,
                                                       groups={g: dict(records_excluded_nonfinite=e2[g], bins=pooled_bins(s2[g], c2[g], index)) for g in GROUPS})
    return dict(worlds=list(world_keys), bootstrap=dict(draws=DRAWS, key=[int(master_seed), BOOT_KEY], unit='world'), pooled=pooled, reading_rules=rules,
                similarity_bins=dict(measure='target_coverage', edges=list(BIN_EDGES), loss=PRIMARY, groups=bins), max_identity_residual=residual, **second), rows


def read_losses(folder, job_id, rep):
    path = Path(folder) / 'out/jobs' / job_id / 'evaluation.npz'
    require(R.file_sha(path) == rep['evaluation']['sha256'], 'Evaluation file changed: ' + job_id)
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].astype(np.float64) for k in LOSSES}


def family_inputs(family, kind, d, man, evidence=None, copies=None):
    """Masks, losses, coverage and strata of every world from the world files and the verified sessions of the family; then the
    session summaries and the second similarity measure of the units."""
    masks, losses, coverage, strata, sessions, cosine = {}, {}, {}, {}, {}, {}
    for half, worlds in X.parts(man).items():
        session = f'{family}_{kind}_{half}'
        jobs, records = Y.session_jobs(session, d, man, evidence, copies)
        sessions[session] = [dict(run=r['run'], run_id=r['run_id'], gpu=r['gpu'], complete=r['complete'], nonfinite_jobs=r['nonfinite_jobs'], repeats=r['repeats'],
                                  work_seconds_median=r['work_seconds_median'], peak_cuda_allocated_bytes_max=r['peak_cuda_allocated_bytes_max']) for r in records]
        for world in worlds:
            meta, arrays = R.load_world(world)
            require(meta['local_index'] == man['world_keys'].index(world), 'World order differs')
            masks[world] = {p: arrays[f'mask_{p}'] for p in d['policies']}
            coverage[world] = np.array([u['target_coverage'] for u in meta['units']], dtype=np.float64)
            cosine[world] = np.array([u['target_cosine'] for u in meta['units']], dtype=np.float64)
            strata[world] = np.array([u['stratum'] for u in meta['units']])
            require(np.array_equal(strata[world], S.STRATA_LAYOUT), 'The strata of the units are not the layout of the scorer')
            folder, rep = jobs[f'f_eval_{family}_{world}']
            L = dict(F=read_losses(folder, f'f_eval_{family}_{world}', rep))
            for p in d['policies']:
                job_id = f'{kind}_{family}_{world}_{p}'
                folder, rep = jobs[job_id]
                L[p] = read_losses(folder, job_id, rep) if rep['status'] == 'passed' else None
            losses[world] = L
    return masks, losses, coverage, strata, sessions, cosine


def analyze(family, kind, evidence=None, copies=None, worlds_dir=None):
    d = X.design()
    man = X.open_worlds(d, worlds_dir)
    require(family in d['families'] and kind in X.KINDS, 'Unknown family or kind')
    masks, losses, coverage, strata, sessions, cosine = family_inputs(family, kind, d, man, evidence, copies)
    parts, rows = result_from_losses(family, man['world_keys'], masks, losses, coverage, strata, d['master_seed'], cosine=cosine)
    result = dict(result_id='llm_module_strength_family_result_v01', family=family, kind=kind, role='measured' if kind == 'train' else 'predicted by the gradient emulation',
                  learning_rate=d['families'][family]['learning_rate'], design_sha256=R.file_sha(X.DESIGN), worlds_manifest_sha256=R.file_sha(R.STATE['worlds_dir'] / 'manifest.json'),
                  analysis_sha256=R.file_sha(__file__), scorer_sha256=R.file_sha(S.__file__), main_analysis_sha256=R.file_sha(MA.__file__), verifier_sha256=R.file_sha(Y.__file__),
                  created_utc=R.now(), sessions=sessions, primary_loss=PRIMARY, **parts)
    return result, rows


def write_family(result, rows, out_root=None):
    folder = Path(out_root or OUT_ROOT) / result['kind'] / result['family']
    require(not folder.exists(), 'The result of this family and kind exists')
    folder.mkdir(parents=True)
    columns = ['family', 'world', 'metric', 'policy', 'control', 'scope', 'defined', 'tau', 'sigma_X', 'sigma_sib', 'sigma_far', 'sib_minus_far', 'DE', 'I', 'Ghat', 'bG',
               'saturation_in_scope', 'n_exposed', 'n_sib', 'n_far', 'max_identity_residual']
    with open(folder / 'RECORDS.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    result = dict(result, records_sha256=R.file_sha(folder / 'RECORDS.csv'))
    R.write_json(folder / 'RESULT.json', result)
    return folder


def summary(d, out_root=None):
    """The reading rules of every family from its training result; a family without a result is 'undetermined'."""
    root = Path(out_root or OUT_ROOT)
    families = {}
    for family in d['families']:
        path = root / 'train' / family / 'RESULT.json'
        if not path.is_file():
            families[family] = dict(status='undetermined', R1=None, R2=None, R3=None)
            continue
        res = json.loads(path.read_text())
        require(res['design_sha256'] == R.file_sha(X.DESIGN) and res['kind'] == 'train', 'A family result is not a training result of this design')
        rules = res['reading_rules'][PRIMARY]
        families[family] = dict(status='determined', result_sha256=R.file_sha(path), **{k: dict(passed=rules[k]['passed'], value=rules[k]['value']) for k in ('R1', 'R2', 'R3')})
    counts = {k: sum(1 for v in families.values() if v[k] is not None and v[k]['passed']) for k in ('R1', 'R2', 'R3')}
    words = lambda n: {len(families): f'all {len(families)} families reproduce', 0: 'no family reproduces'}.get(n, f'{n} of {len(families)} families reproduce')
    return dict(result_id='llm_module_strength_module_result_v01', design_sha256=R.file_sha(X.DESIGN), analysis_sha256=R.file_sha(__file__), created_utc=R.now(), primary_loss=PRIMARY,
                rules=dict(R1='sibling spillover: (sigma_sib - sigma_far) / tau at Q, interval above 0', R2='audit bias: Ghat / tau pooled at half saturation, interval below 1',
                           R3='spillover rises with similarity: lambda_sib at Q, top minus bottom stratum, interval above 0'),
                families=families, families_passing=counts, conclusion={k: words(n) for k, n in counts.items()},
                undetermined=[f for f, v in families.items() if v['status'] == 'undetermined'])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--family')
    ap.add_argument('--kind', choices=sorted(X.KINDS))
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args(argv)
    require(not R.TEST_MODE, 'The analysis has no test mode')
    d = X.design()
    fr = json.loads(FREEZE_RECORD.read_text())
    require(fr['design']['sha256'] == X.DESIGN_SHA and fr['analysis_sha256'] == R.file_sha(__file__) and fr['scorer_sha256'] == R.file_sha(S.__file__)
            and fr['main_analysis_sha256'] == R.file_sha(MA.__file__) and fr['verifier_sha256'] == R.file_sha(Y.__file__), 'Design, analysis, scorer or verifier differ from the freeze record')
    if a.summary:
        require(not (OUT_ROOT / 'MODULE_RESULT.json').exists(), 'The module result exists')
        res = summary(d)
        R.write_json(OUT_ROOT / 'MODULE_RESULT.json', res)
        print(json.dumps(dict(families_passing=res['families_passing'], conclusion=res['conclusion'], undetermined=res['undetermined']), indent=1))
        return
    require(a.family is not None and a.kind is not None, '--family and --kind are required')
    result, rows = analyze(a.family, a.kind)
    folder = write_family(result, rows)
    print(json.dumps(dict(family=a.family, kind=a.kind, folder=str(folder.relative_to(ROOT)), reading_rules={k: v['passed'] for k, v in result['reading_rules'][PRIMARY].items()}), indent=1))


if __name__ == '__main__':
    main()
