"""Exploratory: the rules of the station-domain prediction design applied to the Wikipedia cells of gate G0.

This tests nothing: the Wikipedia results were known when the rules were written. The script produces the Wikipedia
figures that protocol/gradpred_domain_prediction_design_v01.json quotes (comparison, limits) and shows how the
statement of scripts/gradpred_domain_criteria_v01.py behaves when the Wikipedia worlds are resampled and in
constructed domains whose cells lie close together. No station-domain file is read.

The measured and the emulated records of every world come from the frozen G0 analysis
(scripts/analyze_gradpred_wiki_v01a.analyze), which is run in memory with its checks; nothing of it is written. Its
function `both` is wrapped only to keep the records it receives.

Output: evidence/gradpred_wiki_v01/criteria_exploration_v01/RESULT.json
Usage: python3 scripts/explore_gradpred_domain_criteria_v01.py
"""
from datetime import datetime, timezone
from pathlib import Path
import itertools
import json
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import analyze_gradpred_wiki_v01a as A2
import gradpred_domain_criteria_v01 as K

A1, AN, X = A2.A1, A2.AN, A2.X
EXPORTS = ROOT / 'evidence/gradpred_wiki_v01/exports'
G0_RESULT = ROOT / 'evidence/gradpred_wiki_v01/analysis_v01a/RESULT.json'
OUT = ROOT / 'evidence/gradpred_wiki_v01/criteria_exploration_v01/RESULT.json'
SEED = (20261111, 7)
REPLICATES, INNER = 2000, 300
PARAMETRIC, PARAMETRIC_DRAWS = 2000, 300
STATEMENTS = ('close_agreement', 'consistent', 'not_confirmed', 'not_informative', 'not_evaluable')
require = A1.require


def frozen_records():
    """Measured and emulated records per family, and the bootstrap index, as the frozen analysis uses them."""
    kept, original = [], A1.both

    def both(measured, predicted, group, scope, index, names):
        if not kept or kept[-1][0] is not measured:
            kept.append((measured, predicted, index))
        return original(measured, predicted, group, scope, index, names)

    A1.both = both
    try:
        result = A2.analyze({s: EXPORTS / s for s in A2.SESSIONS})
    finally:
        A1.both = original
    stored = json.loads(G0_RESULT.read_text())
    require(result['g0'] == stored['g0'] and result['cells'] == stored['cells'], 'The analysis in memory differs from the stored G0 result')
    require(len(kept) == len(A1.FAMILIES), 'Records of the four families expected')
    return dict(zip(A1.FAMILIES, kept)), stored


def world_sums(by_key, scope):
    """Per world, the sums of tau and sigma_sib over the half-saturation policies (the summands of the pooled ratio)."""
    tau, sigma = np.zeros(len(AN.WORLDS)), np.zeros(len(AN.WORLDS))
    for i, world in enumerate(AN.WORLDS):
        for policy in AN.HALF:
            rec = by_key[world, AN.PRIMARY, policy, scope]
            require(rec['defined'] and rec['tau'] is not None and rec['sigma_sib'] is not None, 'Undefined Wikipedia record')
            tau[i] += rec['tau']
            sigma[i] += rec['sigma_sib']
    return tau, sigma


def counts(statements):
    return {s: int(sum(x == s for x in statements)) for s in STATEMENTS if any(x == s for x in statements) or s != 'not_evaluable'}


def quantiles(values):
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    return dict(n=int(len(v)), q05=float(np.quantile(v, 0.05)), q25=float(np.quantile(v, 0.25)), median=float(np.median(v)), q75=float(np.quantile(v, 0.75)),
                q95=float(np.quantile(v, 0.95)), share_at_least_threshold=float((v >= K.STABILITY_THRESHOLD).mean()))


def main():
    records, stored = frozen_records()
    keys = [(f, s) for f in A1.FAMILIES for s in A1.STRATA]
    C = len(keys)
    tau_m, sig_m, tau_p, sig_p = (np.zeros((C, len(AN.WORLDS))) for _ in range(4))
    index = None
    for j, (family, scope) in enumerate(keys):
        measured, predicted, index = records[family]
        tau_m[j], sig_m[j] = world_sums(measured, scope)
        tau_p[j], sig_p[j] = world_sums(predicted, scope)
        for by_key, tau, sigma in ((measured, tau_m[j], sig_m[j]), (predicted, tau_p[j], sig_p[j])):   # the sums reproduce the frozen pooling
            q, d = A1.pooled(by_key, A1.PRIMARY_GROUP, scope, index)
            require(abs(sigma.sum() / tau.sum() - q['lambda_sib']['point']) <= 1e-12, 'Pooled point differs')
            idx = index[A1.PRIMARY_SET]
            require(np.allclose(sigma[idx].sum(axis=1) / tau[idx].sum(axis=1), d['lambda_sib'], rtol=1e-12, atol=1e-14), 'Pooled draws differ')
    ratio = lambda sig, tau, pos: sig[:, pos].sum(axis=-1) / tau[:, pos].sum(axis=-1)
    idx = index[A1.PRIMARY_SET]
    M, P = ratio(sig_m, tau_m, np.arange(16)), ratio(sig_p, tau_p, np.arange(16))
    DM, DP = ratio(sig_m, tau_m, idx).T, ratio(sig_p, tau_p, idx).T                                      # (draws, cells)
    interval = np.quantile(DM, K.QUANTILES, axis=0)
    by_cell = {(c['family'], c['stratum']): c for c in stored['cells']}
    for j, key in enumerate(keys):
        c = by_cell[key]
        require(abs(M[j] - c['measured']) <= 1e-12 and abs(P[j] - c['predicted']) <= 1e-12
                and np.allclose(interval[:, j], c['interval'], rtol=1e-9, atol=1e-12), 'Cell differs from the stored G0 result')

    def cells_of(meas, lo, hi, pred):
        return [dict(family=f, stratum=s, measured=float(meas[j]), interval=[float(lo[j]), float(hi[j])], predicted=float(pred[j])) for j, (f, s) in enumerate(keys)]

    strata = np.array([A1.STRATA.index(s) for _, s in keys])
    stratum_mean = lambda v: np.array([v[strata == k].mean() for k in range(4)])[strata]
    cells = cells_of(M, interval[0], interval[1], P)

    # ---- the Wikipedia comparison under the rules of the design
    wiki = K.evaluate(cells, DM)
    r2_in_sample = stratum_mean(M)
    beyond = K.beyond_references(cells, DM, DP, dict(measured_stratum_means_in_sample=list(r2_in_sample)))
    fam = np.array([A1.FAMILIES.index(f) for f, _ in keys])
    permuted = []
    for perm in itertools.permutations(range(4)):
        pred = np.concatenate([P[fam == perm[f]] for f in range(4)])
        permuted.append(K.evaluate(cells_of(M, interval[0], interval[1], pred), DM)['statement'])
    no_family = K.evaluate(cells_of(M, interval[0], interval[1], stratum_mean(P)), DM)
    halves = {}
    for name, pos in (('block1', np.arange(8)), ('batch2', np.arange(8, 16))):
        halves[name] = ratio(sig_m, tau_m, pos)
    wikipedia = dict(
        statement=wiki, paired_rho=K.paired_rho(cells, DM, DP), family_assignments=K.family_assignments(cells), beyond_references=beyond,
        without_family_information=dict(
            stratum_mean_of_the_emulated_values={k: no_family[k] for k in ('statement', 'rho', 'informative_cells', 'within_factor_2', 'mean_absolute_error')},
            family_labels_permuted=dict(assignments=len(permuted), statements=counts(permuted))),
        split_halves=dict(
            note='the measured cells of the first eight and of the last eight worlds; one half taken as a fixed prediction of the other',
            spearman=K.spearman(halves['block1'], halves['batch2']), mean_absolute_difference=float(np.abs(halves['block1'] - halves['batch2']).mean()),
            block1=[float(v) for v in halves['block1']], batch2=[float(v) for v in halves['batch2']]))

    # ---- the statement when the Wikipedia worlds are resampled (double bootstrap: replicate worlds, then draws within the replicate)
    rng = np.random.default_rng(np.random.SeedSequence(list(SEED)))
    draw_positions = lambda n: np.concatenate([rng.integers(0, 8, size=(n, 8)), rng.integers(0, 8, size=(n, 8)) + 8], axis=1)
    kinds = ('emulation_recomputed_on_the_replicate', 'emulation_fixed_at_its_16_world_values', 'measured_stratum_means_of_the_16_worlds_fixed',
             'emulated_values_in_random_order')
    got = {k: [] for k in kinds}
    S, informative, claims = [], [], dict(replicates=0, closer_than_fixed_stratum_means=0, family_specific_information=0)
    for _ in range(REPLICATES):
        w = draw_positions(1)[0]
        tm, sm, tp, sp = tau_m[:, w], sig_m[:, w], tau_p[:, w], sig_p[:, w]
        inner = draw_positions(INNER)
        pos = np.arange(16)
        m_rep, p_rep = ratio(sm, tm, pos), ratio(sp, tp, pos)
        dm, dp = ratio(sm, tm, inner).T, ratio(sp, tp, inner).T
        lo, hi = np.quantile(dm, K.QUANTILES, axis=0)
        if not (np.isfinite(dm).all() and np.isfinite(dp).all()):
            continue
        for kind, pred in zip(kinds, (p_rep, P, r2_in_sample, rng.permutation(P))):
            got[kind].append(K.evaluate(cells_of(m_rep, lo, hi, pred), dm))
        e = got[kinds[0]][-1]
        S.append(e['ranking_stability']['S']); informative.append(e['informative_cells'])
        b = K.beyond_references(cells_of(m_rep, lo, hi, p_rep), dm, dp, dict(fixed=list(r2_in_sample)))
        claims['replicates'] += 1
        claims['closer_than_fixed_stratum_means'] += int(b['differences']['fixed']['claim'])
        claims['family_specific_information'] += int(b['family_specific_information'])
    resampled = dict(
        replicates=len(S), draws_within_a_replicate=INNER, seed_sequence=list(SEED),
        note=('every replicate draws 8 of the first 8 and 8 of the last 8 worlds with replacement; its measured cells, intervals and stability come from the '
              'replicate and its own draws'),
        statements={k: counts([e['statement'] for e in v]) for k, v in got.items()},
        ranking_stability_S=quantiles(S), informative_cells=dict(min=int(min(informative)), median=float(np.median(informative)), max=int(max(informative))),
        beyond_references_claims=claims)

    # ---- constructed domains whose cells lie close together (the case for which the stability of the ranking was added)
    parametric = []
    for low, high in ((0.1, 0.6), (0.3, 0.6), (0.4, 0.5)):
        for sd in (0.05, 0.10):
            for shared, own in ((0.0, 0.0), (0.8, 0.03), (0.8, 0.08)):
                st, Sv = [], []
                for _ in range(PARAMETRIC):
                    truth = rng.uniform(low, high, C)
                    eps = rng.normal(0, sd, C)
                    meas = truth + eps
                    pred = truth + shared * eps + rng.normal(0, own, C) if own else truth + shared * eps
                    e = K.evaluate(cells_of(meas, meas - 1.96 * sd, meas + 1.96 * sd, pred), meas[None, :] + rng.normal(0, sd, (PARAMETRIC_DRAWS, C)))
                    st.append(e['statement']); Sv.append(e['ranking_stability']['S'])
                parametric.append(dict(true_values_uniform_in=[low, high], measurement_sd=sd, share_of_the_measurement_noise_followed=shared, own_error_sd=own,
                                       median_S=float(np.median(Sv)), statements=counts(st)))

    result = dict(
        status='exploratory_wikipedia_only', created_utc=datetime.now(timezone.utc).isoformat(),
        note=('Wikipedia cells of gate G0 under the rules of protocol/gradpred_domain_prediction_design_v01.json. The Wikipedia results were known when the rules '
              'were written; nothing here is a test. No station-domain file was read.'),
        script_sha256=X.file_sha(Path(__file__)), criteria_sha256=X.file_sha(Path(K.__file__)),
        g0_result=dict(path=AN.rel(G0_RESULT), sha256=X.file_sha(G0_RESULT)),
        environment=dict(python=platform.python_version(), numpy=np.__version__),
        cells=[dict(family=f, stratum=s) for f, s in keys], wikipedia=wikipedia, resampled_worlds=resampled,
        constructed_domains=dict(note=('16 true values uniform in a range; measured = true + noise; prediction = true + share * noise + own error; all intervals '
                                       'exclude 0; replicates per row: %d' % PARAMETRIC), rows=parametric))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    tmp.replace(OUT)
    show = dict(statement=wiki['statement'], rho=wiki['rho'], n=wiki['informative_cells'], m=wiki['within_factor_2'], S=wiki['ranking_stability']['S'],
                paired_rho=wikipedia['paired_rho'], beyond={k: (round(v['difference'], 4), [round(x, 4) for x in v['interval']], v['claim']) for k, v in beyond['differences'].items()},
                split_halves=(wikipedia['split_halves']['spearman'], wikipedia['split_halves']['mean_absolute_difference']),
                resampled=resampled['statements'], S_replicates=resampled['ranking_stability_S'], claims=claims)
    print(json.dumps(show, indent=1))
    print('written', AN.rel(OUT))


if __name__ == '__main__':
    main()
