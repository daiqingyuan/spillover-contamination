"""Decision functions of the station-domain prediction design.

Design: protocol/gradpred_domain_prediction_design_v01.json, comparison (cells, evaluable, criteria, beyond_references,
descriptive). These functions turn measured and predicted cell values into the statement of a domain. They are pure
functions of numbers: no file is read or written here. They are frozen with the design, before any station-domain
data exist; the comparison script (scripts/analyze_gradpred_domain_v01.py, written later) calls them unchanged.

A cell is a dict with family, stratum, measured (point estimate), interval (low, high of the measured 95% interval)
and predicted (point estimate); None or a non-finite number means undefined. Draws are arrays of shape
(draws, number of cells), aligned with the list of cells: the measured and the emulated cell values recomputed from
the worlds of each draw of the domain bootstrap.

Statement of a domain (comparison.criteria.statement), over the cells of the complete families:
  rho = Spearman rank correlation of predicted and measured point estimates,
  n   = number of cells whose measured interval excludes 0, m = those with predicted / measured in [0.5, 2],
  S   = stability of the measured ranking (median Spearman correlation of the measured points with their own draws);
  close_agreement  rho >= 0.8 and n >= 4 and 5*m >= 4*n
  consistent       otherwise, rho >= 0.6 and n >= 3 and 3*m >= 2*n
  not_confirmed    otherwise, n >= 3 and 3*m < 2*n, or rho < 0.6 while the measured ranking is stable
  not_informative  every remaining case
  not_evaluable    fewer than three complete families
"""
import itertools
import math

import numpy as np

RANK_CONSISTENT, RANK_CLOSE = 0.6, 0.8
RATIO_RANGE = (0.5, 2.0)
MIN_INFORMATIVE, MIN_INFORMATIVE_CLOSE = 3, 4
STABILITY_THRESHOLD = 0.8
MIN_COMPLETE_FAMILIES, STRATA = 3, 4
QUANTILES = (0.025, 0.975)
FIXED_REFERENCES = ('R1', 'R2', 'R3')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def finite(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) and math.isfinite(x)


def average_ranks(values):
    """Ranks 1..n with the average rank for ties (as in scripts/analyze_gradpred_wiki_v01.py)."""
    x = np.asarray(values, dtype=np.float64)
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b):
    """Spearman rank correlation with average ranks; None when one side is constant."""
    require(len(a) == len(b) and len(a) >= 2, 'Rank correlation needs two sequences of the same length')
    ra, rb = average_ranks(a), average_ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def cell_defined(c):
    iv = c.get('interval')
    return bool(finite(c.get('measured')) and finite(c.get('predicted')) and iv is not None and len(iv) == 2 and finite(iv[0]) and finite(iv[1]))


def used_cells(cells):
    """Positions of the cells of the complete families, and these families in their order of appearance. A family is
    complete when its four cells (one per stratum) are defined."""
    by_family = {}
    for i, c in enumerate(cells):
        by_family.setdefault(c['family'], []).append(i)
    labels = None
    use, families = [], []
    for family, idx in by_family.items():
        strata = sorted(str(cells[i]['stratum']) for i in idx)
        require(len(idx) == STRATA and len(set(strata)) == STRATA, f'Family {family} does not have one cell per stratum')
        require(labels is None or strata == labels, 'The families have different strata')
        labels = strata
        if all(cell_defined(cells[i]) for i in idx):
            families.append(family)
            use += idx
    return sorted(use), families


def _draws(draws, cells, use):
    d = np.asarray(draws, dtype=np.float64)
    require(d.ndim == 2 and d.shape[1] == len(cells) and d.shape[0] >= 1, 'Draws must have one column per cell')
    return d[:, use]


def _rank_rows(d):
    """Average ranks of every row of d (rows without ties are ranked at once)."""
    order = np.argsort(d, axis=1, kind='mergesort')
    ranks = np.empty_like(d)
    np.put_along_axis(ranks, order, np.arange(1, d.shape[1] + 1, dtype=np.float64)[None, :], axis=1)
    tied = (np.diff(np.take_along_axis(d, order, axis=1), axis=1) == 0).any(axis=1)
    for r in np.flatnonzero(tied):
        ranks[r] = average_ranks(d[r])
    return ranks


def _row_correlations(ra, rb):
    """Pearson correlation of matching rows (rb may be a single vector); NaN where a row is constant."""
    ra = ra - ra.mean(axis=-1, keepdims=True)
    rb = rb - rb.mean(axis=-1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(axis=-1) * (rb ** 2).sum(axis=-1))
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(den > 0, (ra * rb).sum(axis=-1) / den, np.nan)


def stability(points, draws):
    """Stability of the measured ranking: per draw in which every cell is finite, the Spearman correlation between the
    measured point estimates and the measured values of the draw; S is the median over the draws in which it is
    defined. Stable: S >= 0.8 with at least half of the draws used."""
    points, draws = np.asarray(points, dtype=np.float64), np.asarray(draws, dtype=np.float64)
    require(draws.ndim == 2 and draws.shape[1] == len(points) and np.isfinite(points).all(), 'Stability needs finite points and one column per cell')
    total = int(draws.shape[0])
    ok = np.isfinite(draws).all(axis=1)
    rp = average_ranks(points)
    rho = _row_correlations(_rank_rows(draws[ok]), rp[None, :]) if ok.any() and rp.std() > 0 else np.array([])
    rho = rho[np.isfinite(rho)]
    used = int(len(rho))
    S = float(np.median(rho)) if used else None
    return dict(S=S, draws=total, draws_used=used, threshold=STABILITY_THRESHOLD,
                stable=bool(S is not None and S >= STABILITY_THRESHOLD and 2 * used >= total))


def _counts(pred, meas, lo, hi):
    informative = (lo > 0) | (hi < 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(meas != 0, pred / meas, np.nan)
    inside = informative & (ratio >= RATIO_RANGE[0]) & (ratio <= RATIO_RANGE[1])
    return informative, ratio, inside


def decide(rho, n, m, stable):
    """The statement and the reading of each criterion from rho (None when undefined), n, m and the stability."""
    require(isinstance(n, int) and isinstance(m, int) and 0 <= m <= n and isinstance(stable, bool), 'Malformed counts')
    at_least = lambda t: rho is not None and rho >= t
    rank = 'met' if at_least(RANK_CONSISTENT) else ('not_met' if stable else 'not_informative')
    calibration = 'not_informative' if n < MIN_INFORMATIVE else ('met' if 3 * m >= 2 * n else 'not_met')
    if at_least(RANK_CLOSE) and n >= MIN_INFORMATIVE_CLOSE and 5 * m >= 4 * n:
        statement = 'close_agreement'
    elif rank == 'met' and calibration == 'met':
        statement = 'consistent'
    elif 'not_met' in (rank, calibration):
        statement = 'not_confirmed'
    else:
        statement = 'not_informative'
    return statement, rank, calibration


def evaluate(cells, measured_draws):
    """The statement of one domain (comparison.cells, evaluable, criteria)."""
    use, families = used_cells(cells)
    out = dict(complete_families=families, cells=len(cells), cells_used=len(use), evaluable=len(families) >= MIN_COMPLETE_FAMILIES)
    if not out['evaluable']:
        out['statement'] = 'not_evaluable'
        return out
    meas, pred = (np.array([cells[i][k] for i in use], dtype=np.float64) for k in ('measured', 'predicted'))
    lo, hi = (np.array([cells[i]['interval'][j] for i in use], dtype=np.float64) for j in (0, 1))
    informative, ratio, inside = _counts(pred, meas, lo, hi)
    rho = spearman(pred, meas)
    n, m = int(informative.sum()), int(inside.sum())
    st = stability(meas, _draws(measured_draws, cells, use))
    statement, rank, calibration = decide(rho, n, m, st['stable'])
    out.update(statement=statement, rho=rho, informative_cells=n, within_factor_2=m, rank_criterion=rank, calibration_criterion=calibration,
               ranking_stability=st, mean_absolute_error=float(np.abs(pred - meas).mean()),
               used=[dict(family=cells[i]['family'], stratum=cells[i]['stratum'], measured=float(meas[j]), interval=[float(lo[j]), float(hi[j])],
                          predicted=float(pred[j]), informative=bool(informative[j]),
                          ratio=float(ratio[j]) if informative[j] and np.isfinite(ratio[j]) else None,
                          within_factor_2=bool(inside[j]) if informative[j] else None) for j, i in enumerate(use)],
               thresholds=dict(rank_consistent=RANK_CONSISTENT, rank_close=RANK_CLOSE, ratio_range=list(RATIO_RANGE), min_informative=MIN_INFORMATIVE,
                               min_informative_close=MIN_INFORMATIVE_CLOSE, share_consistent='3*m >= 2*n', share_close='5*m >= 4*n',
                               min_complete_families=MIN_COMPLETE_FAMILIES))
    return out


def reference_statistics(cells, values):
    """A fixed prediction (one value per cell, aligned with the cells) under the same statistics, on the cells used for
    the emulation: rho, n, m and the mean absolute error."""
    use, families = used_cells(cells)
    require(len(families) >= MIN_COMPLETE_FAMILIES and len(values) == len(cells), 'Not evaluable, or the reference is not aligned with the cells')
    ref = np.array([values[i] for i in use], dtype=np.float64)
    require(np.isfinite(ref).all(), 'Undefined reference value')
    meas = np.array([cells[i]['measured'] for i in use], dtype=np.float64)
    lo, hi = (np.array([cells[i]['interval'][j] for i in use], dtype=np.float64) for j in (0, 1))
    informative, _, inside = _counts(ref, meas, lo, hi)
    return dict(rho=spearman(ref, meas), informative_cells=int(informative.sum()), within_factor_2=int(inside.sum()),
                mean_absolute_error=float(np.abs(ref - meas).mean()))


def _stratum_mean(values, strata):
    """Every cell replaced by the mean of the cells of its stratum (last axis: cells)."""
    out = np.empty_like(values, dtype=np.float64)
    for k in sorted(set(strata)):
        js = [j for j, s in enumerate(strata) if s == k]
        out[..., js] = values[..., js].mean(axis=-1, keepdims=True)
    return out


def beyond_references(cells, measured_draws, predicted_draws, references):
    """Comparison with the reference predictions (comparison.beyond_references). references: name -> fixed values aligned
    with the cells (R1, R2, R3). R4, the stratum mean of the emulated values over the complete families, is computed
    here, per draw from the emulated values of the draw. D_X = MAE(X) - MAE(emulation); a claim needs D_X > 0, an
    interval above 0 and at least half of the draws used."""
    use, families = used_cells(cells)
    require(len(families) >= MIN_COMPLETE_FAMILIES, 'Not evaluable')
    require('R4' not in references, 'R4 is computed from the emulated values')
    meas, pred = (np.array([cells[i][k] for i in use], dtype=np.float64) for k in ('measured', 'predicted'))
    strata = [str(cells[i]['stratum']) for i in use]
    dm, dp = _draws(measured_draws, cells, use), _draws(predicted_draws, cells, use)
    require(dm.shape == dp.shape, 'Measured and emulated draws differ in shape')
    ok = np.isfinite(dm).all(axis=1) & np.isfinite(dp).all(axis=1)
    total, used = int(len(ok)), int(ok.sum())
    dm, dp = dm[ok], dp[ok]
    mae = lambda a, b: np.abs(a - b).mean(axis=-1)
    e_point, e_draws = float(mae(pred, meas)), mae(dp, dm)

    def summary(ref_point, ref_draws):
        point = float(mae(ref_point, meas)) - e_point
        if used:
            lo, hi = (float(v) for v in np.quantile(mae(ref_draws, dm) - e_draws, QUANTILES))
        else:
            lo = hi = None
        return dict(mae_reference=float(mae(ref_point, meas)), mae_emulation=e_point, difference=point, interval=None if lo is None else [lo, hi],
                    claim=bool(lo is not None and point > 0 and lo > 0 and 2 * used >= total))

    out = {}
    for name, values in references.items():
        require(len(values) == len(cells), 'Reference not aligned with the cells: ' + name)
        ref = np.array([values[i] for i in use], dtype=np.float64)
        require(np.isfinite(ref).all(), 'Undefined reference value: ' + name)
        out[name] = summary(ref, ref[None, :])
    out['R4'] = summary(_stratum_mean(pred, strata), _stratum_mean(dp, strata))
    return dict(differences=out, draws=total, draws_used=used, quantiles=list(QUANTILES),
                closer_than_the_references=bool(all(out[k]['claim'] for k in FIXED_REFERENCES)) if all(k in out for k in FIXED_REFERENCES) else None,
                family_specific_information=out['R4']['claim'])


def paired_rho(cells, measured_draws, predicted_draws):
    """Descriptive: per draw, the Spearman correlation between the emulated and the measured cell values recomputed from
    the drawn worlds; median and the 2.5% and 97.5% quantiles over the draws in which it is defined."""
    use, families = used_cells(cells)
    require(len(families) >= MIN_COMPLETE_FAMILIES, 'Not evaluable')
    dm, dp = _draws(measured_draws, cells, use), _draws(predicted_draws, cells, use)
    ok = np.isfinite(dm).all(axis=1) & np.isfinite(dp).all(axis=1)
    rho = _row_correlations(_rank_rows(dp[ok]), _rank_rows(dm[ok])) if ok.any() else np.array([])
    rho = rho[np.isfinite(rho)]
    if not len(rho):
        return dict(draws=int(len(ok)), draws_used=0, median=None, interval=None)
    return dict(draws=int(len(ok)), draws_used=int(len(rho)), median=float(np.median(rho)), interval=[float(v) for v in np.quantile(rho, QUANTILES)])


def family_assignments(cells):
    """Descriptive: the mean absolute error when the emulated family profiles (four strata each) are assigned to the
    measured families in every possible way; rank 1 means that the true assignment has the smallest error."""
    use, families = used_cells(cells)
    require(len(families) >= MIN_COMPLETE_FAMILIES, 'Not evaluable')
    labels = sorted({str(cells[i]['stratum']) for i in use})
    at = {(cells[i]['family'], str(cells[i]['stratum'])): i for i in use}
    M = np.array([[cells[at[f, k]]['measured'] for k in labels] for f in families], dtype=np.float64)
    P = np.array([[cells[at[f, k]]['predicted'] for k in labels] for f in families], dtype=np.float64)
    errors = [float(np.abs(P[list(perm)] - M).mean()) for perm in itertools.permutations(range(len(families)))]
    return dict(assignments=len(errors), true_assignment=errors[0], rank_of_true_assignment=1 + sum(e < errors[0] for e in errors),
                smallest=min(errors), median=float(np.median(errors)), largest=max(errors))
