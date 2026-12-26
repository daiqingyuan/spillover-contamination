"""Paired resampling of means and percentile intervals.

Both models of a comparison are scored on the same items, so their means are resampled with the same
draws: each draw picks units (items, or clusters such as minimal pairs) with replacement, and the
mean of every model is taken over the same picked units. The difference of the two resampled means
then varies only with the items, as in a paired comparison.
"""
from __future__ import annotations

import numpy as np

ALPHA = 0.05
BLOCK = 1000


def percentile_interval(draws, alpha: float = ALPHA) -> tuple:
    """Equal-tailed percentile interval of a vector of draws, with linear interpolation (numpy.percentile)."""
    arr = np.asarray(draws, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("draws must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("draws contain non-finite values")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")
    lo, hi = np.percentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _as_matrix(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("values must be a non-empty array of shape (n_items,) or (n_items, k)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values contain non-finite scores")
    return arr


def unit_totals(values, units=None):
    """Sum of the scores and number of items of every unit, units in order of first appearance."""
    arr = _as_matrix(values)
    if units is None:
        return arr, np.ones(arr.shape[0])
    if len(units) != arr.shape[0]:
        raise ValueError("units must give one label per item")
    codes = {}
    idx = np.empty(len(units), dtype=np.int64)
    for i, u in enumerate(units):
        idx[i] = codes.setdefault(u, len(codes))
    sums = np.zeros((len(codes), arr.shape[1]))
    np.add.at(sums, idx, arr)
    counts = np.bincount(idx, minlength=len(codes)).astype(float)
    return sums, counts


def _counts(idx: np.ndarray, n_units: int) -> np.ndarray:
    m = idx.shape[0]
    off = idx + (np.arange(m)[:, None] * n_units)
    return np.bincount(off.ravel(), minlength=m * n_units).reshape(m, n_units).astype(float)


def resample_sums(unit_sums, *, draws: int = 10000, seed=None, rng=None, index=None, block: int = BLOCK):
    """Sums over resampled units of the columns of `unit_sums` (n_units, k), one set of draws for all columns.

    `index`, an integer array (draws, n_units) of picked unit positions, replaces the generator; otherwise
    `rng` (a numpy Generator) or a new generator seeded with `seed` picks them, `block` draws at a time.
    Returns an array (draws, k)."""
    sums = _as_matrix(unit_sums)
    n = sums.shape[0]
    if index is not None:
        index = np.asarray(index)
        if index.ndim != 2 or index.shape[1] != n:
            raise ValueError("index must have shape (draws, n_units)")
        if index.size and (index.min() < 0 or index.max() >= n):
            raise ValueError("index holds positions outside the units")
        draws = index.shape[0]
    else:
        if draws < 1:
            raise ValueError("draws must be at least 1")
        if rng is None:
            rng = np.random.default_rng(seed)
    out = np.empty((draws, sums.shape[1]))
    for start in range(0, draws, block):
        stop = min(draws, start + block)
        idx = index[start:stop] if index is not None else rng.integers(0, n, size=(stop - start, n))
        out[start:stop] = _counts(idx, n) @ sums
    return out


def resample_means(values, *, units=None, draws: int = 10000, seed=None, rng=None, index=None,
                   block: int = BLOCK):
    """Means of the columns of `values` (n_items,) or (n_items, k) over resampled units, paired across columns.

    With `units`, whole units are picked with replacement and each mean is taken over all items of the
    picked units. Returns an array (draws, k)."""
    sums, counts = unit_totals(values, units)
    n = sums.shape[0]
    if index is not None:
        index = np.asarray(index)
        draws = index.shape[0]
    elif rng is None:
        rng = np.random.default_rng(seed)
    both = np.hstack([sums, counts[:, None]])
    totals = resample_sums(both, draws=draws, rng=rng, index=index, block=block)
    return totals[:, :-1] / totals[:, -1:]
