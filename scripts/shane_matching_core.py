"""Outcome-free exact bipartite matching helpers, using only the standard library.

The objective is lexicographic: maximize pair count, minimize summed edge cost,
then choose a reproducible lexicographic tie. Counts include every distinct
maximum-cardinality assignment, not just assignments selected by greedy order.
"""
from functools import lru_cache
import math


def exact_matching(left_ids, right_ids, costs):
    left, right = tuple(sorted(left_ids)), tuple(sorted(right_ids))
    if len(set(left)) != len(left) or len(set(right)) != len(right):
        raise ValueError('Duplicate vertices')
    if set(left) & set(right):
        raise ValueError('Sides must have distinct page IDs')
    if len(right) > 20:
        raise ValueError('Subset DP is intended for small diagnostic graphs')
    for (a, b), cost in costs.items():
        if a not in left or b not in right or not math.isfinite(cost) or cost < 0:
            raise ValueError('Invalid edge')
    adjacency = {a: [(j, b, costs[a, b]) for j, b in enumerate(right)
                      if (a, b) in costs] for a in left}

    @lru_cache(None)
    def solve(i, mask):
        if i == len(left):
            return 0, 0.0, (), 1, 1
        candidates = [solve(i + 1, mask)]
        a = left[i]
        for j, b, cost in adjacency[a]:
            if mask & (1 << j):
                continue
            n, subcost, pairs, nmax, nopt = solve(i + 1, mask | (1 << j))
            candidates.append((n + 1, subcost + cost, ((a, b),) + pairs, nmax, nopt))
        maxn = max(c[0] for c in candidates)
        cardinality_best = [c for c in candidates if c[0] == maxn]
        mincost = min(c[1] for c in cardinality_best)
        # 1e-12 absolute tolerance handles floating summation, not design calipers.
        optimal = [c for c in cardinality_best if abs(c[1] - mincost) <= 1e-12]
        chosen = min(optimal, key=lambda c: c[2])
        return (maxn, chosen[1], chosen[2], sum(c[3] for c in cardinality_best),
                sum(c[4] for c in optimal))

    n, cost, pairs, nmax, nopt = solve(0, 0)
    return dict(pair_count=n, total_distance=cost, pairs=[list(p) for p in pairs],
                maximum_cardinality_assignment_count=nmax,
                minimum_cost_assignment_count=nopt, algorithm='exact_subset_dynamic_programming')


def positive_ratio(a, b):
    if not math.isfinite(a) or not math.isfinite(b) or a < 0 or b < 0:
        raise ValueError('Nonnegative finite inputs required')
    if a == b == 0:
        return 1.0
    return max(a, b) / min(a, b) if min(a, b) > 0 else math.inf


def edge_metrics(a, b):
    return dict(mean_ratio=positive_ratio(a['mean_observed'], b['mean_observed']),
                cv_ratio=positive_ratio(a['cv_observed'], b['cv_observed']),
                lag7_difference=abs(a['lag7_correlation_pairwise'] - b['lag7_correlation_pairwise']),
                age_difference_years=abs(a['visible_history_age_years_at_start'] - b['visible_history_age_years_at_start']))


def distance(metrics, scales):
    return (sum([
        (math.log(metrics['mean_ratio']) / math.log(scales['mean_ratio'])) ** 2,
        (math.log(metrics['cv_ratio']) / math.log(scales['cv_ratio'])) ** 2,
        (metrics['lag7_difference'] / scales['lag7_difference']) ** 2,
        (metrics['age_difference_years'] / scales['age_difference_years']) ** 2,
    ]) / 4)


def caliper_failures(metrics, limits):
    # Calipers are inclusive; no numerical slack or hidden imputation.
    return [key for key, value in metrics.items() if value > limits[key]]
