"""Independent exhaustive checks for the small-graph matching implementation."""
import itertools
import math
import random
import unittest
from shane_matching_core import exact_matching, edge_metrics, caliper_failures, distance


def brute_force(left, right, costs):
    solutions = []
    for assignment in itertools.product([None] + right, repeat=len(left)):
        used = [x for x in assignment if x is not None]
        if len(set(used)) != len(used):
            continue
        pairs = tuple((a, b) for a, b in zip(left, assignment) if b is not None)
        if any(p not in costs for p in pairs):
            continue
        solutions.append((len(pairs), sum(costs[p] for p in pairs), pairs))
    n = max(s[0] for s in solutions)
    biggest = [s for s in solutions if s[0] == n]
    cost = min(s[1] for s in biggest)
    optimal = [s for s in biggest if abs(s[1] - cost) <= 1e-12]
    return n, cost, min(s[2] for s in optimal), len(biggest), len(optimal)


class MatchingTests(unittest.TestCase):
    def test_cardinality_precedes_distance(self):
        r = exact_matching([1, 2], [3, 4], {(1, 3): 0., (1, 4): 4., (2, 3): 4.})
        self.assertEqual(r['pairs'], [[1, 4], [2, 3]])
        self.assertEqual(r['pair_count'], 2)

    def test_exhaustive_small_graphs(self):
        rng = random.Random(20261104)
        for _ in range(80):
            left, right = [1, 2, 3, 4], [5, 6, 7]
            costs = {(a, b): rng.randint(0, 6) / 2 for a in left for b in right if rng.random() < .6}
            expected = brute_force(left, right, costs)
            got = exact_matching(left, right, costs)
            self.assertEqual((got['pair_count'], got['total_distance'], tuple(map(tuple, got['pairs'])),
                              got['maximum_cardinality_assignment_count'], got['minimum_cost_assignment_count']), expected)

    def test_inclusive_calipers_and_cv_zero(self):
        a = dict(mean_observed=4., cv_observed=0., lag7_correlation_pairwise=.1,
                 visible_history_age_years_at_start=10.)
        b = dict(mean_observed=8., cv_observed=0., lag7_correlation_pairwise=.1,
                 visible_history_age_years_at_start=15.)
        limits = dict(mean_ratio=2., cv_ratio=2., lag7_difference=.2, age_difference_years=5.)
        self.assertEqual(caliper_failures(edge_metrics(a, b), limits), [])
        b['cv_observed'] = .1
        self.assertEqual(caliper_failures(edge_metrics(a, b), limits), ['cv_ratio'])

    def test_duplicates_and_infinite_cost_rejected(self):
        with self.assertRaises(ValueError):
            exact_matching([1, 1], [2], {})
        with self.assertRaises(ValueError):
            exact_matching([1], [2], {(1, 2): math.inf})

    def test_squared_fixed_distance(self):
        limits = dict(mean_ratio=2., cv_ratio=2., lag7_difference=.2, age_difference_years=5.)
        self.assertEqual(distance(limits, limits), 1.)
        equal = dict(mean_ratio=1., cv_ratio=1., lag7_difference=0., age_difference_years=0.)
        self.assertEqual(distance(equal, limits), 0.)
        equal['mean_ratio'] = 4.
        self.assertEqual(distance(equal, limits), 1.)


if __name__ == '__main__':
    unittest.main()
