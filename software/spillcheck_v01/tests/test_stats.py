import unittest

import numpy as np

import _path  # noqa: F401
from spillcheck.stats import percentile_interval, resample_means, resample_sums


class Interval(unittest.TestCase):
    def test_matches_numpy(self):
        x = np.random.default_rng(3).normal(size=1001)
        lo, hi = percentile_interval(x)
        self.assertEqual((lo, hi), tuple(float(v) for v in np.percentile(x, [2.5, 97.5])))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            percentile_interval([])
        with self.assertRaises(ValueError):
            percentile_interval([1.0, float("nan")])


class Resampling(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.v = (rng.random((300, 2)) < np.array([0.6, 0.5])).astype(float) * 100

    def test_seeded_and_paired(self):
        a = resample_means(self.v, draws=500, seed=7)
        b = resample_means(self.v, draws=500, seed=7)
        self.assertTrue(np.array_equal(a, b))
        same = resample_means(np.column_stack([self.v[:, 0], self.v[:, 0]]), draws=200, seed=1)
        self.assertTrue(np.array_equal(same[:, 0], same[:, 1]))

    def test_index_gives_the_sums(self):
        idx = np.random.default_rng(5).integers(0, 300, size=(50, 300))
        sums = resample_sums(self.v, index=idx)
        manual = np.stack([self.v[row].sum(axis=0) for row in idx])
        self.assertTrue(np.array_equal(sums, manual))
        means = resample_means(self.v, index=idx)
        self.assertTrue(np.allclose(means, manual / 300))

    def test_units(self):
        idx = np.random.default_rng(6).integers(0, 300, size=(40, 300))
        a = resample_means(self.v, index=idx)
        b = resample_means(self.v, units=[f"u{i}" for i in range(300)], index=idx)
        self.assertTrue(np.allclose(a, b))
        pairs = [f"p{i // 2}" for i in range(300)]
        c = resample_means(self.v, units=pairs, draws=100, seed=2)
        self.assertEqual(c.shape, (100, 2))

    def test_bad_index(self):
        with self.assertRaises(ValueError):
            resample_sums(self.v, index=np.zeros((5, 10), dtype=int))
        with self.assertRaises(ValueError):
            resample_sums(self.v, index=np.full((5, 300), 300))


if __name__ == "__main__":
    unittest.main()
