import random
import unittest

import _path  # noqa: F401
from spillcheck.calibration import margins_from_spillovers
from spillcheck.rules import Knowledge, choose_margin, declaration, ties, tolerance


class Tolerance(unittest.TestCase):
    def test_values(self):
        self.assertEqual(tolerance(1.0, 2.0), 1.0)
        self.assertEqual(tolerance(-2.0, -1.0), 1.0)
        self.assertEqual(tolerance(-1.0, 2.0), 0.0)
        self.assertEqual(tolerance(0.0, 3.0), 0.0)
        self.assertEqual(tolerance(-8.25, -6.25), 6.25)

    def test_reversed_interval(self):
        with self.assertRaises(ValueError):
            tolerance(2.0, 1.0)


class Declaration(unittest.TestCase):
    def test_ties_stay_unresolved(self):
        self.assertEqual(declaration(3.0, 4.0, 3.0), 0)
        self.assertEqual(declaration(-4.0, -3.0, 3.0), 0)
        self.assertEqual(declaration(0.0, 1.0, 0.0), 0)

    def test_declares_beyond_margin(self):
        self.assertEqual(declaration(3.0000001, 4.0, 3.0), 1)
        self.assertEqual(declaration(-4.0, -3.0000001, 3.0), -1)
        self.assertEqual(declaration(0.1, 1.0, 0.0), 1)

    def test_declares_exactly_when_tolerance_exceeds_margin(self):
        rnd = random.Random(1)
        for _ in range(5000):
            a, b = sorted(rnd.uniform(-10, 10) for _ in range(2))
            m = rnd.choice([0.0, rnd.uniform(0, 8), round(rnd.uniform(0, 8), 1)])
            self.assertEqual(declaration(a, b, m) != 0, tolerance(a, b) > m)

    def test_float_ties_stay_unresolved(self):
        b = 5.849999999999994                 # the PIQA margin B_unknown as the frozen record stores it
        self.assertLess(b, 5.85)
        self.assertEqual(declaration(5.85, 6.85, b), 0)
        self.assertEqual(declaration(-6.85, -5.85, b), 0)
        self.assertEqual(declaration(5.85 + 1e-6, 6.85, b), 1)
        self.assertTrue(ties(5.85, b))

    def test_negative_margin(self):
        with self.assertRaises(ValueError):
            declaration(1.0, 2.0, -0.5)


class Finiteness(unittest.TestCase):
    BAD = (float("nan"), float("inf"), -float("inf"), None, "1.5", True)

    def test_tolerance(self):
        for bad in self.BAD:
            with self.assertRaises(ValueError):
                tolerance(bad, 1.0)
            with self.assertRaises(ValueError):
                tolerance(-1.0, bad)

    def test_declaration(self):
        for bad in self.BAD:
            with self.assertRaises(ValueError):
                declaration(bad, 3.0, 1.0)
            with self.assertRaises(ValueError):
                declaration(2.0, bad, 1.0)
            with self.assertRaises(ValueError):
                declaration(2.0, 3.0, bad)

    def test_ties(self):
        for bad in self.BAD:
            with self.assertRaises(ValueError):
                ties(bad, 1.0)
            with self.assertRaises(ValueError):
                ties(1.0, bad)

    def test_numpy_and_integers_accepted(self):
        import numpy as np
        self.assertEqual(tolerance(np.float64(1.5), np.float32(2.0)), 1.5)
        self.assertEqual(declaration(np.int64(2), 3, np.float64(1.0)), 1)
        self.assertTrue(ties(np.float64(3.0), 3))

    def test_judge_and_outcome(self):
        from spillcheck.evaluate import judge, outcome
        good = {"gap": {"estimate": 2.0, "interval": [1.0, 3.0]}, "clean_gap": {"estimate": 1.0},
                "bias": {"interval": [-1.0, 2.0]}, "clean_clear": True}
        self.assertEqual(judge([good], lambda it: 0.5)["declared"], 1)
        self.assertEqual(outcome(good, 0.5), "clean_direction")
        for path in (("gap", "estimate"), ("clean_gap", "estimate")):
            bad = {k: dict(v) if isinstance(v, dict) else v for k, v in good.items()}
            bad[path[0]][path[1]] = float("nan")
            with self.assertRaises(ValueError):
                judge([bad], lambda it: 0.5)
            with self.assertRaises(ValueError):
                outcome(bad, 0.5)
        bad = {k: dict(v) if isinstance(v, dict) else v for k, v in good.items()}
        bad["bias"]["interval"] = [float("nan"), 2.0]
        with self.assertRaises(ValueError):
            judge([bad], lambda it: 0.5)
        with self.assertRaises(ValueError):
            judge([good], lambda it: float("nan"))


class Margins(unittest.TestCase):
    def setUp(self):
        self.tm = margins_from_spillovers("t", {"c1": -1.0, "c2": 4.0})     # range [-1, 4]

    def test_both_clean(self):
        c = choose_margin(Knowledge(False, "", {"a", "b"}), "a", "b", self.tm)
        self.assertEqual((c.margin, c.kind), (0.0, "zero"))

    def test_retained_not_established(self):
        c = choose_margin(Knowledge(False, "", {"b"}), "a", "b", self.tm)
        self.assertIsNone(c.margin)
        self.assertEqual(c.kind, "none")

    def test_no_calibration(self):
        c = choose_margin(Knowledge(True, "records"), "a", "b", None)
        self.assertIsNone(c.margin)

    def test_one_clean(self):
        c = choose_margin(Knowledge(True, "records", {"b"}), "a", "b", self.tm, "tab")
        self.assertEqual((c.margin, c.kind, c.source), (4.0, "B_t", "tab"))

    def test_order_of_algorithm_1(self):
        # retained items not established: Tier 1 only, whatever else is known
        for clean in (set(), {"a"}, {"b"}):
            self.assertIsNone(choose_margin(Knowledge(False, "", clean), "a", "b", self.tm).margin)
        # two clean models establish the retained items and need no calibration
        self.assertEqual(choose_margin(Knowledge(False, "", {"a", "b"}), "a", "b", None).margin, 0.0)
        # one clean model needs a calibrated range
        self.assertIsNone(choose_margin(Knowledge(True, "records", {"a"}), "a", "b", None).margin)

    def test_neither_clean(self):
        c = choose_margin(Knowledge(True, "records"), "a", "b", self.tm)
        self.assertEqual((c.margin, c.kind), (5.0, "B_unknown"))


if __name__ == "__main__":
    unittest.main()
