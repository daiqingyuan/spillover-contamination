import unittest

import numpy as np

import _path  # noqa: F401
from spillcheck.calibration import Calibration, margins_from_spillovers
from spillcheck.compare import compare
from spillcheck.rules import Knowledge


def synthetic(n=400, pa=0.7, pb=0.5, seed=8):
    rng = np.random.default_rng(seed)
    items = [f"i{k}" for k in range(n)]
    return {"a": {i: 100.0 * (rng.random() < pa) for i in items}, "b": {i: 100.0 * (rng.random() < pb) for i in items}}


CAL = Calibration("toy", "toy table", "accuracy points", {"t": margins_from_spillovers("t", {"c1": 2.0, "c2": -1.0})})


class Deletion(unittest.TestCase):
    def test_exposed_and_relatives_deleted(self):
        s = synthetic()
        exposure = {"a": {f"i{k}" for k in range(50)}, "b": {f"i{k}" for k in range(40, 70)}}
        relatives = [(f"i{k}", f"i{k + 200}") for k in range(70)]
        r = compare(s, "a", "b", exposure=exposure, relatives=relatives, draws=500)
        self.assertEqual(r.deleted_as_exposed, 70)
        self.assertEqual(r.deleted_as_relatives, 70)
        self.assertEqual(r.retained, 260)
        self.assertEqual(r.exposure_records, {"a": True, "b": True})


class Tiers(unittest.TestCase):
    def setUp(self):
        self.s = synthetic()

    def test_tier1_only_by_default(self):
        r = compare(self.s, "a", "b", task="t", calibration=CAL, draws=500)
        self.assertIsNone(r.margin)
        self.assertIsNone(r.decision)
        self.assertGreater(r.tolerance, 0)
        self.assertIn("Tier 1", r.reason)

    def test_unknown_margin(self):
        r = compare(self.s, "a", "b", task="t", calibration=CAL, knowledge=Knowledge(True, "records"), draws=500)
        self.assertEqual((r.margin_kind, r.margin), ("B_unknown", 3.0))
        self.assertEqual(r.decision, "a ahead" if r.tolerance > 3.0 else "unresolved at margin 3")

    def test_one_clean(self):
        r = compare(self.s, "a", "b", task="t", calibration=CAL, knowledge=Knowledge(True, "records", {"b"}), draws=500)
        self.assertEqual((r.margin_kind, r.margin), ("B_t", 2.0))

    def test_both_clean(self):
        r = compare(self.s, "a", "b", knowledge=Knowledge(False, "", {"a", "b"}), draws=500)
        self.assertEqual(r.margin, 0.0)
        self.assertEqual(r.decision, "a ahead")

    def test_both_clean_establishes_retained(self):
        r = compare(self.s, "a", "b", knowledge=Knowledge(False, "", {"a", "b"}), draws=500)
        self.assertTrue(r.retained_unexposed)
        self.assertTrue(r.tier2_applies)

    def test_tie_at_the_margin_stays_unresolved(self):
        first = compare(self.s, "a", "b", knowledge=Knowledge(True, "records"), draws=500, seed=5)
        cal = Calibration("tie", "margin equal to the tolerance", "accuracy points",
                          {"t": margins_from_spillovers("t", {"c1": first.tolerance, "c2": 0.0})})
        r = compare(self.s, "a", "b", task="t", calibration=cal, knowledge=Knowledge(True, "records"), draws=500, seed=5)
        self.assertEqual(r.margin, r.tolerance)
        self.assertTrue(r.decision.startswith("unresolved"))
        self.assertTrue(any("equals the margin" in n for n in r.notes))

    def test_symmetric_and_independent_of_row_order(self):
        s = synthetic()
        b_reversed = dict(reversed(list(s["b"].items())))
        r1 = compare(s, "a", "b", draws=400, seed=2)
        r2 = compare({"a": s["a"], "b": b_reversed}, "b", "a", draws=400, seed=2)
        self.assertAlmostEqual(r1.gap, -r2.gap, places=12)
        self.assertAlmostEqual(r1.interval[0], -r2.interval[1], places=12)
        self.assertAlmostEqual(r1.interval[1], -r2.interval[0], places=12)
        self.assertEqual(r1.tolerance, r2.tolerance)

    def test_lower_is_better(self):
        k = Knowledge(True, "records")
        hi = compare(self.s, "a", "b", task="t", calibration=CAL, knowledge=k, draws=500)
        lo = compare(self.s, "a", "b", task="t", calibration=CAL, knowledge=k, draws=500, higher_is_better=False)
        self.assertEqual(hi.decision, "a ahead")
        self.assertEqual(lo.decision, "b ahead")
        self.assertEqual((hi.gap, hi.interval), (lo.gap, lo.interval))
        self.assertIn("lower scores are better", lo.to_text())

    def test_clean_model_with_exposure_outside_scored_items(self):
        with self.assertRaises(ValueError):
            compare(self.s, "a", "b", exposure={"b": {"not-scored-item"}}, knowledge=Knowledge(True, "records", {"b"}),
                    draws=200)

    def test_zero_width_with_constant_difference(self):
        s = {"a": {f"q{i}": 60.0 + (i % 3) for i in range(50)}, "b": {f"q{i}": 50.0 + (i % 3) for i in range(50)}}
        r = compare(s, "a", "b", draws=200)
        self.assertEqual(r.interval, (10.0, 10.0))
        self.assertEqual(r.tolerance, 10.0)
        self.assertTrue(any("zero width" in n and "constant" in n for n in r.notes))

    def test_zero_width_up_to_rounding(self):
        s = {"a": {f"q{i}": 0.37 * i + 0.3 for i in range(60)}, "b": {f"q{i}": 0.37 * i for i in range(60)}}
        r = compare(s, "a", "b", draws=300)
        self.assertLess(r.interval[1] - r.interval[0], 1e-9)
        self.assertTrue(any("zero width" in n for n in r.notes))
        s["b"]["q0"] = 0.25
        self.assertFalse(any("zero width" in n for n in compare(s, "a", "b", draws=300).notes))

    def test_one_clean_name_as_a_string(self):
        self.assertEqual(Knowledge(True, "records", "b").clean, frozenset({"b"}))
        self.assertEqual(Knowledge(True, "records", None).clean, frozenset())
        with self.assertRaisesRegex(ValueError, r"lists 1 item$"):
            compare(self.s, "a", "b", exposure={"b": {"i3"}}, knowledge=Knowledge(True, "records", "b"), draws=100)

    def test_non_finite_scores_rejected(self):
        s = {"a": {"q1": float("nan"), "q2": 1.0}, "b": {"q1": 0.0, "q2": 1.0}}
        with self.assertRaises(ValueError):
            compare(s, "a", "b", draws=100)

    def test_no_table_reason(self):
        r = compare(self.s, "a", "b", task="t", knowledge=Knowledge(True, "records"), draws=300)
        self.assertIn("no calibration table was given", r.reason)

    def test_task_without_calibration(self):
        r = compare(self.s, "a", "b", task="other", calibration=CAL, knowledge=Knowledge(True, "records"), draws=500)
        self.assertIsNone(r.margin)
        self.assertIn("no calibrated range", r.reason)

    def test_deterministic(self):
        r1 = compare(self.s, "a", "b", draws=800, seed=3)
        r2 = compare(self.s, "a", "b", draws=800, seed=3)
        self.assertEqual(r1.interval, r2.interval)

    def test_identical_models(self):
        s = {"a": self.s["a"], "b": dict(self.s["a"])}
        r = compare(s, "a", "b", draws=200, knowledge=Knowledge(True, "records"), task="t", calibration=CAL)
        self.assertEqual((r.gap, r.interval, r.tolerance), (0.0, (0.0, 0.0), 0.0))
        self.assertTrue(r.decision.startswith("unresolved"))
        self.assertTrue(r.notes)


class Errors(unittest.TestCase):
    def test_errors(self):
        s = synthetic(n=20)
        with self.assertRaises(ValueError):
            compare(s, "a", "a")
        with self.assertRaises(ValueError):
            compare(s, "a", "c")
        with self.assertRaises(ValueError):
            compare(s, "a", "b", exposure={"a": set(s["a"])})
        with self.assertRaises(ValueError):
            compare(s, "a", "b", units={"i0": "u0"})
        with self.assertRaises(ValueError):   # a clean model cannot have exposed items
            compare(s, "a", "b", exposure={"b": {"i1"}}, knowledge=Knowledge(True, "records", {"b"}))

    def test_report_text(self):
        r = compare(synthetic(n=60), "a", "b", draws=200)
        text = r.to_text()
        self.assertIn("Tier 1", text)
        self.assertIn("B_crit", text)
        self.assertEqual(r.to_dict()["tier2_applies"], False)


if __name__ == "__main__":
    unittest.main()
