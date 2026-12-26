import json
import os
import random
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from spillcheck.calibration import calibration_from_csv, load_calibration, margins_from_spillovers


class FromSpillovers(unittest.TestCase):
    def test_positive(self):
        m = margins_from_spillovers("t", {"a": 2.0, "b": 5.0})
        self.assertEqual((m.lower, m.upper, m.B_t, m.B_unknown), (0.0, 5.0, 5.0, 5.0))

    def test_mixed(self):
        m = margins_from_spillovers("t", {"a": -3.0, "b": 1.0})
        self.assertEqual((m.lower, m.upper, m.B_t, m.B_unknown), (-3.0, 1.0, 3.0, 4.0))

    def test_negative(self):
        m = margins_from_spillovers("t", {"a": -3.0, "b": -1.0})
        self.assertEqual((m.lower, m.upper, m.B_t, m.B_unknown), (-3.0, 0.0, 3.0, 3.0))

    def test_bounds(self):
        rnd = random.Random(2)
        for _ in range(2000):
            m = margins_from_spillovers("t", {str(i): rnd.uniform(-9, 9) for i in range(rnd.randint(1, 7))})
            self.assertLessEqual(m.B_t, m.B_unknown + 1e-12)
            self.assertLessEqual(m.B_unknown, 2 * m.B_t + 1e-12)

    def test_empty(self):
        with self.assertRaises(ValueError):
            margins_from_spillovers("t", {})


class BuiltIn(unittest.TestCase):
    def test_hubble(self):
        cal = load_calibration("hubble-v1")
        self.assertEqual(len(cal.tasks), 6)
        popqa = cal.get("popqa")
        self.assertAlmostEqual(popqa.B_unknown, 11.225, places=9)
        self.assertAlmostEqual(popqa.B_t, 11.225, places=9)
        mmlu = cal.get("mmlu_hubble")
        self.assertAlmostEqual(mmlu.B_unknown, 7.45, places=9)
        self.assertAlmostEqual(mmlu.B_t, 5.675, places=9)
        self.assertIsNone(cal.get("unknown task"))

    def test_env_passed(self):
        cal = load_calibration("hubble-v1-env-passed")
        self.assertTrue(all("8B/100B" not in t.spillovers for t in cal.tasks.values()))

    def test_non_finite_spillovers_rejected(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                margins_from_spillovers("t", {"a": bad, "b": 1.0})
        with self.assertRaises(ValueError):
            margins_from_spillovers("t", {"a": float("nan"), "b": float("nan")})
        d = tempfile.mkdtemp()
        path = os.path.join(d, "spill.csv")
        with open(path, "w") as fh:
            fh.write("task,configuration,spillover\nt,c1,nan\nt,c2,1.0\n")
        with self.assertRaises(ValueError):
            calibration_from_csv(path)
        with open(path, "w") as fh:
            fh.write("task,configuration,spillover\nt,c1,abc\n")
        with self.assertRaises(ValueError):
            calibration_from_csv(path)

    def test_non_numbers_rejected(self):
        for bad in (None, True, "1.5", [1.0], {"x": 1.0}):
            with self.assertRaises(ValueError):
                margins_from_spillovers("t", {"a": bad, "b": 1.0})
        for bad in (None, [1.0, 2.0], "1.5", 3.0):
            with self.assertRaises(ValueError):
                margins_from_spillovers("t", bad)

    def test_malformed_tables(self):
        good = load_calibration("hubble-v1").to_dict()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"

            def bad(d):
                p.write_text(json.dumps(d))
                with self.assertRaises(ValueError):
                    load_calibration(p)

            bad([good])
            for key in ("name", "tasks"):
                bad({k: v for k, v in good.items() if k != key})
            d = json.loads(json.dumps(good)); d["tasks"]["popqa_hubble"].pop("spillovers"); bad(d)
            d = json.loads(json.dumps(good)); d["tasks"]["popqa_hubble"]["spillovers"] = None; bad(d)
            d = json.loads(json.dumps(good)); d["tasks"]["popqa_hubble"]["spillovers"]["1B/100B"] = None; bad(d)
            d = json.loads(json.dumps(good)); d["tasks"]["popqa_hubble"]["spillovers"]["1B/100B"] = "1.5"; bad(d)
            d = json.loads(json.dumps(good)); d["tasks"]["popqa_hubble"]["spillovers"]["1B/100B"] = True; bad(d)
            for key in ("lower", "upper", "B_t", "B_unknown"):
                d = json.loads(json.dumps(good)); d["tasks"]["popqa_hubble"][key] = float("nan"); bad(d)
            d = json.loads(json.dumps(good)); d["tasks"] = ["popqa_hubble"]; bad(d)
            d = json.loads(json.dumps(good)); d["aliases"] = {"popqa": ["popqa_hubble"]}; bad(d)
            p.write_text("{not json")
            with self.assertRaises(ValueError):
                load_calibration(p)
            p.write_text(json.dumps(good))
            self.assertAlmostEqual(load_calibration(p).get("popqa").B_unknown, 11.225, places=9)

    def test_tampered_table(self):
        d = load_calibration("hubble-v1").to_dict()
        d["tasks"]["popqa_hubble"]["B_unknown"] = 1.0
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"
            p.write_text(json.dumps(d))
            with self.assertRaises(ValueError):
                load_calibration(p)


class FromCsv(unittest.TestCase):
    def test_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "spill.csv"
            p.write_text("task,configuration,spillover\nx,c1,-1\nx,c2,2.5\ny,c1,0.5\n")
            cal = calibration_from_csv(p, name="mine")
            self.assertEqual(cal.get("x").B_unknown, 3.5)
            self.assertEqual(cal.get("y").B_t, 0.5)
            p.write_text("task,configuration,spillover\nx,c1,-1\nx,c1,2\n")
            with self.assertRaises(ValueError):
                calibration_from_csv(p)
            for text in ("task,configuration,spillover\nx,c1\n", "task,configuration,spillover\nx,c1,1,5\n",
                         "task,configuration,spillover\n", "task,configuration,spillover\n,c1,1\n"):
                p.write_text(text)
                with self.assertRaises(ValueError):
                    calibration_from_csv(p)


if __name__ == "__main__":
    unittest.main()
