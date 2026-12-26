import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from spillcheck.cli import main


def run(args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        code = main(args)
    return code, out.getvalue()


class Cli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        rng = np.random.default_rng(9)
        lines = ["model,item,score"]
        for m, p in (("a", 0.75), ("b", 0.45)):
            lines += [f"{m},q{k},{100 if rng.random() < p else 0}" for k in range(300)]
        (d / "scores.csv").write_text("\n".join(lines) + "\n")
        exp = ["model,item"] + [f"{m},q{k}" for m in ("a", "b") for k in range(100)]
        (d / "exposure.csv").write_text("\n".join(exp) + "\n")
        (d / "spill.csv").write_text("task,configuration,spillover\nt,c1,1.5\nt,c2,-0.5\n")
        self.d = d

    def tearDown(self):
        self.tmp.cleanup()

    def test_compare_json(self):
        code, out = run(["compare", "--scores", str(self.d / "scores.csv"), "--a", "a", "--b", "b", "--task", "t",
                         "--exposure", str(self.d / "exposure.csv"), "--records-complete",
                         "--calibration", str(self.d / "spill.csv"), "--draws", "500", "--json"])
        self.assertEqual(code, 0)
        r = json.loads(out)
        self.assertEqual(r["retained"], 200)
        self.assertEqual(r["margin_kind"], "B_unknown")
        self.assertEqual(r["margin"], 2.0)
        self.assertEqual(r["decision"], "a ahead")

    def test_tier1_text(self):
        code, out = run(["compare", "--scores", str(self.d / "scores.csv"), "--a", "a", "--b", "b", "--draws", "300"])
        self.assertEqual(code, 0)
        self.assertIn("Tier 2  not applied", out)

    def test_records_complete_needs_records(self):
        code, _ = run(["compare", "--scores", str(self.d / "scores.csv"), "--a", "a", "--b", "b", "--records-complete"])
        self.assertEqual(code, 2)

    def test_records_complete_with_a_clean_model(self):
        only_a = ["model,item"] + [f"a,q{k}" for k in range(100)]
        (self.d / "exposure_a.csv").write_text("\n".join(only_a) + "\n")
        base = ["compare", "--scores", str(self.d / "scores.csv"), "--a", "a", "--b", "b", "--task", "t",
                "--exposure", str(self.d / "exposure_a.csv"), "--records-complete",
                "--calibration", str(self.d / "spill.csv"), "--draws", "300", "--json"]
        code, _ = run(base)
        self.assertEqual(code, 2)                      # no record for b
        code, out = run(base + ["--clean", "b"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["margin_kind"], "B_t")
        (self.d / "exposure_empty_b.csv").write_text("\n".join(only_a + ["b,"]) + "\n")
        code, out = run([x if x != str(self.d / "exposure_a.csv") else str(self.d / "exposure_empty_b.csv")
                         for x in base])
        self.assertEqual(code, 0)                      # an empty row records that b saw nothing
        self.assertEqual(json.loads(out)["margin_kind"], "B_unknown")

    def test_retained_unexposed_by_stated_evidence(self):
        code, out = run(["compare", "--scores", str(self.d / "scores.csv"), "--a", "a", "--b", "b", "--task", "t",
                         "--exposure", str(self.d / "exposure.csv"), "--retained-unexposed", "corpus search",
                         "--calibration", str(self.d / "spill.csv"), "--draws", "300"])
        self.assertEqual(code, 0)
        self.assertIn("corpus search", out)
        self.assertIn("margin B_unknown = 2", out)

    def test_bad_input_gives_a_message(self):
        lines = ["model,item,score,unit", "a,q1,100,", "b,q1,0,u1"]
        (self.d / "bad_units.csv").write_text("\n".join(lines) + "\n")
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            code = main(["compare", "--scores", str(self.d / "bad_units.csv"), "--a", "a", "--b", "b"])
        self.assertEqual(code, 2)
        self.assertIn("missing unit", err.getvalue())
        code, _ = run(["compare", "--scores", str(self.d / "scores.csv"), "--a", "a", "--b", "c"])
        self.assertEqual(code, 2)

    def test_malformed_files_give_one_line(self):
        (self.d / "short.csv").write_text("model,item,score\na,q1,1\nb,q1\n")
        (self.d / "null.json").write_text(json.dumps({"schema": "spillcheck-calibration-1", "name": "x",
                                                      "tasks": {"t": {"spillovers": {"c1": None}}}}))
        (self.d / "list.json").write_text("[1, 2]")
        (self.d / "nokeys.json").write_text(json.dumps({"schema": "spillcheck-calibration-1"}))
        (self.d / "comma.csv").write_text("task,configuration,spillover\nt,c1,1,5\n")
        runs = [["compare", "--scores", str(self.d / "short.csv"), "--a", "a", "--b", "b"]]
        for cal in ("null.json", "list.json", "nokeys.json", "comma.csv"):
            runs.append(["compare", "--scores", str(self.d / "scores.csv"), "--a", "a", "--b", "b", "--task", "t",
                         "--calibration", str(self.d / cal), "--draws", "100"])
            runs.append(["margins", "--calibration", str(self.d / cal)])
        for args in runs:
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                code = main(args)
            self.assertEqual(code, 2, args)
            self.assertTrue(err.getvalue().startswith("spillcheck: "), err.getvalue())
            self.assertEqual(err.getvalue().count("\n"), 1, err.getvalue())

    def test_margins(self):
        code, out = run(["margins", "--calibration", "hubble-v1"])
        self.assertEqual(code, 0)
        self.assertIn("popqa_hubble", out)


if __name__ == "__main__":
    unittest.main()
