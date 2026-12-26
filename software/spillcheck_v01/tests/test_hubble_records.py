"""Checks against the frozen Hubble records, run when the records are present (see reproduce/README.md).

The interval reproduction draws 10,000 resamples of every task and takes a while; it runs only when
the environment variable SPILLCHECK_SLOW is set to 1.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401

os.environ.setdefault("SPILLCHECK_OUT", tempfile.mkdtemp(prefix="spillcheck_out_"))   # checks are not written into the package
REPRO = Path(__file__).resolve().parents[1] / "reproduce"
sys.path.insert(0, str(REPRO))
import common  # noqa: E402

PRESENT = all((common.ROOT / rel).exists() for rel, _ in common.FILES.values())


@unittest.skipUnless(PRESENT, "frozen Hubble records not found (set SPILLCHECK_HUBBLE_ROOT)")
class HubbleRecords(unittest.TestCase):
    def test_decisions(self):
        import hubble_decisions
        self.assertEqual(hubble_decisions.main(), 0)

    @unittest.skipUnless(os.environ.get("SPILLCHECK_SLOW") == "1", "set SPILLCHECK_SLOW=1 to run")
    def test_intervals(self):
        import hubble_intervals
        self.assertEqual(hubble_intervals.main(), 0)


if __name__ == "__main__":
    unittest.main()
