import tempfile
import unittest
from pathlib import Path

import _path  # noqa: F401
from spillcheck.io import read_exposure, read_relatives, read_scores


class Rows(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text, encoding="utf-8"):
        p = self.d / name
        p.write_text(text, encoding=encoding)
        return p

    def test_short_row(self):
        p = self.write("s.csv", "model,item,score\na,q1,1\nb,q1\n")
        with self.assertRaisesRegex(ValueError, r"line 3: 2 fields, but the header has 3 columns"):
            read_scores(p)

    def test_decimal_comma_is_an_extra_field(self):
        p = self.write("s.csv", "model,item,score\na,q1,1,5\n")
        with self.assertRaisesRegex(ValueError, r"line 2: 4 fields, but the header has 3 columns"):
            read_scores(p)

    def test_line_numbers_count_blank_lines(self):
        p = self.write("s.csv", "model,item,score\na,q1,1\n\nb,q1,x\n")
        with self.assertRaisesRegex(ValueError, r"line 4: score 'x' is not a number"):
            read_scores(p)

    def test_byte_order_mark(self):
        p = self.write("s.csv", "model,item,score\na,q1,1\nb,q1,0\n", encoding="utf-8-sig")
        scores, units = read_scores(p)
        self.assertEqual(scores, {"a": {"q1": 1.0}, "b": {"q1": 0.0}})
        self.assertIsNone(units)

    def test_one_field(self):
        p = self.write("e.csv", "model,item\na\n")
        with self.assertRaisesRegex(ValueError, r"line 2: 1 field, but the header has 2 columns"):
            read_exposure(p)

    def test_missing_names(self):
        with self.assertRaises(ValueError):
            read_scores(self.write("s.csv", "model,item,score\n,q1,1\n"))
        with self.assertRaises(ValueError):
            read_scores(self.write("s.csv", "model,item,score\na, ,1\n"))
        with self.assertRaises(ValueError):
            read_exposure(self.write("e.csv", "model,item\n,q1\n"))
        with self.assertRaises(ValueError):
            read_relatives(self.write("r.csv", "item,relative\nq1,\n"))

    def test_empty_exposure_item_records_a_model(self):
        self.assertEqual(read_exposure(self.write("e.csv", "model,item\na,\nb,q2\n")), {"a": set(), "b": {"q2"}})


if __name__ == "__main__":
    unittest.main()
