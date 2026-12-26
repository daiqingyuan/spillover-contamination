"""Tests of scripts/extract_coding_agreement_v01.py on a small comparison written here.

Usage (project root): python3 -I -B scripts/test_extract_coding_agreement_v01.py
"""
from pathlib import Path
import hashlib, importlib.util, io, json, sys, tempfile, unittest
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('extract_coding_agreement_v01', ROOT / 'scripts' / 'extract_coding_agreement_v01.py')
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)

STATS = dict(entries=4, partition_pairs_of_entries=dict(n=6, agreement=0.8333, kappa=0.6),
             variable_class_per_entry=dict(n=4, agreement=0.75, kappa=0.5),
             status_per_entry_and_model=dict(n=16, agreement=0.875, kappa=0.7),
             disagreements=dict(partition=1, table_a=1))


class Extract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.src = self.d / 'COMPARE_round1_v01.json'
        comp = dict(first=dict(file='first.xlsx', sha256='a' * 64), second=dict(file='second.xlsx', sha256='b' * 64),
                    blank=dict(file='blank.xlsx', sha256='c' * 64), script_sha256='d' * 64, stats=STATS,
                    partition=[dict(kind='source_of_first_without_counterpart', first_note='a note of the first coder')])
        self.src.write_text(json.dumps(comp, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        self.out = self.d / 'out' / 'AGREEMENT_round1_v01.json'

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self):
        with redirect_stdout(io.StringIO()):
            return ex.main(['--source', str(self.src), '--out', str(self.out)])

    def test_statistics_copied_unchanged_with_hashes(self):
        self.assertEqual(self.run_main(), 0)
        rec = json.loads(self.out.read_text(encoding='utf-8'))
        self.assertEqual(rec['stats'], STATS)
        self.assertEqual(rec['source_sha256'], hashlib.sha256(self.src.read_bytes()).hexdigest())
        self.assertEqual(rec['source_script_sha256'], 'd' * 64)
        self.assertEqual(rec['compared']['second'], dict(file='second.xlsx', sha256='b' * 64))
        self.assertEqual(set(rec['reported_in_appendix_h']), set(ex.REPORTED))

    def test_item_lists_and_notes_left_out(self):
        self.run_main()
        text = self.out.read_text(encoding='utf-8')
        self.assertNotIn('a note of the first coder', text)
        self.assertNotIn('"partition": [', text)

    def test_refuses_existing_output(self):
        self.run_main()
        before = self.out.read_bytes()
        with self.assertRaises(SystemExit):
            self.run_main()
        self.assertEqual(self.out.read_bytes(), before)

    def test_refuses_incomplete_statistics(self):
        comp = json.loads(self.src.read_text(encoding='utf-8'))
        del comp['stats']['variable_class_per_entry']['kappa']
        self.src.write_text(json.dumps(comp), encoding='utf-8')
        with self.assertRaises(SystemExit):
            self.run_main()
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
