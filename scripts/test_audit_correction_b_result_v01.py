"""Unit tests for scripts/audit_correction_b_result_v01.py on ARTIFICIAL fixtures only.

No real prediction is decoded and no evidence file is written: payload and overwrite tests use
temporary directories. Run from the project root:
    python3 -B -m unittest discover -s scripts -p test_audit_correction_b_result_v01.py -v
"""
import ast
import io
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_correction_b_result_v01 as A  # noqa: E402

SCOPES, TWINS, MASKS, TARGET = A.artificial()
SELECTED, HAMMING = A.match_states(MASKS, SCOPES, TWINS)
SCALE = [1.0] * A.UNITS
STATES = {m: 'a' * 64 for m in A.MODELS}


def repeat_rows(second, first=None):
    return A.rebuild_repeat(first or A.constant_block(), second, STATES, STATES, TARGET, SCALE, SCOPES, 's01', 0)


class ArithmeticTests(unittest.TestCase):
    def test_builtin_fixtures_pass(self):
        report = A.fixtures()
        self.assertTrue(report)
        self.assertTrue(all(value is True for value in report.values()), report)

    def test_row_schema_and_primary_population(self):
        ones = A.constant_block()
        rep = repeat_rows(ones, ones)
        ide = A.rebuild_identity(ones, TARGET, SCALE, SELECTED, SCOPES, 's01', 0, 'R1')
        self.assertEqual((len(rep), len(ide)), (270, 150))
        self.assertEqual(list(rep[0]), list(A.COLUMNS['repeat']))
        self.assertEqual(list(ide[0]), list(A.COLUMNS['identity']))
        self.assertEqual(sum(r['primary_repeat_diagnostic'] for r in rep), 40)
        self.assertEqual(sum(r['primary_identity_diagnostic'] for r in ide), 25)
        self.assertTrue(all(r['threshold'] is None and r['within_tolerance'] is None for r in rep if r['model'] == 'F'))
        self.assertEqual({r['entry_count'] for r in ide if r['scope'] == 'all'}, {64, 256})
        self.assertEqual({r['entry_count'] for r in ide if r['scope'] != 'all'}, {16, 64})

    def test_matching_states_and_remote_hamming(self):
        for (unit, state), distance in HAMMING.items():
            a, b = SELECTED['A'][unit, state], SELECTED['B'][unit, state]
            self.assertEqual(A.local_state(MASKS[a], unit, TWINS), state)
            self.assertEqual(A.local_state(MASKS[b], unit, TWINS), state)
            self.assertEqual(distance, sum(MASKS[a][k] != MASKS[b][k] for k in range(A.UNITS) if k // 2 != unit // 2))
            self.assertGreater(distance, 0)

    def test_scaled_difference_uses_each_unit_scale(self):
        scale = [float(1 + u % 4) for u in range(A.UNITS)]
        rows = A.rebuild_repeat(A.constant_block(), A.constant_block(1.0, {'P_B1': 3.0}), STATES, STATES, TARGET, scale, SCOPES, 's01', 0)
        row = next(r for r in rows if (r['model'], r['period'], r['metric'], r['scope']) == ('P_B1', 'pre', 'scaled_mae', 'all'))
        expected = [2.0 / s for s in scale]
        self.assertEqual(row['loss_difference_mean'], math.fsum(expected) / 64)
        self.assertEqual(row['loss_difference_rms'], math.sqrt(math.fsum(x * x for x in expected) / 64))
        self.assertEqual(row['loss_difference_max_abs'], 2.0)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = repeat_rows(A.constant_block(1.0, {'P_A0': 1.25}))

    def compare(self, actual):
        mismatches = A.Mismatches()
        return mismatches, A.compare_rows('repeat', 'fixture', actual, self.rows, mismatches)

    def test_identical_rows_have_zero_difference(self):
        mismatches, report = self.compare([dict(r) for r in self.rows])
        self.assertEqual(mismatches.count, 0)
        self.assertTrue(report['row_order_identical'])
        self.assertEqual(report['maximum_absolute_difference'], 0.0)
        self.assertEqual(report['float_values_bit_identical'], report['float_values_checked'])

    def test_float_perturbation_is_reported_per_field(self):
        actual = [dict(r) for r in self.rows]
        actual[7]['loss_difference_rms'] += 1e-9
        mismatches, report = self.compare(actual)
        self.assertEqual(mismatches.count, 1)
        self.assertEqual((mismatches.items[0]['kind'], mismatches.items[0]['field']), ('value', 'loss_difference_rms'))
        self.assertAlmostEqual(report['maximum_absolute_difference_per_field']['loss_difference_rms'], 1e-9, delta=1e-15)

    def test_last_bit_noise_is_within_tolerance_but_measured(self):
        actual = [dict(r, left_loss_mean=math.nextafter(r['left_loss_mean'], 2.0)) for r in self.rows]
        mismatches, report = self.compare(actual)
        self.assertEqual(mismatches.count, 0)
        self.assertGreater(report['maximum_absolute_difference_per_field']['left_loss_mean'], 0.0)

    def test_flags_types_and_row_population_are_exact(self):
        actual = [dict(r) for r in self.rows]
        primary = next(i for i, r in enumerate(actual) if r['primary_repeat_diagnostic'])
        actual[primary]['within_tolerance'] = not actual[primary]['within_tolerance']
        actual[0]['threshold'] = A.REPEAT_THRESHOLD          # an F row must keep a null threshold
        actual[1]['unique_units'] = float(actual[1]['unique_units'])
        actual[2]['bitwise_prediction_equal'] = 1
        actual[-1] = dict(actual[3])                          # duplicate one row, lose the last one
        mismatches, report = self.compare(actual)
        kinds = {(item['kind'], item['field']) for item in mismatches.items}
        for expected in (('value', 'within_tolerance'), ('value', 'threshold'), ('value', 'unique_units'),
                         ('value', 'bitwise_prediction_equal'), ('duplicate_row', None), ('missing_row', None)):
            self.assertIn(expected, kinds)
        self.assertEqual(report['rows_matched'], len(self.rows) - 1)

    def test_summary_values_are_typed(self):
        mismatches = A.Mismatches()
        expected = dict(operational_repeat_gate_passed=True, repeat_failure_count=0, maximum_primary_repeat_loss_rms=0.0, confidence_intervals=None)
        A.compare_values('fixture', dict(operational_repeat_gate_passed=1, repeat_failure_count=0, maximum_primary_repeat_loss_rms=1e-18), expected, mismatches)
        self.assertEqual({item['field'] for item in mismatches.items}, {'operational_repeat_gate_passed', 'confidence_intervals'})

    def test_csv_round_trip_and_malformed_cells(self):
        payload = A.csv_bytes(self.rows, A.COLUMNS['repeat'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'repeat.csv'
            path.write_bytes(payload)
            mismatches = A.Mismatches()
            header, rows = A.read_csv_rows(path, 'repeat', mismatches, 'fixture.csv')
            self.assertEqual(header, list(A.COLUMNS['repeat']))
            report = A.compare_rows('repeat', 'fixture.csv', rows, self.rows, mismatches)
            self.assertEqual((mismatches.count, report['maximum_absolute_difference']), (0, 0.0))
            self.assertTrue(all(r['threshold'] is None and r['within_tolerance'] is None for r in rows if r['model'] == 'F'))
            path.write_bytes(payload.replace(b',True,True,False,,\r\n', b',true,True,False,,\r\n', 1))
            mismatches = A.Mismatches()
            _, rows = A.read_csv_rows(path, 'repeat', mismatches, 'fixture.csv')
            A.compare_rows('repeat', 'fixture.csv', rows, self.rows, mismatches)
            self.assertIn(('malformed_cell', 'bitwise_prediction_equal'), {(i['kind'], i['field']) for i in mismatches.items})


class InputGuardTests(unittest.TestCase):
    def test_prediction_bytes_verified_before_decoding(self):
        buffer = io.BytesIO()
        np.savez(buffer, median=np.zeros((3, A.UNITS, A.HORIZON), dtype=np.float32))
        payload = buffer.getvalue()
        good = A.record_bytes(payload)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'predictions.npz'
            path.write_bytes(payload)
            data, observed = A.read_once(path, [good, dict(good)])
            self.assertEqual(observed, good)
            self.assertEqual(A.native(A.npz(data, ('median',))['median'])['bits'], bytes(3 * A.UNITS * A.HORIZON * 4))
            with self.assertRaises(A.AuditError):
                A.read_once(path, [good, dict(good, sha256='0' * 64)])
            with self.assertRaises(A.AuditError):
                A.read_once(path, [])
            path.write_bytes(b'not an npz archive')
            with self.assertRaises(A.AuditError):   # refused on the fingerprint, before any decoding
                A.read_once(path, [good])

    def test_native_rejects_wrong_dtype_shape_and_nonfinite(self):
        for bad in (np.zeros((3, A.UNITS, A.HORIZON), dtype=np.float64), np.zeros((3, A.UNITS, 15), dtype=np.float32),
                    np.full((3, A.UNITS, A.HORIZON), np.inf, dtype=np.float32)):
            with self.assertRaises(A.AuditError):
                A.native(bad)

    def test_report_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'audit.json'
            A.write_report({'audit_passed': True}, path)
            before = path.read_bytes()
            with self.assertRaises(A.AuditError):
                A.write_report({'audit_passed': False}, path)
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(ValueError):
                A.write_report({'value': float('nan')}, Path(directory) / 'nan.json')
            self.assertFalse((Path(directory) / 'nan.json').exists())

    def test_production_scorer_and_analyzer_are_not_imported(self):
        tree = ast.parse(Path(A.__file__).read_text())
        imported = {alias.name.split('.')[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module.split('.')[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        self.assertFalse(imported & set(A.PRODUCTION_MODULES), imported)
        probe = ('import sys;sys.path.insert(0,sys.argv[1]);import audit_correction_b_result_v01 as A;'
                 'print(sorted(m for m in A.PRODUCTION_MODULES+("torch",) if m in sys.modules))')
        out = subprocess.run([sys.executable, '-B', '-c', probe, str(HERE)], capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, '[]')


if __name__ == '__main__':
    unittest.main()
