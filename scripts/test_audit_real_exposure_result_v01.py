"""Unit tests for scripts/audit_real_exposure_result_v01.py on ARTIFICIAL fixtures only.

No real prediction is decoded and no evidence file is written: payload and overwrite tests use temporary
directories. Run from the project root:
    python3 -B -m unittest discover -s scripts -p test_audit_real_exposure_result_v01.py -v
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
import audit_real_exposure_result_v01 as A  # noqa: E402

MEMBERS, MASKS, SATURATION = A.artificial_layout()


def world(losses, number=1):
    return A.rebuild_world(number, {metric: losses for metric in A.METRICS}, MASKS, MEMBERS, SATURATION)


def pick(rows, **keys):
    return next(r for r in rows if all(r[k] == v for k, v in keys.items()))


class ArithmeticTests(unittest.TestCase):
    def test_builtin_fixtures_pass(self):
        report = A.fixtures()
        self.assertTrue(report)
        self.assertTrue(all(value is True for value in report.values()), report)

    def test_world_population_and_schema(self):
        records, pairs = world(A.wavy_losses())
        self.assertEqual((len(records), len(pairs)), (40, 20))
        self.assertEqual(set(records[0]), set(A.RECORD_COLUMNS))
        self.assertEqual(set(pairs[0]), set(A.PAIR_COLUMNS))
        self.assertEqual({(r['metric'], r['scope']) for r in records}, {(m, s) for m in A.METRICS for s in A.SCOPES})
        self.assertEqual([r['policy'] for r in records[:4]], list(A.TREATED))
        self.assertEqual([(p['pair'], p['first'], p['second']) for p in pairs[:2]],
                         [('complement', 'Z', 'Z_complement'), ('random', 'Z', 'R')])

    def test_known_effects_are_exact(self):
        records, pairs = world(A.effect_losses(MASKS, A.KNOWN_EFFECTS))
        row = pick(records, policy='L', metric='scaled_mae', scope='stratum_3')
        self.assertEqual((row['tau'], row['sigma_X'], row['DE'], row['I'], row['saturation']), (-0.25, -0.0625, -0.1875, -0.0859375, 0.125))
        self.assertEqual((row['lambda_X'], row['lambda_T_near'], row['lambda_XT_near'], row['captured_Theta_near']), (0.25, 0.5, 0.125, 0.375))
        pair = pick(pairs, pair='random', metric='mae', scope='overall')
        self.assertEqual((pair['tau_pair'], pair['sigma_X_pair'], pair['bG_sum'], pair['delta_trend_near'], pair['captured_G']),
                         (-0.25, -0.0625, 0.0, 0.0, 0.75))

    def test_fixed_stratum_weights_not_pooled_units(self):
        mask = [0]*A.UNITS
        for i in (0, 16, 17, 18, 32, 33, 48, 49):
            mask[i] = 1
        values = [0.0]*A.UNITS
        values[0] = 1.0
        self.assertEqual(A.group_mean(values, mask, MEMBERS, 'overall', 1), 0.25)
        self.assertEqual(A.group_mean(values, mask, MEMBERS, 'stratum_0', 1), 1.0)
        self.assertEqual(A.group_mean(values, mask, MEMBERS, 'stratum_1', 1), 0.0)
        with self.assertRaises(A.AuditError):
            A.group_mean(values, [0]*A.UNITS, MEMBERS, 'overall', 1)   # an empty group is undefined, never zero

    def test_complement_background_cancels_exactly_and_identities_hold(self):
        records, pairs = world(A.wavy_losses())
        complement = [p for p in pairs if p['pair'] == 'complement']
        self.assertTrue(all(p['bG_sum'] == 0.0 and p['bTheta_sum_near'] == 0.0 and p['bTheta_sum_far'] == 0.0 for p in complement))
        self.assertTrue(all(abs(p['bT_sum_'+n]-2*p['delta_trend_'+n]) <= 1e-14 for p in complement for n, _ in A.POSTS))
        self.assertTrue(any(p['bG_sum'] != 0.0 for p in pairs if p['pair'] == 'random'))
        self.assertLessEqual(max(r[A.RESIDUAL] for r in records+pairs), A.IDENTITY_TOLERANCE)
        self.assertTrue(all(p[A.RESIDUAL] == 0.0 for p in pairs if p['pair'] == 'random'))

    def test_trend_is_stratum_weighted_difference(self):
        phi = [[float(i // 16) for i in range(A.UNITS)], [0.5]*A.UNITS, [0.0]*A.UNITS]
        self.assertEqual(A.trend(phi, MEMBERS, 'overall', 1), 1.0)
        self.assertEqual(A.trend(phi, MEMBERS, 'stratum_3', 2), 3.0)

    def test_scaled_metric_divides_each_unit_before_averaging(self):
        median = [[[3.0]*A.HORIZON for _ in range(A.UNITS)] for _ in A.PERIODS]
        target = [[[1.0]*8+[5.0]*8 for _ in range(A.UNITS)] for _ in A.PERIODS]
        scale = [4.0 if u % 2 == 0 else 1.0 for u in range(A.UNITS)]
        losses = A.unit_losses(median, target, scale)
        self.assertTrue(all(x == 2.0 for row in losses['mae'] for x in row))
        self.assertEqual(A.scope_mean(losses['scaled_mae'][0], MEMBERS, 'overall'), 1.25)   # ratio of means would be 0.8

    def test_zero_tau_gives_null_ratios(self):
        records, pairs = world(A.effect_losses(MASKS, [{1: 0.0, 0: -0.0625}]+A.KNOWN_EFFECTS[1:]))
        self.assertTrue(all(r['lambda_'+n] is None for r in records for n, _ in A.LAMBDAS))
        self.assertTrue(all(p['captured_'+n] is None for p in pairs for n, _ in A.CAPTURED))

    def test_describe(self):
        self.assertEqual(A.describe([1e16, 1.0, -1e16, None]), dict(n=4, n_defined=3, mean=1/3, median=1.0, min=-1e16, max=1e16))
        self.assertEqual(A.describe([4.0, 1.0, 3.0, 2.0])['median'], 2.5)
        self.assertEqual(A.describe([None, None]), dict(n=2, n_defined=0, mean=None, median=None, min=None, max=None))

    def test_summary_structure_and_population(self):
        records, pairs = A.artificial_population(MASKS, MEMBERS, SATURATION)
        s = A.summarize(records, pairs)
        self.assertEqual(set(s), {'worlds', 'independent_units', 'estimands', 'lambdas', 'saturation', 'captured_shares', 'identity_checks',
                                  'primary_metric', 'p_values', 'confidence_intervals', 'descriptive_only'})
        self.assertEqual((s['worlds'], s['independent_units']), (list(range(1, 9)), 8))
        self.assertEqual(set(s['lambdas']['mae']['stratum_0']['by_group']), set(A.TREATED) | {'saturation_half_pooled'})
        self.assertEqual(set(s['estimands']['scaled_mae']['overall']['R']), set(A.ESTIMANDS))
        sat = s['saturation']['scaled_mae']['overall']['X']
        self.assertEqual((sat['L_minus_half_per_world']['n'], sat['L_minus_half_per_world']['n_defined']), (8, 7))
        self.assertEqual(s['captured_shares']['scaled_mae']['overall']['single']['Z']['G']['sign_flips'], 1)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.pairs = world(A.wavy_losses())

    def compare(self, actual, table='records'):
        spec = A.TABLES[table]
        mismatches = A.Mismatches()
        expected = self.records if table == 'records' else self.pairs
        return mismatches, A.compare_rows('fixture', actual, expected, spec['columns'], spec['keys'], mismatches)

    def test_identical_rows_have_zero_difference(self):
        mismatches, report = self.compare([dict(r) for r in self.records])
        self.assertEqual(mismatches.count, 0)
        self.assertTrue(report['row_order_identical'])
        self.assertEqual(report['maximum_absolute_difference'], 0.0)
        self.assertEqual(report['float_values_bit_identical'], report['float_values_checked'])

    def test_float_perturbation_is_reported_per_field(self):
        actual = [dict(r) for r in self.records]
        actual[7]['lambda_X'] += 1e-9
        mismatches, report = self.compare(actual)
        self.assertEqual(mismatches.count, 1)
        self.assertEqual((mismatches.items[0]['kind'], mismatches.items[0]['field']), ('value', 'lambda_X'))
        self.assertAlmostEqual(report['maximum_absolute_difference_per_field']['lambda_X'], 1e-9, delta=1e-15)

    def test_last_bit_noise_is_within_tolerance_but_measured(self):
        actual = [dict(p, delta_trend_near=math.nextafter(p['delta_trend_near'], 2.0)) for p in self.pairs]
        mismatches, report = self.compare(actual, 'pairs')
        self.assertEqual(mismatches.count, 0)
        self.assertGreater(report['maximum_absolute_difference_per_field']['delta_trend_near'], 0.0)
        self.assertEqual(report['nonidentical_within_tolerance_per_field'], {'delta_trend_near': len(self.pairs)})

    def test_nulls_types_and_row_population_are_exact(self):
        actual = [dict(r) for r in self.records]
        actual[0]['lambda_X'] = None
        actual[1]['world'] = float(actual[1]['world'])
        actual[2]['policy'] = 'Q'
        actual[-1] = dict(actual[3])
        mismatches, report = self.compare(actual)
        kinds = {(i['kind'], i['field']) for i in mismatches.items}
        for expected in (('value', 'lambda_X'), ('value', 'world'), ('unknown_row', None), ('duplicate_row', None), ('missing_row', None)):
            self.assertIn(expected, kinds)
        self.assertEqual(report['rows_matched'], len(self.records)-2)

    def test_csv_round_trip_and_malformed_cells(self):
        for table, rows in (('records', self.records), ('pairs', self.pairs)):
            spec = A.TABLES[table]
            payload = A.csv_bytes(rows, spec['columns'])
            mismatches = A.Mismatches()
            header, parsed = A.read_csv_rows(payload, spec['columns'], mismatches, 'fixture.csv')
            self.assertEqual(header, list(spec['columns']))
            report = A.compare_rows('fixture.csv', parsed, rows, spec['columns'], spec['keys'], mismatches)
            self.assertEqual((mismatches.count, report['maximum_absolute_difference']), (0, 0.0))
        payload = A.csv_bytes(self.records, A.RECORD_COLUMNS)
        broken = payload.replace(b',0.5,', b',half,', 1)
        mismatches = A.Mismatches()
        _, parsed = A.read_csv_rows(broken, A.RECORD_COLUMNS, mismatches, 'fixture.csv')
        A.compare_rows('fixture.csv', parsed, self.records, A.RECORD_COLUMNS, A.TABLES['records']['keys'], mismatches)
        self.assertIn(('malformed_cell', 'saturation'), {(i['kind'], i['field']) for i in mismatches.items})

    def test_summary_tree_comparison_is_typed(self):
        expected = dict(a=dict(n=8, mean=0.5, median=None), flag=True, values=[1.0, 2.0])
        actual = dict(a=dict(n=8.0, mean=0.5+1e-15, median=0.0), flag=1, values=[1.0], extra=0)
        mismatches, stats = A.Mismatches(), A.TreeStats()
        A.compare_tree('fixture', actual, expected, mismatches, stats)
        self.assertEqual({(i['kind'], i['field']) for i in mismatches.items},
                         {('keys', '<root>'), ('value', 'a.n'), ('value', 'a.median'), ('value', 'flag'), ('list', 'values')})
        self.assertEqual((stats.floats.checked, stats.floats.noise), (1, 1))


class InputGuardTests(unittest.TestCase):
    def test_prediction_bytes_verified_before_decoding(self):
        buffer = io.BytesIO()
        np.savez(buffer, median=np.zeros((3, A.UNITS, A.HORIZON), dtype=np.float32))
        payload = buffer.getvalue()
        good = A.record_bytes(payload)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'predictions.npz'
            path.write_bytes(payload)
            data, observed = A.read_once(path, [good, dict(good), good['sha256']])
            self.assertEqual(observed, good)
            self.assertEqual(A.native(A.npz(data, ('median',))['median'])['bits'], bytes(3*A.UNITS*A.HORIZON*4))
            with self.assertRaises(A.AuditError):
                A.read_once(path, [good, dict(good, sha256='0'*64)])
            with self.assertRaises(A.AuditError):
                A.read_once(path, [good, dict(good, bytes=good['bytes']+1)])
            with self.assertRaises(A.AuditError):
                A.read_once(path, [])
            path.write_bytes(b'not an npz archive')
            with self.assertRaises(A.AuditError):   # refused on the fingerprint, before any decoding
                A.read_once(path, [good])

    def test_native_rejects_wrong_dtype_shape_and_nonfinite(self):
        for bad in (np.zeros((3, A.UNITS, A.HORIZON), dtype=np.float64), np.zeros((3, A.UNITS, 15), dtype=np.float32),
                    np.full((3, A.UNITS, A.HORIZON), np.nan, dtype=np.float32)):
            with self.assertRaises(A.AuditError):
                A.native(bad)

    def test_report_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'audit.json'
            A.write_report({'audit_passed': True}, path)
            before = path.read_bytes()
            with self.assertRaises(A.AuditError):
                A.write_report({'audit_passed': False}, path)
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(ValueError):
                A.write_report({'value': float('nan')}, Path(directory)/'nan.json')
            self.assertFalse((Path(directory)/'nan.json').exists())

    def test_production_modules_are_not_imported(self):
        tree = ast.parse(Path(A.__file__).read_text())
        imported = {alias.name.split('.')[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module.split('.')[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        self.assertFalse(imported & set(A.PRODUCTION_MODULES), imported)
        probe = ('import sys;sys.path.insert(0,sys.argv[1]);import audit_real_exposure_result_v01 as A;A.fixtures();'
                 'print(sorted(m for m in A.PRODUCTION_MODULES+("torch",) if m in sys.modules))')
        out = subprocess.run([sys.executable, '-B', '-c', probe, str(HERE)], capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, '[]')


if __name__ == '__main__':
    unittest.main()
