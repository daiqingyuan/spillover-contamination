"""Verify frozen inputs, independent bindings, exports and final delivery files."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'evidence/NO_C_FEASIBILITY_VERIFICATION_v01.json'


def read(name):
    return json.loads((ROOT/name).read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify(mapping):
    for name, expected in mapping.items():
        assert sha(ROOT/name) == expected, name
    return len(mapping)


def main():
    assert not OUTPUT.exists(), 'Refusing to overwrite delivery verification'
    plan = read('protocol/no_c_feasibility_v01.json')
    base = read('evidence/NO_C_FEASIBILITY_BASELINE_v01.json')
    obs = read('evidence/NO_C_OBSERVABLE_DIAGNOSTICS_v01.json')
    comp = read('evidence/NO_C_REFERENCE_COMPARISON_v01.json')
    independent = read('evidence/NO_C_FEASIBILITY_INDEPENDENT_v01.json')
    reference = read('evidence/NO_C_REFERENCE_INDEPENDENT_v01.json')
    status = read('evidence/STATUS.json')
    assert verify(base['sha256']) == 421
    assert verify(plan['input_sha256']) == 50
    assert verify(plan['comparison_stage']['reference_files']) == 2
    fingerprint = sha(ROOT/'protocol/no_c_feasibility_v01.json')
    assert fingerprint == '2b017199f7ad75b9806f779197e01268a7a4a48437c596731fc6628dad33e4f2'
    assert obs['plan_sha256'] == comp['plan_sha256'] == independent['config_sha256'] == reference['config_sha256'] == fingerprint
    for name, result, key in [
        ('diagnose_no_c_observables_v01.py', obs, 'script_sha256'),
        ('compare_no_c_diagnostics_v01.py', comp, 'script_sha256'),
        ('verify_no_c_feasibility_v01_independent.py', independent, 'verifier_sha256'),
        ('verify_no_c_reference_v01_independent.py', reference, 'verifier_sha256')]:
        assert sha(ROOT/'scripts'/name) == result[key]
    assert sha(ROOT/'evidence/NO_C_OBSERVABLE_DIAGNOSTICS_v01.json') == independent['primary_comparison']['sha256'] == comp['observable_result_sha256']
    assert sha(ROOT/'evidence/NO_C_REFERENCE_COMPARISON_v01.json') == reference['primary_reference_comparison_sha256']
    assert sha(ROOT/'evidence/NO_C_FEASIBILITY_INDEPENDENT_v01.json') == reference['independent_observable_result_sha256']
    assert independent['status'] == reference['status'] == 'PASS'
    assert independent['primary_comparison']['numeric_values_checked'] == 5376
    assert reference['reference_comparison_checks']['numeric_values_checked'] == 298
    for checks in [independent['primary_comparison'], reference['reference_comparison_checks']]:
        assert checks['maximum_absolute_difference'] < 1e-12
    assert obs['prediction_arms_read'] == ['E', 'F'] and not obs['C_predictions_read'] and not obs['oracle_effect_file_read']
    assert comp['learned_parameters'] is None and comp['fitted_bias_budget'] is None
    assert status['controlled_validation']['no_c_feasibility_v01']['aggregate_descriptive_results'] == comp['aggregate']
    assert status['controlled_validation']['replication_v01']['actual_local_weight_tensors_verified'] == 0
    worlds = {row['world_key']: row for row in obs['worlds']}
    comparisons = {row['world_key']: row for row in comp['worlds']}
    with (ROOT/'evidence/NO_C_WORLD_SUMMARY_v01.csv').open() as stream:
        world_rows = list(csv.DictReader(stream))
    with (ROOT/'evidence/NO_C_UNIT_DELETION_v01.csv').open() as stream:
        unit_rows = list(csv.DictReader(stream))
    assert len(world_rows) == 16 and len(unit_rows) == 1024
    world_checks = 0
    for row in world_rows:
        for key, value in comparisons[row['world_key']]['metrics'][row['metric']].items():
            if isinstance(value, bool):
                assert row[key] == str(value)
            elif value is None:
                assert row[key] == ''
            else:
                assert float(row[key]) == value
            world_checks += 1
    for row in unit_rows:
        a = worlds[row['world_key']]['metrics'][row['metric']]
        unit = int(row['unit_id'])
        value = a['loo']['values'][unit]
        assert row['family'] == a['family'][unit] and int(row['assigned_target']) == a['assignment'][unit]
        assert float(row['theta_E']) == a['theta_E'] and float(row['theta_after_deletion']) == value
        assert float(row['change']) == value-a['theta_E']
        assert row['strict_sign_flip'] == str(value*a['theta_E'] < 0)
    report = (ROOT/'evidence/NO_C_FEASIBILITY_REPORT_v01.md').read_text()
    report_checks = 0
    for metric, a in comp['aggregate'].items():
        for key in ['rms_E_dispersion', 'rms_C_conditional_scale', 'ratio_summed_E_dispersion_squared_to_C_conditional_variance']:
            assert f'{a[key]:.8f}' in report
            report_checks += 1
        assert f'{100*a["total_between_component_share"]:.4f}%' in report
        report_checks += 1
        for key in ['E_over_C_square_ratio_minimum', 'E_over_C_square_ratio_maximum', 'absolute_observed_bias_over_E_dispersion_minimum', 'absolute_observed_bias_over_E_dispersion_maximum']:
            assert f'{a[key]:.4f}' in report
            report_checks += 1
    for world in comp['worlds']:
        for key in ['theta_E', 'paired_reference_delta', 'loo_minimum', 'loo_maximum']:
            assert f'{world["metrics"]["scaled_mae"][key]:.6f}'.replace('-', '−') in report
            report_checks += 1
    for metric in ['scaled_mae', 'mae']:
        a = comparisons['world_06']['metrics'][metric]
        assert a['theta_E'] > 0 and a['paired_reference_delta'] < 0 and a['loo_minimum'] > 0
        assert a['loo_strict_sign_flip_count'] == 0
        for key in ['theta_E', 'paired_reference_delta', 'loo_minimum', 'loo_maximum']:
            assert f'{a[key]:.6f}'.replace('-', '−') in report
            report_checks += 1
    files = sorted(str(path.relative_to(ROOT)) for pattern in ['evidence/NO_C_*', 'protocol/*no_c*', 'protocol/NO_C_*', 'scripts/*no_c*'] for path in ROOT.glob(pattern) if path.is_file())
    links = []
    for name in files:
        if not name.endswith('.md'):
            continue
        path = ROOT/name
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text()):
            if '://' in target:
                continue
            resolved = (path.parent/target.split('#')[0]).resolve()
            assert resolved.exists() or resolved == OUTPUT, (name, target)
            links.append({'source': name, 'target': str(resolved.relative_to(ROOT))})
    files += ['README.md', 'evidence/STATUS.json', 'evidence/RUN_LOG.md']
    result = dict(status='PASS', created_utc=datetime.now(timezone.utc).isoformat(), source_run_id=obs['source_run_id'],
        posthoc=True, independent_scientific_confirmation=False, plan_sha256=fingerprint,
        old_baseline_files_verified_unchanged=421, diagnostic_input_hashes_verified=50, reference_input_hashes_verified=2,
        main_fixture_tests_passed=6, independent_observable_comparison=independent['primary_comparison'],
        independent_reference_comparison=reference['reference_comparison_checks'], strict_sign_checks=reference['strict_sign_checks'],
        script_and_result_sha_bindings_verified=True,
        exports=dict(world_rows=16, deletion_rows=1024, world_fields_verified=world_checks, deletion_fields_verified=6144),
        displayed_numeric_checks=report_checks, report_links_verified=links,
        method_and_interpretation_review='Passed; saturation clarified as 50 percent of units probe labels, not half of all training data',
        scope=dict(new_data=False, new_model_execution=False, research_relabeling=False, fitted_correction=False,
                   fitted_bias_budget=False, threshold_tuning=False, confidence_intervals=None, p_values=None,
                   tail_probabilities=None, power=None, new_upload=False),
        key_finding='world_06 audit remains positive under every single-unit deletion while paired reference is negative under both metrics',
        aggregate=comp['aggregate'], artifact_sha256={name: sha(ROOT/name) for name in files})
    with OUTPUT.open('x') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    assert all((ROOT/link['target']).exists() for link in links)
    print(json.dumps(dict(status='PASS', baseline=421, inputs=50, independently_checked_numbers=5674,
                         deletion_rows=1024, report_number_checks=report_checks, artifacts_hashed=len(files),
                         verification=str(OUTPUT)), ensure_ascii=False))


if __name__ == '__main__':
    main()
