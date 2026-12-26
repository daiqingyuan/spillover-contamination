"""Seal the completed two-part audit without executing scientific models."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'evidence/SPILLOVER_COMBINED_RESULT_VERIFICATION_v01.json'


def read(relative):
    return json.loads((ROOT / relative).read_text())


def fingerprint(path):
    with path.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    return {'bytes': path.stat().st_size, 'sha256': digest}


def verify_map(mapping, prefix=''):
    for relative, expected in mapping.items():
        actual = fingerprint(ROOT / prefix / relative)
        if isinstance(expected, str):
            assert actual['sha256'] == expected, relative
        else:
            assert all(actual[key] == expected[key] for key in actual), relative


def main():
    assert not OUTPUT.exists(), 'The final receipt already exists; do not overwrite it.'
    baseline = read('evidence/SPILLOVER_COMBINED_RESULT_BASELINE_v01.json')
    verify_map(baseline['sha256'])
    assert len(baseline['sha256']) == 2795
    mutable = {'README.md', 'evidence/STATUS.json', 'evidence/RUN_LOG.md'}
    assert mutable.isdisjoint(baseline['sha256'])
    stability = read('evidence/SPILLOVER_REMOTE_STABILITY_v01.json')
    assert stability['both_final_manifests_stable'] is True

    parts = []
    source_maps = []
    for part in (1, 2):
        run_root = Path(f'evidence/colab_spillover_part{part}_completed_v01')
        backup = read(run_root / 'backup_manifest.json')
        inventory = read(run_root / 'drive_file_index.json')
        index = {entry['path']: entry for entry in inventory}
        assert len(index) == len(inventory) == 702 + part
        assert set(index) == set(backup['files']) | {'backup_manifest.json'}
        assert backup['final_full_readback_passed'] is True
        assert backup['copy_readback_passed'] is True
        assert backup['scientific_result_passed'] is True
        weights, local_count, weight_bytes = [], 0, 0
        for relative, record in backup['files'].items():
            assert index[relative]['bytes'] == record['bytes'], relative
            assert record['source_stable_during_copy'] is True
            path = ROOT / run_root / relative
            if relative.endswith('/final_model/model.safetensors'):
                assert not path.exists(), 'Weight verification boundary changed.'
                weights.append(relative)
                weight_bytes += record['bytes']
            else:
                assert fingerprint(path) == {k: record[k] for k in ('bytes', 'sha256')}, relative
                local_count += 1
        assert len(weights) == 32 and local_count == 669 + part
        assert weight_bytes == 15230827776
        stable = next(row for row in stability['parts'] if row['part'] == part)
        assert stable['run_id'] == backup['run_id'] and stable['remote_raw_byte_equal'] is True
        assert fingerprint(ROOT / run_root / 'backup_manifest.json') == {
            k: stable[k] for k in ('bytes', 'sha256')}

        integrity = read(f'evidence/SPILLOVER_PART{part}_RESULT_INTEGRITY_v01.json')
        effect = read(f'evidence/SPILLOVER_PART{part}_EFFECT_AUDIT_v01.json')
        assert integrity['status'].startswith('passed_') and effect['status'].startswith('passed_')
        assert integrity['run_id'] == effect['run_id'] == backup['run_id']
        assert integrity['actual_batch_gpu'] == 'NVIDIA A100-SXM4-80GB'
        assert integrity['scientific_updates'] == 3072
        assert integrity['evaluation_forwards'] == 960
        assert integrity['actual_local_weight_tensors_verified'] == 0
        for row in integrity['denominators'].values():
            assert row.get('failed', 0) == row.get('missing', 0) == 0
        assert len(integrity['processes']) == 99
        assert effect['checks']['numeric_values'] == 37760
        assert effect['new_model_execution'] is False
        verify_map(integrity['input_fingerprints'])
        verify_map(effect['input_sha256'])
        verify_map(effect['audit_source_sha256'], 'scripts')
        package = read(run_root / 'package_receipt.json')
        source_maps.append(package['source_files'])
        assert len(package['source_files']) == 282
        verify_map(package['source_files'])
        config = read(f'protocol/spillover_execution_v01_part{part}.json')
        assert len(config['frozen_files']) == 261
        verify_map(config['frozen_files'])
        parts.append({'part': part, 'run_id': backup['run_id'],
                      'final_full_readback_utc': backup['copied_utc'],
                      'remote_inventory_files': len(inventory),
                      'local_nonweight_payloads_verified': local_count,
                      'remote_weight_files': len(weights), 'remote_weight_bytes': weight_bytes,
                      'source_files_verified': 282, 'execution_pins_verified': 261})
    assert source_maps[0] == source_maps[1]
    assert read('evidence/SPILLOVER_PART2_RESULT_INTEGRITY_v01.json')['prior_part_binding_verified'] is True

    result = read('evidence/SPILLOVER_FACTORIAL_RESULT_v01.json')
    audit = read('evidence/SPILLOVER_FACTORIAL_INDEPENDENT_AUDIT_v01.json')
    assert result['status'] == 'passed_complete_factorial_analysis'
    assert audit['status'] == 'passed_independent_complete_factorial_reconstruction'
    assert result['source_run_ids'] == audit['source_run_ids'] == [p['run_id'] for p in parts]
    assert result['source_sha256'] == fingerprint(ROOT / 'scripts/analyze_spillover_factorial_v01.py')['sha256']
    verify_map(audit['input_sha256'])
    verify_map(audit['audit_source_sha256'], 'scripts')
    assert result['independent_base_worlds'] == audit['independent_base_worlds'] == 8
    assert audit['training_cells'] == 16 and audit['factorial_conditions'] == 32
    assert audit['native_prediction_arrays'] == 80 and audit['native_prediction_scalars'] == 245760
    assert audit['checks']['numeric_values'] == 93191
    assert audit['checks']['maximum_absolute_difference'] < 1e-12
    assert len(audit['fixtures_passed']) == 7
    assert result['primary']['pressure_activated'] is True
    assert abs(result['primary']['value'] - audit['primary']['value']) < 1e-15
    assert result['new_model_execution'] is audit['new_model_execution'] is False
    assert result['old_worlds_pooled'] == audit['old_worlds_pooled'] == 0
    assert result['statistical_confirmation_claimed'] is False
    assert result['confidence_intervals'] is result['p_values'] is result['power'] is None

    tables = {'SPILLOVER_FACTORIAL_GRID_v01.csv': 40,
              'SPILLOVER_FACTORIAL_WORLDS_v01.csv': 320,
              'SPILLOVER_FACTORIAL_ACTIVATION_v01.csv': 80,
              'SPILLOVER_PART1_EFFECT_PAIRS_v01.csv': 320,
              'SPILLOVER_PART2_EFFECT_PAIRS_v01.csv': 320}
    for name, expected_rows in tables.items():
        with (ROOT / 'evidence' / name).open(newline='') as handle:
            assert len(list(csv.DictReader(handle))) == expected_rows, name
    figure = read('evidence/SPILLOVER_FACTORIAL_FIGURE_v01.json')
    verify_map(figure['inputs'])
    verify_map(figure['outputs'])
    assert figure['script_sha256'] == fingerprint(ROOT / 'scripts/plot_spillover_factorial_v01.py')['sha256']
    assert figure['inference_environment_modified'] is False
    reports = ['evidence/SPILLOVER_STRESS_RESULT_v01.md', 'evidence/SPILLOVER_PART2_RESULT_v01.md']
    link_count = 0
    for relative in reports:
        report = ROOT / relative
        for link in re.findall(r'\]\(([^)]+)\)', report.read_text()):
            assert not link.startswith(('http:', 'https:')), 'Unexpected external report link.'
            target = (report.parent / link).resolve()
            assert target == OUTPUT or target.is_file(), str(target)
            link_count += 1
    status = read('evidence/STATUS.json')
    assert status['active_stage'] == 'spillover_stress_v01_both_parts_verified_full_factorial_analyzed'
    assert status['controlled_validation']['spillover_stress_v01']['combined_result']['next_experiment_started'] is False

    artifacts = {ROOT / path for path in mutable}
    for pattern in ('evidence/SPILLOVER_*_v01.*', 'scripts/*spillover*_v01*.py',
                    'evidence/figures/SPILLOVER_FACTORIAL_v01.*'):
        artifacts.update(path for path in ROOT.glob(pattern) if path.is_file())
    for part in (1, 2):
        artifacts.update(path for path in (ROOT / f'evidence/colab_spillover_part{part}_completed_v01').rglob('*') if path.is_file())
    artifact_map = {str(path.relative_to(ROOT)): fingerprint(path) for path in sorted(artifacts)}
    receipt = {
        'status': 'both_parts_verified_complete_factorial_analysis_delivered',
        'verified_utc': datetime.now(timezone.utc).isoformat(), 'parts': parts,
        'independent_base_worlds': 8, 'training_cells': 16, 'factorial_conditions': 32,
        'trained_models': 64, 'evaluated_models': 80, 'scientific_optimizer_updates': 6144,
        'evaluation_forwards': 1920, 'native_prediction_scalars': 245760,
        'supervised_processes_passed': 198, 'failed_or_missing_scientific_cells': 0,
        'actual_gpu_both_parts': result['gpu'], 'prior_part_binding_verified': True,
        'local_nonweight_payloads_sha256_verified': 1341, 'remote_inventory_files': 1407,
        'remote_only_weight_files': 64, 'remote_only_weight_bytes': 30461655552,
        'actual_local_weight_tensors_verified': 0,
        'weight_verification_boundary': 'Weights remain remote. Final full-byte readback records, save/reload state chains and current remote metadata agree; no independent local tensor read.',
        'remote_final_manifests_stable': True, 'prior_frozen_files_unchanged': 2795,
        'independent_numeric_checks': audit['checks'], 'math_fixtures_passed': audit['fixtures_passed'],
        'primary': result['primary'],
        'activation': result['results']['overall']['scaled_mae']['activation'],
        'overall_grid': audit['overall_grid'], 'csv_row_counts': tables,
        'report_links_verified': link_count, 'figure_png_visually_reviewed': True,
        'new_model_execution_by_audit': False, 'new_experiment_started': False,
        'statistical_confirmation_claimed': False, 'old_worlds_pooled': 0,
        'finite_reference_scope': result['finite_reference_scope'],
        'report': reports[0], 'artifacts': artifact_map,
        'verification_script_sha256': fingerprint(Path(__file__).resolve())['sha256'],
    }
    with OUTPUT.open('x') as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    stored = json.loads(OUTPUT.read_text())
    assert stored == receipt
    verify_map(stored['artifacts'])
    print(json.dumps({'status': receipt['status'], 'artifacts_verified': len(artifact_map),
                      'prior_frozen_files_unchanged': 2795, 'nonweight_payloads_verified': 1341,
                      'report_links_verified': link_count, 'receipt': str(OUTPUT)}))


if __name__ == '__main__':
    main()
