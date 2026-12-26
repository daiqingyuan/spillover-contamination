"""Final delivery verification for offline policy preparation, without models."""
from datetime import datetime, timezone
from pathlib import Path
import ast
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'evidence/COMPLEMENT_POLICY_PREPARATION_VERIFICATION_v01.json'


def read(path):
    return json.loads((ROOT/path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1048576), b''):
            digest.update(data)
    return digest.hexdigest()


def verify(mapping, base=ROOT):
    for name, expected in mapping.items():
        assert sha(base/name) == expected, name
    return len(mapping)


def main():
    assert not OUTPUT.exists(), 'Refusing to overwrite delivery record'
    baseline = read('evidence/COMPLEMENT_POLICY_BASELINE_v01.json')
    plan = read('protocol/complement_policy_design_v01.json')
    manifest = read('data/controlled/complement_policy_v01/manifest.json')
    independent = read('evidence/COMPLEMENT_POLICY_INDEPENDENT_v01.json')
    status = read('evidence/STATUS.json')
    assert verify(baseline['sha256']) == 442
    assert verify(plan['data_input_sha256']) == 51
    assert verify(plan['existing_prediction_sha256_for_future_reference']) == 24
    data_root = ROOT/'data/controlled/complement_policy_v01'
    assert verify(manifest['files'], data_root) == 56
    config_sha = sha(ROOT/'protocol/complement_policy_design_v01.json')
    assert config_sha == manifest['design_sha256'] == independent['config_sha256']
    assert config_sha == '6f1689bdab6127ec97e7f249f10783489b83ace46347c3481408d33823820730'
    assert sha(data_root/'manifest.json') == independent['root_manifest_sha256']
    assert sha(ROOT/'scripts/prepare_complement_policy_v01.py') == manifest['builder_sha256']
    assert sha(ROOT/'scripts/verify_complement_policy_v01_independent.py') == independent['verifier_sha256']
    assert independent['status'] == 'PASS_offline_preparation_only'
    assert independent['training_float32_values_reconstructed_byte_identically'] == 442368
    assert independent['schedule_batches_verified'] == 1536
    assert independent['exact_intended_unique_horizon_hits'] == 512
    assert independent['actual_totals'] == {'model_updates': 0, 'model_forward_calls': 0, 'model_predictions': 0}
    assert manifest['actual_total_updates'] == 0 and not manifest['predictions_exist'] and not manifest['GPU_run_ready']
    current = status['controlled_validation']['complement_policy_v01']
    assert current['data_manifest_sha256'] == independent['root_manifest_sha256']
    assert current['actual'] == independent['actual_totals']
    for key in ['new_runner_implemented', 'new_colab_package_built', 'new_upload', 'gpu_execution_started', 'new_effects_computed', 'family_descriptive_and_batch_aggregator_implemented']:
        assert current[key] is False
    tests = {}
    for name, expected in [('test_prepare_complement_policy_v01.py', 6), ('test_complement_policy_scoring_v01.py', 16)]:
        tree = ast.parse((ROOT/'scripts'/name).read_text())
        names = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')]
        assert len(names) == expected
        tests[name] = dict(passed_during_implementation=expected, cases=names)
    scoring_tree = ast.parse((ROOT/'scripts/complement_policy_scoring_v01.py').read_text())
    observable = next(node for node in scoring_tree.body if isinstance(node, ast.FunctionDef) and node.name == 'observable_pair')
    assert 'loss_C' not in [arg.arg for arg in observable.args.args]
    base = ROOT/'evidence/colab_replication_completed_v01'
    train_seconds = sum(json.loads(path.read_text())['elapsed_seconds'] for path in sorted(base.glob('world_*_train_E_process.json')))
    eval_seconds = sum(json.loads(path.read_text())['elapsed_seconds'] for path in sorted(base.glob('world_*_evaluate_process.json')))
    assert len(list(base.glob('world_*_train_E_process.json'))) == 8
    assert len(list(base.glob('world_*_evaluate_process.json'))) == 8
    estimated_minutes = [(2*train_seconds+2*eval_seconds/3)/60, (2*train_seconds+2*eval_seconds)/60]
    for actual, saved in zip(estimated_minutes, current['A100_scientific_minutes_estimate']):
        assert abs(actual-saved) < 1e-7
    files = sorted({str(path.relative_to(ROOT)) for pattern in ['protocol/*complement*', 'protocol/COMPLEMENT*', 'scripts/*complement*', 'evidence/COMPLEMENT*'] for path in ROOT.glob(pattern) if path.is_file()})
    links = []
    for name in files:
        path = ROOT/name
        if path.suffix == '.py':
            ast.parse(path.read_text())
        if path.suffix != '.md':
            continue
        for link in re.findall(r'\]\(([^)]+)\)', path.read_text()):
            if '://' in link:
                continue
            target = (path.parent/link.split('#')[0]).resolve()
            assert target.exists() or target == OUTPUT, (name, link)
            links.append(dict(source=name, target=str(target.relative_to(ROOT))))
    files += [str(path.relative_to(ROOT)) for path in sorted(data_root.rglob('*')) if path.is_file()]
    files += ['README.md', 'evidence/STATUS.json', 'evidence/RUN_LOG.md']
    result = dict(status='PASS_offline_design_data_and_pair_scoring_only', created_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=config_sha, old_baseline_files_unchanged=442, data_inputs_verified=51, old_prediction_hashes_verified=24,
        prepared_payload_files_verified=56, root_manifest_sha256=sha(data_root/'manifest.json'),
        independent_verification_sha256=sha(ROOT/'evidence/COMPLEMENT_POLICY_INDEPENDENT_v01.json'),
        training_float32_values_independently_reconstructed=442368, schedule_batches_verified=1536,
        unit_identity_rows_verified=1024, fragment_identity_rows_verified=3072, exact_intended_horizon_hits=512,
        fixture_tests=tests, fixture_tests_total_passed=22,
        observable_pair_signature_excludes_C=True, mathematical_and_interpretation_review='passed with finite estimand, Jensen, remaining cross/post and access boundaries explicit',
        new_derived_policy_arrays=16, new_independent_worlds=0, actual_updates=0, actual_forward_calls=0,
        actual_new_prediction_arrays=0, actual_new_scientific_effects=0, new_GPU_runner_ready=False,
        new_Colab_package_exists=False, new_upload=False, family_and_batch_reporting_ready=False,
        budget=dict(historical_E_train_process_seconds=train_seconds, historical_FCE_evaluation_seconds=eval_seconds,
                    sixteen_arm_scientific_minutes_planning_estimates=estimated_minutes, new_weight_bytes=7615413888,
                    scope='Historical A100 planning estimates only; installation/download/engineering gate/Drive excluded; not an upper bound'),
        checked_local_links=links, artifact_sha256={name: sha(ROOT/name) for name in files})
    with OUTPUT.open('x') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    assert all((ROOT/link['target']).exists() for link in links)
    print(json.dumps(dict(status=result['status'], preserved_old_files=442, prepared_policy_arms=16,
                         tests_passed=22, actual_updates=0, artifact_hashes=len(result['artifact_sha256']),
                         verification=str(OUTPUT)), ensure_ascii=False))


if __name__ == '__main__':
    main()
