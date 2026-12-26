"""Independent, CPU-only verification of the unexecuted 06 release archive."""
from pathlib import Path, PurePosixPath
import ast
from datetime import datetime, timezone
import hashlib
import importlib
import json
import re
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'protocol/complement_policy_execution_v01.json'
CONFIG_SHA = 'a11af910ef60ecccfeadd571727d1b5d05cff4e28723408672aa498e72621a8f'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def main():
    baseline = read(ROOT/'evidence/COMPLEMENT_EXECUTION_BASELINE_v01.json')['sha256']
    for relative, digest in baseline.items():
        check(sha((ROOT/relative).read_bytes()) == digest, 'Prior evidence changed: '+relative)
    config = read(ROOT/CONFIG)
    check(sha((ROOT/CONFIG).read_bytes()) == CONFIG_SHA, 'Execution contract changed')
    for relative, expected in config['frozen_files'].items():
        payload = (ROOT/relative).read_bytes()
        check({'bytes': len(payload), 'sha256': sha(payload)} == expected, 'Frozen input changed: '+relative)
    manifest = read(ROOT/'dist/complement_policy_bundle_manifest_v01.json')
    for label, folder in [('bundle','dist'), ('notebook','notebooks'), ('instructions','dist')]:
        item = manifest[label]
        data = (ROOT/folder/item['file']).read_bytes()
        check(len(data) == item['bytes'] and sha(data) == item['sha256'], 'Release artifact changed: '+label)
    notebook = read(ROOT/'notebooks'/manifest['notebook']['file'])
    code = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    check(len(code) == 6, 'Unexpected notebook stage count')
    for cell in code:
        check(cell['execution_count'] is None and cell['outputs'] == [], 'Notebook has execution output')
        ast.parse(''.join(cell['source']))
    with tempfile.TemporaryDirectory(prefix='complement_release_') as tmp:
        extracted = Path(tmp).resolve()
        with zipfile.ZipFile(ROOT/'dist'/manifest['bundle']['file']) as archive:
            names = archive.namelist()
            check(len(names) == len(set(names)), 'Duplicate archive entries')
            check(set(names) == set(manifest['zip_entries']), 'Archive inventory differs')
            for name in names:
                relative = PurePosixPath(name)
                check(not relative.is_absolute() and '..' not in relative.parts and '\\' not in name,
                      'Unsafe archive path')
                payload = archive.read(name)
                entry = manifest['zip_entries'][name]
                check(len(payload) == entry['bytes'] and sha(payload) == entry['sha256'], 'Archive byte mismatch: '+name)
                target = extracted.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
        roots = list(extracted.iterdir())
        check(len(roots) == 1 and roots[0].is_dir(), 'Expected one project directory')
        project = roots[0]
        check(not list(project.rglob('*.safetensors')), 'Unexpected actual weights in source package')
        checksums = read(project/'SOURCE_CHECKSUMS.json')
        # The source checksum map is independently compared to the delivery manifest.
        check(checksums == manifest['source_files'], 'Internal and external source maps differ')
        for relative, entry in manifest['source_files'].items():
            payload = (project/relative).read_bytes()
            check(payload == (ROOT/relative).read_bytes(), 'Local versus packaged source differs: '+relative)
            check(len(payload) == entry['bytes'] and sha(payload) == entry['sha256'], 'Source hash differs: '+relative)
        result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'scripts',
                                 '-p', 'test*complement*v01.py', '-v'], cwd=project,
                                text=True, capture_output=True, timeout=180)
        log = result.stdout+result.stderr
        (ROOT/'evidence/COMPLEMENT_RELEASE_EXTRACTED_TESTS_v01.txt').write_text(log)
        check(result.returncode == 0 and '\nOK' in log, 'Extracted CPU tests failed; see saved log')
        match = re.search(r'Ran (\d+) tests', log)
        check(match is not None, 'Missing test count')
        check('skipped=' not in log and 'expected failures=' not in log, 'Unreviewed test skip')
        sys.path.insert(0, str(project/'scripts'))
        runner = importlib.import_module('run_complement_policy_v01')
        aggregator = importlib.import_module('aggregate_complement_policy_v01')
        import numpy as np
        numeric_checks = 0
        policies_loaded = 0
        for world in config['worlds']:
            key = world['world_key']
            c = runner.load_world_config(project/CONFIG, key)
            output = project/'evidence/controlled_scientific/complement_policy_v01_fixture'/key
            runner.validate_fresh_gate_path(output, project/'evidence/controlled_startup/complement_policy_v01_fixture_b8_gate/result.json')
            for policy in c['arm_order']:
                data, meta, batches = runner.load_training(c, policy)
                check(data.shape == (192,144) and len(batches) == 96, 'Incomplete policy input')
                policies_loaded += 1
            with np.load(project/c['source_dataset_dir']/'evaluation.npz',allow_pickle=False) as f:
                ev = {k:f[k].copy() for k in f.files}
            masks = runner.validate_evaluation_arrays(ev,c)
            assignments = {'E_original': masks['original_Z'], **{p:masks[p] for p in runner.POLICIES}}
            schedule = read(project/c['source_dataset_dir']/'schedule.json')
            families = np.asarray([unit['family'] for unit in schedule['units']])
            predictions = {}
            for model, old in [('C','C'),('F','F'),('E_original','E')]:
                with np.load(project/'evidence/colab_replication_completed_v01/scientific'/key/'evaluation'/(old+'_predictions.npz'),allow_pickle=False) as f:
                    predictions[model] = f['median'].copy()
            # Artificial new-policy outputs for transport/arithmetic tests only.
            # These are never saved as scientific predictions or effect results.
            shape = (2,64,16)
            perturb = (np.arange(np.prod(shape),dtype=np.float32).reshape(shape)%17-8)*np.float32(.017)
            predictions['E_complement'] = predictions['E_original']+perturb
            predictions['E_random'] = predictions['C']-perturb*np.float32(.73)
            score = aggregator.score_predictions(predictions,ev,assignments,families)
            targets = np.stack([ev['pre_target'],ev['post_target']]).astype(np.float64)
            for metric in ('mae','scaled_mae'):
                losses = {p:np.mean(np.abs(v.astype(np.float64)-targets),axis=2) for p,v in predictions.items()}
                if metric == 'scaled_mae':
                    losses = {p:v/ev['scale_lag7_fixed_pre_context'].astype(np.float64)[None,:] for p,v in losses.items()}
                for family in (None,*runner.FAMILIES):
                    ids = np.ones(64,dtype=bool) if family is None else families == family
                    record = score['overall'][metric] if family is None else score['family_descriptive'][family][metric]
                    expected = {}
                    for policy, mask in assignments.items():
                        own = ids & (mask == 1)
                        cross = ids & (mask == 0)
                        gap = losses[policy]-losses['F']
                        estimate = gap[0,own].mean()-gap[0,cross].mean()-gap[1,own].mean()+gap[1,cross].mean()
                        target = (losses[policy]-losses['C'])[0,own].mean()
                        expected[policy] = (estimate,target)
                        for field,value in [('audit',estimate),('own_pre_effect',target)]:
                            check(abs(record['policies'][policy][field]-value) < 1e-12, 'Independent cell arithmetic differs')
                            numeric_checks += 1
                    for method, second in [('complement','E_complement'),('random','E_random')]:
                        estimate = (expected['E_original'][0]+expected[second][0])/2
                        target = (expected['E_original'][1]+expected[second][1])/2
                        for field,value in [('audit_estimate',estimate),('own_exposed_policy_average_effect',target),('audit_bias',estimate-target)]:
                            check(abs(record['pairs'][method][field]-value) < 1e-12, 'Independent pair arithmetic differs')
                            numeric_checks += 1
        check('torch' not in sys.modules and 'chronos' not in sys.modules, 'Release verification imported model runtime')
    report = dict(status='passed_cpu_only_release_verification', created_utc=datetime.now(timezone.utc).isoformat(),
        prior_files_unchanged=len(baseline), frozen_input_files_verified=len(config['frozen_files']),
        source_files_verified=len(manifest['source_files']),zip_entries_verified=len(manifest['zip_entries']),
        unexecuted_notebook_code_cells=len(code), extracted_fixture_tests_passed=int(match.group(1)),
        actual_prepared_policy_inputs_loaded=policies_loaded, fresh_gate_path_integration_passed=True,
        independently_checked_artificial_score_numbers=numeric_checks,
        scoring_scope='Frozen old C/E/F plus in-memory artificial second-policy predictions; no new scientific results',
        torch_imported_in_verifier_process=False,
        subprocess_tests_may_use_tiny_cpu_engineering_models=True,
        new_scientific_model_updates=0, new_scientific_model_forward_calls=0,new_scientific_model_predictions_generated=False,
        artifacts={label:manifest[label] for label in ('bundle','notebook','instructions')},
        verification_script_sha256=sha(Path(__file__).read_bytes()))
    (ROOT/'evidence/COMPLEMENT_RELEASE_LOCAL_CHECK_v01.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
