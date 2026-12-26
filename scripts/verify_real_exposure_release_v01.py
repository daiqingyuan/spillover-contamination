"""Verify the two block-1 notebooks, the common ZIP and its manifest, then rerun the CPU contracts from
a fresh extraction of the ZIP in a scratch directory outside the project (no Colab, GPU or model)."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import zipfile

import build_real_exposure_colab_v01 as b
import run_real_exposure_v01 as rt

ROOT = Path(__file__).resolve().parents[1]
LOG = 'evidence/REAL_EXPOSURE_RELEASE_TEST_LOG_v01.txt'
RESULT = 'evidence/REAL_EXPOSURE_RELEASE_VERIFICATION_v01.json'
FINGERPRINT = 'evidence/REAL_EXPOSURE_BASE_FINGERPRINT_v01.json'
INPUT_VERIFICATION = 'evidence/REAL_EXPOSURE_INPUT_VERIFICATION_v01.json'
TESTS = ('scripts/test_real_exposure_bundle_v01.py', 'scripts/test_real_exposure_pipeline_v01.py', 'scripts/test_real_exposure_runtime_v01.py',
         'scripts/test_real_exposure_scoring_v01.py')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def record(path):
    payload = Path(path).read_bytes()
    return {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}


def read(path):
    return json.loads(Path(path).read_text())


def test_method_count(paths, root=ROOT):
    return sum(sum(isinstance(n, ast.FunctionDef) and n.name.startswith('test_') for n in c.body)
               for p in paths for c in ast.parse((root/p).read_bytes()).body if isinstance(c, ast.ClassDef))


def local_provenance(configs):
    fingerprint = read(ROOT/FINGERPRINT)
    full = fingerprint['full_model']
    require(fingerprint['status'] == 'passed_base_fingerprint_with_synth_cross_check'
            and fingerprint['cross_check']['equals_project_frozen_BASE_SHA'] is True
            and full['repo'] == rt.MODEL['id'] and full['revision'] == rt.MODEL['revision']
            and full['artifacts'] == rt.MODEL['artifacts'] and full['state_sha256'] == rt.BASE_SHA
            and full['native_quantiles'] == rt.MODEL['native_quantiles'], 'Full Chronos-2 pin differs from the fingerprint evidence')
    inputs = read(ROOT/INPUT_VERIFICATION)
    require(inputs['status'] == 'passed_independent_real_exposure_input_verification' and inputs['problems'] == []
            and inputs['inputs_manifest_sha256'] == rt.DATA_SHA and inputs['design_sha256'] == rt.DESIGN_SHA
            and inputs['amendment_sha256'] == rt.AMENDMENT_SHA and inputs['model_execution'] is False,
            'Independent input verification does not cover these frozen inputs')
    data = read(ROOT/rt.DATA/'manifest.json')
    require(data['design_sha256'] == rt.DESIGN_SHA and data['amendment_sha256'] == rt.AMENDMENT_SHA
            and data['model_predictions_exist'] is False and data['planned_trained_models'] == 40, 'Prepared data manifest binding differs')
    for config in configs.values():
        provenance = config['provenance_not_runtime_verified']
        for key, relative in (('input_verification', INPUT_VERIFICATION), ('base_fingerprint', FINGERPRINT)):
            require(provenance[key] == dict(path=relative, **record(ROOT/relative)), 'Config provenance record differs: '+key)
        require(provenance['data_builder_sha256'] == data['builder_sha256'], 'Data builder provenance differs')
    return dict(fingerprint=record(ROOT/FINGERPRINT), input_verification=record(ROOT/INPUT_VERIFICATION))


def verify_release():
    configs = {i: rt.validate_execution_config(ROOT/b.CONFIGS[i]) for i in b.WORKERS}
    provenance = local_provenance(configs)
    renders = {i: b.render(i) for i in b.WORKERS}
    manifest = read(ROOT/'dist'/b.MANIFEST_NAME)
    require(manifest['source_files'] == {p: record(ROOT/p) for p in b.source_paths()}, 'Block-1 source closure changed after build')
    require(manifest['training_models'] == 40 and manifest['scientific_updates'] == 3840 and manifest['evaluation_models'] == 48
            and manifest['evaluation_forwards'] == 1152 and manifest['worker_count'] == 2 and manifest['pairing_handshake'] is False
            and manifest['effect_metrics_computed'] is False and manifest['local_audit_required_before_scoring'] is True
            and manifest['scientific_training_executed'] is False and manifest['colab_executed'] is False, 'Wrong block-1 budget or boundary')
    require(not set(renders[1]['keys']) & set(renders[2]['keys']) and len(set(renders[1]['keys']) | set(renders[2]['keys'])) == 8,
            'Worker world assignments overlap or omit worlds')
    require(all(not p.endswith('.safetensors') and not p.startswith(('evidence/', 'dist/', 'notebooks/')) for p in manifest['source_files']),
            'Results, weights or logs in the block-1 archive')
    tests = sorted(p for p in manifest['source_files'] if Path(p).match('scripts/test_real_exposure_*_v01.py'))
    require(tuple(tests) == TESTS, 'Missing or extra block-1 contract test files')
    artifacts = {}
    bundle = ROOT/'dist'/manifest['bundle']['file']
    require(record(bundle) == {k: manifest['bundle'][k] for k in ('bytes', 'sha256')}, 'Common block-1 ZIP differs')
    artifacts[str(bundle.relative_to(ROOT))] = record(bundle)
    for worker in b.WORKERS:
        row, x = manifest['workers'][str(worker)], renders[worker]
        require(row['execution_config'] == b.CONFIGS[worker] and row['execution_config_sha256'] == rt.CONFIG_HASHES[b.CONFIGS[worker]]
                == record(ROOT/b.CONFIGS[worker])['sha256'] and row['worlds'] == x['keys'], 'Worker config pin differs')
        require((row['training_models'], row['scientific_updates'], row['evaluation_models'], row['evaluation_forwards']) == (20, 1920, 24, 576),
                'Wrong worker budget')
        for key, folder in (('notebook', 'notebooks'), ('instructions', 'dist')):
            path = ROOT/folder/row[key]['file']
            require(record(path) == {k: row[key][k] for k in ('bytes', 'sha256')}, 'Worker release fingerprint differs')
            artifacts[str(path.relative_to(ROOT))] = record(path)
        notebook = read(ROOT/'notebooks'/b.NOTEBOOK_NAMES[worker])
        require(notebook == x['notebook'], 'Notebook differs from the reviewed renderer')
        cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
        require(len(cells) == 6 and all(c['execution_count'] is None and c['outputs'] == [] for c in cells), 'Notebook stages executed or missing')
        for cell in cells:
            ast.parse(''.join(cell['source']))
    artifacts['dist/'+b.MANIFEST_NAME] = record(ROOT/'dist'/b.MANIFEST_NAME)
    with zipfile.ZipFile(bundle) as z:
        for x in renders.values():
            b.validate_archive(z, manifest['zip_entries'], x['bootstrap'])
        require(set(z.namelist()) == set(manifest['zip_entries']), 'Extra or missing archive entries')
        require(json.loads(z.read(b.PREFIX+'SOURCE_CHECKSUMS.json')) == manifest['source_files'], 'Internal source manifest differs')
        for p, item in manifest['source_files'].items():
            require(manifest['zip_entries'][b.PREFIX+p] == item, 'Source/ZIP pin differs: '+p)
    return configs, provenance, manifest, bundle, artifacts, tests


def run_extracted_tests(bundle, scratch, tests, timeout):
    scratch = Path(scratch).absolute()
    require(not scratch.resolve().is_relative_to(ROOT.resolve()), 'Scratch directory must be outside the project')
    scratch.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(bundle) as z:
        z.extractall(scratch)
    project = scratch/'Pretraining_Exposure_Audit'
    expected = test_method_count(tests, project)
    proc = subprocess.run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'scripts', '-p', 'test_real_exposure_*_v01.py', '-v'],
                          cwd=project, text=True, capture_output=True, timeout=timeout)
    log = proc.stdout+proc.stderr
    count = re.search(r'Ran (\d+) tests?', log)
    return proc.returncode, log, expected, int(count.group(1)) if count else None, project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scratch', type=Path, required=True, help='New directory outside the project for the ZIP extraction')
    parser.add_argument('--timeout', type=int, default=170)
    args = parser.parse_args()
    require(not (ROOT/LOG).exists() and not (ROOT/RESULT).exists(), 'Release verification already recorded; refuse to overwrite')
    configs, provenance, manifest, bundle, artifacts, tests = verify_release()
    code, log, expected, ran, project = run_extracted_tests(bundle, args.scratch, tests, args.timeout)
    with (ROOT/LOG).open('x') as stream:
        stream.write('Artificial CPU arrays, ledgers, deliveries and local files only; no Colab, GPU or pretrained-model execution.\n'
                     f'Extracted from {bundle.name} into {project}\n'+log)
    require(code == 0, 'Extracted block-1 release tests failed; inspect '+LOG)
    require(ran == expected and expected >= 50, 'Unexpected block-1 test discovery')
    require('skipped=' not in log and 'expected failures=' not in log, 'Block-1 test skipped or expected to fail')
    artifacts[LOG] = record(ROOT/LOG)
    for p, item in manifest['source_files'].items():
        require(record(ROOT/p) == item, 'Block-1 source changed during release tests '+p)
    result = dict(status='passed_block1_offline_release_verification', verified_utc=datetime.now(timezone.utc).isoformat(),
        tests_passed=ran, test_files=list(tests), extracted_scratch_directory=str(project),
        tests_scope='Artificial arrays/ledgers/gates/deliveries, real frozen block-1 inputs, notebook stage functions and archive contracts; '
                    'no actual Colab, Drive, CUDA or pretrained-model execution',
        source_files=len(manifest['source_files']), frozen_execution_files={str(i): len(c['frozen_files']) for i, c in configs.items()},
        workers=2, training_models_planned=40, optimizer_updates_planned=3840, evaluation_models_planned=48, evaluation_forwards_planned=1152,
        pairing_handshake=False, scientific_models_executed=0, actual_cuda_execution=False, actual_colab_execution=False, drive_uploaded=False,
        local_provenance=provenance, bundle=manifest['bundle'], artifacts=artifacts, verifier_sha256=record(Path(__file__))['sha256'])
    with (ROOT/RESULT).open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('artifacts',)}, indent=2))


if __name__ == '__main__':
    main()
