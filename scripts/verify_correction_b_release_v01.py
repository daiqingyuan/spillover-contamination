"""Verify both B notebooks/common archive and rerun CPU contracts after relocation."""
from datetime import datetime,timezone
from pathlib import Path
import ast,hashlib,json,re,subprocess,sys,tempfile,zipfile
import build_correction_b_colab_v01 as b
import run_correction_b_v01 as rt

ROOT=Path(__file__).resolve().parents[1]
def require(ok,message):
    if not ok:raise RuntimeError(message)
def record(path):
    payload=Path(path).read_bytes();return {'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
def test_method_count(paths):
    return sum(sum(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name.startswith('test_')
        for c in ast.parse((ROOT/p).read_bytes()).body if isinstance(c,ast.ClassDef) for n in c.body) for p in paths)
def main():
    baseline=json.loads((ROOT/'evidence/CORRECTION_B_EXECUTION_BASELINE_v01.json').read_text())['sha256']
    for p,h in baseline.items():require(record(ROOT/p)['sha256']==h,'Prior artifact changed '+p)
    configs={i:rt.validate_execution_config(ROOT/b.CONFIGS[i]) for i in (1,2)}
    renders={i:b.render(i) for i in (1,2)}
    manifest=json.loads((ROOT/'dist'/b.MANIFEST_NAME).read_text())
    require(manifest['source_files']=={p:record(ROOT/p) for p in b.source_paths()},'B source closure changed')
    require(manifest['training_models']==96 and manifest['scientific_updates']==9216
        and manifest['evaluation_models']==108 and manifest['evaluation_forwards']==2592
        and manifest['worker_count']==2 and manifest['diagnostic_metrics_computed'] is False
        and manifest['local_audit_required_before_diagnostics'] is True,'Wrong B total budget/scoring boundary')
    require(set(manifest['workers'])=={'1','2'},'Wrong workers')
    require(not set(renders[1]['keys'])&set(renders[2]['keys']) and len(set(renders[1]['keys'])|set(renders[2]['keys']))==12,
        'B worker job identities overlap or omit cells')
    require(all(not p.endswith('.safetensors') and not p.startswith(('evidence/','data/a1_reference_v01/')) for p in manifest['source_files']),
        'Historical predictions/weights/logs in B archive')
    test_sources={p for p in manifest['source_files'] if Path(p).match('scripts/test_correction_b_*.py')}
    require(test_sources=={'scripts/test_correction_b_runtime_v01.py','scripts/test_correction_b_bundle_v01.py',
        'scripts/test_correction_b_scoring_v01.py','scripts/test_correction_b_analysis_v01.py'},'Missing/extra B contract test families')
    expected_tests=test_method_count(sorted(test_sources));require(expected_tests>=35,'Incomplete B contracts')
    artifacts={};item=manifest['bundle'];bundle_path=ROOT/'dist'/item['file']
    require(record(bundle_path)=={k:item[k] for k in ('bytes','sha256')},'Common B ZIP differs')
    artifacts[str(bundle_path.relative_to(ROOT))]=record(bundle_path)
    for worker,config in configs.items():
        row=manifest['workers'][str(worker)];render=renders[worker]
        require(row['execution_config']==b.CONFIGS[worker]
            and row['execution_config_sha256']==rt.CONFIG_HASHES[b.CONFIGS[worker]]==record(ROOT/b.CONFIGS[worker])['sha256'],
            'Worker config pin differs')
        require(row['training_models']==48 and row['scientific_updates']==4608
            and row['evaluation_models']==54 and row['evaluation_forwards']==1296,'Wrong worker budget')
        for key,folder in [('notebook','notebooks'),('instructions','dist')]:
            item=row[key];p=ROOT/folder/item['file'];require(record(p)=={k:item[k] for k in ('bytes','sha256')},'Worker release fingerprint differs')
            artifacts[str(p.relative_to(ROOT))]=record(p)
        notebook=json.loads((ROOT/'notebooks'/b.NOTEBOOK_NAMES[worker]).read_text());require(notebook==render['notebook'],'Notebook differs from reviewed renderer')
        cells=[c for c in notebook['cells'] if c['cell_type']=='code'];require(len(cells)==7,'Worker needs seven code stages including mutual engineering binding')
        for cell in cells:
            require(cell['execution_count'] is None and cell['outputs']==[],'Worker notebook already executed');ast.parse(''.join(cell['source']))
        admission=json.loads((ROOT/config['admission']['path']).read_text())
        require(admission['status']=='passed_A1_A2_audits_admit_fixed_composition_B' and len(admission['files'])==6,'B prerequisites missing')
        for item in admission['files'].values():require(record(ROOT/item['path'])=={k:item[k] for k in ('bytes','sha256')},'B admission audit copy differs')
    artifacts['dist/'+b.MANIFEST_NAME]=record(ROOT/'dist'/b.MANIFEST_NAME)
    with zipfile.ZipFile(bundle_path) as z:
        for render in renders.values():b.validate_archive(z,manifest['zip_entries'],render['bootstrap'])
        require(set(z.namelist())==set(manifest['zip_entries']),'Extra/missing B archive entries')
        require(json.loads(z.read(b.PREFIX+'SOURCE_CHECKSUMS.json'))==manifest['source_files'],'Internal source manifest differs')
        for p,item in manifest['source_files'].items():require(manifest['zip_entries'][b.PREFIX+p]==item,'B source/ZIP pin differs')
    with tempfile.TemporaryDirectory(prefix='pea-b-release-') as td:
        with zipfile.ZipFile(bundle_path) as z:z.extractall(td)
        project=Path(td)/'Pretraining_Exposure_Audit'
        proc=subprocess.run([sys.executable,'-m','unittest','discover','-s','scripts','-p','test_correction_b_*.py','-v'],cwd=project,
            text=True,capture_output=True,timeout=240)
        log=proc.stdout+proc.stderr;logpath=ROOT/'evidence/CORRECTION_B_RELEASE_TEST_LOG_v01.txt'
        with logpath.open('x') as f:f.write('Artificial CPU arrays/ledgers/two-thread local-file startup only; no Colab, GPU or pretrained model execution.\n'+log)
        require(proc.returncode==0,'Extracted B release tests failed; inspect '+str(logpath))
        count=re.search(r'Ran (\d+) tests',log);require(count is not None and int(count.group(1))==expected_tests,'Unexpected B test discovery')
        require('skipped=' not in log and 'expected failures=' not in log,'B test skipped or expected to fail')
        artifacts[str(logpath.relative_to(ROOT))]=record(logpath)
    for p,h in baseline.items():require(record(ROOT/p)['sha256']==h,'Prior artifact changed after B release tests '+p)
    for p,item in manifest['source_files'].items():require(record(ROOT/p)==item,'B source changed after release tests '+p)
    result=dict(status='passed_B_parallel_offline_release_verification',verified_utc=datetime.now(timezone.utc).isoformat(),
        tests_passed=expected_tests,tests_scope='Artificial native arrays/ledgers, pinned B source inputs, A1/A2 prerequisite copies, real notebook entry and two-thread local-filesystem mutual startup/readback contracts; no actual dual-Colab or pretrained/GPU execution',
        prior_frozen_files_preserved=len(baseline),source_files=len(manifest['source_files']),
        frozen_execution_files={str(i):len(c['frozen_files']) for i,c in configs.items()},workers=2,training_models_planned=96,
        optimizer_updates_planned=9216,evaluation_models_planned=108,evaluation_forwards_planned=2592,new_independent_base_worlds=0,
        scientific_models_executed=0,actual_cuda_execution=False,actual_colab_execution=False,actual_parallel_colab_verified=False,
        drive_uploaded=False,worker_job_overlap=False,shared_mutable_startup_file=False,drive_transaction_lock_claimed=False,
        scoring_deferred_until_both_workers_locally_validated=True,partial_worker_diagnostics_computed=False,
        original_efficacy_gate_unchanged=True,source_reference_verification=record(ROOT/'evidence/CORRECTION_B_INPUT_VERIFICATION_v01.json'),
        bundle=manifest['bundle'],artifacts=artifacts,source_files_manifest=manifest['source_files'],verifier_sha256=record(Path(__file__))['sha256'])
    with (ROOT/'evidence/CORRECTION_B_RELEASE_VERIFICATION_v01.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('artifacts','source_files_manifest')},indent=2))
if __name__=='__main__':main()
