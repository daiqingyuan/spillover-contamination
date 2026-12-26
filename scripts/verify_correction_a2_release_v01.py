"""Verify complete A2 release contracts again from an independently extracted ZIP.

No pretrained model, scientific training, GPU, Colab or cloud mutation.
"""
from datetime import datetime,timezone
from pathlib import Path
import ast,hashlib,json,re,subprocess,sys,tempfile,zipfile
import build_correction_a2_colab_v01 as b
import run_correction_a2_v01 as rt

ROOT=Path(__file__).resolve().parents[1]
def require(ok,message):
    if not ok:raise RuntimeError(message)
def record(path):
    data=Path(path).read_bytes();return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def test_method_count(paths):
    return sum(sum(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name.startswith('test_')
        for c in ast.parse((ROOT/p).read_bytes()).body if isinstance(c,ast.ClassDef) for n in c.body) for p in paths)
def main():
    baseline=json.loads((ROOT/'evidence/CORRECTION_A2_EXECUTION_BASELINE_v01.json').read_text())['sha256']
    for p,h in baseline.items():require(record(ROOT/p)['sha256']==h,'Prior artifact changed '+p)
    config=rt.validate_execution_config();render=b.render();manifest=json.loads((ROOT/'dist'/b.MANIFEST_NAME).read_text())
    require(manifest['execution_config_sha256']==rt.CONFIG_HASHES[b.CONFIG],'Execution pin differs')
    require(manifest['source_files']=={p:record(ROOT/p) for p in b.source_paths()},'Source closure changed')
    require(manifest['training_models']==12 and manifest['scientific_updates']==1152 and manifest['evaluation_models']==14
        and manifest['evaluation_forwards']==336 and manifest['stage_B_included'] is False
        and manifest['seed_sensitivity_gate_applied'] is False,'Wrong A2 budget/interpretation')
    require(all(not p.endswith('.safetensors') and not p.startswith('evidence/') for p in manifest['source_files']),'Old weights/logs in archive')
    required_tests={'scripts/test_correction_a2_runtime_v01.py','scripts/test_correction_a2_aggregate_v01.py','scripts/test_correction_a2_bundle_v01.py'}
    test_sources={p for p in manifest['source_files'] if Path(p).match('scripts/test_correction_a2_*.py')}
    require(test_sources==required_tests,'Wrong release test population')
    expected_tests=test_method_count(sorted(test_sources));require(expected_tests>=25,'Incomplete contract tests')
    admission=json.loads((ROOT/config['A1_admission']['path']).read_text())
    require(admission['A1_engineering_gate_passed'] is True and admission['A1_primary_rows']==180
        and admission['A1_maximum_primary_loss_rms']==0,'A1 admission failed')
    for item in admission['files'].values():require(record(ROOT/item['path'])=={k:item[k] for k in ('bytes','sha256')},'A1 admission copy changed')
    artifacts={}
    for key,folder in [('bundle','dist'),('notebook','notebooks'),('instructions','dist')]:
        item=manifest[key];p=ROOT/folder/item['file'];require(record(p)=={k:item[k] for k in ('bytes','sha256')},'Release fingerprint differs')
        artifacts[str(p.relative_to(ROOT))]=record(p)
    artifacts['dist/'+b.MANIFEST_NAME]=record(ROOT/'dist'/b.MANIFEST_NAME)
    notebook=json.loads((ROOT/'notebooks'/b.NOTEBOOK_NAME).read_text());require(notebook==render['notebook'],'Notebook source differs from reviewed builder')
    cells=[c for c in notebook['cells'] if c['cell_type']=='code'];require(len(cells)==6,'Notebook stage count')
    for c in cells:
        require(c['execution_count'] is None and c['outputs']==[],'Notebook already executed');ast.parse(''.join(c['source']))
    with zipfile.ZipFile(ROOT/'dist'/b.ZIP_NAME) as z:
        b.validate_archive(z,manifest['zip_entries'],render['bootstrap'])
        require(set(z.namelist())==set(manifest['zip_entries']),'Extra/missing ZIP entries')
        for name,item in manifest['zip_entries'].items():
            data=z.read(name);require(dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())==item,'ZIP entry corrupted '+name)
        require(json.loads(z.read(b.PREFIX+'SOURCE_CHECKSUMS.json'))==manifest['source_files'],'Inner source manifest differs')
        for p,item in manifest['source_files'].items():require(manifest['zip_entries'][b.PREFIX+p]==item,'ZIP/source pin differs')
    with tempfile.TemporaryDirectory(prefix='pea-a2-release-') as td:
        with zipfile.ZipFile(ROOT/'dist'/b.ZIP_NAME) as z:z.extractall(td)
        project=Path(td)/'Pretraining_Exposure_Audit'
        proc=subprocess.run([sys.executable,'-m','unittest','discover','-s','scripts','-p','test_correction_a2_*.py','-v'],cwd=project,text=True,capture_output=True,timeout=180)
        log=proc.stdout+proc.stderr
        logpath=ROOT/'evidence/CORRECTION_A2_RELEASE_TEST_LOG_v01.txt'
        with logpath.open('x') as f:f.write('Artificial CPU contracts and actual frozen-input/reference/admission reads only; no pretrained or scientific model execution.\n'+log)
        require(proc.returncode==0,'Extracted release tests failed; inspect '+str(logpath))
        count=re.search(r'Ran (\d+) tests',log);require(count is not None and int(count.group(1))==expected_tests,'Unexpected test discovery')
        require('skipped=' not in log and 'expected failures=' not in log,'A release test was skipped or expected to fail')
        artifacts[str(logpath.relative_to(ROOT))]=record(logpath)
    for p,h in baseline.items():require(record(ROOT/p)['sha256']==h,'Prior artifact changed after tests '+p)
    for p,item in manifest['source_files'].items():require(record(ROOT/p)==item,'Release source changed after extraction tests')
    result=dict(status='passed_a2_offline_release_verification',verified_utc=datetime.now(timezone.utc).isoformat(),tests_passed=expected_tests,
        tests_scope='Artificial arrays/ledgers and real frozen inputs, original-reference/A1-admission binding, actual notebook entry and Drive-copy contract; no GPU or pretrained model execution',
        prior_frozen_files_preserved=len(baseline),source_files=len(manifest['source_files']),frozen_execution_files=len(config['frozen_files']),
        reused_source_base_worlds=1,new_base_worlds=0,new_worlds_generated=False,original_reference_prediction_arrays=14,
        training_models_planned=12,optimizer_updates_planned=1152,evaluation_models_planned=14,evaluation_forwards_planned=336,
        scientific_models_executed=0,actual_cuda_execution=False,actual_colab_execution=False,drive_uploaded=False,stage_B_included=False,
        seed_sensitivity_gate_applied=False,original_prediction_relabeling=False,
        A1_admission=record(ROOT/config['A1_admission']['path']),reference_verification=record(ROOT/'evidence/CORRECTION_A2_INPUT_VERIFICATION_v01.json'),
        bundle=manifest['bundle'],artifacts=artifacts,source_files_manifest=manifest['source_files'],verifier_sha256=record(Path(__file__))['sha256'])
    with (ROOT/'evidence/CORRECTION_A2_RELEASE_VERIFICATION_v01.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_files_manifest','artifacts']},indent=2))
if __name__=='__main__':main()
