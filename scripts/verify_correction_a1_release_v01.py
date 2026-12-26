"""Verify the complete A1 release and execute its contracts from an extracted ZIP.

No pretrained models, GPU computations, Colab runtime or cloud mutation.
"""
from datetime import datetime,timezone
from pathlib import Path
import ast,hashlib,json,re,subprocess,sys,tempfile,zipfile
import build_correction_a1_colab_v01 as b
import run_correction_a1_v01 as rt

ROOT=Path(__file__).resolve().parents[1]
def require(ok,message):
    if not ok:raise RuntimeError(message)
def record(path):
    data=Path(path).read_bytes();return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def main():
    baseline=json.loads((ROOT/'evidence/CORRECTION_A1_EXECUTION_BASELINE_v01.json').read_text())['sha256']
    for p,h in baseline.items():require(record(ROOT/p)['sha256']==h,'Prior artifact changed '+p)
    config=rt.validate_execution_config();render=b.render();manifest=json.loads((ROOT/'dist'/b.MANIFEST_NAME).read_text())
    require(manifest['execution_config_sha256']==rt.CONFIG_HASHES[b.CONFIG],'Execution pin differs')
    require(manifest['source_files']=={p:record(ROOT/p) for p in b.source_paths()},'Source closure changed')
    require(manifest['training_models']==24 and manifest['scientific_updates']==2304 and manifest['evaluation_forwards']==672
        and manifest['A2_included'] is False,'Wrong A1 budget')
    require(all(not p.endswith('.safetensors') and not p.startswith('evidence/') for p in manifest['source_files']),'Old weights/logs in archive')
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
    # Relocation is necessary: the release must not silently borrow workspace files.
    with tempfile.TemporaryDirectory(prefix='pea-a1-release-') as td:
        with zipfile.ZipFile(ROOT/'dist'/b.ZIP_NAME) as z:z.extractall(td)
        project=Path(td)/'Pretraining_Exposure_Audit'
        proc=subprocess.run([sys.executable,'-m','unittest','discover','-s','scripts','-p','test_correction_a1_*.py','-v'],cwd=project,text=True,capture_output=True,timeout=180)
        log=proc.stdout+proc.stderr
        logpath=ROOT/'evidence/CORRECTION_A1_RELEASE_TEST_LOG_v01.txt'
        with logpath.open('x') as f:f.write('Artificial CPU contracts and actual frozen-input/reference reads only; no pretrained or scientific model execution.\n'+log)
        require(proc.returncode==0,'Extracted release tests failed; inspect '+str(logpath))
        count=re.search(r'Ran (\d+) tests',log);require(count is not None and int(count.group(1))==42,'Unexpected test discovery')
        artifacts[str(logpath.relative_to(ROOT))]=record(logpath)
    for p,h in baseline.items():require(record(ROOT/p)['sha256']==h,'Prior artifact changed after tests '+p)
    for p,item in manifest['source_files'].items():require(record(ROOT/p)==item,'Release source changed after extraction tests')
    result=dict(status='passed_a1_offline_release_verification',verified_utc=datetime.now(timezone.utc).isoformat(),tests_passed=42,
        tests_scope='Artificial native arrays/ledgers, real frozen source archives, reference copy provenance, actual notebook entry and Drive-copy contract; no GPU or pretrained model execution',
        prior_frozen_files_preserved=len(baseline),source_files=len(manifest['source_files']),frozen_execution_files=len(config['frozen_files']),
        reused_source_base_worlds=1,new_base_worlds=0,new_worlds_generated=False,original_reference_prediction_arrays=14,
        training_models_planned=24,optimizer_updates_planned=2304,evaluation_models_planned=28,evaluation_forwards_planned=672,
        scientific_models_executed=0,actual_cuda_execution=False,actual_colab_execution=False,drive_uploaded=False,A2_included=False,A2_auto_started=False,
        failed_tolerance_still_saves_valid_completion=True,original_prediction_relabeling=False,reference_verification=record(ROOT/'evidence/CORRECTION_A1_INPUT_VERIFICATION_v01.json'),
        bundle=manifest['bundle'],artifacts=artifacts,source_files_manifest=manifest['source_files'],verifier_sha256=record(Path(__file__))['sha256'])
    with (ROOT/'evidence/CORRECTION_A1_RELEASE_VERIFICATION_v01.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_files_manifest','artifacts']},indent=2))
if __name__=='__main__':main()
