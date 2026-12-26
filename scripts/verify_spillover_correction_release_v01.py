"""Offline release verification; no pretrained models, Colab or cloud writes."""
import ast
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import build_spillover_correction_colab_v01 as b
import run_spillover_correction_v01 as r
from spillover_correction_observable_v01 import require,record,write_new

ROOT=Path(__file__).resolve().parents[1]

def verify():
    baseline=json.loads((ROOT/'evidence/SPILLOVER_CORRECTION_EXECUTION_BASELINE_v01.json').read_text())['sha256']
    for p,h in baseline.items():require(record(ROOT/p)['sha256']==h,'Protected prior artifact changed: '+p)
    data=json.loads((ROOT/r.DATA/'manifest.json').read_text())
    design=json.loads((ROOT/r.DESIGN).read_text())
    require(len(data['files'])==240 and len(design['worlds'])==8 and data['planned_training_arms']==72
        and data['planned_optimizer_updates']==6912,'Wrong release dimensions')
    logs={};manifests=[];bundles=[];artifacts={}
    for part in (1,2):
        x=b.render(part);m=json.loads((ROOT/'dist'/x['manifest_name']).read_text());manifests.append(m)
        require(m['execution_config_sha256']==r.CONFIG_HASHES[x['config']],'Runner config pin differs')
        require(m['source_files']=={p:record(ROOT/p) for p in b.source_paths()},'Bundle source closure differs')
        for k,folder in [('bundle','dist'),('notebook','notebooks'),('instructions','dist')]:
            item=m[k];path=ROOT/folder/item['file'];require(record(path)=={n:item[n] for n in ('bytes','sha256')},'Release byte mismatch')
            artifacts[str(path.relative_to(ROOT))]=record(path)
        artifacts['dist/'+x['manifest_name']]=record(ROOT/'dist'/x['manifest_name'])
        notebook=json.loads((ROOT/'notebooks'/x['notebook_name']).read_text());require(notebook==x['notebook'],'Notebook differs from reviewed generator')
        cells=[c for c in notebook['cells'] if c['cell_type']=='code'];require(len(cells)==6,'Wrong notebook stage count')
        for cell in cells:
            require(cell['execution_count'] is None and cell['outputs']==[],'Notebook already executed');ast.parse(''.join(cell['source']))
        with zipfile.ZipFile(ROOT/'dist'/x['zip_name']) as z:
            b.validate_archive(z,m['zip_entries'],x['bootstrap'])
            require(set(z.namelist())==set(m['zip_entries']),'Archive extra/missing entries')
            for n,item in m['zip_entries'].items():
                payload=z.read(n);require(len(payload)==item['bytes'] and hashlib.sha256(payload).hexdigest()==item['sha256'],'ZIP entry mismatch')
            for p,item in m['source_files'].items():require(m['zip_entries'][b.PREFIX+p]==item,'Source/ZIP checksum mismatch')
            require(json.loads(z.read(b.PREFIX+'SOURCE_CHECKSUMS.json'))==m['source_files'],'Inner manifest differs')
        bundles.append(m['bundle']['sha256'])
    require(bundles[0]==bundles[1] and manifests[0]['source_files']==manifests[1]['source_files'],'Parts do not share exact scientific code and inputs')
    # Relocated archive test catches undeclared local import/data dependencies.
    with tempfile.TemporaryDirectory(prefix='pea-correction-release-') as td:
        with zipfile.ZipFile(ROOT/'dist'/manifests[0]['bundle']['file']) as z:z.extractall(td)
        project=Path(td)/'Pretraining_Exposure_Audit'
        cmd=[sys.executable,'-m','unittest','discover','-s','scripts','-p','test_spillover_correction_*v01.py','-v']
        proc=subprocess.run(cmd,cwd=project,text=True,capture_output=True,timeout=180)
        log=proc.stdout+proc.stderr
        logpath=ROOT/'evidence/SPILLOVER_CORRECTION_RELEASE_TEST_LOG_v01.txt'
        with logpath.open('x') as f:f.write('Only artificial temporary fixtures and a random tiny CPU model; no scientific checkpoint execution.\n'+log)
        require(proc.returncode==0,'Extracted release tests failed; see '+str(logpath))
        require('Ran 67 tests' in log,'Unexpected test discovery count')
        logs[str(logpath.relative_to(ROOT))]=record(logpath)
    for p,h in baseline.items():require(record(ROOT/p)['sha256']==h,'Protected artifact changed during tests: '+p)
    for p,item in manifests[0]['source_files'].items():require(record(ROOT/p)==item,'Source changed during verification')
    return dict(status='passed_offline_release_verification',verified_utc=datetime.now(timezone.utc).isoformat(),
        prior_frozen_files_preserved=len(baseline),tests_passed=67,tests_scope='Temporary artificial contracts, real candidate/reference file I/O and a random one-layer CPU model; no scientific pretrained model execution',
        data_payload_files=240,independent_base_worlds=4,dependent_training_cells=8,new_trained_models_planned=72,
        scientific_updates_planned=6912,scientific_updates_executed=0,actual_colab_execution=False,actual_cuda_execution=False,
        drive_uploaded=False,parts=2,execution_order=[1,2],new_input_verification=record(ROOT/'evidence/SPILLOVER_CORRECTION_INPUT_VERIFICATION_v01.json'),
        identical_part_scientific_archives=True,source_files=len(manifests[0]['source_files']),
        archive_sha256=bundles[0],source_files_manifest=manifests[0]['source_files'],artifacts=artifacts,test_logs=logs)

if __name__=='__main__':
    value=verify();write_new(ROOT/'evidence/SPILLOVER_CORRECTION_RELEASE_VERIFICATION_v01.json',value)
    print(json.dumps({k:v for k,v in value.items() if k not in ['source_files_manifest','artifacts','test_logs']},indent=2))
