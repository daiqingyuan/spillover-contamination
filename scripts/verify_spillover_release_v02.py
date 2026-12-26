"""Independent byte/ZIP inspection and isolated CPU release tests."""
import ast,hashlib,json,stat,subprocess,sys,tempfile,zipfile
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def require(x,m):
    if not x:raise RuntimeError(m)
def record(p):
    data=p.read_bytes();return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def main():
    out=ROOT/'evidence/SPILLOVER_PARALLEL_RELEASE_VERIFICATION_v02.json';require(not out.exists(),'Receipt already exists')
    baseline=json.loads((ROOT/'evidence/SPILLOVER_PARALLEL_BASELINE_v02.json').read_text())['sha256']
    for f,h in baseline.items():require(record(ROOT/f)['sha256']==h,'Prior frozen file changed '+f)
    deliveries=[];first_sources=None;first_zip=None;test_result=None
    for part in (1,2):
        mp=ROOT/f'dist/spillover_stress_bundle_manifest_v02_part{part}.json';m=json.loads(mp.read_text())
        require(m['part_id']==part and m['scientific_training_executed'] is False and m['colab_executed'] is False,'Build scope')
        cfg=ROOT/f'protocol/spillover_execution_v02_part{part}.json';c=json.loads(cfg.read_text())
        for f,expected in c['frozen_files'].items():require(record(ROOT/f)==expected,'Execution pin '+f)
        items={'manifest':record(mp)}
        for key,directory in [('bundle','dist'),('notebook','notebooks'),('instructions','dist')]:
            p=ROOT/directory/m[key]['file'];require(record(p)=={k:m[key][k] for k in ['bytes','sha256']},'Delivery bytes '+key);items[key]=record(p)
        nb=json.loads((ROOT/'notebooks'/m['notebook']['file']).read_text());code=[q for q in nb['cells'] if q['cell_type']=='code']
        require(len(code)==6,'Code cells');joined='\n'.join(''.join(q['source']) for q in code)
        for q in code:require(q['execution_count'] is None and q['outputs']==[],'Executed notebook');ast.parse(''.join(q['source']))
        for token in [f"PART_ID={part}",f'spillover_execution_v02_part{part}',"get('actual_total_evaluation_forwards')==960","get('prediction_shape')==[3,64,16]","get('final_factorial_analysis') is False"]:
            require(token in joined,'Missing stage contract '+token)
        require('parallel_handshake(' in joined and "'--parallel-binding'" in joined and 'bind_prior_part' not in joined and 'PART1_BINDING' not in joined,'Serial dependency or missing parallel guard')
        require("config['training_cells_in_part']" in joined and "config['world_count']" not in joined,'Bad config schema')
        zip_path=ROOT/'dist'/m['bundle']['file']
        with zipfile.ZipFile(zip_path) as z:
            infos=z.infolist();names=[i.filename for i in infos]
            require(len(names)==len(set(names)) and set(names)==set(m['zip_entries']),'ZIP roster')
            require(json.loads(z.read('Pretraining_Exposure_Audit/SOURCE_CHECKSUMS.json'))==m['source_files'],'Embedded source map')
            for info in infos:
                p=PurePosixPath(info.filename);require(not p.is_absolute() and '..' not in p.parts and '\\' not in info.filename and stat.S_ISREG(info.external_attr>>16),'Unsafe ZIP member')
                data=z.read(info);expected=m['zip_entries'][info.filename]
                require(len(data)==expected['bytes'] and hashlib.sha256(data).hexdigest()==expected['sha256'],'ZIP digest')
                relative='/'.join(p.parts[1:])
                if relative=='SOURCE_CHECKSUMS.json':continue
                require(data==(ROOT/relative).read_bytes(),'Stale ZIP source')
                require(not relative.endswith('.safetensors') and not relative.startswith('evidence/colab_'),'Prior model/results entered package')
                require(not relative.startswith('data/controlled/') or relative.startswith('data/controlled/spillover_stress_v01/'),'Old data entered package')
            if part==1:
                first_sources=m['source_files'];first_zip=record(zip_path)
                with tempfile.TemporaryDirectory(prefix='pea-stress-release-') as td:
                    z.extractall(td);project=Path(td).resolve()/'Pretraining_Exposure_Audit'
                    test=subprocess.run([sys.executable,'-m','unittest','discover','-s','scripts','-p','test*spillover*v02.py','-v'],cwd=project,capture_output=True,text=True,timeout=180)
                    log=test.stdout+test.stderr;(ROOT/'evidence/SPILLOVER_PARALLEL_RELEASE_TEST_LOG_v02.txt').write_text(log)
                    require(test.returncode==0,'Isolated tests failed; see log')
                    lines=[x for x in log.splitlines() if x.startswith('Ran ')];require(len(lines)==1,'Test count');test_result=lines[0]
                    require('skipped=' not in log,'Skipped test');require(not (project/'evidence/controlled_scientific').exists(),'Scientific execution by tests')
            else:require(m['source_files']==first_sources and record(zip_path)==first_zip,'Part source ZIPs are not byte-identical; require separate extraction tests')
        deliveries.append(dict(part=part,files=items,source_files=len(m['source_files']),zip_entries=len(names),execution_pins=len(c['frozen_files'])))
    for f,expected in first_sources.items():require(record(ROOT/f)==expected,'Source changed during tests')
    result=dict(status='passed_exact_parallel_two_part_delivery',created_utc=datetime.now(timezone.utc).isoformat(),prior_frozen_files_unchanged=len(baseline),
        deliveries=deliveries,common_source_archives_byte_identical=True,isolated_cpu_test_suite=test_result,all_twelve_code_cells_unexecuted_and_parsed=True,
        parallel_start_allowed=True,peer_training_completion_required=False,same_gpu_before_science=True,
        scientific_design_data_math_unchanged=True,independent_base_worlds=8,planned_training_arms=64,planned_optimizer_updates=6144,planned_evaluation_forwards=1920,
        tiny_random_cpu_interface_test_executed=True,pretrained_model_execution=False,scientific_training_executed=False,cuda_executed=False,colab_executed=False,
        effect_metrics_on_study_predictions_computed=False,test_log='evidence/SPILLOVER_PARALLEL_RELEASE_TEST_LOG_v02.txt')
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
