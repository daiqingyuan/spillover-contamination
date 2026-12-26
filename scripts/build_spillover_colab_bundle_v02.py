# Public copy (2026-12-23); the original, SHA-256 36e677edaf4de3888017e3006447bf6c4a6c69dbbe404b3b82c82d7b133596e0, is not part of this release.
# A remark on publication is removed; only such text is changed.
"""Two frozen Colab deliveries; no model or notebook execution."""
from pathlib import Path,PurePosixPath
import argparse,ast,hashlib,io,json,stat,zipfile
import build_confirmation_colab_bundle_v02 as template

ROOT=Path(__file__).resolve().parents[1]
PREFIX='Pretraining_Exposure_Audit/'
RUNNER='scripts/run_spillover_stress_v02.py'
AGGREGATOR='scripts/aggregate_spillover_stress_v02.py'
sha=lambda b:hashlib.sha256(b).hexdigest()

PART_BINDING=r'''
PART_ID=__PART__
def prevent_replay():
    patterns=['spillover_stress_v01_part*','spillover_stress_v02_part'+str(PART_ID)+'_*']
    for pattern in patterns:
        for p in (DRIVE_PROJECT/'runs').glob(pattern+'/backup_manifest.json'):
            if p.parent==REMOTE_RUN:continue
            previous=json.loads(p.read_text())
            if previous.get('scientific_stage_attempted') or previous.get('scientific_training_started'):
                raise RuntimeError('A scientific attempt already exists for this cohort/part. Preserve it for audit; do not mix versions or replay.')
prevent_replay()
'''

GPU_BINDING=r'''
# Both sessions wait only for static GPU/source readiness, never peer training.
if str(PROJECT_ROOT/'scripts') not in sys.path:sys.path.insert(0,str(PROJECT_ROOT/'scripts'))
from spillover_parallel_contract_v02 import handshake as parallel_handshake
PARALLEL_SOURCE_NAMES=['protocol/spillover_design_v01.json','protocol/spillover_execution_v02_part1.json',
    'protocol/spillover_execution_v02_part2.json','scripts/run_spillover_stress_v02.py',
    'scripts/aggregate_spillover_stress_v02.py','scripts/analyze_spillover_factorial_v02.py',
    'scripts/spillover_parallel_contract_v02.py']
PARALLEL_SOURCE={p:stream_hash(PROJECT_ROOT/p) for p in PARALLEL_SOURCE_NAMES}
ready={'schema':'spillover_parallel_ready_v02','part_id':PART_ID,'run_id':RUN_ID,
       'gpu':preflight['gpu'],'source_binding':PARALLEL_SOURCE,'science_started':False,
       'created_utc':datetime.now(timezone.utc).isoformat()}
try:
    prevent_replay()
    pair=parallel_handshake(DRIVE_PROJECT/'parallel_startup/spillover_stress_v02',ready,PARALLEL_SOURCE,
                           timeout_seconds=1200,poll_seconds=5)
    write_json(EVIDENCE/'parallel_pair_binding.json',pair)
    mirror_evidence(force_verify=True)
    print('两个会话的 GPU 和版本已匹配，可以并行执行。',flush=True)
except BaseException as exc:
    write_json(EVIDENCE/'parallel_startup_failure.json',{'status':'failed_before_science',
        'error_type':type(exc).__name__,'error_message':str(exc),'scientific_training_started':False})
    mirror_evidence(force_verify=True)
    raise
'''

def render(part):
    config=f'protocol/spillover_execution_v02_part{part}.json';c=json.loads((ROOT/config).read_text())
    config_sha=sha((ROOT/config).read_bytes());keys=sorted(c['world_order'])
    zip_name=f'pretraining_exposure_spillover_stress_v02_part{part}.zip'
    manifest_name=f'spillover_stress_bundle_manifest_v02_part{part}.json'
    notebook_name=f'08_colab_spillover_stress_v02_part{part}.ipynb'
    def adapt(s):
        for a,b in [(template.CONFIG,config),(template.RUNNER_PATH,RUNNER),(template.AGGREGATOR_PATH,AGGREGATOR),
            (template.ZIP_NAME,zip_name),(template.MANIFEST_NAME,manifest_name),
            ('confirmation_policy_v02_',f'spillover_stress_v02_part{part}_'),('confirmation_policy_v01_','spillover_stress_v01_'),
            ('confirmation_execution_v02',f'spillover_execution_v02_part{part}'),('confirmation_progress','spillover_progress'),
            ('confirmation_backup_failure','spillover_backup_failure'),('run_confirmation_batch','run_spillover_batch'),
            (template.CONFIG_SHA256,config_sha),
            ("EXPECTED_WORLD_KEYS=['world_'+str(i).zfill(2) for i in range(1,9)]",'EXPECTED_WORLD_KEYS='+repr(keys)),
            ('{p:16 for p in MODELS}','{p:24 for p in MODELS}'),("get('actual_total_evaluation_forwards')==640","get('actual_total_evaluation_forwards')==960"),
            ("get('actual_forward_calls')==16","get('actual_forward_calls')==24"),("get('independent_univariate_inputs')==128","get('independent_univariate_inputs')==192"),
            ("get('prediction_shape')==[2,64,16]","get('prediction_shape')==[3,64,16]"),("config['world_count']","config['training_cells_in_part']")]:s=s.replace(a,b)
        return s
    bootstrap=adapt(template.BOOTSTRAP)
    bootstrap=bootstrap.replace("summary.get('status')=='passed'",f"summary.get('part_id')=={part} and summary.get('per_cell_scores_only') is True and summary.get('final_factorial_analysis') is False and summary.get('status')=='passed'")
    bootstrap=bootstrap.replace("result.get('status')=='passed'", "result.get('status')=='passed' and result.get('parallel_pair_shared_sha256')==json.loads((EVIDENCE/'parallel_pair_binding.json').read_text())['shared_sha256']")
    bootstrap=bootstrap.replace("summary.get('status')=='passed'", "summary.get('status')=='passed' and summary.get('parallel_pair_shared_sha256')==json.loads((EVIDENCE/'parallel_pair_binding.json').read_text())['shared_sha256']")
    bootstrap+='\n'+PART_BINDING.replace('__PART__',str(part))+'\nmirror_evidence()\n'
    supervisor=adapt(template.SUPERVISOR)+'\n'+GPU_BINDING
    batch=adapt(template.BATCH).replace('Fresh-world validation completed; all 32 new weights and all eight worlds fully read back.',
        f'Spillover parallel Part {part} completed; all 32 weights and eight training cells fully read back. Final factorial analysis still requires both parts.')
    batch=batch.replace("'--gate-result',str(STARTUP/'result.json')","'--gate-result',str(STARTUP/'result.json'),'--parallel-binding',str(EVIDENCE/'parallel_pair_binding.json')")
    stages=[bootstrap,supervisor,'UV_BOOTSTRAP_CODE = '+repr(template.UV_BOOTSTRAP_CODE)+'\nCREATE_TRAINING_ENV_CODE = '+repr(template.CREATE_TRAINING_ENV_CODE)+'\n'+template.INSTALL,
        template.DOWNLOAD,template.GATE,batch]
    def md(s):return dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True))
    cells=[md(f'# 08 外溢压力测试并行v02 — Part {part}/2\n\n8 个独立基础世界的两因素测试。本部分为 4 个基础世界 × 两个 G 训练条件，共 32 个训练臂；两个时间条件共用权重。每模型评价 pre、独立未来、近重复未来，共 960 次 forward。独立重复数不能记为 8 个训练单元。\n\n本版本可同时运行两个独立会话，分别打开 Part 1 和 Part 2。选择 A100，两个部分必须保持同一个精确型号（40GB 或 80GB）。两边通过 GPU/版本预检后并行训练，不等待另一部分训练完成。宿主 Python 可不同，训练环境固定为独立 3.12.11。运行全部并授权 Drive。\n\n每部分约 3 小时，实际会波动；每部分新增权重约 15.23 GB，整轮建议 Drive 至少 40 GB 余量。每份使用一个全新会话；开头可能等待另一会话通过预检（最多20分钟），之后各自运行和回存。各自完成最终回存后可退出。失败后保留证据，不自动重跑。\n\n所有训练单元完成后才输出本部分分解；两部分全部完成并核验后，才能计算最终因子比较和压力激活判据。没有统计显著性保证。')]
    headings=['挂载 Drive 与核对发布包','检查 A100 及跨部分硬件一致性','建立固定训练环境','校验冻结 Synth 底座','执行两步工程门槛','运行本部分并完成最终回存']
    for i,(heading,source) in enumerate(zip(headings,stages),1):
        ast.parse(source);cells += [md(f'## {i}. {heading}'),dict(cell_type='code',metadata={},source=source.splitlines(keepends=True),execution_count=None,outputs=[])]
    cells.append(md(f'只有出现 **Spillover parallel Part {part} completed** 与完整回读成功提示才算本部分完成。另一部分可继续运行；两部分完整后统一核验分析。'))
    for i,cell in enumerate(cells):cell['id']=f'pea-stress-parallel-{part}-{i:02d}'
    notebook=dict(cells=cells,metadata={'accelerator':'GPU','colab':{'name':notebook_name,'provenance':[]},'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)
    return dict(config=config,config_sha=config_sha,keys=keys,zip_name=zip_name,manifest_name=manifest_name,notebook_name=notebook_name,
        notebook=notebook,bootstrap=bootstrap,supervisor=supervisor,batch=batch)

def source_paths():
    paths=set()
    for part in (1,2):
        cfg=f'protocol/spillover_execution_v02_part{part}.json';paths.add(cfg)
        c=json.loads((ROOT/cfg).read_text())
        for f,expected in c['frozen_files'].items():
            data=(ROOT/f).read_bytes()
            if {'bytes':len(data),'sha256':sha(data)}!=expected:raise RuntimeError('Frozen source changed '+f)
            paths.add(f)
    paths.update([RUNNER,AGGREGATOR,'scripts/analyze_spillover_factorial_v02.py','scripts/build_spillover_colab_bundle_v02.py'])
    # Frozen reference sources support the isolated AST invariance checks.
    paths.update(['scripts/run_spillover_stress_v01.py','scripts/analyze_spillover_factorial_v01.py'])
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'scripts').glob('test*spillover*v02.py'))
    todo=list(paths);seen=set()
    while todo:
        path=todo.pop()
        if path in seen or not path.endswith('.py'):continue
        seen.add(path)
        for node in ast.walk(ast.parse((ROOT/path).read_bytes())):
            names=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dep='scripts/'+name.split('.')[0]+'.py'
                if (ROOT/dep).is_file() and dep not in paths:paths.add(dep);todo.append(dep)
    if any(p.endswith('.safetensors') or p.startswith('evidence/colab_') or (p.startswith('data/controlled/') and not p.startswith('data/controlled/spillover_stress_v01/')) for p in paths):raise RuntimeError('Historical data or weights in bundle')
    return sorted(paths)

def validate_archive(archive,expected,bootstrap):
    node=next(n for n in ast.parse(bootstrap).body if isinstance(n,ast.FunctionDef) and n.name=='validate_archive')
    ns=dict(Path=Path,PurePosixPath=PurePosixPath,stat=stat,sha=sha)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<stress-archive-validator>','exec'),ns);ns['validate_archive'](archive,expected)

def build(part):
    x=render(part);contents={};sources={}
    for relative in source_paths():
        path=ROOT/relative
        if path.is_symlink() or not path.is_file():raise RuntimeError('Nonregular source')
        data=path.read_bytes();sources[relative]={'bytes':len(data),'sha256':sha(data)};contents[PREFIX+relative]=data
    contents[PREFIX+'SOURCE_CHECKSUMS.json']=(json.dumps(sources,sort_keys=True,indent=2)+'\n').encode()
    entries={n:{'bytes':len(b),'sha256':sha(b)} for n,b in contents.items()};buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,b in sorted(contents.items()):
            info=zipfile.ZipInfo(n,date_time=(2026,11,5,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=(stat.S_IFREG|0o644)<<16;z.writestr(info,b)
    payload=buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:validate_archive(z,entries,x['bootstrap'])
    notebook=(json.dumps(x['notebook'],ensure_ascii=False,indent=2)+'\n').encode()
    instructions=(f'外溢压力测试并行v02 Part {part}/2\n{ x["notebook_name"] }\n两个独立会话可以同时运行Part 1和Part 2。两边保持同一个精确A100型号，开头等待彼此GPU/版本预检，之后并行训练和独立回存。每部分32训练臂3072更新960评测forward，约3小时且会波动。两部分全部回存后才进行最终因子比较。每部分15.23GB权重，建议Drive至少40GB余量。失败保留，不重跑。\n').encode()
    names=[('bundle','dist',x['zip_name'],payload),('notebook','notebooks',x['notebook_name'],notebook),('instructions','dist',f'START_HERE_SPILLOVER_v02_part{part}.txt',instructions)]
    manifest=dict(part_id=part,scientific_training_executed=False,colab_executed=False,source_files=sources,zip_entries=entries,
        execution_config=x['config'],execution_config_sha256=x['config_sha'],independent_base_worlds_in_part=4,final_factorial_analysis=False)
    for key,folder,name,data in names:
        path=ROOT/folder/name
        with path.open('xb') as f:f.write(data)
        manifest[key]={'file':name,'bytes':len(data),'sha256':sha(data)}
    with (ROOT/'dist'/x['manifest_name']).open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
    return {'part':part,'source_files':len(sources),'zip_bytes':len(payload),'notebook':x['notebook_name']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part',type=int,choices=[1,2],required=True);a=p.parse_args();print(json.dumps(build(a.part)))
