# Public copy (2026-12-23); the original, SHA-256 d9cf92ea532b75c005a4f19685cacf8a26f2e8aead3db9e249ebe78bc3b6d23f, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Single serial A2 delivery; generate artifacts without executing Colab or models."""
from pathlib import Path, PurePosixPath
import argparse, ast, hashlib, io, json, stat, zipfile
import build_confirmation_colab_bundle_v02 as template

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'Pretraining_Exposure_Audit/'
CONFIG = 'protocol/correction_a2_execution_v01.json'
RUNNER = 'scripts/run_correction_a2_v01.py'
AGGREGATOR = 'scripts/aggregate_correction_a2_v01.py'
ZIP_NAME = 'pretraining_exposure_correction_a2_v01.zip'
MANIFEST_NAME = 'correction_a2_bundle_manifest_v01.json'
NOTEBOOK_NAME = '11_colab_correction_a2_v01.ipynb'
INSTRUCTIONS_NAME = 'START_HERE_CORRECTION_A2_v01.txt'
ARMS = ('C','E_original','E_complement','E_P0','E_block','E_block_complement')
KEYS = ('seed2_G0','seed2_G1')
sha = lambda b: hashlib.sha256(b).hexdigest()

COMPLETION = r'''
_WORLD_READBACK={}
EXPECTED_WORLD_KEYS=__KEYS__
ARMS=__ARMS__
MODELS=['F']+ARMS
ALLOWED_GPUS=('NVIDIA A100-SXM4-80GB',)
REQUIRED_DRIVER='580.82.07'

def bound_batch_gpu():
    static=json.loads((EVIDENCE/'preinstall_environment.json').read_text())
    gate=json.loads((STARTUP/'result.json').read_text())
    name=gate.get('platform',{}).get('cuda_device_name')
    drivers=gate.get('cuda_device_probe',{}).get('driver_versions',[])
    if not (static.get('status')=='passed_static_gate' and gate.get('status')=='passed'
        and name in ALLOWED_GPUS and static.get('gpu')==name and static.get('driver')==REQUIRED_DRIVER
        and drivers==[REQUIRED_DRIVER]):
        raise RuntimeError('A2 static and fresh engineering checks must retain A100-SXM4-80GB and driver 580.82.07')
    return name

def expected_cell(world_key):
    config=json.loads((PROJECT_ROOT/__CONFIG__).read_text())
    rows=[w for w in config['worlds'] if w['world_key']==world_key]
    if len(rows)!=1:raise RuntimeError('Unknown or duplicate seed-sensitivity cell')
    return rows[0]

def world_completion(world_key):
    directory=SCIENTIFIC/world_key;path=directory/'completion.json'
    if not path.is_file():return False
    result=json.loads(path.read_text());cell=expected_cell(world_key)
    if not (result.get('status')=='passed' and result.get('world_key')==world_key
        and result.get('world_id')==cell['world_id'] and result.get('source_world_id')==cell['source_world_id']
        and result.get('source_world_key')==cell['source_world_key'] and result.get('repeat_id')==cell['repeat_id']
        and result.get('batch_run_id')==RUN_ID and result.get('new_generated_world') is False
        and result.get('batch_gpu_name')==bound_batch_gpu()
        and result.get('execution_config_sha256')==stream_hash(PROJECT_ROOT/__CONFIG__)
        and result.get('runner_sha256')==stream_hash(PROJECT_ROOT/__RUNNER__)
        and result.get('aggregator_sha256')==stream_hash(PROJECT_ROOT/__AGGREGATOR__)
        and result.get('new_policy_count')==6 and result.get('evaluation_model_count')==7
        and result.get('actual_optimizer_updates_per_policy')=={p:96 for p in ARMS}
        and result.get('actual_evaluation_forwards_per_model')=={p:24 for p in MODELS}
        and result.get('independent_validation_design') is False and result.get('development_only') is True
        and result.get('statistical_confirmation_claimed') is False and result.get('effect_metrics_computed') is False
        and result.get('scoring_deferred_until_all_a2_cells_validated') is True
        and result.get('model_predictions_saved') is True and result.get('final_model_weights_saved') is True):return False
    required=[directory/'arms'/p/'final_model/model.safetensors' for p in ARMS]
    required += [directory/'evaluation'/p/name for p in MODELS for name in
        ['result.json','predictions.npz','prediction_audit.json','evaluation_model_state.json']]
    return all(p.is_file() and p.stat().st_size>0 for p in required)

def final_batch_completion(complete):
    path=SCIENTIFIC/'batch_result.json'
    if not path.is_file() or sorted(complete)!=EXPECTED_WORLD_KEYS:return False
    summary=json.loads(path.read_text())
    if not (summary.get('status')=='passed' and summary.get('world_count')==summary.get('completed_worlds')==2
        and summary.get('batch_run_id')==RUN_ID and summary.get('new_policy_count')==12
        and summary.get('evaluation_model_count')==14 and summary.get('batch_gpu_name')==bound_batch_gpu()
        and summary.get('actual_total_optimizer_updates')==1152 and summary.get('actual_total_evaluation_forwards')==336
        and summary.get('independent_validation_design') is False and summary.get('development_only') is True
        and summary.get('statistical_confirmation_claimed') is False and summary.get('effect_metrics_computed') is False
        and summary.get('comparison_metrics_computed') is True
        and summary.get('all_a2_cells_validated_before_scoring') is True
        and summary.get('reference_arrays')==14 and summary.get('new_prediction_arrays')==14
        and summary.get('original_reference_read_only') is True
        and summary.get('seed_sensitivity_gate_applied') is False
        and summary.get('descriptive_rows')==420 and summary.get('primary_sensitivity_rows')==60
        and summary.get('finite_policy_contrasts_computed') is True
        and 'engineering_gate_passed' not in summary
        and summary.get('execution_config_sha256')==stream_hash(PROJECT_ROOT/__CONFIG__)
        and summary.get('runner_sha256')==stream_hash(PROJECT_ROOT/__RUNNER__)
        and summary.get('aggregator_sha256')==stream_hash(PROJECT_ROOT/__AGGREGATOR__)):return False
    comparison_table=SCIENTIFIC/'seed_comparisons.csv'
    if not comparison_table.is_file():return False
    if summary.get('comparison_table')!={'bytes':comparison_table.stat().st_size,'sha256':stream_hash(comparison_table)}:return False
    reference=PROJECT_ROOT/'data/a1_reference_v01/manifest.json'
    if summary.get('reference_manifest')!={'bytes':reference.stat().st_size,'sha256':stream_hash(reference)}:return False
    tables=summary.get('diagnostic_tables',{})
    if set(tables)!={'policy_contrasts.csv','policy_seed_changes.csv','p0_state_slices.csv','p0_state_seed_changes.csv'}:return False
    for name,item in tables.items():
        path=SCIENTIFIC/name
        if not path.is_file() or item!={'bytes':path.stat().st_size,'sha256':stream_hash(path)}:return False
    if sorted(w.get('world_key','') for w in summary.get('worlds',[]))!=EXPECTED_WORLD_KEYS:return False
    for world in summary['worlds']:
        if world.get('batch_gpu_name')!=summary['batch_gpu_name']:return False
        path=SCIENTIFIC/world['world_key']/'result.json'
        if not path.is_file() or json.loads(path.read_text())!=world:return False
        if world.get('all_a2_cells_validated_before_scoring') is not True:return False
    # Any finite cross-seed sensitivity is an observation to save, not an
    # engineering-tolerance failure. This experiment cannot start stage B.
    return True
'''

REPLAY_GUARD = r'''

def validate_a1_admission():
    config=json.loads((PROJECT_ROOT/'protocol/correction_a2_execution_v01.json').read_text())
    pin=config['A1_admission'];relative=pin['path']
    expected={k:pin[k] for k in ('bytes','sha256')}
    def load_bound(relative,expected):
        if relative not in source_manifest or source_manifest[relative]!=expected:
            raise RuntimeError('A1 admission source binding differs')
        payload=(PROJECT_ROOT/relative).read_bytes()
        if {'bytes':len(payload),'sha256':sha(payload)}!=expected:
            raise RuntimeError('A1 admission file changed')
        return json.loads(payload)
    admission=load_bound(relative,expected)
    if not (admission.get('status')=='audited_A1_pass_admits_A2_preparation'
        and admission.get('A1_engineering_gate_passed') is True and admission.get('A1_primary_rows')==180
        and admission.get('A1_maximum_primary_loss_rms')==0 and admission.get('source_base_world')=='base_02'
        and set(admission.get('files',{}))=={'integrity','arithmetic','download','verification'}):
        raise RuntimeError('A1 audited admission criterion is absent or failed')
    records={}
    for role,item in admission['files'].items():
        if not item['path'].startswith('data/a2_admission_v01/'):
            raise RuntimeError('A1 admission payload outside frozen copy directory')
        records[role]=load_bound(item['path'],{k:item[k] for k in ('bytes','sha256')})
    if not (records['integrity'].get('status','').startswith('passed_')
        and records['arithmetic'].get('audit_passed') is True
        and records['arithmetic'].get('engineering_gate_passed') is True
        and records['arithmetic'].get('maximum_primary_loss_rms')==0
        and records['download'].get('manifest_stable_during_local_audit') is True
        and records['verification'].get('status')=='passed_completed_A1_result_audit'):
        raise RuntimeError('A1 independent audit records do not establish admission')
    return {'path':relative,'record':expected,'copied_audit_files':admission['files'],
        'source_run_id':admission['source_run_id'],'verified':True,
        'scope':'Frozen A1 audit records admit A2; they are not new A2 observations'}

def refuse_scientific_replay():
    for p in (DRIVE_PROJECT/'runs').glob('correction_a2_v01_*/backup_manifest.json'):
        if p.parent==REMOTE_RUN:continue
        prior=json.loads(p.read_text())
        if prior.get('scientific_stage_attempted') or prior.get('scientific_training_started'):
            raise RuntimeError('This frozen A2 was already scientifically attempted. Preserve the record and request an audit instead of replaying.')
refuse_scientific_replay()
reference_path='data/a1_reference_v01/manifest.json'
if reference_path not in source_manifest:raise RuntimeError('Frozen original-reference manifest is absent from the release')
reference_bytes=(PROJECT_ROOT/reference_path).read_bytes()
if {'bytes':len(reference_bytes),'sha256':sha(reference_bytes)}!=source_manifest[reference_path]:
    raise RuntimeError('Original-reference manifest fingerprint differs')
write_json(EVIDENCE/'reference_package_binding.json',{'path':reference_path,'record':source_manifest[reference_path],
    'scope':'Packaged audited original predictions are comparison references only, never new training results'})
a1_binding=validate_a1_admission()
write_json(EVIDENCE/'A1_admission_binding.json',a1_binding)
mirror_evidence()
'''

def adapt(source, config_sha):
    pairs=[(template.CONFIG,CONFIG),(template.RUNNER_PATH,RUNNER),(template.AGGREGATOR_PATH,AGGREGATOR),
        (template.ZIP_NAME,ZIP_NAME),(template.MANIFEST_NAME,MANIFEST_NAME),
        ('confirmation_policy_v02_','correction_a2_v01_'),
        (template.CONFIG_SHA256,config_sha),('confirmation_progress','a2_progress'),
        ('confirmation_backup_failure','a2_backup_failure')]
    for a,b in pairs:source=source.replace(a,b)
    return source

def render():
    config=json.loads((ROOT/CONFIG).read_text());config_sha=sha((ROOT/CONFIG).read_bytes());keys=sorted(config['world_order'])
    if keys!=sorted(KEYS):raise RuntimeError('A2 seed-sensitivity roster differs')
    bootstrap=adapt(template.BOOTSTRAP,config_sha)
    first=bootstrap.index('_WORLD_READBACK={}')
    last=bootstrap.index('def mirror_evidence(',first)
    custom=COMPLETION.replace('__KEYS__',repr(keys)).replace('__ARMS__',repr(list(ARMS)))
    for token,value in [('__CONFIG__',CONFIG),('__RUNNER__',RUNNER),('__AGGREGATOR__',AGGREGATOR)]:custom=custom.replace(token,repr(value))
    bootstrap=bootstrap[:first]+custom+'\n'+bootstrap[last:]
    for a,b in [("'planned_world_count':8,'planned_trained_models':32","'planned_world_count':2,'planned_trained_models':12"),
        ('len(full_worlds)==8','len(full_worlds)==2'),('all 32 weights','all 12 weights'),
        ('Frozen prospective fresh-world validation package; no workload executed by package verification',
         'Frozen A2 training-seed sensitivity package; original references and A1 admission are read-only; no workload executed by package verification')]:bootstrap=bootstrap.replace(a,b)
    bootstrap=bootstrap.replace("'copy_readback_passed':True,", "'copy_readback_passed':True,'execution_complete':final_passed,'seed_sensitivity_gate_applied':False,")
    bootstrap=bootstrap.replace('24 * 1024 ** 3','16 * 1024 ** 3').replace('over 24 GiB','over 16 GiB')
    bootstrap+='\n'+REPLAY_GUARD
    supervisor=adapt(template.SUPERVISOR,config_sha)
    supervisor=supervisor.replace("if gpu_name not in ('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB'):","if gpu_name != 'NVIDIA A100-SXM4-80GB':")
    supervisor=supervisor.replace('This amended execution accepts only NVIDIA A100-SXM4-40GB or NVIDIA A100-SXM4-80GB; the full batch must keep one exact GPU model.',
        'A2 requires NVIDIA A100-SXM4-80GB to match the original run; no other GPU is accepted.')
    needle="    if int(driver_version.split('.')[0]) < 580 or tuple(map(int, compute_cap.split('.'))) != (8, 0):"
    if needle not in supervisor:raise RuntimeError('Static driver insertion point changed')
    supervisor=supervisor.replace(needle,"    if driver_version != '580.82.07':\n        raise RuntimeError('A2 requires the original driver 580.82.07; changed environments require a separate audit before science.')\n"+needle)
    batch=adapt(template.BATCH,config_sha)
    start=batch.index('def validate_identity(');end=batch.index('def validate_training(',start)
    identity=r'''def validate_identity(result,world):
    if not (result.get('world_key')==world['world_key'] and result.get('world_id')==world['world_id']
        and result.get('source_world_id')==world['source_world_id'] and result.get('source_world_key')==world['source_world_key']
        and result.get('repeat_id')==world['repeat_id'] and result.get('new_generated_world') is False
        and result.get('execution_config_sha256')==stream_hash(EXEC_CONFIG)
        and result.get('runner_sha256')==stream_hash(RUNNER)):raise RuntimeError('A2 seed/source/config/runner identity mismatch')
    h=result.get('historical_environment_contract',{})
    if not (h.get('batch_gpu_name')==h.get('cuda_device_name')==bound_batch_gpu() and h.get('driver_version')=='580.82.07'):
        raise RuntimeError('A2 policy GPU/driver differs from the original comparison environment')

'''
    batch=batch[:start]+identity+batch[end:]
    for a,b in [('run_confirmation_batch','run_a2_batch'),('confirmation_execution_v02','correction_a2_execution_v01'),
        ("len(config['worlds'])==8","len(config['worlds'])==2"),
        ("len(w['arm_order'])==4","len(w['arm_order'])==6"),("'world_count':8","'world_count':2"),
        ("'independent_validation_design':True","'independent_validation_design':False"),("'development_only':False","'development_only':True"),
        ("get('actual_forward_calls')==16","get('actual_forward_calls')==24"),
        ("get('independent_univariate_inputs')==128","get('independent_univariate_inputs')==192"),
        ("get('prediction_shape')==[2,64,16]","get('prediction_shape')==[3,64,16]"),
        ('Four-arm/F completion incomplete','Six-arm/F seed-sensitivity completion incomplete'),("'/ 8:'","'/ 2:'"),
        ('aggregate_all_eight_worlds','aggregate_all_a2_seed_cells'),('All-eight scoring completion incomplete','All-A2 sensitivity completion incomplete'),
        ('Fresh-world validation completed; all 32 new weights and all eight worlds fully read back.',
         'A2 completed; all 12 new weights and two seed-sensitivity cells fully read back. Return for local audit before stage B.')]:batch=batch.replace(a,b)
    batch=batch.replace('At least 24 GiB local free space is required','At least 16 GiB local free space is required')
    budget=config['limits']['scientific_launch_budget_seconds']
    batch=batch.replace('21600-second launch/subprocess budget',str(budget)+'-second launch/subprocess budget')
    stages=[bootstrap,supervisor,'UV_BOOTSTRAP_CODE = '+repr(template.UV_BOOTSTRAP_CODE)+'\nCREATE_TRAINING_ENV_CODE = '+repr(template.CREATE_TRAINING_ENV_CODE)+'\n'+template.INSTALL,
        template.DOWNLOAD,template.GATE,batch]
    md=lambda s:dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True))
    cells=[md('# 11 A2 新训练种子敏感性实验\n\n沿用 base02 两个 G 条件及六政策，只更换一个配对共享的训练随机种子；数据、预定批次顺序、初始权重、训练预算保持冻结。共 12 个新训练模型、1,152 次更新、14 次模型评测、336 次 forward。没有新增基础世界。A1 同配置同种子核验已通过，作为准入证据；其预测不冒充本轮新模型结果。\n\n选择 **A100-SXM4-80GB**，运行全部并授权 Drive；要求原驱动 **580.82.07**，型号或驱动不同会在科学训练前停止并保存记录。高 RAM 是系统内存选项，不能保证 GPU 类型。宿主 Python 可不同，训练由隔离 CPython 3.12.11 执行。\n\n预计约 1.5–2 小时，安装、下载和回存会波动；12 份权重约 5.71 GB，建议 Drive 至少 10 GB 余量。一次只运行一个会话。等待最终完整回读成功后可以退出。\n\n全部新单元完成后才比较原种子与新种子。跨种子差异全部描述保存，不把 A1 的 0.001 复跑容差套到新种子差异，不按方向停止、重跑或换种子。完成后只有两个训练种子取值，可检查定向敏感性，不能可靠估计种子分布、功效或作独立方法确认。原四世界校正门槛不变，后续 B 阶段不会自动运行。')]
    headings=['挂载 Drive 与核验新发布包、原参考及 A1 准入证据','检查原 A100 80GB 与驱动环境','建立固定隔离训练环境','下载并校验冻结 Synth 底座','执行独立两步工程启动门槛','运行12个新种子模型、比较并完成最终回存']
    for i,(heading,source) in enumerate(zip(headings,stages),1):
        ast.parse(source);cells += [md(f'## {i}. {heading}'),dict(cell_type='code',metadata={},source=source.splitlines(keepends=True),execution_count=None,outputs=[])]
    cells.append(md('只有出现 **A2 completed** 与最终完整回读成功提示才算本轮完成。种子差异大小不会触发成功/失败筛选；执行失败保留全部部分证据，供核验。完成后可退出会话，后续阶段等待本地审计。'))
    for i,cell in enumerate(cells):cell['id']=f'pea-a2-{i:02d}'
    notebook=dict(cells=cells,metadata={'accelerator':'GPU','colab':{'name':NOTEBOOK_NAME,'provenance':[]},'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)
    return dict(config=CONFIG,config_sha=config_sha,keys=keys,zip_name=ZIP_NAME,manifest_name=MANIFEST_NAME,notebook_name=NOTEBOOK_NAME,
        notebook=notebook,bootstrap=bootstrap,supervisor=supervisor,batch=batch)

def source_paths():
    c=json.loads((ROOT/CONFIG).read_text());paths={CONFIG}
    for relative,item in c['frozen_files'].items():
        payload=(ROOT/relative).read_bytes()
        if dict(bytes=len(payload),sha256=sha(payload))!=item:raise RuntimeError('Frozen source changed '+relative)
        paths.add(relative)
    paths.update([RUNNER,AGGREGATOR,'scripts/build_correction_a2_colab_v01.py','scripts/verify_correction_a2_inputs_v01.py',
        'protocol/spillover_correction_execution_v01_part1.json'])
    release_checker='scripts/verify_correction_a2_release_v01.py'
    if (ROOT/release_checker).is_file():paths.add(release_checker)
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'scripts').glob('test_correction_a2_*.py'))
    todo=list(paths);seen=set()
    while todo:
        relative=todo.pop()
        if relative in seen or not relative.endswith('.py'):continue
        seen.add(relative)
        for node in ast.walk(ast.parse((ROOT/relative).read_bytes())):
            names=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dep='scripts/'+name.split('.')[0]+'.py'
                if (ROOT/dep).is_file() and dep not in paths:paths.add(dep);todo.append(dep)
    for p in paths:
        if p.endswith('.safetensors') or p.startswith('evidence/') or (p.startswith('data/') and not p.startswith(('data/controlled/spillover_correction_v01/','data/a1_reference_v01/','data/a2_admission_v01/'))):
            raise RuntimeError('Old weights, logs or unrelated data entered A2 bundle: '+p)
    return sorted(paths)

def validate_archive(archive,expected,bootstrap):
    node=next(n for n in ast.parse(bootstrap).body if isinstance(n,ast.FunctionDef) and n.name=='validate_archive')
    ns=dict(Path=Path,PurePosixPath=PurePosixPath,stat=stat,sha=sha)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<a2-archive-validator>','exec'),ns);ns['validate_archive'](archive,expected)

def build():
    x=render();contents={};sources={}
    for relative in source_paths():
        path=ROOT/relative
        if path.is_symlink() or not path.is_file():raise RuntimeError('Nonregular release source')
        payload=path.read_bytes();sources[relative]=dict(bytes=len(payload),sha256=sha(payload));contents[PREFIX+relative]=payload
    contents[PREFIX+'SOURCE_CHECKSUMS.json']=(json.dumps(sources,sort_keys=True,indent=2)+'\n').encode()
    entries={n:dict(bytes=len(b),sha256=sha(b)) for n,b in contents.items()};buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,b in sorted(contents.items()):
            info=zipfile.ZipInfo(n,date_time=(2026,11,6,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=(stat.S_IFREG|0o644)<<16;z.writestr(info,b)
    payload=buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:validate_archive(z,entries,x['bootstrap'])
    notebook=(json.dumps(x['notebook'],ensure_ascii=False,indent=2)+'\n').encode()
    instructions=('A2 新训练种子敏感性实验\n'+NOTEBOOK_NAME+'\n只开一个新会话，选择 NVIDIA A100-SXM4-80GB，驱动580.82.07；运行全部并授权Drive。12新模型、1152更新、336评测forward，预计1.5–2小时会波动。权重5.71GB，建议Drive至少10GB余量。等待A2 completed和最终完整回读成功后可退出。跨种子差异只描述，不筛选通过与否；后续B阶段不自动运行。失败保留证据，不重跑旧科学批次。\n').encode()
    manifest=dict(experiment_id='correction_a2_v01',scientific_training_executed=False,colab_executed=False,source_files=sources,zip_entries=entries,
        execution_config=CONFIG,execution_config_sha256=x['config_sha'],new_independent_base_worlds=0,existing_base_worlds=1,training_models=12,
        scientific_updates=1152,evaluation_models=14,evaluation_forwards=336,seed_sensitivity_gate_applied=False,stage_B_included=False)
    for key,folder,name,data in [('bundle','dist',ZIP_NAME,payload),('notebook','notebooks',NOTEBOOK_NAME,notebook),('instructions','dist',INSTRUCTIONS_NAME,instructions)]:
        with (ROOT/folder/name).open('xb') as f:f.write(data)
        manifest[key]=dict(file=name,bytes=len(data),sha256=sha(data))
    with (ROOT/'dist'/MANIFEST_NAME).open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
    return dict(source_files=len(sources),zip_bytes=len(payload),notebook=NOTEBOOK_NAME)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.parse_args();print(json.dumps(build()))
