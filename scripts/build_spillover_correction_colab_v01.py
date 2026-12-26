# Public copy (2026-12-23); the original, SHA-256 0326bd0f2c17c86ac786c1e9533f37936010ac23d9889ca3c7512fe68565842d, is not part of this release.
# Instructions to the person who runs a session are worded impersonally; only such text is changed.
"""Two frozen Colab deliveries; no model or notebook execution."""
from pathlib import Path,PurePosixPath
import argparse,ast,hashlib,io,json,stat,zipfile
import build_confirmation_colab_bundle_v02 as template

ROOT=Path(__file__).resolve().parents[1]
PREFIX='Pretraining_Exposure_Audit/'
RUNNER='scripts/run_spillover_correction_v01.py'
AGGREGATOR='scripts/aggregate_spillover_correction_v01.py'
sha=lambda b:hashlib.sha256(b).hexdigest()

PART_BINDING=r'''
PART_ID=__PART__
PART1_BINDING=None
def bind_prior_part():
    global PART1_BINDING
    own_prefix='spillover_correction_v01_part'+str(PART_ID)+'_'
    for p in (DRIVE_PROJECT/'runs').glob(own_prefix+'*/backup_manifest.json'):
        if p.parent==REMOTE_RUN:continue
        previous=json.loads(p.read_text())
        if previous.get('scientific_stage_attempted') or previous.get('scientific_training_started'):
            raise RuntimeError('This frozen part was already scientifically attempted; preserve it and request an audit instead of replaying.')
    if PART_ID==1:return
    candidates=[]
    for p in (DRIVE_PROJECT/'runs').glob('spillover_correction_v01_part1_*/backup_manifest.json'):
        b=json.loads(p.read_text())
        if b.get('final_full_readback_passed') is True and b.get('scientific_result_passed') is True:candidates.append((p,b))
    if len(candidates)!=1:raise RuntimeError('Part 2 requires exactly one completed and fully backed-up Part 1. Run Part 1 first.')
    p,b=candidates[0];payload=(p.parent/'scientific/batch_result.json').read_bytes();expected=b['files']['scientific/batch_result.json']
    if sha(payload)!=expected['sha256'] or len(payload)!=expected['bytes']:raise RuntimeError('Prior part score readback differs')
    result=json.loads(payload);source=json.loads((p.parent/'package_receipt.json').read_text())['source_files']
    for relative in ['protocol/spillover_correction_design_v01.json','protocol/spillover_correction_execution_v01_part1.json',
                     'scripts/run_spillover_correction_v01.py','scripts/aggregate_spillover_correction_v01.py','scripts/spillover_correction_observable_v01.py']:
        if source.get(relative)!=source_manifest[relative]:raise RuntimeError('Prior part has different frozen sources')
    expected_keys=['world_'+str(i).zfill(2) for i in range(1,5)]
    if not (result.get('status')=='passed' and result.get('part_id')==1 and result.get('per_cell_scores_only') is True
        and sorted(b.get('completed_worlds',[]))==sorted(b.get('world_full_readback_passed',[]))==expected_keys
        and result.get('batch_run_id')==b['run_id']):raise RuntimeError('Prior part completion identity differs')
    PART1_BINDING={'run_id':b['run_id'],'gpu':result['batch_gpu_name'],'backup_sha256':sha(p.read_bytes()),
        'batch_result_sha256':sha(payload),'scope':'Prior full-readback record and exact source binding; not a local tensor reread'}
    write_json(EVIDENCE/'prior_part_binding.json',PART1_BINDING)
bind_prior_part()
'''

GPU_BINDING=r'''
if PART_ID==2 and preflight['gpu']!=PART1_BINDING['gpu']:
    write_json(EVIDENCE/'cross_part_hardware_failure.json',{'status':'failed_before_science',
        'required_gpu':PART1_BINDING['gpu'],'actual_gpu':preflight['gpu']})
    mirror_evidence(force_verify=True)
    raise RuntimeError('Both parts must use the same exact GPU model. Part 1 used '+PART1_BINDING['gpu'])
'''

def render(part):
    config=f'protocol/spillover_correction_execution_v01_part{part}.json';c=json.loads((ROOT/config).read_text())
    config_sha=sha((ROOT/config).read_bytes());keys=sorted(c['world_order'])
    zip_name=f'pretraining_exposure_spillover_correction_v01_part{part}.zip'
    manifest_name=f'spillover_correction_bundle_manifest_v01_part{part}.json'
    notebook_name=f'09_colab_spillover_correction_v01_part{part}.ipynb'
    def adapt(s):
        for a,b in [(template.CONFIG,config),(template.RUNNER_PATH,RUNNER),(template.AGGREGATOR_PATH,AGGREGATOR),
            (template.ZIP_NAME,zip_name),(template.MANIFEST_NAME,manifest_name),
            ('confirmation_policy_v02_',f'spillover_correction_v01_part{part}_'),('confirmation_policy_v01_','spillover_correction_v01_'),
            ('confirmation_execution_v02',f'spillover_correction_execution_v01_part{part}'),('confirmation_progress','spillover_progress'),
            ('confirmation_backup_failure','spillover_backup_failure'),('run_confirmation_batch','run_spillover_batch'),
            (template.CONFIG_SHA256,config_sha),
            ("EXPECTED_WORLD_KEYS=['world_'+str(i).zfill(2) for i in range(1,9)]",'EXPECTED_WORLD_KEYS='+repr(keys)),
            ('{p:16 for p in MODELS}','{p:24 for p in MODELS}'),("get('actual_total_evaluation_forwards')==640","get('actual_total_evaluation_forwards')==960"),
            ("get('actual_forward_calls')==16","get('actual_forward_calls')==24"),("get('independent_univariate_inputs')==128","get('independent_univariate_inputs')==192"),
            ("get('prediction_shape')==[2,64,16]","get('prediction_shape')==[3,64,16]"),("config['world_count']","config['training_cells_in_part']")]:s=s.replace(a,b)
        for a,b in [
            ("ARMS=['C','E_original','E_complement','E_random']", "ARMS=['C','E_original','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3']"),
            ("get('new_policy_count')==4", "get('new_policy_count')==9"),
            ("get('new_policy_count')==32", "get('new_policy_count')==36"),
            ("get('evaluation_model_count')==5", "get('evaluation_model_count')==10"),
            ("get('actual_total_optimizer_updates')==3072", "get('actual_total_optimizer_updates')==3456"),
            ("get('independent_validation_design') is True", "get('independent_validation_design') is False"),
            ("get('development_only') is False", "get('development_only') is True"),
            ("'independent_validation_design':True", "'independent_validation_design':False"),
            ("'development_only':False", "'development_only':True"),
            ('scoring_deferred_until_all_eight_worlds_validated','scoring_deferred_until_all_part_cells_validated'),
            ('all_eight_worlds_validated_before_scoring','all_part_cells_validated_before_scoring'),
            ('len(complete)!=8','len(complete)!=4'),
            ("summary.get('completed_worlds')==8", "summary.get('completed_worlds')==4"),
            ("'planned_world_count':8,'planned_trained_models':32", "'planned_world_count':4,'planned_trained_models':36"),
            ('len(full_worlds)==8','len(full_worlds)==4'),
            ("len(config['worlds'])==8", "len(config['worlds'])==4"),
            ("len(w['arm_order'])==4", "len(w['arm_order'])==9"),
            ("'world_count':8", "'world_count':4"),
            ("'/ 8:'", "'/ 4:'"),
            ('aggregate_all_eight_worlds','aggregate_all_part_cells'),
            ('All-eight scoring','All-four-cell scoring'),
            ('all 32 weights','all 36 weights'),
            ('Four-arm/F','Nine-arm/F')]:s=s.replace(a,b)
        return s
    bootstrap=adapt(template.BOOTSTRAP)
    bootstrap=bootstrap.replace("summary.get('status')=='passed'",f"summary.get('part_id')=={part} and summary.get('per_cell_scores_only') is True and summary.get('final_correction_analysis') is False and summary.get('status')=='passed'")
    needle="    if sorted(w.get('world_key','') for w in summary.get('worlds',[]))!=EXPECTED_WORLD_KEYS:return False"
    guard='''    seal_path=SCIENTIFIC/'candidate_seal.json'
    if not seal_path.is_file() or summary.get('candidates_sealed_before_reference_scoring') is not True:return False
    if summary.get('candidate_seal')!={'bytes':seal_path.stat().st_size,'sha256':stream_hash(seal_path)}:return False
    for key in EXPECTED_WORLD_KEYS:
        cp=SCIENTIFIC/key/'candidate.json'
        if not cp.is_file():return False
'''
    if needle not in bootstrap:raise RuntimeError('Final-save insertion point changed')
    bootstrap=bootstrap.replace(needle,guard+needle)
    bootstrap+='\n'+PART_BINDING.replace('__PART__',str(part))+'\nmirror_evidence()\n'
    supervisor=adapt(template.SUPERVISOR)+'\n'+GPU_BINDING
    batch=adapt(template.BATCH).replace('Fresh-world validation completed; all 32 new weights and all eight worlds fully read back.',
        f'Correction Part {part} completed; all 36 weights, four training cells and sealed candidates fully read back. Final correction analysis requires both parts.')
    needle="        progress.update(current_stage='aggregate_all');write_json(EVIDENCE/'spillover_progress.json',progress)"
    candidate_stage='''        progress.update(current_stage='seal_candidates_without_C');write_json(EVIDENCE/'spillover_progress.json',progress)
        supervise('seal_all_candidates',[str(PYTHON),str(PROJECT_ROOT/'scripts/spillover_correction_observable_v01.py'),
            '--config',str(EXEC_CONFIG),'--results-dir',str(SCIENTIFIC)],
            config['limits']['batch_aggregate_seconds'],TRAIN_ENV,absolute_deadline=deadline)
        seal=json.loads((SCIENTIFIC/'candidate_seal.json').read_text())
        if seal.get('status')!='passed' or seal.get('C_or_F_prediction_access') is not False:raise RuntimeError('Candidate seal failed')
        mirror_evidence(force_verify=True)
'''
    if needle not in batch:raise RuntimeError('Candidate-stage insertion point changed')
    batch=batch.replace(needle,candidate_stage+needle)
    stages=[bootstrap,supervisor,'UV_BOOTSTRAP_CODE = '+repr(template.UV_BOOTSTRAP_CODE)+'\nCREATE_TRAINING_ENV_CODE = '+repr(template.CREATE_TRAINING_ENV_CODE)+'\n'+template.INSTALL,
        template.DOWNLOAD,template.GATE,batch]
    def md(s):return dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True))
    cells=[md(f'# 09 外溢校正机制实验 — Part {part}/2\n\n4 个全新基础世界，分两次串行运行。本部分：2 个基础世界 × 两个 G 条件，4 个训练单元；每单元 9 个训练模型及 F 底座评测，共 36 次训练、3,456 次更新、960 次评测 forward。\n\n先完成 Part 1，核验结果与回存，通过后再开全新会话跑 Part 2。两个部分必须使用同一个精确 A100 型号（SXM4 40GB 或 80GB），优先 80GB。高 RAM 是系统内存选项，不决定 GPU 型号。宿主 Python 可不同，训练固定使用独立 3.12.11。\n\n每部分预计 3–4 小时，会随安装及 Drive 回存波动。每部分权重约 17.13 GB，整轮建议 Drive 至少 45 GB 余量。本地训练前须 24 GiB 可用。运行全部并授权 Drive。首次失败保留证据，不自动重跑或换种子。\n\n候选校正只读 6 组 E 预测，全部写盘封存后才由另一个进程计算 C 参考。8 组 E 的同局部状态诊断用于检查远端外溢；通过检查不能排除全局共同效应。两部分全部核验后才计算四基础世界的开发判据。使用已知真实双胞胎关系，仍属机制可行性实验，不代表真实预训练污染已被识别。')]
    headings=['挂载 Drive 与核对发布包','检查 A100 及跨部分硬件一致性','建立固定训练环境','校验冻结 Synth 底座','执行两步工程门槛','运行本部分并完成最终回存']
    for i,(heading,source) in enumerate(zip(headings,stages),1):
        ast.parse(source);cells += [md(f'## {i}. {heading}'),dict(cell_type='code',metadata={},source=source.splitlines(keepends=True),execution_count=None,outputs=[])]
    cells.append(md(f'只有出现 **Correction Part {part} completed** 与完整回读成功提示才算本部分完成。'+('核验结果与回存，通过后才运行 Part 2。' if part==1 else '两部分结果取回本地核验，暂不根据某个单元结果追加或删除实验。')))
    for i,cell in enumerate(cells):cell['id']=f'pea-correction-{part}-{i:02d}'
    notebook=dict(cells=cells,metadata={'accelerator':'GPU','colab':{'name':notebook_name,'provenance':[]},'kernelspec':{'display_name':'Python 3','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)
    return dict(config=config,config_sha=config_sha,keys=keys,zip_name=zip_name,manifest_name=manifest_name,notebook_name=notebook_name,
        notebook=notebook,bootstrap=bootstrap,supervisor=supervisor,batch=batch)

def source_paths():
    paths=set()
    for part in (1,2):
        cfg=f'protocol/spillover_correction_execution_v01_part{part}.json';paths.add(cfg)
        c=json.loads((ROOT/cfg).read_text())
        for f,expected in c['frozen_files'].items():
            data=(ROOT/f).read_bytes()
            if {'bytes':len(data),'sha256':sha(data)}!=expected:raise RuntimeError('Frozen source changed '+f)
            paths.add(f)
    paths.update([RUNNER,AGGREGATOR,'scripts/analyze_spillover_correction_v01.py','scripts/spillover_correction_observable_v01.py','scripts/build_spillover_correction_colab_v01.py'])
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'scripts').glob('test*spillover_correction*v01.py'))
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
    if any(p.endswith('.safetensors') or p.startswith('evidence/colab_') or (p.startswith('data/controlled/') and not p.startswith('data/controlled/spillover_correction_v01/')) for p in paths):raise RuntimeError('Historical data or weights in bundle')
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
    instructions=(f'外溢校正机制实验 Part {part}/2\n{x["notebook_name"]}\n一次只开一个会话。Part 1 完成后先核验，再跑 Part 2。两部分保持同一个精确 A100 型号，优先 80GB，运行全部。每部分 36 个训练模型、3456 更新、960 评测 forward，预计 3–4 小时但会波动。每部分约 17.13GB 权重，Drive 建议至少 45GB 余量。等 Correction Part {part} completed 和最终完整回读成功提示后，才退出。失败保留证据，不重跑。候选先封存再算 C 参考；最终开发判据须等两部分核验。\n').encode()
    names=[('bundle','dist',x['zip_name'],payload),('notebook','notebooks',x['notebook_name'],notebook),('instructions','dist',f'START_HERE_CORRECTION_v01_part{part}.txt',instructions)]
    manifest=dict(part_id=part,scientific_training_executed=False,colab_executed=False,source_files=sources,zip_entries=entries,
        execution_config=x['config'],execution_config_sha256=x['config_sha'],independent_base_worlds_in_part=2,final_correction_analysis=False)
    for key,folder,name,data in names:
        path=ROOT/folder/name
        with path.open('xb') as f:f.write(data)
        manifest[key]={'file':name,'bytes':len(data),'sha256':sha(data)}
    with (ROOT/'dist'/x['manifest_name']).open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
    return {'part':part,'source_files':len(sources),'zip_bytes':len(payload),'notebook':x['notebook_name']}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part',type=int,choices=[1,2],required=True);a=p.parse_args();print(json.dumps(build(a.part)))
