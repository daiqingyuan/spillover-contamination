"""Independent A2 frozen-input, seed and admission reconstruction.

Uses NumPy and the standard library only. It does not import a production
runner/scorer, load a model, execute inference or inspect new A2 predictions.
"""
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
POLICIES=('C','E_original','E_complement','E_P0','E_block','E_block_complement')
MODELS=('F',)+POLICIES
FAMILIES=('ar1','weekly','level_shift','variance_shift')
SOURCE_TRAINING_SEED=2275522031
NEW_TRAINING_SEED=3102646579
BASE_SHA='8ef35054319c8002c037b7f4bcdc93f7f3d08b998a6714ab8a61867e22d548a8'
CONFIG='protocol/correction_a2_execution_v01.json'
DESIGN='protocol/correction_a2_design_v01.json'
OUT='evidence/CORRECTION_A2_INPUT_VERIFICATION_v01.json'

def require(value,message):
    if not value:raise RuntimeError(message)

def safe(relative):
    path=(ROOT/relative).resolve()
    require(path.is_relative_to(ROOT.resolve()),'Path escaped project: '+relative)
    return path

def read(relative):return json.loads(safe(relative).read_text())
def record(relative):
    path=safe(relative);data=path.read_bytes()
    return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def verify(item):
    actual=record(item['path']);require(actual=={k:item[k] for k in ('bytes','sha256')},'Pinned payload changed: '+item['path'])
    return actual

def ah(array):
    array=np.ascontiguousarray(array)
    return hashlib.sha256(str(array.dtype).encode()+json.dumps(array.shape).encode()+array.tobytes()).hexdigest()

# Independent numerical equations retained from the earlier audited input check;
# no production DGP, loader, runtime or scorer is imported.
def rng(seed,u,s):return np.random.default_rng(np.random.SeedSequence([seed,u,s]))
def noise(seed,stream,n,g):
    common=rng(seed,stream,500).normal(size=(32,n));own=rng(seed,stream,501).normal(size=(64,n))
    return np.sqrt(g)*common[np.arange(64)//2]+np.sqrt(1-g)*own
def recurrence(eps,a):
    columns=[eps[:,0]/np.sqrt(1-a*a)]
    for j in range(1,eps.shape[1]):columns.append(a*columns[-1]+eps[:,j])
    return np.stack(columns,axis=1)
def independent_arrays(seed,g):
    r=rng(seed,0,600);pair=np.arange(64)//2
    mu=r.uniform(20,60,32)[pair];sigma=r.uniform(.5,2,32)[pair];a=r.uniform(.1,.85,32)[pair]
    amp=r.uniform(2,8,32)[pair];amp[:16]=0;phase=r.uniform(0,2*np.pi,32)[pair]
    level=mu[:,None]+amp[:,None]*np.sin(2*np.pi*np.arange(144)[None,:]/7+phase[:,None])
    e=noise(seed,0,144,g);q=noise(seed,1,144,g);x=recurrence(e,a)
    pre=(level+sigma[:,None]*x).astype(np.float32)
    early=(level+sigma[:,None]*recurrence(noise(seed,2,144,g),a)).astype(np.float32)
    shifted=level.copy();shifted[32:48]+=8*sigma[32:48,None];s=sigma.copy();s[48:]*=4
    post=(shifted+s[:,None]*recurrence(q,a)).astype(np.float32)
    repeat=(shifted+s[:,None]*recurrence(.95*e+np.sqrt(1-.95**2)*q,a)).astype(np.float32)
    ae=noise(seed,3,16,g);state=x[:,127];future=[]
    for j in range(16):state=a*state+ae[:,j];future.append(level[:,128+j]+sigma*state)
    alternate=np.stack(future,axis=1).astype(np.float32)
    # Rebuild legacy independent backgrounds, including draw order.
    background=[]
    for i in range(64):
        r=rng(seed,10000+i,0);mu0=r.uniform(20,60);s0=r.uniform(.5,2);a0=r.uniform(.1,.85)
        amp0=0. if i<16 else r.uniform(2,8);phase0=r.uniform(0,2*np.pi)
        z=np.empty(144);z[0]=r.normal(0,s0/np.sqrt(1-a0*a0))
        for t in range(1,144):z[t]=a0*z[t-1]+r.normal(0,s0)
        background.append((mu0+amp0*np.sin(2*np.pi*np.arange(144)/7+phase0)+z).astype(np.float32))
    c=np.concatenate([background,early,np.concatenate([pre[:,:128],alternate],axis=1)])
    return c,pre,post,repeat


def masks_for(seed):
    coins=rng(seed,0,601).integers(0,2,32,dtype=np.int8)
    z=np.stack([coins,1-coins],axis=1).ravel();block=np.zeros(64,dtype=np.int8)
    panels={f'E_P{k}':np.zeros(64,dtype=np.int8) for k in range(4)}
    for family in range(4):
        for pair in rng(seed,301,family).permutation(8)[:4]:block[16*family+2*pair:16*family+2*pair+2]=1
        phases=rng(seed,302,family).permutation([0,0,1,1,2,2,3,3]);cycle=rng(seed,303,family).permutation(4)
        for k in range(4):
            for pair in range(8):
                code=cycle[(phases[pair]+k)%4]
                panels[f'E_P{k}'][16*family+2*pair:16*family+2*pair+2]=[code//2,code%2]
    return dict(C=np.zeros(64,dtype=np.int8),E_original=z,E_complement=1-z,E_block=block,E_block_complement=1-block,**panels)


def input_batches(fragments,schedule):
    result=[]
    for index,ids in enumerate(schedule):
        a=fragments[ids];n=len(ids)
        result.append(dict(schedule_index=index,fragment_ids=list(ids),context_hash=ah(a[:,:128]),
            target_hash=ah(a[:,128:]),full_window_hash=ah(a),
            context_mask_hash=ah(np.ones((n,128),dtype=bool)),target_mask_hash=ah(np.ones((n,16),dtype=bool)),
            future_covariates_hash=ah(np.full((n,16),np.nan,dtype=np.float32)),group_ids=list(range(n)),
            group_ids_hash=ah(np.arange(n,dtype=np.int64)),context_length=128,prediction_length=16,num_output_patches=1))
    return result


def admission(config):
    verify(config['A1_admission']);manifest=read(config['A1_admission']['path'])
    run='correction_a1_v01_20261106T012655_079317Z'
    require(manifest['status']=='audited_A1_pass_admits_A2_preparation' and manifest['source_run_id']==run
        and manifest['A1_engineering_gate_passed'] is True and manifest['A1_primary_rows']==180
        and manifest['A1_maximum_primary_loss_rms']==0,'A1 admission failed')
    require(set(manifest['files'])=={'integrity','arithmetic','download','verification'},'Admission audit roster')
    audits={}
    for role,item in manifest['files'].items():
        verify(item)
        require(record(item['path'])==record(item['original_local_path']),'Admission copy changed')
        audits[role]=read(item['path']);require(audits[role]['run_id']==run,'Admission source run')
    a=audits['arithmetic'];i=audits['integrity'];d=audits['download'];v=audits['verification']
    require(a['audit_passed'] is True and a['engineering_gate_passed'] is True and a['primary_engineering_rows']==180
        and a['maximum_primary_loss_rms']==0 and a['native_prediction_full_array_pair_count']==42
        and a['all_native_prediction_arrays_bitwise_equal'] is True,'A1 arithmetic did not pass')
    require(i['status']=='passed_independent_local_nonweight_and_runtime_evidence_integrity'
        and i['scientific_updates']==2304 and i['denominators']['trained_policies']==dict(planned=24,passed=24,failed=0,missing=0),'A1 integrity did not pass')
    require(d['manifest_stable_during_local_audit'] is True and d['final_full_readback_passed'] is True,'A1 readback did not pass')
    require(v['status']=='passed_completed_A1_result_audit','A1 final verification did not pass')
    return dict(manifest=record(config['A1_admission']['path']),audits=4,source_run_id=run)


def runtime_pins(config,design):
    tree=ast.parse(safe('scripts/run_correction_a2_v01.py').read_text());assignments={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            assignments[node.targets[0].id]=node.value
    require(ast.literal_eval(assignments['CONFIG'])==CONFIG and ast.literal_eval(assignments['DESIGN'])==DESIGN,'Runtime targets changed')
    pins=assignments['CONFIG_HASHES'];require(isinstance(pins,ast.Dict) and len(pins.values)==1,'Runtime configuration pin roster')
    require(ast.literal_eval(pins.values[0])==record(CONFIG)['sha256'],'Runtime execution hash pin changed')
    require(ast.literal_eval(assignments['DESIGN_SHA'])==record(DESIGN)['sha256'],'Runtime design pin changed')
    require(ast.literal_eval(assignments['NEW_TRAINING_SEED'])==NEW_TRAINING_SEED
        and ast.literal_eval(assignments['SOURCE_TRAINING_SEED'])==SOURCE_TRAINING_SEED,'Runtime seed constants differ')
    require(ast.literal_eval(assignments['ALLOWED_GPUS'])==('NVIDIA A100-SXM4-80GB',),'Runtime GPU contract differs')
    require(ast.literal_eval(assignments['EXPECTED_CELLS'])==('seed2_G0','seed2_G1'),'Runtime new-cell identities differ')


def main():
    baseline=read('evidence/CORRECTION_A2_EXECUTION_BASELINE_v01.json')['sha256']
    require(len(baseline)==5801,'Unexpected prior-file protection scope')
    for path,digest in baseline.items():require(record(path)['sha256']==digest,'Prior frozen artifact changed: '+path)
    config=read(CONFIG);design=read(DESIGN);runtime_pins(config,design)
    for key in ('design','source_design','source_data_manifest','reference','A1_admission'):verify(config[key])
    admitted=admission(config)
    for path,item in config['frozen_files'].items():require(record(path)==item,'Frozen execution file changed: '+path)
    old=read(design['source_design']['path']);ref=read(config['reference']['path'])
    require(config['worlds']==design['worlds'] and config['world_order']==design['world_order']==['seed2_G0','seed2_G1'],'A2 roster differs')
    require(design['policies']==list(POLICIES) and design['models']==list(MODELS),'A2 policy scope differs')
    require(design['training']==old['training']==config['training'] and design['model']==old['model']==config['model'],'Base training/model changed')
    require(config['environment']['gpu_names_allowed_exact']==['NVIDIA A100-SXM4-80GB']
        and config['environment']['driver_required_exact']=='580.82.07','Environment comparison differs')
    require(len(config['worlds'])==2 and {w['repeat_id'] for w in config['worlds']}=={'seed2'}
        and {w['training_seed'] for w in config['worlds']}=={NEW_TRAINING_SEED}
        and {w['source_training_seed'] for w in config['worlds']}=={SOURCE_TRAINING_SEED},'Shared new RNG/source sampler seed differs')
    require(int.from_bytes(hashlib.sha256(b'Pretraining_Exposure_Audit/correction_a2_v01/training_rng/seed2').digest()[:4],'big')==NEW_TRAINING_SEED,'New seed derivation differs')
    require('comparison_gate' not in config and config['independent_validation_design'] is False
        and config['statistical_confirmation_claimed'] is False,'Cross-seed acceptance/confirmation gate introduced')
    require(ref['status']=='frozen_read_only_original_reference' and ref['historical_predictions_only'] is True
        and ref['new_predictions_generated'] is False and len(ref['files'])==42,'Original reference was relabeled')
    for path,item in ref['files'].items():require(record(path)==item,'Reference payload changed: '+path)
    array_scalars=prediction_scalars=canonical_hits=arms=0;cell_reports=[];input_hash_fields=0
    for cell in config['worlds']:
        source=cell['source_world_key'];row=next(w for w in old['worlds'] if w['world_key']==source);rw=ref['worlds'][source]
        require(source in ('world_03','world_04') and row['base_world']==cell['base_world']=='base_02','Targeted base/source differs')
        require(all(row[k]==rw[k] for k in ('world_key','world_id','base_world','group_level','data_seed','training_seed','dataset_dir')),'Reference source identity differs')
        require(cell['world_id']=='correction_a2_v01_'+cell['world_key'] and cell['source_world_id']==row['world_id']
            and cell['world_id']!=row['world_id'] and cell['new_generated_world'] is False,'New vs source identity differs')
        require(cell['dataset_dir']==cell['source_dataset_dir']==row['dataset_dir'] and cell['data_seed']==row['data_seed']==3842651779
            and row['training_seed']==cell['source_training_seed']==SOURCE_TRAINING_SEED
            and cell['training_seed']==NEW_TRAINING_SEED!=SOURCE_TRAINING_SEED,'Data/schedule seed changed')
        require(cell['group_level']==row['group_level'] and cell['arm_order']==[p for p in row['arm_order'] if p in POLICIES],'Original filtered arm order differs')
        olddir=f'evidence/colab_spillover_correction_part1_completed_v01/scientific/{source}'
        control,pre,post,repeat=independent_arrays(row['data_seed'],row['group_correlation']);masks=masks_for(row['data_seed'])
        with np.load(safe(row['dataset_dir']+'/evaluation.npz'),allow_pickle=False) as a:ev={k:a[k].copy() for k in a.files}
        with np.load(safe(row['dataset_dir']+'/assignments.npz'),allow_pickle=False) as a:assignments={k:a[k].copy() for k in a.files}
        require(set(assignments)=={'original_Z','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3'}
            and all(mask.shape==(64,) and mask.dtype==np.int8 and np.isin(mask,[0,1]).all() for mask in assignments.values()),'Assignment field roster/dtype')
        for policy,mask in masks.items():
            if policy!='C':require(np.array_equal(assignments['original_Z' if policy=='E_original' else policy],mask),'Independent assignment reconstruction differs')
        require(np.array_equal(ev['assigned_target'],masks['E_original']),'Original label assignment differs')
        targets={}
        for period,window in [('pre',pre),('post',post),('repeat',repeat)]:
            for suffix,expected in [('context',window[:,:128]),('target',window[:,128:])]:
                actual=ev[period+'_'+suffix];require(actual.dtype==np.float32 and np.array_equal(actual,expected),'Independent evaluation reconstruction differs')
                array_scalars+=actual.size
            for unit,target in enumerate(ev[period+'_target']):targets.setdefault(target.tobytes(),[]).append((period,unit))
        scale=np.mean(np.abs(pre[:,7:128]-pre[:,:121]),axis=1).astype(np.float32)
        require(np.array_equal(scale,ev['scale_lag7_fixed_pre_context']) and np.isfinite(scale).all() and (scale>0).all(),'Frozen scale changed')
        order=[]
        for epoch in range(4):
            permutation=rng(row['data_seed'],epoch,101).permutation(192).tolist()
            order.extend(permutation[start:start+8] for start in range(0,192,8))
        for model,item in rw['models'].items():
            require(model in MODELS,'Unexpected old reference model');verify(item['prediction']);verify(item['evaluation_result'])
            pred=item['prediction']['path'];original=olddir+'/evaluation/'+model+'/predictions.npz'
            require(safe(pred).read_bytes()==safe(original).read_bytes(),'Original native prediction was replaced or reserialized')
            with np.load(safe(pred),allow_pickle=False) as a:
                require(set(a.files)=={'median'} and a['median'].shape==(3,64,16) and a['median'].dtype==np.float32 and np.isfinite(a['median']).all(),'Original native predictions malformed')
                prediction_scalars+=a['median'].size
            result=read(item['evaluation_result']['path'])
            require(result['world_id']==row['world_id'] and result['evaluation_model_state_sha256']==item['evaluation_state_sha256'],'Old evaluation state differs')
            if model=='F':require(item['training_result'] is None and item['training_state_sha256'] is None,'Frozen base was trained')
            else:
                verify(item['training_result']);trained=read(item['training_result']['path'])
                expected=dict(old['training'],seed=SOURCE_TRAINING_SEED,data_seed=SOURCE_TRAINING_SEED)
                require(trained['configuration']==expected and trained['actual_verified_optimizer_updates']==96
                    and trained['clone_final_state_sha256']==item['training_state_sha256']==item['evaluation_state_sha256'],'Old source training seed/config/state differs')
        per_arm=[]
        for policy in cell['arm_order']:
            directory=row['dataset_dir']+'/'+policy
            with np.load(safe(directory+'/train.npz'),allow_pickle=False) as a:
                require(set(a.files)=={'fragments'},'Training archive fields');actual=a['fragments'].copy()
            mask=masks[policy];expected=control.copy();ids=np.flatnonzero(mask);expected[128+ids,128:]=pre[ids,128:]
            require(actual.dtype==np.float32 and np.array_equal(actual,expected) and np.isfinite(actual).all(),'Independent source training reconstruction differs')
            array_scalars+=actual.size;schedule=read(directory+'/schedule.json');manifest=read(directory+'/manifest.json')
            require(schedule['policy']==manifest['policy']==policy and manifest['training_seed']==SOURCE_TRAINING_SEED
                and manifest['world_id']==row['world_id'],'Prepared policy/source seed identity differs')
            require([batch['fragment_ids'] for batch in schedule['batches']]==order
                and Counter(i for batch in order for i in batch)==Counter({i:4 for i in range(192)}),'Frozen data-generation schedule changed')
            for index,batch in enumerate(schedule['batches']):
                require(batch['optimizer_step']==index and batch['round']==index//24 and batch['policy']==policy
                    and batch['group_ids']==list(range(8)) and batch['expected_fragment_batch_array_sha256']==ah(actual[order[index]]),'Prepared policy batch provenance differs')
            batches=input_batches(actual,order);original_intended=read(olddir+'/arms/'+policy+'/intended_schedule.json')
            require(original_intended['arm']==policy and original_intended['world_id']==row['world_id']
                and original_intended['batches']==batches,'Independently reconstructed 96 model-input hashes differ from original run')
            input_hash_fields+=sum(sum(key.endswith('_hash') for key in batch) for batch in batches)
            hits=[]
            for fragment_id,fragment in enumerate(actual):
                for start in range(129):
                    hits.extend((period,unit,fragment_id,start) for period,unit in targets.get(fragment[start:start+16].tobytes(),[]))
            require(sorted(hits)==[('pre',int(unit),128+int(unit),128) for unit in ids],'Unintended source target horizon exposure')
            canonical_hits+=len(hits);arms+=1
            per_arm.append(dict(policy=policy,training_payload=record(directory+'/train.npz'),schedule=record(directory+'/schedule.json'),
                original_intended_schedule=record(olddir+'/arms/'+policy+'/intended_schedule.json'),ordered_batches_reconstructed=96,
                training_rng_seed=NEW_TRAINING_SEED,data_sampler_seed=SOURCE_TRAINING_SEED,unique_canonical_pre_hits=len(hits)))
        cell_reports.append(dict(world_key=cell['world_key'],source_world_key=source,source_world_id=row['world_id'],arms=per_arm))
    require(arms==12 and prediction_scalars==14*3*64*16,'Input/reference denominators differ')
    completion=config['completion'];require(completion['training_arms']==12 and completion['optimizer_updates']==1152
        and completion['evaluation_models']==14 and completion['evaluation_forwards']==336
        and completion['canonical_windows']==1280 and completion['canonical_labels']==20480
        and completion['fragment_presentations']==9216 and completion['weight_bytes']==5711560416,'A2 budget differs')
    outputs=list((ROOT/'evidence/controlled_scientific').glob('correction_a2_v01_*/**/predictions.npz'))
    require(not outputs,'New A2 predictions exist before input-verification freeze')
    require('torch' not in sys.modules and not any(name in sys.modules for name in ('run_correction_a2_v01','aggregate_correction_a2_v01','correction_a2_scoring_v01')),'Production/model code imported')
    result=dict(status='passed_independent_a2_input_seed_and_reference_provenance',verified_utc=datetime.now(timezone.utc).isoformat(),
        prior_frozen_files_preserved=len(baseline),frozen_execution_files=len(config['frozen_files']),admission=admitted,
        source_reference_payloads_verified=len(ref['files']),original_prediction_arrays=14,original_prediction_scalars=prediction_scalars,
        training_array_and_evaluation_scalars_reconstructed=array_scalars,unique_canonical_pre_hits=canonical_hits,unintended_post_or_repeat_hits=0,
        ordered_model_input_batches_reconstructed=12*96,ordered_model_input_hash_fields_reconstructed=input_hash_fields,
        new_seed_cells=2,source_G_cells=2,source_base_worlds=1,new_base_worlds=0,new_training_arms_planned=12,
        new_optimizer_updates_planned=1152,evaluation_models_planned=14,evaluation_forwards_planned=336,
        source_training_seed=SOURCE_TRAINING_SEED,new_training_rng_seed=NEW_TRAINING_SEED,data_sampler_seed=SOURCE_TRAINING_SEED,
        data_generation_seed=3842651779,new_predictions_exist=0,new_model_execution=False,new_predictions_generated=False,
        new_worlds_generated=False,old_prediction_relabeling=False,statistical_confirmation_claimed=False,
        inference_scope='Targeted existing base02; one additional shared training random stream; two seed values total after completion, no reliable seed distribution estimate.',
        config_sha256=record(CONFIG)['sha256'],design_sha256=record(DESIGN)['sha256'],script_sha256=record(str(Path(__file__).relative_to(ROOT)))['sha256'],worlds=cell_reports)
    with safe(OUT).open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='worlds'},indent=2))

if __name__=='__main__':main()
