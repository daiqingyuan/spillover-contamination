"""Independent A1 provenance/input checks; no runner, scorer or model imports."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def require(x,m):
    if not x:raise RuntimeError(m)
def read(p):return json.loads((ROOT/p).read_text())
def digest(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def record(p):return dict(bytes=(ROOT/p).stat().st_size,sha256=digest(p))
def main():
    baseline=read('evidence/CORRECTION_A1_EXECUTION_BASELINE_v01.json')['sha256']
    for p,h in baseline.items():require(digest(p)==h,'Prior frozen artifact changed '+p)
    c=read('protocol/correction_a1_execution_v01.json');d=read('protocol/correction_a1_design_v01.json');old=read(d['source_design']['path']);ref=read(c['reference']['path'])
    require(record(c['design']['path'])=={k:c['design'][k] for k in ('bytes','sha256')},'New design pin')
    require(record(c['reference']['path'])=={k:c['reference'][k] for k in ('bytes','sha256')},'Reference manifest pin')
    require(c['worlds']==d['worlds'] and c['world_order']==d['world_order'],'Execution roster')
    require(d['training']==old['training']==c['training'] and d['model']==old['model']==c['model'],'Training/base mismatch')
    require(len(c['worlds'])==4 and len({w['world_key'] for w in c['worlds']})==4,'Repeat identities')
    require({w['repeat_id'] for w in c['worlds']}=={'A','B'} and {w['source_world_key'] for w in c['worlds']}=={'world_03','world_04'},'Original source roster')
    for p,item in c['frozen_files'].items():require(record(p)==item,'Frozen execution file differs '+p)
    require(c['environment']['gpu_names_allowed_exact']==['NVIDIA A100-SXM4-80GB'] and c['environment']['driver_required_exact']=='580.82.07','Original environment match')
    compared_train=0;compared_prediction=0;arms=0;source_records=[]
    for source in ['world_03','world_04']:
        row=next(w for w in old['worlds'] if w['world_key']==source);rw=ref['worlds'][source]
        require(all(row[k]==rw[k] for k in ['world_key','world_id','base_world','group_level','data_seed','training_seed','dataset_dir']),'Historical reference identity')
        olddir=f"evidence/colab_spillover_correction_part1_completed_v01/scientific/{source}"
        with np.load(ROOT/row['dataset_dir']/'evaluation.npz',allow_pickle=False) as a:ev={k:a[k] for k in a.files}
        require(np.isfinite(ev['scale_lag7_fixed_pre_context']).all() and (ev['scale_lag7_fixed_pre_context']>0).all(),'Fixed scale')
        for model,item in rw['models'].items():
            predpath=item['prediction']['path'];require(record(predpath)=={k:item['prediction'][k] for k in ('bytes','sha256')},'Copied reference pin')
            original=olddir+'/evaluation/'+model+'/predictions.npz'
            require((ROOT/predpath).read_bytes()==(ROOT/original).read_bytes(),'Reference reserialized/replaced')
            with np.load(ROOT/predpath,allow_pickle=False) as a:
                require(set(a.files)=={'median'} and a['median'].shape==(3,64,16) and a['median'].dtype==np.float32 and np.isfinite(a['median']).all(),'Native old prediction')
                compared_prediction+=a['median'].size
            evresult=read(item['evaluation_result']['path']);require(evresult['world_id']==row['world_id'] and evresult['source_world_id']==row['world_id'] and evresult['evaluation_model_state_sha256']==item['evaluation_state_sha256'],'Historical evaluation provenance')
            if model=='F':require(item['training_result'] is None and item['training_state_sha256'] is None,'F never trained')
            else:
                tr=read(item['training_result']['path']);require(tr['actual_verified_optimizer_updates']==96 and tr['configuration']['seed']==row['training_seed'] and tr['clone_final_state_sha256']==item['training_state_sha256']==item['evaluation_state_sha256'],'Original state/seed/dose')
            source_records.append(dict(source_world=source,model=model,reference_sha256=item['prediction']['sha256']))
        for cell in [w for w in c['worlds'] if w['source_world_key']==source]:
            require(cell['source_world_id']==row['world_id'] and cell['world_id']!=row['world_id'] and cell['new_generated_world'] is False,'Fresh repeat vs historical source')
            require(cell['source_dataset_dir']==cell['dataset_dir']==row['dataset_dir'] and cell['data_seed']==row['data_seed'] and cell['training_seed']==row['training_seed'],'Repeat changed inputs/seed')
            require(cell['arm_order']==[p for p in row['arm_order'] if p in d['policies']],'Filtered frozen arm order')
            for policy in cell['arm_order']:
                arm=row['dataset_dir']+'/'+policy
                with np.load(ROOT/arm/'train.npz',allow_pickle=False) as a:train=a['fragments']
                schedule=read(arm+'/schedule.json');batches=schedule['batches']
                require(train.shape==(192,144) and train.dtype==np.float32 and np.isfinite(train).all(),'Training archive')
                require(len(batches)==96 and Counter(i for b in batches for i in b['fragment_ids'])==Counter({i:4 for i in range(192)}),'Original 96-update schedule')
                require(all(b['policy']==policy and b['group_ids']==list(range(8)) for b in batches),'Policy/group isolation')
                compared_train+=train.size;arms+=1
    require(arms==24 and compared_prediction==14*3*64*16,'Prepared budget')
    gate=c['comparison_gate'];require(gate['threshold']==.001 and gate['gate_rows']==2*6*3*5==180 and gate['A2_autostart'] is False,'Frozen engineering gate')
    require(c['completion']['optimizer_updates']==24*96==2304 and c['completion']['evaluation_forwards']==4*7*24==672,'Run count')
    result=dict(status='passed_independent_a1_input_and_reference_provenance',verified_utc=datetime.now(timezone.utc).isoformat(),prior_frozen_files_preserved=len(baseline),frozen_execution_files=len(c['frozen_files']),new_repeat_cells=4,source_G_cells=2,source_base_worlds=1,new_base_worlds=0,new_training_arms_planned=arms,new_optimizer_updates_planned=2304,original_prediction_arrays=14,original_prediction_scalars=compared_prediction,training_array_scalars_verified=compared_train,new_model_execution=False,new_predictions_generated=False,new_worlds_generated=False,old_prediction_relabeling=False,source_reference_checks=source_records,config_sha256=digest('protocol/correction_a1_execution_v01.json'),script_sha256=digest(str(Path(__file__).relative_to(ROOT))))
    with (ROOT/'evidence/CORRECTION_A1_INPUT_VERIFICATION_v01.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_reference_checks'},indent=2))
if __name__=='__main__':main()
