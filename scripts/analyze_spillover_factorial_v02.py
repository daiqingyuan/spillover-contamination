"""Frozen whole-study scoring. Both complete parts required; no model execution."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,math
import numpy as np
from aggregate_spillover_stress_v02 import score_three_periods,load_world_predictions,describe,require,FAMILIES,METRICS,POLICIES
import run_spillover_stress_v02 as rt
ROOT=Path(__file__).resolve().parents[1]

def direction(x):return 'lower_error' if x<0 else 'higher_error' if x>0 else 'tie'
def rms(x):return float(np.sqrt(np.mean(np.square(x),dtype=np.float64)))

def analyze(worlds):
    require(len(worlds)==16 and len({w['base_world'] for w in worlds})==8,'Eight complete base worlds required')
    rows={(w['base_world'],w['group_level']):w for w in worlds};bases=sorted({b for b,g in rows})
    require(len(rows)==16 and all((b,g) in rows for b in bases for g in (0,1)),'Duplicate/missing G cell')
    output={}
    for group in ['overall',*FAMILIES]:
        output[group]={}
        def metric_at(b,g,t,m):
            s=rows[b,g]['condition_scores'][t]
            return s['overall'][m] if group=='overall' else s['family_descriptive'][group][m]
        for metric in METRICS:
            get=lambda b,g,t:metric_at(b,g,t,metric)
            grid={f'G{g}_T{t}':describe([get(b,g,t) for b in bases]) for g in (0,1) for t in ['low','high']}
            kg=lambda b,g:rms([get(b,g,'low')['policies'][p]['cross_pre_effect'] for p in POLICIES])
            kt=lambda b,g,t:rms([get(b,g,t)['policies'][p]['own_post_effect'] for p in POLICIES])
            ag_by=[kg(b,1)-kg(b,0) for b in bases]
            at_by=[float(np.mean([kt(b,g,'high')-kt(b,g,'low') for g in (0,1)])) for b in bases]
            ag=float(np.mean(ag_by));at=float(np.mean(at_by));activated=ag>0 and at>0
            primary=grid['G1_Thigh']['comparison']['squared_error_difference_complement_minus_random']['mean']
            contrasts={}
            for method in ['complement','random']:
                b2=lambda b,g,t:get(b,g,t)['pairs'][method]['audit_bias']**2
                contrasts[method]=[dict(base_world=b,
                    G=float(np.mean([b2(b,1,t)-b2(b,0,t) for t in ['low','high']])),
                    T=float(np.mean([b2(b,g,'high')-b2(b,g,'low') for g in (0,1)])),
                    interaction=b2(b,1,'high')-b2(b,1,'low')-b2(b,0,'high')+b2(b,0,'low')) for b in bases]
            bounds=[]
            for b in bases:
                for g in (0,1):
                    for t in ['low','high']:
                        v=get(b,g,t);singles=v['policies']
                        bound=float(np.mean([sum(abs(singles[p][k]) for k in ['cross_pre_effect','own_post_effect','cross_post_effect']) for p in ['E_original','E_complement']]))
                        actual=abs(v['pairs']['complement']['audit_bias'])
                        require(actual<=bound+2e-12*max(1.,bound),'Algebraic remainder bound violated')
                        bounds.append(dict(base_world=b,G=g,T=t,absolute_bias=actual,bound=bound))
            output[group][metric]=dict(grid=grid,activation=dict(A_G=ag,A_T=at,A_G_by_base=ag_by,A_T_by_base=at_by,
                both_activated=activated,interpretation='pressure_activated' if activated else 'pressure_not_activated'),
                high_high_D=primary,direction=direction(primary),paired_factor_contrasts=contrasts,remainder_bounds=bounds)
    primary=output['overall']['scaled_mae']
    return dict(independent_base_worlds=8,factorial_cells=32,results=output,primary=dict(metric='scaled_mae',condition='G=.95,T=.95',
        value=primary['high_high_D'],direction=primary['direction'],pressure_activated=primary['activation']['both_activated'],
        bounded_stress_advantage=primary['activation']['both_activated'] and primary['high_high_D']<0),
        finite_reference_scope='Each method tracks its own realized policy reference; not a common fixed truth',
        confidence_intervals=None,p_values=None,power=None,old_worlds_pooled=0,statistical_confirmation_claimed=False)

def verified_part(folder,part):
    backup=rt.read_json(folder/'backup_manifest.json');config_path=ROOT/f'protocol/spillover_execution_v02_part{part}.json'
    config=rt.validate_execution_config(config_path);keys=set(config['world_order'])
    require(backup['final_full_readback_passed'] is True and backup['scientific_result_passed'] is True,'Incomplete Drive readback')
    require(set(backup['completed_worlds'])==set(backup['world_full_readback_passed'])==keys,'Missing backed-up cell')
    for name,item in backup['files'].items():
        require(item['source_stable_during_copy'] is True,'Unstable copy')
        if not name.endswith('.safetensors'):rt.verify_record(folder/name,{k:item[k] for k in ['bytes','sha256']})
    batch=rt.read_json(folder/'scientific/batch_result.json')
    require(batch['status']=='passed' and batch['part_id']==part and batch['per_cell_scores_only'] is True and batch['final_factorial_analysis'] is False,'Wrong part status')
    require(batch['execution_config_sha256']==rt.file_hash(config_path) and batch['runner_sha256']==rt.file_hash(ROOT/'scripts/run_spillover_stress_v02.py')
        and batch['aggregator_sha256']==rt.file_hash(ROOT/'scripts/aggregate_spillover_stress_v02.py'),'Wrong part source')
    require(batch['batch_run_id']==backup['run_id'] and batch['batch_run_id'].startswith(config['run_prefix']),'Run identity')
    require(len(batch['worlds'])==8 and {w['world_key'] for w in batch['worlds']}==keys,'Part roster')
    binding=rt.read_json(folder/'parallel_pair_binding.json')
    require(rt.validate_binding(binding,part,batch['batch_run_id'],rt.parallel_source())==batch['batch_gpu_name'],'Parallel hardware binding')
    require(binding['shared_sha256']==batch['parallel_pair_shared_sha256'],'Part binding differs from batch')
    recomputed=[]
    for row in batch['worlds']:
        key=row['world_key'];c=rt.load_world_config(config_path,key)
        require(row['base_world']==c['base_world'] and row['group_level']==c['group_level'] and row['part_id']==part,'Cell identity')
        require(row==rt.read_json(folder/'scientific'/key/'result.json'),'Embedded cell differs')
        completion=rt.read_json(folder/'scientific'/key/'completion.json')
        require(rt.read_json(folder/'scientific'/key/'parallel_binding.json')==binding,'Cell has another parallel binding')
        require(row['parallel_pair_shared_sha256']==binding['shared_sha256'],'Cell pair differs')
        pred,ev,masks,families=load_world_predictions(folder/'scientific',c,completion)
        scores=score_three_periods(pred,ev,masks,families)
        require(scores==row['condition_scores'],'Saved scores differ from predictions')
        recomputed.append(dict(row,condition_scores=scores))
    return batch,recomputed

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part1-run',type=Path,required=True);p.add_argument('--part2-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    require(not a.output.exists(),'Final analysis already exists')
    b1,w1=verified_part(a.part1_run,1);b2,w2=verified_part(a.part2_run,2)
    require(b1['batch_gpu_name']==b2['batch_gpu_name'],'Different GPU models across parts')
    require(b1['parallel_pair_shared_sha256']==b2['parallel_pair_shared_sha256'],'Runs belong to different parallel pairs')
    result=dict(status='passed_complete_factorial_analysis',created_utc=datetime.now(timezone.utc).isoformat(),
        source_run_ids=[b1['batch_run_id'],b2['batch_run_id']],gpu=b1['batch_gpu_name'],
        source_sha256=rt.file_hash(Path(__file__)),new_model_execution=False,**analyze(w1+w2))
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
