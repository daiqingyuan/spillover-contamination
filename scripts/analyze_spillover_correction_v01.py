"""Final four-base development gate; requires both completed serial deliveries."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
from spillover_correction_observable_v01 import require,record,write_new,FAMILIES,METRICS

ROOT=Path(__file__).resolve().parents[1]
SCOPES=('all',)+FAMILIES

def evaluate_gate(worlds):
    require(len(worlds)==8 and {(w['base_world'],w['group_level']) for w in worlds}==
        {(f'base_{b:02d}',g) for b in range(1,5) for g in (0,1)},'All four bases and both G levels required')
    grid={};mapping={}
    for g in (0,1):
        rows=sorted([w for w in worlds if w['group_level']==g],key=lambda w:w['base_world'])
        grid[str(g)]={};mapping[str(g)]={}
        for metric in METRICS:
            grid[str(g)][metric]={};mapping[str(g)][metric]={}
            for scope in SCOPES:
                scores=[w['scores'][metric][scope] for w in rows]
                p=np.asarray([s['pre_only_bias'] for s in scores]);c=np.asarray([s['local00_bias'] for s in scores])
                rmse=lambda a:float(np.sqrt(np.mean(a*a)))
                pr=rmse(p);cr=rmse(c)
                did={t:dict(rmse=rmse(np.asarray([s['original_did'][t]['bias'] for s in scores])),
                    mean_bias=float(np.mean([s['original_did'][t]['bias'] for s in scores]))) for t in ('low_T','high_T')}
                grid[str(g)][metric][scope]=dict(pre_only_rmse=pr,local00_rmse=cr,
                    relative_rmse_reduction=None if pr==0 else 1-cr/pr,
                    improved_bases=int(np.sum(np.abs(c)<np.abs(p))),ties=int(np.sum(np.abs(c)==np.abs(p))),
                    pre_only_mean_bias=float(p.mean()),local00_mean_bias=float(c.mean()),
                    mean_reference=float(np.mean([s['reference'] for s in scores])),original_did=did)
                mapping[str(g)][metric][scope]={period:float(np.sqrt(np.mean([
                    w['same_state_mapping'][metric][scope][period]['rms']**2 for w in rows]))) for period in ('pre','post','repeat')}
    primary=grid['1']['scaled_mae']['all'];raw=grid['1']['mae']['all']
    worsening=[dict(G=g,family=f) for g in (0,1) for f in FAMILIES
        if grid[str(g)]['scaled_mae'][f]['local00_rmse']>1.10*grid[str(g)]['scaled_mae'][f]['pre_only_rmse']]
    mapping_max=max(mapping[str(g)]['scaled_mae'][f]['pre'] for g in (0,1) for f in SCOPES)
    checks=dict(high_G_relative_rmse_reduction_at_least_half=primary['relative_rmse_reduction'] is not None and primary['relative_rmse_reduction']>=.5,
        high_G_corrected_rmse_at_most_005=primary['local00_rmse']<=.005,
        high_G_at_least_three_improved_bases=primary['improved_bases']>=3,
        high_G_raw_mae_rmse_improves=raw['local00_rmse']<raw['pre_only_rmse'],
        no_scaled_family_worsening_over_ten_percent=len(worsening)==0,
        pre_same_state_mapping_rms_at_most_005=mapping_max<=.005)
    return dict(status='passed_complete_analysis',development_gate_passed=all(checks.values()),gate_checks=checks,
        family_worsening=worsening,max_primary_mapping_rms=mapping_max,grid=grid,pooled_same_state_mapping=mapping,
        independent_base_worlds=4,training_cells=8,T_not_counted_as_independent=True,
        statistical_confirmation_claimed=False,confidence_intervals=None,p_values=None,power=None,
        graph='Known true twins; oracle mechanism feasibility only',
        global_interference_warning='Passing same-state checks does not identify arbitrary global spillover; C reference error is mandatory.')

def load_delivery(directory,part):
    directory=Path(directory).absolute();b=json.loads((directory/'backup_manifest.json').read_text())
    config_path=ROOT/f'protocol/spillover_correction_execution_v01_part{part}.json'
    config=json.loads(config_path.read_text());keys=sorted(config['world_order'])
    require(b['final_full_readback_passed'] is True and b['scientific_result_passed'] is True
        and b['copy_readback_passed'] is True and sorted(b['completed_worlds'])==sorted(b['world_full_readback_passed'])==keys,'Incomplete serial delivery')
    files=['scientific/batch_result.json','scientific/candidate_seal.json']
    for key in keys:
        files.extend(f'scientific/{key}/{name}' for name in ['result.json','completion.json','candidate.json'])
        for model in ['F','C','E_original','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3']:
            files.append(f'scientific/{key}/evaluation/{model}/predictions.npz')
    for f in files:require(record(directory/f)==b['files'][f],'Delivery byte mismatch: '+f)
    value=json.loads((directory/'scientific/batch_result.json').read_text())
    require(value['status']=='passed' and value['part_id']==part and value['batch_run_id']==b['run_id']
        and value['execution_config_sha256']==record(config_path)['sha256']
        and value['world_count']==value['completed_worlds']==4 and value['new_policy_count']==36
        and value['actual_total_optimizer_updates']==3456 and value['actual_total_evaluation_forwards']==960
        and value['candidates_sealed_before_reference_scoring'] is True
        and value['per_cell_scores_only'] is True and value['final_correction_analysis'] is False,'Wrong result identity/counts')
    for name,key in [('run_spillover_correction_v01.py','runner_sha256'),('aggregate_spillover_correction_v01.py','aggregator_sha256')]:
        require(value[key]==record(ROOT/'scripts'/name)['sha256'],'Different frozen code')
    require(value['candidate_seal']==record(directory/'scientific/candidate_seal.json'),'Candidate seal changed')
    require(sorted(w['world_key'] for w in value['worlds'])==keys,'Wrong world set')
    for w in value['worlds']:
        expected=next(x for x in config['worlds'] if x['world_key']==w['world_key'])
        require(all(w[k]==expected[k] for k in ['world_key','world_id','base_world','group_level','part_id','data_seed','training_seed','arm_order']),'World roster changed')
        require(json.loads((directory/'scientific'/w['world_key']/'result.json').read_text())==w,'Per-cell saved scores differ')
    if part==2:
        binding=json.loads((directory/'prior_part_binding.json').read_text());require(record(directory/'prior_part_binding.json')==b['files']['prior_part_binding.json'],'Cross-part binding changed')
        value['_part1_binding']=binding
    value['_delivery']=dict(backup_manifest=record(directory/'backup_manifest.json'),batch_result=record(directory/'scientific/batch_result.json'),locally_read_back_files=len(files),weights_scope='Prior all-file Drive readback receipt, not a local weight tensor reread')
    return value

def combine(a,b):
    require(a['part_id']==1 and b['part_id']==2 and a['batch_gpu_name']==b['batch_gpu_name'],'Parts/GPU differ')
    binding=b['_part1_binding']
    require(binding['run_id']==a['batch_run_id'] and binding['gpu']==a['batch_gpu_name']
        and binding['batch_result_sha256']==a['_delivery']['batch_result']['sha256'],'Part 2 not bound to this Part 1')
    result=evaluate_gate(a['worlds']+b['worlds'])
    result.update(created_utc=datetime.now(timezone.utc).isoformat(),parts=[a['_delivery'],b['_delivery']],
        worlds=a['worlds']+b['worlds'],actual_total_optimizer_updates=6912,new_model_execution=False)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part1-run',type=Path,required=True);p.add_argument('--part2-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=combine(load_delivery(a.part1_run,1),load_delivery(a.part2_run,2));write_new(a.output,result)
    print(json.dumps(dict(status=result['status'],development_gate_passed=result['development_gate_passed'])))
