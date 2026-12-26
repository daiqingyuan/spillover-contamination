"""Receipt-schema adapter for frozen v01 scientific analysis.

The v01 loader compares a two-field file digest with three-field Drive receipts.
Only digest-field projection and an explicit source-stability check are changed.
Actual receipts are never rewritten. combine/evaluate_gate are imported unchanged.
"""
import argparse
import json
from pathlib import Path
from analyze_spillover_correction_v01 import ROOT,require,record,write_new,combine,evaluate_gate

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
    for f in files:
        require(b['files'][f].get('source_stable_during_copy') is True,'Unstable copied source: '+f)
        require(record(directory/f)=={k:b['files'][f][k] for k in ('bytes','sha256')},'Delivery byte mismatch: '+f)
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
        require(b['files']['prior_part_binding.json'].get('source_stable_during_copy') is True,'Unstable cross-part binding source')
        binding=json.loads((directory/'prior_part_binding.json').read_text());require(record(directory/'prior_part_binding.json')=={k:b['files']['prior_part_binding.json'][k] for k in ('bytes','sha256')},'Cross-part binding changed')
        value['_part1_binding']=binding
    value['_delivery']=dict(backup_manifest=record(directory/'backup_manifest.json'),batch_result=record(directory/'scientific/batch_result.json'),locally_read_back_files=len(files),weights_scope='Prior all-file Drive readback receipt, not a local weight tensor reread')
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part1-run',type=Path,required=True);p.add_argument('--part2-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=combine(load_delivery(a.part1_run,1),load_delivery(a.part2_run,2))
    write_new(a.output,result)
    print(json.dumps(dict(status=result['status'],development_gate_passed=result['development_gate_passed'])))
