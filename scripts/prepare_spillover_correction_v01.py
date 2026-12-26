"""Fresh four-state correction mechanism inputs; no models or outcomes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import prepare_controlled_exposure as old
from prepare_confirmation_policy_v01 import require, sha, read, record, write
from prepare_complement_policy_v01 import replace_probes, array_hash
from prepare_spillover_stress_v01 import generate, exact_hits_all, mask
ROOT=Path(__file__).resolve().parents[1]
DATA='data/controlled/spillover_correction_v01'
DESIGN='protocol/spillover_correction_design_v01.json'
POLICIES=('C','E_original','E_complement','E_block','E_block_complement','E_P0','E_P1','E_P2','E_P3')
FAMILIES=('ar1','weekly','level_shift','variance_shift')
PERIODS=('pre','post','repeat')

def layout(master):
    labels=old.rng(master,0,20).permutation(POLICIES).tolist()
    shifts=old.rng(master,0,21).permutation(9)[:8].tolist()
    rows=[];orders={}
    for base in range(1,5):
        for g in (0,1):
            i=(base-1)*2+g+1;key=f'world_{i:02d}';s=shifts[i-1]
            rows.append(dict(world_key=key,world_id='spillover_correction_v01_'+key,base_world=f'base_{base:02d}',
                part_id=(base-1)//2+1,group_level=g,group_correlation=(0.,.95)[g],
                data_seed=int(np.random.SeedSequence([master,base,0]).generate_state(1)[0]),
                training_seed=int(np.random.SeedSequence([master,base,1]).generate_state(1)[0]),
                arm_order=labels[s:]+labels[:s],dataset_dir=DATA+'/'+key))
    for part in (1,2):orders[str(part)]=old.rng(master,part,24).permutation([w['world_key'] for w in rows if w['part_id']==part]).tolist()
    return rows,orders

def assignments(seed):
    z=mask(seed,0);b=np.zeros(64,dtype=np.int8);ps=np.zeros((4,64),dtype=np.int8)
    states=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=np.int8)
    for f in range(4):
        selected=old.rng(seed,301,f).permutation(8)[:4]
        for j in selected:b[16*f+2*j:16*f+2*j+2]=1
        phase=old.rng(seed,302,f).permutation(np.repeat(np.arange(4),2))
        cycle=old.rng(seed,303,f).permutation(4)
        for k in range(4):ps[k,16*f:16*f+16]=states[cycle[(phase+k)%4]].reshape(16)
    out=dict(C=np.zeros(64,dtype=np.int8),E_original=z,E_complement=1-z,E_block=b,E_block_complement=1-b)
    out.update({f'E_P{k}':ps[k] for k in range(4)})
    validate_assignments(out);return out

def validate_assignments(m):
    require(set(m)==set(POLICIES),'Policy roster differs')
    for p,a in m.items():
        require(a.shape==(64,) and a.dtype==np.int8 and np.isin(a,[0,1]).all(),'Malformed assignment')
        require(np.all(a.reshape(4,16).sum(1)==(0 if p=='C' else 8)),'Family exposure balance differs')
    require(np.all(m['E_original'].reshape(32,2).sum(1)==1),'Original twin assignment differs')
    require(np.array_equal(m['E_complement'],1-m['E_original']),'Original complement differs')
    require(np.array_equal(m['E_block_complement'],1-m['E_block']),'Block complement differs')
    require(np.array_equal(m['E_block'][::2],m['E_block'][1::2]),'Block twins differ')
    codes=np.stack([2*m[f'E_P{k}'][::2]+m[f'E_P{k}'][1::2] for k in range(4)])
    require(np.array_equal(np.sort(codes,axis=0),np.tile(np.arange(4)[:,None],(1,32))),'Each twin must receive all four states')
    for row in codes:
        for f in range(4):require(np.array_equal(np.bincount(row[f*8:f*8+8],minlength=4),[2,2,2,2]),'Policy state balance differs')

def build_policy(control,ev,original_z,mask,families,batches,policy):
    require(policy in POLICIES,'Unknown policy')
    require(mask.dtype==np.int8 and mask.shape==(64,) and np.isin(mask,[0,1]).all(),'Mask dtype/shape/value differs')
    for family in FAMILIES:
        require(int(mask[families==family].sum())==(0 if policy=='C' else 8),'Policy exposure balance differs')
    train=replace_probes(control,ev['pre_target'],mask)
    wanted=[dict(period='pre',unit_id=int(i),fragment_id=128+int(i),start=128,entirely_in_labels=True)
            for i in np.flatnonzero(mask)]
    require(exact_hits_all(train,ev)==wanted,'Unexpected exact evaluation horizon')
    require(np.array_equal(train[:128],control[:128]) and np.array_equal(train[:,:128],control[:,:128]),'Shared histories/contexts changed')
    units=[dict(unit_id=i,family=str(families[i]),original_Z=int(original_z[i]),policy_exposed=int(mask[i])) for i in range(64)]
    fragments=[dict(fragment_id=k,kind='background' if k<64 else 'early_history' if k<128 else 'probe',
        unit_id=10000+k if k<64 else k%64,original_Z=None if k<64 else int(original_z[k%64]),
        policy_exposed=None if k<64 else int(mask[k%64]),
        label_source=('canonical_eval_pre' if mask[k%64] else 'conditional_alternate') if k>=128 else 'canonical_early_unscored') for k in range(192)]
    schedule=[]
    for i,b in enumerate(batches):
        ids=b['fragment_ids'];require(b['optimizer_step']==i and b['round']==i//24 and len(ids)==len(set(ids))==8,'Batch identity differs')
        schedule.append(dict(optimizer_step=i,round=b['round'],fragment_ids=ids,group_ids=list(range(8)),policy=policy,
                             expected_fragment_batch_array_sha256=array_hash(train[ids])))
    require(len(schedule)==96 and Counter(i for b in schedule for i in b['fragment_ids'])==Counter({i:4 for i in range(192)}),'Schedule dose differs')
    exposure=int(mask.sum())
    audit=dict(policy=policy,exposed_units=exposure,planned_optimizer_updates=96,planned_fragment_presentations=768,
        canonical_target_pre_window_presentations=exposure*4,canonical_target_pre_label_presentations=exposure*64,
        replaced_probe_label_positions=exposure*16,actual_distinct_changed_scalars=int(np.count_nonzero(train!=control)),
        exact_horizon_hits=wanted,actual_optimizer_updates=0,model_predictions_generated=False)
    return train,dict(policy=policy,units=units,fragments=fragments,batches=schedule),audit


def materialize(expected):
    path=ROOT/DESIGN;require(sha(path)==expected,'Frozen design changed');d=read(path)
    require(np.__version__==d['numpy_version'],'NumPy version differs')
    for k,v in d['frozen_source_files'].items():require(record(ROOT/k)==v,'Generator source changed: '+k)
    rows,orders=layout(d['master_seed']);require(rows==d['worlds'] and orders==d['part_orders'],'Layout changed')
    seeds={w[k] for w in rows for k in ('data_seed','training_seed')}
    require(len(seeds)==8 and not seeds.intersection(d['excluded_prior_seeds']),'Seed collision; no redraw')
    out=ROOT/DATA;require(not out.exists(),'Never overwrite frozen data');out.mkdir(parents=True)
    records=[];families=np.repeat(FAMILIES,16)
    for row in rows:
        control,ev,_,batches=generate(row['data_seed'],row['group_correlation'])
        masks=assignments(row['data_seed']);require(np.array_equal(ev['assigned_target'],masks['E_original']),'Original identity changed')
        require(exact_hits_all(control,ev)==[],'C contains a canonical horizon')
        directory=out/row['world_key'];directory.mkdir()
        np.savez(directory/'evaluation.npz',**ev)
        np.savez(directory/'assignments.npz',**{('original_Z' if k=='E_original' else k):v for k,v in masks.items() if k!='C'})
        write(directory/'world_metadata.json',dict(**row,design_sha256=expected,period_order=list(PERIODS),time_correlations=[0.,.95],
            cohort_role='prospective_correction_mechanism_feasibility',new_generated_world=True,independent_unit=row['base_world'],
            pair_ids=np.repeat(np.arange(32),2).tolist(),family_labels=families.tolist(),continuous_time_series_claimed=False))
        audits={}
        for policy in POLICIES:
            train,schedule,audit=build_policy(control,ev,masks['E_original'],masks[policy],families,batches,policy)
            require(exact_hits_all(train,ev)==audit['exact_horizon_hits'],'Unexpected repeat/post horizon exposure')
            arm=directory/policy;arm.mkdir();np.savez(arm/'train.npz',fragments=train);write(arm/'schedule.json',schedule)
            write(arm/'manifest.json',dict(policy=policy,world_key=row['world_key'],world_id=row['world_id'],design_sha256=expected,
                training_seed=row['training_seed'],evaluation_sha256=sha(directory/'evaluation.npz'),assignments_sha256=sha(directory/'assignments.npz'),
                files={n:record(arm/n) for n in ('train.npz','schedule.json')},audit=audit,training_executed=False,model_predictions_exist=False))
            audits[policy]=audit
        records.append(dict(**row,policies=audits))
    result=dict(status='prepared_correction_mechanism_inputs_no_model_results',created_utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=expected,builder_sha256=sha(__file__),independent_base_worlds=4,training_cells=8,factorial_cells=16,
        world_count=8,worlds=records,part_orders=orders,planned_training_arms=72,planned_optimizer_updates=6912,
        planned_evaluation_forwards=1920,actual_optimizer_updates=0,model_predictions_exist=False,old_worlds_reused=0,
        files={str(p.relative_to(out)):record(p) for p in sorted(out.rglob('*')) if p.is_file()})
    write(out/'manifest.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--expected-design-sha256',required=True);a=ap.parse_args()
    r=materialize(a.expected_design_sha256);print(r['status'],len(r['files']))
