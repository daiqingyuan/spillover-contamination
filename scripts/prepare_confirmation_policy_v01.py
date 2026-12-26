"""Materialize the pre-frozen independent validation cohort, without models."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import prepare_controlled_exposure as generator
from prepare_complement_policy_v01 import exact_hits, replace_probes, array_hash

ROOT = Path(__file__).resolve().parents[1]
DESIGN = 'protocol/confirmation_design_v01.json'
DATA = 'data/controlled/confirmation_policy_v01'
POLICIES = ('C','E_original','E_complement','E_random')
FAMILIES = ('ar1','weekly','level_shift','variance_shift')
WILLIAMS = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))


def require(condition,message):
    if not condition: raise RuntimeError(message)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def record(path): return dict(bytes=Path(path).stat().st_size,sha256=sha(path))
def write(path,value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def seed_layout(master):
    labels=np.random.default_rng(np.random.SeedSequence([master,0,20])).permutation(POLICIES).tolist()
    rows=np.random.default_rng(np.random.SeedSequence([master,0,21])).permutation(np.tile(np.arange(4),2)).tolist()
    order=np.random.default_rng(np.random.SeedSequence([master,0,22])).permutation(np.arange(1,9)).tolist()
    worlds=[]
    for i in range(1,9):
        key=f'world_{i:02d}'
        worlds.append(dict(world_key=key,world_id='confirmation_policy_v01_'+key,
            data_seed=int(np.random.SeedSequence([master,i,0]).generate_state(1,dtype=np.uint32)[0]),
            training_seed=int(np.random.SeedSequence([master,i,1]).generate_state(1,dtype=np.uint32)[0]),
            arm_order=[labels[j] for j in WILLIAMS[rows[i-1]]],dataset_dir=DATA+'/'+key))
    return worlds,[f'world_{i:02d}' for i in order],dict(labels=labels,row_indices=rows)


def verify_order(worlds):
    require(len(worlds)==8 and len({w['world_key'] for w in worlds})==8,'Eight distinct worlds required')
    position=Counter((a,j) for w in worlds for j,a in enumerate(w['arm_order']))
    adjacent=Counter((a,b) for w in worlds for a,b in zip(w['arm_order'],w['arm_order'][1:]))
    require(position==Counter({(a,j):2 for a in POLICIES for j in range(4)}),'Position imbalance')
    require(adjacent==Counter({(a,b):2 for a in POLICIES for b in POLICIES if a!=b}),'Adjacent order imbalance')
    require(all(sum(w['arm_order'].index(a)<w['arm_order'].index(b) for w in worlds)==4
                for a in POLICIES for b in POLICIES if a!=b),'Pairwise temporal order imbalance')


def random_mask(master,index,families):
    z=np.zeros(64,dtype=np.int8)
    for j,family in enumerate(FAMILIES):
        ids=np.flatnonzero(families==family)
        require(len(ids)==16,'Wrong family size')
        r=np.random.default_rng(np.random.SeedSequence([master,index,2,j]))
        z[r.permutation(ids)[:8]]=1
    return z


def build_policy(control,ev,original_z,mask,families,batches,policy):
    require(policy in POLICIES,'Unknown policy')
    require(mask.dtype==np.int8 and mask.shape==(64,) and np.isin(mask,[0,1]).all(),'Mask dtype/shape/value differs')
    for family in FAMILIES:
        require(int(mask[families==family].sum())==(0 if policy=='C' else 8),'Policy exposure balance differs')
    train=replace_probes(control,ev['pre_target'],mask)
    wanted=[dict(period='pre',unit_id=int(i),fragment_id=128+int(i),start=128,entirely_in_labels=True)
            for i in np.flatnonzero(mask)]
    require(exact_hits(train,ev)==wanted,'Unexpected exact evaluation horizon')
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


def materialize(design_path,expected_sha,output,root=ROOT):
    require(sha(design_path)==expected_sha,'Pre-frozen design SHA differs')
    design=read(design_path)
    require(design['design_id']=='confirmation_policy_v01' and design['status_at_freeze']=='before_new_world_generation_or_model_results','Design not frozen prospectively')
    require(np.__version__==design['numpy_version'],'Generation NumPy version differs')
    for name,item in design['frozen_source_files'].items():require(record(root/name)==item,'Generator/source changed: '+name)
    worlds,order,layout=seed_layout(design['master_seed'])
    require(worlds==design['worlds'] and order==design['world_order'] and layout==design['order_layout'],'Seed/order recipe differs')
    verify_order(worlds)
    seeds=[w[k] for w in worlds for k in ('data_seed','training_seed')]
    require(len(set(seeds))==16 and not set(seeds).intersection(design['excluded_prior_seeds']),'Seed collision; stop without redraw')
    require(output.resolve()==(root/DATA).resolve() and not output.exists(),'Output exists or differs')
    output.mkdir(parents=True,exist_ok=False)
    records=[]
    for index,w in enumerate(worlds,1):
        cfg=deepcopy(design['generator_config']);cfg['seed']=w['data_seed']
        data,source=generator.build(cfg);generator.verify(cfg,data,source)
        ev=data['evaluation'];z=ev['assigned_target'];families=np.array([u['family'] for u in source['units']])
        require(exact_hits(data['train_C'],ev)==[],'Control contains canonical horizon')
        masks=dict(C=np.zeros(64,dtype=np.int8),E_original=z.copy(),E_complement=(1-z).astype(np.int8),
                   E_random=random_mask(design['master_seed'],index,families))
        directory=output/w['world_key'];directory.mkdir()
        np.savez(directory/'evaluation.npz',**ev)
        np.savez(directory/'assignments.npz',original_Z=z,E_complement=masks['E_complement'],E_random=masks['E_random'])
        metadata=dict(**w,generator_config=cfg,design_sha256=expected_sha,generator_sha256=sha(generator.__file__),
                      units=source['units'],families=list(FAMILIES),new_generated_world=True,
                      cohort_role='prospective_independent_validation',scientific_training_executed=False)
        write(directory/'world_metadata.json',metadata)
        policy_audits={}
        for policy in POLICIES:
            train,schedule,audit=build_policy(data['train_C'],ev,z,masks[policy],families,source['batches'],policy)
            if policy=='E_original':require(np.array_equal(train,data['train_E']),'Original E differs from unchanged generator')
            arm=directory/policy;arm.mkdir();np.savez(arm/'train.npz',fragments=train);write(arm/'schedule.json',schedule)
            manifest=dict(policy=policy,world_key=w['world_key'],world_id=w['world_id'],design_sha256=expected_sha,
                training_seed=w['training_seed'],evaluation_sha256=sha(directory/'evaluation.npz'),
                assignments_sha256=sha(directory/'assignments.npz'),files={n:record(arm/n) for n in ('train.npz','schedule.json')},
                audit=audit,training_executed=False,model_predictions_exist=False)
            write(arm/'manifest.json',manifest);policy_audits[policy]=audit
        records.append(dict(**w,policies=policy_audits,random_overlap_with_original_by_family={f:int(np.sum(z[families==f]*masks['E_random'][families==f])) for f in FAMILIES}))
    manifest=dict(status='prepared_independent_validation_inputs_no_model_results',created_utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=expected_sha,builder_sha256=sha(__file__),world_count=8,new_worlds_generated=8,old_worlds_reused=0,
        training_policies=list(POLICIES),planned_training_arms=32,planned_optimizer_updates=3072,
        actual_optimizer_updates=0,model_predictions_exist=False,cohort_role='prospective_independent_validation',
        world_order=order,worlds=records,
        files={str(f.relative_to(output)):record(f) for f in sorted(output.rglob('*')) if f.is_file()})
    write(output/'manifest.json',manifest)
    return manifest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--expected-design-sha256',required=True)
    args=ap.parse_args()
    result=materialize(ROOT/DESIGN,args.expected_design_sha256,ROOT/DATA)
    print(json.dumps(dict(status=result['status'],worlds=8,policies=32,payload_files=len(result['files']),
        actual_updates=0,manifest_sha256=sha(ROOT/DATA/'manifest.json')),indent=2))


if __name__=='__main__': main()
