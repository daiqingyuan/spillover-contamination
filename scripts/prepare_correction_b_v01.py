"""Materialize two balanced fixed-composition panels on immutable base02 inputs."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
from prepare_complement_policy_v01 import replace_probes,array_hash
from prepare_spillover_stress_v01 import exact_hits_all

ROOT=Path(__file__).resolve().parents[1]
DESIGN='protocol/correction_b_design_v01.json'
DATA='data/controlled/correction_b_v01'
POLICIES=tuple(f'P_{panel}{k}' for panel in ('A','B') for k in range(4))
FAMILIES=('ar1','weekly','level_shift','variance_shift')
PERIODS=('pre','post','repeat')

def require(ok,message):
    if not ok:raise RuntimeError(message)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def record(p):return dict(bytes=Path(p).stat().st_size,sha256=sha(p))
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')

def assignments(panel_seeds):
    states=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=np.int8);out={}
    for panel in ('A','B'):
        rng=np.random.default_rng(panel_seeds[panel])
        masks=np.zeros((4,64),dtype=np.int8)
        for family in range(4):
            phase=rng.permutation(np.repeat(np.arange(4),2))
            cycle=rng.permutation(4)
            for k in range(4):masks[k,16*family:16*family+16]=states[cycle[(phase+k)%4]].reshape(16)
        out.update({f'P_{panel}{k}':masks[k] for k in range(4)})
    validate_assignments(out)
    return out

def validate_assignments(masks):
    require(set(masks)==set(POLICIES),'Panel policy roster differs')
    for mask in masks.values():
        require(mask.shape==(64,) and mask.dtype==np.int8 and np.isin(mask,[0,1]).all(),'Invalid panel mask')
        require(np.all(mask.reshape(4,16).sum(1)==8),'Family exposure count differs')
    for panel in ('A','B'):
        codes=np.stack([2*masks[f'P_{panel}{k}'][::2]+masks[f'P_{panel}{k}'][1::2] for k in range(4)])
        require(np.array_equal(np.sort(codes,axis=0),np.tile(np.arange(4)[:,None],(1,32))),'Pair lacks four-state coverage')
        for row in codes:
            for f in range(4):require(np.array_equal(np.bincount(row[8*f:8*f+8],minlength=4),[2,2,2,2]),'State histogram differs')

def matched_assignments(masks):
    validate_assignments(masks);twin=np.arange(64)^1
    codes={p:2*m+m[twin] for p,m in masks.items()};rows=[]
    for unit in range(64):
        remote=np.array([j for j in range(64) if j not in (unit,unit^1)])
        for state in range(4):
            found={}
            for panel in ('A','B'):
                keys=[p for p in POLICIES if p.startswith('P_'+panel) and codes[p][unit]==state]
                require(len(keys)==1,'No unique unit/state/panel policy');found[panel]=keys[0]
            h=int(np.count_nonzero(masks[found['A']][remote]!=masks[found['B']][remote]))
            require(h>0,'Degenerate remote assignment; abort without redrawing')
            rows.append(dict(unit_id=unit,pair_id=unit//2,family=FAMILIES[unit//16],local_state=f'{state//2}{state%2}',
                policy_A=found['A'],policy_B=found['B'],remote_hamming_excluding_local_pair=h))
    require(len(rows)==256,'Wrong matched-state denominator')
    return rows

def build_policy(control,evaluation,original_z,mask,source_schedule,policy):
    train=replace_probes(control,evaluation['pre_target'],mask)
    hits=[dict(period='pre',unit_id=int(i),fragment_id=128+int(i),start=128,entirely_in_labels=True) for i in np.flatnonzero(mask)]
    require(exact_hits_all(train,evaluation)==hits,'Unexpected evaluation horizon in training')
    require(np.array_equal(train[:128],control[:128]) and np.array_equal(train[:,:128],control[:,:128]),'Unassigned context/history changed')
    units=[dict(unit_id=i,family=FAMILIES[i//16],original_Z=int(original_z[i]),policy_exposed=int(mask[i])) for i in range(64)]
    fragments=[dict(fragment_id=k,kind='background' if k<64 else 'early_history' if k<128 else 'probe',
        unit_id=10000+k if k<64 else k%64,original_Z=None if k<64 else int(original_z[k%64]),
        policy_exposed=None if k<64 else int(mask[k%64]),
        label_source=('canonical_eval_pre' if mask[k%64] else 'conditional_alternate') if k>=128 else 'canonical_early_unscored') for k in range(192)]
    batches=[]
    for i,b in enumerate(source_schedule['batches']):
        ids=b['fragment_ids']
        require(b['optimizer_step']==i and len(ids)==len(set(ids))==8,'Source schedule differs')
        batches.append(dict(optimizer_step=i,round=b['round'],fragment_ids=ids,group_ids=list(range(8)),policy=policy,
            expected_fragment_batch_array_sha256=array_hash(train[ids])))
    require(len(batches)==96 and Counter(i for b in batches for i in b['fragment_ids'])==Counter({i:4 for i in range(192)}),'Ordered schedule dose differs')
    audit=dict(policy=policy,exposed_units=32,planned_optimizer_updates=96,planned_fragment_presentations=768,
        canonical_target_pre_window_presentations=128,canonical_target_pre_label_presentations=2048,
        replaced_probe_label_positions=512,actual_distinct_changed_scalars=int(np.count_nonzero(train!=control)),
        exact_horizon_hits=hits,actual_optimizer_updates=0,model_predictions_generated=False)
    return train,dict(policy=policy,units=units,fragments=fragments,batches=batches),audit

def materialize(expected):
    require(sha(ROOT/DESIGN)==expected,'B design pin differs')
    design=read(ROOT/DESIGN)
    require(np.__version__==design['numpy_version'],'NumPy version differs')
    require(record(__file__)==design['generator'],'Generator source differs')
    for p,item in design['source_files'].items():require(record(ROOT/p)==item,'Source input changed '+p)
    masks=assignments(design['panel_seeds']);matches=matched_assignments(masks)
    out=ROOT/DATA;require(not out.exists(),'Refuse to overwrite prepared B inputs');out.mkdir(parents=True)
    with (out/'matched_assignments.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(matches[0]));w.writeheader();w.writerows(matches)
    write(out/'panel_randomization.json',dict(panel_seeds=design['panel_seeds'],algorithm=design['randomization_algorithm'],
        policies=list(POLICIES),masks={p:m.tolist() for p,m in masks.items()},redraw_performed=False,
        remote_hamming_min=min(x['remote_hamming_excluding_local_pair'] for x in matches),
        remote_hamming_max=max(x['remote_hamming_excluding_local_pair'] for x in matches)))
    worlds=[]
    for source in design['source_worlds']:
        src=ROOT/source['source_dataset_dir'];directory=out/source['source_world_key'];directory.mkdir()
        (directory/'C').mkdir()
        for name in ('train.npz','schedule.json'):(directory/'C'/name).write_bytes((src/'C'/name).read_bytes())
        (directory/'evaluation.npz').write_bytes((src/'evaluation.npz').read_bytes())
        with np.load(src/'C/train.npz',allow_pickle=False) as z:control=z['fragments'].copy()
        with np.load(src/'evaluation.npz',allow_pickle=False) as z:ev={k:z[k].copy() for k in z.files}
        require(exact_hits_all(control,ev)==[],'Control contains a canonical target horizon')
        require(np.array_equal(ev['assigned_target'],source['original_Z']),'Source original assignment differs')
        np.savez(directory/'assignments.npz',original_Z=ev['assigned_target'],**masks)
        write(directory/'world_metadata.json',dict(**source,design_sha256=expected,new_generated_world=False,
            reused_source_inputs=True,independent_base_worlds=1,cohort_role='fixed_composition_assignment_diagnostic',
            family_labels=np.repeat(FAMILIES,16).tolist(),pair_ids=np.repeat(np.arange(32),2).tolist()))
        audits={}
        for policy in POLICIES:
            train,schedule,audit=build_policy(control,ev,ev['assigned_target'],masks[policy],read(src/'C/schedule.json'),policy)
            arm=directory/policy;arm.mkdir();np.savez(arm/'train.npz',fragments=train);write(arm/'schedule.json',schedule)
            write(arm/'manifest.json',dict(policy=policy,world_key=source['source_world_key'],world_id=source['source_world_id'],
                source_world_id=source['source_world_id'],source_training_seed=2275522031,data_sampler_seed=2275522031,
                design_sha256=expected,evaluation_sha256=sha(directory/'evaluation.npz'),assignments_sha256=sha(directory/'assignments.npz'),
                files={name:record(arm/name) for name in ('train.npz','schedule.json')},audit=audit,
                training_executed=False,model_predictions_exist=False))
            audits[policy]=audit
        worlds.append(dict(**source,policies=audits))
    result=dict(status='prepared_fixed_composition_inputs_no_models',created_utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=expected,builder_sha256=sha(__file__),independent_base_worlds=1,new_independent_base_worlds=0,
        source_G_cells=2,worlds=worlds,policies=list(POLICIES),assignment_panels=2,training_seed_values=3,
        fresh_repeats=2,planned_training_models=96,planned_optimizer_updates=9216,actual_optimizer_updates=0,
        model_predictions_exist=False,new_worlds_generated=False,matched_unit_states=256,
        files={str(p.relative_to(out)):record(p) for p in sorted(out.rglob('*')) if p.is_file()})
    write(out/'manifest.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--expected-design-sha256',required=True);a=p.parse_args()
    result=materialize(a.expected_design_sha256);print(json.dumps(dict(status=result['status'],files=len(result['files']))))
