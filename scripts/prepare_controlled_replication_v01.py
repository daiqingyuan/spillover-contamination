"""Materialize exactly eight frozen exploratory worlds, without model execution.

The original DGP implementation is imported unchanged. This script never draws
replacement seeds, selects worlds by characteristics, trains, or predicts.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import numpy as np

import prepare_controlled_exposure as generator
import run_controlled_replication_world_v01 as runner

ROOT = Path(__file__).resolve().parents[1]


def frozen_seed_rows(master_seed=2026110501):
    orders=np.random.default_rng(np.random.SeedSequence([master_seed,0,2])).permutation([0]*4+[1]*4)
    world_order=np.random.default_rng(np.random.SeedSequence([master_seed,0,3])).permutation(np.arange(1,9))
    rows=[]
    for w in range(1,9):
        key=f'world_{w:02d}'
        rows.append(dict(world_key=key,world_id='replication_v01_'+key,
            data_seed=int(np.random.SeedSequence([master_seed,w,0]).generate_state(1,dtype=np.uint32)[0]),
            training_seed=int(np.random.SeedSequence([master_seed,w,1]).generate_state(1,dtype=np.uint32)[0]),
            arm_order=['C','E'] if orders[w-1]==0 else ['E','C'],
            configuration=f'protocol/replication_worlds_v01/{key}.json',
            dataset_dir=f'data/controlled/replication_v01/{key}'))
    return rows,[f'world_{w:02d}' for w in world_order]


def make_world_config(batch, row, root=ROOT):
    c=deepcopy(runner.read_json(root/'protocol/controlled_scientific_pilot_v01.json'))
    c.update(status='frozen_exploratory_replication_world_not_executed',world_id=row['world_id'],
             dataset_dir=row['dataset_dir'],arm_order=row['arm_order'])
    c['arm_order_provenance']=dict(source=runner.BATCH_CONFIG+':worlds',
        algorithm='default_rng(SeedSequence([2026110501,0,2])).permutation([0]*4+[1]*4); 0=C,E; 1=E,C',
        source_master_seed=2026110501,source_numpy_version='2.5.4',
        world_key=row['world_key'],rerandomized_after_results=False)
    c['training'].update(seed=row['training_seed'],data_seed=row['training_seed'])
    c['replication']=dict(batch_id=batch['batch_id'],world_key=row['world_key'],
        batch_config=runner.BATCH_CONFIG,batch_config_sha256=runner.BATCH_SHA256,
        data_generation_seed=row['data_seed'],training_seed=row['training_seed'],
        training_seeds_per_world=1,independent_confirmation=False)
    c['repeat_plan']=dict(current_stage='One of eight frozen exploratory independent worlds',
        independent_world_count=8,training_seeds_per_world=1,
        analysis_unit='world; one fresh paired C/E fit with a world-specific shared training seed',
        old_development_world_included=False,no_inference_from_unit_count=True,
        no_success_condition_on_effect_sign=True)
    paths=[runner.BATCH_CONFIG,'protocol/replication_worlds_v01/data_'+row['world_key']+'.json']
    paths += [row['dataset_dir']+'/'+n for n in
              ['manifest.json','schedule.json','train_C.npz','train_E.npz','evaluation.npz']]
    c['frozen_files']={**batch['frozen_source_files'],**{p:runner.record(root/p) for p in paths}}
    return c


def main():
    batch=runner.validate_batch_config()
    runner.require(np.__version__==batch['numpy_version'], 'Frozen generation NumPy version required')
    rows,world_order=frozen_seed_rows(batch['master_seed'])
    runner.require(rows==batch['worlds'] and world_order==batch['world_order'],
                   'Derived seed/order manifest differs from the frozen batch')
    seeds=[r[k] for r in rows for k in ['data_seed','training_seed']]
    runner.require(len(set(seeds))==16 and not ({20261104,20261105}&set(seeds)),
                   'Seed collision: stop without replacement or reselection')
    directories=[ROOT/'data/controlled/replication_v01',ROOT/'protocol/replication_worlds_v01']
    report_path=ROOT/'evidence/REPLICATION_DATA_PREFLIGHT_v01.json'
    runner.require(not any(p.exists() for p in directories+[report_path]),
                   'Refusing to overwrite existing replication preparation artifacts')
    for path in directories:path.mkdir(parents=True,exist_ok=False)
    original=runner.read_json(ROOT/'protocol/controlled_exposure_config_v0.1.json')
    reports=[]
    for row in rows:
        config=deepcopy(original);config['seed']=row['data_seed']
        config_path=ROOT/'protocol/replication_worlds_v01'/('data_'+row['world_key']+'.json')
        runner.write_json(config_path,config)
        # Generation/verification use the original scientific implementation.
        data,meta=generator.build(config)
        audit=generator.verify(config,data,meta)
        dest=ROOT/row['dataset_dir'];dest.mkdir(exist_ok=False)
        for arm in ['C','E']:np.savez(dest/f'train_{arm}.npz',fragments=data['train_'+arm])
        np.savez(dest/'evaluation.npz',**data['evaluation'])
        runner.write_json(dest/'schedule.json',meta)
        manifest=dict(config=config,config_sha256=runner.file_hash(config_path),
            script_sha256=runner.file_hash(Path(generator.__file__)),
            preparation_script_sha256=runner.file_hash(Path(__file__)),
            batch_config_sha256=runner.BATCH_SHA256,world_id=row['world_id'],
            created_utc=datetime.now(timezone.utc).isoformat(),numpy_version=np.__version__,
            python_version=platform.python_version(),
            files={p.name:runner.file_hash(p) for p in sorted(dest.iterdir())},audit=audit,
            training_executed=False,model_predictions_generated=False,
            seal_status='exploratory_replication_not_confirmatory_holdout',
            training_file_policy='Runner parses only its train_C.npz or train_E.npz plus schedule while training; evaluation.npz is separate',
            run_order=row['arm_order'],run_order_source='Frozen balanced batch allocation; not generator stream999')
        runner.write_json(dest/'manifest.json',manifest)
        world_config=make_world_config(batch,row)
        runner.write_json(ROOT/row['configuration'],world_config)
        runner.validate_config(world_config);runner.verify_frozen(world_config)
        C,schedule,slots=runner.load_training(world_config,'C')
        E,_,_=runner.load_training(world_config,'E')
        runner.validate_pair(schedule,C,E)
        reports.append(dict(**row,audit=audit,world_config=runner.record(ROOT/row['configuration']),
                            files={str(p.relative_to(ROOT)):runner.record(p) for p in sorted(dest.iterdir())}))
    report=dict(status='passed_all_eight_frozen_exploratory_world_data_checks',
        created_utc=datetime.now(timezone.utc).isoformat(),batch_id=batch['batch_id'],
        batch_config_sha256=runner.BATCH_SHA256,world_count=8,world_order=world_order,
        numpy_version=np.__version__,python_version=platform.python_version(),
        original_generator_sha256=runner.file_hash(Path(generator.__file__)),
        preparation_script_sha256=runner.file_hash(Path(__file__)),
        scientific_training_executed=False,model_predictions_generated=False,
        independent_confirmation=False,seed_replacement=False,worlds=reports)
    runner.write_json(report_path,report)
    print(json.dumps(dict(status=report['status'],world_count=8,training_executed=False,
                         report=str(report_path))))


if __name__=='__main__':main()
