"""NumPy/filesystem-only replication contract tests; no models or Torch imports."""
from copy import deepcopy
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

import prepare_controlled_exposure as generator
import prepare_controlled_replication_v01 as prep
import run_controlled_replication_world_v01 as p


class ReplicationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch=p.validate_batch_config()
        cls.configs=[p.read_json(p.ROOT/w['configuration']) for w in cls.batch['worlds']]

    def test_exact_seed_hierarchy_and_balanced_order(self):
        rows,order=prep.frozen_seed_rows()
        self.assertEqual(rows,self.batch['worlds']);self.assertEqual(order,self.batch['world_order'])
        self.assertEqual(sum(w['arm_order']==['C','E'] for w in rows),4)
        seeds=[w[k] for w in rows for k in ['data_seed','training_seed']]
        self.assertEqual(len(set(seeds)),16)
        self.assertFalse({20261104,20261105}&set(seeds))

    def test_batch_rejects_in_memory_changes(self):
        for key,value in [('world_count',7),('master_seed',1),('world_order',self.batch['world_order'][::-1])]:
            bad=deepcopy(self.batch);bad[key]=value
            with self.subTest(key=key),self.assertRaises(RuntimeError):p.validate_batch_config(bad)

    def test_batch_byte_or_source_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/p.BATCH_CONFIG;path.parent.mkdir(parents=True)
            path.write_bytes((p.ROOT/p.BATCH_CONFIG).read_bytes()+b' ')
            with self.assertRaisesRegex(RuntimeError,'batch changed'):p.validate_batch_config(root=root)
            path.write_bytes((p.ROOT/p.BATCH_CONFIG).read_bytes())
            for relative in self.batch['frozen_source_files']:
                destination=root/relative;destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes((p.ROOT/relative).read_bytes())
            p.validate_batch_config(root=root)
            (root/'scripts/prepare_controlled_exposure.py').write_bytes(b'altered')
            with self.assertRaisesRegex(RuntimeError,'File content changed'):p.validate_batch_config(root=root)

    def test_all_world_config_data_and_metadata_pins(self):
        for c in self.configs:
            with self.subTest(world=c['world_id']):
                p.validate_config(c);p.verify_frozen(c);p.validate_world_metadata(c)

    def test_world_seed_order_and_dataset_tampering_rejected(self):
        changes=[lambda c:c['training'].update(seed=20261105),
                 lambda c:c['training'].update(data_seed=20261105),
                 lambda c:c.update(arm_order=c['arm_order'][::-1]),
                 lambda c:c.update(dataset_dir='data/controlled/development_v01'),
                 lambda c:c.update(world_id='development_v01_balanced_drift_seed20261104'),
                 lambda c:c['replication'].update(data_generation_seed=20261104),
                 lambda c:c['replication'].update(world_key='world_09'),
                 lambda c:c['replication'].update(training_seeds_per_world=2),
                 lambda c:c['arm_order_provenance'].update(source_master_seed=20261104)]
        for change in changes:
            bad=deepcopy(self.configs[0]);change(bad)
            with self.assertRaises(RuntimeError):p.validate_config(bad)

    def test_optimizer_evaluation_and_scope_cannot_drift(self):
        changes=[lambda c:c['training'].update(learning_rate=1e-4),
                 lambda c:c['training'].update(steps=192),
                 lambda c:c['training'].update(bf16=True),
                 lambda c:c['training'].update(automatic_retry=True),
                 lambda c:c['evaluation'].update(cross_learning=True),
                 lambda c:c['evaluation'].update(scoring_dtype='float32'),
                 lambda c:c['evaluation'].update(confidence_intervals=True),
                 lambda c:c['model'].update(revision='main'),
                 lambda c:c['world'].update(unit_count=128),
                 lambda c:c['repeat_plan'].update(old_development_world_included=True),
                 lambda c:c['frozen_files'].pop(next(iter(c['frozen_files'])))]
        for change in changes:
            bad=deepcopy(self.configs[0]);change(bad)
            with self.assertRaises(RuntimeError):p.validate_config(bad)

    def test_metadata_misassignment_is_detected(self):
        c=self.configs[0];original=p.read_json
        manifest_path=p.ROOT/c['dataset_dir']/'manifest.json'
        for key,value in [('world_id',self.configs[1]['world_id']),('run_order',c['arm_order'][::-1])]:
            def altered(path):
                d=original(path)
                if Path(path)==manifest_path:d[key]=value
                return d
            with mock.patch.object(p,'read_json',side_effect=altered),self.assertRaises(RuntimeError):
                p.validate_world_metadata(c)

    def test_all_world_arrays_reproduce_with_unchanged_generator(self):
        fingerprints=[]
        for c in self.configs:
            manifest=p.validate_world_metadata(c)
            data,meta=generator.build(manifest['config'])
            generator.verify(manifest['config'],data,meta)
            C,stored_meta,_=p.load_training(c,'C');E,_,_=p.load_training(c,'E')
            np.testing.assert_array_equal(data['train_C'],C)
            np.testing.assert_array_equal(data['train_E'],E)
            self.assertEqual(meta,stored_meta)
            with np.load(p.ROOT/c['dataset_dir']/'evaluation.npz',allow_pickle=False) as archive:
                for key,value in data['evaluation'].items():np.testing.assert_array_equal(value,archive[key])
            fingerprints.append(p.array_hash(C))
        self.assertEqual(len(set(fingerprints)),8)
        # Historical evidence is available locally, but intentionally omitted
        # from the new delivery. All eight new-world checks above are mandatory.
        historical=p.ROOT/'data/controlled/development_v01/train_C.npz'
        if historical.is_file():
            with np.load(historical,allow_pickle=False) as archive:
                self.assertNotIn(p.array_hash(archive['fragments']),fingerprints)

    def test_training_reader_only_opens_own_training_archive(self):
        original=np.load
        for arm in ['C','E']:
            seen=[]
            def tracked(path,*args,**kwargs):
                seen.append(Path(path).name);return original(path,*args,**kwargs)
            with mock.patch.object(np,'load',side_effect=tracked):p.load_training(self.configs[0],arm)
            self.assertEqual(seen,[f'train_{arm}.npz'])
        # There is no alternative direct array load in the training body.
        self.assertNotIn('np.load',inspect.getsource(p.do_train))

    def test_both_arm_orders_enforce_predecessor_and_future_absence(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)
            for order in [['C','E'],['E','C']]:
                c={**self.configs[0],'arm_order':order}
                with mock.patch.object(p,'verify_arm') as verify:
                    p.require_training_order(output,order[0],c,{})
                    verify.assert_not_called()
                    p.require_training_order(output,order[1],c,{})
                    verify.assert_called_once_with(output,order[0],c,{})
                future=output/'arms'/order[1];future.mkdir(parents=True)
                with self.assertRaisesRegex(RuntimeError,'Future arm'):p.require_training_order(output,order[0],c,{})
                future.rmdir()

    def test_missing_predecessor_blocks_training_before_runtime(self):
        c=self.configs[0]
        with tempfile.TemporaryDirectory() as td,mock.patch.object(p,'verify_preflight'),\
             mock.patch.object(p,'cuda_runtime') as runtime:
            with self.assertRaises(FileNotFoundError):p.do_train(Path(td),c['arm_order'][1],c,{})
            runtime.assert_not_called()

    def test_incomplete_pair_blocks_evaluation_before_runtime(self):
        c=self.configs[0]
        with tempfile.TemporaryDirectory() as td,mock.patch.object(p,'verify_preflight'),\
             mock.patch.object(p,'cuda_runtime') as runtime:
            with self.assertRaises(FileNotFoundError):p.do_evaluate(Path(td),c,{})
            runtime.assert_not_called();self.assertFalse((Path(td)/'evaluation').exists())

    def test_world_output_identity_and_no_overwrite(self):
        c=self.configs[0]
        good=p.ROOT/'evidence/controlled_scientific/controlled_replication_v01_fixture'/c['replication']['world_key']
        p.validate_world_output(good,c)
        for bad in [good.parent/'world_02',good.parent.parent/'unlabeled'/good.name,good.parent.parent/good.name]:
            with self.assertRaises(RuntimeError):p.validate_world_output(bad,c)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve();output=root/'evidence/controlled_scientific/batch/world'
            p.prepare_run(output,create=True,root=root)
            with self.assertRaises(FileExistsError):p.prepare_run(output,create=True,root=root)
            outside=root/'other';outside.mkdir();(output/'redirect').symlink_to(outside,target_is_directory=True)
            with self.assertRaises(RuntimeError):p.prepare_run(output/'redirect'/'child',create=True,root=root)

    def test_committed_dose_excludes_draws_and_partial_updates(self):
        for c in self.configs:
            C,meta,slots=p.load_training(c,'C')
            ledger={'events':[dict(kind='update_completed',fragment_ids=s) for s in slots]}
            ledger['events'].append(dict(kind='drawn',fragment_ids=slots[0]))
            for arm,n in [('C',0),('E',128)]:
                dose=p.completed_dose(ledger,meta,arm)
                self.assertEqual(dose['fragment_presentations'],768)
                self.assertEqual(dose['canonical_target_pre_window_presentations'],n)
            ledger['events'].pop(0)
            with self.assertRaises(RuntimeError):p.completed_dose(ledger,meta,'E')

    def test_zero_and_reverse_effects_remain_reportable(self):
        c=self.configs[0];_,meta,_=p.load_training(c,'C')
        ev=dict(pre_target=np.ones((64,16)),post_target=np.ones((64,16)),
            assigned_target=np.array([u['assigned_target'] for u in meta['units']]),
            scale_lag7_fixed_pre_context=np.ones(64))
        pred={arm:np.zeros((2,64,16)) for arm in ['F','C','E']}
        self.assertEqual(p.evaluate_predictions(pred,ev,meta)['overall']['scaled_mae']['decomposition']['target_pre_policy_effect'],0)
        pred['E'][0,ev['assigned_target']==1]=-1
        scored=p.evaluate_predictions(pred,ev,meta)
        self.assertEqual(scored['overall']['scaled_mae']['decomposition']['target_pre_policy_effect'],1)
        self.assertIsNone(scored['confidence_intervals']);self.assertIsNone(scored['p_values'])

    def test_preparation_refuses_overwrite_before_generating(self):
        with mock.patch.object(generator,'build') as build,self.assertRaisesRegex(RuntimeError,'overwrite'):
            prep.main()
        build.assert_not_called()


if __name__=='__main__':unittest.main()
