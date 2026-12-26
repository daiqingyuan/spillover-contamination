"""Artificial CPU fixtures for delayed scoring and fresh-batch completeness."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np
import aggregate_confirmation_policy_v02 as a


def arrays():
    rng=np.random.default_rng(72)
    target=rng.normal(size=(2,64,16)).astype(np.float32)
    ev=dict(pre_target=target[0],post_target=target[1],scale_lag7_fixed_pre_context=np.ones(64,dtype=np.float32))
    predictions={model:(target+rng.normal(0,.3,size=target.shape).astype(np.float32)) for model in a.MODELS}
    z=np.tile(np.r_[np.zeros(8,dtype=np.int8),np.ones(8,dtype=np.int8)],4)
    masks=dict(E_original=z,E_complement=1-z,E_random=np.roll(z,4))
    families=np.repeat(a.FAMILIES,16)
    return predictions,ev,masks,families


def fixture(root,key='world_01'):
    directory=root/key;directory.mkdir(parents=True)
    for stage,models in [('arms',a.ARMS),('evaluation',a.MODELS)]:
        for model in models:(directory/stage/model).mkdir(parents=True)
    identity=dict(world_key=key,world_id='confirmation_policy_v01_'+key,source_world_id='confirmation_policy_v01_'+key,
                  new_generated_world=True,runner_sha256='runner',execution_config_sha256='config')
    c=dict(world_key=key,arm_order=list(a.ARMS),training=dict(seed=51),dataset_dir='new_data/'+key)
    completed={}
    for index,model in enumerate(a.MODELS):
        path=directory/'evaluation'/model/'predictions.npz';np.savez(path,median=np.ones((2,64,16),dtype=np.float32))
        evaluation=dict(created_utc=f'2026-11-05T00:{index*4+2:02d}:00+00:00',finished_utc=f'2026-11-05T00:{index*4+3:02d}:00+00:00',
                        model_origin='frozen_base' if model=='F' else 'fresh_trained_policy')
        training=None if model=='F' else dict(created_utc=f'2026-11-05T00:{index*4:02d}:00+00:00',finished_utc=f'2026-11-05T00:{index*4+1:02d}:00+00:00')
        for stage in (evaluation,training):
            if stage is not None:stage['historical_environment_contract']={'batch_gpu_name':'NVIDIA A100-SXM4-40GB','cuda_device_name':'NVIDIA A100-SXM4-40GB'}
        completed[model]=dict(training=training,evaluation=evaluation,prediction_file=str(path),prediction_record=dict(bytes=path.stat().st_size,sha256='fixture'))
    preflight=dict(batch_gpu_name='NVIDIA A100-SXM4-40GB',created_utc='2026-11-05T00:00:00+00:00',batch_run_id='confirmation_policy_v01_fixture')
    rt=SimpleNamespace(ALLOWED_GPUS=('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB'),load_world_config=Mock(return_value=c),stage_identity=Mock(return_value=identity),
        verify_preflight=Mock(return_value=preflight),validate_completed_policy=Mock(side_effect=lambda d,m,c,i:completed[m]),
        verify_record=Mock(),file_hash=lambda p:'fixture_hash',record=lambda p:dict(bytes=0,sha256='fixture_hash'),
        read_json=lambda p:json.loads(Path(p).read_text()))
    return directory,c,identity,completed,preflight,rt


class CompletionTests(unittest.TestCase):
    def test_mixed_model_gpu_in_one_world_is_rejected_without_scoring(self):
        for model,stage in [('F','evaluation'),('C','training'),('E_random','evaluation')]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve();d,c,i,e,p,rt=fixture(root)
                e[model][stage]['historical_environment_contract'].update(
                    cuda_device_name='NVIDIA A100-SXM4-80GB',batch_gpu_name='NVIDIA A100-SXM4-80GB')
                with patch.object(a,'runtime',return_value=rt),patch.object(a,'score_predictions') as score:
                    with self.assertRaisesRegex(RuntimeError,'different GPU'):a.verify_world(root,root/'config','world_01')
                    score.assert_not_called()

    def test_complete_world_never_calls_scoring_or_loads_effect_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();d,c,i,e,p,rt=fixture(root)
            with patch.object(a,'runtime',return_value=rt),patch.object(a,'score_predictions') as score,patch.object(a,'load_world_predictions') as inputs:
                result=a.verify_world(root,root/'config','world_01')
            score.assert_not_called();inputs.assert_not_called()
            self.assertFalse(result['effect_metrics_computed'])
            self.assertEqual(result['actual_optimizer_updates_per_policy'],dict.fromkeys(a.ARMS,96))
            self.assertEqual(result['actual_evaluation_forwards_per_model'],dict.fromkeys(a.MODELS,16))
            self.assertEqual(result['actual_canonical_windows_per_policy']['C'],0)
            self.assertNotIn('overall',result)

    def test_deep_failure_blocks_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();d,c,i,e,p,rt=fixture(root)
            rt.validate_completed_policy.side_effect=RuntimeError('Actual ledger incomplete')
            with patch.object(a,'runtime',return_value=rt),self.assertRaises(RuntimeError):a.verify_world(root,root/'config','world_01')
            self.assertFalse((d/'completion.json').exists())

    def test_missing_or_extra_arm_or_evaluation_refused(self):
        for stage,model in [('arms','C'),('evaluation','F')]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve();d,c,i,e,p,rt=fixture(root)
                moved=d/stage/model;(moved/'predictions.npz').unlink(missing_ok=True);moved.rmdir()
                with patch.object(a,'runtime',return_value=rt),self.assertRaises(RuntimeError):a.verify_world(root,root/'config','world_01')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();d,c,i,e,p,rt=fixture(root);(d/'arms/F').mkdir()
            with patch.object(a,'runtime',return_value=rt),self.assertRaises(RuntimeError):a.verify_world(root,root/'config','world_01')

    def test_historical_world_or_trained_F_rejected(self):
        for mutation in ['old_identity','F_training','old_origin']:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve();d,c,i,e,p,rt=fixture(root)
                if mutation=='old_identity':i['source_world_id']='replication_v01_world_01'
                elif mutation=='F_training':e['F']['training']={}
                else:e['C']['evaluation']['model_origin']='historical'
                with patch.object(a,'runtime',return_value=rt),self.assertRaises(RuntimeError):a.verify_world(root,root/'config','world_01')

    def test_F_first_and_all_arm_chronology_required(self):
        for model,stage in [('F','evaluation'),('C','training'),('E_random','evaluation')]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve();d,c,i,e,p,rt=fixture(root)
                e[model][stage]['created_utc']='2026-11-04T00:00:00+00:00'
                with patch.object(a,'runtime',return_value=rt),self.assertRaises(RuntimeError):a.verify_world(root,root/'config','world_01')

    def test_prediction_cannot_be_borrowed_from_other_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();d,c,i,e,p,rt=fixture(root)
            e['C']['prediction_file']=str(root/'other/evaluation/C/predictions.npz')
            with patch.object(a,'runtime',return_value=rt),self.assertRaises(RuntimeError):a.verify_world(root,root/'config','world_01')

    def test_saved_completion_exact_revalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();d,c,i,e,p,rt=fixture(root)
            with patch.object(a,'runtime',return_value=rt):
                result=a.verify_world(root,root/'config','world_01');(d/'completion.json').write_text(json.dumps(result))
                self.assertEqual(a.verify_world(root,root/'config','world_01',True),result)
                result['effect_metrics_computed']=True;(d/'completion.json').write_text(json.dumps(result))
                with self.assertRaises(RuntimeError):a.verify_world(root,root/'config','world_01',True)


class BatchTests(unittest.TestCase):
    def batch(self,root):
        order=a.EXPECTED_WORLD_KEYS[::-1];items=[]
        for index,key in enumerate(order):
            directory=root/key;directory.mkdir();(directory/'completion.json').write_text('{}')
            items.append(dict(world_key=key,batch_gpu_name='NVIDIA A100-SXM4-40GB',batch_run_id='same_fresh_run',started_utc=f'2026-11-05T{index:02d}:00:00+00:00',
                              finished_utc=f'2026-11-05T{index:02d}:30:00+00:00',effect_metrics_computed=False))
        rt=SimpleNamespace(ALLOWED_GPUS=('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB'),validate_execution_config=lambda p:dict(world_order=order),load_world_config=lambda p,k:dict(world_key=k),
                           record=lambda p:dict(bytes=0,sha256='fixture'),file_hash=lambda p:'fixture')
        return order,items,rt

    def test_scores_wait_for_all_eight_deep_completions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();order,items,rt=self.batch(root);seen=[]
            def verify(d,p,key,require_saved):seen.append(key);return items[order.index(key)]
            def inputs(*args):self.assertEqual(seen,order);return arrays()
            with patch.object(a,'runtime',return_value=rt),patch.object(a,'verify_world',side_effect=verify),patch.object(a,'load_world_predictions',side_effect=inputs):
                result=a.aggregate(root,root/'config')
            self.assertEqual(result['completed_worlds'],8);self.assertEqual(result['actual_total_optimizer_updates'],3072)
            self.assertEqual(result['actual_total_evaluation_forwards'],640);self.assertEqual(result['new_policy_count'],32)
            self.assertTrue(result['all_eight_worlds_validated_before_scoring']);self.assertFalse(result['statistical_confirmation_claimed'])
            self.assertEqual(set(result['family_descriptive']),set(a.FAMILIES))
            self.assertIn('runner_sha256',result)

    def test_eighth_world_failure_prevents_any_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();order,items,rt=self.batch(root)
            def verify(d,p,k,require_saved):
                if k==order[-1]:raise RuntimeError('final world incomplete')
                return items[order.index(k)]
            with patch.object(a,'runtime',return_value=rt),patch.object(a,'verify_world',side_effect=verify),patch.object(a,'load_world_predictions') as inputs,patch.object(a,'score_predictions') as score:
                with self.assertRaises(RuntimeError):a.aggregate(root,root/'config')
                inputs.assert_not_called();score.assert_not_called()

    def test_mixed_gpu_across_worlds_rejected_before_any_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();order,items,rt=self.batch(root)
            items[-1]['batch_gpu_name']='NVIDIA A100-SXM4-80GB'
            with patch.object(a,'runtime',return_value=rt),patch.object(a,'verify_world',side_effect=lambda d,p,k,require_saved:items[order.index(k)]),patch.object(a,'score_predictions') as score:
                with self.assertRaisesRegex(RuntimeError,'Mixed or unreviewed GPU'):a.aggregate(root,root/'config')
                score.assert_not_called()

    def test_all_80gb_worlds_are_preserved_in_batch_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();order,items,rt=self.batch(root)
            for world in items:world['batch_gpu_name']='NVIDIA A100-SXM4-80GB'
            with patch.object(a,'runtime',return_value=rt),patch.object(a,'verify_world',side_effect=lambda d,p,k,require_saved:items[order.index(k)]),patch.object(a,'load_world_predictions',side_effect=lambda *args:arrays()):
                result=a.aggregate(root,root/'config')
            self.assertEqual(result['batch_gpu_name'],'NVIDIA A100-SXM4-80GB')
            self.assertEqual(result['completed_worlds'],8)

    def test_missing_extra_world_and_existing_score_rejected(self):
        for defect in ['missing','extra','world_score','batch_score']:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve();order,items,rt=self.batch(root)
                if defect=='missing':(root/order[0]/'completion.json').unlink()
                elif defect=='extra':(root/'world_09').mkdir()
                elif defect=='world_score':(root/order[0]/'result.json').write_text('{}')
                else:(root/'batch_result.json').write_text('{}')
                with patch.object(a,'runtime',return_value=rt),patch.object(a,'verify_world') as verify,self.assertRaises(RuntimeError):a.aggregate(root,root/'config')
                verify.assert_not_called()

    def test_different_run_and_wrong_world_order_rejected(self):
        for defect in ['run','time']:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp).resolve();order,items,rt=self.batch(root)
                if defect=='run':items[-1]['batch_run_id']='other_run'
                else:items[-1]['started_utc']='2026-11-04T00:00:00+00:00'
                with patch.object(a,'runtime',return_value=rt),patch.object(a,'verify_world',side_effect=lambda d,p,k,require_saved:items[order.index(k)]),patch.object(a,'score_predictions') as score:
                    with self.assertRaises(RuntimeError):a.aggregate(root,root/'config')
                    score.assert_not_called()

    def test_primary_direction_is_exact_prespecified_sign_not_significance(self):
        self.assertEqual(a.direction(-1e-30),'direction_reproduced_in_frozen_batch')
        self.assertEqual(a.direction(0.0),'no_direction_in_frozen_batch')
        self.assertEqual(a.direction(1e-30),'direction_not_reproduced_in_frozen_batch')
        with self.assertRaises(RuntimeError):a.direction(float('nan'))

    def test_actual_five_model_arrays_and_finite_targets(self):
        p,e,m,f=arrays();result=a.score_predictions(p,e,m,f)
        self.assertNotEqual(result['overall']['scaled_mae']['pairs']['complement']['own_exposed_policy_average_effect'],
                            result['overall']['scaled_mae']['pairs']['random']['own_exposed_policy_average_effect'])
        del p['F']
        with self.assertRaises(RuntimeError):a.score_predictions(p,e,m,f)

    def test_summary_scope_is_fresh_design_without_significance(self):
        p,e,m,f=arrays();score=a.score_predictions(p,e,m,f)
        result=a.describe([score['overall']['scaled_mae']]*8)
        self.assertIn('prospectively',result['inference_scope']);self.assertNotIn('development comparison',result['inference_scope'])

    def test_cli_rejects_wrong_output_before_data_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();argv=['x','--config',str(root/'config'),'--results-dir',str(root),'--world','world_01','--output',str(root/'world_01/result.json')]
            with patch('sys.argv',argv),patch.object(a,'verify_world') as verify,self.assertRaises(RuntimeError):a.main()
            verify.assert_not_called()


if __name__=='__main__':unittest.main()
