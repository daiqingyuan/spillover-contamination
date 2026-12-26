"""CPU-only fail-closed checks and tiny real-library serialization/inference test.

No published checkpoint, study training, CUDA execution, effect estimation or
new study data is involved. Existing development arrays are read for integrity.
"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

import run_controlled_scientific_pilot as p


class PilotContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=p.read_json(p.ROOT/'protocol/controlled_scientific_pilot_v01.json')
        cls.C,cls.meta,cls.slots=p.load_training(cls.config,'C')
        cls.E,_,_=p.load_training(cls.config,'E')

    def test_frozen_config_and_bytes(self):
        p.validate_config(self.config); p.verify_frozen(self.config)
        for key,value in [('learning_rate',1e-4),('resume_supported',True),('batch_size',2),('bf16',True)]:
            bad=deepcopy(self.config);bad['training'][key]=value
            with self.subTest(key=key),self.assertRaises(RuntimeError):p.validate_config(bad)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);f=root/'data';f.write_bytes(b'original')
            cfg={'frozen_files':{'data':p.record(f)}}
            p.verify_frozen(cfg,root);f.write_bytes(b'changed')
            with self.assertRaises(RuntimeError):p.verify_frozen(cfg,root)

    def test_pair_target_only_and_schedule_dose(self):
        result=p.validate_pair(self.meta,self.C,self.E)
        self.assertEqual(result['changed_label_scalars'],512)
        bad=self.E.copy();bad[0,0]+=1
        with self.assertRaises(RuntimeError):p.validate_pair(self.meta,self.C,bad)
        bad=self.E.copy();bad[128:,128:]=self.C[128:,128:]
        with self.assertRaises(RuntimeError):p.validate_pair(self.meta,self.C,bad)
        meta=deepcopy(self.meta);meta['batches'][1]=deepcopy(meta['batches'][0])
        with self.assertRaises(RuntimeError):p.validate_schedule(meta,self.C,'C')
        with self.assertRaises(RuntimeError):p.validate_schedule(self.meta,self.E,'C')

    def test_pure_expected_batches_match_official_dataset(self):
        import torch
        from chronos.chronos2.dataset import Chronos2Dataset,DatasetMode
        for arm,fragments in [('C',self.C),('E',self.E)]:
            ds=Chronos2Dataset([torch.from_numpy(r.copy()) for r in fragments],context_length=128,
                prediction_length=16,batch_size=8,output_patch_size=16,min_past=128,mode=DatasetMode.TRAIN)
            expect=p.expected_input_batches(fragments,self.slots)
            for index in [0,47,95]:
                actual=ds._build_batch(self.slots[index])
                self.assertEqual(p.array_hash(actual['context'].numpy()),expect[index]['context_hash'])
                self.assertEqual(p.array_hash(actual['future_target'].numpy()),expect[index]['target_hash'])
                self.assertEqual(p.array_hash(actual['group_ids'].numpy()),expect[index]['group_ids_hash'])
                self.assertTrue(np.isnan(actual['future_covariates'].numpy()).all())

    def test_output_safety_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve()
            dest=root/'evidence/controlled_scientific/run'
            p.prepare_run(dest,create=True,root=root)
            with self.assertRaises(FileExistsError):p.prepare_run(dest,create=True,root=root)
            with self.assertRaises(RuntimeError):p.prepare_run(root/'elsewhere',create=True,root=root)
            elsewhere=root/'elsewhere';elsewhere.mkdir()
            (dest/'link').symlink_to(elsewhere,target_is_directory=True)
            with self.assertRaises(RuntimeError):p.prepare_run(dest/'link'/'child',create=True,root=root)

    def test_missing_or_partial_arm_blocks_evaluation(self):
        with tempfile.TemporaryDirectory() as td:
            output=Path(td)
            with self.assertRaises(FileNotFoundError):p.verify_arm(output,'C',self.config,{})
            arm=output/'arms/C';arm.mkdir(parents=True)
            p.write_json(arm/'result.json',dict(status='training',arm='C'))
            with self.assertRaises(RuntimeError):p.verify_arm(output,'C',self.config,{})

    def test_median_shape_and_no_interpolation(self):
        q=[.1,.5,.9]
        outputs=[np.stack([np.ones(16)*k for k in [1,2,3]])[None] for _ in range(2)]
        np.testing.assert_array_equal(p.extract_native_median(outputs,q,2),np.full((2,16),2))
        for quantiles in [[.1,.4,.9],[.5,.5,.9]]:
            with self.assertRaises(RuntimeError):p.extract_native_median(outputs,quantiles,2)
        with self.assertRaises(RuntimeError):p.extract_native_median(outputs,q,3)
        outputs[0][0,1,0]=np.nan
        with self.assertRaises(RuntimeError):p.extract_native_median(outputs,q,2)

    def test_prediction_group_context_and_target_isolation(self):
        x=np.arange(256,dtype=np.float32).reshape(2,128)
        a=dict(context=x.copy(),future_covariates=np.full((2,16),np.nan,dtype=np.float32),
               group_ids=np.arange(2),num_output_patches=1)
        p.validate_prediction_batch(a,x)
        for key,value in [('group_ids',np.zeros(2)),('context',x[::-1]),
                          ('future_covariates',np.zeros((2,16))),('num_output_patches',2)]:
            bad={**a,key:value}
            with self.subTest(key=key),self.assertRaises(RuntimeError):p.validate_prediction_batch(bad,x)
        with self.assertRaises(RuntimeError):p.validate_prediction_batch({**a,'future_target':np.zeros((2,16))},x)

    def test_actual_dose_counts_commits_not_draws(self):
        audit={'events':[{'kind':'update_completed','fragment_ids':ids} for ids in self.slots]}
        audit['events'].append({'kind':'drawn','fragment_ids':self.slots[0]})
        for arm,expected in [('C',0),('E',128)]:
            d=p.completed_dose(audit,self.meta,arm)
            self.assertEqual(d['fragment_presentations'],768)
            self.assertEqual(d['canonical_target_pre_window_presentations'],expected)
        audit['events'].pop(0)
        with self.assertRaises(RuntimeError):p.completed_dose(audit,self.meta,'E')

    def test_no_effect_and_sign_reversal_are_accepted(self):
        # Artificial prediction controls exercise reporting, not scientific inference.
        n=64;h=16
        ev=dict(pre_target=np.ones((n,h)),post_target=np.ones((n,h)),assigned_target=np.tile([0,1],32),
                scale_lag7_fixed_pre_context=np.ones(n))
        preds={a:np.zeros((2,n,h)) for a in ['F','C','E']}
        zero=p.evaluate_predictions(preds,ev,self.meta)
        self.assertEqual(zero['overall']['mae']['decomposition']['target_pre_policy_effect'],0)
        self.assertIsNone(zero['confidence_intervals'])
        preds['E'][0,ev['assigned_target']==1,:]=-1
        opposite=p.evaluate_predictions(preds,ev,self.meta)
        self.assertEqual(opposite['overall']['mae']['decomposition']['target_pre_policy_effect'],1)
        self.assertIsNone(opposite['p_values'])

    def test_float64_scoring_preserves_tiny_cell_difference(self):
        # A float32 reduction can discard this real difference in native outputs.
        n=64;h=16
        ev=dict(pre_target=np.zeros((n,h),dtype=np.float32),post_target=np.zeros((n,h),dtype=np.float32),
                assigned_target=np.tile([0,1],32),scale_lag7_fixed_pre_context=np.ones(n,dtype=np.float32))
        preds={a:np.ones((2,n,h),dtype=np.float32) for a in ['F','C','E']}
        preds['E'][0,1,0]=np.nextafter(np.float32(1),np.float32(2))
        before=preds['E'].copy()
        result=p.evaluate_predictions(preds,ev,self.meta)
        delta=result['overall']['mae']['decomposition']['target_pre_policy_effect']
        self.assertEqual(delta,float(np.finfo(np.float32).eps)/(16*32))
        np.testing.assert_array_equal(preds['E'],before)
        self.assertEqual(result['scoring_dtype'],'float64')

    def test_real_audit_phase_chain_tamper_rejected(self):
        directory=p.ROOT/'evidence/colab_cuda_completed_v02/startup'
        if not directory.exists():self.skipTest('Previous CUDA evidence not packaged')
        audit=p.read_json(directory/'audit.json')
        expected=p.read_json(directory/'intended_schedule.json')['batches']
        final=p.validate_ledger(audit,expected,2,2)
        self.assertEqual(final,p.read_json(directory/'result.json')['clone_final_state_sha256'])
        changes=[lambda a:a['events'].pop(5),
                 lambda a:a['events'][-1].update(state_before='wrong'),
                 lambda a:a['events'][3]['actual_batch_hashes'].update(target_hash='wrong'),
                 lambda a:a.update(actual_consumed_training_examples=0),
                 lambda a:a['events'][6].update(l2_norm_after_native_clipping=float('nan'))]
        for change in changes:
            a=deepcopy(audit);change(a)
            with self.assertRaises(RuntimeError):p.validate_ledger(a,expected,2,2)

    def test_gate_rejects_previous_B2_run(self):
        path=p.ROOT/'evidence/colab_cuda_completed_v02/startup/result.json'
        if not path.exists():self.skipTest('Previous run not packaged')
        with self.assertRaisesRegex(RuntimeError,'B8'):p.validate_gate(path,self.config)

    def test_gate_data_and_schedule_binding_with_synthetic_receipts(self):
        # Deliberately synthetic fixture, never saved as scientific/CUDA evidence.
        source=p.ROOT/'evidence/colab_cuda_completed_v02/startup'
        if not source.exists():self.skipTest('Previous audit template not packaged')
        gate=p.read_json(source/'result.json'); audit=p.read_json(source/'audit.json')
        fragments=np.arange(8*144,dtype=np.float32).reshape(8,144)
        expected=p.expected_input_batches(fragments,[list(range(8))]*2)
        gate.update(batch_size=8,actual_consumed_training_examples=16)
        audit.update(intended_batches=expected,actual_consumed_training_examples=16)
        for e in audit['events']:
            if 'schedule_index' not in e:continue
            i=e['schedule_index']
            if 'fragment_ids' in e:e['fragment_ids']=list(range(8))
            if e['kind']=='forward_attempted':
                e['actual_batch_hashes']={k:v for k,v in expected[i].items() if k.endswith('_hash')}
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            np.savez(d/'engineering_background.npz',fragments=fragments)
            gate['engineering_data_sha256']=p.file_hash(d/'engineering_background.npz')
            p.write_json(d/'result.json',gate);p.write_json(d/'audit.json',audit)
            p.write_json(d/'intended_schedule.json',{'batches':expected})
            self.assertEqual(p.validate_gate(d/'result.json',self.config)['status'],'passed')
            altered=fragments.copy();altered[0,0]+=1
            np.savez(d/'engineering_background.npz',fragments=altered)
            with self.assertRaisesRegex(RuntimeError,'data hash'):
                p.validate_gate(d/'result.json',self.config)
            # Even editing the receipt's file digest cannot hide a schedule mismatch.
            gate['engineering_data_sha256']=p.file_hash(d/'engineering_background.npz')
            p.write_json(d/'result.json',gate)
            with self.assertRaisesRegex(RuntimeError,'intended input hashes'):
                p.validate_gate(d/'result.json',self.config)


class TinyRealChronosIntegration(unittest.TestCase):
    def test_native_serialization_inference_and_independent_groups(self):
        import torch
        from chronos import Chronos2Pipeline
        from chronos.chronos2.config import Chronos2CoreConfig
        from chronos.chronos2.model import Chronos2Model
        from safetensors.torch import load_file
        quantiles=[.01,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99]
        config=Chronos2CoreConfig(d_model=16,d_kv=8,d_ff=32,num_layers=1,num_heads=2,dropout_rate=0,
            chronos_config=dict(context_length=128,output_patch_size=16,input_patch_size=16,
                input_patch_stride=16,quantiles=quantiles,max_output_patches=1,use_reg_token=True,use_arcsinh=True))
        torch.manual_seed(17)
        model=Chronos2Model(config).to(device='cpu',dtype=torch.float32).eval()
        original={n:p.array_hash(t.detach().numpy()) for n,t in model.state_dict().items()}
        x=np.stack([np.sin(np.arange(128)/7).astype(np.float32),
                    np.cos(np.arange(128)/13).astype(np.float32)])
        with tempfile.TemporaryDirectory() as td:
            pending=Path(td)/'final_model.tmp';model.save_pretrained(str(pending),safe_serialization=True)
            pending.rename(Path(td)/'final_model');saved=Path(td)/'final_model'
            tensors=load_file(str(saved/'model.safetensors'),device='cpu')
            self.assertEqual(original,{n:p.array_hash(t.numpy()) for n,t in tensors.items()})
            pipe=Chronos2Pipeline.from_pretrained(str(saved),device_map='cpu',dtype=torch.float32,local_files_only=True)
            self.assertEqual(original,{n:p.array_hash(t.detach().numpy()) for n,t in pipe.model.state_dict().items()})
            seen=[]
            def hook(model,args,kwargs):
                a={k:v.detach().cpu().numpy() if hasattr(v,'detach') else v for k,v in kwargs.items()}
                seen.append(p.validate_prediction_batch(a,x))
            handle=pipe.model.register_forward_pre_hook(hook,with_kwargs=True)
            try:out=pipe.predict([r.copy() for r in x],prediction_length=16,batch_size=2,context_length=128,cross_learning=False)
            finally:handle.remove()
            med=p.extract_native_median(out,pipe.quantiles,2)
            self.assertEqual(med.shape,(2,16));self.assertTrue(np.isfinite(med).all());self.assertEqual(len(seen),1)
            # Cross-learning disabled: changing the other series must not change series 0.
            other=x.copy();other[1]+=100
            out2=pipe.predict([r.copy() for r in other],prediction_length=16,batch_size=2,context_length=128,cross_learning=False)
            np.testing.assert_allclose(med[0],p.extract_native_median(out2,pipe.quantiles,2)[0],rtol=0,atol=1e-6)
            self.assertEqual(original,{n:p.array_hash(t.detach().numpy()) for n,t in pipe.model.state_dict().items()})


if __name__=='__main__':unittest.main()
