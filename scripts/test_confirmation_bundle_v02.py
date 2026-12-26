"""CPU-only tests of the shipped 07 orchestration, backup, and extracted closure.

The fake process records test control flow and backup contracts, not ML results.
The extracted-package test validates the real frozen arrays without Torch.
"""
import ast
import contextlib
from datetime import datetime,timezone
import hashlib
import io
import json
import os
from pathlib import Path,PurePosixPath
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

import build_confirmation_colab_bundle_v02 as bundle
GPU='NVIDIA A100-SXM4-80GB'


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def identity(key,project):
    return dict(status='passed',world_key=key,world_id='confirmation_policy_v01_'+key,
        source_world_id='confirmation_policy_v01_'+key,new_generated_world=True,batch_run_id='fixture',
        execution_config_sha256=bundle.sha((project/bundle.CONFIG).read_bytes()),
        runner_sha256=bundle.sha((project/bundle.RUNNER_PATH).read_bytes()),
        aggregator_sha256=bundle.sha((project/bundle.AGGREGATOR_PATH).read_bytes()),
        batch_gpu_name=GPU,
        historical_environment_contract={'cuda_device_name':GPU,'batch_gpu_name':GPU},
        independent_validation_design=True,development_only=False,statistical_confirmation_claimed=False)


def fixture_world(key,project,science):
    result=identity(key,project)
    result.update(new_policy_count=4,evaluation_model_count=5,
        actual_optimizer_updates_per_policy={p:96 for p in bundle.ARMS},
        actual_evaluation_forwards_per_model={p:16 for p in bundle.MODELS},
        effect_metrics_computed=False,scoring_deferred_until_all_eight_worlds_validated=True,
        model_predictions_saved=True,final_model_weights_saved=True)
    for arm in bundle.ARMS:
        p=science/key/'arms'/arm/'final_model/model.safetensors';p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes((key+arm+' weight fixture').encode())
        write_json(science/key/'arms'/arm/'audit.json',dict(forward_attempted=96,update_completed=96))
    for model in bundle.MODELS:
        for name in ['result.json','predictions.npz','prediction_audit.json','evaluation_model_state.json']:
            p=science/key/'evaluation'/model/name;p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(b'fixture-not-model-output')
    write_json(science/key/'completion.json',result)
    return result


def fixture_final(project,science):
    worlds=[]
    for key in bundle.EXPECTED_WORLD_KEYS:
        result=json.loads((science/key/'completion.json').read_text())
        result.update(effect_metrics_computed=True,all_eight_worlds_validated_before_scoring=True)
        write_json(science/key/'result.json',result);worlds.append(result)
    result=identity('world_01',project)
    result.update(world_count=8,completed_worlds=8,new_policy_count=32,actual_total_optimizer_updates=3072,
        actual_total_evaluation_forwards=640,effect_metrics_computed=True,
        all_eight_worlds_validated_before_scoring=True,worlds=worlds)
    write_json(science/'batch_result.json',result)
    return result


@contextlib.contextmanager
def mirror_fixture():
    with tempfile.TemporaryDirectory() as directory:
        base=Path(directory).resolve();project=base/'project';project.mkdir()
        for name in [bundle.CONFIG,bundle.RUNNER_PATH,bundle.AGGREGATOR_PATH]:
            p=project/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(name)
        evidence=base/'evidence';evidence.mkdir();startup=base/'gate';startup.mkdir()
        write_json(evidence/'preinstall_environment.json',{'status':'passed_static_gate','gpu':GPU})
        write_json(startup/'result.json',{'status':'passed','platform':{'cuda_device_name':GPU}})
        science=base/'science';science.mkdir();remote=base/'remote';remote.mkdir()
        def atomic_bytes(path,payload):
            path.parent.mkdir(parents=True,exist_ok=True)
            temporary=path.with_name(path.name+'.tmp');temporary.write_bytes(payload);temporary.replace(path)
        ns=dict(Path=Path,PurePosixPath=PurePosixPath,hashlib=hashlib,json=json,datetime=datetime,timezone=timezone,
            PROJECT_ROOT=project,EVIDENCE=evidence,STARTUP=startup,SCIENTIFIC=science,REMOTE_RUN=remote,
            RUN_ID='fixture',SCIENTIFIC_STARTED=False,atomic_bytes=atomic_bytes)
        exec(compile(bundle.MIRROR,'<actual-07-mirror>','exec'),ns)
        yield SimpleNamespace(base=base,project=project,evidence=evidence,science=science,remote=remote,ns=ns)


class ConfirmationBundleTests(unittest.TestCase):
    def test_mirror_unscored_worlds_never_claim_scientific_completion(self):
        with mirror_fixture() as f:
            (f.evidence/'log.txt').write_text('start')
            pending=f.science/'world_01/arms/C/final_model.tmp';pending.mkdir(parents=True)
            (pending/'model.safetensors').write_bytes(b'uncommitted')
            receipt=f.ns['mirror_evidence'](force_verify=True)
            self.assertEqual(len(receipt['files']),3);self.assertFalse(receipt['final_full_readback_passed'])
            for key in bundle.EXPECTED_WORLD_KEYS:
                fixture_world(key,f.project,f.science)
                receipt=f.ns['mirror_evidence'](force_verify=True,verify_world=key)
                self.assertIn(key,receipt['world_full_readback_passed'])
                self.assertFalse(receipt['scientific_result_passed'])
                self.assertFalse(receipt['final_full_readback_passed'])
            self.assertEqual(receipt['completed_worlds'],bundle.EXPECTED_WORLD_KEYS)

    def test_final_readback_requires_scores_progress_and_global_pass(self):
        with mirror_fixture() as f:
            for key in bundle.EXPECTED_WORLD_KEYS:fixture_world(key,f.project,f.science)
            fixture_final(f.project,f.science)
            self.assertFalse(f.ns['mirror_evidence'](force_verify=True)['final_full_readback_passed'])
            progress=dict(status='passed',run_id='fixture',current_stage='final_readback',completed_worlds=bundle.EXPECTED_WORLD_KEYS)
            write_json(f.evidence/'confirmation_progress.json',progress)
            self.assertFalse(f.ns['mirror_evidence'](force_verify=True,verify_world='world_08')['final_full_readback_passed'])
            receipt=f.ns['mirror_evidence'](force_verify=True)
            self.assertTrue(receipt['final_full_readback_passed'])
            self.assertEqual(len([p for p in receipt['files'] if p.endswith('model.safetensors')]),32)
            self.assertEqual(len([p for p in receipt['files'] if p.endswith('predictions.npz')]),40)
            self.assertEqual(json.loads((f.remote/'backup_manifest.json').read_text()),receipt)
            self.assertFalse(f.ns['mirror_evidence']()['final_full_readback_passed'])
            progress['run_id']='previous';write_json(f.evidence/'confirmation_progress.json',progress)
            self.assertFalse(f.ns['mirror_evidence'](force_verify=True)['final_full_readback_passed'])

    def test_weight_cache_and_same_size_corruption_final_rehash(self):
        with mirror_fixture() as f:
            fixture_world('world_01',f.project,f.science)
            f.ns['mirror_evidence'](force_verify=True,verify_world='world_01')
            target=f.remote/'scientific/world_01/arms/C/final_model/model.safetensors'
            before=target.stat();f.ns['mirror_evidence']()
            self.assertEqual(target.stat().st_mtime_ns,before.st_mtime_ns)
            payload=bytearray(target.read_bytes());payload[0]^=1;target.write_bytes(payload)
            os.utime(target,ns=(before.st_atime_ns,before.st_mtime_ns))
            with self.assertRaisesRegex(RuntimeError,'readback'):f.ns['mirror_evidence'](force_verify=True)

    def test_world_identity_partial_training_and_missing_outputs_block_completion(self):
        with mirror_fixture() as f:
            result=fixture_world('world_01',f.project,f.science);path=f.science/'world_01/completion.json'
            self.assertTrue(f.ns['world_completion']('world_01'))
            for field,value in [('world_id','replication_v01_world_01'),('source_world_id','old'),
                    ('new_generated_world',False),('batch_run_id','previous'),('execution_config_sha256','wrong'),
                    ('batch_gpu_name','NVIDIA A100-SXM4-40GB'),
                    ('aggregator_sha256','wrong'),('statistical_confirmation_claimed',True),('effect_metrics_computed',True),
                    ('actual_optimizer_updates_per_policy',{p:95 for p in bundle.ARMS}),
                    ('actual_evaluation_forwards_per_model',{p:15 for p in bundle.MODELS})]:
                with self.subTest(field=field):
                    altered=dict(result);altered[field]=value;write_json(path,altered)
                    self.assertFalse(f.ns['world_completion']('world_01'))
            write_json(path,result)
            for name in ['arms/C/final_model/model.safetensors','evaluation/F/predictions.npz',
                         'evaluation/E_random/prediction_audit.json','evaluation/E_complement/evaluation_model_state.json']:
                p=f.science/'world_01'/name;payload=p.read_bytes();p.unlink()
                self.assertFalse(f.ns['world_completion']('world_01'));p.write_bytes(payload)

    def test_final_world_scores_and_batch_must_match(self):
        with mirror_fixture() as f:
            for key in bundle.EXPECTED_WORLD_KEYS:fixture_world(key,f.project,f.science)
            batch=fixture_final(f.project,f.science)
            self.assertTrue(f.ns['final_batch_completion'](bundle.EXPECTED_WORLD_KEYS))
            self.assertFalse(f.ns['final_batch_completion'](bundle.EXPECTED_WORLD_KEYS[:-1]))
            path=f.science/'world_08/result.json';result=json.loads(path.read_text())
            changed=dict(result,extra='not in batch');write_json(path,changed)
            self.assertFalse(f.ns['final_batch_completion'](bundle.EXPECTED_WORLD_KEYS))
            write_json(path,result)
            for field,value in [('completed_worlds',7),('new_policy_count',31),('actual_total_evaluation_forwards',639),
                                ('batch_gpu_name','NVIDIA A100-SXM4-40GB'),
                                ('all_eight_worlds_validated_before_scoring',False),('statistical_confirmation_claimed',True)]:
                altered=dict(batch);altered[field]=value;write_json(f.science/'batch_result.json',altered)
                self.assertFalse(f.ns['final_batch_completion'](bundle.EXPECTED_WORLD_KEYS))

    def test_evidence_symlinks_and_oversized_artifacts_rejected(self):
        with mirror_fixture() as f:
            link=f.evidence/'link';link.symlink_to(f.project/bundle.CONFIG)
            with self.assertRaisesRegex(RuntimeError,'symlink'):f.ns['mirror_evidence']()
            link.unlink()
            giant=f.evidence/'giant.bin'
            with giant.open('wb') as stream:stream.truncate(1024**3+1)
            with self.assertRaisesRegex(RuntimeError,'1 GiB'):f.ns['evidence_files']()

    def _orchestration(self,case):
        functions=[n for n in ast.parse(bundle.BATCH).body if isinstance(n,ast.FunctionDef)]
        completions=[n for n in ast.parse(bundle.MIRROR).body if isinstance(n,ast.FunctionDef) and n.name in ['bound_batch_gpu','world_completion','final_batch_completion']]
        config=json.loads((bundle.ROOT/bundle.CONFIG).read_text())
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory).resolve();project=base/'source';project.mkdir()
            evidence=base/'evidence';evidence.mkdir();science=project/'evidence/controlled_scientific/confirmation_policy_v02_fixture'
            config_path=project/bundle.CONFIG;config_path.parent.mkdir(parents=True);config_path.write_bytes((bundle.ROOT/bundle.CONFIG).read_bytes())
            runner=project/bundle.RUNNER_PATH;runner.parent.mkdir();runner.write_text('fixture runner')
            aggregator=project/bundle.AGGREGATOR_PATH;aggregator.write_text('fixture aggregator')
            startup=base/('old_gate' if case=='old_gate' else 'fixture_b8_gate');startup.mkdir()
            write_json(startup/'result.json',{'status':'passed','platform':{'cuda_device_name':GPU}})
            write_json(evidence/'preinstall_environment.json',{'status':'passed_static_gate','gpu':
                'NVIDIA A100-SXM4-40GB' if case=='static_gate_gpu_mismatch' else GPU})
            worlds={w['world_key']:w for w in config['worlds']};calls=[];mirrored=[];completed=[]
            def stream_hash(path):return bundle.sha(Path(path).read_bytes())
            def fake_supervise(label,command,timeout_seconds,env=None,absolute_deadline=None):
                calls.append(label);self.assertIsNotNone(absolute_deadline);self.assertLessEqual(timeout_seconds,1200)
                output=Path(command[command.index('--output')+1])
                if command[1]==str(aggregator):
                    if '--world' in command:
                        key=command[command.index('--world')+1]
                        if case=='completion_failure':raise RuntimeError('Fixture completion failure')
                        fixture_world(key,project,science);completed.append(key)
                    else:
                        self.assertEqual(completed,config['world_order'])
                        self.assertFalse(any((science/k/'result.json').exists() for k in config['world_order']))
                        if case=='batch_aggregate_failure':raise RuntimeError('Fixture batch failure')
                        fixture_final(project,science)
                    return
                key=command[command.index('--world')+1];stage=command[command.index('--stage')+1]
                if stage=='preflight':
                    if case=='preflight_failure':raise RuntimeError('Fixture preflight failure')
                    output.mkdir(parents=True,exist_ok=False);return
                policy=command[command.index('--policy')+1]
                result=identity(key,project);result.update(policy_id=policy,arm=policy)
                if case=='wrong_world':result['world_id']='replication_v01_'+key
                if case=='wrong_policy':result['policy_id']='E'
                if case=='wrong_gpu':result['historical_environment_contract']['cuda_device_name']='NVIDIA A100-SXM4-40GB'
                if stage=='train':
                    self.assertNotEqual(policy,'F')
                    if case=='train_failure':raise RuntimeError('Fixture training failure')
                    expected=config['model']['expected_initial_state_sha256']
                    result.update(actual_verified_optimizer_updates=95 if case=='partial_train' else 96,
                        actual_forward_calls=96,actual_consumed_training_examples=768,base_all_state_unchanged=True,
                        base_initial_state_sha256=expected,base_final_state_sha256=expected,final_weights_serialization_verified=True)
                    write_json(output/'arms'/policy/'result.json',result)
                elif stage=='evaluate':
                    result.update(actual_forward_calls=15 if case=='partial_eval' else 16,independent_univariate_inputs=128,
                        prediction_shape=[2,64,16],native_prediction_dtype='float32',model_predictions_saved=True,
                        model_origin='frozen_base' if policy=='F' else 'fresh_trained_policy',
                        effect_metrics_computed=False,model_state_unchanged=True)
                    if case=='wrong_F_origin':result['model_origin']='historical_F'
                    write_json(output/'evaluation'/policy/'result.json',result)
                else:raise AssertionError(stage)
            def fake_mirror(force_verify=False,verify_world=None):
                mirrored.append((force_verify,verify_world))
                if case=='backup_failure':raise RuntimeError('Fixture Drive failure')
                return dict(world_full_readback_passed=[] if case=='world_readback_incomplete' else list(completed),files={},
                    final_full_readback_passed=case!='final_readback_incomplete' and len(completed)==8 and (science/'batch_result.json').exists())
            ns=dict(PROJECT_ROOT=project,SCIENTIFIC=science,EVIDENCE=evidence,LOCAL_RUN=base,EXEC_CONFIG=config_path,
                RUNNER=runner,AGGREGATOR=aggregator,PYTHON=Path('/fake/python'),STARTUP=startup,REMOTE_RUN=base/'drive',
                RUN_ID='fixture',TRAIN_ENV={},SCIENTIFIC_STARTED=False,EXPECTED_WORLD_KEYS=bundle.EXPECTED_WORLD_KEYS,
                ARMS=bundle.ARMS,MODELS=bundle.MODELS,json=json,time=time,
                ALLOWED_GPUS=('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB'),
                shutil=SimpleNamespace(disk_usage=lambda path:SimpleNamespace(free=1 if case=='insufficient_space' else 64*1024**3)),
                stream_hash=stream_hash,write_json=write_json,supervise=fake_supervise,mirror_evidence=fake_mirror)
            exec(compile(ast.Module(body=completions+functions,type_ignores=[]),'<actual-07-orchestration>','exec'),ns)
            with contextlib.redirect_stdout(io.StringIO()):
                if case=='complete':ns['run_confirmation_batch']()
                else:
                    with self.assertRaises(RuntimeError):ns['run_confirmation_batch']()
            if case=='complete':
                expected=[]
                for index,key in enumerate(config['world_order']):
                    prefix='world_'+str(index+1).zfill(2)+'_'+key
                    expected.extend([prefix+'_preflight',prefix+'_evaluate_F'])
                    for policy in worlds[key]['arm_order']:expected.extend([prefix+'_train_'+policy,prefix+'_evaluate_'+policy])
                    expected.append(prefix+'_completion')
                self.assertEqual(calls,expected+['aggregate_all_eight_worlds']);self.assertEqual(len(calls),89)
                self.assertEqual(len([m for m in mirrored if m[1] is not None]),80)
                with self.assertRaisesRegex(RuntimeError,'replay'):ns['run_confirmation_batch']()
            elif case not in ['batch_aggregate_failure','final_readback_incomplete']:
                self.assertFalse(any(c.startswith('world_02_') for c in calls));self.assertNotIn('aggregate_all_eight_worlds',calls)
            if case in ['old_gate','insufficient_space','static_gate_gpu_mismatch']:self.assertFalse(calls);self.assertFalse(science.exists())
            else:
                progress=json.loads((evidence/'confirmation_progress.json').read_text())
                self.assertEqual(progress['status'],'passed' if case=='complete' else 'failed')
                if case=='backup_failure':self.assertTrue((evidence/'confirmation_backup_failure.json').is_file())

    def test_shipped_orchestration_complete_f_first_four_arms_all_eight_then_score(self):
        self._orchestration('complete')

    def test_shipped_orchestration_failure_cases_stop_and_save(self):
        for case in ['preflight_failure','train_failure','partial_train','partial_eval','wrong_world','wrong_policy',
                     'wrong_F_origin','backup_failure','world_readback_incomplete','completion_failure',
                     'batch_aggregate_failure','final_readback_incomplete','old_gate','insufficient_space',
                     'wrong_gpu','static_gate_gpu_mismatch']:
            with self.subTest(case=case):self._orchestration(case)

    def test_extracted_closure_actual_32_arrays_new_data_and_same_run_gate(self):
        config=json.loads((bundle.ROOT/bundle.CONFIG).read_text());paths=bundle.source_paths(config)
        self.assertEqual(len([p for p in paths if p.startswith('data/controlled/confirmation_policy_v01/')]),121)
        self.assertFalse(any(p.startswith('evidence/') or p.endswith('.safetensors') for p in paths))
        self.assertFalse(any(p.startswith('data/controlled/') and not p.startswith('data/controlled/confirmation_policy_v01/') for p in paths))
        with tempfile.TemporaryDirectory() as directory:
            project=Path(directory).resolve()/'Pretraining_Exposure_Audit'
            for relative in paths:
                out=project/relative;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((bundle.ROOT/relative).read_bytes())
            code=r'''
import ast,json,sys
from pathlib import Path
project=Path(sys.argv[1]);sys.path.insert(0,str(project/'scripts'))
import build_confirmation_colab_bundle_v02 as b
import run_confirmation_policy_v02 as r
import aggregate_confirmation_policy_v02 as a
import numpy as np
assert 'torch' not in sys.modules
assert b.ROOT==r.ROOT==a.ROOT==project
config_path=project/b.CONFIG;contract=r.validate_execution_config(config_path)
assert len(contract['worlds'])==8
ns={'PROJECT_ROOT':project,'RUN_ID':'confirmation_policy_v02_offline_contract'}
for name in ['STARTUP','SCIENTIFIC']:
    assignment=next(n for n in ast.parse(b.BOOTSTRAP).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    exec(compile(ast.Module(body=[assignment],type_ignores=[]),'<actual-notebook-output-path>','exec'),ns)
count=0
for world in contract['worlds']:
    c=r.load_world_config(config_path,world['world_key']);identity=r.stage_identity(config_path,c)
    assert identity['world_id']==identity['source_world_id']=='confirmation_policy_v01_'+world['world_key']
    assert c['arm_order']==world['arm_order'] and identity['new_generated_world'] is True
    output=ns['SCIENTIFIC']/world['world_key'];r.validate_world_output(output,c)
    r.validate_fresh_gate_path(output,ns['STARTUP']/'result.json')
    for policy in c['arm_order']:
        fragments,meta,slots=r.load_training(c,policy)
        assert fragments.shape==(192,144) and len(slots)==96
        count+=1
    try:r.load_training(c,'F')
    except RuntimeError:pass
    else:raise AssertionError('F accepted for training')
    with np.load(project/c['dataset_dir']/'evaluation.npz',allow_pickle=False) as archive:ev={k:archive[k].copy() for k in archive.files}
    r.validate_evaluation_arrays(ev,c)
assert count==32 and 'torch' not in sys.modules
print(json.dumps({'actual_new_policy_arrays_verified':count,'actual_new_worlds_verified':8,'actual_same_run_gate_contracts_verified':8,'torch_imported':False}))
'''
            result=subprocess.run([sys.executable,'-I','-c',code,str(project)],text=True,capture_output=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            self.assertEqual(json.loads(result.stdout)['actual_new_policy_arrays_verified'],32)
            for filename in [bundle.RUNNER_PATH,bundle.AGGREGATOR_PATH]:
                cli=subprocess.run([sys.executable,str(project/filename),'--help'],text=True,capture_output=True,timeout=20)
                self.assertEqual(cli.returncode,0,cli.stderr)
                for arg in ['--config','--output','--world']:self.assertIn(arg,cli.stdout)

    def test_notebook_completion_fields_exist_in_actual_producers(self):
        runner=ast.parse((bundle.ROOT/bundle.RUNNER_PATH).read_text());aggregator=ast.parse((bundle.ROOT/bundle.AGGREGATOR_PATH).read_text())
        def fields(tree,name):
            fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
            return {kw.arg for n in ast.walk(fn) if isinstance(n,ast.Call) for kw in n.keywords}
        identity_fields=fields(runner,'stage_identity')
        producers={'validate_training':identity_fields|fields(runner,'do_train'),
                   'validate_evaluation':identity_fields|fields(runner,'do_evaluate'),
                   'world_completion':identity_fields|fields(aggregator,'verify_world'),
                   'final_batch_completion':fields(aggregator,'aggregate')}
        for source,fnname,param in [(bundle.BATCH,'validate_training','result'),(bundle.BATCH,'validate_evaluation','result'),
                                    (bundle.MIRROR,'world_completion','result'),(bundle.MIRROR,'final_batch_completion','summary')]:
            fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==fnname)
            consumed={n.args[0].value for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                and isinstance(n.func.value,ast.Name) and n.func.value.id==param and n.func.attr=='get'
                and n.args and isinstance(n.args[0],ast.Constant)}
            self.assertFalse(consumed-producers[fnname],(fnname,consumed-producers[fnname]))

    def test_notebook_is_unexecuted_and_exact_runtime_contract_is_present(self):
        cells=[c for c in bundle.make_notebook()['cells'] if c['cell_type']=='code']
        self.assertEqual(len(cells),6)
        for cell in cells:
            self.assertIsNone(cell['execution_count']);self.assertEqual(cell['outputs'],[]);ast.parse(''.join(cell['source']))
        self.assertIn(bundle.CONFIG_SHA256,bundle.BATCH)
        self.assertIn("'batch_aggregate_seconds'",bundle.BATCH)
        self.assertIn('NVIDIA A100-SXM4-40GB',bundle.SUPERVISOR)
        self.assertIn('NVIDIA A100-SXM4-80GB',bundle.SUPERVISOR)
        self.assertIn('3.12.11',bundle.CREATE_TRAINING_ENV_CODE)

    def test_actual_static_gate_allows_only_two_sxm4_names(self):
        checked=bundle.gpu_gate_self_test()
        self.assertEqual(checked['static_a100_gate_cases_passed'],10)

    def test_mirror_binds_static_gate_world_and_batch_gpu(self):
        with mirror_fixture() as f:
            self.assertEqual(f.ns['bound_batch_gpu'](),GPU)
            write_json(f.evidence/'preinstall_environment.json',{'status':'passed_static_gate','gpu':'NVIDIA A100-SXM4-40GB'})
            with self.assertRaisesRegex(RuntimeError,'must agree'):f.ns['bound_batch_gpu']()
            write_json(f.evidence/'preinstall_environment.json',{'status':'passed_static_gate','gpu':GPU})
            for key in bundle.EXPECTED_WORLD_KEYS:fixture_world(key,f.project,f.science)
            summary=fixture_final(f.project,f.science)
            self.assertTrue(f.ns['final_batch_completion'](bundle.EXPECTED_WORLD_KEYS))
            summary['worlds'][-1]['batch_gpu_name']='NVIDIA A100-SXM4-40GB'
            write_json(f.science/'world_08/result.json',summary['worlds'][-1])
            write_json(f.science/'batch_result.json',summary)
            self.assertFalse(f.ns['final_batch_completion'](bundle.EXPECTED_WORLD_KEYS))


if __name__=='__main__':unittest.main()
