"""A1 notebook/save/replay contracts on artificial temporary files only."""
import ast,hashlib,io,json,stat,tempfile,unittest,zipfile
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import build_correction_a1_colab_v01 as b

class BundleContracts(unittest.TestCase):
    def test_notebook_unexecuted_and_native_three_period_contract(self):
        x=b.render();codes=[c for c in x['notebook']['cells'] if c['cell_type']=='code']
        self.assertEqual(len(codes),6)
        for c in codes:
            self.assertIsNone(c['execution_count']);self.assertEqual(c['outputs'],[]);ast.parse(''.join(c['source']))
        self.assertIn("get('actual_forward_calls')==24",x['batch'])
        self.assertIn("get('prediction_shape')==[3,64,16]",x['batch'])
        self.assertIn("get('actual_total_evaluation_forwards')==672",x['bootstrap'])
        self.assertNotIn('confirmation_policy_v02_',x['bootstrap']+x['batch'])
        self.assertNotIn('run_correction_a2',x['batch'])
        self.assertNotIn('candidate_seal',x['batch'])
    def test_actual_batch_schedule_accepts_real_frozen_config_before_replay_stop(self):
        # Execute the real rendered entry point through its config/roster guard.
        # The sentinel stops before mkdir, supervision, training or any mutation.
        source=b.render()['batch']
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run_a1_batch')
        ns=dict(EXEC_CONFIG=b.ROOT/b.CONFIG,RUNNER=b.ROOT/b.RUNNER,AGGREGATOR=b.ROOT/b.AGGREGATOR,
            json=json,stream_hash=lambda p:b.sha(p.read_bytes()),EXPECTED_WORLD_KEYS=sorted(b.KEYS),ARMS=list(b.ARMS),
            SCIENTIFIC=SimpleNamespace(exists=lambda:True),SCIENTIFIC_STARTED=False)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<a1-real-config-schedule-guard>','exec'),ns)
        with self.assertRaisesRegex(RuntimeError,'Scientific batch already started'):
            ns['run_a1_batch']()
        self.assertFalse(ns['SCIENTIFIC_STARTED'])
    def static_gate(self,gpu='NVIDIA A100-SXM4-80GB',driver='580.82.07',cap='8.0',host=(3,13)):
        writes=[]
        ns=dict(sys=SimpleNamespace(version='artificial-host',version_info=host),
            platform=SimpleNamespace(platform=lambda:'Linux-artificial',machine=lambda:'x86_64',python_implementation=lambda:'CPython',system=lambda:'Linux'),
            subprocess=SimpleNamespace(run=lambda *a,**k:SimpleNamespace(returncode=0,stdout=f'{gpu}, {driver}, {cap}\n',stderr='')),
            write_json=lambda p,v:writes.append(deepcopy(v)),mirror_evidence=lambda **k:None,EVIDENCE=Path('/artificial'),json=json)
        exec(b.render()['supervisor'],ns)
        return writes[-1]
    def test_hardware_driver_and_host_gates(self):
        x=self.static_gate();self.assertEqual(x['status'],'passed_static_gate')
        self.assertTrue(x['host_python_is_not_training_python'])
        for kwargs in [dict(gpu='NVIDIA A100-SXM4-40GB'),dict(gpu='NVIDIA L4'),dict(driver='581.01.01'),dict(cap='8.9'),dict(host=(3,10))]:
            with self.assertRaises(RuntimeError):self.static_gate(**kwargs)
    def fixture(self,root):
        x=b.render();config=json.loads((b.ROOT/b.CONFIG).read_text());keys=sorted(config['world_order'])
        scientific=root/'scientific';scientific.mkdir();run_id='correction_a1_v01_artificial'
        def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
        completions=[]
        for cell in config['worlds']:
            key=cell['world_key'];dr=scientific/key
            value=dict(status='passed',world_key=key,world_id=cell['world_id'],source_world_key=cell['source_world_key'],
                source_world_id=cell['source_world_id'],repeat_id=cell['repeat_id'],batch_run_id=run_id,new_generated_world=False,
                batch_gpu_name='NVIDIA A100-SXM4-80GB',execution_config_sha256=b.sha((b.ROOT/b.CONFIG).read_bytes()),
                runner_sha256=b.sha((b.ROOT/b.RUNNER).read_bytes()),aggregator_sha256=b.sha((b.ROOT/b.AGGREGATOR).read_bytes()),
                new_policy_count=6,evaluation_model_count=7,actual_optimizer_updates_per_policy={p:96 for p in b.ARMS},
                actual_evaluation_forwards_per_model={p:24 for p in ('F',)+b.ARMS},independent_validation_design=False,development_only=True,
                statistical_confirmation_claimed=False,effect_metrics_computed=False,scoring_deferred_until_all_a1_cells_validated=True,
                model_predictions_saved=True,final_model_weights_saved=True)
            write(dr/'completion.json',value)
            for p in b.ARMS:
                path=dr/'arms'/p/'final_model/model.safetensors';path.parent.mkdir(parents=True);path.write_bytes(b'artificial-not-a-tensor')
            for model in ('F',)+b.ARMS:
                for name in ['result.json','predictions.npz','prediction_audit.json','evaluation_model_state.json']:
                    path=dr/'evaluation'/model/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'artificial')
            scored=dict(value,all_a1_cells_validated_before_scoring=True);write(dr/'result.json',scored);completions.append(scored)
        summary=dict(status='passed',world_count=4,completed_worlds=4,batch_run_id=run_id,new_policy_count=24,evaluation_model_count=28,
            batch_gpu_name='NVIDIA A100-SXM4-80GB',actual_total_optimizer_updates=2304,actual_total_evaluation_forwards=672,
            independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False,effect_metrics_computed=False,
            comparison_metrics_computed=True,all_a1_cells_validated_before_scoring=True,engineering_gate_passed=False,
            execution_config_sha256=b.sha((b.ROOT/b.CONFIG).read_bytes()),runner_sha256=b.sha((b.ROOT/b.RUNNER).read_bytes()),
            aggregator_sha256=b.sha((b.ROOT/b.AGGREGATOR).read_bytes()),worlds=completions,
            reference_arrays=14,new_prediction_arrays=28,original_reference_read_only=True,A2_auto_started=False,
            primary_engineering_rows=180,descriptive_rows=1260)
        (scientific/'repeat_comparisons.csv').write_bytes(b'artificial-comparison-csv')
        summary['comparison_table']=dict(bytes=(scientific/'repeat_comparisons.csv').stat().st_size,sha256=b.sha((scientific/'repeat_comparisons.csv').read_bytes()))
        reference=b.ROOT/'data/a1_reference_v01/manifest.json'
        summary['reference_manifest']=dict(bytes=reference.stat().st_size,sha256=b.sha(reference.read_bytes()))
        write(scientific/'batch_result.json',summary)
        ns=dict(SCIENTIFIC=scientific,RUN_ID=run_id,PROJECT_ROOT=b.ROOT,json=json,EXPECTED_WORLD_KEYS=keys,ARMS=list(b.ARMS),MODELS=['F',*b.ARMS],
            stream_hash=lambda p:b.sha(p.read_bytes()),bound_batch_gpu=lambda:'NVIDIA A100-SXM4-80GB')
        for node in ast.parse(x['bootstrap']).body:
            if isinstance(node,ast.FunctionDef) and node.name in ('expected_cell','world_completion','final_batch_completion'):
                exec(compile(ast.Module(body=[node],type_ignores=[]),'<artificial-a1-guards>','exec'),ns)
        return ns,write,summary
    def test_failed_tolerance_is_still_valid_completed_batch(self):
        with tempfile.TemporaryDirectory() as td:
            ns,write,summary=self.fixture(Path(td));keys=ns['EXPECTED_WORLD_KEYS']
            self.assertTrue(all(ns['world_completion'](k) for k in keys))
            self.assertFalse(summary['engineering_gate_passed'])
            self.assertTrue(ns['final_batch_completion'](keys))
            summary['engineering_gate_passed']=True;write(ns['SCIENTIFIC']/'batch_result.json',summary)
            self.assertTrue(ns['final_batch_completion'](keys))
    def test_missing_or_wrong_repeat_source_completion_refused(self):
        with tempfile.TemporaryDirectory() as td:
            ns,write,summary=self.fixture(Path(td));key=ns['EXPECTED_WORLD_KEYS'][0]
            p=ns['SCIENTIFIC']/key/'completion.json';value=json.loads(p.read_text());value['source_world_key']='wrong';write(p,value)
            self.assertFalse(ns['world_completion'](key))
            self.assertFalse(ns['final_batch_completion'](ns['EXPECTED_WORLD_KEYS'][:-1]))
    def test_summary_must_have_boolean_criterion_and_correct_counts(self):
        with tempfile.TemporaryDirectory() as td:
            ns,write,summary=self.fixture(Path(td))
            for field,value in [('engineering_gate_passed',None),('actual_total_evaluation_forwards',671),('new_policy_count',23)]:
                bad=deepcopy(summary);bad[field]=value;write(ns['SCIENTIFIC']/'batch_result.json',bad)
                self.assertFalse(ns['final_batch_completion'](ns['EXPECTED_WORLD_KEYS']))
    def test_failed_criterion_still_full_readback_with_real_copy_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ns,write,summary=self.fixture(root)
            evidence=root/'local';evidence.mkdir()
            ns.update(Path=Path,PurePosixPath=type(b.PurePosixPath('.')),hashlib=hashlib,datetime=datetime,timezone=timezone,
                EVIDENCE=evidence,STARTUP=root/'startup',REMOTE_RUN=root/'remote',SCIENTIFIC_STARTED=True,
                _MIRROR_CACHE={},_WORLD_READBACK={})
            write(evidence/'a1_progress.json',dict(status='passed',run_id=ns['RUN_ID'],current_stage='final_readback',completed_worlds=ns['EXPECTED_WORLD_KEYS']))
            for key in ns['EXPECTED_WORLD_KEYS']:
                for arm in b.ARMS:write(ns['SCIENTIFIC']/key/'arms'/arm/'audit.json',dict(artificial_fixture=True,forward_attempted=96,update_completed=96))
            selected={'atomic_bytes','file_signature','stream_hash','evidence_files','copy_and_readback','mirror_evidence'}
            for node in ast.parse(b.render()['bootstrap']).body:
                if isinstance(node,ast.FunctionDef) and node.name in selected:
                    exec(compile(ast.Module(body=[node],type_ignores=[]),'<artificial-a1-full-backup>','exec'),ns)
            receipt=ns['mirror_evidence'](force_verify=True)
            self.assertTrue(receipt['execution_complete']);self.assertTrue(receipt['scientific_result_passed'])
            self.assertTrue(receipt['final_full_readback_passed']);self.assertFalse(receipt['engineering_gate_passed'])
            self.assertTrue(receipt['scientific_training_started'])
            self.assertEqual(receipt['planned_trained_models'],24)
            for relative,item in receipt['files'].items():
                payload=(ns['REMOTE_RUN']/relative).read_bytes()
                self.assertEqual(len(payload),item['bytes']);self.assertEqual(b.sha(payload),item['sha256'])
    def test_replay_guard_refuses_scientific_attempt_even_if_failed(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prior=root/'runs/correction_a1_v01_failed';prior.mkdir(parents=True)
            (prior/'backup_manifest.json').write_text(json.dumps(dict(scientific_stage_attempted=True,final_full_readback_passed=False)))
            ns=dict(DRIVE_PROJECT=root,REMOTE_RUN=root/'runs/current',json=json)
            node=next(n for n in ast.parse(b.REPLAY_GUARD).body if isinstance(n,ast.FunctionDef))
            exec(compile(ast.Module(body=[node],type_ignores=[]),'<a1-replay-test>','exec'),ns)
            with self.assertRaisesRegex(RuntimeError,'already scientifically attempted'):ns['refuse_scientific_replay']()
    def test_source_closure_contains_reference_but_no_old_weights_or_logs(self):
        paths=b.source_paths();self.assertIn('data/a1_reference_v01/manifest.json',paths);self.assertIn(b.CONFIG,paths)
        self.assertFalse(any(p.startswith('evidence/') or p.endswith('.safetensors') for p in paths))
        self.assertIn('scripts/run_correction_a1_v01.py',paths);self.assertIn('scripts/aggregate_correction_a1_v01.py',paths)
    def test_zip_corruption_duplicate_and_traversal_refused(self):
        bootstrap=b.render()['bootstrap']
        for names,valid in [(['Pretraining_Exposure_Audit/test.txt'],True),(['../escape.txt'],False),(['x','x'],False)]:
            buf=io.BytesIO();data=b'artificial'
            with zipfile.ZipFile(buf,'w') as z:
                for n in names:
                    i=zipfile.ZipInfo(n);i.external_attr=(stat.S_IFREG|0o644)<<16;z.writestr(i,data)
            expected={n:dict(bytes=len(data),sha256=b.sha(data)) for n in names}
            with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
                if valid:
                    b.validate_archive(z,expected,bootstrap)
                    wrong=deepcopy(expected);wrong[names[0]]['sha256']='0'*64
                    with self.assertRaises(RuntimeError):b.validate_archive(z,wrong,bootstrap)
                else:
                    with self.assertRaises(RuntimeError):b.validate_archive(z,expected,bootstrap)

if __name__=='__main__':unittest.main()
