"""A2 notebook/save/admission/replay contracts on artificial temporary files."""
import ast,hashlib,io,json,stat,tempfile,unittest,zipfile
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import build_correction_a2_colab_v01 as b

class BundleContracts(unittest.TestCase):
    def test_notebook_unexecuted_and_seed_sensitivity_contract(self):
        x=b.render();codes=[c for c in x['notebook']['cells'] if c['cell_type']=='code']
        self.assertEqual(len(codes),6)
        for c in codes:
            self.assertIsNone(c['execution_count']);self.assertEqual(c['outputs'],[]);ast.parse(''.join(c['source']))
        self.assertIn("get('actual_forward_calls')==24",x['batch'])
        self.assertIn("get('prediction_shape')==[3,64,16]",x['batch'])
        self.assertIn("get('actual_total_evaluation_forwards')==336",x['bootstrap'])
        self.assertIn("'engineering_gate_passed' not in summary",x['bootstrap'])
        self.assertIn('10800-second launch/subprocess budget',x['batch'])
        self.assertIn('At least 16 GiB',x['batch'])
        self.assertNotIn('confirmation_policy_v02_',x['bootstrap']+x['batch'])
        self.assertNotIn('run_correction_a1',x['batch'])
        self.assertNotIn('candidate_seal',x['batch'])
    def test_actual_batch_config_guard_stops_before_mutation(self):
        node=next(n for n in ast.parse(b.render()['batch']).body if isinstance(n,ast.FunctionDef) and n.name=='run_a2_batch')
        ns=dict(EXEC_CONFIG=b.ROOT/b.CONFIG,RUNNER=b.ROOT/b.RUNNER,AGGREGATOR=b.ROOT/b.AGGREGATOR,
            json=json,stream_hash=lambda p:b.sha(p.read_bytes()),EXPECTED_WORLD_KEYS=sorted(b.KEYS),ARMS=list(b.ARMS),
            SCIENTIFIC=SimpleNamespace(exists=lambda:True),SCIENTIFIC_STARTED=False)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<a2-real-config-before-mutation>','exec'),ns)
        with self.assertRaisesRegex(RuntimeError,'Scientific batch already started'):ns['run_a2_batch']()
        self.assertFalse(ns['SCIENTIFIC_STARTED'])
    def static_gate(self,gpu='NVIDIA A100-SXM4-80GB',driver='580.82.07',cap='8.0',host=(3,13)):
        writes=[]
        ns=dict(sys=SimpleNamespace(version='artificial-host',version_info=host),
            platform=SimpleNamespace(platform=lambda:'Linux-artificial',machine=lambda:'x86_64',python_implementation=lambda:'CPython',system=lambda:'Linux'),
            subprocess=SimpleNamespace(run=lambda *a,**k:SimpleNamespace(returncode=0,stdout=f'{gpu}, {driver}, {cap}\n',stderr='')),
            write_json=lambda p,v:writes.append(deepcopy(v)),mirror_evidence=lambda **k:None,EVIDENCE=Path('/artificial'),json=json)
        exec(b.render()['supervisor'],ns)
        return writes[-1]
    def test_hardware_driver_host_static_gate(self):
        value=self.static_gate();self.assertEqual(value['status'],'passed_static_gate')
        self.assertTrue(value['host_python_is_not_training_python'])
        for kwargs in [dict(gpu='NVIDIA A100-SXM4-40GB'),dict(gpu='NVIDIA L4'),dict(driver='581.01.01'),dict(cap='8.9'),dict(host=(3,10))]:
            with self.assertRaises(RuntimeError):self.static_gate(**kwargs)
    def fixture(self,root):
        x=b.render();config=json.loads((b.ROOT/b.CONFIG).read_text());keys=sorted(config['world_order'])
        scientific=root/'scientific';scientific.mkdir();run_id='correction_a2_v01_artificial'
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
                statistical_confirmation_claimed=False,effect_metrics_computed=False,scoring_deferred_until_all_a2_cells_validated=True,
                model_predictions_saved=True,final_model_weights_saved=True)
            write(dr/'completion.json',value)
            for p in b.ARMS:
                path=dr/'arms'/p/'final_model/model.safetensors';path.parent.mkdir(parents=True);path.write_bytes(b'artificial-not-a-tensor')
            for model in ('F',)+b.ARMS:
                for name in ['result.json','predictions.npz','prediction_audit.json','evaluation_model_state.json']:
                    path=dr/'evaluation'/model/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'artificial')
            scored=dict(value,all_a2_cells_validated_before_scoring=True);write(dr/'result.json',scored);completions.append(scored)
        summary=dict(status='passed',world_count=2,completed_worlds=2,batch_run_id=run_id,new_policy_count=12,evaluation_model_count=14,
            batch_gpu_name='NVIDIA A100-SXM4-80GB',actual_total_optimizer_updates=1152,actual_total_evaluation_forwards=336,
            independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False,effect_metrics_computed=False,
            comparison_metrics_computed=True,all_a2_cells_validated_before_scoring=True,
            execution_config_sha256=b.sha((b.ROOT/b.CONFIG).read_bytes()),runner_sha256=b.sha((b.ROOT/b.RUNNER).read_bytes()),
            aggregator_sha256=b.sha((b.ROOT/b.AGGREGATOR).read_bytes()),worlds=completions,
            reference_arrays=14,new_prediction_arrays=14,original_reference_read_only=True,seed_sensitivity_gate_applied=False,
            primary_sensitivity_rows=60,descriptive_rows=420,finite_policy_contrasts_computed=True)
        table=scientific/'seed_comparisons.csv';table.write_bytes(b'artificial-comparison-csv')
        summary['comparison_table']=dict(bytes=table.stat().st_size,sha256=b.sha(table.read_bytes()))
        summary['diagnostic_tables']={}
        for name in ['policy_contrasts.csv','policy_seed_changes.csv','p0_state_slices.csv','p0_state_seed_changes.csv']:
            path=scientific/name;path.write_bytes(b'artificial-diagnostic-csv')
            summary['diagnostic_tables'][name]=dict(bytes=path.stat().st_size,sha256=b.sha(path.read_bytes()))
        reference=b.ROOT/'data/a1_reference_v01/manifest.json'
        summary['reference_manifest']=dict(bytes=reference.stat().st_size,sha256=b.sha(reference.read_bytes()))
        write(scientific/'batch_result.json',summary)
        ns=dict(SCIENTIFIC=scientific,RUN_ID=run_id,PROJECT_ROOT=b.ROOT,json=json,EXPECTED_WORLD_KEYS=keys,ARMS=list(b.ARMS),MODELS=['F',*b.ARMS],
            stream_hash=lambda p:b.sha(p.read_bytes()),bound_batch_gpu=lambda:'NVIDIA A100-SXM4-80GB')
        for node in ast.parse(x['bootstrap']).body:
            if isinstance(node,ast.FunctionDef) and node.name in ('expected_cell','world_completion','final_batch_completion'):
                exec(compile(ast.Module(body=[node],type_ignores=[]),'<artificial-a2-guards>','exec'),ns)
        return ns,write,summary
    def test_cross_seed_magnitude_does_not_control_completion(self):
        with tempfile.TemporaryDirectory() as td:
            ns,write,summary=self.fixture(Path(td));keys=ns['EXPECTED_WORLD_KEYS']
            self.assertTrue(all(ns['world_completion'](k) for k in keys))
            for observed_difference in (0,0.001,100):
                summary['observed_cross_seed_maximum']=observed_difference;write(ns['SCIENTIFIC']/'batch_result.json',summary)
                self.assertTrue(ns['final_batch_completion'](keys))
    def test_missing_or_wrong_seed_source_completion_refused(self):
        with tempfile.TemporaryDirectory() as td:
            ns,write,summary=self.fixture(Path(td));key=ns['EXPECTED_WORLD_KEYS'][0]
            p=ns['SCIENTIFIC']/key/'completion.json';value=json.loads(p.read_text());value['source_world_key']='wrong';write(p,value)
            self.assertFalse(ns['world_completion'](key))
            self.assertFalse(ns['final_batch_completion'](ns['EXPECTED_WORLD_KEYS'][:-1]))
    def test_summary_requires_counts_and_no_cross_seed_pass_gate(self):
        with tempfile.TemporaryDirectory() as td:
            ns,write,summary=self.fixture(Path(td))
            for field,value in [('engineering_gate_passed',True),('seed_sensitivity_gate_applied',True),('actual_total_evaluation_forwards',335),('new_policy_count',11)]:
                bad=deepcopy(summary);bad[field]=value;write(ns['SCIENTIFIC']/'batch_result.json',bad)
                self.assertFalse(ns['final_batch_completion'](ns['EXPECTED_WORLD_KEYS']))
    def test_missing_or_corrupted_diagnostic_table_prevents_final_completion(self):
        with tempfile.TemporaryDirectory() as td:
            ns,write,summary=self.fixture(Path(td));path=ns['SCIENTIFIC']/'p0_state_seed_changes.csv'
            path.write_bytes(b'corrupted');self.assertFalse(ns['final_batch_completion'](ns['EXPECTED_WORLD_KEYS']))
            path.unlink();self.assertFalse(ns['final_batch_completion'](ns['EXPECTED_WORLD_KEYS']))
    def test_final_full_readback_with_actual_copy_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ns,write,summary=self.fixture(root)
            evidence=root/'local';evidence.mkdir()
            ns.update(Path=Path,PurePosixPath=b.PurePosixPath,hashlib=hashlib,datetime=datetime,timezone=timezone,
                EVIDENCE=evidence,STARTUP=root/'startup',REMOTE_RUN=root/'remote',SCIENTIFIC_STARTED=True,
                _MIRROR_CACHE={},_WORLD_READBACK={})
            write(evidence/'a2_progress.json',dict(status='passed',run_id=ns['RUN_ID'],current_stage='final_readback',completed_worlds=ns['EXPECTED_WORLD_KEYS']))
            for key in ns['EXPECTED_WORLD_KEYS']:
                for arm in b.ARMS:write(ns['SCIENTIFIC']/key/'arms'/arm/'audit.json',dict(artificial_fixture=True,forward_attempted=96,update_completed=96))
            selected={'atomic_bytes','file_signature','stream_hash','evidence_files','copy_and_readback','mirror_evidence'}
            for node in ast.parse(b.render()['bootstrap']).body:
                if isinstance(node,ast.FunctionDef) and node.name in selected:
                    exec(compile(ast.Module(body=[node],type_ignores=[]),'<artificial-a2-full-backup>','exec'),ns)
            receipt=ns['mirror_evidence'](force_verify=True)
            self.assertTrue(receipt['execution_complete']);self.assertTrue(receipt['scientific_result_passed'])
            self.assertTrue(receipt['final_full_readback_passed']);self.assertFalse(receipt['seed_sensitivity_gate_applied'])
            self.assertTrue(receipt['scientific_training_started']);self.assertEqual(receipt['planned_trained_models'],12)
            for relative,item in receipt['files'].items():
                payload=(ns['REMOTE_RUN']/relative).read_bytes()
                self.assertEqual(len(payload),item['bytes']);self.assertEqual(b.sha(payload),item['sha256'])
    def test_replay_guard_refuses_scientific_attempt_even_if_failed(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prior=root/'runs/correction_a2_v01_failed';prior.mkdir(parents=True)
            (prior/'backup_manifest.json').write_text(json.dumps(dict(scientific_stage_attempted=True,final_full_readback_passed=False)))
            ns=dict(DRIVE_PROJECT=root,REMOTE_RUN=root/'runs/current',json=json)
            node=next(n for n in ast.parse(b.REPLAY_GUARD).body if isinstance(n,ast.FunctionDef) and n.name=='refuse_scientific_replay')
            exec(compile(ast.Module(body=[node],type_ignores=[]),'<a2-replay-test>','exec'),ns)
            with self.assertRaisesRegex(RuntimeError,'already scientifically attempted'):ns['refuse_scientific_replay']()
    def test_admission_binding_and_corruption_rejection(self):
        node=next(n for n in ast.parse(b.REPLAY_GUARD).body if isinstance(n,ast.FunctionDef) and n.name=='validate_a1_admission')
        config=json.loads((b.ROOT/b.CONFIG).read_text());source_manifest={}
        for relative in [config['A1_admission']['path']]+[x['path'] for x in json.loads((b.ROOT/config['A1_admission']['path']).read_text())['files'].values()]:
            path=b.ROOT/relative;source_manifest[relative]=dict(bytes=path.stat().st_size,sha256=b.sha(path.read_bytes()))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for relative in [b.CONFIG]+list(source_manifest):
                p=root/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((b.ROOT/relative).read_bytes())
            ns=dict(PROJECT_ROOT=root,source_manifest=source_manifest,json=json,sha=b.sha)
            exec(compile(ast.Module(body=[node],type_ignores=[]),'<a2-admission-test>','exec'),ns)
            self.assertTrue(ns['validate_a1_admission']()['verified'])
            manifest=json.loads((root/config['A1_admission']['path']).read_text());first=next(iter(manifest['files'].values()))
            (root/first['path']).write_bytes(b'corrupt audit')
            with self.assertRaisesRegex(RuntimeError,'admission file changed'):ns['validate_a1_admission']()
    def test_source_closure_has_admission_reference_and_no_old_weights_logs(self):
        paths=b.source_paths();self.assertIn('data/a1_reference_v01/manifest.json',paths);self.assertIn(b.CONFIG,paths)
        self.assertIn('data/a2_admission_v01/manifest.json',paths)
        self.assertFalse(any(p.startswith('evidence/') or p.endswith('.safetensors') for p in paths))
        self.assertIn(b.RUNNER,paths);self.assertIn(b.AGGREGATOR,paths)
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
