"""Artificial two-worker startup, isolation, archive and complete-backup contracts."""
import ast,hashlib,io,json,stat,tempfile,threading,time,unittest,zipfile
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import build_correction_b_colab_v01 as b
import run_correction_b_v01 as rt


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value));temp.replace(path)

def record(path):return {'bytes':path.stat().st_size,'sha256':b.sha(path.read_bytes())}

def functions(source,ns,names=None):
    nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and (names is None or n.name in names)]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<b-artificial-contract>','exec'),ns)
    return ns


class BundleContracts(unittest.TestCase):
    def render(self,worker=1):return b.render(worker)
    def test_both_notebooks_unexecuted_seven_stages_and_disjoint_assignments(self):
        xs=[self.render(i) for i in (1,2)]
        self.assertFalse(set(xs[0]['keys'])&set(xs[1]['keys']))
        for i,x in enumerate(xs,1):
            codes=[c for c in x['notebook']['cells'] if c['cell_type']=='code'];self.assertEqual(len(codes),7)
            for c in codes:
                self.assertIsNone(c['execution_count']);self.assertEqual(c['outputs'],[]);ast.parse(''.join(c['source']))
            self.assertIn(f'correction_b_v01_worker{i}_',x['bootstrap'])
            self.assertIn("get('actual_total_evaluation_forwards')==1296",x['bootstrap'])
            self.assertIn("get('diagnostic_metrics_computed') is False",x['bootstrap'])
            self.assertIn('At least 40 GiB',x['batch']);self.assertIn('21600-second',x['batch'])
            self.assertNotIn('confirmation_policy_v02_',x['bootstrap']+x['batch'])
            self.assertIn("(SCIENTIFIC/'parallel_pair_binding.json').write_bytes(binding_payload)",x['batch'])
            self.assertIn("(SCIENTIFIC/'package_receipt.json').write_bytes",x['batch'])
    def test_actual_config_guard_refuses_existing_scientific_directory(self):
        for worker in (1,2):
            x=self.render(worker);config=json.loads((b.ROOT/x['config']).read_text())
            ns=dict(EXEC_CONFIG=b.ROOT/x['config'],RUNNER=b.ROOT/b.RUNNER,AGGREGATOR=b.ROOT/b.AGGREGATOR,
                json=json,stream_hash=lambda p:b.sha(p.read_bytes()),EXPECTED_WORLD_KEYS=x['keys'],ARMS=list(b.ARMS),
                SCIENTIFIC=SimpleNamespace(exists=lambda:True),SCIENTIFIC_STARTED=False)
            functions(x['batch'],ns,{'run_b_worker'})
            with self.assertRaisesRegex(RuntimeError,'Scientific batch already started'):ns['run_b_worker']()
            self.assertFalse(ns['SCIENTIFIC_STARTED'])
    def static_gate(self,gpu='NVIDIA A100-SXM4-80GB',driver='580.82.07',host=(3,13)):
        writes=[];ns=dict(sys=SimpleNamespace(version='artificial',version_info=host),
            platform=SimpleNamespace(platform=lambda:'Linux-artificial',machine=lambda:'x86_64',python_implementation=lambda:'CPython',system=lambda:'Linux'),
            subprocess=SimpleNamespace(run=lambda *a,**k:SimpleNamespace(returncode=0,stdout=f'{gpu}, {driver}, 8.0\n',stderr='')),
            write_json=lambda p,v:writes.append(deepcopy(v)),mirror_evidence=lambda **k:None,EVIDENCE=Path('/artificial'),json=json)
        exec(self.render()['supervisor'],ns);return writes[-1]
    def test_static_gate_rejects_previous_40_80_mismatch_before_science(self):
        self.assertEqual(self.static_gate()['status'],'passed_static_gate')
        for args in (dict(gpu='NVIDIA A100-SXM4-40GB'),dict(gpu='NVIDIA L4'),dict(driver='581.01.01'),dict(host=(3,10))):
            with self.assertRaises(RuntimeError):self.static_gate(**args)
    def startup(self,root,worker,run_suffix='artificial'):
        x=self.render(worker);run=f'correction_b_v01_worker{worker}_{run_suffix}';evidence=root/f'local{worker}'
        evidence.mkdir(exist_ok=True);remote=root/'runs'/run;remote.mkdir(parents=True,exist_ok=True)
        config_paths={i:b.ROOT/b.CONFIGS[i] for i in (1,2)}
        source={b.CONFIGS[i]:record(config_paths[i]) for i in (1,2)}
        write(evidence/'engineering_gate_summary.json',{'status':'passed','artificial':True})
        def mirror(**kwargs):
            files={}
            for p in evidence.iterdir():
                if p.is_file():
                    target=remote/p.name;target.parent.mkdir(parents=True,exist_ok=True)
                    temp=target.with_name(target.name+'.tmp');temp.write_bytes(p.read_bytes());temp.replace(target)
                    files[p.name]=dict(record(target),source_stable_during_copy=True)
            write(remote/'backup_manifest.json',dict(run_id=run,files=files))
        ns=dict(Path=Path,json=json,sha=b.sha,datetime=datetime,timezone=timezone,
            time=SimpleNamespace(monotonic=time.monotonic,sleep=lambda _:time.sleep(.002)),print=lambda *a,**k:None,
            DRIVE_PROJECT=root,REMOTE_RUN=remote,EVIDENCE=evidence,PROJECT_ROOT=b.ROOT,RUN_ID=run,
            EXPECTED_WORLD_KEYS=x['keys'],source_manifest=source,manifest={'bundle':{'sha256':'a'*64}},
            bound_batch_gpu=lambda:'NVIDIA A100-SXM4-80GB',stream_hash=lambda p:b.sha(p.read_bytes()),
            write_json=write,mirror_evidence=mirror,PARALLEL_TIMEOUT_SECONDS=3,OWN_WORKER=worker,PEER_WORKER=3-worker,
            OWN_CONFIG=b.CONFIGS[worker],PEER_CONFIG=b.CONFIGS[3-worker])
        functions(x['parallel'],ns);return ns
    def test_two_threads_require_mutual_ready_proposal_and_final_binding(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);namespaces={i:self.startup(root,i) for i in (1,2)};values={};errors=[]
            def run(worker):
                try:values[worker]=namespaces[worker]['bind_parallel_workers']()
                except BaseException as e:errors.append(e)
            first=threading.Thread(target=run,args=(1,));first.start()
            deadline=time.monotonic()+1
            while not (namespaces[1]['REMOTE_RUN']/'parallel_readiness.json').exists() and time.monotonic()<deadline:time.sleep(.002)
            self.assertFalse((namespaces[1]['EVIDENCE']/'parallel_pair_binding.json').exists())
            second=threading.Thread(target=run,args=(2,));second.start();first.join(5);second.join(5)
            self.assertFalse(first.is_alive() or second.is_alive());self.assertEqual(errors,[])
            self.assertEqual(set(values),{1,2});self.assertEqual(values[1]['pair_id'],values[2]['pair_id'])
            self.assertEqual(values[1]['pair_identity'],values[2]['pair_identity'])
            for worker,value in values.items():
                self.assertEqual(value['status'],'passed_mutual_parallel_binding');self.assertEqual(value['peer_worker_id'],3-worker)
                self.assertEqual(value['own_proposal_record'],record(namespaces[worker]['EVIDENCE']/'parallel_binding_proposal.json'))
                self.assertEqual(value['peer_proposal_record'],record(namespaces[3-worker]['REMOTE_RUN']/'parallel_binding_proposal.json'))
                self.assertFalse(value['drive_transaction_lock_claimed'])
    def test_ready_record_requires_both_pinned_configs_and_exact_peer_hardware(self):
        with tempfile.TemporaryDirectory() as td:
            ns=self.startup(Path(td),1);own=ns['parallel_contract']();peer=dict(own,status='ready_after_fresh_engineering_gate',worker_id=2,repeat_id='R2',
                own_run_id='correction_b_v01_worker2_other',own_config_sha256=own['peer_config_sha256'],peer_config_sha256=own['own_config_sha256'])
            self.assertTrue(ns['validate_peer_ready'](peer,own))
            for key,badvalue in [('gpu_name','NVIDIA A100-SXM4-40GB'),('driver_version','581.01'),('worker_id',1),('bundle_sha256','b'*64),('own_config_sha256','0'*64)]:
                value=dict(peer);value[key]=badvalue;self.assertFalse(ns['validate_peer_ready'](value,own))
            del ns['source_manifest'][b.CONFIGS[2]]
            with self.assertRaisesRegex(RuntimeError,'Both worker configurations'):ns['parallel_contract']()
    def test_generated_mutual_proofs_pass_actual_runtime_binding_validator(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve();namespaces={i:self.startup(root,i) for i in (1,2)};values={};errors=[]
            def run(worker):
                try:values[worker]=namespaces[worker]['bind_parallel_workers']()
                except BaseException as exc:errors.append(exc)
            threads=[threading.Thread(target=run,args=(i,)) for i in (1,2)]
            for thread in threads:thread.start()
            for thread in threads:thread.join(5)
            self.assertEqual(errors,[]);self.assertEqual(set(values),{1,2})
            pins={relative:record(b.ROOT/relative)['sha256'] for relative in b.CONFIGS.values()}
            for worker,ns in namespaces.items():
                run_dir=root/'scientific'/ns['RUN_ID'];run_dir.mkdir(parents=True)
                names={'parallel_pair_binding.json':'parallel_pair_binding.json',
                    'parallel_readiness.json':'parallel_own_readiness.json','parallel_peer_readiness.json':'parallel_peer_readiness.json',
                    'parallel_binding_proposal.json':'parallel_own_proposal.json','parallel_peer_proposal.json':'parallel_peer_proposal.json'}
                for source,target in names.items():(run_dir/target).write_bytes((ns['EVIDENCE']/source).read_bytes())
                sources={p:record(b.ROOT/p) for p in b.CONFIGS.values()};sources[b.RUNNER]=record(b.ROOT/b.RUNNER)
                write(run_dir/'package_receipt.json',dict(run_id=ns['RUN_ID'],zip={'sha256':'a'*64},source_files=sources))
                with patch.object(rt,'CONFIG_HASHES',pins):
                    self.assertEqual(rt.validate_parallel_binding(run_dir,{'worker_id':worker}),values[worker])
    def test_duplicate_peer_and_conflicting_same_package_peer_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ns=self.startup(root,1);other=self.startup(root,2);own=ns['parallel_contract']();peer=other['parallel_contract']()
            peer.update(status='ready_after_fresh_engineering_gate');write(other['REMOTE_RUN']/'parallel_readiness.json',peer)
            def publish(directory):write(directory/'backup_manifest.json',dict(run_id=directory.name,files={'parallel_readiness.json':dict(record(directory/'parallel_readiness.json'),source_stable_during_copy=True)}))
            publish(other['REMOTE_RUN'])
            self.assertEqual(len(ns['peer_candidates'](own)),1)
            duplicate=root/'runs/correction_b_v01_worker2_duplicate';write(duplicate/'parallel_readiness.json',dict(peer,own_run_id=duplicate.name))
            publish(duplicate)
            with self.assertRaisesRegex(RuntimeError,'Duplicate peer'):ns['peer_candidates'](own)
            (duplicate/'parallel_readiness.json').unlink();peer['gpu_name']='NVIDIA A100-SXM4-40GB';write(other['REMOTE_RUN']/'parallel_readiness.json',peer)
            publish(other['REMOTE_RUN'])
            with self.assertRaisesRegex(RuntimeError,'hardware, design or configuration'):ns['peer_candidates'](own)
    def test_partial_unbacked_peer_proofs_wait_until_stably_published(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ns=self.startup(root,1);other=self.startup(root,2);directory=other['REMOTE_RUN']
            peer=dict(other['parallel_contract'](),status='ready_after_fresh_engineering_gate')
            file=directory/'parallel_readiness.json';file.write_bytes(b'{"partial":')
            self.assertIsNone(ns['read_peer_stable'](directory,file.name))
            write(directory/'backup_manifest.json',dict(run_id=directory.name,files={}))
            write(file,peer);self.assertIsNone(ns['read_peer_stable'](directory,file.name))
            write(directory/'backup_manifest.json',dict(run_id=directory.name,files={file.name:dict(record(file),source_stable_during_copy=False)}))
            self.assertIsNone(ns['read_peer_stable'](directory,file.name))
            stable=dict(run_id=directory.name,files={file.name:dict(record(file),source_stable_during_copy=True)})
            write(directory/'backup_manifest.json',stable);file.write_bytes(b'{"visibility_lag":')
            self.assertIsNone(ns['read_peer_stable'](directory,file.name))
            write(file,peer);self.assertEqual(ns['read_peer_stable'](directory,file.name)[0],peer)
            (directory/'backup_manifest.json').write_bytes(b'{"partial":')
            self.assertIsNone(ns['read_peer_stable'](directory,file.name))
    def test_pair_acknowledgment_does_not_accept_wrong_partner_or_identity(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ns=self.startup(root,1);other=self.startup(root,2);own=ns['parallel_contract']();peer=other['parallel_contract']()
            identity=ns['pair_identity'](own,peer);pid=ns['parallel_pair_id'](identity)
            value=dict(peer,status='proposed_parallel_binding',peer_worker_id=1,peer_run_id=own['own_run_id'],pair_identity=identity,pair_id=pid)
            self.assertTrue(ns['validate_peer_proposal'](value,own,identity,pid))
            for key,wrong in [('peer_run_id','wrong'),('pair_id','0'*64),('worker_id',1),('peer_worker_id',2)]:
                bad=dict(value);bad[key]=wrong;self.assertFalse(ns['validate_peer_proposal'](bad,own,identity,pid))
    def test_peer_timeout_and_write_once_prevent_scientific_launch(self):
        with tempfile.TemporaryDirectory() as td:
            ns=self.startup(Path(td),1);ns['PARALLEL_TIMEOUT_SECONDS']=0
            with self.assertRaisesRegex(RuntimeError,'before900seconds'):ns['bind_parallel_workers']()
            self.assertFalse((ns['EVIDENCE']/'parallel_pair_binding.json').exists())
            with self.assertRaisesRegex(RuntimeError,'already exists'):ns['write_once_json'](ns['EVIDENCE']/'parallel_readiness.json',{})
    def test_replay_guard_is_worker_specific_and_blocks_failed_scientific_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);peer=root/'runs/correction_b_v01_worker2_old';write(peer/'backup_manifest.json',dict(scientific_stage_attempted=True))
            ns=dict(DRIVE_PROJECT=root,REMOTE_RUN=root/'runs/current',json=json)
            functions(self.render(1)['bootstrap'],ns,{'refuse_scientific_replay'});ns['refuse_scientific_replay']()
            own=root/'runs/correction_b_v01_worker1_failed';write(own/'backup_manifest.json',dict(scientific_stage_attempted=True,final_full_readback_passed=False))
            with self.assertRaisesRegex(RuntimeError,'already attempted'):ns['refuse_scientific_replay']()
    def completion_fixture(self,root,worker=1):
        x=self.render(worker);config=json.loads((b.ROOT/x['config']).read_text());keys=x['keys'];run=f'correction_b_v01_worker{worker}_artificial'
        scientific=root/'scientific';scientific.mkdir();evidence=root/'local';evidence.mkdir()
        binding=dict(pair_id='a'*64,peer_run_id=f'correction_b_v01_worker{3-worker}_artificial')
        write(evidence/'parallel_pair_binding.json',binding);completions=[]
        for cell in config['worlds']:
            key=cell['world_key'];dr=scientific/key
            value=dict(status='passed',world_key=key,world_id=cell['world_id'],source_world_key=cell['source_world_key'],source_world_id=cell['source_world_id'],
                worker_id=worker,repeat_id='R'+str(worker),batch_run_id=run,new_generated_world=False,batch_gpu_name='NVIDIA A100-SXM4-80GB',
                execution_config_sha256=b.sha((b.ROOT/x['config']).read_bytes()),runner_sha256=b.sha((b.ROOT/b.RUNNER).read_bytes()),aggregator_sha256=b.sha((b.ROOT/b.AGGREGATOR).read_bytes()),
                new_policy_count=8,evaluation_model_count=9,actual_optimizer_updates_per_policy={p:96 for p in b.ARMS},actual_evaluation_forwards_per_model={p:24 for p in ('F',)+b.ARMS},
                independent_validation_design=False,development_only=True,statistical_confirmation_claimed=False,effect_metrics_computed=False,diagnostic_metrics_computed=False,
                scoring_deferred_until_both_workers_locally_validated=True,model_predictions_saved=True,final_model_weights_saved=True,parallel_pair_binding=binding)
            write(dr/'completion.json',value);completions.append(value)
            for arm in b.ARMS:
                p=dr/'arms'/arm/'final_model/model.safetensors';p.parent.mkdir(parents=True);p.write_bytes(b'artificial-not-tensors')
            for model in ('F',)+b.ARMS:
                for name in ('result.json','predictions.npz','prediction_audit.json','evaluation_model_state.json'):
                    p=dr/'evaluation'/model/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'artificial')
        summary=dict(status='passed',worker_id=worker,repeat_id='R'+str(worker),world_count=6,completed_worlds=6,batch_run_id=run,new_policy_count=48,evaluation_model_count=54,
            batch_gpu_name='NVIDIA A100-SXM4-80GB',actual_total_optimizer_updates=4608,actual_total_evaluation_forwards=1296,independent_validation_design=False,development_only=True,
            statistical_confirmation_claimed=False,effect_metrics_computed=False,diagnostic_metrics_computed=False,awaiting_peer_and_local_audit=True,parallel_pair_binding=binding,
            execution_config_sha256=b.sha((b.ROOT/x['config']).read_bytes()),runner_sha256=b.sha((b.ROOT/b.RUNNER).read_bytes()),aggregator_sha256=b.sha((b.ROOT/b.AGGREGATOR).read_bytes()),worlds=completions)
        write(scientific/'batch_result.json',summary)
        ns=dict(SCIENTIFIC=scientific,EVIDENCE=evidence,RUN_ID=run,PROJECT_ROOT=b.ROOT,json=json,EXPECTED_WORLD_KEYS=keys,ARMS=list(b.ARMS),MODELS=['F',*b.ARMS],
            WORKER_ID=worker,REPEAT_ID='R'+str(worker),stream_hash=lambda p:b.sha(p.read_bytes()),bound_batch_gpu=lambda:'NVIDIA A100-SXM4-80GB')
        functions(x['bootstrap'],ns,{'expected_cell','world_completion','final_batch_completion'});return ns,summary
    def test_both_worker_completion_requires_full_counts_and_is_unscored(self):
        for worker in (1,2):
            with tempfile.TemporaryDirectory() as td:
                ns,summary=self.completion_fixture(Path(td),worker);keys=ns['EXPECTED_WORLD_KEYS']
                self.assertTrue(all(ns['world_completion'](k) for k in keys));self.assertTrue(ns['final_batch_completion'](keys))
                for key,value in [('actual_total_optimizer_updates',4607),('diagnostic_metrics_computed',True),('comparison_rows',[]),('engineering_gate_passed',True),('parallel_pair_binding',{})]:
                    bad=deepcopy(summary);bad[key]=value;write(ns['SCIENTIFIC']/'batch_result.json',bad);self.assertFalse(ns['final_batch_completion'](keys))
    def test_missing_weight_wrong_worker_and_incomplete_cells_refused(self):
        with tempfile.TemporaryDirectory() as td:
            ns,summary=self.completion_fixture(Path(td));key=ns['EXPECTED_WORLD_KEYS'][0]
            path=ns['SCIENTIFIC']/key/'arms'/b.ARMS[0]/'final_model/model.safetensors';path.unlink()
            self.assertFalse(ns['world_completion'](key));self.assertFalse(ns['final_batch_completion'](ns['EXPECTED_WORLD_KEYS'][:-1]))
    def test_final_full_readback_copies_all48_artificial_weights(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ns,summary=self.completion_fixture(root)
            ns.update(Path=Path,PurePosixPath=b.PurePosixPath,hashlib=hashlib,datetime=datetime,timezone=timezone,STARTUP=root/'startup',
                REMOTE_RUN=root/'remote',SCIENTIFIC_STARTED=True,_MIRROR_CACHE={},_WORLD_READBACK={})
            write(ns['EVIDENCE']/'b_progress.json',dict(status='passed',run_id=ns['RUN_ID'],current_stage='final_readback',completed_worlds=ns['EXPECTED_WORLD_KEYS']))
            for key in ns['EXPECTED_WORLD_KEYS']:
                for arm in b.ARMS:write(ns['SCIENTIFIC']/key/'arms'/arm/'audit.json',dict(artificial_fixture=True,forward_attempted=96,update_completed=96))
            functions(self.render()['bootstrap'],ns,{'atomic_bytes','file_signature','stream_hash','evidence_files','copy_and_readback','mirror_evidence'})
            receipt=ns['mirror_evidence'](force_verify=True)
            self.assertTrue(receipt['execution_complete']);self.assertTrue(receipt['final_full_readback_passed'])
            self.assertFalse(receipt['diagnostic_metrics_computed']);self.assertTrue(receipt['awaiting_peer_and_local_audit'])
            self.assertEqual(receipt['planned_trained_models'],48)
            weights=[p for p in receipt['files'] if p.endswith('/model.safetensors')];self.assertEqual(len(weights),48)
            for p,item in receipt['files'].items():
                payload=(ns['REMOTE_RUN']/p).read_bytes();self.assertEqual(len(payload),item['bytes']);self.assertEqual(b.sha(payload),item['sha256'])
    def test_admission_bindings_and_semantic_failure_rejected(self):
        config=json.loads((b.ROOT/b.CONFIGS[1]).read_text());relative=config['admission']['path'];admission=json.loads((b.ROOT/relative).read_text());paths=[relative]+[v['path'] for v in admission['files'].values()]
        source={p:record(b.ROOT/p) for p in paths}
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for p in paths+[b.CONFIGS[1]]:
                target=root/p;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((b.ROOT/p).read_bytes())
            ns=dict(PROJECT_ROOT=root,source_manifest=source,json=json,sha=b.sha)
            functions(self.render()['bootstrap'],ns,{'validate_b_admission'});self.assertTrue(ns['validate_b_admission']()['verified'])
            p=root/admission['files']['a1_arithmetic']['path'];value=json.loads(p.read_text());value['engineering_gate_passed']=False;write(p,value)
            source[str(p.relative_to(root))]=record(p)
            with self.assertRaises(RuntimeError):ns['validate_b_admission']()
    def test_source_closure_includes_two_configs_new_inputs_admission_and_no_predictions(self):
        paths=b.source_paths();self.assertTrue(set(b.CONFIGS.values()).issubset(paths))
        self.assertIn('data/b_admission_v01/manifest.json',paths);self.assertIn(b.RUNNER,paths);self.assertIn(b.AGGREGATOR,paths)
        self.assertFalse(any(p.startswith(('evidence/','data/a1_reference_v01/')) or p.endswith('.safetensors') for p in paths))
    def test_zip_corruption_duplicates_symlinks_and_traversal_refused(self):
        bootstrap=self.render()['bootstrap']
        for names,symlink,valid in [(['Pretraining_Exposure_Audit/test.txt'],False,True),(['../escape'],False,False),(['x','x'],False,False),(['Pretraining_Exposure_Audit/link'],True,False)]:
            buffer=io.BytesIO();data=b'artificial'
            with zipfile.ZipFile(buffer,'w') as z:
                for name in names:
                    info=zipfile.ZipInfo(name);info.external_attr=((stat.S_IFLNK if symlink else stat.S_IFREG)|0o644)<<16;z.writestr(info,data)
            expected={name:dict(bytes=len(data),sha256=b.sha(data)) for name in names}
            with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as z:
                if valid:
                    b.validate_archive(z,expected,bootstrap);wrong=deepcopy(expected);wrong[names[0]]['sha256']='0'*64
                    with self.assertRaises(RuntimeError):b.validate_archive(z,wrong,bootstrap)
                else:
                    with self.assertRaises(RuntimeError):b.validate_archive(z,expected,bootstrap)

if __name__=='__main__':unittest.main()
