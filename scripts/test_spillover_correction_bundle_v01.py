"""Notebook static gates, part binding and archive safety on artificial files."""
import ast,io,json,stat,tempfile,unittest,zipfile
from copy import deepcopy
from pathlib import Path
import build_spillover_correction_colab_v01 as b

class BundleContracts(unittest.TestCase):
    def test_both_notebooks_compile_and_share_sources_not_execution_ids(self):
        a,c=b.render(1),b.render(2)
        self.assertNotEqual(a['config_sha'],c['config_sha']);self.assertFalse(set(a['keys'])&set(c['keys']))
        for x in [a,c]:
            codes=[q for q in x['notebook']['cells'] if q['cell_type']=='code'];self.assertEqual(len(codes),6)
            for q in codes:
                self.assertIsNone(q['execution_count']);self.assertEqual(q['outputs'],[]);ast.parse(''.join(q['source']))
            self.assertIn("get('actual_forward_calls')==24",x['batch']);self.assertIn("get('prediction_shape')==[3,64,16]",x['batch'])
            self.assertIn("get('actual_total_evaluation_forwards')==960",x['bootstrap'])
            self.assertNotIn('confirmation_policy_v02',x['bootstrap']+x['batch'])
    def test_gpu_static_gate_actual_allowlist_cases(self):
        self.assertEqual(b.template.gpu_gate_self_test()['static_a100_gate_cases_passed'],10)
    def test_source_closure_includes_both_configs_and_all_new_data_only(self):
        paths=b.source_paths()
        for part in (1,2):self.assertIn(f'protocol/spillover_correction_execution_v01_part{part}.json',paths)
        self.assertEqual(sum(x.endswith('/evaluation.npz') for x in paths),8)
        self.assertFalse(any(x.endswith('.safetensors') for x in paths))
    def fixture(self,root,part):
        run=root/'runs'/f'spillover_correction_v01_part{part}_current';run.mkdir(parents=True)
        rels=['protocol/spillover_correction_design_v01.json','protocol/spillover_correction_execution_v01_part1.json','scripts/run_spillover_correction_v01.py','scripts/aggregate_spillover_correction_v01.py','scripts/spillover_correction_observable_v01.py']
        sources={k:{'sha256':'artificial','bytes':1} for k in rels}
        def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))
        ns=dict(PART_ID=part,PART1_BINDING=None,DRIVE_PROJECT=root,REMOTE_RUN=run,EVIDENCE=root/'local',json=json,sha=b.sha,source_manifest=sources,write_json=write)
        node=next(n for n in ast.parse(b.PART_BINDING.replace('__PART__',str(part))).body if isinstance(n,ast.FunctionDef))
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<prior-part-test>','exec'),ns)
        return ns,write,sources
    def prior(self,root,write,sources):
        path=root/'runs/spillover_correction_v01_part1_complete';keys=[f'world_{i:02d}' for i in range(1,5)]
        result=dict(status='passed',part_id=1,per_cell_scores_only=True,batch_run_id=path.name,batch_gpu_name='NVIDIA A100-SXM4-80GB')
        write(path/'scientific/batch_result.json',result);data=(path/'scientific/batch_result.json').read_bytes()
        write(path/'package_receipt.json',dict(source_files=sources))
        backup=dict(run_id=path.name,final_full_readback_passed=True,scientific_result_passed=True,completed_worlds=keys,world_full_readback_passed=keys,
            files={'scientific/batch_result.json':dict(bytes=len(data),sha256=b.sha(data))})
        write(path/'backup_manifest.json',backup);return path,backup
    def test_part2_requires_complete_prior_and_binds_gpu_and_source(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ns,write,sources=self.fixture(root,2)
            with self.assertRaisesRegex(RuntimeError,'exactly one'):ns['bind_prior_part']()
            prior,backup=self.prior(root,write,sources);ns['bind_prior_part']()
            self.assertEqual(ns['PART1_BINDING']['gpu'],'NVIDIA A100-SXM4-80GB')
            (prior/'scientific/batch_result.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'readback differs'):ns['bind_prior_part']()
    def test_prior_wrong_sources_or_incomplete_roster_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ns,write,sources=self.fixture(root,2);prior,backup=self.prior(root,write,sources)
            write(prior/'package_receipt.json',dict(source_files={}))
            with self.assertRaisesRegex(RuntimeError,'different frozen sources'):ns['bind_prior_part']()
            write(prior/'package_receipt.json',dict(source_files=sources));backup['completed_worlds'].pop();write(prior/'backup_manifest.json',backup)
            with self.assertRaisesRegex(RuntimeError,'identity differs'):ns['bind_prior_part']()
    def test_duplicate_scientific_attempt_refused_even_after_partial_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ns,write,_=self.fixture(root,1)
            write(root/'runs/spillover_correction_v01_part1_failed/backup_manifest.json',{'scientific_stage_attempted':True,'final_full_readback_passed':False})
            with self.assertRaisesRegex(RuntimeError,'already scientifically attempted'):ns['bind_prior_part']()
    def test_cross_part_gpu_mismatch_fails_before_science(self):
        calls=[];ns=dict(PART_ID=2,PART1_BINDING={'gpu':'NVIDIA A100-SXM4-80GB'},preflight={'gpu':'NVIDIA A100-SXM4-40GB'},
            write_json=lambda *x:calls.append('receipt'),EVIDENCE=Path('/fake'),mirror_evidence=lambda **x:calls.append('backup'))
        with self.assertRaisesRegex(RuntimeError,'same exact GPU'):exec(b.GPU_BINDING,ns)
        self.assertEqual(calls,['receipt','backup'])
    def test_archive_tamper_traversal_and_duplicate_refused(self):
        bootstrap=b.render(1)['bootstrap']
        for names,valid in [(['Pretraining_Exposure_Audit/test.txt'],True),(['../escape.txt'],False),(['x','x'],False)]:
            buf=io.BytesIO();data=b'artificial'
            with zipfile.ZipFile(buf,'w') as z:
                for n in names:
                    i=zipfile.ZipInfo(n);i.external_attr=(stat.S_IFREG|0o644)<<16;z.writestr(i,data)
            expected={n:{'bytes':len(data),'sha256':b.sha(data)} for n in names}
            with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
                if valid:b.validate_archive(z,expected,bootstrap)
                else:
                    with self.assertRaises(RuntimeError):b.validate_archive(z,expected,bootstrap)

if __name__=='__main__':unittest.main()
