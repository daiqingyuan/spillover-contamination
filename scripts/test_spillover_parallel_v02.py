"""Artificial two-session startup tests; no GPU or research predictions."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import tempfile,unittest,ast,io,json,stat,zipfile
import spillover_parallel_contract_v02 as h
import build_spillover_colab_bundle_v02 as b
import run_spillover_stress_v02 as rt

def ready(part,gpu=h.GPUS[1],source=None,suffix='fixture'):
    return dict(schema='spillover_parallel_ready_v02',part_id=part,run_id=f'spillover_stress_v02_part{part}_{suffix}',
        gpu=gpu,source_binding=source or {'fixture':'fixed'},science_started=False)

class ParallelContracts(unittest.TestCase):
    def test_both_start_concurrently_without_any_peer_training_result(self):
        for gpu in h.GPUS:
            with tempfile.TemporaryDirectory() as td,ThreadPoolExecutor(2) as executor:
                one,two=ready(1,gpu),ready(2,gpu);source=one['source_binding']
                futures=[executor.submit(h.handshake,td,x,source,3,.01,lambda x:None) for x in (two,one)]
                pairs=[f.result(timeout=5) for f in futures]
                self.assertEqual(pairs[0]['shared_sha256'],pairs[1]['shared_sha256'])
                for part,pair in [(2,pairs[0]),(1,pairs[1])]:
                    self.assertEqual(h.validate_binding(pair,part,ready(part,gpu)['run_id'],source),gpu)
                    self.assertFalse(pair['peer_training_completion_required'])
                self.assertEqual(len(list(Path(td).glob('*.json'))),4)
    def test_single_session_wait_times_out_without_science(self):
        with tempfile.TemporaryDirectory() as td:
            one=ready(1)
            with self.assertRaisesRegex(RuntimeError,'Timed out'):h.handshake(td,one,one['source_binding'],.03,.005,lambda x:None)
            self.assertTrue((Path(td)/('ready_'+one['run_id']+'.json')).exists())
            self.assertEqual(list(Path(td).glob('ack_*')),[])
    def test_gpu_mismatch_stops_both_before_ack(self):
        with tempfile.TemporaryDirectory() as td:
            one,two=ready(1,h.GPUS[0]),ready(2,h.GPUS[1]);h.publish(Path(td)/('ready_'+two['run_id']+'.json'),two)
            with self.assertRaisesRegex(RuntimeError,'GPU models differ'):h.handshake(td,one,one['source_binding'],1,.01,lambda x:None)
            self.assertEqual(list(Path(td).glob('ack_*')),[])
    def test_source_mismatch_and_unreviewed_gpu_refused(self):
        for bad in [ready(2,source={'fixture':'changed'}),ready(2,gpu='NVIDIA L4')]:
            with self.assertRaises(RuntimeError):h.select_pair([ready(1),bad],ready(1)['source_binding'])
    def test_duplicate_part_or_mixed_old_version_refused(self):
        source=ready(1)['source_binding']
        with self.assertRaisesRegex(RuntimeError,'Multiple'):h.select_pair([ready(1),ready(1,suffix='duplicate'),ready(2)],source)
        bad=ready(2);bad['run_id']='spillover_stress_v01_part2_old'
        with self.assertRaisesRegex(RuntimeError,'run ID'):h.select_pair([ready(1),bad],source)
    def test_ack_and_binding_tampering_refused(self):
        pair={str(i):ready(i) for i in (1,2)};acks={k:h.make_ack(v,pair) for k,v in pair.items()};source=pair['1']['source_binding']
        bad=deepcopy(acks);bad['2']['ready_digests']['1']='wrong'
        with self.assertRaisesRegex(RuntimeError,'acknowledgement'):h.assemble_binding(1,pair,bad,source)
        binding=h.assemble_binding(1,pair,acks,source)
        for field,value in [('shared_sha256','wrong'),('run_id',ready(2)['run_id']),('part_id',2),('peer_training_completion_required',True)]:
            altered=deepcopy(binding);altered[field]=value
            with self.assertRaises(RuntimeError):h.validate_binding(altered,1,ready(1)['run_id'],source)
    def test_existing_records_never_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'ready.json';a=ready(1);h.publish(p,a);h.publish(p,a);before=p.read_bytes()
            with self.assertRaises(RuntimeError):h.publish(p,ready(2))
            self.assertEqual(p.read_bytes(),before)
    def test_run_ids_cannot_escape_registry(self):
        for value in ['../outside','spillover_stress_v02_part1_../x','spillover_stress_v02_part2_x','spillover_stress_v02_part1_']:
            a=ready(1);a['run_id']=value
            with self.assertRaises(RuntimeError):h.validate_ready(a,a['source_binding'])
    def test_binding_is_rechecked_by_scientific_preflight(self):
        from test_spillover_runner_v02 import engineering_receipt_fixture
        from unittest.mock import patch
        c=rt.load_world_config(rt.ROOT/rt.CONFIG,'world_01');identity=rt.stage_identity(rt.ROOT/rt.CONFIG,c)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td).resolve();(root/'data').symlink_to(rt.ROOT/'data',target_is_directory=True)
            output=root/'evidence/controlled_scientific/spillover_stress_v02_part1_fixture/world_01';output.mkdir(parents=True)
            gate=engineering_receipt_fixture(root/'evidence/controlled_startup/spillover_stress_v02_part1_fixture_b8_gate',c)
            with patch.object(rt,'ROOT',root):rt.do_preflight(output,c,identity,gate)
            result=rt.verify_preflight(output,identity);self.assertIn('parallel_binding',result)
            receipt=rt.read_json(output/'parallel_binding.json');receipt['shared_sha256']='tampered'
            rt.write_json(output/'parallel_binding.json',receipt)
            with self.assertRaises(RuntimeError):rt.verify_preflight(output,identity)
    def test_notebooks_allow_parallel_and_bind_before_preflight(self):
        for part in (1,2):
            x=b.render(part);codes=[c for c in x['notebook']['cells'] if c['cell_type']=='code']
            self.assertEqual(len(codes),6)
            for c in codes:ast.parse(''.join(c['source']));self.assertEqual(c['outputs'],[]);self.assertIsNone(c['execution_count'])
            joined='\n'.join(''.join(c['source']) for c in codes)
            self.assertNotIn('bind_prior_part',joined);self.assertNotIn('PART1_BINDING',joined)
            self.assertIn('parallel_handshake(',''.join(codes[1]['source']))
            self.assertIn("'--parallel-binding'",x['batch']);self.assertIn('parallel_pair_shared_sha256',x['bootstrap'])
            self.assertIn(f'spillover_stress_v02_part{part}_',x['bootstrap'])
    def test_gpu_static_allowlist_cases_unchanged(self):
        self.assertEqual(b.template.gpu_gate_self_test()['static_a100_gate_cases_passed'],10)
    def test_exact_scientific_arrays_seeds_and_primary_design_unchanged(self):
        for part in (1,2):
            old=json.loads((b.ROOT/f'protocol/spillover_execution_v01_part{part}.json').read_text());new=rt.validate_execution_config(b.ROOT/f'protocol/spillover_execution_v02_part{part}.json')
            for key in ['worlds','world_order','model','training','evaluation','analysis','environment','limits','completion','root_data','design']:
                self.assertEqual(new[key],old[key],key)
            self.assertFalse(new['cross_part']['part2_requires_final_passed_part1'])
    def test_training_evaluation_and_factorial_math_asts_unchanged(self):
        for module,functions in [('run_spillover_stress',['do_train','do_evaluate']),('analyze_spillover_factorial',['analyze','direction','rms'])]:
            trees=[ast.parse((b.ROOT/f'scripts/{module}_v0{i}.py').read_text()) for i in (1,2)]
            for name in functions:
                nodes=[next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name==name) for t in trees]
                self.assertEqual(ast.dump(nodes[0]),ast.dump(nodes[1]),name)
    def test_parallel_part_rosters_are_disjoint_and_archive_digests_checked(self):
        a,c=b.render(1),b.render(2);self.assertFalse(set(a['keys'])&set(c['keys']))
        data=b'fixture';buf=io.BytesIO();name='Pretraining_Exposure_Audit/test.txt'
        with zipfile.ZipFile(buf,'w') as z:
            i=zipfile.ZipInfo(name);i.external_attr=(stat.S_IFREG|0o644)<<16;z.writestr(i,data)
        expected={name:{'bytes':len(data),'sha256':b.sha(data)}}
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
            b.validate_archive(z,expected,a['bootstrap']);expected[name]['sha256']='wrong'
            with self.assertRaises(RuntimeError):b.validate_archive(z,expected,a['bootstrap'])

if __name__=='__main__':unittest.main()
