"""Offline import/data/CLI integration of exactly the 06 source closure."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import build_complement_colab_bundle_v01 as bundle


class BundleIntegrationTests(unittest.TestCase):
    def test_extracted_closure_imports_all_inputs_and_current_gate_path(self):
        config=json.loads((bundle.ROOT/bundle.CONFIG).read_text())
        paths=bundle.source_paths(config)
        self.assertEqual(len([p for p in paths if p.startswith('protocol/replication_worlds_v01/data_world_')]),8)
        self.assertEqual(len([p for p in paths if p.startswith('evidence/colab_replication_completed_v01/scientific/') and p.endswith('_predictions.npz')]),24)
        self.assertFalse(any(p.endswith('.safetensors') for p in paths))
        with tempfile.TemporaryDirectory() as directory:
            project=Path(directory).resolve()/'Pretraining_Exposure_Audit'
            for relative in paths:
                out=project/relative;out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes((bundle.ROOT/relative).read_bytes())
            code=r'''
import ast,json,sys
from pathlib import Path
project=Path(sys.argv[1]);sys.path.insert(0,str(project/'scripts'))
import build_complement_colab_bundle_v01 as b
import run_complement_policy_v01 as r
import aggregate_complement_policy_v01 as a
import numpy as np
assert 'torch' not in sys.modules
assert b.ROOT==r.ROOT==a.ROOT==project
config_path=project/b.CONFIG
contract=r.validate_execution_config(config_path)
assert len(contract['frozen_files'])==142
ns={'PROJECT_ROOT':project,'RUN_ID':'complement_policy_v01_offline_contract'}
for name in ['STARTUP','SCIENTIFIC']:
    assignment=next(n for n in ast.parse(b.BOOTSTRAP).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    exec(compile(ast.Module(body=[assignment],type_ignores=[]),'<actual-notebook-output-path>','exec'),ns)
count=0
for world in contract['worlds']:
    c=r.load_world_config(config_path,world['world_key'])
    identity=r.stage_identity(config_path,c)
    assert identity['world_id']=='complement_policy_v01_'+world['world_key']
    assert identity['source_world_id']==world['world_id']
    assert c['arm_order']==world['new_arm_order']
    output=ns['SCIENTIFIC']/world['world_key']
    r.validate_world_output(output,c)
    r.validate_fresh_gate_path(output,ns['STARTUP']/'result.json')
    for policy in c['arm_order']:
        fragments,meta,slots=r.load_training(c,policy)
        assert fragments.shape==(192,144) and len(slots)==96
        count+=1
    old=r.read_json(project/world['configuration'])
    r.legacy.validate_config(old)
    r.legacy.validate_world_metadata(old)
    with np.load(project/c['source_dataset_dir']/'evaluation.npz',allow_pickle=False) as data:
        ev={name:data[name].copy() for name in data.files}
    r.validate_evaluation_arrays(ev,c)
assert count==16 and 'torch' not in sys.modules
print(json.dumps({'actual_new_policy_arrays_verified':count,'actual_old_world_metadata_verified':8,'actual_gate_path_contracts_verified':8,'torch_imported':False}))
'''
            result=subprocess.run([sys.executable,'-I','-c',code,str(project)],text=True,capture_output=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            evidence=json.loads(result.stdout)
            self.assertEqual(evidence['actual_new_policy_arrays_verified'],16)
            self.assertFalse(evidence['torch_imported'])
            for filename in [bundle.RUNNER_PATH,bundle.AGGREGATOR_PATH]:
                cli=subprocess.run([sys.executable,str(project/filename),'--help'],text=True,capture_output=True,timeout=20)
                self.assertEqual(cli.returncode,0,cli.stderr)
                self.assertIn('--config',cli.stdout);self.assertIn('--output',cli.stdout);self.assertIn('--world',cli.stdout)

    def test_notebook_completion_fields_exist_in_actual_producers(self):
        """Catch missing receipt keys before packaging without fabricating weights."""
        runner=ast.parse((bundle.ROOT/bundle.RUNNER_PATH).read_text())
        aggregator=ast.parse((bundle.ROOT/bundle.AGGREGATOR_PATH).read_text())
        def keyword_names(tree,name):
            fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
            return {kw.arg for n in ast.walk(fn) if isinstance(n,ast.Call) for kw in n.keywords}
        identity=keyword_names(runner,'stage_identity')
        train=identity|keyword_names(runner,'do_train')
        evaluate=identity|keyword_names(runner,'do_evaluate')
        world=identity|keyword_names(aggregator,'verify_world')
        batch=keyword_names(aggregator,'aggregate')
        def consumed(source,fnname,param):
            fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==fnname)
            return {n.args[0].value for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                and isinstance(n.func.value,ast.Name) and n.func.value.id==param and n.func.attr=='get'
                and n.args and isinstance(n.args[0],ast.Constant)}
        self.assertFalse(consumed(bundle.BATCH,'validate_training','result')-train)
        self.assertFalse(consumed(bundle.BATCH,'validate_evaluation','result')-evaluate)
        self.assertFalse(consumed(bundle.MIRROR,'world_completion','result')-world)
        self.assertFalse(consumed(bundle.BATCH,'run_complement_batch','summary')-batch)
        self.assertFalse(consumed(bundle.MIRROR,'mirror_evidence','summary')-batch)


if __name__=='__main__': unittest.main()
