"""Temporary artificial predictions exercise the real candidate/reference/save chain.

Only expensive training-evidence validation is mocked here; all score archives,
candidate hashes, seal checks, and notebook completion guards are real file I/O.
"""
import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import spillover_correction_observable_v01 as o
import aggregate_spillover_correction_v01 as a
import run_spillover_correction_v01 as r
import build_spillover_correction_colab_v01 as b

class AggregateContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name).resolve()/'spillover_correction_v01_part1_artificial';self.folder.mkdir()
        self.cfg=r.ROOT/r.CONFIG;self.config=r.validate_execution_config(self.cfg);self.order=self.config['world_order']
        self.completions={};self.events=[]
        for pos,key in enumerate(self.order):
            c=r.load_world_config(self.cfg,key);data=r.ROOT/c['dataset_dir'];dr=self.folder/key;dr.mkdir()
            with np.load(data/'evaluation.npz') as ev:
                targets=np.stack([ev[p+'_target'] for p in o.PERIODS]);masks=r.validate_evaluation_arrays(dict(ev),c)
            provenance={}
            for m in r.MODELS:
                z=np.zeros(64,dtype=np.int8) if m in ('F','C') else masks[m]
                loss=2-.3*z-.2*z[np.arange(64)^1]-.1*z*z[np.arange(64)^1]
                directory=dr/'evaluation'/m;directory.mkdir(parents=True)
                np.savez(directory/'predictions.npz',median=(targets+loss[None,:,None]).astype(np.float32))
                provenance[m]=dict(path=f'evaluation/{m}/predictions.npz',**o.record(directory/'predictions.npz'))
                for n in ['result.json','prediction_audit.json','evaluation_model_state.json']:(directory/n).write_text('{"artificial":true}')
                if m!='F':
                    weights=dr/'arms'/m/'final_model';weights.mkdir(parents=True);(weights/'model.safetensors').write_bytes(b'artificial-not-weights')
            row=dict(r.stage_identity(self.cfg,c),status='passed',batch_run_id=self.folder.name,batch_gpu_name=r.ALLOWED_GPUS[1],
                new_policy_count=9,evaluation_model_count=10,arm_order=c['arm_order'],effect_metrics_computed=False,
                actual_optimizer_updates_per_policy={p:96 for p in r.POLICIES},actual_evaluation_forwards_per_model={p:24 for p in r.MODELS},
                scoring_deferred_until_all_part_cells_validated=True,model_predictions_saved=True,final_model_weights_saved=True,
                aggregator_sha256=o.record(Path(a.__file__))['sha256'],prediction_provenance=provenance,
                started_utc=f'2026-11-05T00:00:{2*pos:02d}+00:00',finished_utc=f'2026-11-05T00:00:{2*pos+1:02d}+00:00')
            o.write_new(dr/'completion.json',row);self.completions[key]=row
    def completion(self,folder,config,key,require_saved=False):
        self.events.append('verify:'+key);self.assertTrue(require_saved)
        return self.completions[key]
    def aggregate(self):
        real=a.load_world_losses
        def losses(*args):
            self.assertTrue((self.folder/'candidate_seal.json').is_file());self.assertEqual(len(self.events),4)
            return real(*args)
        with patch.object(a,'verify_world',side_effect=self.completion),patch.object(a,'load_world_losses',side_effect=losses):
            return a.aggregate(self.folder,self.cfg)
    def seal(self):return o.seal_candidates(self.folder,self.cfg)
    def test_actual_candidates_reference_and_notebook_completion_guards(self):
        self.seal();value=self.aggregate()
        self.assertEqual(value['actual_total_optimizer_updates'],3456);self.assertEqual(value['independent_base_worlds'],2)
        self.assertEqual(value['actual_total_canonical_labels'],65536);self.assertFalse(value['final_correction_analysis'])
        self.assertTrue(value['candidates_sealed_before_reference_scoring'])
        o.write_new(self.folder/'batch_result.json',value)
        for row in value['worlds']:o.write_new(self.folder/row['world_key']/'result.json',row)
        rendered=b.render(1);ns=dict(SCIENTIFIC=self.folder,RUN_ID=self.folder.name,PROJECT_ROOT=r.ROOT,json=json,
            EXPECTED_WORLD_KEYS=sorted(self.order),ARMS=list(r.POLICIES),MODELS=list(r.MODELS),
            stream_hash=lambda p:o.record(p)['sha256'],bound_batch_gpu=lambda:r.ALLOWED_GPUS[1])
        for node in ast.parse(rendered['bootstrap']).body:
            if isinstance(node,ast.FunctionDef) and node.name in ('world_completion','final_batch_completion'):
                exec(compile(ast.Module(body=[node],type_ignores=[]),'<artificial-completion-guards>','exec'),ns)
        self.assertTrue(all(ns['world_completion'](k) for k in self.order))
        self.assertTrue(ns['final_batch_completion'](self.order))
        (self.folder/'candidate_seal.json').write_text('{}')
        self.assertFalse(ns['final_batch_completion'](self.order))
    def test_missing_seal_and_changed_candidate_rejected_before_reference(self):
        with self.assertRaises(FileNotFoundError):self.aggregate()
        self.events=[];self.seal()
        (self.folder/self.order[0]/'candidate.json').write_text('{}')
        with self.assertRaises(RuntimeError):self.aggregate()
    def test_missing_cell_replay_or_mixed_gpu_refused(self):
        self.seal();self.completions[self.order[0]]['batch_gpu_name']=r.ALLOWED_GPUS[0]
        with self.assertRaisesRegex(RuntimeError,'Mixed'):self.aggregate()
        self.completions[self.order[0]]['batch_gpu_name']=r.ALLOWED_GPUS[1]
        (self.folder/self.order[0]/'result.json').write_text('{}')
        with self.assertRaisesRegex(RuntimeError,'replay'):self.aggregate()
    def test_candidate_stage_precedes_reference_subprocess_in_notebook(self):
        for part in (1,2):
            source=b.render(part)['batch']
            self.assertLess(source.index("supervise('seal_all_candidates'"),source.index("supervise('aggregate_all_part_cells'"))
            self.assertIn("len(config['worlds'])==4",source)
            self.assertIn("len(w['arm_order'])==9",source)
            self.assertIn('all 36 weights',source)

if __name__=='__main__':unittest.main()
