"""Fail-closed orchestration with explicitly artificial completion fixtures."""
from pathlib import Path
from unittest.mock import patch
import tempfile,unittest
import numpy as np
import aggregate_spillover_stress_v02 as a
import run_spillover_stress_v02 as r
from test_spillover_analysis_v02 import fixture

class AggregateContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.folder=Path(self.temp.name).resolve()
        self.cfg=r.ROOT/r.CONFIG;self.order=r.validate_execution_config(self.cfg)['world_order'];self.events=[]
        _,self.pred,self.ev,self.masks,self.families=fixture(False)
        for key in self.order:
            (self.folder/key).mkdir();(self.folder/key/'completion.json').write_text('{}')
    def completion(self,folder,config,key,require_saved=False):
        self.events.append('verify:'+key);self.assertTrue(require_saved)
        i=self.order.index(key);c=r.load_world_config(config,key)
        return dict(world_key=key,base_world=c['base_world'],group_level=c['group_level'],part_id=1,
            parallel_pair_shared_sha256='artificial_shared_pair',
            batch_run_id='spillover_stress_v02_part1_artificial',batch_gpu_name=r.ALLOWED_GPUS[1],
            started_utc=f'2026-11-05T00:00:{2*i:02d}+00:00',finished_utc=f'2026-11-05T00:00:{2*i+1:02d}+00:00')
    def predictions(self,*args):
        self.events.append('predict');self.assertEqual(sum(x.startswith('verify') for x in self.events),8)
        return self.pred,self.ev,self.masks,self.families
    def run_aggregate(self):
        with patch.object(a,'verify_world',side_effect=self.completion),patch.object(a,'load_world_predictions',side_effect=self.predictions):
            return a.aggregate(self.folder,self.cfg)
    def test_all_completions_before_scores_and_no_final_partial_comparison(self):
        result=self.run_aggregate();self.assertEqual(result['independent_base_worlds'],4)
        self.assertEqual(result['actual_total_evaluation_forwards'],960);self.assertTrue(result['per_cell_scores_only'])
        self.assertFalse(result['final_factorial_analysis']);self.assertIsNone(result['primary_comparison'])
    def test_missing_cell_refused_before_any_score(self):
        path=self.folder/self.order[-1];(path/'completion.json').unlink();path.rmdir()
        with self.assertRaises(RuntimeError):self.run_aggregate()
        self.assertEqual(self.events,[])
    def test_score_replay_refused(self):
        (self.folder/self.order[0]/'result.json').write_text('{}')
        with self.assertRaises(RuntimeError):self.run_aggregate()
    def test_mixed_gpu_refused_before_scoring(self):
        original=self.completion
        def changed(*args,**kwargs):
            v=original(*args,**kwargs)
            if v['world_key']==self.order[0]:v['batch_gpu_name']=r.ALLOWED_GPUS[0]
            return v
        self.completion=changed
        with self.assertRaisesRegex(RuntimeError,'Mixed'):self.run_aggregate()
        self.assertNotIn('predict',self.events)

if __name__=='__main__':unittest.main()
