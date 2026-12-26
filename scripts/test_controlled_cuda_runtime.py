"""Offline tests of CUDA guardrails and dataset semantics; no CUDA/model run."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import controlled_training_cuda_runtime as runtime
import smoke_controlled_training_cuda as startup


class CUDAStartupOfflineTests(unittest.TestCase):
    def test_exact_cuda_build_and_rejection(self):
        got=runtime.verify_torch_build('2.15.0+cu132','2.15.0+cu132','13.2')
        self.assertEqual(got['compiled_cuda'],'13.2')
        self.assertFalse(got['cuda_build_execution_verified'])
        invalid=[('2.15.0','2.15.0+cu132','13.2'),
                 ('2.15.0+cu126','2.15.0+cu126','12.6'),
                 ('2.15.0+cu132','2.15.0+cu132','13.1'),
                 ('2.15.0+cpu','2.15.0+cpu',None),
                 ('2.16.0+cu132','2.16.0+cu132','13.2'),
                 ('2.15.0rc1+cu132','2.15.0rc1+cu132','13.2')]
        for args in invalid:
            with self.subTest(args=args),self.assertRaises(RuntimeError):
                runtime.verify_torch_build(*args)

    def test_official_chronos_source_hashes_are_checked(self):
        versions={'chronos-forecasting':'2.3.2','transformers':'5.22.1',
                  'accelerate':'1.15.0','torch':'2.15.0+cu132'}
        with patch.object(runtime,'version',side_effect=versions.__getitem__), \
             patch.object(runtime.torch,'__version__','2.15.0+cu132'), \
             patch.object(runtime.torch.version,'cuda','13.2'):
            # Read real installed official source files, no model weights.
            self.assertEqual(runtime.verify_source_pins(),versions)
            with patch.object(runtime,'file_hash',return_value='tampered'):
                with self.assertRaisesRegex(RuntimeError,'source changed'):
                    runtime.verify_source_pins()

    def test_no_cuda_fails_before_loading_any_model(self):
        with tempfile.TemporaryDirectory() as d,patch.object(startup,'ROOT',Path(d)), \
             patch.object(torch.cuda,'is_available',return_value=False), \
             patch.dict(os.environ,{'WORLD_SIZE':'1','LOCAL_RANK':'-1'}), \
             patch('huggingface_hub.hf_hub_download',side_effect=AssertionError('No downloads allowed')):
            output=Path(d)/'evidence/controlled_startup/no_gpu'
            with patch('sys.argv',['smoke','--output',str(output)]),redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError,'CUDA device is unavailable; no fallback'):
                    startup.main()
            report=json.loads((output/'result.json').read_text())
            self.assertEqual(report['status'],'failed')
            self.assertEqual(report['actual_verified_optimizer_updates'],0)
            self.assertFalse(report['study_dataset_opened'])
            self.assertFalse(report['effect_metrics_computed'])
            self.assertFalse((output/'engineering_background.npz').exists())

    def test_output_containment_no_overwrite_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as d,patch.object(startup,'ROOT',Path(d)):
            root=Path(d)
            allowed=root/'evidence/controlled_startup'
            path=startup.prepare_output_path(allowed/'good')
            self.assertEqual(path,allowed.resolve()/'good')
            with self.assertRaises(FileExistsError):
                startup.prepare_output_path(allowed/'good')
            for invalid in [allowed,allowed/'../../outside',root/'outside']:
                with self.subTest(invalid=invalid),self.assertRaises(RuntimeError):
                    startup.prepare_output_path(invalid)
            (root/'external').mkdir()
            (allowed/'redirect').symlink_to(root/'external',target_is_directory=True)
            with self.assertRaises(RuntimeError):
                startup.prepare_output_path(allowed/'redirect/new')

    def test_actual_official_dataset_matches_schedule_and_rejects_replay(self):
        fragments=np.arange(4*144,dtype=np.float32).reshape(4,144)
        schedule=[[2,0],[3,1]]
        with tempfile.TemporaryDirectory() as d:
            expected=runtime.expected_batches(fragments,schedule)
            ledger=runtime.AuditLedger(Path(d)/'audit.json',expected,{'purpose':'offline test'})
            dataset=runtime.ScheduledChronos2Dataset(fragments,schedule,ledger)
            trainer=runtime.AuditedChronos2Trainer.__new__(runtime.AuditedChronos2Trainer)
            trainer.audit=ledger
            batches=list(iter(dataset))
            for i,batch in enumerate(batches):
                metadata=batch.pop('_audit')
                self.assertEqual(metadata['fragment_ids'],schedule[i])
                got=trainer._validate_batch(batch,i)
                self.assertEqual(got['full_window_hash'],expected[i]['full_window_hash'])
                changed={**batch,'future_target':batch['future_target'].clone()}
                changed['future_target'][0,0]+=1
                with self.assertRaisesRegex(RuntimeError,'disagrees with schedule'):
                    trainer._validate_batch(changed,i)
                with self.assertRaisesRegex(RuntimeError,'not on CUDA'):
                    trainer._validate_batch(batch,i,require_cuda=True)
            self.assertEqual(ledger.data['drawn_batches'],2)
            self.assertEqual(ledger.data['update_completed'],0)
            self.assertEqual(ledger.data['actual_consumed_training_examples'],0)
            with self.assertRaisesRegex(RuntimeError,'replay/resume'):
                list(iter(dataset))

    def test_invalid_schedules_are_rejected(self):
        fragments=np.ones((2,144),dtype=np.float32)
        for schedule in [[],[[]],[[0,0]],[[0,2]],[[-1,0]],[[0],[0,1]]]:
            with self.subTest(schedule=schedule),self.assertRaises(ValueError):
                runtime.ScheduledChronos2Dataset(fragments,schedule,None)


if __name__=='__main__':
    unittest.main()
