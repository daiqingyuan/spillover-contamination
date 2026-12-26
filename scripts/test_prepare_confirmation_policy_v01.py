import unittest
from copy import deepcopy
import numpy as np
import prepare_confirmation_policy_v01 as p


class ConfirmationPreparationTests(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(103)
        self.c=r.normal(size=(192,144)).astype(np.float32)
        self.ev=dict(pre_target=r.normal(100,2,(64,16)).astype(np.float32),post_target=r.normal(200,2,(64,16)).astype(np.float32))
        self.z=np.tile([1]*8+[0]*8,4).astype(np.int8);self.f=np.repeat(p.FAMILIES,16)
        self.b=[dict(optimizer_step=k,round=k//24,fragment_ids=list(range(8*(k%24),8*(k%24)+8))) for k in range(96)]

    def build(self,policy,mask):return p.build_policy(self.c,self.ev,self.z,mask,self.f,self.b,policy)

    def test_williams_position_adjacent_and_pairwise_balance(self):
        rows,order,layout=p.seed_layout(2026110507);p.verify_order(rows)
        self.assertEqual(sorted(order),[f'world_{i:02d}' for i in range(1,9)])
        self.assertEqual((rows,order,layout),p.seed_layout(2026110507))
        bad=deepcopy(rows);bad[0]['arm_order']=bad[1]['arm_order']
        with self.assertRaises(RuntimeError):p.verify_order(bad)

    def test_all_four_masks_intended_dose_and_shared_input(self):
        masks={'C':np.zeros(64,dtype=np.int8),'E_original':self.z,'E_complement':1-self.z,'E_random':p.random_mask(2026110507,1,self.f)}
        before=self.c.copy()
        for policy,mask in masks.items():
            train,schedule,audit=self.build(policy,mask)
            self.assertTrue(np.array_equal(train[:,:128],self.c[:,:128]))
            self.assertEqual(audit['canonical_target_pre_window_presentations'],0 if policy=='C' else 128)
            self.assertEqual(audit['actual_optimizer_updates'],0)
            self.assertEqual(len(schedule['batches']),96)
        self.assertTrue(np.array_equal(before,self.c))

    def test_independent_random_is_reproducible_without_overlap_rejection(self):
        self.assertTrue(np.array_equal(p.random_mask(91,3,self.f),p.random_mask(91,3,self.f)))
        a=self.build('E_random',self.z)[0];b=self.build('E_original',self.z)[0]
        self.assertTrue(np.array_equal(a,b))
        self.build('E_random',1-self.z)

    def test_c_cannot_have_exposure_and_noncontrol_balance_required(self):
        with self.assertRaises(RuntimeError):self.build('C',self.z)
        with self.assertRaises(RuntimeError):self.build('E_original',np.zeros(64,dtype=np.int8))
        with self.assertRaises(RuntimeError):self.build('E_random',self.z.astype(np.float32))

    def test_leak_and_schedule_corruption_are_rejected(self):
        self.c[0,:16]=self.ev['post_target'][0]
        with self.assertRaises(RuntimeError):self.build('C',np.zeros(64,dtype=np.int8))
        self.c[0,:16]=0;self.b[0]['fragment_ids'][0]=self.b[0]['fragment_ids'][1]
        with self.assertRaises(RuntimeError):self.build('E_original',self.z)

    def test_equal_scalar_does_not_reduce_exposure_position_dose(self):
        self.ev['pre_target'][0,0]=self.c[128,128]
        audit=self.build('E_original',self.z)[2]
        self.assertEqual(audit['replaced_probe_label_positions'],512)
        self.assertEqual(audit['actual_distinct_changed_scalars'],511)
        self.assertEqual(audit['canonical_target_pre_label_presentations'],2048)


if __name__=='__main__':unittest.main()
