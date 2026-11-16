"""Receipt refusal and actual tiny two-rank Gloo joint backward preflight."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

from contextlib import nullcontext
from datetime import timedelta
import json
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from diffusers.training_utils import EMAModel
from tools.checks.check_joint_ddp_acceptance import validate_gpus, tensor_receipts, assert_rank_receipts
from tsbpp.logical_batch_gradients import backward_joint_logical_batch
from test_structured_training import make_joint
from test_joint_workspace import TinyJointRawDataset


def tiny_ddp_worker(rank,directory):
    torch.set_num_threads(2)
    dist.init_process_group('gloo',init_method='file://' + directory + '/rendezvous',
                            rank=rank,world_size=2,timeout=timedelta(seconds=30))
    torch.manual_seed(71)
    _, raw = make_joint()
    raw.train()
    model = torch.nn.parallel.DistributedDataParallel(raw,find_unused_parameters=True,static_graph=False)
    optimizer = raw.get_optimizer(lr=1e-4,weight_decay=1e-6,betas=(.95,.999))
    ema = EMAModel(raw.parameters())
    torch.manual_seed(120+rank)
    batch = TinyJointRawDataset()[rank]
    optimizer.zero_grad(set_to_none=True)
    result = backward_joint_logical_batch(model,raw,batch,microbatch_size=1,
        autocast=nullcontext,no_sync=lambda prepared: prepared.no_sync())
    stages = {}
    for stage, values in [('gradients',((name,p.grad) for name,p in raw.named_parameters() if p.requires_grad))]:
        local = tensor_receipts(values); gathered=[None,None]; dist.all_gather_object(gathered,local)
        stages[stage] = assert_rank_receipts(gathered,stage=stage)
    optimizer.step(); ema.step(raw.parameters())
    for stage, values in [('parameters',((name,p) for name,p in raw.named_parameters() if p.requires_grad)),
                          ('ema',((str(i),p) for i,p in enumerate(ema.shadow_params)))]:
        local=tensor_receipts(values); gathered=[None,None]; dist.all_gather_object(gathered,local)
        stages[stage]=assert_rank_receipts(gathered,stage=stage)
    Path(directory,'rank'+str(rank)+'.json').write_text(json.dumps(dict(result=result['loss'],stages=stages)))
    dist.destroy_process_group()


class DDPPreflightTests(unittest.TestCase):
    def test_gpu_binding_refuses_duplicates_and_unapproved_cards(self):
        self.assertEqual(validate_gpus('0,1'),(0,1))
        for value in ('0','0,0','0,4','-1,1','0,1,2'):
            with self.subTest(value=value), self.assertRaises(ValueError): validate_gpus(value)

    def test_complete_tensor_receipt_handles_bf16_none_and_finite_checks(self):
        values=[('a',torch.tensor([1.,2.],dtype=torch.bfloat16)),('b',None),
                ('scalar',torch.tensor(1.,dtype=torch.bfloat16)),('empty',torch.empty(0))]
        rows=tensor_receipts(values)
        self.assertEqual(rows[0]['dtype'],'torch.bfloat16'); self.assertFalse(rows[1]['present'])
        self.assertEqual(rows[2]['shape'],[]); self.assertTrue(rows[2]['nonzero'])
        self.assertEqual(rows[3]['shape'],[0]); self.assertFalse(rows[3]['nonzero'])
        self.assertEqual(tensor_receipts([('scalar',torch.tensor(1.))])[0]['shape'],[])
        with self.assertRaises(ValueError): tensor_receipts([('bad',torch.tensor([float('nan')]))])

    def test_rank_agreement_refuses_any_value_or_unused_mask_difference(self):
        a=tensor_receipts([('a',torch.tensor([1.])),('unused',None)])
        self.assertEqual(assert_rank_receipts([a,a],stage='test')['tensors'],2)
        for b in (tensor_receipts([('a',torch.tensor([2.])),('unused',None)]),
                  tensor_receipts([('a',torch.tensor([1.])),('unused',torch.zeros(1))])):
            with self.assertRaisesRegex(ValueError,'synchronization failed'):
                assert_rank_receipts([a,b],stage='test')

    def test_actual_two_rank_joint_replay_synchronizes_gradients_parameters_and_ema(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(tiny_ddp_worker,args=(directory,),nprocs=2,join=True)
            reports=[json.loads(Path(directory,'rank'+str(rank)+'.json').read_text()) for rank in range(2)]
            self.assertEqual(reports[0]['stages'],reports[1]['stages'])
            self.assertGreater(reports[0]['stages']['gradients']['present'],100)


if __name__ == '__main__':
    unittest.main()
