"""Two actual CPU/Gloo ranks, synthetic policy, unchanged rank-mean reducer.

Does not certify the full BPP model, NCCL, or CUDA throughput. Source-excerpt
mode inherits TSBPP_PERF_LOGICAL_EXCERPT from test_logical_fast_path_review.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_logical_fast_path_review import ToyPolicy,execute


def worker(rank,world,rendezvous,output):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',rank=rank,world_size=world,init_method=Path(rendezvous).as_uri())
    try:
        torch.manual_seed(911)
        a=ToyPolicy(zero_match=(rank==1));b=copy.deepcopy(a)
        da=torch.nn.parallel.DistributedDataParallel(a,find_unused_parameters=True)
        db=torch.nn.parallel.DistributedDataParallel(b,find_unused_parameters=True)
        oa=torch.optim.AdamW(a.parameters(),lr=2e-4);ob=torch.optim.AdamW(b.parameters(),lr=2e-4)
        records=[]
        for step in range(2):
            ra,_=execute(a,model=da,fast=False,seed=37+17*rank+3*step)
            ga=[None if p.grad is None else p.grad.clone() for p in a.parameters()]
            rb,_=execute(b,model=db,fast=True,seed=37+17*rank+3*step)
            max_abs=0.
            for p,g in zip(b.parameters(),ga):
                assert (p.grad is None)==(g is None)
                if g is not None:
                    torch.testing.assert_close(p.grad,g,atol=3e-6,rtol=3e-6)
                    max_abs=max(max_abs,float((p.grad-g).abs().max()))
            torch.nn.utils.clip_grad_norm_(a.parameters(),.3)
            torch.nn.utils.clip_grad_norm_(b.parameters(),.3)
            oa.step();ob.step()
            for p,q in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(p,q,atol=3e-6,rtol=3e-6)
            records.append(dict(step=step+1,max_gradient_abs_difference=max_abs,
                fast_backward_mode=rb['backward_execution'],old_dynamic_calls=ra['dynamic_gradient_calls'],
                fast_dynamic_calls=rb['dynamic_gradient_calls']))
        Path(output,f'rank{rank}.json').write_text(json.dumps(records,indent=2)+'\n')
    finally:dist.destroy_process_group()


class DDPFastPathTests(unittest.TestCase):
    def test_two_rank_two_updates_with_missing_local_effect_support(self):
        with tempfile.TemporaryDirectory() as d:
            mp.spawn(worker,args=(2,str(Path(d,'rendezvous')),d),nprocs=2,join=True)
            rows=[json.loads(Path(d,f'rank{rank}.json').read_text()) for rank in range(2)]
            for r in rows:
                self.assertEqual(len(r),2)
                self.assertTrue(all(x['fast_dynamic_calls']==0 for x in r))
            print('GLOO_RECEIPT='+json.dumps(rows))

if __name__=='__main__':unittest.main()
