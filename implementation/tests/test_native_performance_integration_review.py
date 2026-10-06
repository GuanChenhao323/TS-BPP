"""Native triplet acceptance against independent standard joint backward.

Run only in the project's established BPP environment. This file is supplied,
not claimed to have run in a CPU-only workspace without BPP dependencies.
"""
from contextlib import nullcontext
from dataclasses import fields,is_dataclass,replace
import copy
import unittest
from unittest.mock import patch
import torch
from tsbpp.logical_batch_gradients import backward_joint_logical_batch
from test_structured_training import make_joint
from test_triplet_source_binding import triplet_batch


def to_device(x,device):
    if isinstance(x,torch.Tensor):return x.to(device)
    if is_dataclass(x):return replace(x,**{f.name:to_device(getattr(x,f.name),device) for f in fields(x)})
    if isinstance(x,dict):return {k:to_device(v,device) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return type(x)(to_device(v,device) for v in x)
    return x

class NativePerformanceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def compare(self,device='cpu',amp=False):
        torch.manual_seed(157)
        meta,a=make_joint(supervision_mode='weak_progress')
        a.unroll_steps=1;a.obs_encoder.locator_source='native_current'
        a.to(device);b=copy.deepcopy(a)
        reports=[];grads=[]
        context=(lambda:torch.autocast(device,dtype=torch.bfloat16)) if amp else nullcontext
        for policy,fast in ((a,False),(b,True)):
            torch.manual_seed(271)
            original=policy.encode_training_prompt
            # Existing fixture constructs CPU input tensors; do not cast model
            # outputs or detach the shared encoding graphs.
            with context(),patch.object(policy,'encode_training_prompt',
                    side_effect=lambda x:original(to_device(x,device))):
                batch=triplet_batch(meta,policy)
            batch=to_device(batch,device)
            with patch.object(policy.progress_aligner,'forward',wraps=policy.progress_aligner.forward) as calls:
                if fast:
                    report=backward_joint_logical_batch(policy,policy,batch,
                        microbatch_size=2,autocast=context,single_microbatch_fast_path=True)
                else:
                    captured=[]
                    with context(),policy.capture_training_objective(captured.append):
                        policy(batch)
                    self.assertEqual(len(captured),1)
                    objective=captured[0]
                    loss=sum(value*(objective.weights[key] if objective.denominators[key]>0 else 0.)
                             for key,value in objective.components.items())
                    loss.backward()
                    report=dict(denominators=objective.denominators)
            self.assertEqual(calls.call_count,3)
            reports.append(report)
            grads.append({n:None if p.grad is None else p.grad.detach().float().clone()
                          for n,p in policy.named_parameters()})
        self.assertEqual(reports[0]['denominators'],reports[1]['denominators'])
        tol=.02 if amp else 1e-4
        for n,g in grads[0].items():
            h=grads[1][n]
            self.assertEqual(g is None,h is None,n)
            if g is not None:
                self.assertTrue(torch.isfinite(g).all(),n)
                self.assertTrue(torch.isfinite(h).all(),n)
                torch.testing.assert_close(g,h,atol=tol,rtol=tol,msg=n)
        self.assertEqual(reports[1]['dynamic_gradient_calls'],0)
        self.assertEqual(reports[1]['gradient_injection_backward_calls'],0)
        for policy in (a,b):
            torch.nn.utils.clip_grad_norm_(policy.parameters(),.3)
            torch.optim.AdamW(policy.parameters(),lr=2e-4).step()
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p,q,atol=(3e-4 if amp else 1e-5),rtol=tol)
    def test_native_cpu_full_triplet(self):self.compare()
    @unittest.skipUnless(torch.cuda.is_available(),'requires actual CUDA')
    def test_native_cuda_bf16_full_triplet(self):self.compare('cuda',True)

if __name__=='__main__':unittest.main()
