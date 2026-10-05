"""Pair-HMM full-precision regression, including exhaustive tiny-path oracle."""
import importlib.util
import math
import os
from pathlib import Path
import sys
import unittest

import torch

if os.environ.get('TSBPP_REVIEW_ALIGNMENT_SOURCE'):
    spec=importlib.util.spec_from_file_location('review_alignment_functions',
        Path(os.environ['TSBPP_REVIEW_ALIGNMENT_SOURCE']).resolve())
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    SoftMonotoneAligner=module.SoftMonotoneAligner
else:
    from tsbpp.progress_alignment import SoftMonotoneAligner


class AlignmentPrecisionReviewTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_autocast_preserves_fp32_outputs_and_reference_values(self):
        left,right=torch.randn(5,8),torch.randn(6,8)
        align=SoftMonotoneAligner()
        reference=align(left,right)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            actual=align(left,right)
        for field in ['pair_scores','match_posterior','left_drop_posterior',
                      'right_drop_posterior','log_partition',
                      'left_transition_posterior','right_transition_posterior']:
            self.assertEqual(getattr(actual,field).dtype,torch.float32)
            torch.testing.assert_close(getattr(actual,field),getattr(reference,field),rtol=0,atol=0)

    def test_probability_conservation_in_autocast(self):
        with torch.autocast('cpu',dtype=torch.bfloat16):
            result=SoftMonotoneAligner()(torch.randn(5,8),torch.randn(6,8))
        torch.testing.assert_close(result.left_match_mass+result.left_drop_posterior,
                                   torch.ones(5),atol=2e-6,rtol=0)
        torch.testing.assert_close(result.right_match_mass+result.right_drop_posterior,
                                   torch.ones(6),atol=2e-6,rtol=0)

    def test_gradients_match_fp32_reference(self):
        left=torch.randn(3,5,requires_grad=True);right=torch.randn(4,5,requires_grad=True)
        lx=left.detach().clone().requires_grad_();rx=right.detach().clone().requires_grad_()
        align=SoftMonotoneAligner()
        ref=align(left,right)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            value=align(lx,rx)
        (ref.log_partition+ref.match_posterior.square().sum()).backward()
        (value.log_partition+value.match_posterior.square().sum()).backward()
        torch.testing.assert_close(left.grad,lx.grad,rtol=0,atol=0)
        torch.testing.assert_close(right.grad,rx.grad,rtol=0,atol=0)
        self.assertGreater(lx.grad.norm().item(),0.)

    def test_single_item_lattice_is_unchanged(self):
        a=torch.tensor([[1.,0.]]);b=torch.tensor([[0.,1.]])
        result=SoftMonotoneAligner()(a,b)
        # dual-softmax log score is zero for a one-by-one pair matrix.
        expected=math.log(1+2*math.exp(-2))
        self.assertAlmostEqual(result.log_partition.item(),expected,places=6)
        self.assertEqual(result.left_transition_posterior.shape,(0,1,1))
        self.assertEqual(result.right_transition_posterior.shape,(0,1,1))

    def test_tiny_lattice_matches_exhaustive_match_drop_and_joint_oracle(self):
        align=SoftMonotoneAligner()
        result=align(torch.randn(2,4),torch.randn(3,4))
        scores=result.pair_scores.detach().double()
        n,m=scores.shape;paths=[]
        def visit(i,j,logw,matches,ld,rd):
            if i==n and j==m:
                paths.append((logw,matches,ld,rd));return
            if i<n:visit(i+1,j,logw-1,matches,ld+(i,),rd)
            if j<m:visit(i,j+1,logw-1,matches,ld,rd+(j,))
            if i<n and j<m:visit(i+1,j+1,logw+scores[i,j].item(),matches+((i,j),),ld,rd)
        visit(0,0,0.,(),(),())
        logs=torch.tensor([p[0] for p in paths],dtype=torch.float64)
        weights=logs.softmax(0)
        matched=torch.zeros(n,m,dtype=torch.float64)
        ldrop=torch.zeros(n,dtype=torch.float64);rdrop=torch.zeros(m,dtype=torch.float64)
        ljoint=torch.zeros(n-1,m,m,dtype=torch.float64)
        rjoint=torch.zeros(m-1,n,n,dtype=torch.float64)
        for w,(_,pairs,ld,rd) in zip(weights,paths):
            for i,j in pairs:matched[i,j]+=w
            for i in ld:ldrop[i]+=w
            for j in rd:rdrop[j]+=w
            mapping=dict(pairs);reverse={j:i for i,j in pairs}
            for i in range(n-1):
                if i in mapping and i+1 in mapping:
                    ljoint[i,mapping[i],mapping[i+1]]+=w
            for j in range(m-1):
                if j in reverse and j+1 in reverse:
                    rjoint[j,reverse[j],reverse[j+1]]+=w
        for actual,expected in [(result.match_posterior,matched),
            (result.left_drop_posterior,ldrop),(result.right_drop_posterior,rdrop),
            (result.left_transition_posterior,ljoint),(result.right_transition_posterior,rjoint)]:
            torch.testing.assert_close(actual.double(),expected,atol=2e-6,rtol=1e-6)
        torch.testing.assert_close(result.log_partition.double(),logs.logsumexp(0),atol=2e-6,rtol=1e-6)

if __name__=='__main__':
    unittest.main()
