"""Exact CRPA execution: enumerated paths, old scalar code, gradients, pooling.

No simulator or learned-effect claims. Normal mode imports the actual package.
TSBPP_PERF_POOL_EXCERPT selects an explicitly reported local source-excerpt mode.
"""
from contextlib import nullcontext
import copy
import importlib.util
import os
from pathlib import Path
import unittest
import torch
from tsbpp.crpa_execution import exact_alignment_posteriors, pack_progress_chunks

if os.environ.get('TSBPP_PERF_POOL_EXCERPT'):
    spec=importlib.util.spec_from_file_location('pool_original',os.environ['TSBPP_PERF_POOL_EXCERPT'])
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    ProgressStateEncoder=mod.ProgressStateEncoder
else:
    from tsbpp.progress_alignment import ProgressStateEncoder


def scalar_reference(scores, drop):
    """Original c80a695 lattice/joint formulas, deliberately slow test oracle."""
    n,m=scores.shape
    alpha=[[None]*(m+1) for _ in range(n+1)];alpha[0][0]=scores.new_zeros(())
    for i in range(1,n+1):alpha[i][0]=alpha[i-1][0]+drop
    for j in range(1,m+1):alpha[0][j]=alpha[0][j-1]+drop
    for i in range(1,n+1):
        for j in range(1,m+1):
            alpha[i][j]=torch.logsumexp(torch.stack((alpha[i-1][j]+drop,
                alpha[i][j-1]+drop,alpha[i-1][j-1]+scores[i-1,j-1])),0)
    z=alpha[n][m]
    beta=[[None]*(m+1) for _ in range(n+1)];beta[n][m]=scores.new_zeros(())
    for i in range(n-1,-1,-1):beta[i][m]=beta[i+1][m]+drop
    for j in range(m-1,-1,-1):beta[n][j]=beta[n][j+1]+drop
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):
            beta[i][j]=torch.logsumexp(torch.stack((drop+beta[i+1][j],
                drop+beta[i][j+1],scores[i,j]+beta[i+1][j+1])),0)
    match=torch.stack([torch.stack([(alpha[i][j]+scores[i,j]+beta[i+1][j+1]-z).exp()
                    for j in range(m)]) for i in range(n)])
    dl=torch.stack([torch.stack([(alpha[i][j]+drop+beta[i+1][j]-z).exp()
                    for j in range(m+1)]).sum() for i in range(n)])
    dr=torch.stack([torch.stack([(alpha[i][j]+drop+beta[i][j+1]-z).exp()
                    for i in range(n+1)]).sum() for j in range(m)])
    lj=scores.new_zeros(max(n-1,0),m,m)
    for i in range(n-1):
        for j in range(m-1):
            for k in range(j+1,m):
                lj[i,j,k]=(alpha[i][j]+scores[i,j]+(k-j-1)*drop+scores[i+1,k]
                             +beta[i+2][k+1]-z).exp()
    rj=scores.new_zeros(max(m-1,0),n,n)
    for j in range(m-1):
        for i in range(n-1):
            for k in range(i+1,n):
                rj[j,i,k]=(alpha[i][j]+scores[i,j]+(k-i-1)*drop+scores[k,j+1]
                             +beta[k+1][j+2]-z).exp()
    return match,dl,dr,z,lj,rj


def enumerate_reference(scores,drop):
    """Independent enumeration of ALL paths for tiny lattices."""
    n,m=scores.shape; paths=[]
    def visit(i,j,logw,matches,dl,dr):
        if (i,j)==(n,m):
            paths.append((logw,matches,dl,dr));return
        if i<n:visit(i+1,j,logw+drop,matches,dl+[i],dr)
        if j<m:visit(i,j+1,logw+drop,matches,dl,dr+[j])
        if i<n and j<m:visit(i+1,j+1,logw+scores[i,j],matches+[(i,j)],dl,dr)
    visit(0,0,scores.new_zeros(()),[],[],[])
    z=torch.logsumexp(torch.stack([p[0] for p in paths]),0)
    shape=((n,m),(n,),(m,),(max(n-1,0),m,m),(max(m-1,0),n,n))
    accum=[scores.new_zeros(s) for s in shape]
    for logw,ms,ds,rs in paths:
        indicators=[scores.new_zeros(s) for s in shape]
        for i,j in ms:indicators[0][i,j]=1
        for i in ds:indicators[1][i]=1
        for j in rs:indicators[2][j]=1
        for i,j in ms:
            for k,l in ms:
                if k==i+1:indicators[3][i,j,l]=1
                if l==j+1:indicators[4][j,i,k]=1
        accum=[a+(logw-z).exp()*indicator for a,indicator in zip(accum,indicators)]
    return (*accum[:3],z,*accum[3:])


def weighted(outputs):
    # Nonconstant weights exercise every posterior's gradient, not just mass=1.
    return sum((value * torch.linspace(.2,1.1,value.numel(),device=value.device,
                dtype=value.dtype).reshape(value.shape)).sum() for value in outputs)


class ExactCRPAExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def compare(self,n,m,dtype=torch.float64,device='cpu'):
        torch.manual_seed(n*17+m)
        a=(torch.randn(n,m,dtype=dtype,device=device)-2).requires_grad_()
        d=torch.tensor(-.9,dtype=dtype,device=device,requires_grad=True)
        b=a.detach().clone().requires_grad_();e=d.detach().clone().requires_grad_()
        old=scalar_reference(a,d);new=exact_alignment_posteriors(b,e)
        tol=3e-5 if dtype==torch.float32 else 2e-12
        for u,v in zip(old,new):torch.testing.assert_close(u,v,atol=tol,rtol=tol)
        go=torch.autograd.grad(weighted(old),(a,d));gn=torch.autograd.grad(weighted(new),(b,e))
        for u,v in zip(go,gn):torch.testing.assert_close(u,v,atol=tol,rtol=tol)
        torch.testing.assert_close(new[0].sum(-1)+new[1],torch.ones(n,device=device,dtype=dtype),atol=tol,rtol=tol)
        torch.testing.assert_close(new[0].sum(0)+new[2],torch.ones(m,device=device,dtype=dtype),atol=tol,rtol=tol)

    def test_singleton(self):self.compare(1,1)
    def test_single_axis(self):
        self.compare(1,5);self.compare(4,1)
    def test_rectangular(self):self.compare(4,7)
    def test_block_boundary(self):self.compare(19,4)
    def test_fp32(self):self.compare(6,8,torch.float32)

    def test_enumerates_all_paths(self):
        torch.manual_seed(7)
        for n,m in ((1,1),(2,3),(3,2)):
            x=torch.randn(n,m,dtype=torch.float64,requires_grad=True)
            drop=torch.tensor(-1.,dtype=torch.float64,requires_grad=True)
            a=enumerate_reference(x,drop);b=exact_alignment_posteriors(x,drop)
            for u,v in zip(a,b):torch.testing.assert_close(u,v,atol=2e-12,rtol=2e-12)
            ga=torch.autograd.grad(weighted(a),(x,drop),retain_graph=True)
            gb=torch.autograd.grad(weighted(b),(x,drop))
            for u,v in zip(ga,gb):torch.testing.assert_close(u,v,atol=2e-12,rtol=2e-12)

    def test_gradcheck(self):
        x=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
        d=torch.tensor(-1.,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(exact_alignment_posteriors,(x,d),eps=1e-6,atol=1e-5))

    def test_joint_order_zeros(self):
        out=exact_alignment_posteriors(torch.randn(4,5),torch.tensor(-1.))
        self.assertEqual(torch.count_nonzero(out[4].tril()),0)
        self.assertEqual(torch.count_nonzero(out[5].tril()),0)

    def test_invalid_shape_rejected(self):
        with self.assertRaises(ValueError):exact_alignment_posteriors(torch.zeros(0,3),torch.tensor(-1.))

    def pooling(self,lengths,context=nullcontext):
        torch.manual_seed(6)
        a=ProgressStateEncoder(dim=16,progress_dim=8,heads=4);b=copy.deepcopy(a)
        x=[torch.randn(n,16,requires_grad=True) for n in lengths]
        y=[v.detach().clone().requires_grad_() for v in x]
        with context():
            old=torch.stack([a._pool(v[None])[0] for v in x])
            data,mask=pack_progress_chunks(y,16)
            new=b._pool(data,padding_mask=mask)
        tol=.007 if context is not nullcontext else 3e-6
        torch.testing.assert_close(old,new,atol=tol,rtol=tol)
        w=torch.randn_like(old);(old*w).sum().backward();(new*w).sum().backward()
        for p,q in zip(list(a.parameters())+x,list(b.parameters())+y):
            self.assertEqual(p.grad is None,q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=tol,rtol=tol)

    def test_pool_equal_length(self):self.pooling([5,5,5,5])
    def test_pool_variable_length(self):self.pooling([1,3,5,2])
    def test_pool_cpu_bf16(self):self.pooling([5,5,5],lambda:torch.autocast('cpu',dtype=torch.bfloat16))
    def test_pack_rejects_empty(self):
        with self.assertRaises(ValueError):pack_progress_chunks([],16)
        with self.assertRaises(ValueError):pack_progress_chunks([torch.zeros(0,16)],16)
    def test_nonfinite_pool_rejected(self):
        a=ProgressStateEncoder(dim=16,progress_dim=8,heads=4)
        x,m=pack_progress_chunks([torch.full((2,16),float('nan'))],16)
        with self.assertRaises(ValueError):a._pool(x,padding_mask=m)
    def test_batched_content_target_equal_and_ragged(self):
        import torch.nn.functional as F
        for lengths in ([5,5,5],[1,3,5]):
            chunks=[torch.randn(n,16,requires_grad=True) for n in lengths]
            old=torch.stack([F.normalize(F.layer_norm(x,(16,)).mean(0),dim=-1,eps=1e-8)
                             for x in chunks]).detach()
            tokens,padding=pack_progress_chunks(chunks,16)
            values=F.layer_norm(tokens,(16,))
            summary=(values.mean(1) if padding is None else
                     values.masked_fill(padding[...,None],0).sum(1)/(~padding).sum(1,keepdim=True))
            new=F.normalize(summary,dim=-1,eps=1e-8).detach()
            torch.testing.assert_close(old,new,atol=1e-7,rtol=1e-7)
            self.assertFalse(new.requires_grad)

    @unittest.skipUnless(torch.cuda.is_available(),'requires actual CUDA')
    def test_cuda_exact_kernel(self):self.compare(5,6,torch.float32,'cuda')

if __name__=='__main__':unittest.main()
