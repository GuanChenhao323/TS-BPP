"""Actual triplet routing against frozen-source routing with synthetic pair losses.

The fake objectives exercise live alignment, detached targets, and all three
source embeddings. Kernel posterior/formula equivalence is tested separately.
"""
import ast
from pathlib import Path
import os
import subprocess
import types
import unittest
import torch
from tsbpp.crpa_execution import exact_alignment_posteriors

BASE='c80a695b56f442ea430044f89ce2856e3defe6ad'

def extract(source):
    tree=ast.parse(source)
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_progress_triplet_objective')
    module=ast.Module(body=[node],type_ignores=[]);ast.fix_missing_locations(module)
    ns={'cycle_consistency_loss':cycle}
    exec(compile(module,'<exact triplet source>','exec'),ns)
    return ns[node.name]

def cycle(ab,bc,ac):
    # Test-only differentiable consumer: all three match tensors receive a
    # cycle contribution, independent of the pair consumers sharing the graph.
    return (ab[0] @ bc[0] - ac[0].detach()).square().mean() + ac[0].square().mean()

def sources():
    if os.environ.get('TSBPP_PERF_TRIPLET_ORIGINAL'):
        return (Path(os.environ['TSBPP_PERF_TRIPLET_ORIGINAL']).read_text(),
                Path(os.environ['TSBPP_PERF_TRIPLET_PATCHED']).read_text())
    root=Path(__file__).resolve().parents[2]
    relative='implementation/tsbpp/structured_training.py'
    old=subprocess.check_output(['git','-C',str(root),'show',f'{BASE}:{relative}'],text=True)
    return old,(root/relative).read_text()

class Fixture:
    def __init__(self):
        self.calls=0;self.progress_alignment_config=types.SimpleNamespace(cycle_weight=.7)
    def progress_aligner(self,a,b):
        self.calls+=1
        return exact_alignment_posteriors(a @ b.T,a.new_tensor(-1.))
    def _progress_pair_objective(self,a,b,*,alignment=None):
        a,b=a.diagnostics['progress_embeddings'][0],b.diagnostics['progress_embeddings'][0]
        alignment=self.progress_aligner(a,b) if alignment is None else alignment
        live=alignment[0]; detached=live.detach()
        return dict(progress=live.square().mean()+.01*(a.square().mean()+b.square().mean()),
                    requirement_consistency=(detached*(a @ b.T)).mean(),
                    boundary=alignment[4].detach().sum()*.01+a.sigmoid().mean()),dict(
                        progress=1.,requirement_consistency=2.,boundary=3.)

class TripletReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def run_case(self,sizes):
        old,new=sources();fo,fn=extract(old),extract(new)
        torch.manual_seed(9)
        za=[torch.randn(1,n,5,requires_grad=True) for n in sizes]
        zb=[z.detach().clone().requires_grad_() for z in za]
        wrap=lambda z:types.SimpleNamespace(diagnostics={'progress_embeddings':z})
        a,b=Fixture(),Fixture()
        lo,ro=fo(a,*map(wrap,za));ln,rn=fn(b,*map(wrap,zb))
        self.assertEqual(a.calls,6);self.assertEqual(b.calls,3)
        self.assertEqual(ro,rn)
        for key in lo:torch.testing.assert_close(lo[key],ln[key],atol=0,rtol=0)
        sum(lo.values()).backward();sum(ln.values()).backward()
        for x,y in zip(za,zb):
            self.assertIsNotNone(x.grad);self.assertIsNotNone(y.grad)
            torch.testing.assert_close(x.grad,y.grad,atol=3e-6,rtol=3e-6)
    def test_regular_triple(self):self.run_case([3,4,5])
    def test_singleton_prompt(self):self.run_case([1,3,2])

if __name__=='__main__':unittest.main()
