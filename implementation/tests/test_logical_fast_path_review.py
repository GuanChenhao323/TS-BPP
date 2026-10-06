"""Synthetic gradients through the REAL logical-backward implementation.

Only BPP data/model adapters are replaced by explicit tiny fixtures. This checks
execution algebra, not LIBERO supervision quality or closed-loop success.
An explicit offline module path may be used when BPP dependencies are absent;
that mode is reported as source-excerpt testing, never full package integration.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
import copy
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

if os.environ.get('TSBPP_PERF_LOGICAL_EXCERPT'):
    path = Path(os.environ['TSBPP_PERF_LOGICAL_EXCERPT'])
    spec = importlib.util.spec_from_file_location('logical_review_excerpt', path)
    logical = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(logical)
else:
    import tsbpp.logical_batch_gradients as logical


@dataclass
class FixtureStep:
    marker: int = 0


class ToyPolicy(nn.Module):
    def __init__(self, mode='weak_progress', zero_match=False, zero_inv=False, dtype=torch.float32, zero_locator=False):
        super().__init__()
        self.shared = nn.Linear(5, 7).to(dtype)
        self.actor = nn.Linear(14, 3).to(dtype)
        self.locator = nn.Linear(14, 2).to(dtype)
        self.verifier = nn.Linear(14, 1).to(dtype)
        self.unused = nn.Parameter(torch.randn(4, dtype=dtype))
        self.loss_weights = SimpleNamespace(selection=.003, boundary=.1, progress=.25,
            requirement_consistency=.07, locator=.1, match=.1, invariance=.05)
        self.supervision_mode = mode
        self.zero_match, self.zero_inv = zero_match, zero_inv
        self.zero_locator = zero_locator
        self.receiver = None
        self.report = None

    @contextmanager
    def capture_training_objective(self, receiver):
        old = self.receiver
        self.receiver = receiver
        try:
            yield
        finally:
            self.receiver = old

    def forward(self, batch):
        e = batch['encoding']
        q = batch['current_features']
        context = e['main'].mean(0, keepdim=True).expand(len(q), -1)
        alternate = e['alternate'].mean(0, keepdim=True).expand(len(q), -1)
        h = torch.cat((q, context), -1)
        h2 = torch.cat((q, alternate), -1)
        a, b = self.actor(h), self.actor(h2)
        lw, mw, iw = batch['loc_weights'], batch['match_weights'], batch['inv_weights']
        if self.zero_locator:
            lw = lw * 0
        if self.zero_match:
            mw = mw * 0
        if self.zero_inv:
            iw = iw * 0
        # Learned denominators are detached, just as in the approved W target.
        if self.supervision_mode == 'weak_progress':
            lw = lw * (.2 + q[:, 0].detach().float().sigmoid())
            mw = mw * (.2 + q[:, 1].detach().float().sigmoid())
        den = dict(action=float(len(q)), selection=1., boundary=2., progress=1.,
                   requirement_consistency=3., locator=float(lw.sum()),
                   match=float(mw.sum()), invariance=float(iw.sum()))
        def weighted(per, w):
            return (per*w).sum() / w.sum().clamp_min(1e-8)
        components = dict(action=(a-batch['action']).square().mean(-1).mean(),
            selection=e['main'].square().mean(),
            boundary=e['main'].sigmoid().mean(),
            progress=(e['main']-e['alternate']).square().mean(),
            requirement_consistency=(e['alias'] * e['alternate']).mean(),
            locator=weighted(self.locator(h).square().mean(-1), lw),
            match=weighted(F.binary_cross_entropy_with_logits(
                self.verifier(h).float()[:, 0], batch['target'].float(), reduction='none'), mw),
            invariance=weighted((a-b).square().mean(-1), iw))
        weights = dict(action=1., **vars(self.loss_weights))
        self.receiver(SimpleNamespace(components=components, denominators=den, weights=weights))
        self.report = {'synthetic': True}
        return sum(components[k]*weights[k] for k in weights)

    def get_training_report(self):
        return self.report


def make_batch(policy, dtype=torch.float32, seed=37):
    torch.manual_seed(seed)
    a,b = policy.shared(torch.randn(3,5,dtype=dtype)), policy.shared(torch.randn(3,5,dtype=dtype))
    q = policy.shared(torch.randn(5,5,dtype=dtype))
    return dict(steps=[FixtureStep()], query_uids=tuple('q'+str(i) for i in range(5)),
        encoding=dict(main=a, alternate=b, alias=a), current_features=q,
        action=torch.randn(5,3,dtype=dtype), target=torch.tensor([0.,1.,0.,1.,1.]),
        loc_weights=torch.tensor([1.,0.,.3,1.,.2]),
        match_weights=torch.tensor([0.,1.,.7,1.,0.]),
        inv_weights=torch.tensor([.2,1.,0.,.8,1.]))


def encode(policy, batch, raw):
    assert not raw
    return batch['encoding'], None, None


def sliced(batch, rows, encoding, paired_encoding=None, third_encoding=None):
    result = {**batch, 'encoding': encoding,
              'query_uids': tuple(batch['query_uids'][i] for i in rows)}
    for key in ('current_features','action','target','loc_weights','match_weights','inv_weights'):
        result[key] = batch[key][rows]
    return result


def support(policy, batch, encoding):
    result = dict(action=float(len(batch['query_uids'])), selection=1., boundary=0.,
                  progress=0., requirement_consistency=0., locator=0., match=0.)
    if policy.supervision_mode != 'weak_progress':
        result.update(boundary=2.,progress=1.,requirement_consistency=3.,
            locator=0. if policy.zero_locator else float(batch['loc_weights'].sum()),
            match=0. if policy.zero_match else float(batch['match_weights'].sum()))
    return result


@contextmanager
def adapters():
    with patch.object(logical,'TrainingStep',FixtureStep,create=True), \
         patch.object(logical,'_encode_prompts',encode,create=True), \
         patch.object(logical,'_slice_batch',sliced,create=True), \
         patch.object(logical,'logical_support',support,create=True):
        yield


def execute(policy, *, fast, micro=5, dtype=torch.float32, autocast=nullcontext,
            scale=1., model=None, seed=37):
    policy.zero_grad(set_to_none=True)
    with autocast():
        batch = make_batch(policy,dtype,seed)
    calls=[]
    def backward(loss):
        calls.append(1)
        (loss*scale).backward()
    with adapters():
        report=logical.backward_joint_logical_batch(model or policy,policy,batch,
            microbatch_size=micro,autocast=autocast,backward=backward,
            single_microbatch_fast_path=fast)
    return report,len(calls)


class LogicalFastPathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def pair(self, **kwargs):
        torch.manual_seed(19)
        dtype=kwargs.pop('dtype',torch.float32)
        mode=kwargs.pop('mode','weak_progress')
        zero_match=kwargs.pop('zero_match',False)
        zero_inv=kwargs.pop('zero_inv',False)
        zero_locator=kwargs.pop('zero_locator',False)
        a=ToyPolicy(mode,zero_match,zero_inv,dtype,zero_locator=zero_locator)
        b=copy.deepcopy(a)
        ra,ca=execute(a,fast=False,dtype=dtype,**kwargs)
        rb,cb=execute(b,fast=True,dtype=dtype,**kwargs)
        self.assertEqual(ra['denominators'],rb['denominators'])
        self.assertAlmostEqual(ra['loss'],rb['loss'],places=6)
        self.assertEqual(ra['prompt_backward_calls'],1)
        self.assertEqual(rb['prompt_backward_calls'],1)
        for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(p.grad is None,q.grad is None,name)
            if p.grad is not None:
                tol=2e-2 if kwargs.get('autocast',nullcontext) is not nullcontext else 3e-6
                torch.testing.assert_close(p.grad,q.grad,atol=tol,rtol=tol,msg=name)
        self.assertEqual(rb['dynamic_gradient_calls'],0)
        self.assertEqual(rb['gradient_injection_backward_calls'],0)
        self.assertEqual(cb,1)
        oa=torch.optim.AdamW(a.parameters(),lr=2e-4)
        ob=torch.optim.AdamW(b.parameters(),lr=2e-4)
        torch.nn.utils.clip_grad_norm_(a.parameters(),.3)
        torch.nn.utils.clip_grad_norm_(b.parameters(),.3)
        oa.step();ob.step()
        for p,q in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(p,q,atol=3e-6,rtol=3e-6)
        return ra,rb,ca,cb

    def test_full_W_all_losses_and_update(self):
        ra,rb,ca,cb=self.pair()
        self.assertEqual(ra['dynamic_gradient_calls'],3)
        self.assertEqual(ra['gradient_injection_backward_calls'],3)
        self.assertEqual(ca,4)

    def test_legacy_mode_preserved(self):
        self.pair(mode='privileged_diagnostic')

    def test_zero_match_support(self):
        ra,rb,_,_=self.pair(zero_match=True)
        self.assertEqual(rb['denominators']['match'],0)
        self.assertEqual(rb['losses']['match'],0)

    def test_zero_all_dynamic_support(self):
        self.pair(zero_match=True,zero_inv=True,zero_locator=True)

    def test_scaled_backward_matches(self):
        self.pair(scale=64.)

    def test_fp64_matches(self):
        self.pair(dtype=torch.float64)

    def test_CPU_BF16_matches_with_stated_precision(self):
        self.pair(autocast=lambda:torch.autocast('cpu',dtype=torch.bfloat16))

    def test_multiple_microbatches_stay_on_general_path(self):
        torch.manual_seed(2)
        a=ToyPolicy(); b=copy.deepcopy(a)
        ra,_=execute(a,fast=False,micro=2)
        rb,_=execute(b,fast=True,micro=2)
        self.assertEqual(rb['backward_execution'],'general_dynamic_vjp')
        self.assertEqual(ra['loss'],rb['loss'])
        for p,q in zip(a.parameters(),b.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'requires actual CUDA')
    def test_CUDA_BF16_whole_logical_function(self):
        # The production function, with the same synthetic model adapters.
        torch.manual_seed(1)
        a=ToyPolicy().cuda();b=copy.deepcopy(a)
        original=globals()['make_batch']
        def cuda_batch(*args,**kwargs):
            def mv(x):
                if isinstance(x,torch.Tensor):return x.cuda()
                if isinstance(x,dict):return {k:mv(v) for k,v in x.items()}
                return x
            # Build inputs on CUDA without changing the registered shared module.
            with patch('torch.randn',side_effect=lambda *a,**k: saved_randn(*a,**{**k,'device':'cuda'})), \
                 patch('torch.tensor',side_effect=lambda *a,**k: saved_tensor(*a,**{**k,'device':'cuda'})):
                return mv(original(*args,**kwargs))
        saved_randn,saved_tensor=torch.randn,torch.tensor
        with patch.dict(globals(),make_batch=cuda_batch):
            ra,_=execute(a,fast=False,autocast=lambda:torch.autocast('cuda',dtype=torch.bfloat16))
            rb,_=execute(b,fast=True,autocast=lambda:torch.autocast('cuda',dtype=torch.bfloat16))
        self.assertEqual(ra['denominators'],rb['denominators'])
        for p,q in zip(a.parameters(),b.parameters()):
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=.02,rtol=.02)


if __name__=='__main__':unittest.main()
