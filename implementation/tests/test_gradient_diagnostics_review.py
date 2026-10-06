"""Gradient reports remain equivalent; no check is weakened or skipped."""
import copy
import unittest
import torch
from torch import nn
from tsbpp.gradient_diagnostics import gradient_coverage,effect_gradient_diagnostics


def legacy_coverage(policy):
    result={}
    for name,p in policy.named_parameters():
        key='.'.join(name.split('.')[:2]) if name.startswith('obs_encoder.') else name.split('.')[0]
        row=result.setdefault(key,dict(trainable=0,finite=True,nonzero=0))
        row['trainable']+=int(p.requires_grad)
        if p.grad is not None:
            row['finite'] &= bool(torch.isfinite(p.grad).all())
            row['nonzero']+=int(bool(p.grad.any()))
    return result


def legacy_effect(policy,detailed=False):
    summary,details={},{}
    for prefix in ('obs_encoder.verifier.','obs_encoder.evidence_encoder.'):
        rows=[];trainable=nonzero=0;squared=maximum=0.;finite=True
        for name,p in policy.named_parameters():
            if not name.startswith(prefix) or not p.requires_grad:continue
            trainable+=1;g=p.grad;norm=0.;present=g is not None
            if present:
                finite &= bool(torch.isfinite(g).all())
                if torch.isfinite(g).all():
                    v=g.detach().float();norm=float(v.norm());squared+=norm*norm
                    maximum=max(maximum,float(v.abs().max()));nonzero+=int(norm>0)
            if detailed:rows.append(dict(name=name,grad_present=present,grad_l2=norm))
        summary[prefix[:-1]]=dict(trainable=trainable,nonzero=nonzero,finite=finite,
            grad_l2=squared**.5,grad_abs_max=maximum)
        if detailed:details[prefix[:-1]]=rows
    return dict(summary=summary,parameters=details if detailed else None)


class GradDiagnosticsTests(unittest.TestCase):
    def model(self,dtype=torch.float32,device='cpu'):
        m=nn.Module();m.obs_encoder=nn.Module()
        m.obs_encoder.verifier=nn.Sequential(nn.Linear(4,8),nn.Linear(8,1))
        m.obs_encoder.evidence_encoder=nn.Linear(4,4);m.actor=nn.Linear(4,3)
        return m.to(device=device,dtype=dtype)
    def compare(self,m):
        original=[None if p.grad is None else p.grad.clone() for p in m.parameters()]
        self.assertEqual(legacy_coverage(m),gradient_coverage(m))
        for detailed in (False,True):
            self.assertEqual(legacy_effect(m,detailed),effect_gradient_diagnostics(m,detailed=detailed))
        for p,g in zip(m.parameters(),original):
            if g is None:self.assertIsNone(p.grad)
            else:torch.testing.assert_close(p.grad,g,atol=0,rtol=0,equal_nan=True)
    def test_no_grads(self):self.compare(self.model())
    def test_mixed_grads(self):
        m=self.model()
        for i,p in enumerate(m.parameters()):
            if i%3==0:p.grad=torch.randn_like(p)
            elif i%3==1:p.grad=torch.zeros_like(p)
        self.compare(m)
    def test_nan_inf_not_hidden(self):
        m=self.model()
        for p in m.parameters():p.grad=torch.ones_like(p)
        ps=list(m.parameters());ps[0].grad.flatten()[0]=float('nan');ps[2].grad.flatten()[0]=float('inf')
        self.compare(m)
        self.assertFalse(gradient_coverage(m)['obs_encoder.verifier']['finite'])
    def test_frozen_parameters(self):
        m=self.model()
        for p in m.parameters():p.grad=torch.randn_like(p)
        list(m.parameters())[0].requires_grad_(False)
        self.compare(m)
    def test_bf16_statistics(self):
        m=self.model(torch.bfloat16)
        for p in m.parameters():p.grad=torch.randn_like(p)
        self.compare(m)
    @unittest.skipUnless(torch.cuda.is_available(),'requires actual CUDA')
    def test_actual_cuda(self):
        m=self.model(device='cuda')
        for p in m.parameters():p.grad=torch.randn_like(p)
        self.compare(m)

if __name__=='__main__':unittest.main()
