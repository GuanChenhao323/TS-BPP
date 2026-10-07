"""REFSCALE source-module regressions with explicit synthetic observations.

Normal execution imports actual tsbpp modules and pinned BPP attention code.
The local audit runner supplies only the copied, hash-verified BPP decoder and
an explicit small native-observation double. No actual LIBERO data are used.
"""
import copy
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from tsbpp.history_features import NativeHistoryFeatures, HistoryFeatureViews
from tsbpp.training_reference import ObservedTrainingReference, validate_reference_support, training_reference_context
from tsbpp.evidence import PromptEffectVerifier
from tsbpp.refscale_diagnostics import (VerifierActivationCapture, boundary_readout_summary,
                                        effect_objective_summary)


class TinyNativeObservation(nn.Module):
    """Explicit test double, not a downloaded BPP backbone."""
    def __init__(self,dim=8):
        super().__init__(); self.rgb=nn.Linear(3,dim);self.prop=nn.Linear(2,dim);self.calls=0
    def forward(self,obs,*,rgb_keys,low_dim_keys):
        self.calls+=1
        v=self.rgb(obs['cam'].mean((-2,-1))); p=self.prop(obs['prop'])
        return torch.stack((v,p),dim=2),None


def history_fixture(device='cpu'):
    b,w=3,2
    obs={'cam':torch.randn(b,w,2,3,2,2,device=device), 'prop':torch.randn(b,w,2,2,device=device)}
    observed=torch.tensor([[1,1],[0,0],[1,0]],dtype=torch.bool,device=device)
    pair=observed[...,None].expand(-1,-1,2).clone()
    for value in obs.values():
        value.masked_fill_(~pair.reshape(*pair.shape,*([1]*(value.ndim-3))),float('nan'))
    actions=torch.randn(b,w,4,device=device)
    actions[~observed]=float('nan')
    return obs,dict(rgb_keys=('cam',),low_dim_keys=('prop',),pair_valid=pair,
        observation_offsets=torch.tensor([[-1.,0.],[0.,0.],[-.5,0.]],device=device),
        executed_actions=actions,action_valid=observed,
        action_offsets=torch.tensor([[-1.,0.],[0.,0.],[-.5,0.]],device=device))


class HistoryViewsTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(42);torch.set_num_threads(2)

    def test_native_view_matches_pre_decoration_same_call(self):
        encoder=TinyNativeObservation();h=NativeHistoryFeatures(4,8,2,hidden_dim=7)
        obs,kw=history_fixture(); seen=[]
        with patch.object(encoder,'forward',wraps=encoder.forward) as call:
            handle=encoder.register_forward_hook(lambda _m,_a,o:seen.append(o[0]))
            views=h.encode_views(encoder,obs,**kw);handle.remove()
        self.assertIsInstance(views,HistoryFeatureViews);self.assertEqual(call.call_count,1)
        observed=kw['pair_valid'][...,-1]
        torch.testing.assert_close(views.native_observations[observed],seen[0][:,0],rtol=0,atol=0)
        self.assertFalse(torch.allclose(views.tokens[:,:2][observed],seen[0][:,0]))
        self.assertTrue(torch.equal(views.native_valid,views.valid[:,:2]))
        self.assertTrue(torch.isfinite(views.tokens).all());self.assertTrue(torch.isfinite(views.native_observations).all())

    def test_execution_tuple_unchanged_rng_and_gradients(self):
        encoder=TinyNativeObservation();h=NativeHistoryFeatures(4,8,2,hidden_dim=7)
        e2=copy.deepcopy(encoder);h2=copy.deepcopy(h);obs,kw=history_fixture()
        rng=torch.get_rng_state().clone();actual=h(encoder,obs,**kw)
        after=torch.get_rng_state().clone();torch.set_rng_state(rng)
        views=h2.encode_views(e2,obs,**kw)
        for a,b in zip(actual,views.execution_view()):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertTrue(torch.equal(after,torch.get_rng_state()))
        actual[0].square().sum().backward();views.tokens.square().sum().backward()
        for a,b in zip(list(h.parameters())+list(encoder.parameters()),list(h2.parameters())+list(e2.parameters())):
            if a.grad is None:self.assertIsNone(b.grad)
            else:torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)

    def test_native_gradient_does_not_train_history_decorations(self):
        e=TinyNativeObservation();h=NativeHistoryFeatures(4,8,2,hidden_dim=7);obs,kw=history_fixture()
        views=h.encode_views(e,obs,**kw);views.native_observations.square().sum().backward()
        self.assertTrue(all(p.grad is None for p in h.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.any() for p in e.parameters()))

    def test_all_observations_missing_never_calls_encoder(self):
        e=TinyNativeObservation();h=NativeHistoryFeatures(4,8,2);obs,kw=history_fixture()
        kw['pair_valid'].zero_();kw['action_valid'].zero_()
        v=h.encode_views(e,obs,**kw)
        self.assertEqual(e.calls,0);self.assertFalse(v.valid.any());self.assertFalse(v.native_valid.any())
        self.assertEqual(float(v.native_observations.abs().sum()),0.)

    def test_sparse_rgb_mask_is_identical_for_both_views(self):
        e=TinyNativeObservation();h=NativeHistoryFeatures(4,8,2);obs,kw=history_fixture()
        kw['rgb_valid']=torch.tensor([[True,False],[False,False],[True,False]])
        v=h.encode_views(e,obs,**kw)
        self.assertTrue(torch.equal(v.native_valid,v.valid[:,:2]))
        self.assertEqual(float(v.native_observations[0,1,0].abs().sum()),0.)
        self.assertEqual(float(v.tokens[0,1,0].abs().sum()),0.)
        self.assertTrue(v.native_valid[0,1,1])


class ReferenceTests(unittest.TestCase):
    def make(self):
        tokens=torch.randn(3,2,8);valid=torch.tensor([[1,1],[0,0],[1,1]],dtype=torch.bool)
        ids=(SimpleNamespace(observation_index=1,observation_time=.05),None,
             SimpleNamespace(observation_index=3,observation_time=.15))
        ref=ObservedTrainingReference(ids,tokens,valid,native_tokens=tokens+2,native_valid=valid.clone())
        return ref,dict(observation_index=torch.tensor([4,4,4]),observation_time=torch.tensor([.2,.2,.2],dtype=torch.double))

    def test_distinct_views_same_source_rows_and_mask(self):
        ref,k=self.make();p=validate_reference_support(ref,**k,require_native=True)
        self.assertEqual(p.tolist(),[True,False,True]);r=ref.rows([2,0])
        self.assertEqual([x.observation_index for x in r.identities],[3,1])
        torch.testing.assert_close(r.native_tokens,ref.native_tokens[[2,0]])
        native,_=r.progress_view();self.assertIs(native,r.native_tokens)

    def test_legacy_view_requires_explicit_diagnostic_flag(self):
        ref,k=self.make()
        with self.assertRaisesRegex(ValueError,'diagnostic'):ref.progress_view(mode='legacy_history_diagnostic')
        v,_=ref.progress_view(mode='legacy_history_diagnostic',allow_legacy_diagnostic=True)
        self.assertIs(v,ref.tokens)

    def test_missing_native_never_falls_back(self):
        ref,k=self.make();ref=replace(ref,native_tokens=None,native_valid=None)
        validate_reference_support(ref,**k)
        with self.assertRaisesRegex(ValueError,'native'):validate_reference_support(ref,**k,require_native=True)
        with self.assertRaisesRegex(ValueError,'native'):ref.progress_view()

    def test_mismatched_native_mask_or_missing_half_is_rejected(self):
        ref,k=self.make()
        with self.assertRaises(ValueError):validate_reference_support(replace(ref,native_valid=~ref.valid),**k)
        with self.assertRaises(ValueError):validate_reference_support(replace(ref,native_tokens=None),**k)
        with self.assertRaises(ValueError):replace(ref,native_valid=None).rows([0])

    def test_source_presence_errors_are_not_masked_away(self):
        ref,k=self.make();valid=ref.valid.clone();valid[0]=False
        with self.assertRaisesRegex(ValueError,'identity/token'):validate_reference_support(
            replace(ref,valid=valid,native_valid=valid.clone()),**k)

    def test_supported_native_nan_rejected_padding_nan_allowed(self):
        ref,k=self.make();native=ref.native_tokens.clone();native[1]=float('nan')
        validate_reference_support(replace(ref,native_tokens=native),**k)
        native[0,0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'finite'):validate_reference_support(replace(ref,native_tokens=native),**k)

    def test_context_continues_using_enriched_view_and_strict_past(self):
        ref,k=self.make();x=ref.tokens.clone().requires_grad_();ref=replace(ref,tokens=x)
        ctx=SimpleNamespace() # use a genuine dataclass for replace()
        from dataclasses import make_dataclass
        C=make_dataclass('C',[(n,object) for n in ('history_tokens','history_offsets','history_valid','active_mask','reference_mask')])
        context=C(torch.zeros(3,1,2,8),torch.zeros(3,1,dtype=torch.double),
                  torch.ones(3,1,2,dtype=torch.bool),torch.ones(3,dtype=torch.bool),torch.zeros(3,1,dtype=torch.bool))
        step=SimpleNamespace(comparison_reference=ref,query_valid=torch.ones(3,dtype=torch.bool),**k)
        out,_,present=training_reference_context(step,context)
        torch.testing.assert_close(out.history_tokens[present,-1],x[present])
        out.history_tokens.sum().backward();self.assertTrue(x.grad[present].any())
        step.observation_time=torch.tensor([.04,.2,.2])
        with self.assertRaisesRegex(ValueError,'strictly past'):training_reference_context(step,context)

    def test_zero_width_support_placeholder_not_fabricated(self):
        ref,k=self.make();r=replace(ref,tokens=ref.tokens[...,:0],native_tokens=ref.native_tokens[...,:0])
        validate_reference_support(r,**k,require_native=True)
        self.assertEqual(r.native_tokens.shape[-1],0)


class VerifierScaleTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(92);torch.set_num_threads(2)
    def inputs(self,device='cpu',dtype=torch.float32):
        g=torch.randn(3,2,2,8,device=device,dtype=dtype,requires_grad=True)
        e=torch.randn(3,3,8,device=device,dtype=dtype,requires_grad=True)
        tv=torch.tensor([[1,1],[1,0],[0,0]],dtype=torch.bool,device=device)
        ev=torch.tensor([[1,1,0],[0,0,0],[1,0,0]],dtype=torch.bool,device=device)
        return g,e,tv,ev

    def test_only_new_affine_parameters_and_common_rng_identical(self):
        rng=torch.get_rng_state();old=PromptEffectVerifier(8,2,2,7,interface_normalization='none')
        end=torch.get_rng_state();torch.set_rng_state(rng)
        new=PromptEffectVerifier(8,2,2,7,interface_normalization='layer_norm')
        self.assertTrue(torch.equal(end,torch.get_rng_state()))
        for key,val in old.state_dict().items():torch.testing.assert_close(val,new.state_dict()[key],rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters()),4*8)
        self.assertIn('score.2.weight',new.state_dict())
        with self.assertRaises(RuntimeError):new.load_state_dict(old.state_dict(),strict=True)

    def test_masks_survive_affine_bias_and_empty_rows(self):
        v=PromptEffectVerifier(8,2,2,7,interface_normalization='layer_norm');g,e,tv,ev=self.inputs()
        with torch.no_grad():v.memory_norm.bias.fill_(9)
        with VerifierActivationCapture(v,keep_tensors=True) as cap:r=v(g,e,tv,ev)
        self.assertTrue(torch.equal(r['valid'],tv & ev.any(-1,keepdim=True)))
        self.assertTrue(torch.equal(r['logits'][~r['valid']],torch.zeros_like(r['logits'][~r['valid']])))
        self.assertTrue((cap.tensors['compare_memory'][0][:,-1]==0).all())
        r['logits'].sum().backward();self.assertTrue(torch.isfinite(e.grad).all())
        self.assertTrue((e.grad[~ev]==0).all())

    def test_all_invalid_does_not_call_compare_or_norm(self):
        v=PromptEffectVerifier(8,2,2,7,interface_normalization='layer_norm');g,e,tv,ev=self.inputs();tv.zero_()
        with patch.object(v.compare,'forward',side_effect=AssertionError('invalid forward')):
            r=v(g,e,tv,ev)
        self.assertFalse(r['valid'].any());r['logits'].sum().backward()
        self.assertTrue((g.grad==0).all())

    def test_large_inputs_are_normalized_not_logits_clipped(self):
        v=PromptEffectVerifier(8,2,2,7,interface_normalization='layer_norm');g,e,tv,ev=self.inputs()
        with VerifierActivationCapture(v,keep_tensors=True) as cap:r=v(g*1e4,e*1e5,tv,ev)
        x=cap.tensors['score_input'][0]
        torch.testing.assert_close(x.mean(-1),torch.zeros(len(x)),atol=2e-6,rtol=0)
        torch.testing.assert_close(x.square().mean(-1),torch.ones(len(x)),atol=2e-5,rtol=0)
        r['logits'].sum().backward();self.assertTrue(torch.isfinite(g.grad).all())
        with torch.no_grad():v.score[2].bias.fill_(100)
        self.assertTrue((v(g,e,tv,ev)['logits'][r['valid']]>90).all())

    def test_weighted_bce_bias_bound_and_optimizer_includes_norm(self):
        v=PromptEffectVerifier(8,2,2,7,interface_normalization='layer_norm');g,e,tv,ev=self.inputs()
        opt=torch.optim.AdamW(v.parameters(),lr=1e-3)
        before=v.score_input_norm.weight.detach().clone()
        r=v(g,e,tv,ev);valid=r['valid'];y=torch.rand_like(r['logits']);w=torch.rand_like(y)
        loss=.1*(F.binary_cross_entropy_with_logits(r['logits'][valid],y[valid],reduction='none')*w[valid]).sum()/w[valid].sum()
        loss.backward();self.assertLessEqual(v.score[2].bias.grad.abs().item(),.100001)
        self.assertIsNotNone(v.memory_norm.weight.grad);self.assertIsNotNone(v.score_input_norm.weight.grad)
        opt.step();self.assertFalse(torch.equal(before,v.score_input_norm.weight))

    def test_cpu_bf16_path(self):
        v=PromptEffectVerifier(8,2,2,7,interface_normalization='layer_norm');g,e,tv,ev=self.inputs()
        with torch.autocast('cpu',dtype=torch.bfloat16):r=v(g,e,tv,ev)
        r['logits'].square().sum().backward()
        self.assertTrue(torch.isfinite(r['logits']).all());self.assertTrue(torch.isfinite(g.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA device unavailable; not a CPU substitute')
    def test_cuda_bf16_path(self):
        v=PromptEffectVerifier(8,2,2,7,interface_normalization='layer_norm').cuda();g,e,tv,ev=self.inputs('cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):r=v(g,e,tv,ev)
        r['logits'].square().sum().backward()
        self.assertTrue(torch.isfinite(r['logits']).all());self.assertTrue(torch.isfinite(g.grad).all())

    def test_invalid_config_refused(self):
        with self.assertRaises(ValueError):PromptEffectVerifier(interface_normalization='clip_logits')
        with self.assertRaises(ValueError):PromptEffectVerifier(normalization_eps=float('nan'))


class DiagnosticsTests(unittest.TestCase):
    def test_capture_records_supported_norm_inputs_without_changing_forward(self):
        from tsbpp.refscale_diagnostics import VerifierActivationCapture
        for mode in ('none', 'layer_norm'):
            with self.subTest(mode=mode):
                torch.manual_seed(907)
                verifier = PromptEffectVerifier(dim=16, heads=2, layers=1, hidden=8,
                    interface_normalization=mode).eval()
                interactions = torch.randn(2, 2, 1, 16)
                evidence = torch.randn(2, 3, 16) * 100
                transition = torch.tensor([[True, False], [True, True]])
                valid = torch.tensor([[True, False, False], [True, True, False]])
                expected = verifier(interactions, evidence, transition, valid)
                state = torch.get_rng_state().clone()
                with VerifierActivationCapture(verifier) as capture:
                    actual = verifier(interactions, evidence, transition, valid)
                torch.testing.assert_close(actual['logits'], expected['logits'], rtol=0, atol=0)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                self.assertFalse(capture.handles)
                self.assertIsNone(capture._memory_before_norm)
                before = capture.records['compare_memory_before_norm'][0]
                after = capture.records['compare_memory'][0]
                self.assertEqual(before['supported_values'], 5 * 16)
                self.assertEqual(after['supported_values'], before['supported_values'])
                self.assertIn('score_input_before_norm', capture.records)
                if mode == 'none':
                    self.assertEqual(before, after)
                else:
                    self.assertGreater(before['rms'], 20 * after['rms'])

    def test_interval_target_does_not_imply_frame_peak(self):
        p=1-.5**(1/20);z=torch.full((20,),torch.logit(torch.tensor(p)))
        result=boundary_readout_summary(z,torch.ones(1,20,dtype=torch.bool),torch.tensor([.5]),torch.ones(1),
            threshold=.5,selected_action_indices=torch.zeros(0,dtype=torch.long))
        row=result['intervals'][0];self.assertAlmostEqual(row['probability_any'],.5,places=5)
        self.assertEqual(row['above_threshold_count'],0);self.assertEqual(row['extracted_count'],0)

    def test_effect_summary_retains_soft_labels_and_unknown_mask(self):
        z=torch.tensor([[2.,-2.],[float('nan'),float('nan')]])
        y=torch.tensor([[.7,.1],[float('nan'),float('nan')]]);w=torch.tensor([[.4,.2],[0.,0.]])
        d=effect_objective_summary(z,y,w,torch.tensor([[True,True],[False,False]]))
        self.assertEqual(d['active_entries'],2);self.assertIsNone(d['physical_accuracy'])
        self.assertLessEqual(d['derivative_l1'],.100001)


if __name__=='__main__':unittest.main()
