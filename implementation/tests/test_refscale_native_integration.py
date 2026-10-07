"""Full-module integrations in the installed pinned BPP environment.

Local CPU-only authoring environment lacks the native package/dependencies; these
are explicitly skipped there, not replaced by excerpts. SSH must run them with
native imports and may not accept dependency skips as success.
"""
import importlib.util
import unittest
from dataclasses import replace
from unittest.mock import patch
import torch

NATIVE=all(importlib.util.find_spec(n) is not None for n in ('diffusers','hydra','timm','accelerate'))

@unittest.skipUnless(NATIVE,'Pinned complete BPP dependencies not installed locally')
class NativeReferenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_structured_training import make_joint
        from test_structured_obs_encoder import make_obs
        from test_weak_auxiliary_contracts_review import WeakAuxiliaryContractReviewTests,auxiliary
        cls.make_joint=staticmethod(make_joint);cls.make_obs=staticmethod(make_obs)
        cls.auxiliary=staticmethod(auxiliary);cls.fixture=WeakAuxiliaryContractReviewTests
        torch.set_num_threads(2)

    def test_native_history_view_matches_real_native_current_last_frame(self):
        meta,policy=self.make_joint();obs=self.make_obs(meta);b=next(iter(obs.values())).shape[0]
        history=dict(history_obs={k:v[:,None] for k,v in obs.items()},
            history_pair_valid=torch.ones(b,1,2,dtype=torch.bool),history_offsets=torch.full((b,1),-.05),
            history_action_exec=torch.zeros(b,1,policy.action_dim),history_action_valid=torch.ones(b,1,dtype=torch.bool),
            history_action_offsets=torch.full((b,1),-.05))
        views=policy.encode_history_views(history)
        current=policy.obs_encoder.encode_current_observation(policy.normalizer.normalize(obs))
        m=len(policy.obs_encoder.current_keys)
        expected=current.reshape(b,2,m,policy.obs_encoder.n_emb)[:,-1]
        torch.testing.assert_close(views.native_observations[:,0],expected,rtol=2e-5,atol=2e-6)
        old_api=policy.encode_history(history)
        for x,y in zip(views.execution_view(),old_api):torch.testing.assert_close(x,y,rtol=2e-5,atol=2e-6)

    def test_actual_auxiliary_calls_native_view_not_enriched(self):
        f=self.fixture();h,step,enc,scores,current=f.make()
        ref=step.comparison_reference
        step.comparison_reference=replace(ref,tokens=ref.tokens+99)
        seen=[];original=h.obs_encoder.encode_current_progress
        def record(x,**kw):seen.append(x.detach().clone());return original(x,**kw)
        h.obs_encoder.encode_current_progress=record
        self.auxiliary(h,step,enc,scores,current)
        torch.testing.assert_close(seen[1],ref.native_tokens,rtol=0,atol=0)
        h.reference_progress_view='legacy_history_diagnostic';h.allow_legacy_reference_diagnostic=True
        seen.clear();self.auxiliary(h,step,enc,scores,current)
        torch.testing.assert_close(seen[1],ref.tokens+99,rtol=0,atol=0)

    def test_actual_native_optimizer_and_ema_include_both_norms(self):
        from tsbpp.evidence import PromptEffectVerifier
        from diffusers.training_utils import EMAModel
        meta,policy=self.make_joint();old=policy.obs_encoder.verifier
        layer=old.compare.layers[0]
        new=PromptEffectVerifier(policy.obs_encoder.n_emb,layer.self_attn.num_heads,len(old.compare.layers),
            old.score[0].out_features,interface_normalization='layer_norm')
        # Explicit fixture initialization transfer only, never a production
        # checkpoint migration. Assert the exact four expected new tensors.
        missing=new.load_state_dict(old.state_dict(),strict=False)
        self.assertEqual(set(missing.missing_keys),{'memory_norm.weight','memory_norm.bias','score_input_norm.weight','score_input_norm.bias'})
        self.assertEqual(missing.unexpected_keys,[]);policy.obs_encoder.verifier=new
        optimizer=policy.get_optimizer(lr=1e-4,weight_decay=.01)
        ids=[id(p) for group in optimizer.param_groups for p in group['params']]
        self.assertEqual(len(ids),len(set(ids)))
        for p in list(new.memory_norm.parameters())+list(new.score_input_norm.parameters()):self.assertEqual(ids.count(id(p)),1)
        parameters=list(policy.parameters());ema=EMAModel(parameters)
        index=next(i for i,p in enumerate(parameters) if p is new.score_input_norm.weight)
        before=ema.shadow_params[index].clone()
        with torch.no_grad():new.score_input_norm.weight.add_(.01)
        ema.step(parameters)
        self.assertFalse(torch.equal(before,ema.shadow_params[index]))

if __name__=='__main__':unittest.main()
