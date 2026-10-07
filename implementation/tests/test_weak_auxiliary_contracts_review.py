"""Exercise the actual auxiliary method with synthetic encoding/scoring doubles.

These are method-level contract tests, not native BPP forward/rollout tests.
The optional source harness is explicitly distinguished in the audit report.
"""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tsbpp.canonical_joint_batch import ObservedComparisonReference
from tsbpp.training_reference import ObservedTrainingReference

if os.environ.get('TSBPP_REVIEW_AUX_SOURCE'):
    path = Path(os.environ['TSBPP_REVIEW_AUX_SOURCE']).resolve()
    spec = importlib.util.spec_from_file_location('review_auxiliary_functions', path)
    auxiliary_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auxiliary_module)
    auxiliary = auxiliary_module.WeakAuxiliaryHolder._weak_progress_auxiliary
else:
    from tsbpp import structured_training as auxiliary_module
    auxiliary = auxiliary_module.JointStructuredDiffusionPolicy._weak_progress_auxiliary


class WeakAuxiliaryContractReviewTests(unittest.TestCase):
    def make(self, query_valid=None, usable=None):
        b, s = 3, 3
        current = torch.eye(s)
        native = torch.eye(s)[0:1,None].expand(b,1,-1)
        ref = ObservedTrainingReference(identities=(ObservedComparisonReference(2, .8),)*b,
                              tokens=native, valid=torch.ones(b,1,dtype=torch.bool),
                              native_tokens=native.clone(), native_valid=torch.ones(b,1,dtype=torch.bool))
        step = SimpleNamespace(comparison_reference=ref,
            query_valid=torch.ones(b,dtype=torch.bool) if query_valid is None else query_valid,
            observation_index=torch.full((b,), 4, dtype=torch.long),
            observation_time=torch.full((b,), 1., dtype=torch.float64))
        encoding = SimpleNamespace(diagnostics={
            'progress_embeddings': torch.eye(s)[None],
            'state_chunk_support': torch.eye(s)[None],
            'state_expected_evidence_count': torch.ones(s),
            'transition_expected_evidence_count': torch.ones(s-1),
        })
        loc = torch.zeros(b,s,requires_grad=True)
        eff = torch.zeros(b,s-1,requires_grad=True)
        scores = {
            'state_valid': torch.ones(b,s,dtype=torch.bool),
            'located': {'logits':loc,'probabilities':loc.softmax(-1)},
            'effect': {'logits':eff,'valid':torch.ones(b,s-1,dtype=torch.bool)},
            'evidence': {'usable':torch.ones(b,dtype=torch.bool) if usable is None else usable},
        }
        holder = SimpleNamespace(training=False, reference_progress_view="native",
                                 allow_legacy_reference_diagnostic=False, obs_encoder=SimpleNamespace(
            encode_current_progress=lambda value,**kw:value[:,0] if value.ndim == 3 else value),
                                 progress_alignment_config=SimpleNamespace(target_temperature=.1))
        return holder,step,encoding,scores,current

    def test_invalid_query_rows_have_no_aux_loss_or_calibration(self):
        h,step,enc,scores,current = self.make(query_valid=torch.tensor([False,False,False]))
        losses,den,diag = auxiliary(h,step,enc,scores,current)
        self.assertEqual(den,{'locator':0.,'match':0.})
        self.assertEqual(diag['locator_calibration']['weights'],[])
        self.assertEqual(diag['admitted_effect_predictions']['weights'],[])
        (losses['locator']+losses['match']).backward()
        self.assertTrue(torch.equal(scores['located']['logits'].grad,torch.zeros(3,3)))
        self.assertTrue(torch.equal(scores['effect']['logits'].grad,torch.zeros(3,2)))

    def test_unusable_evidence_rows_have_no_aux_supervision(self):
        h,step,enc,scores,current = self.make(usable=torch.zeros(3,dtype=torch.bool))
        _,den,diag = auxiliary(h,step,enc,scores,current)
        self.assertEqual(den['locator'],0.)
        self.assertEqual(den['match'],0.)
        self.assertEqual(diag['locator_calibration']['query_row_indices'],[])

    def test_mixed_support_logs_original_row_indices_and_real_logits(self):
        h,step,enc,scores,current = self.make(query_valid=torch.tensor([False,True,True]),
                                             usable=torch.tensor([True,False,True]))
        with torch.no_grad():
            scores['effect']['logits'].copy_(torch.tensor([[.1,.2],[.3,.4],[.5,.6]]))
        losses,den,diag = auxiliary(h,step,enc,scores,current)
        self.assertGreater(den['locator'],0.)
        self.assertGreater(den['match'],0.)
        self.assertEqual(diag['locator_calibration']['query_row_indices'],[2])
        eff = diag['admitted_effect_predictions']
        self.assertEqual(eff['query_transition_indices'],[[2,0],[2,1]])
        torch.testing.assert_close(torch.tensor(eff['logits']),torch.tensor([.5,.6]))
        torch.testing.assert_close(torch.tensor(eff['probabilities']),torch.tensor([.5,.6]).sigmoid())
        self.assertEqual(len(eff['soft_targets']),2)
        (losses['locator']+losses['match']).backward()
        for logits in [scores['located']['logits'],scores['effect']['logits']]:
            self.assertTrue(torch.equal(logits.grad[:2],torch.zeros_like(logits.grad[:2])))
            self.assertGreater(logits.grad[2].norm().item(),0.)

    def test_empty_retained_target_not_admitted_to_calibration(self):
        h,step,enc,scores,current = self.make()
        scores['state_valid'][:] = torch.tensor([True,True,False])
        targets={'locator_target':torch.tensor([[0.,0.,1.]]).expand(3,-1),
                 'locator_weight':torch.ones(3)}
        step.comparison_reference = None  # Isolate the retained locator-target contract.
        with patch.object(auxiliary_module,'weak_progress_targets',return_value=targets):
            losses,den,diag=auxiliary(h,step,enc,scores,current)
        self.assertEqual(den['locator'],0.)
        self.assertEqual(diag['locator_calibration']['query_row_indices'],[])
        self.assertEqual(losses['locator'].item(),0.)

    def test_training_does_not_materialize_extra_raw_calibration_arrays(self):
        h,step,enc,scores,current = self.make()
        h.training = True
        _,_,diag = auxiliary(h,step,enc,scores,current)
        self.assertNotIn('soft_targets',diag['locator_calibration'])
        self.assertNotIn('logits',diag['admitted_effect_predictions'])
        self.assertNotIn('query_transition_indices',diag['admitted_effect_predictions'])

    def test_healthy_inputs_are_not_modified_in_place(self):
        h,step,enc,scores,current = self.make()
        current_before=current.clone();ref_before=step.comparison_reference.tokens.clone()
        flags_before=scores['state_valid'].clone()
        auxiliary(h,step,enc,scores,current)
        self.assertTrue(torch.equal(current,current_before))
        self.assertTrue(torch.equal(step.comparison_reference.tokens,ref_before))
        self.assertTrue(torch.equal(scores['state_valid'],flags_before))


if __name__=='__main__':
    unittest.main()
