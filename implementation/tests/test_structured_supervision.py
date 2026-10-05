"""Synthetic reviewed-fixture receipts only; no real W labels or simulator."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from tsbpp.prompt_structure import OrderedPromptStructureEncoder
from tsbpp.structured_supervision import (
    WeakObservationProvenance, PrivilegedObservationProvenance,
    TrustedWindowSupervision, auxiliary_supervision_losses,
    map_supervision, monotonic_window_match,
)


APPROVALS = {"a" * 64: "unit-test-only-review-receipt"}


def diagnostics():
    return {"boundary_times": torch.tensor([0., 1., 2., 3.], requires_grad=True),
            "action_times": torch.arange(7, dtype=torch.float32) / 2,
            "boundary_logits": torch.linspace(-1, 1, 7, requires_grad=True),
            "state_valid": torch.ones(1, 4, dtype=torch.bool),
            "transition_valid": torch.ones(1, 3, dtype=torch.bool),
            "state_window_seconds": (.1, .1), "terminal_observation_present": True,
            "selection_loss": torch.tensor(.2, requires_grad=True)}


def sidecar():
    return TrustedWindowSupervision(
        provenance=WeakObservationProvenance(
            "synthetic-prompt", ("synthetic-query-0", "synthetic-query-1"), "b" * 64,
            ("c" * 64, "d" * 64), "a" * 64, "e" * 64,
            "unit-test-only-review-receipt", "train", "verified_custom"),
        query_windows=torch.tensor([[10., 11.], [20., 21.]]),
        prompt_state_windows=torch.tensor([[0., .1], [1.9, 2.1], [3., 3.]]),
        state_confidence=torch.ones(3),
        prompt_transition_windows=torch.tensor([[0., 1.], [2., 3.]]),
        transition_confidence=torch.ones(2),
        locator_targets=torch.tensor([[0., .3, .7], [1., 0., 0.]]),
        locator_weights=torch.tensor([1., .5]),
        effect_targets=torch.tensor([[1., 0.], [.2, .9]]),
        effect_weights=torch.tensor([[1., .5], [.5, 1.]]),
        boundary_windows=torch.tensor([[0., .4], [.8, 1.2], [2.8, 3.2]]),
        boundary_targets=torch.tensor([0., .6, 1.]), boundary_weights=torch.tensor([.4, .5, .7]),
        transition_state_pairs=torch.tensor([[0, 1], [1, 2]]))


def mapped(diag=None, source=None):
    source = source or sidecar()
    return map_supervision(diag or diagnostics(), source, batch_size=2, approved_sidecars=APPROVALS,
                           observed_query_windows=torch.tensor([[10., 11.], [20., 21.]]))


def privileged_sidecar():
    source = sidecar()
    return replace(source, provenance=PrivilegedObservationProvenance(
        source.provenance.prompt_uid, source.provenance.query_uids,
        source.provenance.prompt_source_sha256, source.provenance.query_source_sha256,
        source.provenance.sidecar_sha256, source.provenance.time_audit_sha256,
        source.provenance.approval_id, source.provenance.split, source.provenance.time_convention,
        physical_reference_sha256="f" * 64, annotation_protocol_sha256="1" * 64,
        diagnostic_id="synthetic-P-contract-only"))


class StructuredSupervisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_P_diagnostic_mapping_requires_distinct_mode_and_provenance(self):
        diag, source = diagnostics(), privileged_sidecar()
        before = diag["boundary_times"].detach().clone()
        result = map_supervision(diag, source, batch_size=2, approved_sidecars=APPROVALS,
                                supervision_mode="privileged_diagnostic",
                                observed_query_windows=source.query_windows)
        self.assertEqual(result.diagnostics["label_status"], "reviewed_privileged_diagnostic")
        self.assertFalse(result.diagnostics["forward_structure_modified"])
        self.assertTrue(result.effect_weights.any())
        torch.testing.assert_close(diag["boundary_times"], before, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "W supervision"):
            mapped(diag, source)
        with self.assertRaisesRegex(ValueError, "P diagnostic"):
            map_supervision(diag, sidecar(), batch_size=2, approved_sidecars=APPROVALS,
                            supervision_mode="privileged_diagnostic")

    def test_P_diagnostic_rejects_test_unapproved_and_incomplete_physical_receipts(self):
        source = privileged_sidecar()
        for changes in ({"split": "test"}, {"diagnostic_id": ""},
                        {"physical_reference_sha256": ""}, {"annotation_protocol_sha256": "missing"},
                        {"label_source": "human_review_eval"}, {"approval_id": "not-reviewed"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                map_supervision(diagnostics(), replace(source, provenance=replace(source.provenance, **changes)),
                                batch_size=2, approved_sidecars=APPROVALS,
                                supervision_mode="privileged_diagnostic", observed_query_windows=source.query_windows)
        with self.assertRaisesRegex(ValueError, "approval"):
            map_supervision(diagnostics(), source, batch_size=2, approved_sidecars={},
                            supervision_mode="privileged_diagnostic", observed_query_windows=source.query_windows)
        with self.assertRaises(ValueError):
            map_supervision(diagnostics(), None, batch_size=2, approved_sidecars={}, supervision_mode="oracle")

    def test_P_targets_are_loss_only_and_unknowns_stay_masked(self):
        source, diag = privileged_sidecar(), diagnostics()
        source = replace(source, effect_targets=source.effect_targets.clone().requires_grad_())
        labels = map_supervision(diag, source, batch_size=2, approved_sidecars=APPROVALS,
                                 supervision_mode="privileged_diagnostic", observed_query_windows=source.query_windows)
        locator, effect = torch.zeros(2, 4, requires_grad=True), torch.zeros(2, 3, requires_grad=True)
        losses = auxiliary_supervision_losses(locator, effect, diag, labels,
            query_valid=torch.ones(2, dtype=torch.bool), effect_valid=torch.ones(2, 3, dtype=torch.bool))
        (losses["locator"] + losses["match"] + losses["boundary"]).backward()
        self.assertGreater(float(locator.grad.abs().sum()), 0)
        self.assertGreater(float(effect.grad.abs().sum()), 0)
        self.assertIsNone(source.effect_targets.grad)
        unknown = map_supervision(diag, None, batch_size=2, approved_sidecars={},
                                  supervision_mode="privileged_diagnostic")
        self.assertFalse(unknown.effect_weights.any())
        self.assertFalse(unknown.locator_weights.any())

    def test_sparse_state_assignment_uses_actual_readout_times_not_nominal_window(self):
        diag = diagnostics()
        diag["state_window_mode"] = "nearest_observed"
        diag["state_selected_time_bounds"] = torch.tensor([[0., 0.], [.7, .7], [1.8, 1.8], [3., 3.]])
        result = map_supervision(diag, None, batch_size=2, approved_sidecars=APPROVALS)
        self.assertEqual(result.diagnostics["prediction_state_windows"],
                         diag["state_selected_time_bounds"].double().tolist())
        self.assertFalse(result.locator_weights.any())
        self.assertFalse(result.effect_weights.any())
        # Wider windows or reviewed targets do not rewrite the forward-owned
        # evidence times. Missing nearest-mode metadata must not fall back to .1s.
        del diag["state_selected_time_bounds"]
        with self.assertRaisesRegex(ValueError, "actual selected"):
            map_supervision(diag, None, batch_size=2, approved_sidecars=APPROVALS)

    def test_sparse_state_gap_is_unknown_despite_overlapping_time_hull(self):
        diag = diagnostics()
        diag.update(boundary_times=torch.tensor([0., 1.5, 3.]),
                    state_valid=torch.ones(1, 3, dtype=torch.bool),
                    transition_valid=torch.ones(1, 2, dtype=torch.bool),
                    state_window_mode="nearest_observed",
                    state_selected_time_bounds=torch.tensor([[0., 0.], [1., 2.], [3., 3.]]),
                    token_source_times=torch.tensor([0., 1., 1.5, 2., 3.], dtype=torch.float64),
                    state_source_masks=torch.tensor([[True, False, False, False, False],
                                                     [False, True, True, True, False],
                                                     [False, False, False, False, True]]),
                    gate=torch.tensor([1., 1., 0., 1., 1.]))
        source = replace(sidecar(), prompt_state_windows=torch.tensor([[1.4, 1.6]]),
                         state_confidence=torch.ones(1), locator_targets=torch.ones(2, 1),
                         locator_weights=torch.ones(2), transition_state_pairs=torch.full((2, 2), -1, dtype=torch.long))
        boundaries = diag["boundary_times"].clone()
        result = mapped(diag, source)
        self.assertFalse(result.locator_weights.any())
        self.assertFalse(result.locator_targets.any())
        self.assertEqual(result.diagnostics["states"]["reference_unmatched_rate"], 1.)
        self.assertEqual(result.diagnostics["states"]["pair_constraint_rejected_eligible_pairs"], 1)
        # Same sparse observations with no candidate at all in the gap.
        diag["state_source_masks"][1, 2] = False
        diag["gate"][2] = 1
        self.assertFalse(mapped(diag, source).locator_weights.any())
        diag["state_source_masks"][1, 2] = True
        # The frame inside W exists as a candidate but was removed by the gate.
        # A positive small gate is eligible; there is no new pruning threshold.
        diag["gate"][2] = 1e-6
        supported = mapped(diag, source)
        self.assertTrue((supported.locator_weights > 0).all())
        self.assertEqual(supported.locator_targets.tolist(), [[0., 1., 0.]] * 2)
        torch.testing.assert_close(diag["boundary_times"], boundaries, atol=0, rtol=0)
        del diag["token_source_times"]
        with self.assertRaisesRegex(ValueError, "selected observation"):
            mapped(diag, source)

    def test_pair_constraint_is_applied_before_assignment(self):
        predicted = torch.tensor([[0., 4.]])
        reference = torch.tensor([[0., 3.], [3., 4.]])
        valid_p, valid_r = torch.ones(1, dtype=torch.bool), torch.ones(2, dtype=torch.bool)
        unrestricted = monotonic_window_match(predicted, reference, valid_p, valid_r)
        self.assertEqual(unrestricted.predicted_to_reference.tolist(), [0])
        constrained = monotonic_window_match(predicted, reference, valid_p, valid_r,
                                            pair_allowed=torch.tensor([[False, True]]))
        self.assertEqual(constrained.predicted_to_reference.tolist(), [1])
        self.assertEqual(constrained.diagnostics["pair_constraint_rejected_eligible_pairs"], 1)
        with self.assertRaisesRegex(ValueError, "pair_allowed"):
            monotonic_window_match(predicted, reference, valid_p, valid_r,
                                   pair_allowed=torch.ones(1, 2))

    def test_unselected_boundaries_still_train_real_head_with_no_locator_match(self):
        torch.manual_seed(3)
        encoder = OrderedPromptStructureEncoder(dim=8, heads=2, local_layers=1, alternating_pairs=1,
                                                state_window_mode="nearest_observed").eval()
        with torch.no_grad():
            encoder.boundary_head[-1].bias.fill_(-3.)
        tokens = SimpleNamespace(
            chunks=[torch.randn(3, 8), torch.randn(3, 8), torch.randn(2, 8)],
            modality_ids=[torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]), torch.tensor([0, 1])],
            token_times=[torch.tensor([0., 0., .2]), torch.tensor([1., 1., 1.2]), torch.tensor([3., 3.])],
            action_indices=[torch.tensor([-1, -1, 0]), torch.tensor([-1, -1, 1]), torch.tensor([-1, -1])],
            action_times=torch.tensor([.2, 1.2]), terminal_chunk_index=2,
            source_ids=[torch.tensor([0, 1, -1]), torch.tensor([0, 1, -1]), torch.tensor([0, 1])])
        encoding = encoder.forward_tokens(tokens)
        diag = encoding.diagnostics
        self.assertEqual(diag["internal_boundary_action_indices"].numel(), 0)
        before_memory, before_boundaries = encoding.structure.memory.detach().clone(), diag["boundary_times"].clone()
        source = replace(sidecar(), prompt_state_windows=torch.tensor([[1.4, 1.6]]),
                         state_confidence=torch.ones(1), locator_targets=torch.ones(2, 1),
                         locator_weights=torch.ones(2), boundary_windows=torch.tensor([[1.15, 1.25]]),
                         boundary_targets=torch.ones(1, requires_grad=True), boundary_weights=torch.ones(1),
                         transition_state_pairs=torch.full((2, 2), -1, dtype=torch.long))
        labels = mapped(diag, source)
        self.assertFalse(labels.locator_weights.any())
        self.assertEqual(labels.boundary_weights.tolist(), [0., 1.])
        losses = auxiliary_supervision_losses(
            torch.zeros(2, 2, requires_grad=True), torch.zeros(2, 1, requires_grad=True), diag, labels,
            query_valid=torch.ones(2, dtype=torch.bool), effect_valid=torch.ones(2, 1, dtype=torch.bool))
        losses["boundary"].backward()
        self.assertLess(encoder.boundary_head[-1].bias.grad.item(), 0.)
        self.assertGreater(encoder.boundary_head[-1].weight.grad.abs().sum().item(), 0.)
        self.assertIsNone(source.boundary_targets.grad)
        torch.testing.assert_close(diag["boundary_times"], before_boundaries, atol=0, rtol=0)
        torch.testing.assert_close(encoding.structure.memory, before_memory, atol=0, rtol=0)

    def test_known_correspondence_drops_both_sides_without_stage_indexing(self):
        pred = torch.tensor([[0., 1.], [1., 2.], [3., 4.], [6., 7.]])
        ref = torch.tensor([[-3., -2.], [0., 1.], [3., 4.], [8., 9.]])
        result = monotonic_window_match(pred, ref, torch.ones(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool))
        self.assertEqual(result.predicted_to_reference.tolist(), [1, -1, 2, -1])
        self.assertEqual(result.diagnostics["reference_unmatched_rate"], .5)
        self.assertEqual(result.diagnostics["predicted_unmatched_rate"], .5)
        self.assertEqual(result.diagnostics["matched_pairs"], [(0, 1), (2, 2)])
        with self.assertRaisesRegex(ValueError, "chronologically"):
            monotonic_window_match(pred, ref.flip(0), torch.ones(4, dtype=torch.bool), torch.ones(4, dtype=torch.bool))

    def test_equal_optimal_repeated_windows_are_unknown_not_arbitrary_matches(self):
        pred = torch.tensor([[0., 1.], [4., 5.]])
        ref = torch.tensor([[0., 1.], [0., 1.], [4., 5.]])
        result = monotonic_window_match(pred, ref, torch.ones(2, dtype=torch.bool), torch.ones(3, dtype=torch.bool))
        self.assertEqual(result.predicted_to_reference.tolist(), [-1, 2])
        self.assertEqual(len(result.diagnostics["ambiguous_selected_pairs"]), 1)
        self.assertAlmostEqual(result.diagnostics["reference_unmatched_rate"], 2 / 3)

    def test_variable_predicted_J_maps_soft_locator_and_effect_values(self):
        result = mapped()
        self.assertEqual(result.locator_targets.shape, (2, 4))
        self.assertEqual(result.effect_targets.shape, (2, 3))
        torch.testing.assert_close(result.locator_targets, torch.tensor([[0., 0., .3, .7], [1., 0., 0., 0.]]))
        torch.testing.assert_close(result.locator_weights, torch.tensor([1., .5]))
        torch.testing.assert_close(result.effect_targets, torch.tensor([[0., 0., 0.], [0., 0., .9]]))
        torch.testing.assert_close(result.effect_weights, torch.tensor([[0., 0., .5], [0., 0., 1.]]))
        # Neither partial transition connects both required endpoint conditions.
        self.assertTrue((result.effect_weights[:, :2] == 0).all())
        # The unmatched predicted middle transition is UNKNOWN, never a negative.
        self.assertTrue((result.effect_weights[:, 1] == 0).all())
        torch.testing.assert_close(result.boundary_targets, torch.tensor([0., 0., .6, 0., 0., 0., 1.]))
        self.assertEqual(int((result.boundary_weights > 0).sum()), 3)
        shorter = diagnostics()
        shorter["boundary_times"] = torch.tensor([0., 3.])
        shorter["state_valid"] = torch.ones(1, 2, dtype=torch.bool)
        shorter["transition_valid"] = torch.ones(1, 1, dtype=torch.bool)
        result = mapped(shorter)
        self.assertEqual(result.locator_targets.shape, (2, 2))
        self.assertEqual(result.locator_weights[0].item(), 0.)
        self.assertGreater(result.locator_weights[1].item(), 0.)

    def test_temporal_overlap_cannot_label_a_partial_transition_as_complete_effect(self):
        diag = diagnostics()
        diag.update(boundary_times=torch.tensor([0., 5., 8., 12.]),
                    action_times=torch.tensor([0., 5., 8., 12.]),
                    boundary_logits=torch.zeros(4, requires_grad=True))
        source = replace(sidecar(), prompt_state_windows=torch.tensor([[4.9, 5.1], [12., 12.]]),
            state_confidence=torch.ones(2), locator_targets=torch.tensor([[1., 0.], [0., 1.]]),
            prompt_transition_windows=torch.tensor([[4., 10.]]), transition_confidence=torch.ones(1),
            transition_state_pairs=torch.tensor([[0, 1]]),
            effect_targets=torch.ones(2, 1), effect_weights=torch.ones(2, 1))
        unguarded = monotonic_window_match(torch.tensor([[0., 5.], [5., 8.], [8., 12.]]),
            source.prompt_transition_windows, torch.ones(3, dtype=torch.bool), torch.ones(1, dtype=torch.bool))
        self.assertEqual(unguarded.predicted_to_reference.tolist(), [-1, 0, -1])
        result = mapped(diag, source)
        self.assertFalse(result.effect_weights.any())
        self.assertFalse(result.effect_targets.any())
        self.assertEqual(result.diagnostics["transitions"]["pair_constraint_rejected_eligible_pairs"], 3)
        self.assertTrue(result.diagnostics["effect_correspondence"].startswith("both_directed"))

    def test_matching_directed_conditions_enable_effect_loss_without_rewriting_forward(self):
        diag = diagnostics()
        original = diag["boundary_times"].detach().clone()
        result = mapped(diag, sidecar())
        self.assertTrue((result.effect_weights[:, 2] > 0).all())
        torch.testing.assert_close(diag["boundary_times"].detach(), original, atol=0, rtol=0)
        self.assertFalse(result.effect_targets.requires_grad)

    def test_unknown_or_untrusted_endpoint_condition_keeps_effect_unsupervised(self):
        source = sidecar()
        for pairs in (torch.full((2, 2), -1, dtype=torch.long), torch.tensor([[0, 1], [1, -1]])):
            result = mapped(source=replace(source, transition_state_pairs=pairs))
            self.assertFalse(result.effect_weights.any())
        result = mapped(source=replace(source, state_confidence=torch.tensor([1., 1., 0.])))
        self.assertFalse(result.effect_weights.any())

    def test_effect_weights_include_the_weaker_endpoint_confidence(self):
        source = replace(sidecar(), state_confidence=torch.tensor([1., .4, .8]))
        result = mapped(source=source)
        torch.testing.assert_close(result.effect_weights[:, 2], torch.tensor([.2, .4]))

    def test_invalid_directed_condition_metadata_fails_explicitly(self):
        for pairs in (torch.tensor([[0., 1.], [1., 2.]]), torch.tensor([[0, 1]]),
                      torch.tensor([[0, 1], [2, 1]]), torch.tensor([[0, 1], [1, 3]]),
                      torch.tensor([[0, 1], [-2, 2]])):
            with self.subTest(pairs=pairs), self.assertRaises(ValueError):
                mapped(source=replace(sidecar(), transition_state_pairs=pairs))

    def test_partial_locator_mass_masks_whole_query_and_reports_missed_targets(self):
        diag = diagnostics()
        diag["state_valid"][0, 2] = False
        result = mapped(diag)
        self.assertEqual(result.locator_weights[0].item(), 0.)
        self.assertTrue((result.locator_targets[0] == 0).all())
        self.assertTrue((result.locator_targets[:, 2] == 0).all())
        self.assertAlmostEqual(result.diagnostics["locator_unmatched_mass"][0], .3, places=6)
        self.assertAlmostEqual(result.diagnostics["states"]["reference_unmatched_rate"], 1 / 3)
        self.assertEqual(result.diagnostics["locator_mapped_active_rows"], 1)

    def test_mask_zero_unknown_and_no_match_do_not_invent_labels(self):
        diag = diagnostics()
        result = map_supervision(diag, None, batch_size=2, approved_sidecars={})
        self.assertEqual(result.diagnostics["label_status"], "unknown_no_sidecar")
        self.assertEqual(result.diagnostics["locator_mapped_active_rows"], 0)
        for value in (result.locator_weights, result.effect_weights, result.boundary_weights):
            self.assertEqual(torch.count_nonzero(value).item(), 0)
        source = sidecar()
        source = replace(source, prompt_state_windows=source.prompt_state_windows + 10,
                         prompt_transition_windows=source.prompt_transition_windows + 10)
        result = mapped(diag, source)
        self.assertEqual(result.diagnostics["states"]["reference_unmatched_rate"], 1.)
        self.assertEqual(result.diagnostics["transitions"]["reference_unmatched_rate"], 1.)
        self.assertTrue((result.locator_weights == 0).all())
        self.assertTrue((result.effect_weights == 0).all())
        self.assertGreater(result.boundary_weights.sum().item(), 0.)  # Boundary head can still be corrected.
        source = replace(sidecar(), locator_weights=torch.zeros(2), locator_targets=torch.full((2, 3), float("nan")),
                         effect_weights=torch.zeros(2, 2), effect_targets=torch.full((2, 2), float("nan")),
                         boundary_weights=torch.zeros(3), boundary_targets=torch.full((3,), float("nan")))
        result = mapped(diag, source)
        self.assertTrue(torch.isfinite(result.locator_targets).all())
        self.assertTrue(torch.isfinite(result.effect_targets).all())
        self.assertTrue(torch.isfinite(result.boundary_targets).all())

    def test_boundary_contradictions_are_unknown_and_overlap_only_weights(self):
        source = sidecar()
        changed = replace(source, boundary_windows=torch.tensor([[.8, 1.2], [.9, 1.1]]),
                          boundary_targets=torch.tensor([0., 1.]), boundary_weights=torch.ones(2),
                          prompt_transition_windows=torch.tensor([[0., .5], [2., 3.]]),
                          prompt_state_windows=torch.tensor([[0., .1], [.9, 1.1], [1.9, 2.1], [3., 3.]]),
                          state_confidence=torch.ones(4), transition_state_pairs=torch.tensor([[0, 1], [2, 3]]),
                          locator_targets=torch.tensor([[0., .3, 0., .7], [1., 0., 0., 0.]]))
        result = mapped(source=changed)
        self.assertEqual(result.boundary_weights[2].item(), 0.)
        self.assertEqual(result.diagnostics["boundary_conflicting_time_count"], 1)
        self.assertEqual(result.effect_targets[0, 0].item(), 1.)
        self.assertAlmostEqual(result.effect_weights[0, 0].item(), .5)
        self.assertAlmostEqual(result.effect_targets[1, 0].item(), .2)

    def test_provenance_rejects_test_privileged_unapproved_and_missing_sources(self):
        source = sidecar()
        for changes in ({"split": "test"}, {"split": "TEST"}, {"label_source": "privileged_offline"},
                        {"label_source": "human_review_eval"}, {"approval_id": "self-approved"},
                        {"sidecar_sha256": "f" * 64}, {"time_audit_sha256": ""},
                        {"query_uids": ("wrong-batch",)}, {"time_convention": "guessed"}):
            changed = replace(source, provenance=replace(source.provenance, **changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                mapped(source=changed)
        with self.assertRaisesRegex(ValueError, "approval"):
            map_supervision(diagnostics(), source, batch_size=2, approved_sidecars={})

    def test_query_labels_require_exact_observed_history_window_binding(self):
        source = sidecar()
        with self.assertRaisesRegex(ValueError, "observed_query_windows"):
            map_supervision(diagnostics(), source, batch_size=2, approved_sidecars=APPROVALS)
        for windows in (source.query_windows + .05, source.query_windows.flip(0), source.query_windows[:1]):
            with self.subTest(windows=windows), self.assertRaisesRegex(ValueError, "exact observed"):
                map_supervision(diagnostics(), source, batch_size=2, approved_sidecars=APPROVALS,
                                observed_query_windows=windows)
        windows = torch.tensor([[10., 11.], [float("nan"), float("nan")]])
        source = replace(source, query_windows=windows, locator_weights=torch.tensor([1., 0.]),
                         effect_weights=torch.tensor([[1., 1.], [0., 0.]]))
        result = map_supervision(diagnostics(), source, batch_size=2, approved_sidecars=APPROVALS,
                                 observed_query_windows=windows)
        self.assertIsNone(result.diagnostics["query_windows"][1])
        self.assertEqual(result.locator_weights[1].item(), 0.)

    def test_losses_reach_predictions_only_and_mask_runtime_invalidity(self):
        diag, source = diagnostics(), sidecar()
        source_tensors = [value for value in vars(source).values() if isinstance(value, torch.Tensor)]
        for tensor in source_tensors:
            if tensor.is_floating_point():
                tensor.requires_grad_()
        labels = mapped(diag, source)
        locator = torch.tensor([[.1, -.3, .4, .9], [.2, .3, -.2, .1]], requires_grad=True)
        effect = torch.zeros(2, 3, requires_grad=True)
        losses = auxiliary_supervision_losses(locator, effect, diag, labels,
                                             query_valid=torch.tensor([True, False]),
                                             effect_valid=torch.tensor([[True, False, True], [True, True, True]]))
        self.assertEqual(set(losses), {"boundary", "locator", "match", "selection"})
        self.assertTrue(all(torch.isfinite(x) for x in losses.values()))
        sum(losses.values()).backward()
        self.assertGreater(locator.grad[0].abs().sum().item(), 0.)
        self.assertEqual(locator.grad[1].abs().sum().item(), 0.)
        self.assertGreater(effect.grad[0].abs().sum().item(), 0.)
        self.assertEqual(effect.grad[1].abs().sum().item(), 0.)
        self.assertEqual(effect.grad[:, 1].abs().sum().item(), 0.)
        self.assertGreater(diag["boundary_logits"].grad.abs().sum().item(), 0.)
        self.assertEqual(diag["selection_loss"].grad.item(), 1.)
        self.assertIsNone(diag["boundary_times"].grad)
        self.assertTrue(all(value.grad is None for value in source_tensors))
        self.assertTrue(all(not value.requires_grad for value in vars(labels).values() if isinstance(value, torch.Tensor)))

    def test_invalid_prediction_padding_nan_and_stale_mapping_are_rejected_or_masked(self):
        diag = diagnostics()
        diag["state_valid"][0, 1] = False
        diag["transition_valid"][0, 1] = False
        labels = mapped(diag)
        locator = torch.tensor([[0., float("nan"), 0., 0.]] * 2, requires_grad=True)
        effect = torch.tensor([[0., float("nan"), 0.]] * 2, requires_grad=True)
        losses = auxiliary_supervision_losses(locator, effect, diag, labels, query_valid=torch.ones(2, dtype=torch.bool),
                                             effect_valid=diag["transition_valid"].expand(2, -1))
        self.assertTrue(all(torch.isfinite(x) for x in losses.values()))
        sum(losses.values()).backward()
        self.assertTrue(torch.isfinite(locator.grad).all())
        self.assertTrue(torch.isfinite(effect.grad).all())
        changed = dict(diag, boundary_times=torch.tensor([0., .7, 2., 3.]))
        with self.assertRaisesRegex(ValueError, "different predicted time windows"):
            auxiliary_supervision_losses(locator, effect, changed, labels, query_valid=torch.ones(2, dtype=torch.bool),
                                         effect_valid=torch.ones(2, 3, dtype=torch.bool))
        diag["state_valid"][:] = False
        diag["transition_valid"][:] = False
        labels = mapped(diag)
        losses = auxiliary_supervision_losses(locator, effect, diag, labels, query_valid=torch.ones(2, dtype=torch.bool),
                                             effect_valid=torch.zeros(2, 3, dtype=torch.bool))
        self.assertEqual(losses["locator"].item(), 0.)
        self.assertEqual(losses["match"].item(), 0.)

    def test_label_changes_cannot_change_real_structure_forward_context(self):
        torch.manual_seed(3)
        encoder = OrderedPromptStructureEncoder(dim=8, heads=2, local_layers=1, alternating_pairs=1).eval()
        class FixedGate(nn.Module):
            def forward(self, context, **kwargs):
                gate = torch.ones(len(context), device=context.device)
                return {"gate": gate, "expected_nonzero": gate * .8}
        encoder.selector = FixedGate()
        class NoInternalBoundary(nn.Module):
            def forward(self, features):
                return features.new_full((len(features), 1), -8.)
        encoder.boundary_head = NoInternalBoundary()
        tokens = SimpleNamespace(
            chunks=[torch.randn(3, 8), torch.randn(3, 8), torch.randn(2, 8)],
            modality_ids=[torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]), torch.tensor([0, 1])],
            token_times=[torch.tensor([0., 0., .2]), torch.tensor([1., 1., 1.2]), torch.tensor([3., 3.])],
            action_indices=[torch.tensor([-1, -1, 0]), torch.tensor([-1, -1, 1]), torch.tensor([-1, -1])],
            action_times=torch.tensor([.2, 1.2]), terminal_chunk_index=2)
        before = encoder.forward_tokens(tokens)
        memory = before.structure.memory.detach().clone()
        boundaries = before.diagnostics["boundary_times"].clone()
        source = replace(sidecar(), prompt_transition_windows=torch.tensor([[0., 3.]]),
                         transition_confidence=torch.ones(1), effect_targets=torch.zeros(2, 1),
                         effect_weights=torch.ones(2, 1), transition_state_pairs=torch.tensor([[0, 2]]))
        labels_a = mapped(before.diagnostics, source)
        labels_b = mapped(before.diagnostics, replace(source, effect_targets=torch.ones(2, 1)))
        after = encoder.forward_tokens(tokens)
        torch.testing.assert_close(before.structure.memory, memory, atol=0, rtol=0)
        torch.testing.assert_close(after.structure.memory, memory, atol=0, rtol=0)
        torch.testing.assert_close(before.diagnostics["boundary_times"], boundaries, atol=0, rtol=0)
        torch.testing.assert_close(after.diagnostics["boundary_times"], boundaries, atol=0, rtol=0)
        self.assertEqual(labels_a.effect_targets.shape, labels_b.effect_targets.shape)
        self.assertTrue((labels_a.effect_weights > 0).all())
        self.assertTrue((labels_b.effect_targets != labels_a.effect_targets).all())


if __name__ == "__main__":
    unittest.main()
