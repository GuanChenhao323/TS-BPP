"""Synthetic checks of evidence routing; no simulator, labels, or model weights."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from behavior_prompting.train_network.model.common.transformer_decoder_with_attention import (
    TransformerDecoderLayerWithAttn, TransformerDecoderWithAttn,
)
from tsbpp.prompt_structure import (
    ACTION, PROPRIO, VISION, OrderedPromptStructureEncoder,
    pad_structure_encodings, predicted_boundaries,
)
from tsbpp.stage_lookup import StageAwarePromptLookup
from tsbpp.types import PromptStructure, TokenType


class FixedSelector(nn.Module):
    def __init__(self, gate=1.0):
        super().__init__()
        self.gate = gate

    def forward(self, context, *, generator=None):
        gate = torch.as_tensor(self.gate, device=context.device, dtype=context.dtype).expand(len(context))
        return {"gate": gate, "expected_nonzero": torch.full_like(gate, 0.5),
                "log_alpha": torch.zeros_like(gate)}


class FixedBoundary(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.register_buffer("logits", torch.tensor(logits, dtype=torch.float32))

    def forward(self, features):
        if len(features) != len(self.logits):
            raise ValueError("Test head/action length mismatch")
        return self.logits.to(features).unsqueeze(-1)


class IdentityPaths(nn.Module):
    def __init__(self):
        super().__init__()
        self.context_offset = 0.0

    def forward(self, chunks):
        local = torch.cat(chunks)
        return local, local + self.context_offset


def prompt():
    chunks, modalities, times, actions = [], [], [], []
    for i in range(3):
        chunks.append(torch.randn(4, 8))
        modalities.append(torch.tensor([VISION, PROPRIO, ACTION, ACTION]))
        times.append(torch.tensor([i / 2, i / 2, i / 2, i / 2 + 0.25], dtype=torch.float64))
        actions.append(torch.tensor([-1, -1, 2 * i, 2 * i + 1]))
    chunks.append(torch.randn(2, 8))
    modalities.append(torch.tensor([VISION, PROPRIO]))
    times.append(torch.tensor([1.5, 1.5], dtype=torch.float64))
    actions.append(torch.tensor([-1, -1]))
    return SimpleNamespace(chunks=chunks, modality_ids=modalities, token_times=times,
                           action_indices=actions, action_times=torch.arange(6, dtype=torch.float64) / 4,
                           terminal_chunk_index=3)


def encoder(*, fixed=True):
    model = OrderedPromptStructureEncoder(dim=8, heads=2, local_layers=1, alternating_pairs=1,
                                          state_pre_seconds=0.05, state_post_seconds=0.05)
    if fixed:
        model.encoder = IdentityPaths()
        model.selector = FixedSelector()
        model.boundary_head = FixedBoundary([-8] * 6)
    return model.eval()


def lookup():
    layer = TransformerDecoderLayerWithAttn(8, 2, dim_feedforward=16, dropout=0,
                                            activation="gelu", batch_first=True, norm_first=True)
    return StageAwarePromptLookup(TransformerDecoderWithAttn(layer, 1).eval(), num_heads=2)


class PromptStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(7)

    def test_peaks_use_real_seconds_separation_and_detach(self):
        times = torch.arange(8, dtype=torch.float64) / 4
        logits = torch.tensor([-8., -8., 3., -8., 4., -8., -8., 2.], requires_grad=True)
        boundaries, indices = predicted_boundaries(logits, times, times[0], times.new_tensor(2.),
            threshold=0.5, min_interval=0.6, candidate_state_support=torch.ones(8, dtype=torch.bool),
            endpoint_state_support=torch.ones(2, dtype=torch.bool))
        self.assertEqual(indices.tolist(), [4, 7])
        self.assertEqual(boundaries.tolist(), [0., 1., 1.75, 2.])
        self.assertFalse(boundaries.requires_grad)

    def test_ordered_memory_states_and_transition_mapping(self):
        model = encoder()
        model.boundary_head = FixedBoundary([-8, -8, 8, -8, 7, -8])
        result = model.forward_tokens(prompt())
        structure, diag = result.structure, result.diagnostics
        self.assertEqual(diag["boundary_times"].tolist(), [0., 0.5, 1., 1.5])
        self.assertEqual(structure.states.shape, (1, 4, 8))
        self.assertEqual(structure.transition_tokens.shape, (1, 3, 8, 8))
        self.assertEqual(structure.memory.shape, (1, 28, 8))
        self.assertTrue(diag["state_valid"].all())
        self.assertTrue(diag["transition_valid"].all())
        for i in range(3):
            self.assertEqual(int(structure.token_type[0, 9 * i]), TokenType.STATE)
            self.assertEqual(structure.token_transition_id[0, 9 * i + 1:9 * i + 9].tolist(), [i] * 8)
        self.assertEqual(int(structure.token_transition_id[0, -1]), -1)
        self.assertTrue(torch.isfinite(diag["selection_loss"]))

    def test_endpoint_near_peaks_require_actual_actions_and_state_evidence(self):
        times = torch.tensor([0., .05, .1, .15], dtype=torch.float64)
        logits = torch.tensor([-8., -8., -8., 8.])
        supported = torch.ones(4, dtype=torch.bool)
        endpoints = torch.ones(2, dtype=torch.bool)
        boundaries, indices = predicted_boundaries(logits, times, times[0], times.new_tensor(.2),
            threshold=.5, min_interval=.2, candidate_state_support=supported,
            endpoint_state_support=endpoints)
        self.assertEqual(indices.tolist(), [3])
        self.assertEqual(boundaries.tolist(), [0., .15, .2])
        supported[-1] = False
        _, rejected = predicted_boundaries(logits, times, times[0], times.new_tensor(.2),
            threshold=.5, min_interval=.2, candidate_state_support=supported,
            endpoint_state_support=endpoints)
        self.assertFalse(rejected.numel())

    def test_train_and_eval_both_use_predicted_boundaries(self):
        model, tokens = encoder(), prompt()
        model.boundary_head = FixedBoundary([-8, -8, 8, -8, 7, -8])
        model.train()
        train = model.forward_tokens(tokens)
        model.eval()
        evaluation = model.forward_tokens(tokens)
        torch.testing.assert_close(train.diagnostics["boundary_times"], evaluation.diagnostics["boundary_times"])
        model.boundary_head = FixedBoundary([-8] * 6)
        self.assertEqual(model.forward_tokens(tokens).structure.states.shape[1], 2)

    def test_memory_type_and_order_preserve_matching_head_content(self):
        model, tokens = encoder(), prompt()
        model.boundary_head = FixedBoundary([-8, -8, 8, -8, 7, -8])
        with torch.no_grad():
            model.memory_type_embedding.weight[TokenType.STATE].fill_(0.125)
            model.memory_type_embedding.weight[TokenType.TRANSITION].fill_(-0.25)
        result = model.forward_tokens(tokens)
        structure = result.structure
        expected_nodes = [0] + [1] * 8 + [2] + [3] * 8 + [4] + [5] * 8 + [6]
        self.assertEqual(result.diagnostics["memory_node_indices"].tolist(), [expected_nodes])
        content = torch.cat([part for i in range(3) for part in
                             (structure.states[0, i:i + 1], structure.transition_tokens[0, i])]
                            + [structure.states[0, -1:]])
        angles = torch.tensor(expected_nodes)[:, None] * torch.tensor([1., 0.1, 0.01, 0.001])
        order = torch.stack((angles.sin(), angles.cos()), -1).flatten(-2)
        type_values = torch.where(structure.token_type[0] == TokenType.STATE, 0.125, -0.25)
        torch.testing.assert_close(structure.memory[0], content + order + type_values[:, None])
        # A memory-only type perturbation must not change locator/verifier content.
        with torch.no_grad():
            model.memory_type_embedding.weight[TokenType.STATE] += 1
        changed = model.forward_tokens(tokens).structure
        torch.testing.assert_close(changed.states, structure.states, rtol=0, atol=0)
        torch.testing.assert_close(changed.transition_tokens, structure.transition_tokens, rtol=0, atol=0)
        state_rows = structure.token_type[0] == TokenType.STATE
        torch.testing.assert_close(changed.memory[0, state_rows], structure.memory[0, state_rows] + 1)
        torch.testing.assert_close(changed.memory[0, ~state_rows], structure.memory[0, ~state_rows], rtol=0, atol=0)

    def test_position_encoding_has_no_learned_node_table_limit(self):
        model = encoder()
        with torch.no_grad():
            model.memory_type_embedding.weight.zero_()
        nodes = torch.tensor([0, 1, 100_000, 100_001, 100_001])
        kinds = torch.tensor([TokenType.STATE, TokenType.TRANSITION,
                              TokenType.STATE, TokenType.TRANSITION, TokenType.TRANSITION])
        padding = torch.tensor([False, False, False, False, True])
        memory = torch.zeros(5, 8, dtype=torch.bfloat16)
        result = model._position_memory(memory, kinds, nodes, padding)
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(result).all())
        self.assertFalse(torch.equal(result[2], result[3]))
        torch.testing.assert_close(result[0].float(), torch.tensor([0., 1.] * 4))
        self.assertEqual(float(result[-1].detach().abs().sum()), 0)
        # Position depends on the structural slot, not array length or a fraction
        # of the complete prompt; appending nodes cannot renormalize earlier ones.
        short = model._position_memory(memory[:3], kinds[:3], nodes[:3], padding[:3])
        torch.testing.assert_close(short, result[:3], rtol=0, atol=0)

    def test_all_zero_gates_are_invalid_without_query_or_context_fallback(self):
        model, tokens = encoder(), prompt()
        model.selector = FixedSelector(0.0)
        result = model.forward_tokens(tokens)
        self.assertFalse(result.diagnostics["state_valid"].any())
        self.assertFalse(result.diagnostics["transition_valid"].any())
        self.assertTrue(result.structure.memory_key_padding_mask.all())
        self.assertTrue(torch.equal(result.structure.memory, torch.zeros_like(result.structure.memory)))
        actor = lookup()(torch.randn(1, 2, 8), result.structure, torch.ones(1, 1))
        self.assertFalse(actor.valid_rows.any())
        self.assertTrue(torch.isfinite(actor.tokens).all())
        result.structure.memory.sum().backward()
        self.assertEqual(float(model.memory_type_embedding.weight.grad.abs().sum()), 0)

    def test_terminal_state_requires_selected_independent_terminal_evidence(self):
        model, tokens = encoder(), prompt()
        gates = torch.ones(14); gates[-2:] = 0
        model.selector = FixedSelector(gates)
        result = model.forward_tokens(tokens)
        self.assertFalse(bool(result.diagnostics["state_valid"][0, -1]))
        self.assertTrue(bool(result.diagnostics["transition_valid"][0, -1]))
        self.assertTrue(torch.equal(result.structure.memory[:, -1], torch.zeros_like(result.structure.memory[:, -1])))
        model.selector = FixedSelector()
        for name in ("chunks", "modality_ids", "token_times", "action_indices"):
            setattr(tokens, name, getattr(tokens, name)[:-1])
        tokens.terminal_chunk_index = None
        missing = model.forward_tokens(tokens)
        self.assertFalse(missing.diagnostics["terminal_observation_present"])
        self.assertFalse(bool(missing.diagnostics["state_valid"][0, -1]))

    def test_context_cannot_bypass_fixed_gate_or_boundary_decisions(self):
        model, tokens = encoder(), prompt()
        first = model.forward_tokens(tokens).structure.memory
        model.encoder.context_offset = 1000.0
        second = model.forward_tokens(tokens).structure.memory
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_unselected_payload_does_not_enter_keys_or_values(self):
        model, tokens = encoder(), prompt()
        gates = torch.ones(14); gates[6] = 0
        model.selector = FixedSelector(gates)
        first = model.forward_tokens(tokens).structure.memory
        tokens.chunks[1][2] += 1000
        second = model.forward_tokens(tokens).structure.memory
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_interaction_preserves_selected_interior_sequence_evidence(self):
        model, tokens = encoder(), prompt()
        first = model.forward_tokens(tokens).structure
        tokens.chunks[1][2] = torch.randn(8) * 3
        second = model.forward_tokens(tokens).structure
        torch.testing.assert_close(first.states, second.states)
        self.assertFalse(torch.allclose(first.transition_tokens, second.transition_tokens))

    def test_actor_gradient_reaches_payload_and_gate_not_discrete_boundary(self):
        model, tokens = encoder(fixed=False), prompt()
        for chunk in tokens.chunks:
            chunk.requires_grad_()
        result = model.forward_tokens(tokens)
        gate = result.diagnostics["gate"]
        gate.retain_grad()
        query = torch.randn(1, 2, 8)
        beta = torch.ones(1, result.structure.transition_tokens.shape[1])
        output = lookup()(query, result.structure, beta)
        (output.tokens * torch.randn_like(output.tokens)).sum().backward()
        self.assertGreater(sum(float(x.grad.abs().sum()) for x in tokens.chunks), 0)
        self.assertGreater(float(gate.grad.abs().sum()), 0)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.selector.parameters() if p.grad is not None), 0)
        self.assertGreater(float(model.memory_type_embedding.weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in model.boundary_head.parameters()))
        model.zero_grad(set_to_none=True)
        supervised = model.forward_tokens(tokens).diagnostics["boundary_logits"]
        supervised.square().sum().backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.boundary_head.parameters() if p.grad is not None), 0)

    def test_variable_stage_padding_matches_independent_native_lookup(self):
        model, tokens = encoder(), prompt()
        one = model.forward_tokens(tokens)
        model.boundary_head = FixedBoundary([-8, -8, 8, -8, 7, -8])
        three = model.forward_tokens(tokens)
        batched = pad_structure_encodings([one, three])
        self.assertEqual(batched.structure.transition_tokens.shape, (2, 3, 8, 8))
        self.assertEqual(batched.diagnostics["transition_valid"].tolist(), [[True, False, False], [True, True, True]])
        self.assertEqual(batched.diagnostics["memory_node_indices"][0, :10].tolist(), [0] + [1] * 8 + [2])
        self.assertTrue((batched.diagnostics["memory_node_indices"][0, 10:] == -1).all())
        memory = batched.structure.memory.clone()
        memory[batched.structure.memory_key_padding_mask] = float("nan")
        poisoned = PromptStructure(memory, batched.structure.token_type, batched.structure.token_transition_id,
                                    batched.structure.memory_key_padding_mask)
        actor, query = lookup(), torch.randn(2, 2, 8)
        beta = torch.tensor([[1., 0., 0.], [0.2, 0.3, 0.5]])
        output = actor(query, poisoned, beta)
        self.assertTrue(torch.isfinite(output.tokens).all())
        for row, result in enumerate((one, three)):
            expected = actor(query[row:row + 1], result.structure, beta[row:row + 1])
            torch.testing.assert_close(output.tokens[row:row + 1], expected.tokens)

    def test_forward_batch_matches_independent_unpadded_encoding(self):
        model = encoder(fixed=False)
        prompts = [prompt(), prompt()]
        singles = [model.forward_tokens(x) for x in prompts]
        batched = model.forward_batch(prompts)
        for row, single in enumerate(singles):
            length = single.structure.memory.shape[1]
            torch.testing.assert_close(batched.structure.memory[row:row + 1, :length], single.structure.memory)
            self.assertTrue(batched.structure.memory_key_padding_mask[row, length:].all())
        torch.testing.assert_close(batched.diagnostics["selection_loss"],
                                   torch.stack([x.diagnostics["selection_loss"] for x in singles]).mean())

    def test_invalid_action_metadata_or_fake_terminal_is_rejected(self):
        model, tokens = encoder(), prompt()
        tokens.action_indices[1][2] = 0
        with self.assertRaisesRegex(ValueError, "exactly once"):
            model.forward_tokens(tokens)
        tokens = prompt()
        tokens.token_times[1][2] += 0.01
        with self.assertRaisesRegex(ValueError, "disagree"):
            model.forward_tokens(tokens)
        tokens = prompt()
        tokens.terminal_chunk_index = 1
        with self.assertRaisesRegex(ValueError, "independent final"):
            model.forward_tokens(tokens)

    def test_boundary_feasibility_uses_actual_nonexclusive_readout_support(self):
        model, tokens = encoder(), prompt()
        tokens.token_times = [x * 2 for x in tokens.token_times]
        tokens.action_times = tokens.action_times * 2
        tokens.source_ids = [torch.tensor([0, 1, -1, -1]) for _ in range(3)] + [torch.tensor([0, 1])]
        tokens.source_names = ("camera", "proprio")
        model.boundary_head = FixedBoundary([-8, 8, -8, -8, 8, -8])
        fixed = model.forward_tokens(tokens)
        model.state_window_mode = "nearest_observed"
        observed = model.forward_tokens(tokens)
        for key in ("boundary_logits", "gate", "local_payload", "selector_context"):
            torch.testing.assert_close(fixed.diagnostics[key], observed.diagnostics[key], rtol=0, atol=0)
        self.assertEqual(fixed.diagnostics["boundary_times"].tolist(), [0., 2., 3.])
        self.assertEqual(observed.diagnostics["boundary_times"].tolist(), [0., .5, 2., 3.])
        self.assertTrue(fixed.diagnostics["state_valid"].all())
        self.assertEqual(observed.diagnostics["state_valid"].tolist(), [[True, True, True, True]])
        self.assertEqual(observed.diagnostics["postselection_path_to_terminal"].tolist(), [True] * 4)
        # The .5 prototype reads actual observations at 0 and 1, never a
        # manufactured observation at the predicted anchor.
        torch.testing.assert_close(observed.diagnostics["state_selected_time_bounds"][1],
                                   torch.tensor([0., 1.], dtype=torch.float64))
        self.assertEqual(float(observed.diagnostics["boundary_times"][1]), .5)
        self.assertTrue((observed.diagnostics['transition_action_support_counts'] > 0).all())

        gates = torch.ones(14); gates[4:6] = 0
        model.selector = FixedSelector(gates)
        gated = model.forward_tokens(tokens)
        self.assertTrue(gated.diagnostics["source_path_to_terminal"][0])
        self.assertTrue(gated.diagnostics["state_valid"][0, 1])
        torch.testing.assert_close(gated.diagnostics["state_selected_time_bounds"][1],
                                   torch.tensor([0., 0.], dtype=torch.float64))
        model.selector = FixedSelector(0.)
        empty = model.forward_tokens(tokens)
        self.assertFalse(empty.diagnostics['state_valid'].any())
        self.assertEqual(empty.diagnostics['boundary_times'].tolist(), [0., 3.])

    def test_nearest_mode_rejects_unknown_sources_before_encoding(self):
        model = encoder()
        model.state_window_mode = "nearest_observed"
        with self.assertRaisesRegex(ValueError, "explicit per-camera"):
            model.forward_tokens(prompt())


if __name__ == "__main__":
    unittest.main()
