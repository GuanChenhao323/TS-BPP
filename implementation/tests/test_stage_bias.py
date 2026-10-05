"""Compare against the actual upstream decoder, including variable-length rows."""

import importlib.util
from pathlib import Path
import unittest

import torch

from tsbpp.stage_lookup import StageAwarePromptLookup, build_stage_bias
from tsbpp.types import PromptStructure, TokenType


def native_decoder():
    source = Path(__file__).resolve().parents[3] / "BPP/behavior_prompting/train_network/model/common/transformer_decoder_with_attention.py"
    spec = importlib.util.spec_from_file_location("bpp_attention_for_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    layer = module.TransformerDecoderLayerWithAttn(
        d_model=8, nhead=2, dim_feedforward=16, dropout=0,
        activation="gelu", batch_first=True, norm_first=True,
    )
    return module.TransformerDecoderWithAttn(layer, num_layers=2).eval()


def structure(memory):
    return PromptStructure(
        memory=memory,
        token_type=torch.tensor([[TokenType.SINK, TokenType.STATE, TokenType.TRANSITION,
                                  TokenType.TRANSITION, TokenType.STATE, TokenType.PADDING]]),
        token_transition_id=torch.tensor([[-1, -1, 0, 1, -1, -1]]),
        memory_key_padding_mask=torch.tensor([[False, False, False, False, False, True]]),
    )


class StageBiasTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.decoder = native_decoder()
        self.query = torch.randn(2, 3, 8)
        self.structure = structure(torch.randn(1, 6, 8))

    def test_token_mapping_shape_and_neutral_state_sink(self):
        s = self.structure
        result = build_stage_bias(torch.tensor([[0.9, 0.1], [0.2, 0.8]]), s.token_type,
                                  s.token_transition_id, s.memory_key_padding_mask,
                                  num_heads=2, num_queries=3)
        self.assertEqual(result.attention_mask.shape, (4, 3, 6))
        self.assertTrue(torch.equal(result.attention_mask[:, :, [0, 1, 4]], torch.zeros(4, 3, 3)))
        self.assertTrue(torch.isneginf(result.attention_mask[:, :, 5]).all())
        self.assertGreater(float(result.attention_mask[0, 0, 2]), float(result.attention_mask[0, 0, 3]))
        self.assertLess(float(result.attention_mask[2, 0, 2]), float(result.attention_mask[2, 0, 3]))

    def test_zero_strength_matches_native_decoder_and_preserves_query_position(self):
        lookup = StageAwarePromptLookup(self.decoder, 2, strength=0)
        position = torch.randn(1, 3, 8)
        result = lookup(self.query, self.structure, torch.tensor([[0.9, 0.1], [0.2, 0.8]]),
                        query_position=position, need_weights=True)
        expected, weights = self.decoder(
            self.query + position, self.structure.memory.expand(2, -1, -1),
            memory_key_padding_mask=self.structure.memory_key_padding_mask.expand(2, -1),
            need_weights=True,
        )
        torch.testing.assert_close(result.tokens, expected)
        torch.testing.assert_close(result.attention_weights, weights)

    def test_increasing_transition_bias_increases_first_layer_attention(self):
        lookup = StageAwarePromptLookup(self.decoder, 2)
        low = lookup(self.query[:1], self.structure, torch.tensor([[0.1, 0.9]]), need_weights=True)
        high = lookup(self.query[:1], self.structure, torch.tensor([[0.9, 0.1]]), need_weights=True)
        self.assertTrue((high.attention_weights[0, :, :, :, 2] > low.attention_weights[0, :, :, :, 2]).all())
        self.assertTrue((high.attention_weights[..., 5] == 0).all())

    def test_mixed_length_batch_matches_independent_unpadded_rows(self):
        memory = self.structure.memory.expand(2, -1, -1).clone()
        types = self.structure.token_type.expand(2, -1).clone()
        ids = self.structure.token_transition_id.expand(2, -1).clone()
        padding = self.structure.memory_key_padding_mask.expand(2, -1).clone()
        padding[0, 3:] = True
        memory[0, 3:] = float("nan")
        s = PromptStructure(memory, types, ids, padding)
        lookup = StageAwarePromptLookup(self.decoder, 2)
        beta = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
        batched = lookup(self.query, s, beta, need_weights=True)
        for row, length in ((0, 3), (1, 5)):
            single = PromptStructure(memory[row:row + 1, :length], types[row:row + 1, :length],
                                     ids[row:row + 1, :length], padding[row:row + 1, :length])
            expected = lookup(self.query[row:row + 1], single, beta[row:row + 1], need_weights=True)
            torch.testing.assert_close(batched.tokens[row:row + 1], expected.tokens)
            torch.testing.assert_close(batched.attention_weights[:, row:row + 1, ..., :length], expected.attention_weights)

    def test_all_padding_and_inactive_rows_are_unknown_without_nan(self):
        memory = self.structure.memory.expand(2, -1, -1).clone()
        padding = self.structure.memory_key_padding_mask.expand(2, -1).clone()
        padding[0] = True
        memory[0] = float("nan")
        s = PromptStructure(memory, self.structure.token_type.expand(2, -1),
                            self.structure.token_transition_id.expand(2, -1), padding)
        lookup = StageAwarePromptLookup(self.decoder, 2)
        result = lookup(self.query, s, torch.tensor([[0.9, 0.1], [0.2, 0.8]]),
                        active_mask=torch.tensor([True, False]), need_weights=True)
        self.assertFalse(result.valid_rows.any())
        self.assertTrue(torch.equal(result.tokens, torch.zeros_like(self.query)))
        self.assertTrue(torch.isfinite(result.attention_weights).all())
        mixed = lookup(self.query, s, torch.tensor([[0.9, 0.1], [0.2, 0.8]]), need_weights=True)
        self.assertEqual(mixed.valid_rows.tolist(), [False, True])
        self.assertTrue(torch.isfinite(mixed.tokens).all())

    def test_actor_stops_beta_gradient_but_preserves_memory_gradient(self):
        self.structure.memory.requires_grad_()
        beta = torch.tensor([[0.9, 0.1], [0.2, 0.8]], requires_grad=True)
        lookup = StageAwarePromptLookup(self.decoder, 2)
        result = lookup(self.query, self.structure, beta)
        result.tokens.square().mean().backward()
        self.assertIsNone(beta.grad)
        self.assertGreater(float(self.structure.memory.grad[:, :5].abs().sum()), 0)
        self.assertTrue((self.structure.memory.grad[:, 5] == 0).all())

    def test_states_and_sinks_cannot_replace_missing_transition_evidence(self):
        self.structure.memory_key_padding_mask[:, 2:4] = True
        result = StageAwarePromptLookup(self.decoder, 2)(
            self.query[:1], self.structure, torch.tensor([[0.9, 0.1]]))
        self.assertEqual(result.valid_rows.tolist(), [False])
        self.assertTrue(torch.isfinite(result.tokens).all())


if __name__ == "__main__":
    unittest.main()
