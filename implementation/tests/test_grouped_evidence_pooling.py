"""Original serial evidence attention versus independent grouped readouts."""
from contextlib import nullcontext
from copy import deepcopy
import unittest

import torch

from tsbpp.prompt_structure import OrderedPromptStructureEncoder


def original_layer(layer, queries, keys, values, log_gate):
    bias = log_gate.unsqueeze(0).expand(queries.shape[0], -1).to(queries.dtype)
    read, _ = layer.attention(layer.query_norm(queries).unsqueeze(0), keys.unsqueeze(0),
                             values.unsqueeze(0), attn_mask=bias, need_weights=False)
    result = queries + read[0]
    return layer.output_norm(result + layer.ff(layer.ff_norm(result)))


def original_read(queries, layers, local, gate, masks, positions):
    outputs, valid = [], []
    for mask, position in zip(masks, positions):
        keep = mask & (gate > 0)
        if not keep.any():
            outputs.append(queries * 0 + local.reshape(-1)[:0].sum() + gate[:0].sum())
            valid.append(False)
            continue
        keys, values = local[keep] + position[keep], gate[keep, None] * local[keep]
        result = queries
        for layer in layers:
            result = original_layer(layer, result, keys, values, gate[keep].float().log())
        outputs.append(result)
        valid.append(True)
    return torch.stack(outputs), torch.tensor(valid, device=local.device)


class GroupedEvidencePoolingTests(unittest.TestCase):
    def check_route(self, device, dtype, transition):
        torch.manual_seed(173)
        serial = OrderedPromptStructureEncoder(dim=32, heads=4, interaction_queries=3,
            local_layers=1, alternating_pairs=1).to(device=device, dtype=dtype)
        grouped = deepcopy(serial)
        base = [torch.randn(3 if transition else 1, 32, device=device, dtype=dtype),
                torch.randn(9, 32, device=device, dtype=dtype),
                torch.tensor([.5, .2, 0, .8, .1, .6, .3, .9, .4], device=device, dtype=dtype),
                torch.randn(6, 9, 32, device=device, dtype=dtype)]
        inputs = [[value.detach().clone().requires_grad_() for value in base] for _ in range(2)]
        masks = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0],
                              [1, 1, 1, 1, 0, 0, 0, 0, 0],
                              [0, 0, 0, 0, 0, 1, 1, 1, 0],
                              [0, 0, 1, 0, 0, 0, 0, 0, 0],
                              [1, 0, 0, 0, 0, 0, 0, 0, 1],
                              [0, 0, 0, 1, 1, 0, 0, 0, 1]], device=device, dtype=torch.bool)
        layers = [list(model.transition_pool) if transition else [model.state_pool]
                  for model in (serial, grouped)]
        weight = torch.randn(6, len(base[0]), 32, device=device, dtype=dtype)
        results = []
        for index in range(2):
            queries, local, gate, positions = inputs[index]
            context = torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()
            with context:
                if index == 0:
                    output, valid = original_read(queries, layers[index], local, gate,
                                                  list(masks), list(positions))
                else:
                    selected_positions = [position[mask & (gate > 0)]
                                          for position, mask in zip(positions, masks)]
                    output, valid = grouped._read_grouped(queries, layers[index], local, gate,
                                                          list(masks), selected_positions)
                loss = (output * weight).square().mean()
            loss.backward()
            results.append((output, valid, loss))
        tolerance = dict(atol=2e-2, rtol=2e-2) if device == 'cuda' else dict(atol=1e-10, rtol=1e-10)
        for first, second in zip(results[0], results[1]):
            torch.testing.assert_close(first, second, **tolerance)
        self.assertEqual(results[1][1].tolist(), [False, True, True, False, True, True])
        for index, (first, second) in enumerate(zip(inputs[0], inputs[1])):
            gradient_tolerance = tolerance
            if device == 'cpu' and index == 2:
                # The unchanged original formula casts log-gate to FP32 even
                # for double inputs; its gradient is subject to FP32 rounding.
                epsilon = 8 * torch.finfo(torch.float32).eps
                gradient_tolerance = dict(rtol=epsilon, atol=epsilon * float(first.grad.abs().max()))
            torch.testing.assert_close(first.grad, second.grad, **gradient_tolerance)
        params = [[parameter for layer in route for parameter in layer.parameters()] + [inputs[index][0]]
                  for index, route in enumerate(layers)]
        for first, second in zip(*params):
            torch.testing.assert_close(first.grad, second.grad, **tolerance)
        for route in params:
            optimizer = torch.optim.AdamW(route, lr=3e-4, betas=(.95, .999), weight_decay=1e-6)
            torch.nn.utils.clip_grad_norm_(route, .3)
            optimizer.step()
        update_tolerance = dict(atol=3e-4, rtol=2e-2) if device == 'cuda' else dict(atol=1e-10, rtol=1e-10)
        for first, second in zip(*params):
            torch.testing.assert_close(first, second, **update_tolerance)

    def test_double_state_and_transition(self):
        for transition in (False, True):
            with self.subTest(transition=transition):
                self.check_route('cpu', torch.float64, transition)

    def test_all_empty_has_no_attention_or_position_contribution(self):
        model = OrderedPromptStructureEncoder(dim=16, heads=2, local_layers=1, alternating_pairs=1).double()
        queries = torch.randn(1, 16, dtype=torch.float64, requires_grad=True)
        local = torch.randn(5, 16, dtype=torch.float64, requires_grad=True)
        gate = torch.zeros(5, dtype=torch.float64, requires_grad=True)
        positions = torch.randn(3, 5, 16, dtype=torch.float64, requires_grad=True)
        masks = torch.ones(3, 5, dtype=torch.bool)
        selected = [position[mask & (gate > 0)] for position, mask in zip(positions, masks)]
        output, valid = model._read_grouped(queries, [model.state_pool], local, gate, list(masks), selected)
        self.assertFalse(bool(valid.any()))
        self.assertEqual(int(torch.count_nonzero(output)), 0)
        output.sum().backward()
        for value in (queries, local, gate):
            self.assertIsNotNone(value.grad)
            self.assertEqual(int(torch.count_nonzero(value.grad)), 0)
        self.assertIsNone(positions.grad)
        self.assertTrue(all(parameter.grad is None for parameter in model.state_pool.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), 'Actual CUDA is required')
    def test_cuda_bf16_state_and_transition(self):
        for transition in (False, True):
            with self.subTest(transition=transition):
                self.check_route('cuda', torch.float32, transition)


if __name__ == '__main__':
    unittest.main()
