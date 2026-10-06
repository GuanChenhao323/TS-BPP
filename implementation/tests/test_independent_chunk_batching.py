"""Independent chunk batching retains the serial VGGT computation."""
from contextlib import nullcontext
import copy
import unittest

import torch

from tsbpp.selection import AlternatingChunkGlobalEncoder


def serial_forward(module, chunks):
    payload = []
    for chunk in chunks:
        value = chunk.unsqueeze(0)
        for block in module.local:
            value = module._apply_block(block, value)
        payload.append(value[0])
    context = payload
    lengths = [len(value) for value in payload]
    for chunk_block, global_block in zip(module.chunk, module.global_blocks):
        context = [module._apply_block(chunk_block, value.unsqueeze(0))[0]
                   for value in context]
        joined = module._apply_block(global_block, torch.cat(context).unsqueeze(0))[0]
        context = list(joined.split(lengths))
    return torch.cat(payload), torch.cat(context)


class IndependentChunkBatchingTests(unittest.TestCase):
    def compare(self, device, checkpointed, bf16):
        torch.manual_seed(73)
        first = AlternatingChunkGlobalEncoder(16, 4, 2, 3, checkpointed).to(device)
        if not bf16:
            first.double()
        second = copy.deepcopy(first)
        dtype = torch.float32 if bf16 else torch.float64
        inputs = [torch.randn(length, 16, dtype=dtype, device=device)
                  for length in (5, 3, 5, 1, 3)]
        original = [value.clone().requires_grad_() for value in inputs]
        grouped = [value.clone().requires_grad_() for value in inputs]
        factory = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if bf16 else nullcontext
        rng_before = torch.get_rng_state().clone()
        with factory():
            expected = serial_forward(first, original)
            actual = second(grouped)
        self.assertTrue(torch.equal(rng_before, torch.get_rng_state()))
        tol = dict(atol=2e-2, rtol=2e-2) if bf16 else dict(atol=1e-10, rtol=1e-10)
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, **tol)
        sum(value.square().mean() for value in expected).backward()
        sum(value.square().mean() for value in actual).backward()
        for left, right in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(left.grad, right.grad, **tol)
        for left, right in zip(original, grouped):
            torch.testing.assert_close(left.grad, right.grad, **tol)
        for model in (first, second):
            torch.nn.utils.clip_grad_norm_(model.parameters(), .3)
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
            optimizer.step()
        update_tol = dict(atol=3e-4, rtol=2e-2) if bf16 else tol
        for left, right in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(left, right, **update_tol)

    def test_double_ragged_uncheckpointed(self):
        self.compare("cpu", False, False)

    def test_double_ragged_checkpointed(self):
        self.compare("cpu", True, False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_bf16_ragged_checkpointed(self):
        self.compare("cuda", True, True)


if __name__ == "__main__":
    unittest.main()

