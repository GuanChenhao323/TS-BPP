"""Actual vendored VGGT execution/gradient checks on small CPU tensors."""
import copy
import unittest

import torch

from tsbpp.selection import AlternatingChunkGlobalEncoder
from tsbpp.vendor.vggt_layers.block import Block
from tsbpp.vendor.vggt_layers.layer_scale import LayerScale


class VGGTEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_eight_official_blocks_and_layerscales_execute_and_train(self):
        torch.manual_seed(27)
        model = AlternatingChunkGlobalEncoder(dim=32, heads=8)
        blocks = {name: module for name, module in model.named_modules() if isinstance(module, Block)}
        self.assertEqual(len(blocks), 8)
        calls = set()
        handles = [module.register_forward_hook(lambda m, args, out, key=name: calls.add(key))
                   for name, module in blocks.items()]
        for block in blocks.values():
            for scale in (block.ls1, block.ls2):
                self.assertIsInstance(scale, LayerScale)
                torch.testing.assert_close(scale.gamma, torch.full_like(scale.gamma, .01))
        chunks = [torch.randn(3, 32), torch.randn(5, 32)]
        try:
            local, context = model(chunks)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(calls, set(blocks))
        (local.square().mean() + context.square().mean()).backward()
        for block in blocks.values():
            for parameter in (block.attn.qkv.weight, block.ls1.gamma, block.ls2.gamma):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
        # Zero LayerScale must actually remove the residual branches.
        with torch.no_grad():
            for block in blocks.values():
                block.ls1.gamma.zero_()
                block.ls2.gamma.zero_()
            local, context = model(chunks)
        torch.testing.assert_close(local, torch.cat(chunks), rtol=0, atol=0)
        torch.testing.assert_close(context, torch.cat(chunks), rtol=0, atol=0)

    def test_checkpointed_layerscale_matches_outputs_and_gradients(self):
        torch.manual_seed(28)
        plain = AlternatingChunkGlobalEncoder(dim=16, heads=4)
        checkpointed = copy.deepcopy(plain)
        checkpointed.gradient_checkpointing = True
        left = [torch.randn(3, 16, requires_grad=True), torch.randn(4, 16, requires_grad=True)]
        right = [x.detach().clone().requires_grad_() for x in left]
        a, b = plain(left), checkpointed(right)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y)
        sum(x.square().mean() for x in a).backward()
        sum(x.square().mean() for x in b).backward()
        for x, y in zip(left, right):
            torch.testing.assert_close(x.grad, y.grad)
        for x, y in zip(plain.parameters(), checkpointed.parameters()):
            torch.testing.assert_close(x.grad, y.grad)


if __name__ == "__main__":
    unittest.main()
