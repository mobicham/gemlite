# SPDX-License-Identifier: Apache-2.0
"""Numerical checks through GemLite's native CUDA driver bindings."""
import unittest

import torch

from gemlite import ptx


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0),
                     "Requires an SM120 GPU")
class TestPTX(unittest.TestCase):
    def check_launch(self, plan, a, sa, b, sb, alpha, expected):
        # Warm up outside capture. All paths must compute the same product.
        self.assertTrue(torch.equal(plan(a, b, sa, sb, alpha), expected))
        self.assertTrue(torch.equal(plan.bind_weights(b, sb)(a, sa, alpha), expected))
        call = plan.bind(a, b, sa, sb, alpha)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = call()
        out.zero_()
        graph.replay()
        self.assertTrue(torch.equal(out, expected))

    def test_nvfp4(self):
        m, k, n = 129, 512, 256
        plan = ptx.load(ptx.DEFAULT_MANIFEST, m, n, k)
        # E2M1 codes 2 and 10 encode +1 and -1. Each activation group peaks at 6.
        signs = torch.randint(2, (n, k), dtype=torch.uint8, device="cuda")
        codes = 2 + 8 * signs
        w = codes[:, ::2] | (codes[:, 1::2] << 4)
        scale = torch.randint(1, 4, (k // 16, n), device="cuda").float()
        b, sb = ptx.prepare_weights(plan, w.T, scale.to(torch.float8_e4m3fn).T)
        x = (torch.randint(2, (m, k), device="cuda").float() * 2 - 1) * 6
        a, sa, _ = plan.quantize(x.bfloat16(), torch.ones(1, device="cuda"))
        alpha = torch.full((1,), 0.5, device="cuda")
        weight = (1 - 2 * signs.float()) * scale.T.repeat_interleave(16, 1)
        self.check_launch(plan, a, sa, b, sb, alpha, ((x @ weight.T) * alpha).bfloat16())

    def test_mxfp8(self):
        m, k, n = 13, 736, 192
        plan = ptx.load(ptx.MXFP8_MANIFEST, m, n, k)
        w = torch.randint(-4, 5, (n, k), device="cuda").to(torch.float8_e4m3fn)
        scale = torch.randint(125, 130, (n, k // 32), dtype=torch.uint8, device="cuda")
        b, sb = ptx.prepare_weights(plan, w, scale)
        # Exercise the K32 tail with a 16-byte aligned weight view.
        b = b.new_empty(b.numel() + 16)[16:].copy_(b)
        x = torch.randint(-4, 5, (m, k), device="cuda").float()
        a, sa, _ = plan.quantize(x.bfloat16())
        weight = w.float() * (scale.float() - 127).exp2().repeat_interleave(32, 1)
        self.check_launch(plan, a, sa, b, sb, None, (x @ weight.T).bfloat16())
        # A compact K32 panel exercises both exceptional E8M0 encodings in GEMV.
        gemv = ptx.load(ptx.MXFP8_MANIFEST.with_name("gemv_1x16x64_v2.ptx"), 1, n, 32)
        ones = torch.ones((n, 32), dtype=torch.float8_e4m3fn, device="cuda")
        sw = torch.zeros((n, 1), dtype=torch.uint8, device="cuda")
        sw[1] = 255
        packed, sb = ptx.prepare_weights(gemv, ones, sw)
        sa = torch.full((1, 128), 133, dtype=torch.uint8, device="cuda")
        y = gemv(ones[:1], packed, sa, sb)
        self.assertEqual(y[0, 0].item(), 2.0 ** -116)
        self.assertTrue(torch.isnan(y[0, 1]))
        # Sliced FP16 input, including a NaN in the first group.
        sliced = torch.zeros(m * k + 1, device="cuda", dtype=torch.float16)[1:].view(m, k)
        sliced[0, 0] = float("nan")
        _, scales, _ = plan.quantize(sliced, pre_activation="relu2")
        self.assertEqual(scales[0, 0].item(), 255)

    def test_mxfp4(self):
        # A partial group and a compact final panel. Every 32 values change scale.
        m, k, n = 13, 704, 192
        plan = ptx.load(ptx.MXFP4_MANIFEST, m, n, k)
        signs = torch.randint(2, (n, k), dtype=torch.uint8, device="cuda")
        codes = 2 + 8 * signs
        scale = torch.randint(125, 130, (n, k // 32), dtype=torch.uint8, device="cuda")
        b, sb = ptx.prepare_weights(plan, codes[:, ::2] | (codes[:, 1::2] << 4), scale)
        x = torch.randint(5, (m, k // 32), device="cuda").float().exp2().repeat_interleave(32, 1)
        # Eight-element stride alignment alone cannot guarantee a vector load.
        x = x[:, :-8].contiguous()
        sliced = torch.empty(x.numel() + 1, dtype=torch.bfloat16, device="cuda")[1:].view_as(x)
        a, sa, _ = plan.quantize(sliced.copy_(x))
        weight = (1 - 2 * signs.float()) * (scale.float() - 127).exp2().repeat_interleave(32, 1)
        self.check_launch(plan, a, sa, b, sb, None, (x @ weight[:, :-8].T).bfloat16())
        sliced[0, 0] = float("nan")
        _, scales, _ = plan.quantize(sliced, pre_activation="relu2")
        self.assertEqual(scales[0, 0].item(), 255)

    def test_invalid_dimensions(self):
        with self.assertRaises(RuntimeError):
            ptx.load(ptx.DEFAULT_MANIFEST, 1, 64, 255)
        with self.assertRaises(RuntimeError):
            ptx.load(ptx.MXFP8_MANIFEST, 1, 63, 256)
