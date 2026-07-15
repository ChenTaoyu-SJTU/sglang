import unittest

import torch

from sglang.srt.layers.layernorm import Gemma4RMSNorm
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="stage-b-test-2-npu-a2", nightly=False)
register_npu_ci(est_time=20, suite="nightly-2-npu-a3", nightly=True)


class TestNpuGemma4RMSNorm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.npu.set_device(0)

    @staticmethod
    def _reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        x_fp32 = x.float()
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        return (x_fp32 * torch.rsqrt(variance + eps) * weight.float()).type_as(x)

    @staticmethod
    def _module(
        dim: int, *, with_scale: bool = True, scale_shift: float = 0.0
    ) -> Gemma4RMSNorm:
        module = Gemma4RMSNorm(
            dim,
            eps=1e-6,
            with_scale=with_scale,
            scale_shift=scale_shift,
        ).to(device="npu", dtype=torch.bfloat16)
        return module

    def test_scale_shift_zero_matches_reference_for_model_shapes(self):
        cases = (
            ("hidden", 2816, None),
            ("window_q", 256, 8),
            ("window_kv", 256, 4),
            ("full_q", 512, 8),
            ("full_kv", 512, 1),
        )
        for name, dim, heads in cases:
            with self.subTest(name=name):
                module = self._module(dim)
                module.weight.data.uniform_(0.5, 1.5)
                if heads is None:
                    x = torch.randn((8, dim), device="npu", dtype=torch.bfloat16)
                else:
                    storage = torch.randn(
                        (8, heads * dim * 3),
                        device="npu",
                        dtype=torch.bfloat16,
                    )
                    x = storage[:, : heads * dim].view(8, heads, dim)
                    self.assertFalse(x.is_contiguous())

                actual = module(x)
                expected = self._reference(x, module.weight, module.eps)
                torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_scale_free_router_applies_folded_weight(self):
        module = self._module(2816, with_scale=False)
        module.weight.fill_(0.125)
        x = torch.randn((8, 2816), device="npu", dtype=torch.bfloat16)

        actual = module(x)
        expected = self._reference(x, module.weight, module.eps)

        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_nonzero_scale_shift_falls_back_to_native(self):
        module = self._module(256, scale_shift=1.0)
        module.weight.data.uniform_(-0.25, 0.25)
        x = torch.randn((8, 4, 256), device="npu", dtype=torch.bfloat16)

        torch.testing.assert_close(
            module(x),
            module.forward_native(x),
            rtol=0.0,
            atol=0.0,
        )

    def test_empty_input_is_returned_without_launch(self):
        module = self._module(256)
        x = torch.empty((0, 4, 256), device="npu", dtype=torch.bfloat16)

        self.assertIs(module(x), x)

    def test_aclgraph_capture_and_replay(self):
        module = self._module(256)
        module.weight.data.uniform_(0.5, 1.5)
        static_x = torch.randn((8, 4, 256), device="npu", dtype=torch.bfloat16)
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        current_stream = torch.npu.current_stream()
        stream.wait_stream(current_stream)
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            static_output = module(static_x)
        current_stream.wait_stream(stream)
        graph.replay()
        torch.npu.synchronize()

        expected = self._reference(static_x, module.weight, module.eps)
        torch.testing.assert_close(static_output, expected, rtol=2e-2, atol=2e-2)

        static_x.copy_(torch.randn_like(static_x))
        graph.replay()
        torch.npu.synchronize()
        expected = self._reference(static_x, module.weight, module.eps)
        torch.testing.assert_close(static_output, expected, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
