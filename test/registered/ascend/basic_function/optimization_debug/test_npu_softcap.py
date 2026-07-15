import unittest

import torch

from sglang.srt.layers.triton_ops.softcap import softcap_out_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="stage-b-test-2-npu-a2", nightly=False)
register_npu_ci(est_time=20, suite="nightly-2-npu-a3", nightly=True)


class TestNpuSoftcap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.npu.set_device(0)

    @staticmethod
    def _reference(x: torch.Tensor, softcap: float) -> torch.Tensor:
        return softcap * torch.tanh(x.float() / softcap)

    def test_model_shape_matches_reference_and_reuses_output(self):
        softcap = 30.0
        x = (
            torch.randn((4, 262144), device="npu", dtype=torch.bfloat16) * 5
        ).contiguous()
        output = torch.empty_like(x, dtype=torch.float32)

        actual = softcap_out_npu(x, softcap, output)

        self.assertIs(actual, output)
        torch.testing.assert_close(
            actual, self._reference(x, softcap), rtol=1e-5, atol=1e-5
        )

    def test_large_values_stay_finite(self):
        softcap = 30.0
        x = torch.tensor(
            [-300.0, -100.0, -30.0, -1.0, 0.0, 1.0, 30.0, 100.0, 300.0],
            device="npu",
            dtype=torch.bfloat16,
        )

        actual = softcap_out_npu(x, softcap)

        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(
            actual, self._reference(x, softcap), rtol=1e-5, atol=1e-5
        )

    def test_aclgraph_capture_and_replay(self):
        softcap = 30.0
        static_x = torch.randn(
            (4, 262144), device="npu", dtype=torch.bfloat16
        ).contiguous()
        static_output = torch.empty_like(static_x, dtype=torch.float32)
        # Compile the Triton kernel before entering graph capture.
        softcap_out_npu(static_x, softcap, static_output)
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        current_stream = torch.npu.current_stream()
        stream.wait_stream(current_stream)
        with torch.npu.graph(graph, stream=stream, auto_dispatch_capture=True):
            softcap_out_npu(static_x, softcap, static_output)
        current_stream.wait_stream(stream)
        graph.replay()
        torch.npu.synchronize()

        torch.testing.assert_close(
            static_output,
            self._reference(static_x, softcap),
            rtol=1e-5,
            atol=1e-5,
        )

        static_x.copy_(torch.randn_like(static_x))
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(
            static_output,
            self._reference(static_x, softcap),
            rtol=1e-5,
            atol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()
