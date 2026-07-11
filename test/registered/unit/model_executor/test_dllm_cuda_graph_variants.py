"""CPU-only tests for DiffusionGemma decode graph variants."""

import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.attention.ascend_torch_native_backend import (
    AscendTorchNativeAttnBackend,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
)
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


NPU_BACKEND_AVAILABLE = (
    importlib.util.find_spec("torch_npu") is not None
    and importlib.util.find_spec("sgl_kernel_npu") is not None
)


class TestDllmCudaGraphVariants(unittest.TestCase):
    def _runner(self, is_dllm=True):
        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.is_dllm = is_dllm
        runner.use_dllm_self_conditioning_graphs = is_dllm
        runner.record_nolora_graph = False
        return runner

    def test_first_and_steady_steps_have_distinct_keys(self):
        runner = self._runner()
        first = runner._make_graph_key(1, dllm_self_conditioning=False)
        steady = runner._make_graph_key(1, dllm_self_conditioning=True)

        self.assertNotEqual(first, steady)
        self.assertFalse(first.dllm_self_conditioning)
        self.assertTrue(steady.dllm_self_conditioning)

    def test_non_dllm_key_keeps_optional_variant_unset(self):
        key = self._runner(is_dllm=False)._make_graph_key(4)
        self.assertIsNone(key.dllm_self_conditioning)

    def test_other_dllm_algorithm_keeps_optional_variant_unset(self):
        runner = self._runner()
        runner.use_dllm_self_conditioning_graphs = False
        key = runner._make_runtime_graph_key(
            SimpleNamespace(
                lora_ids=None,
                dllm_self_conditioning_logits=torch.zeros((1, 1)),
            ),
            bs=1,
        )
        self.assertIsNone(key.dllm_self_conditioning)

    def test_runtime_variant_is_selected_from_tensor_presence(self):
        runner = self._runner()
        first = SimpleNamespace(dllm_self_conditioning_logits=None)
        steady = SimpleNamespace(
            dllm_self_conditioning_logits=torch.zeros((2, 3), dtype=torch.float32)
        )

        self.assertFalse(runner._resolve_dllm_self_conditioning(first))
        self.assertTrue(runner._resolve_dllm_self_conditioning(steady))
        self.assertIsNone(
            self._runner(is_dllm=False)._resolve_dllm_self_conditioning(first)
        )

    def test_encoder_never_uses_decoder_graph(self):
        forward_batch = SimpleNamespace(
            dllm_is_encoder=True,
            replace_embeds=None,
        )
        self.assertFalse(self._runner().can_run_graph(forward_batch))

    def test_dllm_batches_never_fall_through_to_prefill_graph(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        for dllm_is_encoder in (True, False):
            with self.subTest(dllm_is_encoder=dllm_is_encoder):
                self.assertFalse(
                    ModelRunner._is_prefill_cuda_graph_semantically_safe(
                        SimpleNamespace(dllm_is_encoder=dllm_is_encoder)
                    )
                )
        self.assertTrue(
            ModelRunner._is_prefill_cuda_graph_semantically_safe(
                SimpleNamespace(dllm_is_encoder=None)
            )
        )

    @unittest.skipUnless(
        NPU_BACKEND_AVAILABLE,
        "requires torch_npu and sgl_kernel_npu",
    )
    def test_graph_pfa_is_scoped_to_gemma4_renoise(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )

        self.assertTrue(
            AscendAttnBackend._supports_dllm_graph_attention(
                SimpleNamespace(algorithm="Gemma4Renoise")
            )
        )
        self.assertFalse(
            AscendAttnBackend._supports_dllm_graph_attention(
                SimpleNamespace(algorithm="OtherDllmAlgorithm")
            )
        )
        self.assertFalse(AscendAttnBackend._supports_dllm_graph_attention(None))

    def test_dllm_graph_context_capacity_is_bounded_and_configurable(self):
        from sglang.srt.dllm.config import DllmConfig

        defaults = DllmConfig(
            algorithm="Gemma4Renoise",
            algorithm_config={},
            block_size=256,
            mask_id=-1,
            max_running_requests=1,
            is_uniform=True,
        )
        override = DllmConfig(
            algorithm="Gemma4Renoise",
            algorithm_config={"aclgraph_max_context_len": 4096},
            block_size=256,
            mask_id=-1,
            max_running_requests=1,
            is_uniform=True,
        )

        self.assertEqual(defaults.get_aclgraph_context_len(262144), 2048)
        self.assertEqual(override.get_aclgraph_context_len(262144), 4096)
        self.assertEqual(override.get_aclgraph_context_len(1024), 1024)

    def test_sequences_above_dllm_graph_capacity_fall_back(self):
        runner = self._runner()
        runner.dllm_graph_max_context_len = 2048

        self.assertTrue(
            runner._dllm_graph_context_fits(
                SimpleNamespace(seq_lens_cpu=torch.tensor([2048]))
            )
        )
        self.assertFalse(
            runner._dllm_graph_context_fits(
                SimpleNamespace(seq_lens_cpu=torch.tensor([2049]))
            )
        )
        self.assertFalse(
            runner._dllm_graph_context_fits(SimpleNamespace(seq_lens_cpu=None))
        )

    @unittest.skipUnless(
        NPU_BACKEND_AVAILABLE,
        "requires torch_npu and sgl_kernel_npu",
    )
    def test_eager_pfa_debug_path_respects_graph_capacity(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )

        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.dllm_graph_max_context_len = 2048
        self.assertTrue(
            backend._eager_dllm_graph_context_fits(
                SimpleNamespace(seq_lens_cpu=torch.tensor([2048]))
            )
        )
        self.assertFalse(
            backend._eager_dllm_graph_context_fits(
                SimpleNamespace(seq_lens_cpu=torch.tensor([2049]))
            )
        )

    def test_runtime_key_composes_lora_and_dllm_state(self):
        runner = self._runner()
        first = SimpleNamespace(
            lora_ids=None,
            dllm_self_conditioning_logits=None,
        )
        steady = SimpleNamespace(
            lora_ids=None,
            dllm_self_conditioning_logits=torch.zeros((1, 1)),
        )

        self.assertEqual(
            runner._make_runtime_graph_key(first, bs=1).dllm_self_conditioning,
            False,
        )
        self.assertEqual(
            runner._make_runtime_graph_key(steady, bs=1).dllm_self_conditioning,
            True,
        )

    def test_static_self_conditioning_slot_reuses_storage(self):
        registry = CudaGraphBufferRegistry(
            device=torch.device("cpu"), max_bs=2, max_num_tokens=8
        )
        slot = registry.register_slot(
            GraphSlot(
                name="dllm_self_conditioning_logits",
                shape_fn=lambda _bs, max_tokens: (max_tokens, 16),
                dtype=torch.float32,
                axis="tokens",
            )
        )
        original_ptr = slot.buffer.data_ptr()
        source = torch.arange(64, dtype=torch.float32).view(4, 16)
        fb = SimpleNamespace(dllm_self_conditioning_logits=source)

        registry.fill_from(
            fb,
            raw_bs=1,
            padded_bs=1,
            raw_num_tokens=4,
            padded_num_tokens=4,
        )

        self.assertEqual(slot.buffer.data_ptr(), original_ptr)
        self.assertTrue(torch.equal(slot.slice_for(1, 4), source))

    def test_runner_registers_fp32_self_conditioning_slot(self):
        runner = self._runner()
        runner.max_num_token = 8
        runner.device = torch.device("cpu")
        runner.model_runner = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=16)
        )
        runner.buffer_registry = CudaGraphBufferRegistry(
            device=torch.device("cpu"), max_bs=2, max_num_tokens=8
        )

        runner._register_dllm_self_conditioning_buffer()

        slot = runner.buffer_registry.get_slot("dllm_self_conditioning_logits")
        self.assertEqual(slot.buffer.shape, (8, 16))
        self.assertEqual(slot.buffer.dtype, torch.float32)

    def test_step_timing_splits_graph_forward_and_sampler(self):
        from sglang.srt.dllm.algorithm.gemma4_renoise import Gemma4Renoise

        algorithm = Gemma4Renoise.__new__(Gemma4Renoise)
        algorithm.vocab_size = 4
        algorithm._base_seed = 7
        algorithm._generator = None
        algorithm.block_size = 2
        algorithm.max_denoising_steps = 1
        algorithm.t_min = 0.4
        algorithm.t_max = 0.8
        algorithm.entropy_bound = 0.1
        algorithm.confidence_threshold = 0.005
        algorithm.stability_threshold = 1
        algorithm._step_timing_enabled = True
        algorithm._timing_canvas_index = 0

        forward_batch = SimpleNamespace(
            dllm_is_encoder=False,
            dllm_self_conditioning_logits=None,
            batch_size=1,
            input_ids=torch.zeros(2, dtype=torch.int64),
        )
        output = SimpleNamespace(
            logits_output=SimpleNamespace(
                full_logits=torch.tensor([[3.0, 1.0, 0.0, -1.0], [2.0, 0.0, 1.0, -2.0]])
            ),
            can_run_graph=True,
        )
        model_runner = SimpleNamespace(
            forward=lambda _forward_batch, pp_proxy_tensors=None: output
        )
        tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        captured = io.StringIO()
        device_module = SimpleNamespace(synchronize=MagicMock())

        with (
            patch(
                "sglang.srt.dllm.algorithm.gemma4_renoise.get_tp_group",
                return_value=tp_group,
            ),
            patch(
                "sglang.srt.dllm.algorithm.gemma4_renoise.torch.get_device_module",
                return_value=device_module,
            ),
            patch(
                "sglang.srt.dllm.algorithm.gemma4_renoise.time.perf_counter",
                side_effect=[1.00, 1.04, 1.10],
            ),
            redirect_stdout(captured),
        ):
            algorithm.run(model_runner, forward_batch)

        self.assertEqual(device_module.synchronize.call_count, 3)
        lines = captured.getvalue().splitlines()
        step_line = next(line for line in lines if line.startswith("[DG_STEP_TIMING]"))
        canvas_line = next(
            line for line in lines if line.startswith("[DG_CANVAS_TIMING]")
        )
        self.assertIn("graph_mode=1", step_line)
        self.assertIn("model_forward_ms=40.000", step_line)
        self.assertIn("sampler_ms=60.000", step_line)
        self.assertIn("total_step_ms=100.000", step_line)
        self.assertIn("sampler_mean_ms=60.000", canvas_line)


class TestDllmGraphAttentionMask(unittest.TestCase):
    def test_mask_matches_native_extend_causal_and_sliding_semantics(self):
        seq_lens = torch.tensor([300, 520], dtype=torch.int64)
        mask = AscendTorchNativeAttnBackend._build_dllm_graph_attention_mask(
            seq_lens=seq_lens,
            block_size=256,
            max_context_len=600,
            sliding_window_size=128,
            causal=False,
        )

        self.assertEqual(mask.shape, (2, 1, 256, 600))
        # Request 0: prefix=44 and its sliding lower bound is clamped to 0.
        self.assertFalse(mask[0, 0, 0, 0])
        self.assertFalse(mask[0, 0, 0, 44])
        self.assertFalse(mask[0, 0, 0, 299])
        self.assertTrue(mask[0, 0, 0, 300])
        self.assertFalse(mask[0, 0, 255, 299])
        self.assertTrue(mask[0, 0, 255, 300])
        # Request 1: prefix=264, so the fixed lower bound is 136.
        self.assertTrue(mask[1, 0, 0, 135])
        self.assertFalse(mask[1, 0, 0, 136])
        self.assertFalse(mask[1, 0, 0, 264])
        self.assertFalse(mask[1, 0, 0, 519])
        self.assertTrue(mask[1, 0, 0, 520])

    def test_fixed_capacity_manual_attention_matches_eager_native(self):
        torch.manual_seed(3)
        backend = AscendTorchNativeAttnBackend()
        block_size = 4
        seq_len = 8
        capacity = 12
        q_heads = 4
        kv_heads = 2
        head_dim = 8
        query = torch.randn(block_size, q_heads, head_dim)
        k_cache = torch.randn(capacity, kv_heads, head_dim)
        v_cache = torch.randn(capacity, kv_heads, head_dim)
        req_to_token = torch.arange(capacity).view(1, capacity)
        req_pool_indices = torch.tensor([0])
        seq_lens = torch.tensor([seq_len])

        actual = backend.run_sdpa_forward_dllm_graph_manual(
            query,
            k_cache,
            v_cache,
            req_to_token,
            req_pool_indices,
            seq_lens,
            block_size=block_size,
            max_context_len=capacity,
            scaling=0.5,
            enable_gqa=True,
            causal=False,
            sliding_window_size=3,
        )
        expected = torch.empty_like(query)
        backend.run_sdpa_forward_extend(
            query,
            expected,
            k_cache,
            v_cache,
            req_to_token,
            req_pool_indices,
            seq_lens,
            extend_prefix_lens=torch.tensor([seq_len - block_size]),
            extend_seq_lens=torch.tensor([block_size]),
            scaling=0.5,
            enable_gqa=True,
            causal=False,
            sliding_window_size=3,
        )

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_pfa_does_not_apply_an_implicit_causal_window(self):
        captured_kwargs = {}

        def fake_pfa(query, key, value, **kwargs):
            captured_kwargs.update(kwargs)
            return query

        fake_torch_npu = SimpleNamespace(npu_prompt_flash_attention=fake_pfa)
        backend = AscendTorchNativeAttnBackend()
        capacity = 12
        query = torch.randn(4, 4, 8)
        k_cache = torch.randn(capacity, 2, 8)
        v_cache = torch.randn(capacity, 2, 8)

        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            backend.run_sdpa_forward_dllm_graph(
                query,
                k_cache,
                v_cache,
                torch.arange(capacity).view(1, capacity),
                torch.tensor([0]),
                torch.tensor([8]),
                block_size=4,
                max_context_len=capacity,
                scaling=1.0,
                enable_gqa=True,
                causal=False,
                sliding_window_size=-1,
            )

        self.assertEqual(captured_kwargs["pre_tokens"], capacity)
        self.assertEqual(captured_kwargs["next_tokens"], capacity)


if __name__ == "__main__":
    unittest.main()
