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
    def test_dllm_graph_replay_updates_fia_kv_lengths(self):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
            NPUGraphRunner,
        )

        runner = NPUGraphRunner.__new__(NPUGraphRunner)
        runner.is_dllm = True
        runner.if_use_v2 = False
        runner.bs = 4
        runner.raw_bs = 2
        runner.num_tokens_per_bs = 256
        runner.seq_len_fill_value = 256
        runner.backend = MagicMock()
        runner.backend.replay_with_input_update.return_value = "output"
        runner._init_arch_map()
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: False),
            seq_lens=torch.tensor([384, 512]),
        )

        output = runner._replay_with_seq_lens_update("graph-key", forward_batch)

        self.assertEqual(output, "output")
        runner.backend.replay_with_input_update.assert_called_once_with(
            "graph-key",
            seq_lens=[384, 512, 256, 256],
            attr_name="actual_seq_lengths_kv",
            attr_type=[],
        )

    @unittest.skipUnless(
        NPU_BACKEND_AVAILABLE,
        "requires torch_npu and sgl_kernel_npu",
    )
    def test_dllm_graph_replay_updates_full_and_window_fia_lengths(self):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
            NPUGraphRunner,
        )

        runner = NPUGraphRunner.__new__(NPUGraphRunner)
        runner.is_dllm = True
        runner.if_use_v2 = False
        runner.use_dllm_window_fia = True
        runner.use_dllm_grouped_fia_v2 = True
        runner.bs = 4
        runner.raw_bs = 2
        runner.num_tokens_per_bs = 256
        runner.seq_len_fill_value = 256
        runner.attn_backend = SimpleNamespace(
            get_dllm_fia_group_kv_lens=MagicMock(
                return_value={
                    "full": [5141, 5141, 256, 256],
                    "window": [1301, 1301, 256, 256],
                }
            )
        )
        runner.backend = MagicMock()
        runner.backend.build_dllm_cpu_update_input.return_value = [
            {"actual_seq_kvlen": [5141, 5141, 256, 256]},
            {"actual_seq_kvlen": [1301, 1301, 256, 256]},
        ]
        runner.backend.replay_with_input_update.return_value = "output"
        runner._init_arch_map()
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: False),
            seq_lens=torch.tensor([5141, 5141]),
        )

        output = runner._replay_with_seq_lens_update("graph-key", forward_batch)

        self.assertEqual(output, "output")
        runner.backend.build_dllm_cpu_update_input.assert_called_once_with(
            "graph-key",
            {
                "full": [5141, 5141, 256, 256],
                "window": [1301, 1301, 256, 256],
            },
        )
        runner.backend.replay_with_input_update.assert_called_once_with(
            "graph-key",
            seq_lens=None,
            cpu_update_input=[
                {"actual_seq_kvlen": [5141, 5141, 256, 256]},
                {"actual_seq_kvlen": [1301, 1301, 256, 256]},
            ],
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
        algorithm.fixed_denoising_steps = None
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


class TestGemma4RenoiseFixedDenoisingSteps(unittest.TestCase):
    @staticmethod
    def _algorithm(algorithm_config):
        from sglang.srt.dllm.algorithm.gemma4_renoise import Gemma4Renoise
        from sglang.srt.dllm.config import DllmConfig

        config = DllmConfig(
            algorithm="Gemma4Renoise",
            algorithm_config=algorithm_config,
            block_size=2,
            mask_id=-1,
            max_running_requests=2,
            is_uniform=True,
        )
        algorithm = Gemma4Renoise(config)
        algorithm._step_timing_enabled = False
        algorithm.vocab_size = 4
        return algorithm

    @staticmethod
    def _targets(step_count):
        patterns = (
            torch.tensor([[0, 0], [1, 1]]),
            torch.tensor([[2, 2], [3, 3]]),
            torch.tensor([[3, 3], [2, 2]]),
            torch.tensor([[1, 1], [0, 0]]),
        )
        return list(patterns[:step_count])

    @staticmethod
    def _run(algorithm, targets, stop_result):
        forward_batch = SimpleNamespace(
            dllm_is_encoder=False,
            dllm_self_conditioning_logits=None,
            batch_size=2,
            input_ids=torch.zeros(4, dtype=torch.int64),
        )
        model_runner = SimpleNamespace(call_count=0)

        def forward(_forward_batch, pp_proxy_tensors=None):
            target = targets[model_runner.call_count]
            model_runner.call_count += 1
            logits = torch.full((2, 2, 4), -10.0)
            logits.scatter_(2, target.unsqueeze(-1), 10.0)
            return SimpleNamespace(
                logits_output=SimpleNamespace(full_logits=logits.view(4, 4)),
                can_run_graph=True,
            )

        model_runner.forward = forward
        algorithm._stop = MagicMock(return_value=stop_result)
        tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
        with patch(
            "sglang.srt.dllm.algorithm.gemma4_renoise.get_tp_group",
            return_value=tp_group,
        ):
            _, next_token_ids, _ = algorithm.run(model_runner, forward_batch)
        return model_runner.call_count, torch.stack(next_token_ids)

    def test_fixed_mode_runs_exact_steps_without_stopping_or_freezing(self):
        algorithm = self._algorithm({"fixed_denoising_steps": 3, "seed": 7})
        targets = self._targets(3)

        call_count, next_token_ids = self._run(
            algorithm,
            targets,
            torch.ones(2, dtype=torch.bool),
        )

        self.assertEqual(call_count, 3)
        algorithm._stop.assert_not_called()
        self.assertTrue(torch.equal(next_token_ids, targets[-1]))

    def test_adaptive_mode_still_stops_early(self):
        algorithm = self._algorithm({"max_denoising_steps": 4, "seed": 7})
        targets = self._targets(4)

        call_count, next_token_ids = self._run(
            algorithm,
            targets,
            torch.ones(2, dtype=torch.bool),
        )

        self.assertEqual(call_count, 1)
        algorithm._stop.assert_called_once()
        self.assertTrue(torch.equal(next_token_ids, targets[0]))

    def test_invalid_fixed_steps_are_rejected(self):
        for value in (0, -1, True, 1.5, "14"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError,
                    "fixed_denoising_steps must be a positive integer",
                ):
                    self._algorithm({"fixed_denoising_steps": value})

    def test_conflicting_step_limits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self._algorithm(
                {
                    "fixed_denoising_steps": 14,
                    "max_denoising_steps": 13,
                }
            )

    def test_matching_step_limits_are_accepted(self):
        algorithm = self._algorithm(
            {
                "fixed_denoising_steps": 14,
                "max_denoising_steps": 14,
            }
        )

        self.assertEqual(algorithm.fixed_denoising_steps, 14)
        self.assertEqual(algorithm.max_denoising_steps, 14)

    def test_sampler_tensor_core_is_seed_reproducible(self):
        algorithm = self._algorithm({"fixed_denoising_steps": 2})
        full_logits = torch.tensor(
            [
                [4.0, 3.0, 2.0, 1.0],
                [1.0, 2.0, 3.0, 4.0],
                [3.0, 1.0, 4.0, 2.0],
                [2.0, 4.0, 1.0, 3.0],
            ]
        )

        first_gen = torch.Generator().manual_seed(1234)
        first = algorithm._sampler_tensor_step(full_logits, 0.8, 2, 2, first_gen)
        second_gen = torch.Generator().manual_seed(1234)
        second = algorithm._sampler_tensor_step(full_logits, 0.8, 2, 2, second_gen)

        for first_tensor, second_tensor in zip(first, second):
            self.assertTrue(torch.equal(first_tensor, second_tensor))

    def test_exponential_race_is_seed_reproducible(self):
        algorithm = self._algorithm(
            {
                "fixed_denoising_steps": 2,
                "sampler_backend": "exponential_race",
            }
        )
        full_logits = torch.tensor(
            [
                [4.0, 3.0, 2.0, 1.0],
                [1.0, 2.0, 3.0, 4.0],
                [3.0, 1.0, 4.0, 2.0],
                [2.0, 4.0, 1.0, 3.0],
            ]
        )

        first_gen = torch.Generator().manual_seed(1234)
        first = algorithm._sampler_tensor_step(full_logits, 0.8, 2, 2, first_gen)
        second_gen = torch.Generator().manual_seed(1234)
        second = algorithm._sampler_tensor_step(full_logits, 0.8, 2, 2, second_gen)

        for first_tensor, second_tensor in zip(first, second):
            self.assertTrue(torch.equal(first_tensor, second_tensor))

    def test_inplace_multinomial_entropy_matches_reference(self):
        algorithm = self._algorithm({"fixed_denoising_steps": 2})
        full_logits = torch.tensor(
            [
                [7.0, 1.0, -2.0, 0.5],
                [-3.0, 2.0, 5.0, 1.0],
                [0.25, -0.5, 0.75, 1.25],
                [4.0, 4.0, -4.0, -4.0],
            ],
            dtype=torch.float32,
        )
        temperature = 0.7

        _, actual_argmax, self_cond, actual_entropy = algorithm._sampler_tensor_step(
            full_logits,
            temperature,
            2,
            2,
            torch.Generator().manual_seed(9),
        )
        scaled = (full_logits / temperature).view(2, 2, -1)
        reference_log_probs = torch.log_softmax(scaled, dim=-1)
        reference_entropy = -torch.sum(
            reference_log_probs.exp() * reference_log_probs, dim=-1
        )

        self.assertTrue(torch.equal(actual_argmax, torch.argmax(scaled, dim=-1)))
        self.assertTrue(torch.equal(self_cond, scaled.view(4, 4)))
        torch.testing.assert_close(
            actual_entropy,
            reference_entropy,
            rtol=0.0,
            atol=0.0,
        )

    def test_exponential_race_entropy_and_self_conditioning_match_reference(self):
        algorithm = self._algorithm(
            {
                "fixed_denoising_steps": 2,
                "sampler_backend": "exponential_race",
            }
        )
        full_logits = torch.tensor(
            [
                [7.0, 1.0, -2.0, 0.5],
                [-3.0, 2.0, 5.0, 1.0],
                [0.25, -0.5, 0.75, 1.25],
                [4.0, 4.0, -4.0, -4.0],
            ],
            dtype=torch.float32,
        )
        temperature = 0.7

        _, actual_argmax, self_cond, actual_entropy = algorithm._sampler_tensor_step(
            full_logits,
            temperature,
            2,
            2,
            torch.Generator().manual_seed(9),
        )
        scaled = (full_logits / temperature).view(2, 2, -1)
        reference_log_probs = torch.log_softmax(scaled, dim=-1)
        reference_probs = reference_log_probs.exp()
        reference_entropy = -torch.sum(reference_probs * reference_log_probs, dim=-1)

        self.assertTrue(torch.equal(actual_argmax, torch.argmax(scaled, dim=-1)))
        self.assertTrue(torch.equal(self_cond, scaled.view(4, 4)))
        torch.testing.assert_close(
            actual_entropy,
            reference_entropy,
            rtol=1e-5,
            atol=1e-5,
        )

    def test_exponential_race_matches_categorical_distribution(self):
        algorithm = self._algorithm(
            {
                "fixed_denoising_steps": 2,
                "sampler_backend": "exponential_race",
            }
        )
        rows = 20000
        logits = torch.tensor([1.5, 0.5, -0.5, -1.5]).repeat(rows, 1)
        sampled, _, _, _ = algorithm._sampler_tensor_step(
            logits,
            1.0,
            rows,
            1,
            torch.Generator().manual_seed(2026),
        )
        frequencies = torch.bincount(sampled.view(-1), minlength=4) / rows
        expected = torch.softmax(logits[0], dim=-1)

        torch.testing.assert_close(
            frequencies,
            expected,
            rtol=0.0,
            atol=0.015,
        )

    def test_sampler_backend_default_env_override_and_validation(self):
        default_algorithm = self._algorithm({"fixed_denoising_steps": 2})
        self.assertEqual(default_algorithm.sampler_backend, "multinomial")

        with patch.dict(
            "os.environ",
            {"SGLANG_DG_SAMPLER_BACKEND": "exponential_race"},
        ):
            overridden = self._algorithm(
                {
                    "fixed_denoising_steps": 2,
                    "sampler_backend": "multinomial",
                }
            )
        self.assertEqual(overridden.sampler_backend, "exponential_race")

        with patch.dict(
            "os.environ",
            {"SGLANG_DG_SAMPLER_BACKEND": "fused_cdf"},
        ):
            fused = self._algorithm({"fixed_denoising_steps": 2})
        self.assertEqual(fused.sampler_backend, "fused_cdf")

        with self.assertRaisesRegex(ValueError, "sampler_backend"):
            self._algorithm(
                {
                    "fixed_denoising_steps": 2,
                    "sampler_backend": "unsupported",
                }
            )

        with self.assertRaisesRegex(
            ValueError, "fused_cdf sampler currently requires fixed_denoising_steps"
        ):
            self._algorithm(
                {
                    "max_denoising_steps": 2,
                    "sampler_backend": "fused_cdf",
                }
            )

    def test_sampler_graph_key_separates_backends(self):
        algorithm = self._algorithm({"fixed_denoising_steps": 2})
        logits = torch.zeros((4, 4))
        multinomial_key = algorithm._sampler_graph_key(logits, 2, 2)
        algorithm.sampler_backend = "exponential_race"
        exponential_key = algorithm._sampler_graph_key(logits, 2, 2)

        self.assertNotEqual(multinomial_key, exponential_key)

    def test_sampler_graph_key_includes_stride(self):
        algorithm = self._algorithm({"fixed_denoising_steps": 2})
        storage = torch.zeros(4)
        row_major = storage.as_strided((2, 2), (2, 1))
        column_major = storage.as_strided((2, 2), (1, 2))

        self.assertEqual(row_major.data_ptr(), column_major.data_ptr())
        self.assertNotEqual(
            algorithm._sampler_graph_key(row_major, 1, 2),
            algorithm._sampler_graph_key(column_major, 1, 2),
        )

    def test_sampler_graph_rejects_a_third_pointer_for_one_shape(self):
        algorithm = self._algorithm({"fixed_denoising_steps": 2})
        key = algorithm._sampler_graph_key(torch.zeros((4, 4)), 2, 2)
        shape_key = key[:-1]
        algorithm._sampler_graph_entries = {
            (*shape_key, 101): object(),
            (*shape_key, 202): object(),
        }

        with self.assertRaisesRegex(RuntimeError, "more than two logits buffers"):
            algorithm._validate_new_sampler_graph_key((*shape_key, 303))

    def test_sampler_graph_workspace_budget_is_enforced(self):
        algorithm = self._algorithm({"fixed_denoising_steps": 2})
        algorithm._sampler_graph_workspace_budget_bytes = 100
        algorithm._sampler_graph_workspace_bytes = 80

        algorithm._check_sampler_graph_workspace_budget(20)
        with self.assertRaisesRegex(RuntimeError, "workspace budget exceeded"):
            algorithm._check_sampler_graph_workspace_budget(21)

    def test_invalid_sampler_graph_workspace_budget_is_rejected(self):
        for value in (0, -1, False, 1.5, "invalid"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError,
                    "sampler_graph_max_workspace_bytes must be a positive integer",
                ):
                    self._algorithm(
                        {
                            "fixed_denoising_steps": 2,
                            "sampler_graph_max_workspace_bytes": value,
                        }
                    )

    def test_fused_sampler_seed_sequence_is_reproducible_and_advances(self):
        algorithm = self._algorithm(
            {
                "fixed_denoising_steps": 2,
                "sampler_backend": "fused_cdf",
            }
        )
        algorithm._fused_sampler_base_seed = 1234
        algorithm._fused_sampler_invocation = 0
        first = [algorithm._next_fused_sampler_seed() for _ in range(4)]
        algorithm._fused_sampler_invocation = 0
        repeated = [algorithm._next_fused_sampler_seed() for _ in range(4)]

        self.assertEqual(first, repeated)
        self.assertEqual(len(set(first)), len(first))
        self.assertTrue(all(0 <= seed <= 0xFFFFFFFF for seed in first))

    def test_fused_workspace_adapter_preserves_output_contract(self):
        from sglang.srt.dllm.ops.fused_entropy_cdf_sampler_npu import (
            SamplerOutput,
        )

        algorithm = self._algorithm(
            {
                "fixed_denoising_steps": 2,
                "sampler_backend": "fused_cdf",
            }
        )
        full_logits = torch.zeros((4, 4), dtype=torch.float32)
        scaled = torch.arange(16, dtype=torch.float32).view(4, 4)
        entropy = torch.arange(4, dtype=torch.float32)
        sampled = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        argmax = torch.tensor([3, 2, 1, 0], dtype=torch.int64)
        workspace = SimpleNamespace(
            run=MagicMock(
                return_value=SamplerOutput(
                    scaled,
                    entropy,
                    argmax,
                    sampled,
                )
            )
        )
        generator = torch.Generator().manual_seed(7)
        current = torch.tensor([[9, 8], [7, 6]], dtype=torch.int64)
        algorithm._renoise = MagicMock(return_value=current)

        actual = algorithm._sampler_tensor_step_fused_cdf_workspace(
            full_logits,
            2,
            2,
            generator,
            workspace,
        )

        self.assertIs(actual[0], current)
        self.assertTrue(torch.equal(actual[1], argmax.view(2, 2)))
        self.assertIs(actual[2], scaled)
        self.assertTrue(torch.equal(actual[3], entropy.view(2, 2)))
        algorithm._renoise.assert_called_once()
        renoise_args = algorithm._renoise.call_args.args
        self.assertTrue(torch.equal(renoise_args[0], sampled.view(2, 2)))
        self.assertTrue(torch.equal(renoise_args[1], entropy.view(2, 2)))
        self.assertIs(renoise_args[2], generator)

    def test_stop_history_does_not_alias_mutable_argmax(self):
        algorithm = self._algorithm({"max_denoising_steps": 2})
        history = []
        argmax = torch.tensor([[1, 2]], dtype=torch.int64)

        algorithm._stop(history, argmax, torch.ones((1, 2)))
        argmax.zero_()

        self.assertTrue(torch.equal(history[0], torch.tensor([[1, 2]])))

    def test_fused_eager_sampler_rejects_non_npu_logits(self):
        algorithm = self._algorithm(
            {
                "fixed_denoising_steps": 2,
                "sampler_backend": "fused_cdf",
            }
        )
        with self.assertRaisesRegex(RuntimeError, "FP32 logits on an NPU"):
            algorithm._sampler_tensor_step_fused_cdf_eager(
                torch.zeros((4, 4), dtype=torch.float32),
                0.8,
                2,
                2,
                torch.Generator().manual_seed(7),
            )

    def test_sampler_graph_gate_requires_npu_fixed_mode(self):
        fixed = self._algorithm({"fixed_denoising_steps": 2})
        adaptive = self._algorithm({"max_denoising_steps": 2})

        self.assertTrue(fixed._should_use_sampler_graph(SimpleNamespace(type="npu")))
        self.assertFalse(fixed._should_use_sampler_graph(SimpleNamespace(type="cpu")))
        self.assertFalse(
            adaptive._should_use_sampler_graph(SimpleNamespace(type="npu"))
        )

    def test_sampler_graph_can_be_disabled_by_algorithm_config(self):
        algorithm = self._algorithm(
            {
                "fixed_denoising_steps": 2,
                "enable_sampler_graph": False,
            }
        )

        self.assertFalse(
            algorithm._should_use_sampler_graph(SimpleNamespace(type="npu"))
        )

    def test_eager_model_output_never_enters_sampler_graph(self):
        algorithm = self._algorithm({"fixed_denoising_steps": 1, "seed": 7})
        algorithm._generator = torch.Generator().manual_seed(7)
        algorithm._should_use_sampler_graph = MagicMock(return_value=True)
        algorithm._run_sampler_graph = MagicMock()
        current = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
        argmax = torch.tensor([[1, 0], [3, 2]], dtype=torch.int64)
        logits = torch.zeros((4, 4), dtype=torch.float32)
        entropy = torch.ones((2, 2), dtype=torch.float32)
        algorithm._sampler_tensor_step = MagicMock(
            return_value=(current, argmax, logits, entropy)
        )
        forward_batch = SimpleNamespace(
            dllm_is_encoder=False,
            dllm_self_conditioning_logits=None,
            batch_size=2,
            input_ids=torch.zeros(4, dtype=torch.int64),
        )
        output = SimpleNamespace(
            logits_output=SimpleNamespace(full_logits=logits),
            can_run_graph=False,
        )
        model_runner = SimpleNamespace(
            forward=lambda _forward_batch, pp_proxy_tensors=None: output
        )

        with patch(
            "sglang.srt.dllm.algorithm.gemma4_renoise.get_tp_group",
            return_value=SimpleNamespace(world_size=1, rank_in_group=0),
        ):
            algorithm.run(model_runner, forward_batch)

        algorithm._run_sampler_graph.assert_not_called()
        algorithm._sampler_tensor_step.assert_called_once()

    def test_sampler_graph_replay_failure_is_fail_fast(self):
        algorithm = self._algorithm({"fixed_denoising_steps": 1, "seed": 7})
        algorithm._generator = torch.Generator().manual_seed(7)
        graph_key = ("existing",)
        algorithm._sampler_graph_entries = {graph_key: object()}
        algorithm._sampler_graph_key = MagicMock(return_value=graph_key)
        algorithm._should_use_sampler_graph = MagicMock(return_value=True)
        algorithm._run_sampler_graph = MagicMock(
            side_effect=RuntimeError("replay failed")
        )
        logits = torch.zeros((4, 4), dtype=torch.float32)
        forward_batch = SimpleNamespace(
            dllm_is_encoder=False,
            dllm_self_conditioning_logits=None,
            batch_size=2,
            input_ids=torch.zeros(4, dtype=torch.int64),
        )
        output = SimpleNamespace(
            logits_output=SimpleNamespace(full_logits=logits),
            can_run_graph=True,
        )
        model_runner = SimpleNamespace(
            forward=lambda _forward_batch, pp_proxy_tensors=None: output
        )

        with (
            patch(
                "sglang.srt.dllm.algorithm.gemma4_renoise.get_tp_group",
                return_value=SimpleNamespace(world_size=1, rank_in_group=0),
            ),
            self.assertRaisesRegex(
                RuntimeError, "refusing unsafe rank-local eager fallback"
            ),
        ):
            algorithm.run(model_runner, forward_batch)


class TestDllmFiaV2GraphUpdatePlan(unittest.TestCase):
    @staticmethod
    def _record(name, **kwargs):
        return SimpleNamespace(
            op_cache_entry=SimpleNamespace(__name__=name),
            args=(),
            kwargs=kwargs,
        )

    @staticmethod
    def _graph(records):
        return SimpleNamespace(
            graph_dispatch_mode=SimpleNamespace(graph_dispatch_records=records)
        )

    @staticmethod
    def _capture_backend(attn_backend, *, enable_pdmux=False):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
            NPUCudaGraphBackend,
        )

        backend = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        backend._cuda_graph_runner = SimpleNamespace(
            attn_backend=attn_backend,
            is_dllm=True,
            enable_pdmux=enable_pdmux,
        )
        return backend

    def test_capture_backend_accepts_direct_ascend_owner(self):
        direct = SimpleNamespace(begin_dllm_fia_graph_capture=MagicMock())
        backend = self._capture_backend(direct)

        with patch.dict("os.environ", {"SGLANG_DG_WINDOW_ATTN_BACKEND": "fia_v2"}):
            self.assertIs(backend._get_dllm_fia_capture_backend(), direct)

    def test_capture_backend_rejects_unbound_wrapper_topologies(self):
        wrappers = (
            SimpleNamespace(prefill_backend=object(), decode_backend=object()),
            SimpleNamespace(primary=object(), children=[object(), object()]),
        )
        with patch.dict("os.environ", {"SGLANG_DG_WINDOW_ATTN_BACKEND": "fia_v2"}):
            for wrapper in wrappers:
                with self.subTest(wrapper=wrapper):
                    backend = self._capture_backend(wrapper)
                    with self.assertRaisesRegex(RuntimeError, "direct Ascend"):
                        backend._get_dllm_fia_capture_backend()

            backend = self._capture_backend(
                SimpleNamespace(begin_dllm_fia_graph_capture=MagicMock()),
                enable_pdmux=True,
            )
            with self.assertRaisesRegex(RuntimeError, "direct Ascend"):
                backend._get_dllm_fia_capture_backend()

    @unittest.skipUnless(
        NPU_BACKEND_AVAILABLE,
        "requires torch_npu and sgl_kernel_npu",
    )
    def test_grouped_fia_opt_in_controls_full_routing_and_padding(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )

        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.dllm_block_size = 256
        layer = SimpleNamespace(qk_head_dim=512)

        backend.use_dllm_grouped_fia_v2 = False
        self.assertFalse(backend._should_use_dllm_full_fia_v2(layer, False))
        self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 0)

        backend.use_dllm_grouped_fia_v2 = True
        self.assertTrue(backend._should_use_dllm_full_fia_v2(layer, False))
        self.assertFalse(backend._should_use_dllm_full_fia_v2(layer, True))
        self.assertFalse(
            backend._should_use_dllm_full_fia_v2(
                SimpleNamespace(qk_head_dim=256),
                False,
            )
        )
        self.assertEqual(backend.get_cuda_graph_seq_len_fill_value(), 256)

    @unittest.skipUnless(
        NPU_BACKEND_AVAILABLE,
        "requires torch_npu and sgl_kernel_npu",
    )
    def test_dllm_replay_updates_only_grouped_fia_graphs(self):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
            NPUGraphRunner,
        )

        runner = NPUGraphRunner.__new__(NPUGraphRunner)
        runner.backend = MagicMock()
        runner.backend.replay.return_value = "pfa-output"
        runner._replay_with_seq_lens_update = MagicMock(return_value="fia-output")
        forward_batch = SimpleNamespace()

        runner.use_dllm_grouped_fia_v2 = False
        self.assertEqual(
            runner._replay_dllm_graph("graph-key", forward_batch),
            "pfa-output",
        )
        runner.backend.replay.assert_called_once_with("graph-key", forward_batch)
        runner._replay_with_seq_lens_update.assert_not_called()

        runner.backend.reset_mock()
        runner._replay_with_seq_lens_update.reset_mock()
        runner.use_dllm_grouped_fia_v2 = True
        self.assertEqual(
            runner._replay_dllm_graph("graph-key", forward_batch),
            "fia-output",
        )
        runner._replay_with_seq_lens_update.assert_called_once_with(
            "graph-key",
            forward_batch,
        )
        runner.backend.replay.assert_not_called()

    def test_plan_keeps_passthrough_and_distinct_group_lengths(self):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
            NPUCudaGraphBackend,
        )

        records = [
            self._record("npu_paged_attention.out"),
            self._record(
                "npu_fused_infer_attention_score_v2.out",
                actual_seq_kvlen=[256, 256],
                atten_mask=torch.ones((2, 1, 4, 8), dtype=torch.bool),
            ),
            self._record(
                "npu_fused_infer_attention_score_v2.out",
                actual_seq_kvlen=[256, 256],
                atten_mask=None,
            ),
            self._record(
                "npu_fused_infer_attention_score_v2.default",
                actual_seq_kvlen=[256, 256],
                atten_mask=torch.ones((2, 1, 4, 8), dtype=torch.bool),
            ),
        ]
        identities = [
            SimpleNamespace(
                layer_id=0,
                phase="decoder",
                group=SimpleNamespace(value="window"),
            ),
            SimpleNamespace(
                layer_id=1,
                phase="decoder",
                group=SimpleNamespace(value="full"),
            ),
            SimpleNamespace(
                layer_id=2,
                phase="decoder",
                group=SimpleNamespace(value="window"),
            ),
        ]
        graph = self._graph(records)
        plan = NPUCudaGraphBackend._build_dllm_graph_update_plan(graph, identities)

        backend = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        backend._graphs = {"shape": graph}
        backend._dllm_graph_update_plans = {"shape": plan}
        payload = backend.build_dllm_cpu_update_input(
            "shape",
            {
                "full": [1536, 1536],
                "window": [1280, 1293],
            },
        )

        self.assertEqual(
            payload,
            [
                {},
                {"actual_seq_kvlen": [1280, 1293]},
                {"actual_seq_kvlen": [1536, 1536]},
                {"actual_seq_kvlen": [1280, 1293]},
            ],
        )
        self.assertEqual(len(payload), len(records))

    def test_plan_rejects_identity_record_count_mismatch(self):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
            NPUCudaGraphBackend,
        )

        graph = self._graph(
            [
                self._record(
                    "npu_fused_infer_attention_score_v2.out",
                    actual_seq_kvlen=[256],
                    atten_mask=None,
                )
            ]
        )
        identities = [
            SimpleNamespace(
                layer_id=0,
                phase="decoder",
                group=SimpleNamespace(value="full"),
            ),
            SimpleNamespace(
                layer_id=1,
                phase="decoder",
                group=SimpleNamespace(value="window"),
            ),
        ]
        with self.assertRaisesRegex(RuntimeError, "fewer FIA V2"):
            NPUCudaGraphBackend._build_dllm_graph_update_plan(graph, identities)

    def test_replay_does_not_start_after_input_update_failure(self):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
            NPUCudaGraphBackend,
        )

        graph = MagicMock()
        graph.update.side_effect = ValueError("bad update")
        backend = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        backend._graphs = {"shape": graph}
        backend._outputs = {"shape": "output"}

        with self.assertRaisesRegex(RuntimeError, "input update failed") as raised:
            backend.replay_with_input_update(
                "shape",
                seq_lens=None,
                cpu_update_input=[{}, {}],
            )

        self.assertIsInstance(raised.exception.__cause__, ValueError)
        graph.replay.assert_not_called()

    @unittest.skipUnless(
        NPU_BACKEND_AVAILABLE,
        "requires torch_npu and sgl_kernel_npu",
    )
    def test_compact_window_metadata_restores_inclusive_width_and_page_margin(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )

        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.device = torch.device("cpu")
        backend.page_size = 256
        backend.dllm_block_size = 256
        backend.sliding_window_size = 1023
        backend.dllm_logical_window_size = 1024
        backend.dllm_swa_page_count = 6
        backend.dllm_swa_kv_capacity = 1536
        backend.graph_metadata = {}
        backend.req_to_token = torch.stack(
            [torch.arange(2000), torch.arange(2000, 4000)]
        )
        backend.full_to_swa_index_mapping = torch.arange(4000)

        block_tables, mask, kv_lens = backend._build_dllm_compact_swa_metadata(
            torch.tensor([0, 1]),
            torch.tensor([1536, 1549]),
        )

        self.assertEqual(block_tables.shape, (2, 6))
        self.assertEqual(block_tables.dtype, torch.int32)
        self.assertTrue(block_tables.is_contiguous())
        self.assertEqual(kv_lens, [1280, 1293])
        self.assertEqual(mask.shape, (2, 1, 256, 1536))
        self.assertFalse(mask[0, :, :, :1280].any())
        self.assertTrue(mask[0, :, :, 1280:].all())
        self.assertTrue(mask[1, :, :, :13].all())
        self.assertFalse(mask[1, :, :, 13:1293].any())
        self.assertTrue(mask[1, :, :, 1293:].all())


class TestDllmGraphAttentionMask(unittest.TestCase):
    def test_window_graph_fia_v2_uses_compact_bsnd_paged_kv(self):
        captured = {}

        def fake_fia_v2(**kwargs):
            captured.update(kwargs)
            return kwargs["query"], torch.empty(0)

        fake_torch_npu = SimpleNamespace(npu_fused_infer_attention_score_v2=fake_fia_v2)
        backend = AscendTorchNativeAttnBackend()
        batch_size = 2
        canvas_size = 4
        page_size = 2
        q_heads = 4
        kv_heads = 2
        head_dim = 8
        num_blocks = 6
        query = torch.randn(batch_size * canvas_size, q_heads, head_dim)
        k_cache = torch.randn(num_blocks * page_size, kv_heads, head_dim)
        v_cache = torch.randn_like(k_cache)
        block_table = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
        mask = torch.zeros(batch_size, 1, canvas_size, 3 * page_size, dtype=torch.bool)

        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            output = backend.run_fia_forward_dllm_graph_window(
                query,
                k_cache,
                v_cache,
                block_table,
                mask,
                actual_seq_kvlen=[5, 6],
                canvas_size=canvas_size,
                page_size=page_size,
                scaling=0.5,
            )

        self.assertEqual(captured["query"].shape, (2, 4, 4, 8))
        self.assertEqual(captured["key"].shape, (6, 2, 16))
        self.assertEqual(captured["value"].shape, captured["key"].shape)
        self.assertIs(captured["block_table"], block_table)
        self.assertIs(captured["atten_mask"], mask)
        self.assertEqual(captured["input_layout"], "BSND")
        self.assertEqual(captured["actual_seq_qlen"], [4, 4])
        self.assertEqual(captured["actual_seq_kvlen"], [5, 6])
        self.assertEqual(captured["sparse_mode"], 0)
        self.assertEqual(captured["inner_precise"], 2)
        self.assertEqual(output.shape, query.shape)

    def test_full_graph_fia_v2_uses_bsnd_paged_kv_and_runtime_lengths(self):
        captured = {}

        def fake_fia_v2(**kwargs):
            captured.update(kwargs)
            return kwargs["query"], torch.empty(0)

        fake_torch_npu = SimpleNamespace(npu_fused_infer_attention_score_v2=fake_fia_v2)
        backend = AscendTorchNativeAttnBackend()
        batch_size = 2
        canvas_size = 4
        page_size = 2
        q_heads = 4
        kv_heads = 2
        head_dim = 8
        num_blocks = 6
        query = torch.randn(batch_size * canvas_size, q_heads, head_dim)
        k_cache = torch.randn(num_blocks * page_size, kv_heads, head_dim)
        v_cache = torch.randn_like(k_cache)
        block_table = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)

        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            output = backend.run_fia_v2_forward_dllm_graph_full(
                query,
                k_cache,
                v_cache,
                block_table,
                actual_seq_kvlen=[5, 6],
                canvas_size=canvas_size,
                page_size=page_size,
                scaling=0.5,
            )

        self.assertEqual(captured["query"].shape, (2, 4, 4, 8))
        self.assertEqual(captured["key"].shape, (6, 2, 16))
        self.assertEqual(captured["value"].shape, captured["key"].shape)
        self.assertIs(captured["block_table"], block_table)
        self.assertEqual(captured["input_layout"], "BSND")
        self.assertEqual(captured["actual_seq_qlen"], [4, 4])
        self.assertEqual(captured["actual_seq_kvlen"], [5, 6])
        self.assertIsNone(captured["atten_mask"])
        self.assertEqual(captured["sparse_mode"], 0)
        self.assertEqual(captured["inner_precise"], 2)
        self.assertEqual(output.shape, query.shape)

    def test_full_extend_fia_uses_bsnd_paged_kv_without_dense_query_padding(self):
        calls = []

        def fake_fia_v2(**kwargs):
            calls.append(kwargs)
            return kwargs["query"], torch.empty(0)

        fake_torch_npu = SimpleNamespace(npu_fused_infer_attention_score_v2=fake_fia_v2)
        backend = AscendTorchNativeAttnBackend()
        page_size = 2
        q_heads = 4
        kv_heads = 2
        head_dim = 8
        query = torch.randn(5, q_heads, head_dim)
        k_cache = torch.randn(12, kv_heads, head_dim)
        v_cache = torch.randn_like(k_cache)
        block_table = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
        mask = torch.ones((16, 16), dtype=torch.bool).triu_(diagonal=1)

        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            output = backend.run_fia_forward_dllm_extend_full(
                query,
                k_cache,
                v_cache,
                block_table,
                actual_seq_lengths_kv=[5, 6],
                extend_seq_lengths=[3, 2],
                atten_mask=mask,
                page_size=page_size,
                scaling=0.5,
            )

        self.assertTrue(torch.equal(output, query))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["query"].shape, (1, 3, q_heads, head_dim))
        self.assertEqual(calls[1]["query"].shape, (1, 2, q_heads, head_dim))
        self.assertEqual(
            calls[0]["key"].shape,
            (k_cache.shape[0] // page_size, page_size, kv_heads * head_dim),
        )
        self.assertEqual(calls[0]["input_layout"], "BSND")
        self.assertEqual(calls[0]["actual_seq_qlen"], [3])
        self.assertEqual(calls[1]["actual_seq_qlen"], [2])
        self.assertEqual(calls[0]["actual_seq_kvlen"], [5])
        self.assertEqual(calls[1]["actual_seq_kvlen"], [6])
        self.assertTrue(torch.equal(calls[0]["block_table"], block_table[0:1]))
        self.assertTrue(torch.equal(calls[1]["block_table"], block_table[1:2]))
        self.assertTrue(torch.equal(calls[0]["atten_mask"], mask.unsqueeze(0)))
        self.assertEqual(calls[0]["sparse_mode"], 3)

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

    def test_sliding_graph_physically_gathers_only_window_plus_canvas(self):
        captured = {}

        def fake_pfa(query, key, value, **kwargs):
            captured["key"] = key
            captured["value"] = value
            captured.update(kwargs)
            return query

        fake_torch_npu = SimpleNamespace(npu_prompt_flash_attention=fake_pfa)
        backend = AscendTorchNativeAttnBackend()
        max_context_len = 20
        block_size = 4
        sliding_window_size = 3
        kv_capacity = sliding_window_size + block_size
        kv_heads = 2
        head_dim = 8
        query = torch.randn(2 * block_size, 4, head_dim)
        full_cache_slots = 2 * max_context_len
        full_to_swa_mapping = torch.arange(full_cache_slots) + full_cache_slots
        slot_ids = torch.arange(2 * full_cache_slots, dtype=torch.float32)
        k_cache = slot_ids[:, None, None].expand(-1, kv_heads, head_dim).clone()
        v_cache = k_cache + 100
        req_to_token = torch.arange(full_cache_slots).view(2, max_context_len)

        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            backend.run_sdpa_forward_dllm_graph(
                query,
                k_cache,
                v_cache,
                req_to_token,
                torch.tensor([0, 1]),
                torch.tensor([6, 12]),
                block_size=block_size,
                max_context_len=max_context_len,
                scaling=1.0,
                enable_gqa=True,
                causal=False,
                sliding_window_size=sliding_window_size,
                full_to_swa_mapping=full_to_swa_mapping,
            )

        self.assertEqual(
            captured["key"].shape,
            (2, kv_capacity, kv_heads, head_dim),
        )
        # Short request: two prefix tokens + four canvas tokens + one masked pad.
        torch.testing.assert_close(
            captured["key"][0, :, 0, 0],
            torch.tensor([40, 41, 42, 43, 44, 45, 0], dtype=torch.float32),
        )
        # Long request: the last three prefix tokens + the complete canvas.
        torch.testing.assert_close(
            captured["key"][1, :, 0, 0],
            torch.arange(65, 72, dtype=torch.float32),
        )
        self.assertEqual(captured["atten_mask"].shape, (2, 1, 4, kv_capacity))
        self.assertTrue(captured["atten_mask"][0, :, :, -1].all())
        self.assertFalse(captured["atten_mask"][1].any())
        self.assertEqual(captured["pre_tokens"], kv_capacity)
        self.assertEqual(captured["next_tokens"], kv_capacity)

        with patch.dict(sys.modules, {"torch_npu": fake_torch_npu}):
            backend.run_sdpa_forward_dllm_graph(
                query,
                k_cache,
                v_cache,
                req_to_token,
                torch.tensor([0, 1]),
                torch.tensor([6, 12]),
                block_size=block_size,
                max_context_len=max_context_len,
                scaling=1.0,
                enable_gqa=True,
                causal=True,
                sliding_window_size=sliding_window_size,
                full_to_swa_mapping=full_to_swa_mapping,
            )

        expected_causal_mask = torch.tensor(
            [
                [
                    [False, False, False, True, True, True, True],
                    [False, False, False, False, True, True, True],
                    [False, False, False, False, False, True, True],
                    [False, False, False, False, False, False, True],
                ],
                [
                    [False, False, False, False, True, True, True],
                    [False, False, False, False, False, True, True],
                    [False, False, False, False, False, False, True],
                    [False, False, False, False, False, False, False],
                ],
            ],
            dtype=torch.bool,
        )[:, None, :, :]
        self.assertTrue(torch.equal(captured["atten_mask"], expected_causal_mask))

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
