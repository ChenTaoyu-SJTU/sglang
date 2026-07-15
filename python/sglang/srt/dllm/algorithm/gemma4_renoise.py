"""Uniform-state (renoising) block-diffusion algorithm for DiffusionGemma.

Two phases, distinguished by `forward_batch.dllm_is_encoder`:
  * encoder/prefill: one forward to write the context KV cache (no denoising).
  * decoder/denoise: for one canvas, run an adaptive loop capped by
    `max_denoising_steps`, or exactly `fixed_denoising_steps` when configured,
    feeding the previous step's logits back as self-conditioning.

Ported from the HF `diffusion_gemma` EntropyBoundSampler + linear temperature
schedule + StableAndConfident stopping. Defaults follow the checkpoint's
generation_config.json and may be overridden via --dllm-algorithm-config.
"""

import os
import time
from typing import Dict, List, Tuple, Union

import torch

from sglang.srt.distributed import get_tp_group
from sglang.srt.dllm.algorithm.base import DllmAlgorithm
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner

_MAX_SAMPLER_GRAPH_POINTERS_PER_SHAPE = 2
_DEFAULT_SAMPLER_GRAPH_WORKSPACE_BUDGET_BYTES = 6 * 1024**3


class _NpuSamplerGraphEntry:
    """One fixed-address sampler graph for a model-logits buffer."""

    def __init__(
        self,
        graph,
        stream,
        temperature,
        outputs,
        input_logits,
        graph_pool,
        workspace_nbytes,
        fused_workspace=None,
    ):
        self.graph = graph
        self.stream = stream
        self.temperature = temperature
        self.outputs = outputs
        self.fused_workspace = fused_workspace
        self.graph_pool = graph_pool
        self.workspace_nbytes = workspace_nbytes
        # The graph reads this exact address on every replay. Keep the tensor
        # alive even when the caller drops the per-step model output wrapper.
        self.input_logits = input_logits


class Gemma4Renoise(DllmAlgorithm):
    def __init__(self, config: DllmConfig):
        super().__init__(config)

        ac = config.algorithm_config or {}
        self.fixed_denoising_steps = ac.get("fixed_denoising_steps")
        if self.fixed_denoising_steps is not None:
            if (
                isinstance(self.fixed_denoising_steps, bool)
                or not isinstance(self.fixed_denoising_steps, int)
                or self.fixed_denoising_steps < 1
            ):
                raise ValueError("fixed_denoising_steps must be a positive integer")
            configured_max_steps = ac.get("max_denoising_steps")
            if (
                configured_max_steps is not None
                and configured_max_steps != self.fixed_denoising_steps
            ):
                raise ValueError(
                    "fixed_denoising_steps conflicts with max_denoising_steps"
                )
            self.max_denoising_steps = self.fixed_denoising_steps
        else:
            self.max_denoising_steps = ac.get("max_denoising_steps", 48)
            if self.max_denoising_steps < 1:
                raise ValueError("max_denoising_steps must be >= 1")
        s = ac.get("sampler_config", {})
        self.entropy_bound = s.get("entropy_bound", 0.1)
        t = ac.get("temperature_schedule", {})
        self.t_min = t.get("t_min", 0.4)
        self.t_max = t.get("t_max", 0.8)
        st = ac.get("stopping_config", {})
        self.confidence_threshold = st.get("confidence_threshold", 0.005)
        self.stability_threshold = st.get("stability_threshold", 1)

        self.vocab_size = None
        self._base_seed = ac.get("seed", None)
        self._generator = None
        self._step_timing_enabled = os.environ.get("SGLANG_DG_STEP_TIMING", "0") == "1"
        self._timing_canvas_index = 0

        sampler_backend_env = os.environ.get("SGLANG_DG_SAMPLER_BACKEND")
        self.sampler_backend = (
            sampler_backend_env
            if sampler_backend_env is not None
            else ac.get("sampler_backend", "multinomial")
        )
        if self.sampler_backend not in (
            "multinomial",
            "exponential_race",
            "fused_cdf",
        ):
            raise ValueError(
                "SGLANG_DG_SAMPLER_BACKEND/sampler_backend must be "
                "'multinomial', 'exponential_race', or 'fused_cdf'"
            )
        if self.sampler_backend == "fused_cdf" and self.fixed_denoising_steps is None:
            raise ValueError(
                "fused_cdf sampler currently requires fixed_denoising_steps"
            )

        graph_budget_env = os.environ.get("SGLANG_DG_SAMPLER_GRAPH_MAX_WORKSPACE_BYTES")
        graph_budget = (
            graph_budget_env
            if graph_budget_env is not None
            else ac.get(
                "sampler_graph_max_workspace_bytes",
                _DEFAULT_SAMPLER_GRAPH_WORKSPACE_BUDGET_BYTES,
            )
        )
        if isinstance(graph_budget, bool) or not isinstance(graph_budget, (int, str)):
            raise ValueError(
                "sampler_graph_max_workspace_bytes must be a positive integer"
            )
        try:
            self._sampler_graph_workspace_budget_bytes = int(graph_budget)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "sampler_graph_max_workspace_bytes must be a positive integer"
            ) from exc
        if self._sampler_graph_workspace_budget_bytes <= 0:
            raise ValueError(
                "sampler_graph_max_workspace_bytes must be a positive integer"
            )

        sampler_graph_env = os.environ.get("SGLANG_DG_SAMPLER_GRAPH")
        if sampler_graph_env is None:
            self._sampler_graph_requested = bool(ac.get("enable_sampler_graph", True))
        elif sampler_graph_env in ("0", "1"):
            self._sampler_graph_requested = sampler_graph_env == "1"
        else:
            raise ValueError("SGLANG_DG_SAMPLER_GRAPH must be 0 or 1")
        self._sampler_graph_entries: Dict[tuple, _NpuSamplerGraphEntry] = {}
        self._sampler_graph_workspace_bytes = 0
        self._sampler_graph_disabled_reason = None
        self._fused_sampler_base_seed = 0
        self._fused_sampler_invocation = 0
        self._fused_sampler_eager_workspaces: Dict[tuple, object] = {}

    def _temperature(self, step: int) -> float:
        return self.t_min + (self.t_max - self.t_min) * (
            step / self.max_denoising_steps
        )

    def _seed_generator(self, device) -> torch.Generator:
        # Re-seed per decode. Under TP, broadcast rank 0's seed so all ranks draw
        # identical canvases from the all-gathered logits.
        if self._generator is None or self._generator.device != device:
            self._reset_sampler_graphs()
            # transfer_to_npu replaces torch.Generator with a Python subclass.
            # Random ops accept it, but NPUGraph's C++ registration requires the
            # exact base type rather than that _GeneratorProxy subclass.
            generator_type = (
                torch._C.Generator if device.type == "npu" else torch.Generator
            )
            self._generator = generator_type(device=device)
        if self._base_seed is not None:
            seed = int(self._base_seed)
        else:
            seed = int(torch.randint(0, torch.iinfo(torch.int32).max, ()).item())
        tp_group = get_tp_group()
        if tp_group.world_size > 1:
            t = torch.tensor([seed], dtype=torch.int64, device=device)
            tp_group.broadcast(t, src=0)
            seed = int(t.item())
        self._generator.manual_seed(seed)
        self._fused_sampler_base_seed = seed & 0xFFFFFFFF
        self._fused_sampler_invocation = 0
        return self._generator

    def _next_fused_sampler_seed(self) -> int:
        invocation = self._fused_sampler_invocation
        self._fused_sampler_invocation += 1
        return (self._fused_sampler_base_seed + invocation * 0x9E3779B9) & 0xFFFFFFFF

    def _reset_sampler_graphs(self) -> None:
        for entry in getattr(self, "_sampler_graph_entries", {}).values():
            reset = getattr(entry.graph, "reset", None)
            if reset is not None:
                reset()
        if hasattr(self, "_sampler_graph_entries"):
            self._sampler_graph_entries.clear()
        if hasattr(self, "_fused_sampler_eager_workspaces"):
            self._fused_sampler_eager_workspaces.clear()
        self._sampler_graph_workspace_bytes = 0

    def _should_use_sampler_graph(self, device) -> bool:
        # The graph path currently targets the strict fixed-step loop. Adaptive
        # mode freezes requests independently and therefore needs persistent
        # previous-step state, which is intentionally left on the eager path.
        return (
            device.type == "npu"
            and self.fixed_denoising_steps is not None
            and self._sampler_graph_requested
            and self._sampler_graph_disabled_reason is None
        )

    def _init_canvas(self, shape, device, gen) -> torch.Tensor:
        return torch.randint(
            low=0, high=self.vocab_size, size=shape, device=device, generator=gen
        )

    def _renoise(self, denoiser, token_entropy, gen) -> torch.Tensor:
        # EntropyBound: keep the lowest-entropy positions within entropy_bound,
        # re-noise the complement with fresh uniform tokens.
        sorted_e, idx = torch.sort(token_entropy, dim=-1, descending=False)
        cum = torch.cumsum(sorted_e, dim=-1)
        sel = (cum - sorted_e) <= self.entropy_bound
        mask = torch.zeros_like(sel).scatter(-1, idx, sel)
        rand = self._init_canvas(denoiser.shape, denoiser.device, gen)
        return torch.where(mask, denoiser, rand)

    def _sampler_tensor_step(
        self,
        full_logits: torch.Tensor,
        temperature,
        bs: int,
        length: int,
        gen: torch.Generator,
    ):
        """Pure tensor sampler core shared by eager and ACLGraph paths."""
        sampler_backend = getattr(self, "sampler_backend", "multinomial")
        if sampler_backend == "fused_cdf":
            return self._sampler_tensor_step_fused_cdf_eager(
                full_logits, temperature, bs, length, gen
            )
        if sampler_backend == "exponential_race":
            return self._sampler_tensor_step_exponential_race(
                full_logits, temperature, bs, length, gen
            )

        logits = (full_logits / temperature).view(bs, length, -1)
        # One log_softmax pass yields both probs and entropy (the Categorical
        # equivalent allocates another full-vocabulary tensor).
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        # log_probs is dead after entropy. Reuse its storage for the product
        # instead of allocating another full [batch * canvas, vocab] tensor
        # (1 GiB for BS4 and vocab=262144).
        log_probs.mul_(probs)
        token_entropy = -torch.sum(log_probs, dim=-1)
        denoiser = torch.multinomial(
            probs.reshape(bs * length, -1), num_samples=1, generator=gen
        ).view(bs, length)
        current = self._renoise(denoiser, token_entropy, gen)
        argmax = torch.argmax(logits, dim=-1)
        return current, argmax, logits.reshape(bs * length, -1), token_entropy

    @staticmethod
    def _fused_cdf_workspace_cls():
        from sglang.srt.dllm.ops.fused_entropy_cdf_sampler_npu import (
            FusedCdfSamplerWorkspace,
        )

        return FusedCdfSamplerWorkspace

    @classmethod
    def _new_fused_cdf_workspace(cls, full_logits: torch.Tensor):
        return cls._fused_cdf_workspace_cls().for_logits(full_logits)

    def _sampler_tensor_step_fused_cdf_workspace(
        self,
        full_logits: torch.Tensor,
        bs: int,
        length: int,
        gen: torch.Generator,
        workspace,
    ):
        fused = workspace.run(full_logits)
        token_entropy = fused.entropy.view(bs, length)
        denoiser = fused.sampled.view(bs, length)
        current = self._renoise(denoiser, token_entropy, gen)
        argmax = fused.argmax.view(bs, length)
        return current, argmax, fused.scaled_self_cond, token_entropy

    def _sampler_tensor_step_fused_cdf_eager(
        self,
        full_logits: torch.Tensor,
        temperature,
        bs: int,
        length: int,
        gen: torch.Generator,
    ):
        if full_logits.device.type != "npu" or full_logits.dtype != torch.float32:
            raise RuntimeError(
                "fused_cdf sampler requires FP32 logits on an NPU device"
            )
        key = (
            full_logits.device,
            full_logits.dtype,
            tuple(full_logits.shape),
            bs,
            length,
        )
        workspace = self._fused_sampler_eager_workspaces.get(key)
        if workspace is None:
            workspace = self._new_fused_cdf_workspace(full_logits)
            self._fused_sampler_eager_workspaces[key] = workspace
        workspace.update_state(temperature, self._next_fused_sampler_seed())
        return self._sampler_tensor_step_fused_cdf_workspace(
            full_logits, bs, length, gen, workspace
        )

    def _sampler_tensor_step_exponential_race(
        self,
        full_logits: torch.Tensor,
        temperature,
        bs: int,
        length: int,
        gen: torch.Generator,
    ):
        """Exact categorical sampling without materializing normalized probs.

        If E_i ~ Exp(1), argmax(logit_i - log(E_i)) has the same categorical
        distribution as multinomial(softmax(logits)).  The same scratch tensor
        is first used for the stable entropy reduction and then overwritten by
        the exponential race, avoiding log_probs/probs/product full-vocabulary
        buffers.
        """
        logits = (full_logits / temperature).view(bs, length, -1)
        row_max = torch.amax(logits, dim=-1, keepdim=True)
        scratch = logits - row_max
        scratch.exp_()
        partition = torch.sum(scratch, dim=-1)
        scratch.mul_(logits)
        expected_logit = torch.sum(scratch, dim=-1) / partition
        token_entropy = torch.log(partition) + row_max.squeeze(-1) - expected_logit

        scratch.exponential_(generator=gen)
        scratch.log_()
        scratch.neg_()
        scratch.add_(logits)
        denoiser = torch.argmax(scratch, dim=-1)
        current = self._renoise(denoiser, token_entropy, gen)
        argmax = torch.argmax(logits, dim=-1)
        return current, argmax, logits.reshape(bs * length, -1), token_entropy

    def _sampler_graph_key(self, full_logits, bs: int, length: int) -> tuple:
        return (
            getattr(self, "sampler_backend", "multinomial"),
            full_logits.device,
            full_logits.dtype,
            tuple(full_logits.shape),
            tuple(full_logits.stride()),
            bs,
            length,
            full_logits.data_ptr(),
        )

    def _validate_new_sampler_graph_key(self, key: tuple) -> None:
        shape_key = key[:-1]
        pointer_count = sum(
            existing_key[:-1] == shape_key
            for existing_key in self._sampler_graph_entries
        )
        if pointer_count >= _MAX_SAMPLER_GRAPH_POINTERS_PER_SHAPE:
            raise RuntimeError(
                "sampler graph observed more than two logits buffers for one "
                "batch/shape; refusing unbounded graph capture"
            )

    def _check_sampler_graph_workspace_budget(self, additional_bytes: int) -> None:
        requested = self._sampler_graph_workspace_bytes + additional_bytes
        if requested > self._sampler_graph_workspace_budget_bytes:
            raise RuntimeError(
                "sampler graph workspace budget exceeded: "
                f"requested={requested} bytes, "
                f"budget={self._sampler_graph_workspace_budget_bytes} bytes"
            )

    def _capture_sampler_graph(
        self,
        full_logits: torch.Tensor,
        temperature: float,
        bs: int,
        length: int,
        gen: torch.Generator,
    ) -> _NpuSamplerGraphEntry:
        fused_workspace = None
        if self.sampler_backend == "fused_cdf":
            if full_logits.dtype != torch.float32:
                raise RuntimeError("fused_cdf sampler requires FP32 logits")
            workspace_cls = self._fused_cdf_workspace_cls()
            workspace_nbytes = workspace_cls.estimate_nbytes(*full_logits.shape)
            self._check_sampler_graph_workspace_budget(workspace_nbytes)
            fused_workspace = workspace_cls.for_logits(full_logits)
            fused_workspace.update_state(temperature, self._next_fused_sampler_seed())
            # Finish Triton JIT before entering raw ACLGraph capture.
            fused_workspace.run(full_logits)
            torch.npu.synchronize()
            temperature_tensor = None
        else:
            workspace_nbytes = full_logits.numel() * full_logits.element_size()
            self._check_sampler_graph_workspace_budget(workspace_nbytes)
            temperature_tensor = torch.tensor(
                temperature, dtype=full_logits.dtype, device=full_logits.device
            )
        graph = torch.npu.NPUGraph()
        # Each first/steady sampler graph owns a separate allocator pool.  A
        # shared pool is only guaranteed safe when graphs replay in capture
        # order, while denoising replays the steady graph many times.
        graph_pool = torch.npu.graph_pool_handle()
        graph.register_generator_state(gen)
        stream = torch.npu.Stream()
        current_stream = torch.npu.current_stream()
        stream.wait_stream(current_stream)
        with torch.npu.graph(
            graph,
            pool=graph_pool,
            stream=stream,
            auto_dispatch_capture=True,
        ):
            if fused_workspace is None:
                outputs = self._sampler_tensor_step(
                    full_logits, temperature_tensor, bs, length, gen
                )
            else:
                outputs = self._sampler_tensor_step_fused_cdf_workspace(
                    full_logits, bs, length, gen, fused_workspace
                )
        current_stream.wait_stream(stream)
        return _NpuSamplerGraphEntry(
            graph,
            stream,
            temperature_tensor,
            outputs,
            full_logits,
            graph_pool,
            workspace_nbytes,
            fused_workspace=fused_workspace,
        )

    def _run_sampler_graph(
        self,
        full_logits: torch.Tensor,
        temperature: float,
        bs: int,
        length: int,
        gen: torch.Generator,
    ):
        key = self._sampler_graph_key(full_logits, bs, length)
        entry = self._sampler_graph_entries.get(key)
        if entry is None:
            self._validate_new_sampler_graph_key(key)
            entry = self._capture_sampler_graph(
                full_logits, temperature, bs, length, gen
            )
            self._sampler_graph_entries[key] = entry
            self._sampler_graph_workspace_bytes += entry.workspace_nbytes
            if get_tp_group().rank_in_group == 0:
                output_ptrs = tuple(t.data_ptr() for t in entry.outputs)
                print(
                    "[DG_SAMPLER_GRAPH_CAPTURE] "
                    f"sampler_backend={getattr(self, 'sampler_backend', 'multinomial')} "
                    f"batch_size={bs} canvas_length={length} "
                    f"logits_shape={tuple(full_logits.shape)} "
                    f"logits_ptr={full_logits.data_ptr()} "
                    f"output_ptrs={output_ptrs} "
                    f"workspace_bytes={entry.workspace_nbytes} "
                    f"workspace_total_bytes={self._sampler_graph_workspace_bytes}",
                    flush=True,
                )
            return (*entry.outputs, "capture")

        current_stream = torch.npu.current_stream()
        if entry.fused_workspace is None:
            entry.temperature.fill_(temperature)
        else:
            entry.fused_workspace.update_state(
                temperature, self._next_fused_sampler_seed()
            )
        entry.stream.wait_stream(current_stream)
        with torch.npu.stream(entry.stream):
            entry.graph.replay()
        current_stream.wait_stream(entry.stream)
        return (*entry.outputs, "replay")

    def _disable_sampler_graph(self, exc: Exception) -> None:
        self._sampler_graph_disabled_reason = f"{type(exc).__name__}: {exc}"
        self._reset_sampler_graphs()
        if get_tp_group().rank_in_group == 0:
            print(
                "[DG_SAMPLER_GRAPH_FALLBACK] "
                f"reason={self._sampler_graph_disabled_reason}",
                flush=True,
            )

    def _stop(self, history, argmax, token_entropy) -> torch.Tensor:
        # Per-request [bs] bool: each request stops on its own stability/confidence.
        bs = argmax.shape[0]
        if len(history) == self.stability_threshold:
            stable = torch.ones(bs, dtype=torch.bool, device=argmax.device)
            for c in history:
                stable &= (argmax == c).all(dim=1)
        else:
            stable = torch.zeros(bs, dtype=torch.bool, device=argmax.device)
        history.append(argmax.clone())
        if len(history) > self.stability_threshold:
            history.pop(0)
        confident = token_entropy.mean(dim=1) < self.confidence_threshold
        return stable & confident

    def run(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
    ) -> Tuple[Union[LogitsProcessorOutput, torch.Tensor], List[torch.Tensor], bool]:
        if self.vocab_size is None:
            self.vocab_size = model_runner.model_config.hf_config.text_config.vocab_size

        if forward_batch.dllm_is_encoder:
            # Skip an empty (fully-cached) encode round, rope can't reshape 0 tokens.
            if forward_batch.input_ids.numel() == 0:
                return None, [], False
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            return out.logits_output, [], out.can_run_graph

        bs = forward_batch.batch_size
        L = self.block_size
        device = forward_batch.input_ids.device
        gen = self._seed_generator(device)

        current = self._init_canvas((bs, L), device, gen)
        forward_batch.input_ids[:] = current.reshape(-1)
        self_cond = None
        history: List[torch.Tensor] = []
        out = None
        # Each request freezes its canvas once it stops while the rest keep denoising.
        done = torch.zeros(bs, dtype=torch.bool, device=device)
        # Emit the greedy argmax (not the multinomial canvas), frozen per-item on stop.
        argmax = current.clone()

        timing_enabled = self._step_timing_enabled
        if timing_enabled:
            device_module = torch.get_device_module(device)
            tp_rank = get_tp_group().rank_in_group
            self._timing_canvas_index += 1
            canvas_index = self._timing_canvas_index
            model_forward_ms_values = []
            sampler_ms_values = []
            total_step_ms_values = []
            graph_first_steps = 0
            graph_steady_steps = 0
            eager_steps = 0
            sampler_graph_capture_steps = 0
            sampler_graph_replay_steps = 0
            sampler_eager_steps = 0

        for step in reversed(range(1, self.max_denoising_steps + 1)):
            if timing_enabled:
                device_module.synchronize()
                total_step_started_at = time.perf_counter()
                model_forward_started_at = total_step_started_at
                uses_self_conditioning = self_cond is not None
            forward_batch.dllm_self_conditioning_logits = self_cond
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            if timing_enabled:
                device_module.synchronize()
                model_forward_finished_at = time.perf_counter()
                model_forward_ms = (
                    model_forward_finished_at - model_forward_started_at
                ) * 1000.0
                sampler_started_at = model_forward_finished_at

            sampler_graph_status = "eager"
            temperature = self._temperature(step)
            if out.can_run_graph and self._should_use_sampler_graph(device):
                graph_key = self._sampler_graph_key(
                    out.logits_output.full_logits, bs, L
                )
                # Saving generator state can synchronize. It is only needed to
                # make a failed first capture fall back without consuming RNG;
                # the hot replay path stays entirely device-side.
                rng_state = (
                    gen.get_state()
                    if graph_key not in self._sampler_graph_entries
                    else None
                )
                fused_sampler_invocation = self._fused_sampler_invocation
                try:
                    (
                        current,
                        argmax,
                        self_cond,
                        token_entropy,
                        sampler_graph_status,
                    ) = self._run_sampler_graph(
                        out.logits_output.full_logits,
                        temperature,
                        bs,
                        L,
                        gen,
                    )
                    # The graph output is a stable flat view. Rebinding avoids a
                    # separate eager device copy before the next model replay.
                    forward_batch.input_ids = current.reshape(-1)
                except Exception as exc:
                    self._fused_sampler_invocation = fused_sampler_invocation
                    if rng_state is None:
                        raise RuntimeError(
                            "sampler ACLGraph replay failed; refusing unsafe "
                            "rank-local eager fallback"
                        ) from exc
                    if rng_state is not None:
                        gen.set_state(rng_state)
                    self._disable_sampler_graph(exc)

            if sampler_graph_status == "eager":
                sampled, sampled_argmax, logits, token_entropy = (
                    self._sampler_tensor_step(
                        out.logits_output.full_logits,
                        temperature,
                        bs,
                        L,
                        gen,
                    )
                )
                keep = done.view(bs, 1)
                argmax = torch.where(keep, argmax, sampled_argmax)
                current = torch.where(keep, current, sampled)
                forward_batch.input_ids[:] = current.reshape(-1)
                if self_cond is None:
                    self_cond = logits
                else:
                    self_cond = torch.where(
                        done.view(bs, 1, 1),
                        self_cond.view(bs, L, -1),
                        logits.view(bs, L, -1),
                    ).reshape(bs * L, -1)

            if self.fixed_denoising_steps is None:
                done |= self._stop(history, argmax, token_entropy) & (~done)
                should_stop = bool(done.all())
            else:
                # Fixed mode deliberately skips adaptive stopping. Since `done`
                # remains all-false, no request is frozen before the final step.
                should_stop = False
            if timing_enabled:
                device_module.synchronize()
                step_finished_at = time.perf_counter()
                sampler_ms = (step_finished_at - sampler_started_at) * 1000.0
                total_step_ms = (step_finished_at - total_step_started_at) * 1000.0
                diffusion_step = self.max_denoising_steps - step + 1
                model_forward_ms_values.append(model_forward_ms)
                sampler_ms_values.append(sampler_ms)
                total_step_ms_values.append(total_step_ms)
                if out.can_run_graph:
                    if uses_self_conditioning:
                        graph_steady_steps += 1
                    else:
                        graph_first_steps += 1
                else:
                    eager_steps += 1
                if sampler_graph_status == "capture":
                    sampler_graph_capture_steps += 1
                elif sampler_graph_status == "replay":
                    sampler_graph_replay_steps += 1
                else:
                    sampler_eager_steps += 1
                if tp_rank == 0:
                    print(
                        "[DG_STEP_TIMING] "
                        f"canvas={canvas_index} diffusion_step={diffusion_step} "
                        f"schedule_step={step} batch_size={bs} "
                        f"graph_mode={int(out.can_run_graph)} "
                        f"graph_variant={'steady' if uses_self_conditioning else 'first'} "
                        f"sampler_graph_mode={int(sampler_graph_status != 'eager')} "
                        f"sampler_graph_status={sampler_graph_status} "
                        f"sampler_backend={getattr(self, 'sampler_backend', 'multinomial')} "
                        f"model_forward_ms={model_forward_ms:.3f} "
                        f"sampler_ms={sampler_ms:.3f} "
                        f"total_step_ms={total_step_ms:.3f}",
                        flush=True,
                    )
            if should_stop:
                break

        if timing_enabled and tp_rank == 0:
            sorted_total_ms = sorted(total_step_ms_values)
            count = len(sorted_total_ms)
            middle = count // 2
            median_ms = (
                sorted_total_ms[middle]
                if count % 2
                else (sorted_total_ms[middle - 1] + sorted_total_ms[middle]) / 2.0
            )
            p90_index = max(0, (9 * count + 9) // 10 - 1)
            print(
                "[DG_CANVAS_TIMING] "
                f"canvas={canvas_index} diffusion_steps={count} "
                f"model_forward_mean_ms={sum(model_forward_ms_values) / count:.3f} "
                f"sampler_mean_ms={sum(sampler_ms_values) / count:.3f} "
                f"total_step_mean_ms={sum(total_step_ms_values) / count:.3f} "
                f"total_step_median_ms={median_ms:.3f} "
                f"total_step_p90_ms={sorted_total_ms[p90_index]:.3f} "
                f"total_canvas_diffusion_ms={sum(total_step_ms_values):.3f} "
                f"graph_first_steps={graph_first_steps} "
                f"graph_steady_steps={graph_steady_steps} "
                f"eager_steps={eager_steps} "
                f"sampler_graph_capture_steps={sampler_graph_capture_steps} "
                f"sampler_graph_replay_steps={sampler_graph_replay_steps} "
                f"sampler_eager_steps={sampler_eager_steps} "
                f"sampler_backend={getattr(self, 'sampler_backend', 'multinomial')}",
                flush=True,
            )

        # One D2H copy for the whole batch, so the scheduler's per-request
        # tolist() reads host memory.
        argmax = argmax.cpu()
        next_token_ids = [argmax[i] for i in range(bs)]
        return out.logits_output, next_token_ids, out.can_run_graph


Algorithm = Gemma4Renoise
