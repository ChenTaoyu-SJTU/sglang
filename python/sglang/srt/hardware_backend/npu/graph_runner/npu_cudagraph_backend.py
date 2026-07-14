"""NPUCudaGraphBackend — Ascend NPU full-graph capture (torch.npu.NPUGraph).

Mirrors FullCudaGraphBackend with two differences:
  - Captures via torch.npu.graph(...) into torch.npu.NPUGraph.
  - replay_with_input_update(shape_key, seq_lens, attr_name) rebinds
    the recorded graph's input bindings for variable seq_lens at replay
    time (NPU's NPUGraph.update(...) API).

torch.npu is imported lazily inside methods so the module loads on
non-NPU hosts.
"""

from __future__ import annotations

import logging
import os
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Sequence

import numpy as np
import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.base_cuda_graph_backend import (
    BaseCudaGraphBackend,
)
from sglang.srt.utils import empty_context, get_bool_env_var
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DllmGraphUpdateSlot:
    """One torch-npu dispatch record and its SGLang attention identity."""

    record_index: int
    op_name: str
    group: Optional[str] = None
    layer_id: Optional[int] = None
    phase: Optional[str] = None


class NPUCudaGraphBackend(BaseCudaGraphBackend):
    """One torch.npu.NPUGraph per shape; attention metadata captured
    inside the graph. replay_with_input_update substitutes fresh
    seq_lens without re-recording."""

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
    ) -> None:
        self._graphs: Dict[Any, Any] = {}
        self._outputs: Dict[Any, Any] = {}
        self._pool = None
        self._device_module = cuda_graph_runner.device_module
        self._tp_group = cuda_graph_runner.model_runner.tp_group
        self._capture_stream = None
        self._memory_saver_adapter: Optional[Any] = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
            and get_bool_env_var("SGLANG_MEMORY_SAVER_CUDA_GRAPH")
        )
        self._enable_torch_compile = getattr(
            cuda_graph_runner, "enable_torch_compile", False
        )
        self._cuda_graph_runner = cuda_graph_runner
        self._dllm_graph_update_plans: Dict[Any, tuple[DllmGraphUpdateSlot, ...]] = {}

    def _get_dllm_fia_capture_backend(self):
        backend = getattr(self._cuda_graph_runner, "attn_backend", None)
        grouped_fia_requested = (
            getattr(self._cuda_graph_runner, "is_dllm", False)
            and os.getenv("SGLANG_DG_WINDOW_ATTN_BACKEND", "pfa").lower() == "fia_v2"
        )
        is_hybrid = hasattr(backend, "prefill_backend") and hasattr(
            backend, "decode_backend"
        )
        is_tbo = hasattr(backend, "primary") and hasattr(backend, "children")
        is_pdmux = getattr(self._cuda_graph_runner, "enable_pdmux", False)
        if grouped_fia_requested and (is_hybrid or is_tbo or is_pdmux):
            raise RuntimeError(
                "Grouped dLLM FIA V2 NPU graph currently requires a direct "
                "Ascend attention backend; HybridAttnBackend, TboAttnBackend, "
                "and PDMux need per-dispatch metadata-owner binding"
            )
        if backend is None or not hasattr(backend, "begin_dllm_fia_graph_capture"):
            if grouped_fia_requested:
                raise RuntimeError(
                    "Grouped dLLM FIA V2 NPU graph could not resolve its direct "
                    "Ascend attention backend"
                )
            return None
        return backend

    @staticmethod
    def _graph_dispatch_records(graph) -> Sequence[Any]:
        dispatch_mode = getattr(graph, "graph_dispatch_mode", None)
        records = getattr(dispatch_mode, "graph_dispatch_records", None)
        if records is None:
            raise RuntimeError(
                "torch-npu graph does not expose graph_dispatch_records; "
                "cannot safely update grouped dLLM FIA V2 lengths"
            )
        return records

    @staticmethod
    def _record_op_name(record: Any) -> str:
        op = getattr(record, "op_cache_entry", None)
        return getattr(op, "__name__", str(op))

    @classmethod
    def _is_fia_v2_record(cls, record: Any) -> bool:
        return "npu_fused_infer_attention_score_v2" in cls._record_op_name(record)

    @staticmethod
    def _record_kwarg(record: Any, name: str, positional_index: int):
        kwargs = getattr(record, "kwargs", {}) or {}
        if name in kwargs:
            return kwargs[name]
        args = getattr(record, "args", ()) or ()
        if len(args) > positional_index:
            return args[positional_index]
        return None

    @classmethod
    def _build_dllm_graph_update_plan(
        cls,
        graph: Any,
        identities: Sequence[Any],
    ) -> tuple[DllmGraphUpdateSlot, ...]:
        records = cls._graph_dispatch_records(graph)
        identities = tuple(identities)
        if not identities:
            raise RuntimeError("dLLM FIA V2 capture produced no attention identities")

        layer_ids = [identity.layer_id for identity in identities]
        if len(set(layer_ids)) != len(layer_ids):
            raise RuntimeError(
                "dLLM FIA V2 capture contains duplicate decoder layer identities: "
                f"{layer_ids}"
            )

        identity_index = 0
        plan = []
        for record_index, record in enumerate(records):
            op_name = cls._record_op_name(record)
            if not cls._is_fia_v2_record(record):
                plan.append(
                    DllmGraphUpdateSlot(
                        record_index=record_index,
                        op_name=op_name,
                    )
                )
                continue

            if identity_index >= len(identities):
                raise RuntimeError(
                    "captured more FIA V2 dispatch records than SGLang dLLM "
                    f"identities: record_index={record_index}, op={op_name}"
                )
            identity = identities[identity_index]
            identity_index += 1
            group = getattr(identity.group, "value", identity.group)
            if group not in ("full", "window") or identity.phase != "decoder":
                raise RuntimeError(f"invalid dLLM FIA capture identity: {identity}")

            kwargs = getattr(record, "kwargs", {}) or {}
            args = getattr(record, "args", ()) or ()
            if "actual_seq_kvlen" not in kwargs and len(args) <= 8:
                raise RuntimeError(
                    "captured FIA V2 record has no updateable actual_seq_kvlen: "
                    f"record_index={record_index}, op={op_name}"
                )
            atten_mask = cls._record_kwarg(record, "atten_mask", 6)
            if group == "window" and atten_mask is None:
                raise RuntimeError(
                    "Window FIA V2 capture record is missing its compact mask: "
                    f"layer={identity.layer_id}, record_index={record_index}"
                )
            if group == "full" and atten_mask is not None:
                raise RuntimeError(
                    "Full FIA V2 capture record unexpectedly has an attention mask: "
                    f"layer={identity.layer_id}, record_index={record_index}"
                )
            plan.append(
                DllmGraphUpdateSlot(
                    record_index=record_index,
                    op_name=op_name,
                    group=group,
                    layer_id=identity.layer_id,
                    phase=identity.phase,
                )
            )

        if identity_index != len(identities):
            remaining = identities[identity_index:]
            raise RuntimeError(
                "captured fewer FIA V2 dispatch records than SGLang dLLM "
                f"identities; unmatched={remaining}"
            )
        return tuple(plan)

    def build_dllm_cpu_update_input(
        self,
        shape_key: ShapeKey,
        group_kv_lens: Dict[str, Sequence[int]],
    ) -> list[dict[str, Any]]:
        """Build the strictly record-aligned torch-npu update payload."""
        plan = self._dllm_graph_update_plans.get(shape_key)
        if plan is None:
            raise RuntimeError(f"no dLLM FIA V2 update plan for graph {shape_key}")
        records = self._graph_dispatch_records(self._graphs[shape_key])
        if len(plan) != len(records):
            raise RuntimeError(
                "dLLM FIA V2 update plan no longer matches graph records: "
                f"plan={len(plan)}, records={len(records)}"
            )

        required_groups = {slot.group for slot in plan if slot.group is not None}
        normalized = {
            group: list(group_kv_lens[group])
            for group in required_groups
            if group in group_kv_lens
        }
        missing_groups = required_groups - normalized.keys()
        if missing_groups:
            raise RuntimeError(
                f"missing dLLM FIA V2 replay lengths for groups {missing_groups}"
            )
        bucket_sizes = {len(lengths) for lengths in normalized.values()}
        if len(bucket_sizes) != 1 or not bucket_sizes or next(iter(bucket_sizes)) == 0:
            raise RuntimeError(
                "dLLM FIA V2 group lengths must share one non-zero graph bucket: "
                f"sizes={bucket_sizes}"
            )
        if any(length <= 0 for lengths in normalized.values() for length in lengths):
            raise RuntimeError("dLLM FIA V2 KV lengths must be positive")
        if "full" in normalized and "window" in normalized:
            for full_len, window_len in zip(
                normalized["full"], normalized["window"], strict=True
            ):
                if window_len > full_len:
                    raise RuntimeError(
                        "Window FIA V2 physical KV length exceeds Full length: "
                        f"window={window_len}, full={full_len}"
                    )

        cpu_update_input = [
            (
                {"actual_seq_kvlen": normalized[slot.group]}
                if slot.group is not None
                else {}
            )
            for slot in plan
        ]
        if len(cpu_update_input) != len(records):
            raise RuntimeError("dLLM FIA V2 update payload is not record-aligned")
        if len(cpu_update_input) == 1:
            raise RuntimeError(
                "refusing torch-npu's single-record broadcast update for grouped dLLM FIA"
            )
        return cpu_update_input

    @contextmanager
    def capture_session(self, stream):
        if self._pool is None:
            self._pool = self._device_module.graph_pool_handle()
        set_graph_pool_id(self._pool)
        self._capture_stream = stream
        try:
            yield
        finally:
            self._capture_stream = None

    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        dummies: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        import torch_npu  # noqa: F401  (verifies NPU availability)

        self._dllm_graph_update_plans.pop(shape_key, None)

        # Two warmups so kernels are loaded and one-time setup is paid before capture.
        # post_warmup_hook lets the attention backend reset state that warmup mutated.
        for _ in range(2):
            self._device_module.synchronize()
            self._tp_group.barrier()
            forward_fn()
            if post_warmup_hook is not None:
                post_warmup_hook()

        graph = torch.npu.NPUGraph()

        if self._enable_torch_compile:
            skip_guard_context = torch.compiler.set_stance(skip_guard_eval_unsafe=True)
        else:
            skip_guard_context = empty_context()

        graph_ctx: Callable[..., AbstractContextManager]
        if (
            self._memory_saver_adapter is not None
            and self._memory_saver_adapter.enabled
        ):
            graph_ctx = partial(
                self._memory_saver_adapter.cuda_graph,
                tag=GPU_MEMORY_TYPE_CUDA_GRAPH,
            )
        else:
            graph_ctx = torch.npu.graph

        capture_backend = self._get_dllm_fia_capture_backend()
        capture_started = False
        identities = ()
        if capture_backend is not None:
            capture_started = capture_backend.begin_dllm_fia_graph_capture()
        try:
            with skip_guard_context, graph_ctx(
                graph,
                pool=self._pool,
                stream=self._capture_stream,
                auto_dispatch_capture=True,
            ):
                out = forward_fn()
        finally:
            if capture_started:
                identities = capture_backend.end_dllm_fia_graph_capture()

        if capture_started:
            plan = self._build_dllm_graph_update_plan(graph, identities)
            self._dllm_graph_update_plans[shape_key] = plan
            group_counts = {
                group: sum(slot.group == group for slot in plan)
                for group in ("full", "window")
            }
            logger.info(
                "[DG_FIA_V2_CAPTURE_PLAN] shape=%s records=%s full=%s window=%s",
                shape_key,
                len(plan),
                group_counts["full"],
                group_counts["window"],
            )

        self._graphs[shape_key] = graph
        self._outputs[shape_key] = out

    def can_run(self, forward_batch: ForwardBatch, shape_key: ShapeKey) -> bool:
        return shape_key in self._graphs

    @contextmanager
    def replay_session(self):
        yield

    def replay(
        self,
        shape_key: ShapeKey,
        static_forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any:
        self._graphs[shape_key].replay()
        return self._outputs[shape_key]

    def replay_with_input_update(
        self,
        shape_key: ShapeKey,
        seq_lens: Any,
        attr_name: str = None,
        attr_type: Any = None,
        cpu_update_input: list = None,
    ) -> Any:
        """Rebind seq_lens on the recorded NPU graph, then replay.

        The update must complete before replay starts: a partial torch-npu
        dispatch update can leave replay waiting on an event that was never
        recorded.

        Two calling conventions:
        1. (legacy) seq_lens + attr_name + attr_type:
           Constructs cpu_update_input=[{attr_name: seq_lens}] internally.
        2. cpu_update_input: A list of {attr_name: seq_lens} dicts,
           one per speculative step.  Used by EAGLE draft runners.
        """
        if cpu_update_input is None:
            if isinstance(attr_type, torch.Tensor):
                seq_lens = torch.from_numpy(np.array(seq_lens).astype(np.int32))
            cpu_update_input = [{attr_name: seq_lens}]

        graph = self._graphs[shape_key]
        try:
            graph.update(cpu_update_input=cpu_update_input)
        except BaseException as exc:
            raise RuntimeError("NPU graph input update failed") from exc
        graph.replay()
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        self._graphs.clear()
        self._outputs.clear()
        self._dllm_graph_update_plans.clear()
        self._pool = None
