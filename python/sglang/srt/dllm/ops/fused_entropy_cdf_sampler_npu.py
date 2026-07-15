from __future__ import annotations

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl

DEFAULT_BLOCK_V = 4096


class SamplerOutput(NamedTuple):
    scaled_self_cond: torch.Tensor
    entropy: torch.Tensor
    argmax: torch.Tensor
    sampled: torch.Tensor


@triton.jit
def _block_stats_kernel(
    logits_ptr,
    temperature_state_ptr,
    scaled_ptr,
    block_max_ptr,
    block_sumexp_ptr,
    block_weighted_ptr,
    block_argmax_ptr,
    logits_stride_row,
    logits_stride_vocab,
    scaled_stride_row,
    scaled_stride_vocab,
    row_start,
    vocab_size,
    num_blocks,
    BLOCK_V: tl.constexpr,
):
    row = (tl.program_id(0) + row_start).to(tl.int64)
    block_id = tl.program_id(1).to(tl.int64)
    lane = tl.arange(0, BLOCK_V)
    vocab_offset = block_id * BLOCK_V + lane
    mask = vocab_offset < vocab_size
    temperature = tl.load(temperature_state_ptr).to(tl.float32)

    logits = tl.load(
        logits_ptr + row * logits_stride_row + vocab_offset * logits_stride_vocab,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    scaled = logits / temperature
    tl.store(
        scaled_ptr + row * scaled_stride_row + vocab_offset * scaled_stride_vocab,
        scaled,
        mask=mask,
    )

    local_max = tl.max(scaled, axis=0)
    exp_shifted = tl.where(mask, tl.exp(scaled - local_max), 0.0)
    local_sumexp = tl.sum(exp_shifted, axis=0)
    # Accumulate a block-local centered first moment.  Combining centered
    # moments in stage 2 avoids subtracting two large absolute-logit values
    # when the categorical distribution is sharp.
    local_weighted = tl.sum(
        exp_shifted * tl.where(mask, scaled - local_max, 0.0), axis=0
    )
    local_argmax = tl.argmax(scaled, axis=0).to(tl.int32)

    compact_offset = row * num_blocks + block_id
    tl.store(block_max_ptr + compact_offset, local_max)
    tl.store(block_sumexp_ptr + compact_offset, local_sumexp)
    tl.store(block_weighted_ptr + compact_offset, local_weighted)
    tl.store(block_argmax_ptr + compact_offset, local_argmax)


@triton.jit
def _row_reduce_and_choose_block_kernel(
    block_max_ptr,
    block_sumexp_ptr,
    block_weighted_ptr,
    block_argmax_ptr,
    lse_ptr,
    entropy_ptr,
    argmax_ptr,
    winning_block_ptr,
    residual_mass_ptr,
    seed_state_ptr,
    num_blocks,
    BLOCK_V: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block_id = tl.arange(0, BLOCK_N)
    mask = block_id < num_blocks
    compact_offset = row * num_blocks + block_id

    block_max = tl.load(
        block_max_ptr + compact_offset,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    block_sumexp = tl.load(
        block_sumexp_ptr + compact_offset,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    block_weighted = tl.load(
        block_weighted_ptr + compact_offset,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    row_max = tl.max(block_max, axis=0)
    block_scale = tl.where(mask, tl.exp(block_max - row_max), 0.0)
    row_sumexp = tl.sum(block_sumexp * block_scale, axis=0)
    centered_block_weighted = block_weighted + block_sumexp * tl.where(
        mask, block_max - row_max, 0.0
    )
    row_centered_weighted = tl.sum(
        tl.where(mask, centered_block_weighted * block_scale, 0.0), axis=0
    )
    row_lse = row_max + tl.log(row_sumexp)

    row_entropy = tl.log(row_sumexp) - row_centered_weighted / row_sumexp
    tl.store(lse_ptr + row, row_lse)
    tl.store(entropy_ptr + row, row_entropy)

    max_block = tl.argmax(block_max, axis=0).to(tl.int64)
    local_argmax = tl.load(block_argmax_ptr + row * num_blocks + max_block).to(tl.int64)
    tl.store(argmax_ptr + row, max_block * BLOCK_V + local_argmax)

    # Use one cumsum result as the source of truth for both the target range
    # and block selection.  A separate reduction can round slightly lower and
    # leave a tail target with no candidate.
    block_mass = block_sumexp * block_scale
    block_cdf = tl.cumsum(block_mass, axis=0)
    last_block = num_blocks - 1
    total_mass = tl.sum(
        tl.where(mask & (block_id == last_block), block_cdf, 0.0),
        axis=0,
    )
    seed_u32 = tl.load(seed_state_ptr).to(tl.uint32)
    row_i32 = row.to(tl.int32)
    uniform = tl.rand(seed_u32, row_i32)
    target_mass = uniform * total_mass
    candidates = mask & (block_cdf > target_mass)
    has_candidate = tl.sum(candidates.to(tl.int32), axis=0) > 0
    candidate_block = tl.argmax(candidates.to(tl.int32), axis=0).to(tl.int64)
    winning_block = tl.where(has_candidate, candidate_block, last_block)
    prefix_before = tl.sum(
        tl.where(mask & (block_id == winning_block - 1), block_cdf, 0.0),
        axis=0,
    )
    winning_mass = tl.sum(
        tl.where(mask & (block_id == winning_block), block_mass, 0.0),
        axis=0,
    )
    residual_fraction = (target_mass - prefix_before) / winning_mass
    residual_fraction = tl.maximum(0.0, tl.minimum(residual_fraction, 0.99999994))

    tl.store(winning_block_ptr + row, winning_block.to(tl.int32))
    tl.store(residual_mass_ptr + row, residual_fraction)


@triton.jit
def _resolve_cdf_in_block_kernel(
    scaled_ptr,
    winning_block_ptr,
    residual_mass_ptr,
    sampled_ptr,
    scaled_stride_row,
    scaled_stride_vocab,
    vocab_size,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    winning_block = tl.load(winning_block_ptr + row).to(tl.int64)
    residual_fraction = tl.load(residual_mass_ptr + row).to(tl.float32)

    lane = tl.arange(0, BLOCK_V)
    vocab_offset = winning_block * BLOCK_V + lane
    mask = vocab_offset < vocab_size
    scaled = tl.load(
        scaled_ptr + row * scaled_stride_row + vocab_offset * scaled_stride_vocab,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    last_valid = tl.minimum(BLOCK_V - 1, vocab_size - winning_block * BLOCK_V - 1)
    local_max = tl.max(scaled, axis=0)
    local_mass = tl.where(mask, tl.exp(scaled - local_max), 0.0)
    local_cdf = tl.cumsum(local_mass, axis=0)
    local_total = tl.sum(tl.where(mask & (lane == last_valid), local_cdf, 0.0), axis=0)
    local_target = residual_fraction * local_total
    candidates = mask & (local_cdf > local_target)
    has_candidate = tl.sum(candidates.to(tl.int32), axis=0) > 0
    local_sample = tl.argmax(candidates.to(tl.int32), axis=0).to(tl.int64)

    local_sample = tl.where(has_candidate, local_sample, last_valid)
    tl.store(sampled_ptr + row, winning_block * BLOCK_V + local_sample)


class FusedCdfSamplerWorkspace:
    """Fixed-address sampler workspace suitable for ACLGraph replay."""

    def __init__(
        self,
        rows: int,
        vocab_size: int,
        device: torch.device | str,
        *,
        block_v: int = DEFAULT_BLOCK_V,
    ) -> None:
        if rows <= 0 or vocab_size <= 0:
            raise ValueError(
                "rows and vocab_size must be positive, " f"got {(rows, vocab_size)}"
            )
        if block_v <= 0 or block_v & (block_v - 1):
            raise ValueError(f"block_v must be a positive power of two, got {block_v}")
        device = torch.device(device)
        if device.type == "cpu":
            raise ValueError("workspace requires a Triton-supported accelerator")

        self.rows = rows
        self.vocab_size = vocab_size
        self.device = device
        self.block_v = block_v
        self.num_blocks = triton.cdiv(vocab_size, block_v)
        self.block_n = triton.next_power_of_2(self.num_blocks)

        self.temperature_state = torch.empty(1, device=device, dtype=torch.float32)
        self.seed_state = torch.empty(1, device=device, dtype=torch.int64)

        self.scaled = torch.empty(
            (rows, vocab_size), device=device, dtype=torch.float32
        )
        block_shape = (rows, self.num_blocks)
        self.block_max = torch.empty(block_shape, device=device, dtype=torch.float32)
        self.block_sumexp = torch.empty(block_shape, device=device, dtype=torch.float32)
        self.block_weighted = torch.empty(
            block_shape, device=device, dtype=torch.float32
        )
        self.block_argmax = torch.empty(block_shape, device=device, dtype=torch.int32)

        self.lse = torch.empty(rows, device=device, dtype=torch.float32)
        self.entropy = torch.empty_like(self.lse)
        self.argmax = torch.empty(rows, device=device, dtype=torch.int64)
        self.winning_block = torch.empty(rows, device=device, dtype=torch.int32)
        self.residual_mass = torch.empty_like(self.lse)
        self.sampled = torch.empty_like(self.argmax)
        self._output = SamplerOutput(
            self.scaled,
            self.entropy,
            self.argmax,
            self.sampled,
        )

    @classmethod
    def estimate_nbytes(
        cls,
        rows: int,
        vocab_size: int,
        *,
        block_v: int = DEFAULT_BLOCK_V,
    ) -> int:
        num_blocks = triton.cdiv(vocab_size, block_v)
        state_bytes = 4 + 8
        scaled_bytes = rows * vocab_size * 4
        block_bytes = rows * num_blocks * (3 * 4 + 4)
        row_bytes = rows * (3 * 4 + 2 * 8 + 4)
        return state_bytes + scaled_bytes + block_bytes + row_bytes

    @classmethod
    def for_logits(
        cls,
        logits: torch.Tensor,
        *,
        block_v: int = DEFAULT_BLOCK_V,
    ) -> FusedCdfSamplerWorkspace:
        if logits.ndim != 2:
            raise ValueError(
                f"logits must have shape [rows, vocab], got {logits.shape}"
            )
        return cls(*logits.shape, logits.device, block_v=block_v)

    @property
    def nbytes(self) -> int:
        return self.estimate_nbytes(self.rows, self.vocab_size, block_v=self.block_v)

    def update_state(self, temperature: float, seed: int) -> None:
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        self.temperature_state.fill_(float(temperature))
        self.seed_state.fill_(int(seed) & 0xFFFFFFFF)

    def _validate_logits(self, logits: torch.Tensor) -> None:
        if logits.shape != (self.rows, self.vocab_size):
            raise ValueError(
                "logits shape must match captured workspace shape: "
                f"expected {(self.rows, self.vocab_size)}, "
                f"got {tuple(logits.shape)}"
            )
        if logits.dtype != torch.float32:
            raise TypeError(f"logits must be FP32, got {logits.dtype}")
        if logits.device != self.device:
            raise ValueError(
                "logits device must match workspace: "
                f"{logits.device} != {self.device}"
            )

    def run(self, logits: torch.Tensor) -> SamplerOutput:
        """Launch into preallocated buffers without device allocation."""
        self._validate_logits(logits)
        max_rows_per_launch = max(1, 65535 // self.num_blocks)
        for row_start in range(0, self.rows, max_rows_per_launch):
            launch_rows = min(max_rows_per_launch, self.rows - row_start)
            _block_stats_kernel[(launch_rows, self.num_blocks)](
                logits,
                self.temperature_state,
                self.scaled,
                self.block_max,
                self.block_sumexp,
                self.block_weighted,
                self.block_argmax,
                logits.stride(0),
                logits.stride(1),
                self.scaled.stride(0),
                self.scaled.stride(1),
                row_start,
                self.vocab_size,
                self.num_blocks,
                BLOCK_V=self.block_v,
            )
        _row_reduce_and_choose_block_kernel[(self.rows,)](
            self.block_max,
            self.block_sumexp,
            self.block_weighted,
            self.block_argmax,
            self.lse,
            self.entropy,
            self.argmax,
            self.winning_block,
            self.residual_mass,
            self.seed_state,
            self.num_blocks,
            BLOCK_V=self.block_v,
            BLOCK_N=self.block_n,
        )
        _resolve_cdf_in_block_kernel[(self.rows,)](
            self.scaled,
            self.winning_block,
            self.residual_mass,
            self.sampled,
            self.scaled.stride(0),
            self.scaled.stride(1),
            self.vocab_size,
            BLOCK_V=self.block_v,
        )
        return self._output
