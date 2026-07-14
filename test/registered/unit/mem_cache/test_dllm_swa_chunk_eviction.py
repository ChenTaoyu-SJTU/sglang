"""Regression tests for DiffusionGemma SWAChunkCache eviction boundaries."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_batch(*, page_size: int, is_chunk_cache: bool, algorithm: str | None):
    tree_cache = SimpleNamespace(
        supports_swa=lambda: True,
        is_chunk_cache=lambda: is_chunk_cache,
        sliding_window_size=1023,
        page_size=page_size,
    )
    return SimpleNamespace(
        tree_cache=tree_cache,
        req_to_token_pool=SimpleNamespace(req_to_token=MagicMock()),
        token_to_kv_pool_allocator=SimpleNamespace(free_swa=MagicMock()),
        dllm_config=(
            None if algorithm is None else SimpleNamespace(algorithm=algorithm)
        ),
    )


def _make_req():
    return SimpleNamespace(
        req_pool_idx=0,
        cache_protected_len=0,
        swa_evicted_seqlen=0,
    )


class TestDiffusionGemmaSWAChunkEviction(CustomTestCase):
    def test_only_diffusion_gemma_chunk_cache_restores_semantic_window(self):
        cases = (
            (True, "Gemma4Renoise", 1024, True),
            (True, None, 1023, True),
            (True, "OtherDllmAlgorithm", 1023, True),
            (False, "Gemma4Renoise", 1023, False),
        )

        for is_chunk_cache, algorithm, expected_window, expected_drop in cases:
            with self.subTest(
                is_chunk_cache=is_chunk_cache,
                algorithm=algorithm,
            ):
                batch = _make_batch(
                    page_size=128,
                    is_chunk_cache=is_chunk_cache,
                    algorithm=algorithm,
                )
                with patch(
                    "sglang.srt.managers.schedule_batch." "free_swa_out_of_window_slots"
                ) as free_swa:
                    ScheduleBatch._evict_swa(batch, _make_req(), pre_len=1151)

                kwargs = free_swa.call_args.kwargs
                self.assertEqual(kwargs["sliding_window_size"], expected_window)
                self.assertEqual(kwargs["drop_page_margin"], expected_drop)

    def test_semantic_window_preserves_boundary_for_every_page_residue(self):
        for page_size in (128, 256):
            batch = _make_batch(
                page_size=page_size,
                is_chunk_cache=True,
                algorithm="Gemma4Renoise",
            )
            for residue in range(page_size):
                with self.subTest(page_size=page_size, residue=residue):
                    pre_len = 4096 + residue
                    req = _make_req()

                    ScheduleBatch._evict_swa(batch, req, pre_len=pre_len)

                    expected_frontier = ((pre_len - 1024) // page_size) * page_size
                    retained_history = pre_len - req.swa_evicted_seqlen
                    self.assertEqual(req.swa_evicted_seqlen, expected_frontier)
                    self.assertGreaterEqual(retained_history, 1024)
                    self.assertLessEqual(retained_history, 1024 + page_size - 1)
                    self.assertLessEqual(
                        retained_history + 256,
                        1024 + 256 + page_size - 1,
                    )

    def test_short_prefix_never_evicts(self):
        for page_size in (128, 256):
            batch = _make_batch(
                page_size=page_size,
                is_chunk_cache=True,
                algorithm="Gemma4Renoise",
            )
            for pre_len in (0, 1, 1023, 1024):
                with self.subTest(page_size=page_size, pre_len=pre_len):
                    req = _make_req()
                    ScheduleBatch._evict_swa(batch, req, pre_len=pre_len)
                    self.assertEqual(req.swa_evicted_seqlen, 0)

    def test_boundary_residue_no_longer_drops_the_1024th_history_token(self):
        for page_size in (128, 256):
            pre_len = 4096 + page_size - 1
            batch = _make_batch(
                page_size=page_size,
                is_chunk_cache=True,
                algorithm="Gemma4Renoise",
            )
            req = _make_req()

            ScheduleBatch._evict_swa(batch, req, pre_len=pre_len)

            boundary_token = pre_len - 1024
            self.assertLess(req.swa_evicted_seqlen, boundary_token + 1)
            self.assertEqual(pre_len - req.swa_evicted_seqlen, 1024 + page_size - 1)


if __name__ == "__main__":
    unittest.main()
