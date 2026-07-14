"""Regression tests for the exact dLLM canvas headroom boundary."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.dllm.mixin.req import DllmReqPhase  # noqa: E402
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin  # noqa: E402
from sglang.srt.managers.schedule_policy import PrefillAdder  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_scheduler(*, headroom: int, has_holder: bool = True):
    holder = SimpleNamespace(
        dllm_phase=DllmReqPhase.STAGING_DECODE,
        output_ids=[],
        return_logprob=False,
    )
    incoming = SimpleNamespace()
    holders = [holder] if has_holder else []
    manager = SimpleNamespace(
        waiting_queue=holders.copy(),
        staging_queue=holders.copy(),
        add_waiting_reqs=MagicMock(),
    )
    scheduler = SimpleNamespace(
        running_batch=SimpleNamespace(reqs=[]),
        dllm_manager=manager,
        waiting_queue=[incoming],
        dllm_config=SimpleNamespace(block_size=256, max_running_requests=2),
        token_to_kv_pool_allocator=SimpleNamespace(page_size=128),
        tree_cache=MagicMock(),
        output_streamer=SimpleNamespace(stream_output=MagicMock()),
        _dllm_pool_headroom=MagicMock(return_value=headroom),
    )
    return scheduler, holder, incoming


class TestDllmPoolHeadroom(CustomTestCase):
    def test_uniform_dllm_budget_reserves_only_new_canvas_pages(self):
        adder = SimpleNamespace(
            dllm_config=SimpleNamespace(is_uniform=True),
            rem_chunk_tokens=None,
            tree_cache=SimpleNamespace(sliding_window_size=1023),
            page_size=128,
            ceil_paged_tokens=lambda tokens: ((tokens + 127) // 128) * 128,
        )

        budget = PrefillAdder._swa_budget_for_req(adder, extend_input_len=256)

        self.assertEqual(budget, 256)

    def test_non_dllm_budget_keeps_existing_window_reservation(self):
        adder = SimpleNamespace(
            dllm_config=None,
            rem_chunk_tokens=None,
            tree_cache=SimpleNamespace(sliding_window_size=1023),
            page_size=128,
            ceil_paged_tokens=lambda tokens: ((tokens + 127) // 128) * 128,
        )

        budget = PrefillAdder._swa_budget_for_req(adder, extend_input_len=256)

        self.assertEqual(budget, 1023 + 128)

    def test_exact_canvas_plus_page_headroom_protects_existing_holder(self):
        scheduler, _, incoming = _make_scheduler(headroom=256 + 128)

        SchedulerDllmMixin._fetch_waiting_reqs(scheduler)

        scheduler.dllm_manager.add_waiting_reqs.assert_not_called()
        self.assertEqual(scheduler.waiting_queue, [incoming])

    def test_one_slot_above_canvas_plus_page_admits_waiting_request(self):
        scheduler, _, incoming = _make_scheduler(headroom=256 + 128 + 1)

        SchedulerDllmMixin._fetch_waiting_reqs(scheduler)

        scheduler.dllm_manager.add_waiting_reqs.assert_called_once_with([incoming])
        self.assertEqual(scheduler.waiting_queue, [])

    def test_empty_manager_can_admit_at_exact_boundary(self):
        scheduler, _, incoming = _make_scheduler(
            headroom=256 + 128,
            has_holder=False,
        )

        SchedulerDllmMixin._fetch_waiting_reqs(scheduler)

        scheduler.dllm_manager.add_waiting_reqs.assert_called_once_with([incoming])
        self.assertEqual(scheduler.waiting_queue, [])

    def test_one_slot_below_canvas_plus_page_keeps_backpressure(self):
        scheduler, _, incoming = _make_scheduler(headroom=256 + 128 - 1)

        SchedulerDllmMixin._fetch_waiting_reqs(scheduler)

        scheduler.dllm_manager.add_waiting_reqs.assert_not_called()
        self.assertEqual(scheduler.waiting_queue, [incoming])

    def test_exact_canvas_plus_page_headroom_is_not_deadlock(self):
        scheduler, holder, _ = _make_scheduler(headroom=256 + 128)

        with patch(
            "sglang.srt.dllm.mixin.scheduler.release_kv_cache"
        ) as release_kv_cache:
            SchedulerDllmMixin._break_dllm_pool_deadlock(scheduler)

        release_kv_cache.assert_not_called()
        scheduler.output_streamer.stream_output.assert_not_called()
        self.assertEqual(scheduler.dllm_manager.waiting_queue, [holder])
        self.assertEqual(scheduler.dllm_manager.staging_queue, [holder])


if __name__ == "__main__":
    unittest.main()
