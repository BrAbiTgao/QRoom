"""Diagnostic scheduler for the pinned vLLM V1, one full-attention group."""

import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

from eviction import RA_CLOCKS, RATLRU, TailPolicy
from feedback import WINDOWS, WindowPolicy
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager


class PolicyScheduler(AsyncScheduler):
    """Single GPU experiment. No changes to request admission or batching."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        manager = self.kv_cache_manager
        pool = manager.block_pool
        groups = manager.coordinator.single_type_managers
        if (
            not pool.enable_caching
            or len(groups) != 1
            or type(groups[0]) is not FullAttentionManager
            or pool.hash_block_size != groups[0].block_size
            or self.connector is not None
        ):
            raise ValueError(
                "Requires one dense attention group with matching page and hash size"
            )
        name = os.environ.get("APC_POLICY", "lru")
        self.policy_hook = None
        self._feedback = None
        if name in RA_CLOCKS:
            if (
                int(os.environ.get("XI", "2048")),
                int(os.environ.get("QHAT", "144")),
            ) != (2048, 144):
                raise ValueError("RA-TLRU V1 requires xi=2048 and qhat=144")
            self.policy_hook = RATLRU(name, pool.hash_block_size)
        elif name in WINDOWS:
            self._feedback = Path(os.environ["APC_FEEDBACK"]).open("x", buffering=1)  # noqa: SIM115
            writer = None

            def record(row):
                nonlocal writer
                if writer is None:
                    writer = csv.DictWriter(
                        self._feedback, fieldnames=row, lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)

            self.policy_hook = WindowPolicy(
                name,
                int(os.environ["KV_BLOCKS"]),
                pool.hash_block_size,
                budget=int(os.environ.get("XI", "2048")),
                qhat=int(os.environ.get("QHAT", "144")),
                emit=record,
            )
        elif name != "lru":
            self.policy_hook = TailPolicy(
                name,
                pool.hash_block_size,
                int(os.environ.get("QUANTUM", "1024")),
                int(os.environ.get("XI", "2048")),
                int(os.environ.get("QHAT", "144")),
                horizon=int(os.environ.get("AGE_HORIZON", "16")),
                clock_kind=os.environ.get("AGE_CLOCK", "request"),
            )
        if self.policy_hook:
            self.policy_hook.attach(pool)
            if self.policy_hook.released is not None:
                print(
                    f"APC age enabled: {name} H={self.policy_hook.horizon} clock={self.policy_hook.clock_kind}",
                    flush=True,
                )

    def add_request(self, request):
        if self.policy_hook and not request.cache_salt:
            self.policy_hook.fallback("missing private salt")
        if isinstance(self.policy_hook, RATLRU):
            self.policy_hook.arrival(time.monotonic_ns())
        if self._feedback is not None:
            request.apc_arrival_ns = time.monotonic_ns()
        return super().add_request(request)

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        if (
            self._feedback is not None
            and new_token_ids
            and not is_stale
            and not request.num_output_tokens
            and request.block_hashes
        ):
            key = make_block_hash_with_group_id(request.block_hashes[0], 0)
            late = time.monotonic_ns() - request.apc_arrival_ns > 300_000_000
            self.policy_hook.first_token(key, late, rid=request.request_id)
        return super()._update_request_with_output(request, new_token_ids, is_stale)

    def shutdown(self):
        if self._feedback is not None:
            self._feedback.close()
        if self.policy_hook and self.policy_hook.released is not None:
            print(f"APC age blocks: {self.policy_hook.aged_blocks}", flush=True)
        return super().shutdown()


class TracingScheduler(PolicyScheduler):
    """Observe native allocation decisions without changing the eviction order."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        manager = self.kv_cache_manager
        pool = manager.block_pool
        # Engine lifetime; closed by the scheduler's shutdown hook.
        self._events = Path(os.environ["APC_TRACE"]).open("x", buffering=1)  # noqa: SIM115
        self._emit(
            "pool",
            usable=pool.get_num_free_blocks(),
            block=pool.hash_block_size,
            policy=self.policy_hook.name if self.policy_hook else "lru",
        )
        owners = [None] * pool.num_gpu_blocks
        queue = pool.free_block_queue
        pop = queue.popleft_n
        allocate = manager.allocate_slots
        active = None

        def observe_pop(n):
            # At this point the queue already chose victims, but BlockPool has
            # not yet removed their old hashes or assigned new references.
            before = self.policy_hook.aged_blocks if self.policy_hook else 0
            blocks = pop(n)
            victims = Counter()
            for block in blocks:
                idx = block.block_id
                if block.block_hash is not None:
                    assert block.ref_cnt == 0
                    victims[owners[idx] or "unknown"] += 1
                owners[idx] = active
            if n:
                self._emit(
                    "pop",
                    rid=active,
                    blocks=n,
                    victims=victims,
                    aged=self.policy_hook.aged_blocks - before
                    if self.policy_hook
                    else 0,
                    fallback=self.policy_hook.disabled if self.policy_hook else None,
                )
            return blocks

        def observe_allocate(
            request, num_new_tokens, num_new_computed_tokens=0, *other, **options
        ):
            nonlocal active
            active = request.request_id
            try:
                result = allocate(
                    request, num_new_tokens, num_new_computed_tokens, *other, **options
                )
                if result is not None and not request.num_computed_tokens:
                    self._emit(
                        "admit",
                        rid=active,
                        hit=num_new_computed_tokens,
                        prompt=request.num_prompt_tokens,
                        preemptions=request.num_preemptions,
                    )
                return result
            finally:
                active = None

        queue.popleft_n = observe_pop
        manager.allocate_slots = observe_allocate

    def _emit(self, kind, **data):
        event = {"event": kind, "ns": time.monotonic_ns(), **data}
        self._events.write(json.dumps(event, separators=(",", ":")) + "\n")

    def add_request(self, request):
        self._emit("enqueue", rid=request.request_id)
        return super().add_request(request)

    def shutdown(self):
        try:
            super().shutdown()
        finally:
            self._events.close()
