"""P11 only: measure the same scheduler paths on a drained, hot V1 engine."""

import json
import os
import time
from itertools import islice
from pathlib import Path

from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from agent_lane import AgentLane
from analyze import rid
from apc_probe import PolicyScheduler
from cohort_diag import ResourceProbe
from cohort_lane import COHORT_ARMS, RANKED, RankedLane
from eviction import RA_WINDOW_MS, RATLRU, TailPolicy
from return_lane import ReturnLane
from waiting_policy import WaitingPolicy
from working_lane import POLICIES, WorkingLane

# Only the closed-loop queue benchmark can switch admission rules.
LANES = {
    "q-fit": {"limit": 8},
    "q-fit12": {"limit": 12},
    "q-pace": {"limit": 12, "spacing": 1, "burst": 2},
    "pace": {"limit": 12, "spacing": 1, "burst": 2},
}


class BenchmarkScheduler(PolicyScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        manager = self.kv_cache_manager
        pool = manager.block_pool
        self._queue_bench = os.environ.get("APC_QUEUE_BENCH") == "1"
        self._pages = int(os.environ["KV_BLOCKS"]) if self._queue_bench else 8191
        if (
            self.policy_hook
            or pool.num_gpu_blocks != self._pages + 1
            or pool.hash_block_size != 16
        ):
            raise ValueError(
                f"Expected native LRU and {self._pages} usable 16-token pages"
            )
        self._marker = os.environ["APC_P11_NONCE"] + ":"
        self._results = Path(os.environ["APC_P11_RESULTS"])
        self._arm = None
        self._recording = False
        self._lane = None
        self._cohort = os.environ.get("APC_COHORT_BENCH") == "1"
        self._resources = None
        if self._queue_bench and self.cache_aware_window:
            raise ValueError("Queue baselines require FCFS by default")
        queue = pool.free_block_queue
        # Restore all four original methods before attaching the next arm.
        self._native = [
            (obj, key, getattr(obj, key))
            for obj, key in (
                (queue, "append_n"),
                (queue, "popleft_n"),
                (pool, "touch"),
                (pool, "reset_prefix_cache"),
            )
        ]
        allocate = manager.allocate_slots
        get_blocks = pool.get_new_blocks

        def observe(
            request, num_new_tokens, num_new_computed_tokens=0, *args, **kwargs
        ):
            # This occurs after the native prefix lookup, before any KV touch,
            # allocation or bypass. Decline only the next new call for this step.
            if (
                self._recording
                and self._resources
                and self._resources.gate
                and not request.num_computed_tokens
                and not request.num_preemptions
                and self._resources.postpone(self, request, num_new_computed_tokens)
            ):
                return None
            result = allocate(
                request, num_new_tokens, num_new_computed_tokens, *args, **kwargs
            )
            if self._recording and self._resources:
                if result is None and not request.num_computed_tokens:
                    self._resources.denied(self.waiting, pool)
                if (
                    result is not None
                    and not request.num_computed_tokens
                    and request.num_preemptions
                ):
                    self._resources.resumed.append(
                        (
                            request.request_id,
                            time.monotonic_ns(),
                            num_new_computed_tokens,
                            request.num_preemptions,
                        )
                    )
                    return result
            if (
                self._recording
                and result is not None
                and not request.num_computed_tokens
            ):
                self._admit.append(
                    (
                        request.request_id,
                        time.monotonic_ns(),
                        num_new_computed_tokens,
                        request.num_preemptions,
                    )
                )
                if isinstance(self.policy_hook, WaitingPolicy):
                    self.policy_hook.admit(
                        make_block_hash_with_group_id(request.block_hashes[0], 0)
                    )
                if self._lane is not None:
                    if isinstance(self._lane, AgentLane):
                        self._lane.admit(request.request_id, self._admit[-1][1])
                    else:
                        self._lane.admit(request.request_id)
            return result

        def count(n):
            blocks = get_blocks(n)
            if self._recording:
                self._allocated += len(blocks)
                if blocks:
                    self._last_alloc = time.monotonic_ns()
            return blocks

        manager.allocate_slots = observe
        pool.get_new_blocks = count

    def _free_request(self, request, *args, **kwargs):
        if self._recording and self._resources:
            self._resources.finishes.append(
                (request.request_id, time.monotonic_ns(), request.num_output_tokens)
            )
        if self._recording and isinstance(self._lane, RankedLane):
            self._lane.finished(
                request.request_id, request.num_prompt_tokens, request.num_output_tokens
            )
        return super()._free_request(request, *args, **kwargs)

    def _preempt_request(self, request, *args, **kwargs):
        if self._recording and self._resources:
            self._resources.preempted = True
            self._resources.preempt.append(
                (
                    request.request_id,
                    time.monotonic_ns(),
                    request.num_computed_tokens,
                    request.num_preemptions + 1,
                    request.num_in_flight_tokens,
                )
            )
        return super()._preempt_request(request, *args, **kwargs)

    def _boundary(self, arm):
        pool = self.kv_cache_manager.block_pool
        if (
            self.get_num_unfinished_requests()
            or pool.get_num_free_blocks() != self._pages
        ):
            raise RuntimeError("Cannot change policy on a live engine")
        hook = self.policy_hook
        if self._recording:
            snapshot = {
                "arm": self._arm,
                "enqueue": self._enqueue,
                "admit": self._admit,
                "steps": self._steps,
                "schedule_ns": self._schedule_ns,
                "update_ns": self._update_ns,
                "allocated": self._allocated,
                "fallback": hook.disabled if hook else None,
                "cold": hook.aged_blocks if hook else None,
                "tiers": getattr(hook, "tier_blocks", None),
                "seen": len(getattr(hook, "seen", ())),
                "effective_ns": hook.clock if isinstance(hook, RATLRU) else None,
            }
            if self._resources:
                snapshot["resources"] = self._resources.snapshot(self)
            if self._queue_bench:
                if getattr(hook, "pending", None):
                    raise ValueError("Stale queue at drain")
                if self._lane is not None:
                    if self._lane.waiting:
                        raise ValueError("Admission ledger did not drain")
                    snapshot.update(
                        promoted=self._lane.promoted, peak_passes=self._lane.peak
                    )
                    if isinstance(self._lane, RankedLane) and self._lane.owners:
                        raise ValueError("Unfinished private sessions")
                    if isinstance(self._lane, (WorkingLane, AgentLane, RankedLane)):
                        snapshot["decisions"] = self._lane.decisions
                snapshot.update(
                    entry_tokens=self._entry_tokens,
                    queued_pages=getattr(hook, "queued_pages", None),
                    skipped_pages=getattr(hook, "skipped_pages", None),
                    horizon_us=getattr(hook, "horizon_us", None),
                )
            with self._results.open("a") as f:
                f.write(json.dumps(snapshot, separators=(",", ":")) + "\n")
        self._recording = False
        if not self.reset_prefix_cache() or any(
            b.block_hash is not None for b in pool.blocks
        ):
            raise RuntimeError("Incomplete prefix reset")
        for obj, key, method in self._native:
            setattr(obj, key, method)
        if self._queue_bench:
            self._lane = ReturnLane(**LANES[arm]) if arm in LANES else None
            if arm in POLICIES:
                self._lane = WorkingLane(arm, self._pages * 16)
            elif arm == "q-agent" or (self._cohort and arm == "q-room-fair"):
                self._lane = AgentLane(self._pages * 16)
            elif self._cohort and arm in RANKED:
                self._lane = RankedLane(arm)
            self.cache_aware_window = (
                32
                if self._lane
                or arm == "q-depth"
                or (self._cohort and arm in COHORT_ARMS)
                else 0
            )
            self.cache_aware_threshold = 0.0
        if arm == "ra-tlru":
            hook = RATLRU()
        elif arm == "age-tlru":
            hook = TailPolicy(arm, 16, horizon=RA_WINDOW_MS, clock_kind="time")
        elif arm in ("tlru", "rr"):
            hook = TailPolicy(arm, 16)
        elif self._queue_bench and arm in WaitingPolicy.ARMS:
            hook = WaitingPolicy(arm)
        elif self._queue_bench and (
            arm in LANES
            or arm in POLICIES
            or arm in ("q-depth", "q-agent")
            or (self._cohort and arm in COHORT_ARMS)
        ):
            hook = WaitingPolicy("q-lru") if arm.startswith("q-") else None
        elif arm in ("lru", "end"):
            hook = None
        else:
            raise ValueError(arm)
        if hook:
            hook.attach(pool)
        self.policy_hook = hook
        self._arm = None if arm == "end" else arm
        self._resources = ResourceProbe(arm) if self._cohort and self._arm else None
        self._steps = self._schedule_ns = self._update_ns = self._allocated = 0
        self._last_alloc = None
        self._enqueue, self._admit = [], []
        self._entry_tokens = {}

    def add_request(self, request):
        salt = request.cache_salt or ""
        if salt.startswith(self._marker):
            # Unmeasured single-token barrier. Never tick the policy clock for it.
            self._boundary(salt.removeprefix(self._marker))
            return AsyncScheduler.add_request(self, request)
        if self._arm:
            if not self._recording:
                pool = self.kv_cache_manager.block_pool
                if pool.get_num_free_blocks() != self._pages or len(
                    pool.cached_block_hash_to_block
                ):
                    raise RuntimeError("Nonempty cache at first arrival")
                self._recording = True
            now = time.monotonic_ns()
            self._enqueue.append(
                (request.request_id, now, self._allocated, self._last_alloc)
            )
            if self._queue_bench:
                if not salt or not request.block_hashes:
                    raise ValueError(
                        "Queue experiment requires a private full input page"
                    )
                # Private monotone chains have no holes. Peek without touching the LRU.
                pool = self.kv_cache_manager.block_pool
                lo, hi = 0, (request.num_prompt_tokens - 1) // 16
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if pool.get_cached_block(request.block_hashes[mid - 1], [0]):
                        lo = mid
                    else:
                        hi = mid - 1
                self._entry_tokens[rid(request.request_id)] = lo * 16
                if isinstance(self._lane, (AgentLane, RankedLane)):
                    self._lane.enqueue(request.request_id, salt, now)
                elif self._lane is not None:
                    self._lane.enqueue(request.request_id)
                if isinstance(self.policy_hook, WaitingPolicy):
                    self.policy_hook.enqueue(
                        make_block_hash_with_group_id(request.block_hashes[0], 0)
                    )
            if isinstance(self.policy_hook, RATLRU):
                if not salt:
                    raise RuntimeError("Missing private salt")
                self.policy_hook.arrival(now)
                return AsyncScheduler.add_request(self, request)
        return super().add_request(request)

    def _reorder_waiting_by_cached_prefix(self):
        if self._lane is None:
            return super()._reorder_waiting_by_cached_prefix()
        if (
            not self._recording
            or len(self.waiting) < 2
            or len(self.running) >= self.max_num_active_reqs
        ):
            return
        # Rebuild arrival order after a failed allocation. A preempted
        # request keeps its resume position and never spends a second pass.
        head = list(islice(self.waiting, self._lane.window))
        if self._resources and any(r.num_preemptions for r in head):
            return
        by_key = {r.request_id: r for r in head}
        order = list(islice(self._lane.waiting, self._lane.window))
        if set(order) != by_key.keys() or any(r.num_computed_tokens for r in head):
            raise ValueError("Expected plain FCFS requests")

        def prompt(k):
            return by_key[k].num_prompt_tokens

        def cached(k):
            return self.kv_cache_manager.get_num_cached_tokens(by_key[k])

        if isinstance(self._lane, (WorkingLane, AgentLane, RankedLane)):
            active = sum(r.num_prompt_tokens for r in self.running)
            key = self._lane.select(prompt, cached, active)
        else:
            key = self._lane.choose(prompt, cached)
        order.remove(key)
        order.insert(0, key)
        if order != list(by_key):
            if self._resources:
                self._resources.proposal = (key, head)
            self.waiting.remove_requests(head)
            for k in reversed(order):
                self.waiting.prepend_request(by_key[k])

    def schedule(self, *args, **kwargs):
        start = time.thread_time_ns()
        result = super().schedule(*args, **kwargs)
        if self._recording:
            if self._resources:
                self._resources.step(self, result)
            self._schedule_ns += time.thread_time_ns() - start
            self._steps += 1
        return result

    def update_from_output(self, *args, **kwargs):
        start = time.thread_time_ns()
        result = super().update_from_output(*args, **kwargs)
        if self._recording:
            self._update_ns += time.thread_time_ns() - start
        return result
