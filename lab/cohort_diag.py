"""Extra counters for the single-engine P18+ resource sweeps."""

from collections import Counter
from itertools import islice
from time import monotonic_ns

from cohort_lane import GATES, hold


class ResourceProbe:
    def __init__(self, arm):
        self.gate = GATES.get(arm)
        self.trials = []
        self.finishes = []
        self.deferred = False
        self.proposal = None
        self.preempted = False
        self.counts = Counter()
        self.preempt = []
        self.resumed = []
        self.failed = False
        self.peak = 0
        self.start = monotonic_ns()

    def postpone(self, scheduler, request, hits):
        # Only existing private requests are counted. No assumed decode length.
        active = sum(r.num_prompt_tokens for r in scheduler.running)
        n = len(scheduler.running)
        self.deferred = hold(
            self.gate, active, n, request.num_prompt_tokens, hits, scheduler._pages * 16
        )
        self.trials.append(
            (request.request_id, monotonic_ns(), active, n, hits, self.deferred)
        )
        return self.deferred

    def denied(self, queue, pool):
        self.failed = True
        self.counts["allocation_failures"] += 1
        free = 16 * pool.get_num_free_blocks()
        # Private prefixes: every matched physical page is itself in the
        # free list. Conditional fit estimate; not an alternate allocation.
        if any(r.num_tokens <= free for r in islice(queue, 1, 32)):
            self.counts["fit_behind"] += 1

    def restore(self, lane, waiting):
        # The native scheduler keeps its queue on allocation failure. Do
        # not let a failed promotion leak into a later resume-only step.
        if self.proposal is not None:
            key, head = self.proposal
            if key in lane.waiting:
                if any(r.request_id not in lane.waiting for r in head):
                    raise ValueError("Unexpected partial promotion")
                waiting.remove_requests(head)
                for r in reversed(head):
                    waiting.prepend_request(r)
                self.counts["cancelled_promotions"] += 1
            self.proposal = None
        if lane is not None and hasattr(lane, "attempt"):
            lane.attempt = None

    def step(self, scheduler, output):
        self.restore(scheduler._lane, scheduler.waiting)
        n = len(scheduler.running)
        tokens = output.total_num_scheduled_tokens
        self.peak = max(self.peak, n)
        c = self.counts
        c["steps"] += 1
        c["active_sum"] += n
        c["scheduled"] += tokens
        if scheduler.waiting:
            c["backlog"] += 1
            # Mutually exclusive reason at end-of-step, not a wall-time split.
            if self.deferred:
                reason = "deferred"
            elif self.failed or self.preempted:
                reason = "kv"
            elif n >= scheduler.max_num_active_reqs:
                reason = "slots"
            elif tokens >= scheduler.max_num_scheduled_tokens:
                reason = "tokens"
            else:
                reason = "other"
            c[reason] += 1
        c["preempt_steps"] += int(self.preempted)
        self.preempted = False
        self.failed = False
        self.deferred = False

    def snapshot(self, scheduler):
        return {
            "counts": dict(self.counts),
            "trials": self.trials,
            "finishes": self.finishes,
            "peak_running": self.peak,
            "reserve_full_isl": scheduler.scheduler_reserve_full_isl,
            "slots": scheduler.max_num_active_reqs,
            "budget": scheduler.max_num_scheduled_tokens,
            "preempt": self.preempt,
            "resumed": self.resumed,
            "start": self.start,
            "end": monotonic_ns(),
        }
