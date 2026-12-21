"""Experimental victim selection, limited to private append-only chains.

The native intrusive queue remains the allocator and the source of truth.
Failure to prove the chain invariant permanently restores native LRU for this
pool. The server must be started with a single full-attention group.
"""

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass

RA_WINDOW_MS = 14343
RA_CLOCKS = {"ra-tlru": "effective", "reuse-tlru": "time", "active-tlru": "effective"}


@dataclass
class Chain:
    blocks: list
    # Remaining rotations or TEL-safe suffix, in physical blocks.
    credit: int


class TailPolicy:
    on_pick = None
    choose_tail = None

    def __init__(
        self,
        name,
        block_size,
        quantum=1024,
        budget=2048,
        qhat=144,
        *,
        horizon=16,
        clock_kind="request",
        now_ns=time.monotonic_ns,
    ):
        if name not in ("rr", "rr-reset", "tlru", "age-rr", "age-tlru"):
            raise ValueError(name)
        if block_size < 1 or quantum < block_size or quantum % block_size:
            raise ValueError("Invalid block size or rotation quantum")
        if min(budget, qhat, horizon) < 0:
            raise ValueError("Negative budget, prompt estimate or horizon")
        if clock_kind not in ("request", "time", "allocation", "eviction"):
            raise ValueError("Unknown age clock")
        if clock_kind != "request" and not name.startswith("age-"):
            raise ValueError("Only tiered policies use age clocks")
        self.name = name
        self.base = name.removeprefix("age-")
        self.horizon = horizon
        self.clock_kind = clock_kind
        self.now_ns = now_ns
        self.threshold = horizon * 1_000_000 if clock_kind == "time" else horizon
        self.by_block = clock_kind in ("allocation", "eviction")
        # A separate FIFO: rotating an RR chain must not refresh its age.
        self.released = OrderedDict() if name.startswith("age-") else None
        self.clock = 0
        self.aged_blocks = 0
        self.block_size = block_size
        self.quantum = quantum // block_size
        self.slack = max(0, budget - qhat) // block_size
        self.chains = OrderedDict()
        self.safe = OrderedDict()
        self.disabled = None

    def _clear(self):
        self.chains.clear()
        self.safe.clear()
        if self.released is not None:
            self.released.clear()
            self.clock = 0

    def _remove(self, root):
        self.safe.pop(root, None)
        if self.released is not None:
            self.released.pop(root, None)
        return self.chains.pop(root, None)

    def fallback(self, reason):
        if not self.disabled:
            logging.getLogger(__name__).warning("APC fallback: %s", reason)
            self.disabled = reason
            self._clear()

    def register(self, tail_first):
        if not tail_first or self.disabled:
            return
        root = tail_first[-1].block_id
        if root in self.chains:
            self.fallback("duplicate root")
            return
        blocks = tail_first[::-1]
        for i, b in enumerate(blocks, 1):
            if (
                b.ref_cnt
                or b.block_hash is None
                or b.block_hash_num_tokens != i * self.block_size
            ):
                self.fallback("non-private or fragmented release")
                return
        if self.released is not None:
            if self.clock_kind == "request":
                self.clock += 1
            elif self.clock_kind == "time":
                self.clock = self.now_ns()
            self.released[root] = self.clock
        if self.base == "tlru":
            credit = min(len(blocks), self.slack)
            if credit:
                self.safe[root] = None
        else:
            credit = self.quantum
        self.chains[root] = Chain(blocks, credit)

    def resume(self, blocks):
        if not blocks or self.disabled:
            return
        root = blocks[0].block_id
        chain = self._remove(root)
        if (
            chain is None
            or len(chain.blocks) != len(blocks)
            or any(a is not b for a, b in zip(chain.blocks, blocks))
        ):
            self.fallback("shared, rewritten or partial prefix")

    def _young_root(self):
        return next(iter(self.safe or self.chains))

    def select(self, count):
        """Plan only this allocation. Recheck linked-list membership before removal."""
        selected = []
        if self.clock_kind == "time":
            self.clock = self.now_ns()
        if self.name == "rr-reset":
            order = list(self.chains)
            index = 0
        while count and self.chains:
            aged = False
            limit = count
            if self.choose_tail:
                oldest = next(iter(self.chains))
                root, aged, limit = self.choose_tail()
            elif self.released:
                oldest = next(iter(self.released))
                remaining = self.threshold - (self.clock - self.released[oldest])
                aged = remaining <= 0
            if self.choose_tail:
                if limit <= 0:
                    self.fallback("nonpositive selection")
                    return None
            elif aged:
                root = oldest
            elif self.name == "rr-reset":
                root = order[index % len(order)]
                index += 1
                if root not in self.chains:
                    continue
            else:
                root = self._young_root()
            chain = self.chains[root]
            take = min(count, len(chain.blocks), limit)
            if self.by_block and not aged:
                # A batch may make a protected chain old halfway through.
                # Stop at that page, then choose again using the updated clock.
                take = min(take, remaining)
            if aged:
                self.aged_blocks += take
            elif self.name == "rr-reset":
                take = min(take, self.quantum)
            elif chain.credit:
                take = min(take, chain.credit)
            # If the window grows, a previously old chain can become young
            # again. Never grant it a second copy of its safe suffix.
            debit = min(take, chain.credit) if self.base == "tlru" else 0
            if self.base == "tlru":
                chain.credit -= debit
                if not chain.credit:
                    self.safe.pop(root, None)
            elif not aged and self.name != "rr-reset":
                chain.credit -= take
            if self.on_pick is not None:
                self.on_pick(root, oldest, take, aged, debit)
            for _ in range(take):
                b = chain.blocks.pop()
                if (
                    b.ref_cnt
                    or b.block_hash is None
                    or b.prev_free_block is None
                    or b.next_free_block is None
                    or b.block_hash_num_tokens
                    != (len(chain.blocks) + 1) * self.block_size
                ):
                    self.fallback("stale victim")
                    return None
                selected.append(b)
            count -= take
            if self.by_block:
                self.clock += take
            if not chain.blocks:
                self._remove(root)
            elif not aged and not chain.credit and self.base != "tlru":
                self.chains.move_to_end(root)
                chain.credit = self.quantum
        if count:
            self.fallback("unindexed blocks")
            return None
        return selected

    def attach(self, pool):
        queue = pool.free_block_queue
        append = queue.append_n
        touch = pool.touch
        pop = queue.popleft_n
        reset = pool.reset_prefix_cache

        def append_idle(blocks):
            append(blocks)
            self.register(blocks)

        def resume_prefix(blocks):
            self.resume(blocks)
            return touch(blocks)

        def reset_cache():
            success = reset()
            if success:
                self._clear()
            return success

        def allocate(n):
            if not n or self.disabled:
                return pop(n)
            if not self.chains:
                if self.clock_kind == "allocation":
                    self.clock += n
                return pop(n)
            empty = pool.get_num_uncached_free_blocks(n)
            if self.clock_kind == "allocation":
                self.clock += empty
            if empty == n:
                return pop(n)
            selected = self.select(n - empty)
            if selected is None:
                return pop(n)
            # No pre-eviction. The caller handles hashes, reuse notifications,
            # reference counts, and metrics exactly as for native popleft_n.
            out = pop(empty)
            for victim in selected:
                queue.remove(victim)
            out.extend(selected)
            return out

        queue.append_n = append_idle
        pool.touch = resume_prefix
        pool.reset_prefix_cache = reset_cache
        queue.popleft_n = allocate


class RATLRU(TailPolicy):
    """Frozen V1 and its one-factor ablations, for salted private histories."""

    def __init__(self, name="ra-tlru", block_size=16, *, now_ns=time.monotonic_ns):
        if name not in RA_CLOCKS or block_size != 16:
            raise ValueError("RA-TLRU V1 requires a known variant and 16-token pages")
        super().__init__(
            "age-tlru",
            block_size,
            budget=2048,
            qhat=144,
            horizon=RA_WINDOW_MS,
            clock_kind="time",
            now_ns=now_ns,
        )
        self.name = name
        self.clock_kind = RA_CLOCKS[name]
        self.last_arrival = None
        # A logical root survives complete eviction and reuse of its physical ID.
        self.seen = set()
        self.probation = OrderedDict()
        self.probation_safe = OrderedDict()
        self.tier_blocks = [0] * 5

    def arrival(self, now_ns):
        """Tick once per enqueue, never per chunk, release or scheduler step."""
        if self.clock_kind != "effective" or self.disabled:
            return
        if self.last_arrival is not None:
            gap = now_ns - self.last_arrival
            if gap < 0:
                raise ValueError("Non-monotonic arrival")
            if gap < self.threshold:
                self.clock += gap
        self.last_arrival = now_ns

    def _clear(self):
        super()._clear()
        self.last_arrival = None
        self.seen.clear()
        self.probation.clear()
        self.probation_safe.clear()
        self.tier_blocks = [0] * 5
        self.aged_blocks = 0

    def register(self, tail_first):
        super().register(tail_first)
        if not tail_first or self.disabled:
            return
        if self.clock_kind == "effective" and self.last_arrival is None:
            self.fallback("missing RA arrival clock")
            return
        if self.name == "active-tlru":
            return
        head = tail_first[-1]
        if head.block_hash not in self.seen:
            self.seen.add(head.block_hash)
            self.probation[head.block_id] = None
            self.probation_safe[head.block_id] = None

    def _remove(self, root):
        self.probation.pop(root, None)
        self.probation_safe.pop(root, None)
        return super()._remove(root)

    def _young_root(self):
        # Only when probation is empty are the two global queues reused-only.
        return next(
            iter(self.probation_safe or self.probation or self.safe or self.chains)
        )

    def on_pick(self, root, oldest, take, aged, debit):
        probation = root in self.probation
        tier = 1 if aged else (2 if probation else 4) + int(not debit)
        self.tier_blocks[tier - 1] += take
        if not self.chains[root].credit:
            self.probation_safe.pop(root, None)
