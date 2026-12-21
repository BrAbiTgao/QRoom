"""P12: soft queue protection for private, append-only histories only."""

import time
from collections import OrderedDict, deque

from eviction import RA_WINDOW_MS, TailPolicy


class WaitingPolicy(TailPolicy):
    ARMS = (
        "q-lru",
        "q-rr",
        "q-auto-base-lru",
        "q-auto-rr",
        "q-auto-base-rr",
        "auto-base-rr",
    )

    def __init__(self, variant, now_ns=time.monotonic_ns):
        if variant not in self.ARMS:
            raise ValueError(variant)
        # Zero budget makes the native tail selector an unrotated FIFO.
        super().__init__(
            "rr" if variant.endswith("-rr") else "tlru", 16, now_ns=now_ns, budget=0
        )
        self.variant = variant
        self.protect = variant.startswith("q-")
        self.learn = "auto-" in variant
        self.floor = 128 if "base-" in variant else 0
        self.pending = set()
        self.recent = OrderedDict()
        self.times = {}
        self.delays = deque(maxlen=64)
        self._clear()

    def _clear(self):
        super()._clear()
        self.pending.clear()
        self.recent.clear()
        self.times.clear()
        self.delays.clear()
        self.horizon_us = RA_WINDOW_MS * 1000
        self.queued_pages = self.skipped_pages = self.aged_blocks = 0

    def enqueue(self, key):
        if self.disabled:
            return
        if key in self.pending:
            self.fallback("overlapping private prefix")
            return
        self.pending.add(key)
        # A short history of logical keys survives full physical eviction.
        if self.learn and key in self.recent:
            delay = self.now_ns() // 1000 - self.recent.pop(key)
            if delay < 0:
                raise ValueError("Non-monotonic return")
            self.delays.append(delay)
            if len(self.delays) >= 8:
                self.horizon_us = min(
                    RA_WINDOW_MS * 1000, max(self.delays) * 105 // 100
                )

    def admit(self, key):
        self.pending.discard(key)

    def register(self, tail_first):
        super().register(tail_first)
        if self.disabled or not tail_first or not self.learn:
            return
        head = tail_first[-1]
        at = self.now_ns() // 1000
        self.times[head.block_id] = at
        self.recent[head.block_hash] = at
        self.recent.move_to_end(head.block_hash)
        if len(self.recent) > 1024:
            self.recent.popitem(last=False)

    def _remove(self, root):
        self.times.pop(root, None)
        return super()._remove(root)

    def _waiting(self, root):
        return self.chains[root].blocks[0].block_hash in self.pending

    def choose_tail(self):
        threshold = self.now_ns() // 1000 - self.horizon_us if self.learn else None
        oldest = first = suffix = None
        for root, chain in self.chains.items():
            if self.protect and self._waiting(root):
                continue
            if first is None:
                first = root
            if suffix is None and len(chain.blocks) > self.floor:
                suffix = root
                if not self.learn:
                    break
            if (
                self.learn
                and self.times[root] <= threshold
                and (oldest is None or self.times[root] < self.times[oldest])
            ):
                oldest = root
        if oldest is not None:
            return oldest, True, len(self.chains[oldest].blocks)
        if suffix is not None:
            return suffix, False, len(self.chains[suffix].blocks) - self.floor
        # No eligible suffix. Even a fully queued cache must make progress.
        if first is None:
            first = next(iter(self.chains))
        return first, False, len(self.chains[first].blocks)

    def on_pick(self, root, oldest, take, aged, debit):
        if self._waiting(root):
            self.queued_pages += take
        elif self._waiting(oldest):
            self.skipped_pages += take
