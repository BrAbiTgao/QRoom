"""P16 bounded admission for private, append-only chains."""

from itertools import islice
from time import monotonic_ns

from return_lane import ReturnLane

LIMIT = 12
GUARD_MS = 32000
BUCKET = 4096


def rank(candidates, pressure):
    """Each tuple contains current prompt, matched tokens, age (ms), bypasses."""
    if candidates[0][2] >= GUARD_MS:
        return 0

    def cost(i):
        prompt, cached, _, _ = candidates[i]
        if cached:
            return (0, (prompt - cached) / cached)
        # Prefer opening small new chains only if projected demand exceeds capacity.
        return (1, prompt // BUCKET if pressure > 1 else 0)

    return min(range(len(candidates)), key=cost)


def bounded(candidates, pressure):
    return max(range(len(candidates)), key=lambda i: candidates[i][1])


POLICIES = {"q-set": rank, "q-bound": bounded}


class WorkingLane(ReturnLane):
    def __init__(self, arm, capacity, clock=monotonic_ns):
        super().__init__(limit=LIMIT)
        self.policy = POLICIES[arm]
        self.capacity = capacity
        self.clock = clock
        self.arrivals = {}
        self.decisions = []
        self.attempt = None

    def enqueue(self, key):
        super().enqueue(key)
        self.arrivals[key] = self.clock()

    def select(self, prompt, hits, active):
        now = self.clock()
        keys = list(islice(self.waiting, self.window))
        projected = active + sum(prompt(k) for k in keys)
        candidates = []
        for k in keys:
            candidates.append(
                (prompt(k), hits(k), (now - self.arrivals[k]) / 1e6, self.waiting[k])
            )
            # Can serve the first exhausted request but must not pass it.
            if self.waiting[k] >= self.limit:
                break
        pos = self.policy(candidates, projected / self.capacity)
        self.attempt = (keys[pos], now, active, projected, candidates, pos)
        return keys[pos]

    def admit(self, key):
        if self.attempt is not None and key == self.attempt[0]:
            self.decisions.append(self.attempt)
        elif key != next(iter(self.waiting)):
            raise ValueError("Untracked reorder")
        self.attempt = None
        super().admit(key)
        del self.arrivals[key]
