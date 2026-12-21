"""P20 online scheduling. No sequence IDs, output limits or plan fields enter ranking."""

from itertools import islice
from time import monotonic_ns
from typing import NamedTuple

from cohort_rank import forecast, ranker
from return_lane import ReturnLane

RANKED = {
    "q-miss": "prefill",
    "q-time": "length",
    "q-job": "session",
    "q-program": "program",
    "q-room-job": "session",
    "q-room-miss": "prefill",
    "q-room-program": "program",
}
GATES = {
    "q-four": "four",
    "q-five": "five",
    "q-fixed": "fixed",
    "q-room": "cold",
    "q-room55": "cold55",
    "q-room-all": "all",
    "q-room-job": "cold",
    "q-room-miss": "cold",
    "q-room-program": "cold",
    "q-room-fair": "cold",
}
COHORT_ARMS = RANKED.keys() | GATES.keys()


def hold(kind, active, running, prompt, hits, capacity):
    """Only postpone new admissions. Never stall a drained engine."""
    if not running:
        return False
    if kind == "four":
        return running >= 4
    if kind == "five":
        return running >= 5
    if kind == "fixed":
        return running >= 6
    if kind not in ("cold", "cold55", "all"):
        raise ValueError("Unexpected gate")
    if kind != "all" and hits:
        return False
    threshold = 55 if kind == "cold55" else 65
    return 100 * (active + prompt) > threshold * capacity


def gate(kind):
    def defer(c, s):
        return hold(kind, s.active, s.running, c.prompt, c.hits, s.capacity)

    return defer


class Feature(NamedTuple):
    prompt: int
    hits: int
    history: tuple
    first_ms: float


class RankedLane(ReturnLane):
    """Record finished outputs by opaque session key. Serialized requests only."""

    def __init__(self, arm, clock=monotonic_ns):
        super().__init__(limit=10**9)
        forecast.cache_clear()
        self.rank = ranker(RANKED[arm])
        self.clock = clock
        self.owners = {}
        self.first = {}
        self.history = {}
        self.attempt = None
        self.decisions = []

    def enqueue(self, key, owner, now):
        if owner in self.owners.values():
            raise ValueError("Simultaneous private calls")
        super().enqueue(key)
        self.owners[key] = owner
        self.first.setdefault(owner, now)
        self.history.setdefault(owner, ())

    def finished(self, key, prompt, output):
        if key in self.waiting or prompt < 1 or output < 1:
            raise ValueError("Invalid completion")
        owner = self.owners.pop(key)
        self.history[owner] += ((prompt, output),)

    def select(self, prompt, hits, active):
        keys = list(islice(self.waiting, self.window))
        now = self.clock()
        view = []
        for k in keys:
            owner = self.owners[k]
            view.append(
                Feature(
                    prompt(k), hits(k), self.history[owner], self.first[owner] / 1e6
                )
            )
        pos = self.rank(view, None)
        key = keys[pos]
        self.attempt = (key, now, view, pos)
        return key

    def admit(self, key):
        if self.attempt and self.attempt[0] == key:
            self.decisions.append(self.attempt)
        elif key != next(iter(self.waiting)):
            raise ValueError("Untracked reordering")
        self.attempt = None
        super().admit(key)
