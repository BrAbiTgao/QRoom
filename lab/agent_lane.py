"""P17: bounded cumulative inversions for serial private Agent sessions."""

from itertools import islice
from time import monotonic_ns

from return_lane import ReturnLane
from working_lane import LIMIT

MODES = ("q-cap", "q-credit", "q-release", "q-agent")


def choose(view, pressure, streak, mode):
    """View: prompt, hit, current wait ns, current bypasses, past wait ns, past bypasses."""
    credit = mode in ("q-agent", "q-credit")

    def age(v):
        return v[2] + (v[4] if credit else 0)

    def score(i):
        v = view[i]
        return v[1] + (min(2048, 64 * age(v) / 1e9) if credit else 0)

    warm = [i for i, v in enumerate(view) if v[1]]
    if not warm:
        return 0
    best = max(warm, key=score)
    head = view[0]
    remaining = LIMIT - head[3] - head[5]
    # Open at most one waiting chain between bursts of 3, 2, then 1
    # promotions. Do not expand an overloaded or backlogged working set.
    if (
        mode in ("q-release", "q-agent")
        and not head[1]
        and pressure <= 1
        and len(warm) == 1
        and remaining <= LIMIT // 2
        and streak >= (remaining + 1) // 2
        and age(head) > age(view[best])
    ):
        return 0
    return best


class AgentLane(ReturnLane):
    def __init__(self, capacity, mode="q-agent", clock=monotonic_ns):
        super().__init__(limit=LIMIT)
        if mode not in MODES or capacity <= 0:
            raise ValueError("Invalid Agent lane configuration")
        self.capacity = capacity
        self.mode = mode
        self.clock = clock
        self.history = {}
        self.pending = set()
        self.owner = {}
        self.arrivals = {}
        self.decisions = []
        self.attempt = None

    def enqueue(self, key, owner, now=None):
        if owner in self.pending:
            raise ValueError("Expected serial calls per Agent")
        super().enqueue(key)
        self.pending.add(owner)
        self.owner[key] = owner
        self.arrivals[key] = self.clock() if now is None else now

    def past(self, key):
        return self.history.get(self.owner[key], (0, 0))

    def select(self, prompt, hits, active):
        keys = list(islice(self.waiting, self.window))
        projected = active + sum(map(prompt, keys))
        now = self.clock()
        view = []
        for k in keys:
            wait, spent = self.past(k)
            view.append(
                (
                    prompt(k),
                    hits(k),
                    now - self.arrivals[k],
                    self.waiting[k],
                    wait,
                    spent,
                )
            )
            if self.waiting[k] + spent >= self.limit:
                break
        pos = choose(view, projected / self.capacity, self.streak, self.mode)
        key = keys[pos]
        self.attempt = (key, now, active, projected, view, pos)
        return key

    def admit(self, key, now=None):
        now = self.clock() if now is None else now
        if self.attempt is not None and key == self.attempt[0]:
            self.decisions.append(self.attempt)
        elif key != next(iter(self.waiting)):
            raise ValueError("Untracked reorder")
        self.attempt = None
        for k, passes in self.waiting.items():
            if k == key:
                break
            if self.past(k)[1] + passes >= self.limit:
                raise ValueError("Agent bypass budget exceeded")
        wait, spent = self.past(key)
        owner = self.owner.pop(key)
        self.pending.remove(owner)
        self.history[owner] = (
            wait + now - self.arrivals.pop(key),
            spent + self.waiting[key],
        )
        super().admit(key)
