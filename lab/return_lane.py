"""P14: promote one warm, short prefill; count bypasses only on admission."""

from collections import OrderedDict
from itertools import islice


class ReturnLane:
    def __init__(self, limit, budget=2048, window=32, spacing=0, burst=1):
        if limit < 0 or budget <= 0 or window < 1 or spacing < 0 or burst < 1:
            raise ValueError("Invalid bypass limits")
        self.limit = limit
        self.budget = budget
        self.window = window
        self.waiting = OrderedDict()
        self.peak = 0
        self.promoted = 0
        self.spacing = spacing
        self.cooldown = 0
        self.burst = burst
        self.streak = 0

    def enqueue(self, key):
        if key in self.waiting:
            raise ValueError("Duplicate request")
        self.waiting[key] = 0

    def choose(self, prompt, hits):
        """Return the head unless a cheap cached request can bypass long jobs."""
        keys = iter(islice(self.waiting, self.window))
        head = next(keys)
        if self.cooldown or not self.limit or self.waiting[head] >= self.limit:
            return head
        if prompt(head) - hits(head) <= self.budget:
            return head
        for k in keys:
            cached = hits(k)
            if cached and prompt(k) - cached <= self.budget:
                return k
            if self.waiting[k] >= self.limit:
                break
        return head

    def admit(self, key):
        passed = False
        for k, count in self.waiting.items():
            if k == key:
                break
            passed = True
            if count >= self.limit:
                raise ValueError("Bypass budget exceeded")
            self.waiting[k] = count + 1
            self.peak = max(self.peak, count + 1)
        del self.waiting[key]
        self.promoted += int(passed)
        self.streak = self.streak + 1 if passed else 0
        self.cooldown = (
            self.spacing if self.streak >= self.burst else max(0, self.cooldown - 1)
        )
