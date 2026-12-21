"""Capacity-normalized allocation ages and delayed first-token feedback."""

from collections import OrderedDict
from dataclasses import dataclass

from eviction import TailPolicy

FROZEN_PAIR = ("norm-tlru", "feedback-tlru")
COST_PAIR = ("cost-plain", "cost-slo")
WINDOWS = FROZEN_PAIR + COST_PAIR


def normalized(capacity):
    if capacity < 1:
        raise ValueError("Expected a positive usable capacity")
    return (9108 * capacity + 8190) // 8191


@dataclass
class History:
    generation: int
    lost: int = 0
    forced: int = 0
    forced_at: int = 0
    displaced: int = 0
    witness: tuple | None = None


class WindowPolicy(TailPolicy):
    """Run the same accounting in both arms, but freeze one controller."""

    def __init__(
        self,
        name,
        capacity,
        block_size=16,
        *,
        budget=2048,
        qhat=144,
        emit=None,
    ):
        if name not in WINDOWS:
            raise ValueError(name)
        super().__init__(
            "age-tlru",
            block_size,
            budget=budget,
            qhat=qhat,
            horizon=normalized(capacity),
            clock_kind="allocation",
        )
        self.name = name
        self.capacity = capacity
        self.cost_step = name in COST_PAIR
        self.emit = emit
        self.history = OrderedDict()
        self.generation = 0
        self._clear()

    def attach(self, pool):
        if self.capacity != pool.get_num_free_blocks():
            raise ValueError("Unexpected usable block count at installation")
        super().attach(pool)

    def _clear(self):
        super()._clear()
        self.history.clear()
        self.threshold = self.horizon
        self.up = self.down = self.informative = self.returns = 0

    def register(self, tail_first):
        super().register(tail_first)
        if tail_first and not self.disabled:
            key = tail_first[-1].block_hash
            self.generation += 1
            self.history[key] = History(self.generation)
            self.history.move_to_end(key)
            if len(self.history) > self.capacity:
                self.history.popitem(last=False)

    def on_pick(self, root, oldest, take, aged, debit):
        key = self.chains[root].blocks[0].block_hash
        old = self.history.get(key)
        if old is None:
            return
        old.lost += take
        if aged and take > debit and self.safe:
            # Without the age override T-LRU would still have safe victims.
            if not old.forced:
                old.forced_at = self.clock + debit
            old.forced += take - debit
        elif not aged and oldest != root:
            # A grant can cross the half-window boundary partway through.
            until_half = (self.threshold + 1) // 2 - (
                self.clock - self.released[oldest]
            )
            exposed = take - max(0, until_half)
            if exposed <= 0:
                return
            # Keep just the most recent competing chain, not a list of pages.
            other = self.chains[oldest].blocks[0].block_hash
            rival = self.history.get(other)
            if rival is not None:
                witness = (oldest, other, rival.generation)
                if witness != old.witness:
                    old.witness = witness
                    old.displaced = 0
                old.displaced += exposed

    def first_token(self, key, late, *, rid=""):
        """key includes the group ID and private root hash, never a physical ID."""
        old = self.history.pop(key, None)
        if old is None or self.disabled:
            return
        plus = old.forced if self.clock - old.forced_at <= self.capacity else 0
        minus = 0
        if old.witness:
            root, other, generation = old.witness
            rival = self.history.get(other)
            chain = self.chains.get(root)
            if (
                rival
                and rival.generation == generation
                and chain
                and chain.blocks[0].block_hash == other
            ):
                minus = min(old.displaced, len(chain.blocks))
        weight = 1 + int(late and self.name != "cost-plain")
        self.up += weight * plus
        self.down += weight * minus
        self.informative += int(bool(plus or minus))
        self.returns += 1
        before = self.threshold
        if self.returns % 16 == 0:
            diff = self.up - self.down
            if (
                self.name != "norm-tlru"
                and self.informative >= 2
                and 5 * abs(diff) > self.up + self.down
            ):
                step = max(1, round(self.capacity / 8))
                if self.cost_step:
                    step = min(step, abs(diff))
                target = before + (step if diff > 0 else -step)
                self.threshold = max(
                    self.horizon // 2, min(3 * self.horizon // 2, target)
                )
            self.up = self.down = self.informative = 0
        if self.emit:
            self.emit(
                {
                    "rid": rid,
                    "n": self.returns,
                    "allocation": self.clock,
                    "lost": old.lost,
                    "late": int(late),
                    "plus": plus,
                    "minus": minus,
                    "before": before,
                    "after": self.threshold,
                }
            )
