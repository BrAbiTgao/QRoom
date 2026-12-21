"""P13: estimate near-term reuse of histories for which no request is pending."""

import argparse
import heapq
import random
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, replace
from itertools import accumulate, groupby
from math import ceil
from pathlib import Path
from statistics import mean

from copilot_replay import save
from copilot_trace import BLOCK, events
from prefix_study import CUTOFF, HOUR, WEEKS, load, peak, replay
from report import quantile

DATA = Path(__file__).parent / "runs" / "prefix-input"
WINDOW = 2000
LABELS = ("first", "<0.5", "0.5-2", "2-10", ">=10")
GROUPS = {"dev": (1, 64, 137), "A": (4, 96, 233), "B": (5, 96, 881)}
ARMS = ("lru", "q-lru", "q-rr", "q-age", "gap", "q-gap")


def group(rows, i):
    return (
        0
        if not rows[i].k
        else 1 + bisect_right((500, 2000, 10000), rows[i].start - rows[i - 1].end)
    )


def records(index):
    week = list(WEEKS)[index]
    return load(DATA / (week + ".csv.gz"))


class Empirical:
    def __init__(self, pairs):
        pairs = sorted(pairs)
        self.gaps = [g for g, _ in pairs]
        self.sums = list(accumulate((v for _, v in pairs), initial=0.0))

    def stats(self, age):
        # Requests arriving exactly now are already visible to the queue.
        left = bisect_right(self.gaps, age)
        right = bisect_right(self.gaps, age + WINDOW)
        return len(self.gaps) - left, right - left, self.sums[right] - self.sums[left]


def history(rows):
    buckets = defaultdict(list)
    for i, c in enumerate(rows):
        if not c.pages or c.end > CUTOFF - WINDOW:
            continue
        nxt = rows[i + 1] if i + 1 < len(rows) and rows[i + 1].sid == c.sid else None
        gap = nxt.start - c.end if nxt else float("inf")
        value = nxt.shared / c.pages if nxt else 0
        for key in (None, group(rows, i)):
            buckets[key].append((gap, value))
    return {key: Empirical(pairs) for key, pairs in buckets.items()}


def describe(cohort, table):
    for age in (0, 500, 2000):
        for i, label in enumerate(LABELS):
            n, k, s = table[i].stats(age)
            yield {
                "group": cohort,
                "age_ms": age,
                "last_gap_s": label,
                "at_risk": n,
                "returns": k,
                "p_return": k / n if n else None,
                "match_fraction": s / n if n else None,
            }


def score(train, age, last):
    if age >= HOUR:
        return -1
    n, _, matched = train[None].stats(age)
    prior = matched / n if n else 0
    if last is None:
        return prior
    samples, _, value = train[last].stats(age)
    return (value + 32 * prior) / (samples + 32)


def arrange(rows, slots, seed, workers=4):
    if not slots:
        return rows, [c.start for c in rows]
    rng = random.Random(seed)
    starts = [
        next(ix) for _, ix in groupby(range(len(rows)), key=lambda i: rows[i].sid)
    ]
    fresh = iter(starts)
    ready = []
    for _ in range(min(slots, len(starts))):
        heapq.heappush(ready, (rng.randrange(3000), next(fresh)))
    idle = [0] * workers
    at = [None] * len(rows)
    out = [None] * len(rows)
    while ready:
        now, i = heapq.heappop(ready)
        c = rows[i]
        at[i] = now
        start = max(now, heapq.heappop(idle))
        end = start + c.end - c.start
        out[i] = replace(c, start=start, end=end)
        heapq.heappush(idle, end)
        if i + 1 < len(rows) and rows[i + 1].sid == c.sid:
            heapq.heappush(ready, (end + rows[i + 1].start - c.end, i + 1))
        else:
            j = next(fresh, None)
            if j is not None:
                heapq.heappush(ready, (end, j))
    if None in at:
        raise ValueError("Lost session")
    return out, at


@dataclass
class Chain:
    at: int
    pages: int
    last: int
    credit: int = 64


def simulate(calls, at, groups, capacity, train, arm, *, diagnostic=None):
    """One latest input per private session. Never read future match fields."""
    if arm not in ARMS:
        raise ValueError(arm)
    idle = OrderedDict()
    pending = {}
    used = 0
    hits = [0] * len(calls)
    entry = [0] * len(calls)
    line = events(calls)
    # At equal timestamps release, then enqueue waiters, then admit.
    line.extend((t, 0.5, i) for i, t in enumerate(at) if t < calls[i].start)
    line.sort()

    def choose(now):
        candidates = [
            sid for sid in idle if not arm.startswith("q-") or sid not in pending
        ]
        if not candidates:
            return next(iter(idle))
        if arm in ("q-age", "gap", "q-gap"):

            def cost(sid):
                item = idle[sid]
                return score(
                    train, now - item.at, None if arm == "q-age" else item.last
                )

            return min(candidates, key=cost)
        return candidates[0]

    for now, kind, i in line:
        c = calls[i]
        if kind == 0:
            if c.pages:
                idle[c.sid] = Chain(now, c.pages, groups[i])
            continue
        if kind == 0.5:
            if c.sid in pending:
                raise ValueError("Concurrent waiters in one session")
            if c.sid in idle:
                entry[i] = min(c.shared, idle[c.sid].pages)
            pending[c.sid] = entry[i]
            continue
        old = idle.pop(c.sid, None)
        if old:
            hits[i] = min(old.pages, c.shared)
            used -= old.pages
        if at[i] < now:
            del pending[c.sid]
        else:
            entry[i] = hits[i]
        used += c.pages
        while used > capacity:
            if not idle:
                raise ValueError("Insufficient capacity for running inputs")
            sid = choose(now)
            limit = used - capacity
            if diagnostic is not None:
                sid, limit = diagnostic(idle, pending, sid, limit)
            chain = idle[sid]
            take = min(used - capacity, chain.pages, limit)
            if take <= 0:
                raise ValueError("No progress")
            if arm == "q-rr":
                take = min(take, chain.credit)
                chain.credit -= take
            chain.pages -= take
            used -= take
            if not chain.pages:
                del idle[sid]
            elif not chain.credit:
                chain.credit = 64
                idle.move_to_end(sid)
    if pending or used != sum(c.pages for c in idle.values()):
        raise ValueError("Unbalanced replay")
    if any(
        not 0 <= h <= e <= c.shared for h, e, c in zip(hits, entry, calls, strict=True)
    ):
        raise ValueError("Invalid queue ledger")
    return hits, entry


def measure(cohort, raw, seed, train):
    groups = [group(raw, i) for i in range(len(raw))]
    for slots in (0, 16, 32):
        calls, at = arrange(raw, slots, seed)
        line = events(calls)
        high = peak(calls, line)
        ret = [i for i, c in enumerate(calls) if c.shared]
        for factor in (1.15, 1.5):
            capacity = ceil(high * factor)
            for arm in ARMS:
                hits, entry = simulate(calls, at, groups, capacity, train, arm)
                if arm == "lru" and hits != replay(calls, line, capacity, "lru", {}):
                    raise ValueError("P11d baseline drift")
                if arm == "q-lru":
                    ref = hits
                losses = [
                    (c.shared - h) * BLOCK for c, h in zip(calls, hits, strict=True)
                ]
                yield {
                    "group": cohort,
                    "slots": slots,
                    "factor": factor,
                    "peak": high,
                    "capacity": capacity,
                    "arm": arm,
                    "n": len(calls),
                    "eligible": len(ret),
                    "queued": sum(at[i] < calls[i].start for i in ret),
                    "mean": mean(losses[i] for i in ret),
                    "second": mean(losses[i] for i in ret if calls[i].k == 1),
                    "p99": quantile([losses[i] for i in ret], 99),
                    "unc99": quantile(
                        [(calls[i].pages - hits[i]) * BLOCK for i in ret], 99
                    ),
                    "affected": sum(losses[i] > 0 for i in ret),
                    "before": sum(
                        (c.shared - e) * BLOCK
                        for e, c in zip(entry, calls, strict=True)
                    ),
                    "during": sum(
                        (e - h) * BLOCK for e, h in zip(entry, hits, strict=True)
                    ),
                    "better_vs_q": None
                    if arm == "lru"
                    else sum(hits[i] > ref[i] for i in ret),
                    "worse_vs_q": None
                    if arm == "lru"
                    else sum(hits[i] < ref[i] for i in ret),
                }


def dev_gate(rows):
    cells = defaultdict(dict)
    for r in rows:
        if r["slots"] and r["group"] == "dev":
            cells[r["slots"], r["factor"]][r["arm"]] = r
    passed = 0
    for arms in cells.values():
        a, b = arms["q-gap"], arms["q-lru"]
        passed += (
            b["mean"] > 0
            and a["mean"] <= 0.95 * b["mean"]
            and a["unc99"] <= 1.05 * b["unc99"]
        )
    return passed


def run(cohort, train):
    index, n, seed = GROUPS[cohort]
    raw = [c for c in records(index) if c.sid < n]
    if len({c.sid for c in raw}) != n:
        raise ValueError("Incomplete group")
    return list(measure(cohort, raw, seed, train))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    train = history(records(0))
    dev = run("dev", train)
    passed = dev_gate(dev)
    print("dev", passed, "/ 4")
    if not args.validate:
        save(args.folder / "p13-dev.csv", dev)
    else:
        summary = [*describe("train", train)]
        for g in ("A", "B"):
            summary.extend(describe(g, history(records(GROUPS[g][0]))))
        save(args.folder / "p13-cadence.csv", summary)
        if passed >= 2:
            save(args.folder / "p13-validation.csv", run("A", train) + run("B", train))
