"""P11c: convert released metadata to a fixed overlapping request trace."""

import csv
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass

US = 1_000_000
HORIZON = 3600 * US
NEVER = 10**18
BLOCK = 16
SCALE = 16


@dataclass(frozen=True, slots=True)
class Call:
    sid: int
    k: int
    root: int
    start: int
    end: int
    prompt: int
    kv: int
    full: int
    prior: int
    features: tuple

    @property
    def demand(self):
        return (self.kv + BLOCK - 1) // BLOCK

    @property
    def prompt_pages(self):
        return (self.prompt + BLOCK - 1) // BLOCK


def read(path):
    cases = defaultdict(list)
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader, None) != [
            "session",
            "call",
            "at_us",
            "duration_us",
            "prompt",
            "output",
            "same_model",
            "turn",
        ]:
            raise ValueError(f"Unexpected trace columns: {path}")
        for row in reader:
            sid, k, at, dt, q, y, same, t = map(int, row)
            if len(cases[sid]) != k or min(q, y, dt) <= 0:
                raise ValueError(f"Invalid call: {sid} {k}")
            cases[sid].append((at, dt, q, y, same, t))
    return cases


def scaled(q, y):
    prompt = max(BLOCK, (q + SCALE - 1) // SCALE)
    return prompt, prompt + (y + SCALE - 1) // SCALE


def feature_bucket(k, gap, accumulated):
    return (
        bisect_right((1, 3, 8, 32), k),
        bisect_right((US, 10 * US, 60 * US, 600 * US), gap),
        bisect_right((US, 10 * US, 60 * US, 600 * US), accumulated // max(1, k)),
    )


def trace(cases, n, *, stamp="start", prefix="full"):
    if stamp not in ("start", "end") or prefix not in ("full", "prompt"):
        raise ValueError("Unknown trace model")
    calls = []
    stats = Counter()
    for sid in range(n):
        prev = None
        accumulated = 0
        root = len(calls)
        for k, (at, dur, q, y, same, _turn) in enumerate(cases[sid]):
            raw = at if stamp == "start" else at - dur
            start = max(raw, prev.end) if prev else raw
            stats["serialized"] += int(raw < start)
            stats["delay_us"] += start - raw
            gap = start - prev.end if prev else 0
            accumulated += gap
            prompt, total = scaled(q, y)
            kv = total - 1  # The last generated token has no computed KV.
            full = (kv if prefix == "full" else prompt) // BLOCK
            if prev and (not same or prompt <= prev.full * BLOCK):
                root = len(calls)
                stats["switch" if not same else "shorter"] += 1
            prior = prev.full if prev and prev.root == root else 0
            features = feature_bucket(k, gap, accumulated)
            prev = Call(
                sid, k, root, start, start + dur, prompt, kv, full, prior, features
            )
            calls.append(prev)
    return calls, stats


def events(calls):
    # Return all live blocks before processing new arrivals at the same instant.
    return sorted(
        (at, kind, i)
        for i, c in enumerate(calls)
        for at, kind in ((c.start, 1), (c.end, 0))
    )


def labels(calls):
    """Scorer-only metadata: session terminal indices and next compatible access."""
    terminal = set()
    reuse = {}
    for i, c in enumerate(calls):
        follow = calls[i + 1] if i + 1 < len(calls) else None
        if not follow or follow.sid != c.sid:
            terminal.add(i)
        elif follow.root == c.root:
            reuse[i] = follow.start
    return terminal, reuse


def pressure(calls, timeline):
    # Upper bound reserves final KV from admission, unlike the actual replay.
    _, reuse = labels(calls)
    live = reserved = idle = peak = active = parallel = 0
    intervals = Counter()
    last = timeline[0][0]
    for now, kind, i in timeline:
        c = calls[i]
        if now > last:
            intervals[live, idle, active] += now - last
            last = now
        if kind:
            active += 1
            live += c.prompt_pages
            reserved += c.demand
            idle -= c.prior
        else:
            active -= 1
            live -= c.prompt_pages
            reserved -= c.demand
            if i in reuse:
                idle += c.full
        peak = max(peak, reserved)
        parallel = max(parallel, active)
        if min(live, idle, active) < 0:
            raise ValueError("Invalid overlapping timeline")
    if (live, reserved, idle, active) != (0, 0, 0, 0):
        raise ValueError("Unbalanced exposure")
    return peak, parallel, intervals


def survival(calls):
    """Fit a one-hour conditional survival table on earlier sessions only."""
    gaps = defaultdict(list)
    for i, c in enumerate(calls):
        dt = NEVER
        if i + 1 < len(calls) and calls[i + 1].sid == c.sid:
            dt = calls[i + 1].start - c.end
        gaps[c.features].append(dt)
        gaps[()].append(dt)
    return {k: sorted(v) for k, v in gaps.items()}


def score(table, features, age):
    def counts(bucket):
        values = table[bucket]
        n = len(values)
        return n - bisect_right(values, age), n - bisect_right(values, age + HORIZON)

    risk, idle = counts(())
    prior = (idle + 1) / (risk + 2)
    if not features or features not in table:
        return prior
    risk, idle = counts(features)
    return (idle + 32 * prior) / (risk + 32)
