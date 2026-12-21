"""Select disjoint Copilot partitions and retain structural, relative events only."""

import argparse
import hashlib
import heapq
import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from return_evidence import ARCHIVES, save, sessions

CUTOFF_US = int(datetime(2026, 6, 4, tzinfo=UTC).timestamp() * 1e6)

SPLITS = {
    "train": ("2026-06-01", ARCHIVES["2026-06-01"], 4096),
    "test": (
        "2026-06-07",
        "8b6da125b486aea3eb37c752adf6be14d61dd1e6a584f5967bca7077fafe8c3c",
        2048,
    ),
}


def parse(session, split):
    calls = [
        (t, c)
        for t, turn in enumerate(session.turns)
        for c in turn.llm_calls
        if c.result == "Success"
    ]
    if not calls:
        return "no_success", []
    rows = []
    for t, c in calls:
        if (
            not c.tokens
            or not c.model
            or not c.duration_ms
            or not math.isfinite(c.duration_ms)
            or c.duration_ms < 0
        ):
            return "missing", []
        q, y = c.tokens.prompt, c.tokens.completion
        if q is None or q <= 0 or y is None or y <= 0:
            return "missing", []
        at = datetime.fromisoformat(c.timestamp)
        if at.tzinfo is None:
            at = at.replace(tzinfo=UTC)
        us = round(at.timestamp() * 1e6)
        dur = max(1, round(c.duration_ms * 1000))
        # A temporal buffer in addition to the partition and session-ID split.
        if (split == "train" and us + dur >= CUTOFF_US) or (
            split == "test" and us - dur <= CUTOFF_US
        ):
            return "outside", []
        rows.append((us, dur, q, y, c.model, t))
    rows.sort(key=lambda r: r[0])
    return "eligible", rows


def select(source, split, used):
    date, sha, size = SPLITS[split]
    counts = Counter()
    seen = set()

    def eligible():
        for s in sessions(source, date, sha256=sha):
            key = hashlib.sha256(s.session_id.encode()).digest()
            if key in seen:
                raise ValueError("Repeated session within partition")
            seen.add(key)
            if key in used:
                counts["overlap"] += 1
                continue
            status, rows = parse(s, split)
            counts[status] += 1
            if rows:
                yield key, rows

    chosen = heapq.nsmallest(size, eligible())
    if len(chosen) != size:
        raise ValueError("Insufficient complete sessions")
    used.update(seen)
    origin = min(calls[0][0] for _, calls in chosen)
    data = []
    for sid, (_, calls) in enumerate(chosen):
        prev = None
        for idx, (at, dt, q, y, model, t) in enumerate(calls):
            data.append(
                {
                    "session": sid,
                    "call": idx,
                    "at_us": at - origin,
                    "duration_us": dt,
                    "prompt": q,
                    "output": y,
                    "same_model": int(prev == model),
                    "turn": t,
                }
            )
            prev = model
    stats = {
        "split": split,
        "date": date,
        "records": len(seen),
        **{
            k: counts[k]
            for k in ("overlap", "no_success", "outside", "missing", "eligible")
        },
        "selected": len(chosen),
        "calls": len(data),
    }
    return stats, data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    audit = []
    used = set()
    for split in SPLITS:
        stats, data = select(a.source, split, used)
        print(stats, flush=True)
        save(a.output / f"{split}.csv", data)
        audit.append(stats)
    save(a.output / "partitions.csv", audit)


if __name__ == "__main__":
    main()
