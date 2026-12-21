"""P17: disjoint full-day samples for discovery and locked evaluation."""

import argparse
import hashlib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from copilot_prepare import parse
from copilot_replay import save
from jct_probe import SOURCES, eligible, workload
from return_evidence import sessions

DAYS = {
    "dev": (
        "2026-06-03",
        "622a5b0742eeb196d69d9a5ee5f6457cf82d432ddc435b9eb76eb5bb4363f1d0",
    ),
    "test": (
        "2026-06-05",
        "ababba256966dc8bb005c98fbb4b72faea5301e17dcd949fd5b69e71b8239c50",
    ),
}


def select(source, split, used, shapes, *, days=DAYS, output_limit=1024):
    date, digest = days[split]
    origin = int(datetime.fromisoformat(date).replace(tzinfo=UTC).timestamp()) * 10**6
    seen, kept, counts = set(), [], Counter()
    for s in sessions(source, date, sha256=digest):
        key = hashlib.sha256(s.session_id.encode()).digest()
        if key in seen:
            raise ValueError("Repeated ID within day")
        seen.add(key)
        if key in used:
            counts["overlap"] += 1
            continue
        status, rows = parse(s, "new")
        if not rows:
            counts[status] += 1
            continue
        calls = [
            (at - origin, d, q, y, int(k > 0 and rows[k - 1][4] == m), t)
            for k, (at, d, q, y, m, t) in enumerate(rows)
        ]
        if calls[0][0] - calls[0][1] < 0 or calls[-1][0] >= 86_400_000_000:
            counts["outside"] += 1
        elif not eligible(calls, output_limit=output_limit):
            counts["ineligible"] += 1
        elif tuple((q, y) for _, _, q, y, _, _ in calls) in shapes:
            counts["old_shape"] += 1
        else:
            kept.append((key, calls))
    used.update(seen)
    data = [
        {
            "session": i,
            "call": k,
            "at_us": at,
            "duration_us": d,
            "prompt": q,
            "output": y,
            "same_model": same,
            "turn": t,
        }
        for i, (_, calls) in enumerate(sorted(kept))
        for k, (at, d, q, y, same, t) in enumerate(calls)
    ]
    return dict(
        split=split,
        date=date,
        sha256=digest,
        records=len(seen),
        **{
            k: counts[k]
            for k in (
                "overlap",
                "no_success",
                "missing",
                "outside",
                "ineligible",
                "old_shape",
            )
        },
        selected=len(kept),
        calls=len(data),
    ), data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    shapes = set()
    for group in SOURCES:
        plan, meta, _ = workload(group)
        for i in range(len(plan)):
            shapes.add(
                tuple((r["prompt"], r["output"]) for r in meta if r["agent"] == i)
            )
    args.output.mkdir(exist_ok=False)
    used, audit = set(), []
    for split in DAYS:
        stats, rows = select(args.source, split, used, shapes)
        path = args.output / f"{split}.csv"
        save(path, rows)
        stats["csv_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        audit.append(stats)
        print(stats, flush=True)
    save(args.output / "partitions.csv", audit)


if __name__ == "__main__":
    main()
