"""P12 supplementary holdout C. No filtering by LRU or candidate performance."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from copilot_replay import save
from waiting_lab import cell

GAPS = {"bounded": (1000, 3000), "wide": (500, 6000), "spikes": "spikes", "long": None}
POLICIES = (
    "lru",
    "q-lru",
    "rr",
    "q-rr",
    "q-auto-base-rr",
    "q-bulk-base-rr",
    "q-guard-bulk-base-rr",
)


def run(job):
    name, n = job
    return [
        dict(wait=name, **r)
        for r in cell(
            "C",
            n,
            True,
            gap_ms=GAPS[name],
            arms=POLICIES,
            caps=(6143, 8191, 10239),
            signals=("none",),
        )
    ]


def summarize(rows):
    for name in GAPS:
        part = {
            (r["slots"], r["cap"], r["arm"]): r
            for r in rows
            if r["wait"] == name and "arm" in r
        }
        for arm in POLICIES:
            pairs = [
                (r, part[n, c, "q-lru"]) for (n, c, a), r in part.items() if a == arm
            ]
            changes = {}
            for field in ("mean", "unc99", "second", "affected"):
                ratios = [
                    100 * (r[field] / ref[field] - 1) for r, ref in pairs if ref[field]
                ]
                changes[field] = round(median(ratios), 2) if ratios else None
                if len(ratios) != len(pairs):
                    changes[field + "_zero"] = len(pairs) - len(ratios)
            print(name, arm, len(pairs), changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    jobs = [(name, n) for name in GAPS for n in (16, 20, 24)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [r for batch in pool.map(run, jobs) for r in batch]
    save(args.output, rows)
    summarize(rows)
