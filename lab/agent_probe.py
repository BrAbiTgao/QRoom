"""P17: new days, chronological calls, hash-ordered non-overlapping batches."""

import argparse
import csv
import hashlib
import signal
from functools import cache

from copilot_replay import save
from copilot_trace import read
from jct_probe import N, build, eligible
from p11 import LAB, interrupted, launch

PHASES = {
    "discover": ("dev", "CD", 1, ("q-set", "q-depth")),
    "test": ("test", "EF", 1, ("q-agent", "q-depth", "q-set")),
    "repeat": ("test", "FE", 2, ("q-agent", "q-depth")),
}


@cache
def pool(split):
    folder = LAB / "runs/p17-input"
    path = folder / f"{split}.csv"
    with (folder / "partitions.csv").open() as f:
        meta = next(r for r in csv.DictReader(f) if r["split"] == split)
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["csv_sha256"]:
        raise ValueError("Input partition changed")
    items = sorted(read(path).items())
    if len(items) != int(meta["selected"]) or not all(eligible(c) for _, c in items):
        raise ValueError("Unexpected session filter")
    return items


def batch(split, index, group):
    items = pool(split)
    return build(
        items[index * N : (index + 1) * N],
        len(items),
        group,
        171 + index + (2 if split == "test" else 0),
    )


def matrix(phase):
    split, groups, trial, arms = PHASES[phase]
    jobs, rows = {}, []
    for g in groups:
        plan, meta, seed = batch(split, sorted(groups).index(g), g)
        jobs[g + str(trial)] = (arms, plan, seed, None)
        rows.extend(meta)
        arms = arms[::-1]
    return jobs, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("phase", choices=PHASES)
    a = p.parse_args()
    if not a.tag.replace("-", "").isalnum():
        p.error("Use a new tag")
    jobs, rows = matrix(a.phase)
    signal.signal(signal.SIGTERM, interrupted)
    folder = LAB / "runs" / a.tag
    launch(folder, extension=jobs, queue_slots=4)
    save(folder / "calls.csv", rows)
