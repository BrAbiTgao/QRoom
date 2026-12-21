"""New development and blind days. Do not filter on total output at ingestion."""

import argparse
import csv
import hashlib
from functools import cache
from pathlib import Path

from agent_prepare import select
from agent_probe import pool
from copilot_replay import save
from copilot_trace import read
from jct_probe import SOURCES, build, eligible, workload
from p11 import LAB

DAYS = {
    "tune": (
        "2026-06-02",
        "95b0450041095dbe88181b88841c64b1e42f55a0127aa7abe91c1c9d3b424240",
    ),
    "hold": (
        "2026-06-04",
        "fd81d45e0149cae10aa193f2c2536ae709a5eba61b5aa886e534587e80473028",
    ),
}
FOLDER = LAB / "runs/p19-input"


def signature(calls):
    return tuple((q, y) for _, _, q, y, _, _ in calls)


def prepare(source, out):
    shapes = set()
    for g in SOURCES:
        plan, rows, _ = workload(g)
        shapes.update(
            tuple((r["prompt"], r["output"]) for r in rows if r["agent"] == i)
            for i in range(len(plan))
        )
    for day in ("dev", "test"):
        shapes.update(signature(calls) for _, calls in pool(day))
    used, audit = set(), []
    out.mkdir(exist_ok=False)
    for day in DAYS:
        stats, rows = select(source, day, used, shapes, days=DAYS, output_limit=None)
        path = out / f"{day}.csv"
        save(path, rows)
        stats["csv_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        shapes.update(signature(c) for c in read(path).values())
        audit.append(stats)
        print(day, stats["records"], stats["selected"], stats["csv_sha256"], flush=True)
    save(out / "partitions.csv", audit)


@cache
def partition(day):
    date, digest = DAYS[day]
    with (FOLDER / "partitions.csv").open() as f:
        record = next(r for r in csv.DictReader(f) if r["split"] == day)
    path = FOLDER / f"{day}.csv"
    if (record["date"], record["sha256"], record["csv_sha256"]) != (
        date,
        digest,
        hashlib.sha256(path.read_bytes()).hexdigest(),
    ):
        raise ValueError("New day provenance mismatch")
    items = sorted(read(path).items())
    if len(items) != int(record["selected"]) or not all(
        eligible(c, output_limit=None) for _, c in items
    ):
        raise ValueError("Wrong session selection")
    return items


@cache
def population(day, cap):
    return [
        (i, c) for i, c in partition(day) if cap is None or sum(x[3] for x in c) <= cap
    ]


def make(day, index, size, *, cap=1024, spread=3000, group=None):
    items = population(day, cap)
    return build(
        items[index * size : (index + 1) * size],
        len(items),
        group or f"{day}{index}",
        (2000 if day == "tune" else 3000) + index,
        size=size,
        spread=spread,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.source, a.out)
