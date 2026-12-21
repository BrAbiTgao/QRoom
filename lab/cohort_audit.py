"""Verify identical work across P18/20/21 engines and align GPU telemetry."""

import argparse
import csv
import json
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import mean
from string import hexdigits

from copilot_replay import save
from p11 import events

LOCAL = timezone(timedelta(hours=8))


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f, skipinitialspace=True))


def signature(rows):
    jobs = {}
    for r in rows:
        key = r["rid"]
        pair = (r["prompt_sha256"], r["output_sha256"])
        if key in jobs or any(
            len(d) != 64 or not set(d) <= set(hexdigits) for d in pair
        ):
            raise ValueError("Duplicate request or invalid digest")
        jobs[key] = (r["planned_ms"], r["prompt"], r["output"], *pair)
    return sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()


def telemetry(run):
    if not (run / "clock.csv").exists():
        return []
    (delta,) = csv_rows(run / "clock.csv")
    x, y = map(int, delta.values())
    if abs(x - y) > 100_000_000:
        raise ValueError("Wall clock changed during run")
    offset = (x + y) // 2
    data = []
    for r in csv_rows(run / "gpu.csv"):
        wall = datetime.strptime(r["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(
            tzinfo=LOCAL
        )
        timestamp = round(wall.timestamp() * 1e9) - offset
        temp, power, clock, mem, util = (
            float(v.split()[0]) for v in list(r.values())[1:]
        )
        data.append(
            (
                timestamp,
                {
                    "temp_c": temp,
                    "power_w": power,
                    "clock_mhz": clock,
                    "memory_mib": mem,
                    "util_pct": util,
                },
            )
        )
    return data


def audit(runs):
    by_group = {}
    for run in runs:
        if not (run / "complete").is_file():
            raise ValueError("Incomplete run")
        cfg = json.loads((run / "config.json").read_text())
        samples = telemetry(run)
        checks = csv_rows(run / "ownership.csv")
        if len({r["pid"] for r in checks}) != 1:
            raise ValueError("GPU ownership")
        times = [int(r["monotonic_ns"]) for r in checks]
        for case, arms in cfg["matrix"]:
            group = case.rstrip("0123456789")
            for arm in arms:
                rows = list(events(run / case / (arm + ".jsonl")))
                digest = signature(rows)
                if by_group.setdefault(group, digest) != digest:
                    raise ValueError(
                        f"Changed run inputs or outputs: {run}/{case}/{arm}"
                    )
                a = min(r["start_ns"] for r in rows)
                b = max(r["end_ns"] for r in rows)
                during = [t for t in times if a <= t <= b]
                if not during:
                    raise ValueError("No ownership samples")
                marks = [a, *during, b]
                max_gap = max(v - u for u, v in pairwise(marks)) / 1e9
                readings = [r for t, r in samples if a <= t <= b]
                if samples and not readings:
                    raise ValueError("Telemetry alignment failed")
                gpu = (
                    {k: mean(r[k] for r in readings) for k in readings[0]}
                    if readings
                    else {}
                )
                yield {
                    "run": run.name,
                    "case": case,
                    "group": group,
                    "arm": arm,
                    "gpu": cfg["GPU"],
                    "calls": len(rows),
                    "output": sum(r["output"] for r in rows),
                    "digest": digest,
                    "polls": len(during),
                    "max_gap_s": max_gap,
                    "gpu_samples": len(readings),
                    **gpu,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    data = list(audit(args.runs))
    save(args.out, data)
    print(
        len(data),
        "arms,",
        sum(r["calls"] for r in data),
        "requests,",
        len({r["digest"] for r in data}),
        "distinct inputs",
    )
