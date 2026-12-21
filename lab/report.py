"""Compute service SLOs from either API usage or a checked scheduler trace."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

from analyze import events


def quantile(values, percentile):
    return sorted(values)[math.ceil(len(values) * percentile / 100) - 1]


def metrics(run, path, hits, slo, xi):
    clients = list(events(path))
    returning = [r for r in clients if r["turn"]]
    if not returning:
        raise ValueError(f"No returning requests: {path}")
    times, misses, losses, fresh = [], [], [], []
    safe = safe_late = cold = warm = warm_late = 0
    extra_input = extra_input_late = 0
    for row in returning:
        ttft = (row["first_ns"] - row["start_ns"]) / 1e6
        cached = row["api_hit"]
        if cached is None:
            cached = hits[row["rid"]]
        elif hits and cached != hits[row["rid"]]:
            raise ValueError("API and scheduler disagree")
        previous = (row["previous"] - 1) // 16 * 16
        if cached < 0 or cached > previous or cached % 16:
            raise ValueError("Unexpected cache length")
        times.append(ttft)
        misses.append(row["prompt"] - cached)
        losses.append(previous - cached)
        fresh.append(row["prompt"] - previous)
        cold += cached == 0 and previous > 0
        warm += cached == previous
        warm_late += cached == previous and ttft > slo
        safe += misses[-1] <= xi
        safe_late += misses[-1] <= xi and ttft > slo
        # Apply the same P1 calibration to all runs, not a per-policy
        # threshold. Isolate actual excess that 144 fresh tokens would hide.
        if losses[-1] + 144 <= xi < misses[-1]:
            extra_input += 1
            extra_input_late += ttft > slo
    tel = sum(max(t - slo, 0) for t in times)
    passed = sum(t <= slo for t in times)
    seconds = (
        max(r["end_ns"] for r in returning) - min(r["start_ns"] for r in returning)
    ) / 1e9
    gaps = [r["max_gap_ms"] for r in returning if "max_gap_ms" in r and r["output"] > 1]
    result = {
        "run": run.name,
        "case": path.stem,
        "n": len(times),
        "slo_ms": slo,
        "xi": xi,
        "p50_ms": median(times),
        "p95_ms": quantile(times, 95),
        "p99_ms": quantile(times, 99),
        "violation_pct": 100 * (len(times) - passed) / len(times),
        "tel_ms": tel,
        "mean_excess_ms": tel / len(times),
        "mean_recompute": mean(losses),
        "mean_uncached": mean(misses),
        "p99_recompute": quantile(losses, 99),
        "cold": cold,
        "warm": warm,
        "warm_late": warm_late,
        "within_budget": safe,
        "within_late": safe_late,
        "p50_fresh": median(fresh),
        "fresh_over_144": sum(x > 144 for x in fresh),
        "extra_input_over": extra_input,
        "extra_input_late": extra_input_late,
        "return_seconds": seconds,
        "goodput_rps": passed / seconds,
        "output_tps": sum(r["output"] for r in returning) / seconds,
        "p95_max_gap_ms": quantile(gaps, 95) if gaps else None,
    }
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()}


def collect(run, slo, xi):
    hits = {}
    if (run / "joined.csv").exists():
        with (run / "joined.csv").open() as f:
            hits = {row["rid"]: int(row["hit"]) for row in csv.DictReader(f)}
    for case in ("fit", "knee", "pressure", "mixed", "burst", "trace"):
        path = run / f"{case}.jsonl"
        if path.exists():
            yield metrics(run, path, hits, slo, xi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--slo", type=float, default=300)
    parser.add_argument("--xi", type=int, default=2048)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [r for run in args.runs for r in collect(run, args.slo, args.xi)]
    if not rows:
        parser.error("No measurements")
    if args.output:
        with args.output.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print("run case n p99_ms violation% mean_excess_ms mean_recompute goodput_rps")
    for row in rows:
        print(
            *(
                row[k]
                for k in (
                    "run",
                    "case",
                    "n",
                    "p99_ms",
                    "violation_pct",
                    "mean_excess_ms",
                    "mean_recompute",
                    "goodput_rps",
                )
            )
        )


if __name__ == "__main__":
    main()
