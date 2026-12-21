"""Pair comparisons within each non-warmup cell; do not pool across orders."""

import argparse
from collections import defaultdict
from pathlib import Path

from cohort_report import compare, inspect, save_tables
from jct_report import pct
from room_probe import experiment


def check(t, ref, changes):
    gain = pct(t["mean_s"], ref["mean_s"])
    worst = pct(t["max_s"], ref["max_s"])
    wait = pct(t["max_wait_s"], ref["max_wait_s"])
    wins = sum(x < 0 for x in changes)
    speed = gain <= -3 and wins > len(changes) // 2 and worst <= 5
    fair = t["peak_session"] <= 12 and wait <= 0 and max(changes) <= 25
    return {
        "case": t["case"],
        "arm": t["arm"],
        "baseline": ref["arm"],
        "agents": len(changes),
        "mean_pct": gain,
        "planned_pct": pct(t["planned_jct_s"], ref["planned_jct_s"]),
        "max_pct": worst,
        "span_pct": pct(t["span_s"], ref["span_s"]),
        "max_wait_pct": wait,
        "faster": wins,
        "peak_session": t["peak_session"],
        "slow25": sum(x > 25 for x in changes),
        "worst_pct": max(changes),
        "speed": speed,
        "fair": fair,
        "joint": speed and fair,
        "cold_wait_diff_s": t["cold_wait_s"] - ref["cold_wait_s"],
        "return_wait_diff_s": t["return_wait_s"] - ref["return_wait_s"],
        "resume_wait_diff_s": (t["resume_wait_s"] - ref["resume_wait_s"])
        / len(changes),
    }


def paired(totals, pairs):
    compare(totals, pairs)
    for ref in totals:
        if ref["arm"] not in ("q-depth", "q-four", "q-five", "q-fixed"):
            continue
        js = {r["sid"]: r["jct_s"] for r in pairs if r["arm"] == ref["arm"]}
        for t in totals:
            if ref["arm"] == t["arm"]:
                continue
            changes = [
                pct(r["jct_s"], js[r["sid"]]) for r in pairs if r["arm"] == t["arm"]
            ]
            if len(changes) != len(js):
                raise ValueError("Missing session comparison")
            yield check(t, ref, changes)


def report(phase, run, out):
    batch = experiment(phase)
    groups = {name: name[:-1] for name in batch[0]}
    tables = defaultdict(list)
    for t, pairs, calls in inspect(run, batch, groups, {}, 16, 8191, 2048):
        t["warmup"] = t["case"].endswith("0")
        tables["summary"].append(t)
        tables["sessions"].extend(pairs)
        tables["requests"].extend(calls)
    for case in groups:
        if case.endswith("0"):
            continue
        totals = [r for r in tables["summary"] if r["case"] == case]
        pairs = [r for r in tables["sessions"] if r["case"] == case]
        tables["checks"].extend(paired(totals, pairs))
    save_tables(out, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase")
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    report(a.phase, a.run, a.out)
