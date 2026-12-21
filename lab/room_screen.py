"""P20 transfer: separate who runs next from whether a new chain should open."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from cohort_choices import paired, schedules
from cohort_floor import simulated
from cohort_lane import gate
from cohort_rank import ranker
from cohort_sim import replay
from copilot_replay import save
from jct_report import pct

ARMS = {
    "q-depth": ("q-depth", None),
    "q-fixed": ("q-depth", "fixed"),
    "q-room": ("q-depth", "cold"),
    "q-room-all": ("q-depth", "all"),
    "q-room-job": ("session", "cold"),
    "q-room-fair": ("q-agent", "cold"),
    "q-agent": ("q-agent", None),
    "q-pace": ("q-pace", None),
    "q-room-warm": ("warm", "cold"),
    "q-room-program": ("program", "cold"),
    "q-room-miss": ("prefill", "cold"),
    "q-room-time": ("length", "cold"),
}


def play(plan, arm, slots=16, **options):
    name, mode = ARMS[arm]
    policy = name if name in ("q-depth", "q-agent", "q-pace") else ranker(name)
    return replay(
        plan, policy, slots=slots, defer=gate(mode) if mode else None, **options
    )


def record(runs, case, settings):
    for arm, r in runs.items():
        base = runs["q-depth"]
        fixed = runs["q-fixed"]
        metrics = paired(arm, r, base)
        turns = r["requests"]
        bound = simulated(case, turns, 8191 * 16)
        yield {
            **settings,
            **metrics,
            **bound,
            "faster_fixed": sum(
                a["jct_s"] < b["jct_s"]
                for a, b in zip(r["tasks"], fixed["tasks"], strict=True)
            ),
            "vs_fixed_pct": pct(r["mean_s"], fixed["mean_s"]),
            "max_vs_fixed_pct": pct(r["max_s"], fixed["max_s"]),
            "mean_first_s": mean(t["first_wait_s"] for t in r["tasks"]),
            "mean_return_s": mean(t["later_wait_s"] for t in r["tasks"]),
        }


def run(out):
    out.mkdir(exist_ok=False)
    groups, summary = [], []
    for n, cap in [(36, 1024), (36, None), (14, 1024), (24, 1024), (48, 1024)]:
        setup = {"size": n, "filter": cap or "none"}
        rows = defaultdict(list)
        for index, plan in enumerate(schedules("tune", n, cap)):
            jobs = {
                a: play(plan, a)
                for a in ARMS
                if n == 36
                or a in ("q-depth", "q-fixed", "q-room", "q-agent", "q-room-fair")
            }
            for row in record(jobs, plan, {**setup, "batch": index}):
                rows[row["arm"]].append(row)
                groups.append(row)
        for arm, data in rows.items():
            stats = {}
            for k in data[0]:
                if k in ("size", "filter", "batch", "arm"):
                    continue
                vals = [r[k] for r in data if r[k] is not None]
                stats[k] = mean(vals) if vals else None
            summary.append(
                {
                    **setup,
                    "arm": arm,
                    "groups": len(data),
                    **stats,
                    "wins": sum(r["mean_pct"] < 0 for r in data),
                    "wins_fixed": sum(r["vs_fixed_pct"] < 0 for r in data),
                    "forced": sum(bool(r["min_shortfall"]) for r in data),
                }
            )
        print(setup, flush=True)
    save(out / "groups.csv", groups)
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
