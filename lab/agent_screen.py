"""P17: repeated exposure in the four-slot approximation; not GPU timing."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from agent_probe import batch, pool
from copilot_replay import save
from jct_probe import N
from working_lane import bounded, rank
from working_screen import replay


def exposure(rows):
    rows = sorted(rows, key=lambda r: r["call"])
    counts = [r["passed_by"] for r in rows]
    repeated = sum(x > 0 for x in counts) >= 2
    return {
        "passes": sum(counts),
        "peak": max(counts),
        "exposed": sum(x > 0 for x in counts),
        "repeated": repeated,
        "severe": sum(x >= 6 for x in counts) >= 2,
        "twice12": sum(x >= 12 for x in counts) >= 2,
        "over12": sum(counts) > 12,
        "first_passes": counts[0],
        "later_passes": sum(counts[1:]),
        "first_wait_s": rows[0]["queue_s"],
        "later_wait_s": sum(r["queue_s"] for r in rows[1:]),
    }


def simulate(plan, arm, latency=18):
    trace = []
    if arm in ("q-depth", "q-bound", "q-set"):
        depth = arm == "q-depth"
        res = replay(
            plan,
            rank if arm == "q-set" else bounded,
            latency,
            limit=1000 if depth else 12,
            trace=trace,
        )
    else:
        res = replay(plan, None, latency, trace=trace, agent_mode=arm)
    groups = defaultdict(list)
    for r in trace:
        groups[r["agent"]].append(r)
    tasks = []
    for i, chain in enumerate(plan):
        calls = groups[i]
        if len(calls) != len(chain):
            raise ValueError("Missing admission")
        tasks.append(
            dict(
                agent=i,
                calls=len(calls),
                prompt=chain[0][1],
                jct_s=calls[0]["jct_s"],
                queue_s=sum(r["queue_s"] for r in calls),
                **exposure(calls),
            )
        )
    return tasks, res


def screen(split, arms, latency=18, spread=3000):
    for n in range(len(pool(split)) // N):
        plan, _, _ = batch(split, n, str(n))
        for seq in plan:
            start, q, y = seq[0]
            seq[0] = (round(start * spread / 3000), q, y)
        for arm in arms:
            tasks, res = simulate(plan, arm, latency)
            for task in tasks:
                yield dict(
                    split=split,
                    batch=n,
                    arm=arm,
                    step_ms=latency,
                    spread_ms=spread,
                    live_loss=res["lost"],
                    **task,
                )


def aggregate(rows):
    return dict(
        agents=len(rows),
        groups=len({r["batch"] for r in rows}),
        affected=len({r["batch"] for r in rows if r["repeated"]}),
        **{
            k: sum(r[k] for r in rows)
            for k in ("repeated", "severe", "twice12", "over12")
        },
        max_passes=max(r["passes"] for r in rows),
        max_wait_s=max(r["queue_s"] for r in rows),
        mean_wait_s=mean(r["queue_s"] for r in rows),
        mean_s=mean(r["jct_s"] for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("arms", nargs="+")
    p.add_argument("--latency", type=int, default=18)
    p.add_argument("--spread", type=int, default=3000)
    a = p.parse_args()
    results = list(screen(a.split, a.arms, a.latency, a.spread))
    save(a.output, results)
    for arm in a.arms:
        print(arm, aggregate([r for r in results if r["arm"] == arm]))
