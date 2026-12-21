"""Exploratory development-only controls for the cost of the cumulative cap."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from agent_probe import batch, pool
from agent_screen import exposure
from copilot_replay import save
from jct_probe import N
from working_lane import bounded
from working_screen import CAPACITY, replay


def controls(plan):
    for capacity in (CAPACITY, N * 32768):
        for name, limit in [
            ("q-depth", 1000),
            *(("q-cap", n) for n in (6, 9, 12, 15, 18, 24, 32)),
            ("q-agent", 12),
        ]:
            trace = []
            result = replay(
                plan,
                bounded,
                limit=limit,
                trace=trace,
                physical_capacity=capacity,
                agent_mode=None if name == "q-depth" else name,
            )
            grouped = defaultdict(list)
            for r in trace:
                grouped[r["agent"]].append(r)
            tasks = [exposure(c) for c in grouped.values()]
            if capacity > CAPACITY and result["lost"] != 0:
                raise ValueError("Full residency control lost cached pages")
            if max(r["passes"] for r in tasks) > limit:
                raise ValueError("Agent cumulative cap violated")
            yield {
                "arm": name,
                "limit": limit if name != "q-depth" else None,
                "tokens": capacity,
                "mean_s": result["mean_s"],
                "lost": result["lost"],
                "max_queue_s": max(
                    r["first_wait_s"] + r["later_wait_s"] for r in tasks
                ),
                "mean_first_s": mean(r["first_wait_s"] for r in tasks),
                "mean_later_s": mean(r["later_wait_s"] for r in tasks),
                "repeated": sum(r["repeated"] for r in tasks),
                "over12": sum(r["over12"] for r in tasks),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = []
    for i in range(len(pool("dev")) // N):
        plan, _, _ = batch("dev", i, str(i))
        rows.extend(dict(batch=i, **row) for row in controls(plan))
    save(a.out, rows)
