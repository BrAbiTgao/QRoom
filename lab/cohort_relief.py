"""Post-hoc CPU follow-up. Old development workloads only; never score 06-04."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from cohort_choices import schedules
from cohort_confirm import row
from cohort_sensitivity import groups
from cohort_sim import replay
from copilot_replay import save
from jct_report import pct
from room_report import check

ARMS = ("fixed", "room", "cold-six", "both", "either", "relief")


def restriction(arm):
    def defer(c, s):
        full = s.running >= 6
        if arm == "fixed":
            return full
        if not s.running or c.hits:
            return False
        projected = 100 * (s.active + c.prompt)
        crowded = projected > 65 * s.capacity
        if arm == "room":
            return crowded
        if arm == "cold-six":
            return full
        if arm == "both":
            return full and crowded
        if arm == "either":
            return full or crowded
        if arm == "relief":
            return crowded and (full or projected > 75 * s.capacity)
        raise ValueError(arm)

    return defer


def study(plan, batch):
    fixed = replay(plan, slots=6)
    ref = row(fixed, "fixed", batch)
    for arm in ARMS:
        r = replay(plan, slots=16, defer=restriction(arm))
        if arm == "fixed" and (
            r["tasks"] != fixed["tasks"] or r["order"] != fixed["order"]
        ):
            raise ValueError("Static control mismatch")
        changes = [
            pct(a["jct_s"], b["jct_s"])
            for a, b in zip(r["tasks"], fixed["tasks"], strict=True)
        ]
        yield {
            **check(row(r, arm, batch), ref, changes),
            "mean_s": r["mean_s"],
            "lost": r["lost"],
            "over12": sum(t["passes"] > 12 for t in r["tasks"]),
        }


def run(out):
    out.mkdir(exist_ok=False)
    raw, summary = [], []
    for day, plans in (
        ("06-03", groups("dev", 36)),
        ("06-02", schedules("tune", 36, 1024)),
        ("06-02-all", schedules("tune", 36, None)),
    ):
        by_arm = defaultdict(list)
        for i, plan in enumerate(plans):
            for r in study(plan, i):
                raw.append({"day": day, **r})
                by_arm[r["arm"]].append(r)
        for arm, rs in by_arm.items():
            summary.append(
                {
                    "day": day,
                    "arm": arm,
                    "groups": len(rs),
                    "mean_s": mean(r["mean_s"] for r in rs),
                    "lost": mean(r["lost"] for r in rs),
                    "worst_pct": max(r["worst_pct"] for r in rs),
                    **{
                        k: sum(r[k] for r in rs)
                        for k in ("speed", "joint", "faster", "slow25", "over12")
                    },
                }
            )
    save(out / "groups.csv", raw)
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
