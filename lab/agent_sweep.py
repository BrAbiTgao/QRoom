"""P17: CPU-only sensitivity and ablations. No labels passed to scheduling."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from agent_lane import MODES
from agent_screen import aggregate, screen
from copilot_replay import save
from jct_probe import N
from jct_report import pct

BASE = ("q-depth", "q-set", "q-bound", *MODES)
SCENARIOS = ((18, 3000), (16, 3000), (20, 3000), (18, 30000), (18, 90000))


def comparisons(rows):
    batches = defaultdict(list)
    for r in rows:
        batches[r["arm"], r["batch"]].append(r)
    for (arm, batch), tasks in batches.items():
        ref = batches["q-depth", batch]
        if len(tasks) != N or [r["agent"] for r in tasks] != [r["agent"] for r in ref]:
            raise ValueError("Agent mismatch")
        changes = [pct(r["jct_s"], b["jct_s"]) for r, b in zip(tasks, ref, strict=True)]
        s = aggregate(tasks)
        t = aggregate(ref)
        yield {
            "arm": arm,
            "batch": batch,
            "mean_s": s["mean_s"],
            "mean_pct": pct(s["mean_s"], t["mean_s"]),
            "faster": sum(x < 0 for x in changes),
            "slow25": sum(x > 25 for x in changes),
            "worst_pct": max(changes),
            "max_wait_pct": pct(s["max_wait_s"], t["max_wait_s"]),
            "max_passes": s["max_passes"],
            "repeated": s["repeated"],
        }


def summarize(rows, diff):
    for arm in dict.fromkeys(r["arm"] for r in rows):
        tasks = [r for r in rows if r["arm"] == arm]
        comp = [r for r in diff if r["arm"] == arm]
        yield dict(
            arm=arm,
            **aggregate(tasks),
            mean_first_s=mean(r["first_wait_s"] for r in tasks),
            mean_later_s=mean(r["later_wait_s"] for r in tasks),
            mean_lost=mean(r["live_loss"] for r in tasks),
            groups_faster=sum(r["mean_pct"] < 0 for r in comp),
            groups_no_worse_max_wait=sum(r["max_wait_pct"] <= 0 for r in comp),
            slower25=sum(r["slow25"] for r in comp),
        )


def run(out):
    out.mkdir(exist_ok=False)
    totals, groups, cohorts = [], [], []
    for split in ("dev", "test"):
        for latency, spread in SCENARIOS:
            main = latency == 18 and spread == 3000
            arms = BASE if main else ("q-depth", "q-set", "q-agent")
            meta = {"split": split, "step_ms": latency, "spread_ms": spread}
            rows = list(screen(split, arms, latency, spread))
            diff = list(comparisons(rows))
            groups.extend({**meta, **r} for r in diff)
            totals.extend({**meta, **r} for r in summarize(rows, diff))
            if main:
                save(out / f"{split}.csv", rows)
                for arm in arms:
                    for level in range(3):
                        tasks = [
                            r
                            for r in rows
                            if r["arm"] == arm and min(2, r["exposed"]) == level
                        ]
                        if tasks:
                            cohorts.append(
                                dict(
                                    split=split,
                                    arm=arm,
                                    exposed_bin=level,
                                    n=len(tasks),
                                    **{
                                        k: mean(r[k] for r in tasks)
                                        for k in (
                                            "calls",
                                            "first_wait_s",
                                            "later_wait_s",
                                            "queue_s",
                                            "jct_s",
                                            "passes",
                                        )
                                    },
                                )
                            )
            print(meta, flush=True)
    save(out / "summary.csv", totals)
    save(out / "groups.csv", groups)
    save(out / "cohorts.csv", cohorts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
