"""Apply the same whole-task and fairness criteria to held-out CPU replays."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from cohort_choices import schedules
from cohort_lane import GATES, gate
from cohort_origin import decompose
from cohort_sensitivity import scalars
from cohort_sim import replay
from copilot_replay import save
from jct_report import pct
from room_report import check
from room_screen import play

CANDIDATES = ("q-room", "q-room-fair", "q-room-job", "q-room-miss", "q-room-program")
STATIC = ("q-four", "q-five", "q-fixed")


def row(r, arm, batch):
    m = scalars(r)
    m.update(
        arm=arm,
        case=batch,
        planned_jct_s=r["mean_s"],
        cold_wait_s=mean(t["first_wait_s"] for t in r["tasks"]),
        return_wait_s=mean(t["later_wait_s"] for t in r["tasks"]),
        resume_wait_s=sum(t["resume_wait_s"] for t in r["requests"]),
    )
    return m


def assess(plan, static, batch):
    refs = {
        "q-depth": play(plan, "q-depth"),
        static: replay(plan, slots=16, defer=gate(GATES[static])),
    }
    origins = {name: decompose(res["requests"]) for name, res in refs.items()}
    for name in CANDIDATES:
        r = play(plan, name)
        split = decompose(r["requests"])
        t = row(r, name, batch)
        if name == "q-room-fair" and r["peak_session"] > 12:
            raise ValueError("Fair limit violated")
        for baseline, ref in refs.items():
            changes = [
                pct(a["jct_s"], b["jct_s"])
                for a, b in zip(r["tasks"], ref["tasks"], strict=True)
            ]
            yield {
                **check(t, row(ref, baseline, batch), changes),
                **split,
                "ref_later_pairs": origins[baseline]["later_pairs"],
                "ref_earlier_pairs": origins[baseline]["earlier_pairs"],
                "reference_s": ref["mean_s"],
                "mean_s": r["mean_s"],
                "ref_lost": ref["lost"],
                "lost": r["lost"],
                "over12": sum(a["passes"] > 12 for a in r["tasks"]),
            }


def run(out, day, static):
    out.mkdir(exist_ok=False)
    by_group, summary = [], []
    for size, cap in ((36, 1024), (36, None), (14, 1024), (24, 1024), (48, 1024)):
        settings = {"day": day, "size": size, "filter": cap or "none"}
        groups = defaultdict(list)
        for i, plan in enumerate(schedules(day, size, cap)):
            for r in assess(plan, static, i):
                by_group.append({**settings, **r})
                groups[r["arm"], r["baseline"]].append(r)
        for (arm, baseline), data in groups.items():

            def avg(k, rows=data):
                return mean(r[k] for r in rows)

            summary.append(
                {
                    **settings,
                    "arm": arm,
                    "baseline": baseline,
                    "groups": len(data),
                    "mean_s": avg("mean_s"),
                    "reference_s": avg("reference_s"),
                    "pooled_pct": pct(avg("mean_s"), avg("reference_s")),
                    "wins": sum(r["mean_pct"] < 0 for r in data),
                    "faster": sum(r["faster"] for r in data),
                    "agents": len(data) * size,
                    "lost": avg("lost"),
                    "ref_lost": avg("ref_lost"),
                    "max_group_pct": max(r["mean_pct"] for r in data),
                    "peak_session": max(r["peak_session"] for r in data),
                    "peak_later": max(r["peak_later"] for r in data),
                    **{
                        k: sum(r[k] for r in data)
                        for k in (
                            "earlier_pairs",
                            "later_pairs",
                            "later_repeat",
                            "later_gt12",
                            "ref_later_pairs",
                            "ref_earlier_pairs",
                        )
                    },
                    "worst_pct": max(r["worst_pct"] for r in data),
                    **{
                        k: sum(r[k] for r in data)
                        for k in ("speed", "fair", "joint", "over12", "slow25")
                    },
                }
            )
        print(settings, flush=True)
    save(out / "groups.csv", by_group)
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("day", choices=("tune", "hold"))
    p.add_argument("static", choices=STATIC)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.out, args.day, args.static)
