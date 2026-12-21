"""P20 diagnostic: does admitting whenever something fits help the population?"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from cohort_choices import paired
from cohort_lane import gate
from cohort_rank import ranker
from cohort_sensitivity import groups
from cohort_sim import replay
from copilot_replay import save


def fit(view, state):
    # Private matched blocks are on the free queue until the allocator
    # touches them. Count the entire input, not only the missing suffix.
    return max(
        range(len(view)), key=lambda i: (view[i].prompt <= state.free, view[i].hits)
    )


def local(width, age, burst):
    def pick(view, state):
        hot = max(range(len(view)), key=lambda i: view[i].hits)
        if view[hot].hits:
            return hot
        if state.streak >= burst or view[0].age_ms < age * 1000:
            return 0
        return min(range(min(len(view), width)), key=lambda i: view[i].prompt)

    return pick


def run(out):
    out.mkdir(exist_ok=False)
    policies = {
        "fcfs": ("fcfs", None),
        "depth": ("q-depth", None),
        "room": ("q-depth", "cold"),
        "one": (ranker("one"), None),
        "one-room": (ranker("one"), "cold"),
        "fit": (fit, None),
        "fit-room": (fit, "cold"),
    }
    for width in (2, 4, 8):
        for age in (0, 30):
            for burst in (1, 3, 30):
                policies[f"local-{width}-{age}-{burst}"] = (
                    local(width, age, burst),
                    "cold",
                )
    all_rows, tables = defaultdict(list), []
    for idx, plan in enumerate(groups("dev", 36)):
        ref = replay(plan, slots=16)
        for name, (policy, room) in policies.items():
            for eviction in (
                ("q-lru", "lru") if name in ("fcfs", "depth", "room") else ("q-lru",)
            ):
                r = replay(
                    plan,
                    policy,
                    slots=16,
                    eviction=eviction,
                    defer=gate(room) if room else None,
                )
                data = paired(name, r, ref)
                tables.append({"batch": idx, "eviction": eviction, **data})
                all_rows[name, eviction].append(data)
    stats = []
    for (name, eviction), sub in all_rows.items():
        stats.append(
            {
                "arm": name,
                "eviction": eviction,
                "groups": len(sub),
                "worst_agent_pct": max(r["worst_pct"] for r in sub),
                "slower25_n": sum(r["slow25"] for r in sub),
                **{k: mean(r[k] for r in sub) for k in sub[0] if k != "arm"},
            }
        )
    save(out / "groups.csv", tables)
    save(out / "summary.csv", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
