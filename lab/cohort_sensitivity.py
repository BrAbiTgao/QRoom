"""Resource and population controls, development data only (P18)."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from agent_probe import pool
from cohort_probe import BASE
from cohort_sim import replay
from copilot_replay import save
from jct_probe import build


def groups(day, size, spread=3000):
    items = pool(day)
    for i in range(len(items) // size):
        yield build(
            items[size * i : size * (i + 1)],
            len(items),
            str(i),
            0,
            size=size,
            spread=spread,
        )[0]


def settings():
    for n in [4, 6, 8, 12, 16, 32]:
        yield 36, n, 8191, 2048
    for n in [4, 16]:
        for p in [4095, 6143, 14335, 32767]:
            yield 36, n, p, 2048
        for b in [1024, 4096, 8192]:
            yield 36, n, 8191, b
        for size in [14, 24, 48, 64]:
            yield size, n, 8191, 2048


def simple(plan, arm, slots, pages, budget, **kw):
    return replay(
        plan,
        "fcfs" if arm in ("lru", "q-lru") else arm,
        slots=slots,
        budget=budget,
        capacity=16 * pages,
        eviction="lru" if arm == "lru" else "q-lru",
        **kw,
    )


def scalars(r):
    fields = {k: v for k, v in r.items() if isinstance(v, (int, float))}
    fields["max_wait_s"] = max(t["queue_s"] for t in r["tasks"])
    fields["queue_s"] = mean(t["queue_s"] for t in r["tasks"])
    return fields


def run(out):
    out.mkdir(exist_ok=False)
    rows, summary = [], []
    for size, n, p, b in settings():
        cfg = {"sessions": size, "slots": n, "pages": p, "budget": b}
        results = defaultdict(list)
        for i, plan in enumerate(groups("dev", size)):
            for arm in BASE:
                metrics = scalars(simple(plan, arm, n, p, b))
                results[arm].append(metrics)
                rows.append({**cfg, "arm": arm, "batch": i, **metrics})
        for arm, sub in results.items():
            summary.append(
                {
                    **cfg,
                    "arm": arm,
                    "groups": len(sub),
                    "faster_than_depth": sum(
                        t["mean_s"] < d["mean_s"]
                        for t, d in zip(sub, results["q-depth"], strict=True)
                    ),
                    **{k: mean(r[k] for r in sub) for k in sub[0]},
                }
            )
        print(size, n, p, b, flush=True)
    save(out / "groups.csv", rows)
    save(out / "summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
