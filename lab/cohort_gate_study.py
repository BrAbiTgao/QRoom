"""Development-only P18 controls for a KV headroom gate on top of Q-Depth."""

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import mean
from typing import NamedTuple
from unittest.mock import patch

import cohort_sim
from agent_probe import pool
from copilot_replay import save
from jct_probe import build


class Case(NamedTuple):
    case: str
    n: int = 36
    pages: int = 8191
    spread_ms: int = 3000
    step_ms: int = 18
    budget: int = 2048
    window: int = 32


def scenarios():
    yield Case("default")
    for n in (4, 8, 14, 24, 48, 64):
        yield Case(f"jobs-{n}", n=n)
    for n in (36, 48, 64):
        yield Case(f"wide-window-{n}", n=n, window=64)
    for p in (4095, 6143, 14335, 32767):
        yield Case(f"pages-{p}", pages=p)
    for t in (30000, 90000):
        yield Case(f"spread-{t}", spread_ms=t)
    for b in (1024, 4096, 8192):
        yield Case(f"budget-{b}", budget=b)
    for t in (8, 12, 24, 32):
        yield Case(f"step-{t}", step_ms=t)


def gate(candidate, state, *, share, mode):
    if (mode == "cold" and candidate.hits) or (mode == "first" and candidate.history):
        return False
    return (
        state.running > 0 and state.active + candidate.prompt > share * state.capacity
    )


def arms(cfg):
    # Include every possible static cap up to 16, not just a weak baseline.
    for slots in range(1, min(16, cfg.n) + 1):
        yield f"slots-{slots}", slots, None
    if cfg.n < 16:
        for slots in (6, 16):
            if slots > cfg.n:
                yield f"slots-{slots}", slots, None
    trial = (
        (20, 30, 40, 50, 60, 65, 70, 75, 80, 90)
        if cfg.case == "default"
        else (60, 70, 80)
    )
    for share in trial:
        yield f"cold-{share}", 16, partial(gate, share=share / 100, mode="cold")
    for mode in ("first", "all"):
        yield f"{mode}-70", 16, partial(gate, share=0.70, mode=mode)
    if cfg.case == "default":
        for slots in (4, 6, 8, 32):
            yield (
                f"cold-70-slots-{slots}",
                slots,
                partial(gate, share=0.70, mode="cold"),
            )


def metrics(run):
    counts = defaultdict(int)
    for r in run["requests"]:
        counts[r["agent"]] += int(r["passed_by"] > 0)
    tasks = run["tasks"]
    return {
        **{k: v for k, v in run.items() if isinstance(v, (float, int))},
        "max_queue_s": max(t["queue_s"] for t in tasks),
        "mean_first_wait_s": mean(t["first_wait_s"] for t in tasks),
        "mean_later_wait_s": mean(t["later_wait_s"] for t in tasks),
        "over12": sum(t["passes"] > 12 for t in tasks),
        "repeated": sum(n >= 2 for n in counts.values()),
    }


def compare(x, b, ref):
    mean_pct = 100 * (x["mean_s"] / b["mean_s"] - 1)
    max_pct = 100 * (x["max_s"] / b["max_s"] - 1)
    pairs = [
        100 * (a["jct_s"] / c["jct_s"] - 1)
        for a, c in zip(x["tasks"], b["tasks"], strict=True)
    ]
    faster = sum(p < 0 for p in pairs)
    return {
        f"mean_vs_{ref}_pct": mean_pct,
        f"worst_vs_{ref}_pct": max(pairs),
        f"max_vs_{ref}_pct": max_pct,
        f"wins_vs_{ref}": faster,
        f"slow25_vs_{ref}": sum(p > 25 for p in pairs),
        f"speed_vs_{ref}": int(
            mean_pct <= -3 and faster > len(pairs) / 2 and max_pct <= 5
        ),
    }


def study(cfg):
    items = pool("dev")
    by_arm = defaultdict(list)
    pairs = []
    # The simulator mirrors the native window of 32 by default. Change only
    # this process-local constant for the explicit wider-window diagnostic.
    with patch.object(cohort_sim, "WINDOW", cfg.window):
        for group in range(len(items) // cfg.n):
            start = cfg.n * group
            plan, _, _ = build(
                items[start : start + cfg.n],
                len(items),
                str(group),
                0,
                size=cfg.n,
                spread=cfg.spread_ms,
            )
            results = {}
            for label, slots, defer in arms(cfg):
                results[label] = cohort_sim.replay(
                    plan,
                    "q-depth",
                    slots=slots,
                    capacity=cfg.pages * 16,
                    budget=cfg.budget,
                    latency=cfg.step_ms,
                    defer=defer,
                )
            best = min(
                r["mean_s"] for key, r in results.items() if key.startswith("slots-")
            )
            for label, result in results.items():
                by_arm[label].append(
                    {
                        **metrics(result),
                        **compare(result, results["slots-16"], "16"),
                        **compare(result, results["slots-6"], "6"),
                        "oracle_static_s": best,
                    }
                )
                if cfg.case == "default" and label in (
                    "slots-6",
                    "slots-16",
                    "cold-70",
                ):
                    pairs.extend(
                        {"group": group, "arm": label, **r} for r in result["tasks"]
                    )
    return by_arm, pairs


def summarize(cfg, by_arm):
    avg = {arm: mean(row["mean_s"] for row in rows) for arm, rows in by_arm.items()}
    best = min((arm for arm in avg if arm.startswith("slots-")), key=avg.get)
    for arm, rows in by_arm.items():
        row = {
            **cfg._asdict(),
            "arm": arm,
            "groups": len(rows),
            "best_static": best,
            "best_static_s": avg[best],
            **{k: mean(r[k] for r in rows) for k in rows[0]},
        }
        for baseline, label in [("slots-16", "16"), ("slots-6", "6"), (best, "best")]:
            row[f"pooled_vs_{label}_pct"] = 100 * (avg[arm] / avg[baseline] - 1)
            row[f"groups_faster_{label}"] = sum(
                r["mean_s"] < b["mean_s"]
                for r, b in zip(rows, by_arm[baseline], strict=True)
            )
        yield row


def run(path):
    path.mkdir(exist_ok=False)
    summary, groups, tasks = [], [], []
    for cfg in scenarios():
        data, paired = study(cfg)
        summary.extend(summarize(cfg, data))
        groups.extend(
            {"case": cfg.case, "arm": arm, "group": i, **r}
            for arm, rows in data.items()
            for i, r in enumerate(rows)
        )
        tasks.extend(paired)
        print(cfg.case, len(data["slots-16"]), flush=True)
    save(path / "summary.csv", summary)
    save(path / "groups.csv", groups)
    save(path / "tasks.csv", tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
