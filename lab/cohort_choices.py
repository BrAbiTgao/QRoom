"""P19 CPU: compete inside the live window, then re-run complete policies."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean

from cohort_data import make, population
from cohort_rank import PREFILL, RANKS, STEP, cost, ranker
from cohort_sensitivity import scalars
from cohort_sim import replay
from copilot_replay import save
from jct_report import pct

ORACLES = (
    "true-call",
    "true-session",
    "true-hot-call",
    "true-hot-session",
    "true-steps",
)
BASIC = ("fcfs", "q-depth", "q-pace", "q-agent")


@lru_cache(maxsize=4096)
def exact(future, miss):
    _, _, now = future[0]
    current = PREFILL * miss + STEP * now
    return current, current + sum(
        gap + PREFILL * added + STEP * output for gap, added, output in future[1:]
    )


def informed(name):
    if name not in ORACLES:
        raise ValueError(name)

    def choose(view, state):
        if name == "true-steps":
            return min(
                range(len(view)), key=lambda i: (len(view[i].future), -view[i].hits)
            )
        use_hot = "hot" in name
        pos = int(name.endswith("session"))

        def key(i):
            c = view[i]
            if use_hot and not c.hits:
                return 1, 0
            return 0, exact(c.future, c.prompt - c.hits)[pos]

        return min(range(len(view)), key=key)

    return choose


def schedules(day, size, cap):
    for n in range(len(population(day, cap)) // size):
        yield make(day, n, size, cap=cap)[0]


class Competition:
    """Ex post diagnostics. Offline labels are never sent to an online ranker."""

    def __init__(self):
        self.tally = Counter()
        self.seen = set()
        self.coexist = Counter()

    def __call__(self, view, state):
        choice = ranker("one")(view, state)
        # Exclude unsuccessful allocation attempts. No result here changes choice.
        if view[choice].prompt > state.free:
            return choice
        self.coexist["success"] += 1
        hot = sum(bool(c.hits) for c in view)
        self.coexist["multi_hot"] += int(hot >= 2)
        self.coexist["multi_cold"] += int(len(view) - hot >= 2 and not hot)
        self.coexist["mixed"] += int(hot > 0 and len(view) > hot)
        self.coexist["multi_return"] += int(sum(bool(c.history) for c in view) >= 2)
        for i, j in combinations(range(len(view)), 2):
            a, b = view[i], view[j]
            # Score each pair once per observed hit state, not every blocked step.
            key = tuple((c.first_ms, c.history, c.prompt, c.hits) for c in (a, b))
            if key in self.seen:
                continue
            self.seen.add(key)
            kind = ("both_cold", "mixed", "both_hot")[int(a.hits > 0) + int(b.hits > 0)]
            for k, label in enumerate(("call", "session")):
                gap = (
                    exact(a.future, a.prompt - a.hits)[k]
                    - exact(b.future, b.prompt - b.hits)[k]
                )
                if not gap:
                    continue
                for name in (
                    "one",
                    "program",
                    "prefill",
                    "length",
                    "session",
                    "follow",
                ):
                    diff = cost(name, a) - cost(name, b)
                    metric = (kind, label, name)
                    self.tally[metric, "n"] += 1
                    self.tally[metric, "wins"] += int(gap * diff > 0)
                    self.tally[metric, "ties"] += int(diff == 0)
        return choice


def paired(label, result, ref):
    shifts = [
        pct(r["jct_s"], b["jct_s"])
        for r, b in zip(result["tasks"], ref["tasks"], strict=True)
    ]
    return {
        "arm": label,
        **scalars(result),
        "mean_pct": pct(result["mean_s"], ref["mean_s"]),
        "worst_pct": max(shifts),
        "slow25": sum(v > 25 for v in shifts),
        "faster": sum(v < 0 for v in shifts),
        "over12": sum(t["passes"] > 12 for t in result["tasks"]),
    }


def run(out):
    out.mkdir(exist_ok=False)
    by_group, summary, accuracy, decisions = [], [], [], []
    for cap in (1024, None):
        for slots in (4, 16):
            results = {name: [] for name in (*BASIC, *RANKS, *ORACLES)}
            case = {"output_filter": cap or "none", "slots": slots}
            metrics = Counter()
            for index, plan in enumerate(schedules("tune", 36, cap)):
                reference = replay(plan, slots=slots)
                check = Competition()
                replay(plan, check, slots=slots, oracle=True)
                decisions.append({**case, "batch": index, **check.coexist})
                metrics.update(check.tally)
                for name, sub in results.items():
                    if name == "q-depth":
                        r = reference
                    else:
                        oracle = name in ORACLES
                        policy = (
                            informed(name)
                            if oracle
                            else (ranker(name) if name in RANKS else name)
                        )
                        r = replay(plan, policy, slots=slots, oracle=oracle)
                    row = paired(name, r, reference)
                    by_group.append({**case, "batch": index, **row})
                    sub.append(row)
            for kind, label, name in sorted({key for key, key2 in metrics}):
                key = (kind, label, name)
                n = metrics[key, "n"]
                wins, ties = metrics[key, "wins"], metrics[key, "ties"]
                accuracy.append(
                    {
                        **case,
                        "kind": kind,
                        "label": label,
                        "rank": name,
                        "pairs": n,
                        "ties": ties,
                        "accuracy": (wins + ties / 2) / n,
                    }
                )
            for name, sub in results.items():
                summary.append(
                    {
                        **case,
                        "arm": name,
                        "groups": len(sub),
                        "wins": sum(t["mean_pct"] < 0 for t in sub),
                        **{k: mean(t[k] for t in sub) for k in sub[0] if k != "arm"},
                    }
                )
            print(case, flush=True)
    for filename, data in (
        ("groups", by_group),
        ("summary", summary),
        ("accuracy", accuracy),
        ("opportunities", decisions),
    ):
        save(out / (filename + ".csv"), data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
