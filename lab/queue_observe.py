"""P13: attribute slow service returns and lost tokens separately, without a GPU."""

import argparse
from pathlib import Path
from statistics import mean

from copilot_replay import save
from p11 import rid
from waiting_gpu import measurements


def profiles(case, arm, probe, rows):
    ret = [r for r in rows if r["turn"]]
    arrival = {rid(name): t for name, t, *_ in probe["enqueue"]}
    admission = {rid(name): t for name, t, *_ in probe["admit"]}
    # Only count cold requests still waiting, not ones already executing.
    cold = {r["rid"]: r["prompt"] for r in rows if not r["turn"]}
    ahead = {}
    for r in ret:
        key = r["rid"]
        ahead[key] = [
            n
            for k, n in cold.items()
            if arrival[k] <= arrival[key] < admission[k] <= admission[key]
        ]

    def latency(r):
        return r["first_ns"] - r["start_ns"]

    slow = sorted(ret, key=latency, reverse=True)[:10]
    costly = sorted(ret, key=lambda r: r["lost"], reverse=True)[:10]
    expensive = {r["rid"] for r in costly if r["lost"]}
    for name, part in [
        ("all", ret),
        ("second", [r for r in ret if r["turn"] == 1]),
        ("later", [r for r in ret if r["turn"] > 1]),
        ("short", [r for r in ret if r["planned_ms"] < 600]),
        ("long", [r for r in ret if r["planned_ms"] >= 600]),
        ("slow10", slow),
        ("costly10", costly if expensive else []),
    ]:
        if not part:
            continue
        total = sum(latency(r) for r in part)
        queue = sum(r["queue_ns"] for r in part)
        lost = sum(r["lost"] for r in part)
        waiting = sum(r["queued_loss"] for r in part)
        if not 0 <= waiting <= lost or not 0 <= queue <= total:
            raise ValueError("Invalid service decomposition")
        yield {
            "case": case,
            "arm": arm,
            "group": name,
            "n": len(part),
            "second": sum(r["turn"] == 1 for r in part),
            "in_costly10": sum(r["rid"] in expensive for r in part),
            "affected": sum(r["lost"] > 0 for r in part),
            "with_cold_ahead": sum(bool(ahead[r["rid"]]) for r in part),
            "mean_cold_ahead": mean(len(ahead[r["rid"]]) for r in part),
            "mean_cold_tokens_ahead": mean(sum(ahead[r["rid"]]) for r in part),
            "lost": lost,
            "before": lost - waiting,
            "during": waiting,
            "mean": lost / len(part),
            "queue_pct": 100 * queue / total,
            "queue_ms": queue / len(part) / 1e6,
            "other_ms": (total - queue) / len(part) / 1e6,
            "ttft_ms": mean(map(latency, part)) / 1e6,
        }


def observations(folder):
    for name in ("p12-pilot", "p12-confirm"):
        for case, arm, _, probe, rows in measurements(folder / name):
            yield from profiles(case, arm, probe, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, list(observations(Path(__file__).parent / "runs")))
