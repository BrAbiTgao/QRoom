"""P14 cheap admission screen: serial work proxy on fitting, private chains."""

import argparse
import heapq
from pathlib import Path
from statistics import mean

from copilot_replay import save
from report import quantile
from return_lane import ReturnLane
from return_probe import matrix


def screen(plan, limit, overhead):
    if sum(x + y for steps in plan for _, x, y in steps) > 8191 * 16:
        raise ValueError("Full-hit approximation requires fitting histories")
    due = [(steps[0][0], i, 0, 0) for i, steps in enumerate(plan)]
    heapq.heapify(due)
    lane = ReturnLane(limit)
    prompts, cache, ready = {}, {}, {}
    now = 0
    results = []
    while due or lane.waiting:
        if not lane.waiting:
            now = max(now, due[0][0])
        while due and due[0][0] <= now:
            at, i, t, previous = heapq.heappop(due)
            key = i, t
            ready[key] = at
            prompts[key] = previous + plan[i][t][1]
            cache[key] = max(0, previous - 1) // 16 * 16
            lane.enqueue(key)
        key = lane.choose(prompts.get, cache.get)
        lane.admit(key)
        i, t = key
        results.append((t, now - ready[key]))
        # Approximate aggregate prefill throughput, not a vLLM latency model.
        now += (prompts[key] - cache[key]) / 8.4 + overhead
        if t + 1 < len(plan[i]):
            heapq.heappush(
                due, (now + plan[i][t + 1][0], i, t + 1, prompts[key] + plan[i][t][2])
            )
    cold = [w for t, w in results if not t]
    warm = [w for t, w in results if t]
    return {
        "limit": limit,
        "overhead": overhead,
        "promoted": lane.promoted,
        "peak": lane.peak,
        "second": mean(w for t, w in results if t == 1),
        "return_mean": mean(warm),
        "return_p99": quantile(warm, 99),
        "first_mean": mean(cold),
        "first_p99": quantile(cold, 99),
        "end": now,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = []
    for name, (_, plan, _, _) in matrix("arrival").items():
        for overhead in (30, 60, 120):
            for limit in (0, 4, 8, 12, 16, 1000):
                row = {"case": name, **screen(plan, limit, overhead)}
                rows.append(row)
                print(
                    name,
                    limit,
                    overhead,
                    *(
                        round(row[k])
                        for k in (
                            "return_mean",
                            "return_p99",
                            "first_mean",
                            "first_p99",
                            "peak",
                            "end",
                        )
                    ),
                )
    save(args.output, rows)
