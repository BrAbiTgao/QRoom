"""Tiny batch proxy for the fitting KV case, including decode slot occupancy."""

import argparse
import heapq
from pathlib import Path
from statistics import mean

from copilot_replay import save
from report import quantile
from return_lane import ReturnLane
from return_probe import matrix


def trial(plan, limit, spacing, ms_per_token=0.105, burst=1):
    if sum(x + y for s in plan for _, x, y in s) > 8191 * 16:
        raise ValueError("All prefixes must fit")
    events = [(s[0][0], i, 0, 0) for i, s in enumerate(plan)]
    heapq.heapify(events)
    lane = ReturnLane(limit, spacing=spacing, burst=burst)
    running = {}
    prompts, cache, ready = {}, {}, {}
    first = {}
    now = 0
    while events or running or lane.waiting:
        if not running and not lane.waiting:
            now = max(now, events[0][0])
        while events and events[0][0] <= now:
            at, i, t, prior = heapq.heappop(events)
            k = i, t
            prompts[k] = prior + plan[i][t][1]
            cache[k] = max(0, prior - 1) // 16 * 16
            ready[k] = at
            lane.enqueue(k)
        budget = 2048
        emitted = []
        for k, (work, left) in running.items():
            take = min(work, budget) if work else min(budget, 1)
            budget -= take
            if take:
                running[k][0] = max(0, work - take)
                if work <= take:
                    emitted.append(k)
        choose = True
        while len(running) < 4 and budget and lane.waiting:
            k = (
                lane.choose(prompts.get, cache.get)
                if choose
                else next(iter(lane.waiting))
            )
            lane.admit(k)
            choose = False
            i, t = k
            work = prompts[k] - cache[k]
            take = min(work, budget)
            budget -= take
            running[k] = [work - take, plan[i][t][2]]
            if take == work:
                emitted.append(k)
        now += 17 + ms_per_token * (2048 - budget)
        for k in emitted:
            i, t = k
            first.setdefault(k, now - ready[k])
            running[k][1] -= 1
            if not running[k][1]:
                del running[k]
                if t + 1 < len(plan[i]):
                    heapq.heappush(
                        events,
                        (now + plan[i][t + 1][0], i, t + 1, prompts[k] + plan[i][t][2]),
                    )
    if len(first) != sum(map(len, plan)):
        raise ValueError("Skipped a call")
    return {
        "cost": ms_per_token,
        "limit": limit,
        "spacing": spacing,
        "burst": burst,
        "end": now,
        "first_p99": max(v for (i, t), v in first.items() if not t),
        "second": mean(v for (i, t), v in first.items() if t == 1),
        "later": mean(v for (i, t), v in first.items() if t > 1),
        "mean": mean(v for (i, t), v in first.items() if t),
        "p99": quantile([v for (i, t), v in first.items() if t], 99),
        "peak": lane.peak,
        "promoted": lane.promoted,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plan = matrix("pilot")["pilot"][1]
    rows = []
    for scale in (0.09, 0.105, 0.12):
        configs = [
            (0, 0, 1),
            (8, 0, 1),
            (8, 1, 1),
            (8, 2, 1),
            (12, 0, 1),
            (12, 1, 1),
            (16, 0, 1),
            (16, 1, 1),
        ]
        for limit, spacing, burst in configs + [
            (n, 1, b) for n in (12, 16, 24) for b in (2, 3)
        ]:
            r = trial(plan, limit, spacing, scale, burst)
            rows.append(r)
            print(
                scale,
                limit,
                spacing,
                burst,
                *(
                    round(r[k])
                    for k in (
                        "first_p99",
                        "second",
                        "later",
                        "mean",
                        "p99",
                        "end",
                        "peak",
                    )
                ),
            )
    save(args.output, rows)
