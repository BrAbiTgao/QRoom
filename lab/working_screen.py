"""P16 diagnostic replay: full sessions, four decode slots, approximate Q-LRU."""

import argparse
import heapq
from collections import OrderedDict
from pathlib import Path
from statistics import mean

from copilot_replay import save
from jct_probe import workload
from return_lane import ReturnLane
from working_lane import bounded, rank

CAPACITY = 8191 * 16
BUDGET = 2048


def replay(
    plan,
    rank,
    latency=18,
    prefill=0.14,
    *,
    limit=12,
    spacing=0,
    grace=0,
    trace=None,
    agent_mode=None,
    physical_capacity=CAPACITY,
):
    """Only the replay engine sees output lengths, gaps and chain ends."""
    queue = ReturnLane(limit, spacing=spacing, burst=2)
    events = [(s[0][0], i, 0, 0) for i, s in enumerate(plan)]
    heapq.heapify(events)
    idle, running = OrderedDict(), {}
    lengths, hits, enqueued = {}, {}, {}
    end, wait, ttft, lost = {}, {}, {}, []
    order = []
    now = 0
    if agent_mode is not None:
        from agent_lane import AgentLane

        queue = AgentLane(CAPACITY, agent_mode, lambda: round(now * 1e6))
        if agent_mode == "q-cap":
            queue.limit = limit
    last_release = -1e9
    while running or events or queue.waiting:
        if not running and not queue.waiting:
            now = max(now, events[0][0])
        while events and events[0][0] <= now:
            arrival, i, t, previous = heapq.heappop(events)
            k = i, t
            lengths[k] = previous + plan[i][t][1]
            enqueued[k] = arrival
            if agent_mode is None:
                queue.enqueue(k)
            else:
                queue.enqueue(k, i, round(arrival * 1e6))
        free = BUDGET
        emitted = []
        for k, (work, left) in running.items():
            take = min(work or 1, free)
            if take:
                free -= take
                running[k][0] = max(0, work - take)
                if work <= take:
                    emitted.append(k)
        first = True
        while len(running) < 4 and free and queue.waiting:
            keys = list(queue.waiting)
            if first:
                active = sum(lengths[k] for k in running)
                hits = {k: idle.get(k[0], 0) for k in keys}
                if agent_mode is not None:
                    k = queue.select(lengths.get, hits.get, active)
                elif rank == "pace":
                    k = queue.choose(lengths.get, hits.get)
                else:
                    candidates = []
                    for key in keys:
                        candidates.append(
                            (
                                lengths[key],
                                hits[key],
                                now - enqueued[key],
                                queue.waiting[key],
                            )
                        )
                        if queue.waiting[key] >= limit:
                            break
                    choice = rank(
                        candidates,
                        (active + sum(lengths[key] for key in keys)) / CAPACITY,
                    )
                    k = keys[choice]
                first = False
            else:
                k = keys[0]
            i, t = k
            if (
                running
                and now - last_release < grace
                and not idle.get(i)
                and queue.waiting[keys[0]] < limit
                and now - enqueued[keys[0]] < 32000
            ):
                break
            if trace is not None:
                trace.append(
                    {
                        "agent": i,
                        "call": t,
                        "passed_by": queue.waiting[k],
                        "queue_s": (now - enqueued[k]) / 1000,
                    }
                )
            queue.admit(k)
            order.append(k)
            wait[k] = now - enqueued[k]
            cached = idle.pop(i, 0)
            if t:
                previous = lengths[k] - plan[i][t][1]
                lost.append((previous - 1) // 16 * 16 - cached)
            work = lengths[k] - cached
            take = min(free, work)
            free -= take
            running[k] = [work - take, plan[i][t][2]]
            if take == work:
                emitted.append(k)
        # Account for materialized input and decode blocks, not future output.
        active = sum(
            (lengths[k] - work + plan[k[0]][k[1]][2] - left + 15) // 16 * 16
            for k, (work, left) in running.items()
        )
        # A diagnostic can add physical pages without changing the pressure
        # threshold used by any admission policy.
        need = active + sum(idle.values()) - physical_capacity
        if need > 0:
            pending = {k[0] for k in queue.waiting}
            for agent in sorted(idle, key=lambda i: i in pending):
                take = min(need, idle[agent])
                idle[agent] -= take
                need -= take
                if not idle[agent]:
                    idle.pop(agent)
                if need <= 0:
                    break
            if need > 0:
                raise ValueError("Replay requires preemption")
        now += latency + prefill * (BUDGET - free)
        for k in emitted:
            i, t = k
            ttft.setdefault(k, now - enqueued[k])
            running[k][1] -= 1
            if not running[k][1]:
                del running[k]
                last_release = now
                prior = lengths[k] + plan[i][t][2]
                idle[i] = (prior - 1) // 16 * 16
                if t + 1 == len(plan[i]):
                    end[i] = now - plan[i][0][0]
                else:
                    heapq.heappush(events, (now + plan[i][t + 1][0], i, t + 1, prior))
    if len(end) != len(plan) or len(wait) != sum(map(len, plan)):
        raise ValueError("Incomplete trace")
    if trace is not None:
        for item in trace:
            item["jct_s"] = end[item["agent"]] / 1000
    cold = [v for (_, t), v in ttft.items() if not t]
    return {
        "mean_s": mean(end.values()) / 1000,
        "max_s": max(end.values()) / 1000,
        "cold_s": mean(cold) / 1000,
        "cold_max_s": max(cold) / 1000,
        "wait_max_s": max(wait.values()) / 1000,
        "warm_wait_max_s": max(v for (_, t), v in wait.items() if t) / 1000,
        "lost": mean(lost),
        "peak": queue.peak,
        "order": order,
    }


def run(plan, name, rank, latency):
    result = replay(
        plan,
        rank,
        latency,
        limit=1000 if name == "depth" else 12,
        spacing=int(name == "pace"),
        grace=500 if name == "grace" else 0,
    )
    result.pop("order")
    return {"policy": name, "step_ms": latency, **result}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = []
    for g in "AB":
        plan, _, _ = workload(g)
        for sl in (16, 18, 20):
            for label, fn in [
                ("depth", bounded),
                ("bounded", bounded),
                ("pace", "pace"),
                ("set", rank),
                ("no-pressure", lambda c, p: rank(c, 0)),
                ("grace", rank),
            ]:
                rows.append({"group": g, **run(plan, label, fn, sl)})
    save(a.out, rows)
