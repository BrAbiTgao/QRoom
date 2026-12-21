"""What a hard inversion bound implies when all Agent starts arrive together."""

from collections import defaultdict


def floor_at_last_start(rows, capacity, cap=12):
    """rows use comparable enqueue, admit and observed first-token timestamps.

    No service-time model. Each complete chain has at least one revisit. At
    most K revisits enqueued after the last-issued first call can get ahead
    of that call. Ignore unmaterialized first prompts, tails and all outputs.
    """
    initial = [r for r in rows if not r["call"]]
    last = max(initial, key=lambda r: r["admit"])
    cut = last["admit"]
    earlier = sum(r["call"] > 0 and r["enq"] <= last["enq"] for r in rows)
    ahead = sum(
        r["call"] > 0 and r["admit"] < cut and r["enq"] > last["enq"] for r in rows
    )
    returned = {r["agent"] for r in rows if r["call"] and r["admit"] < cut}
    materialized = {
        r["agent"]: (r["prompt"] - 1) // 16 * 16 for r in initial if r["first"] <= cut
    }
    held = [size for agent, size in materialized.items() if agent not in returned]
    m = max(0, len(materialized) - earlier - cap)
    floor = sum(sorted(materialized.values())[:m])
    if ahead <= cap and (floor > sum(held) or m > len(held)):
        raise ValueError("Broken unserved-prefix bound")
    return {
        "N": len(initial),
        "cap": cap,
        "applicable": ahead <= cap,
        "early_returns": earlier,
        "later_returns_ahead": ahead,
        "unmaterialized": len(initial) - len(materialized),
        "ready_not_returned": len(held),
        "min_eligible_prefixes": m if ahead <= cap else None,
        "min_demand": floor if ahead <= cap else None,
        "min_shortfall": max(0, floor - capacity) if ahead <= cap else None,
        "observed_demand": sum(held),
        "observed_shortfall": max(0, sum(held) - capacity),
    }


def simulated(plan, requests, capacity):
    # Use admission ranks to distinguish multiple same-step admissions.
    groups = defaultdict(list)
    for r in requests:
        groups[r["agent"]].append(r)
    events = []
    for i, group in groups.items():
        end = 0
        for r in sorted(group, key=lambda x: x["call"]):
            k = r["call"]
            start = end + plan[i][k][0]
            admit = start + 1000 * r["initial_queue_s"]
            events.append(
                {
                    "agent": i,
                    "call": k,
                    "prompt": r["prompt"],
                    "enq": r["enqueue_rank"],
                    "admit": (round(admit, 4), r["admit_rank"]),
                    "first": (round(start + 1000 * r["ttft_s"], 4), 0),
                }
            )
            end = start + 1000 * r["duration_s"]
    return floor_at_last_start(events, capacity)


def measured(snap, rows, capacity):
    from p11 import rid

    enq = {rid(k): i for i, (k, *_) in enumerate(snap["enqueue"])}
    admit = {rid(k): ts for k, ts, *_ in snap["admit"]}
    times = [
        {
            "agent": r["agent"],
            "call": r["turn"],
            "prompt": r["prompt"],
            "enq": enq[r["rid"]],
            "admit": admit[r["rid"]],
            "first": r["first_ns"],
        }
        for r in rows
    ]
    return floor_at_last_start(times, capacity)
