"""P12 post hoc: freeze measured arrival and admission times, not latencies."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

from analyze import rid
from copilot_replay import save
from copilot_trace import Call, events, pressure
from waiting_gpu import ARMS, measurements
from waiting_lab import simulate


def timeline_for(probe, rows):
    enqueue = {rid(name): at // 1000 for name, at, *_ in probe["enqueue"]}
    admit = {rid(name): at // 1000 for name, at, *_ in probe["admit"]}
    ready, calls = [], []
    roots = {}
    for r in sorted(rows, key=lambda r: (r["agent"], r["turn"])):
        key = r["rid"]
        root = roots.setdefault(r["agent"], len(calls))
        x = r["prompt"]
        kv = x + r["output"] - 1
        prior = max(0, r["previous"] - 1) // 16
        ready.append((enqueue[key], len(calls)))
        calls.append(
            Call(
                root,
                r["turn"],
                root,
                admit[key],
                r["end_ns"] // 1000,
                x,
                kv,
                kv // 16,
                prior,
                (),
            )
        )
    return calls, sorted(ready)


def enforce_slots(calls, slots):
    # We only know when the client finished. A new admission implies that
    # at least one of the previous requests has already released its KV.
    calls = calls.copy()
    active = set()
    for i in sorted(range(len(calls)), key=lambda i: calls[i].start):
        now = calls[i].start
        active = {j for j in active if calls[j].end > now}
        if len(active) == slots:
            j = min(active, key=lambda j: calls[j].end)
            active.remove(j)
            calls[j] = replace(calls[j], end=now)
        active.add(i)
    return calls


def observed(result, rows):
    families = {r["rid"]: r["agent"] for r in rows}
    last = {}
    gaps = []
    for i, (name, *_) in enumerate(result["admit"]):
        agent = families[rid(name)]
        if agent in last:
            gaps.append(i - last[agent])
        last[agent] = i
    ret = [r for r in rows if r["turn"]]
    slow = sorted(ret, key=lambda r: r["first_ns"] - r["start_ns"])[-2:]
    return {
        "returns": len(ret),
        "exact_cycle": gaps.count(len(last)),
        "zero_hits": sum(not r["api_hit"] for r in ret),
        "before_enqueue": sum(r["lost"] - r["queued_loss"] for r in ret),
        "while_queued": sum(r["queued_loss"] for r in ret),
        "mean": mean(r["lost"] for r in ret),
        "slowest_turns": "/".join(str(r["turn"] + 1) for r in slow),
    }


def audit(runs):
    for run in runs:
        for case, source, config, result, rows in measurements(run):
            original, ready = timeline_for(result, rows)
            live = observed(result, rows)
            corrected = enforce_slots(original, int(config["APC_MAX_SEQS"]))
            for estimate, calls in [("client", original), ("slots", corrected)]:
                timeline = events(calls)
                peak, active, _ = pressure(calls, timeline)
                cap = int(config["KV_BLOCKS"])
                if peak > cap:
                    raise ValueError("Infeasible service trace")
                for policy in ARMS:
                    hits, counts, q = simulate(
                        calls, timeline, ready, cap, policy, "none"
                    )
                    yield {
                        "case": case,
                        "source": source,
                        **live,
                        "estimate": estimate,
                        "active": active,
                        "arm": policy,
                        "replay_mean": counts["useful"] * 16 / live["returns"],
                        "replay_queued": 16 * q,
                        "replay_affected": sum(
                            c.prior > h for c, h in zip(calls, hits, strict=True)
                        ),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    args = p.parse_args()
    save(args.output, list(audit(args.runs)))
