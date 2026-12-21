"""Join local SSE, V1 admission and physical block reuse by request ID."""

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def events(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def rid(name):
    match = re.search(r"apc-[A-Za-z0-9]+-a\d+-t\d+", name or "")
    if not match:
        raise ValueError(f"Untracked allocation: {name}")
    return match.group()


def join(run):
    clients = {}
    for path in sorted(run.glob("*.jsonl")):
        if path.name == "engine.jsonl":
            continue
        for row in events(path):
            if row["rid"] in clients:
                raise ValueError("Duplicate request")
            clients[row["rid"]] = row
    enqueued = {}
    admissions = {}
    losses = Counter()
    allocations = defaultdict(list)
    preempted = set()
    stream = events(run / "engine.jsonl")
    pool = next(stream)
    block = pool["block"]
    for ev in stream:
        if ev.get("fallback"):
            raise ValueError(f"Policy disabled: {ev}")
        key = rid(ev["rid"])
        client = clients[key]
        if ev["event"] == "enqueue":
            enqueued[key] = ev["ns"]
        elif ev["event"] == "pop":
            # Different turns can have allocated different pieces of one chain.
            victims = Counter()
            for owner, n in ev["victims"].items():
                victims[clients[rid(owner)]["agent"]] += n
            count = sum(victims.values())
            assert 0 <= count <= ev["blocks"]
            allocations[key].append(
                (ev["blocks"], count, max(victims.values(), default=0))
            )
            for agent, n in victims.items():
                losses[agent] += n * block
        elif ev["event"] == "admit":
            if ev["preemptions"] or key in admissions:
                preempted.add(key)
                continue
            assert client["prompt"] == ev["prompt"]
            assert client["api_hit"] in (None, ev["hit"])
            queue = ev["ns"] - enqueued[key]
            assert 0 <= queue <= client["first_ns"] - client["start_ns"]
            admissions[key] = ev["hit"], queue, losses.pop(client["agent"], 0)
        else:
            raise ValueError(ev)
    if not clients or set(clients) != set(admissions) or set(enqueued) != set(clients):
        raise ValueError("Unmatched client and engine records")
    rows = []
    last = {}
    for key, client in sorted(clients.items(), key=lambda item: item[1]["start_ns"]):
        prior = last.get(client["agent"])
        if prior is not None:
            assert prior["end_ns"] <= client["start_ns"]
            assert prior["turn"] + 1 == client["turn"]
            assert prior["prompt"] + prior["output"] == client["previous"]
        else:
            assert client["turn"] == client["previous"] == 0
        last[client["agent"]] = client
        hit, queue, evicted = admissions[key]
        previous = max(0, client["previous"] - 1) // block * block
        assert 0 <= hit <= previous and hit % block == 0
        calls = allocations[key]
        ttft = client["first_ns"] - client["start_ns"]
        rows.append(
            {
                "case": client["case"],
                "rid": key,
                "turn": client["turn"],
                "prompt": client["prompt"],
                "hit": hit,
                "previous": previous,
                "lost": previous - hit,
                "fresh": client["prompt"] - previous,
                "evicted": evicted,
                "ttft_ms": round(ttft / 1e6, 3),
                "queue_ms": round(queue / 1e6, 3),
                "preempted": int(key in preempted),
                "allocated": sum(n for n, _, _ in calls),
                "overwritten": sum(n for _, n, _ in calls),
                "evict_calls": sum(n > 0 for _, n, _ in calls),
                "small_calls": sum(0 < n * block <= 1024 for _, n, _ in calls),
                "largest_owner_sum": sum(top for _, _, top in calls),
            }
        )
    return pool, rows


def summarize(rows):
    for case in dict.fromkeys(r["case"] for r in rows):
        returns = [r for r in rows if r["case"] == case and r["turn"]]
        if not returns:
            continue
        groups = {
            "all": returns,
            "warm": [r for r in returns if r["lost"] == 0],
            "partial": [r for r in returns if 0 < r["hit"] < r["previous"]],
            "cold": [r for r in returns if r["hit"] == 0],
        }
        for group, samples in groups.items():
            if not samples:
                continue
            latencies = sorted(r["ttft_ms"] for r in samples)
            print(
                case,
                group,
                len(samples),
                "TTFT p50/p95 ms",
                round(median(latencies), 2),
                latencies[math.ceil(0.95 * len(samples)) - 1],
                "queue p50 ms",
                round(median(r["queue_ms"] for r in samples), 3),
            )
        print(
            "  <=1K calls",
            sum(r["small_calls"] for r in returns),
            "/",
            sum(r["evict_calls"] for r in returns),
            "top owner blocks",
            sum(r["largest_owner_sum"] for r in returns),
            "/",
            sum(r["overwritten"] for r in returns),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    pool, rows = join(args.run)
    print(pool, "requests", len(rows))
    summarize(rows)
    mismatches = [r for r in rows if r["lost"] != r["evicted"]]
    print("preempted", sum(r["preempted"] for r in rows), "mismatches", len(mismatches))
    if args.output:
        with args.output.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if mismatches:
        raise ValueError(f"Eviction accounting mismatch: {mismatches[:2]}")


if __name__ == "__main__":
    main()
