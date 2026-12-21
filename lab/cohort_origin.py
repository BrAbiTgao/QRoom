"""Partition request inversions by the first arrival of the other Agent."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from copilot_replay import save


def decompose(rows):
    first = {r["agent"]: r["enqueue_rank"] for r in rows if r["call"] == 0}
    later = Counter()
    earlier = Counter()
    sources = defaultdict(set)
    rounds = Counter()
    for r in rows:
        s = r["agent"]
        count = 0
        newer = False
        for q in rows:
            if (
                q["enqueue_rank"] <= r["enqueue_rank"]
                or q["admit_rank"] >= r["admit_rank"]
            ):
                continue
            t = q["agent"]
            if s == t:
                raise ValueError("Concurrent calls in a serial chain")
            if first[t] > first[s]:
                later[s] += 1
                sources[s].add(t)
                newer = True
            else:
                earlier[s] += 1
            count += 1
        if count != r["passed_by"]:
            raise ValueError("Inversion attribution mismatch")
        rounds[s] += int(newer)
    return {
        "earlier_pairs": sum(earlier.values()),
        "later_pairs": sum(later.values()),
        "later_affected": len(later),
        "later_repeat": sum(r >= 2 for r in rounds.values()),
        "peak_later": max(later.values(), default=0),
        "peak_unique_later": max(map(len, sources.values()), default=0),
        "later_gt12": sum(v > 12 for v in later.values()),
        "all_gt12": sum(earlier[k] + later[k] > 12 for k in first),
    }


def report(folder):
    groups = defaultdict(list)
    with (folder / "requests.csv").open() as f:
        for r in csv.DictReader(f):
            fields = {
                k: int(r[k])
                for k in ("call", "enqueue_rank", "admit_rank", "passed_by")
            }
            groups[r["run"], r["case"], r["arm"]].append({"agent": r["sid"], **fields})
    with (folder / "summary.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["run"], r["case"], r["arm"]
            split = decompose(groups.pop(key))
            if split["all_gt12"] != int(r["over12"]):
                raise ValueError("Agent-level bypass count mismatch")
            yield {
                "run": key[0],
                "case": key[1],
                "arm": key[2],
                "agents": r["sessions"],
                **split,
            }
    if groups:
        raise ValueError("Unmatched sessions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("reports", type=Path, nargs="+")
    a = p.parse_args()
    save(a.output, [r for folder in a.reports for r in report(folder)])
