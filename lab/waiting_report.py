"""P12 paired CPU summaries. Never pool requests from overlapping cells."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

from copilot_replay import save
from waiting_lab import ARMS, CAPS, SLOTS

INITIAL = (8, 16, 24, 32, 48, 64)
CANDIDATE = "q-auto-base-rr"


def tables(path):
    with path.open() as f:
        cells = defaultdict(dict)
        seen = defaultdict(set)
        for r in csv.DictReader(f):
            key = r["split"], int(r["slots"]), int(r["cap"])
            if r["region"] == "infeasible":
                if seen[key] or int(r["peak"]) <= int(r["cap"]):
                    raise ValueError("Feasible cell excluded")
                seen[key].add("infeasible")
                continue
            seen[key].add(r["signal"])
            cell = cells[(*key, r["signal"])]
            if r["arm"] in cell:
                raise ValueError("Duplicate measurement")
            cell[r["arm"]] = r
    stress = path.stem.endswith(("-long", "-wide"))
    expected = {"none"} if stress else {"none", "end"}
    for s in ("A", "B"):
        for n in (12, 16, 20, 24) if stress else SLOTS:
            for c in (8191, 10239) if stress else CAPS:
                if seen[s, n, c] not in ({"infeasible"}, expected):
                    raise ValueError("Incomplete grid")
    for cell in cells.values():
        if set(cell) != set(ARMS) or len({r["region"] for r in cell.values()}) != 1:
            raise ValueError("Incomplete arms or asymmetric filtering")
        lru = cell["lru"]
        inside = float(lru["contest_s"]) > 0 and 5 <= float(lru["miss_pct"]) <= 60
        if lru["region"] != ("inside" if inside else "outside"):
            raise ValueError("Region changed")
        for r in cell.values():
            if not 0 <= int(r["queued_pages"]) <= int(r["useful"]):
                raise ValueError("Queue attribution drift")
            if (
                abs(float(r["mean"]) * int(r["eligible"]) - 16 * int(r["useful"]))
                > 0.01
            ):
                raise ValueError("Loss ledger drift")
    return cells


def summary(path):
    cells = tables(path)
    for split in ("A", "B"):
        for signal in ("none", "end"):
            pairs = [
                (n, v)
                for (g, n, c, m), v in cells.items()
                if g == split and signal == m
            ]
            for group in ("original", "inside", "outside", "all"):
                values = [
                    v
                    for n, v in pairs
                    if group == "all"
                    or (
                        v["lru"]["region"] == "inside" and n in INITIAL
                        if group == "original"
                        else v["lru"]["region"] == group
                    )
                ]
                if not values:
                    continue
                for a, b in [
                    ("rr", "lru"),
                    ("q-lru", "lru"),
                    *((CANDIDATE, b) for b in ARMS if b != CANDIDATE),
                ]:
                    row = {
                        "suite": path.stem,
                        "split": split,
                        "signal": signal,
                        "group": group,
                        "arm": a,
                        "base": b,
                        "n": len(values),
                    }
                    for col in ("mean", "unc99", "all99", "p99", "second", "affected"):
                        costs = [(float(v[a][col]), float(v[b][col])) for v in values]
                        change = [100 * (x / y - 1) for x, y in costs if y]
                        row[col + "_pct"] = median(change) if change else None
                        row[col + "_delta"] = median(x - y for x, y in costs)
                        row[col + "_zero"] = len(values) - len(change)
                        row[col + "_worse"] = sum(x > y for x, y in costs)
                    row["pass"] = sum(
                        float(v[b]["mean"]) > 0
                        and float(v[a]["mean"]) <= 0.90 * float(v[b]["mean"])
                        and float(v[a]["unc99"]) <= 1.05 * float(v[b]["unc99"])
                        for v in values
                    )
                    yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    rows = [
        r
        for name in ("swe", "mixed", "wide", "long")
        for r in summary(args.folder / f"p12-{name}.csv")
    ]
    save(args.folder / "p12-summary.csv", rows)
