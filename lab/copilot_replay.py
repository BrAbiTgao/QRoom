"""Overlapping capacity scan. No model execution, service-time or TTFT claims."""

import argparse
import csv
import random
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from copilot_trace import (
    BLOCK,
    NEVER,
    US,
    events,
    labels,
    pressure,
    read,
    scaled,
    score,
    survival,
    trace,
)
from eviction import RA_WINDOW_MS
from report import quantile

WINDOW = RA_WINDOW_MS * 1000
CAPS = (2047, 2559, 3071, 4095, 5119, 6143, 8191, 10239, 12287, 16383)
ARMS = ("lru", "tlru", "rr", "age-tlru", "ra-tlru", "lri")
COMPARISONS = [(arm, mode) for mode in ("none", "end") for arm in ARMS] + [
    ("lru", "last-use"),
    ("age-survival", "none"),
]


@dataclass(slots=True)
class Idle:
    index: int
    pages: int
    credit: int
    at: int
    effective: int


def ranked(table, calls, item, now, age_only=False):
    features = () if age_only else calls[item.index].features
    return score(table, features, now - item.at)


class PairAudit:
    """Scores on the same LRU candidate set, with future labels used only here."""

    def __init__(self, calls, reuse, table):
        self.calls, self.reuse, self.table = calls, reuse, table
        self.rng = random.Random(731)
        self.count = Counter()

    def observe(self, now, idle):
        if len(idle) < 2:
            return
        i, j = sorted(self.rng.sample(range(len(idle)), 2))
        values = list(idle.values())
        a, b = values[i], values[j]
        ta, tb = self.reuse.get(a.index, NEVER), self.reuse.get(b.index, NEVER)
        self.count["sampled"] += 1
        if ta == tb:
            self.count["ties"] += 1
            return
        for name, age_only in (("lru", None), ("age", True), ("lri", False)):
            older = age_only is None or ranked(
                self.table, self.calls, a, now, age_only
            ) >= ranked(self.table, self.calls, b, now, age_only)
            if older == (ta > tb):
                self.count[name] += 1
                if max(ta, tb) < NEVER:
                    self.count[name + "_live"] += 1
        self.count["pairs"] += 1
        if max(ta, tb) < NEVER:
            self.count["live"] += 1

    def result(self):
        return {
            k: self.count[k]
            for k in (
                "sampled",
                "ties",
                "pairs",
                "lru",
                "age",
                "lri",
                "live",
                "lru_live",
                "age_live",
                "lri_live",
            )
        }


def replay(
    calls,
    timeline,
    capacity,
    arm,
    mode,
    table,
    *,
    observer=None,
    purge=False,
    on_take=None,
    choose=None,
    arrival_clock=None,
):
    terminal, reuse = labels(calls)
    idle = OrderedDict()
    owned = defaultdict(set)
    hits = [0] * len(calls)
    used = effective = last = 0
    counters = Counter()

    def remove(root):
        item = idle.pop(root)
        if mode == "end":
            owned[calls[item.index].sid].remove(root)
        return item.pages

    def pick(now):
        oldest = next(iter(idle.values()))
        if arm in ("lru", "rr"):
            return oldest, 0
        if arm in ("lri", "age-survival"):
            choice = max(
                idle.values(),
                key=lambda x: ranked(table, calls, x, now, arm == "age-survival"),
            )
            return choice, 0
        if arm == "age-tlru" and now - oldest.at >= WINDOW:
            return oldest, 1
        if arm in ("age-tlru", "tlru"):
            return next((x for x in idle.values() if x.credit), oldest), 0
        if arm != "ra-tlru":
            raise ValueError(arm)
        if effective - oldest.effective >= WINDOW:
            return oldest, 1
        best, tier = oldest, 5
        for candidate in idle.values():
            idx = candidate.index
            priority = 2 + 2 * int(calls[idx].root != idx) + int(not candidate.credit)
            if priority < tier:
                best, tier = candidate, priority
                if tier == 2:
                    break
        return best, tier

    def allocate(pages, now):
        nonlocal used
        used += pages
        if used > capacity and observer:
            observer.observe(now, idle)
        while used > capacity:
            if not idle:
                raise ValueError("In-flight demand exceeds capacity")
            if choose is not None:
                item, tier, limit = choose(now, idle)
                if limit <= 0:
                    raise ValueError("No progress in victim selection")
            else:
                item, tier = pick(now)
                limit = item.pages
            root = calls[item.index].root
            take = min(used - capacity, item.pages, limit)
            if (arm == "rr" and tier != 1) or (
                arm in ("tlru", "age-tlru", "ra-tlru") and tier != 1 and item.credit
            ):
                take = min(take, item.credit)
                item.credit -= take
            if on_take is not None:
                on_take(now, item, take, idle)
            item.pages -= take
            used -= take
            counters["victims"] += take
            counters[f"tier{tier}"] += take
            # Offline attribution, never read by pick().
            if item.index in reuse:
                counters["useful"] += take
            elif item.index in terminal:
                counters["terminal"] += take
            else:
                counters["broken"] += take
            if not item.pages:
                remove(root)
            elif arm == "rr" and not item.credit:
                idle.move_to_end(root)
                item.credit = 64

    for now, arrival, i in timeline:
        c = calls[i]
        if arrival_clock is not None:
            effective = arrival_clock()
        if arrival:
            if arrival_clock is None and 0 <= now - last < WINDOW:
                effective += now - last
            last = now
            # Sensitivity only: the incompatible request must actually arrive.
            if purge and c.k and not c.prior:
                previous = calls[i - 1].root
                if previous in idle:
                    used -= remove(previous)
            if c.root in idle:
                hits[i] = remove(c.root)
                if hits[i] > c.prior:
                    raise ValueError("Invalid reusable length")
            allocate(c.prompt_pages - hits[i], now)
        else:
            allocate(c.demand - c.prompt_pages, now)
            used -= c.demand
            if mode == "end" and i in terminal:
                for root in tuple(owned.pop(c.sid, ())):
                    used -= idle.pop(root).pages
            elif mode != "last-use" or i in reuse:
                used += c.full
                idle[c.root] = Idle(
                    i, c.full, 64 if arm == "rr" else min(c.full, 119), now, effective
                )
                if mode == "end":
                    owned[c.sid].add(c.root)
        if not 0 <= used <= capacity:
            raise ValueError("Invalid occupancy")
    if used != sum(x.pages for x in idle.values()) or (mode != "none" and used):
        raise ValueError("Invalid final state")
    if counters["useful"] != sum(
        c.prior - hit for c, hit in zip(calls, hits, strict=True)
    ):
        raise ValueError("Physical loss ledger does not match the next lookup")
    return hits, counters


def metrics(calls, hits, counters):
    losses = []
    second = []
    missing = []
    total = over = miss = 0
    for c, h in zip(calls, hits, strict=True):
        if c.k:
            missing.append(c.prompt - BLOCK * h)
            total += int(missing[-1] > 2048)
        if not c.prior:
            continue
        loss = (c.prior - h) * BLOCK
        losses.append(loss)
        over += int(c.prompt - BLOCK * h > 2048)
        miss += int(h == 0)
        if c.k == 1:
            second.append(loss)
    return {
        "returns": len(missing),
        "all_over": total,
        "all_uncached": sum(missing) / len(missing),
        "eligible": len(losses),
        "mean": sum(losses) / len(losses),
        **{f"p{pct}": quantile(losses, pct) for pct in (90, 95, 99)},
        "over": over,
        "miss": miss,
        "miss_pct": 100 * miss / len(losses),
        "second": len(second),
        "second_mean": sum(second) / len(second) if second else None,
        **{
            k: counters[k]
            for k in (
                "victims",
                "useful",
                "terminal",
                "broken",
                "tier1",
                "tier2",
                "tier3",
                "tier4",
                "tier5",
            )
        },
    }


@cache
def test_groups(folder):
    data = read(folder / "test.csv")
    eligible = [
        s
        for s in data.values()
        if all(scaled(q, y)[1] <= 32768 for _, _, q, y, _, _ in s)
    ]
    if len(eligible) < 2000:
        raise ValueError("Insufficient sessions")
    return {"A": eligible[:1000], "B": eligible[1000:2000]}


@cache
def fit(folder, stamp):
    data = read(folder / "train.csv")
    calls, _ = trace(data, len(data), stamp=stamp)
    return survival(calls)


def evaluate(job):
    folder, group, n, stamp, prefix, purge, live_only = job
    table = fit(folder, stamp)
    calls, diag = trace(test_groups(folder)[group], n, stamp=stamp, prefix=prefix)
    timeline = events(calls)
    peak, parallel, intervals = pressure(calls, timeline)
    _, reuse = labels(calls)
    active_time = sum(v for (live, _, _), v in intervals.items() if live)
    result = defaultdict(list)
    comparisons = [(arm, "last-use") for arm in ARMS] if live_only else COMPARISONS
    full_grid = prefix == "full" and not (purge or live_only)
    for cap in CAPS if full_grid else (6143, 8191, 12287):
        meta = {
            "group": group,
            "sessions": n,
            "stamp": stamp,
            "prefix": prefix,
            "capacity": cap,
        }
        if purge:
            meta["purge"] = "on-change"
        contest = sum(
            v
            for (live, waiting, _), v in intervals.items()
            if live and live + waiting > cap
        )
        status = "ok" if peak <= cap and parallel <= 16 else "infeasible"
        item = {
            **meta,
            "status": status,
            "calls": len(calls),
            "max_inflight": parallel,
            "max_single": max(c.demand for c in calls),
            "peak_reserved": peak,
            "peak_useful": max(live + waiting for live, waiting, _ in intervals),
            "active_s": active_time / US,
            "contest_pct": 100 * contest / active_time,
            **diag,
        }
        if status == "ok":
            audit = None if live_only else PairAudit(calls, reuse, table)
            for arm, mode in comparisons:
                hits, counts = replay(
                    calls,
                    timeline,
                    cap,
                    arm,
                    mode,
                    table,
                    observer=audit if (arm, mode) == ("lru", "none") else None,
                    purge=purge,
                )
                row = metrics(calls, hits, counts)
                if (arm, mode) == ("lru", "none"):
                    item["lru_miss_pct"] = row["miss_pct"]
                    item["degraded"] = int(row["miss_pct"] >= 5)
                result["results"].append({**meta, "policy": arm, "signal": mode, **row})
            if audit:
                result["ranking"].append({**meta, **audit.result()})
        result["pressure"].append(item)
    print(group, n, stamp, prefix, len(result["results"]), flush=True)
    return result


def save(path, rows):
    with path.open("x", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        out = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    diagnostic = p.add_mutually_exclusive_group()
    diagnostic.add_argument("--purge-on-change", action="store_true")
    diagnostic.add_argument(
        "--live-only",
        action="store_true",
        help="Give every policy the same last-use oracle; diagnostics only",
    )
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    jobs = [
        (a.folder, g, n, stamp, prefix, a.purge_on_change, a.live_only)
        for n in (1000, 500, 250, 125)
        if n == 1000 or not (a.purge_on_change or a.live_only)
        for prefix in ("full", "prompt")
        if prefix == "full" or n == 1000
        for stamp in ("start", "end")
        for g in ("A", "B")
    ]
    tables = defaultdict(list)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(evaluate, jobs):
            for key, rows in result.items():
                tables[key].extend(rows)
    for name, rows in tables.items():
        save(a.output / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
