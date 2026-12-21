"""P11d: compare session and input-prefix return targets on the same held-out events."""

import argparse
import csv
import gzip
import math
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import groupby
from pathlib import Path

from copilot_replay import save
from copilot_trace import BLOCK, NEVER, events, feature_bucket, score
from prefix_prepare import FIELDS, HOUR, WEEKS
from report import quantile

TARGETS = ("session", "any", "full")
CUTOFF = 7 * 24 * HOUR - HOUR


@dataclass(slots=True)
class Entry:
    sid: int
    k: int
    start: int
    end: int
    pages: int
    shared: int
    past: int
    future: int
    within: int
    session_ms: int
    any_ms: int
    full_ms: int
    same: int
    provider: int
    proxy: int
    features: tuple = ()


def load(path):
    with gzip.open(path, "rt") as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != FIELDS:
            raise ValueError("Unexpected event schema")
        rows = []
        for fields in reader:
            c = Entry(*map(int, fields))
            if c.k:
                prev = rows[-1]
                if (prev.sid, prev.k + 1) != (c.sid, c.k) or prev.end > c.start:
                    raise ValueError("Overlapping or missing step")
                gap = (c.start - prev.end) * 1000
            else:
                gap = acc = 0
            acc += gap
            c.features = feature_bucket(c.k, gap, acc)
            if (
                not 0 <= c.shared <= c.past <= c.pages
                or not 0 <= c.within <= c.future <= c.pages
            ):
                raise ValueError("Invalid prefix lengths")
            rows.append(c)
    return rows


def evidence(group, rows):
    pairs = [(rows[i - 1], r) for i, r in enumerate(rows) if r.k and rows[i - 1].pages]
    for cohort in ("all", "second"):
        sample = [(p, c) for p, c in pairs if cohort == "all" or c.k == 1]
        for name, keep in (
            ("all", lambda p, c: True),
            ("proxy-keep", lambda p, c: c.proxy == 1),
            ("proxy-drop", lambda p, c: c.proxy == 0),
            ("proxy-missing", lambda p, c: c.proxy < 0),
            ("input-fits", lambda p, c: c.same and c.pages >= p.pages),
            ("input-shorter", lambda p, c: c.same and c.pages < p.pages),
            ("model-change", lambda p, c: not c.same),
            ("provider-change", lambda p, c: c.same and not c.provider),
        ):
            data = [(p, c) for p, c in sample if keep(p, c)]
            yield {
                "group": group,
                "cohort": cohort,
                "case": name,
                "pairs": len(data),
                "whole": sum(c.shared == p.pages for p, c in data),
                "partial": sum(0 < c.shared < p.pages for p, c in data),
                "zero": sum(not c.shared for p, c in data),
                "pages": sum(p.pages for p, c in data),
                "shared": sum(c.shared for _, c in data),
                "same_provider_shared": sum(c.shared for _, c in data if c.provider),
                "revived": sum(p.future > c.shared for p, c in data),
                "revived_pages": sum(p.future - c.shared for p, c in data),
                "older_better": sum(c.past > c.shared for p, c in data),
                "older_extra": sum(c.past - c.shared for p, c in data),
            }


def fit(training):
    hist = {name: defaultdict(list) for name in TARGETS}
    for rows in training:
        for c in rows:
            if not c.pages or c.end > CUTOFF:
                continue
            for name in TARGETS:
                dt = getattr(c, name + "_ms")
                # Ties occur at millisecond resolution. Keep zero-gap returns at release.
                delay = NEVER if dt < 0 else max(1, dt * 1000)
                for bucket in ((), c.features):
                    hist[name][bucket].append(delay)
    for table in hist.values():
        for values in table.values():
            values.sort()
    return hist


def auc(p, y):
    positive = sum(y)
    neg = len(y) - positive
    if not neg or not positive:
        return None
    pairs = prior = 0
    for _, group in groupby(sorted(zip(p, y, strict=True)), key=lambda pair: pair[0]):
        flags = [flag for _, flag in group]
        pos = sum(flags)
        non = len(flags) - pos
        pairs += pos * (prior + non / 2)
        prior += non
    return pairs / (positive * neg)


def forecasts(group, rows, tables):
    @cache
    def probability(model, bucket):
        return 1 - score(tables[model], bucket, 0)

    for cohort in ("all", "first", "later"):
        sample = [
            c
            for c in rows
            if c.end <= CUTOFF
            and c.pages
            and (cohort == "all" or (c.k == 0) == (cohort == "first"))
        ]
        for model in (*TARGETS, "global"):
            p = [
                probability(model, c.features)
                if model != "global"
                else probability("session", ())
                for c in sample
            ]
            for target in (*TARGETS, "fraction"):
                if target == "fraction":
                    y = [c.within / c.pages for c in sample]
                else:
                    y = [int(0 <= getattr(c, target + "_ms") <= HOUR) for c in sample]
                yield {
                    "group": group,
                    "cohort": cohort,
                    "model": model,
                    "target": target,
                    "n": len(sample),
                    "observed": sum(y) / len(y),
                    "prediction": sum(p) / len(p),
                    "mse": sum((a - b) ** 2 for a, b in zip(p, y, strict=True))
                    / len(y),
                    "auc": auc(p, y) if target != "fraction" else None,
                }


def peak(rows, timeline):
    used = maximum = 0
    for _, arrival, i in timeline:
        used += rows[i].pages * (1 if arrival else -1)
        maximum = max(maximum, used)
    if used:
        raise ValueError("Unbalanced active pages")
    return maximum


def replay(rows, timeline, capacity, model, tables, signal=False):
    """One latest input chain per session. Retire only its diverged suffix at lookup."""
    idle = OrderedDict()
    resident = [0] * len(rows)
    hits = [0] * len(rows)
    used = 0

    def priority(i):
        c = rows[i]
        table = tables["session" if model == "age" else model]
        features = () if model == "age" else c.features
        return score(table, features, (now - c.end) * 1000)

    for now, arrival, i in timeline:
        c = rows[i]
        if arrival:
            old = idle.pop(c.sid, None)
            if old is not None:
                hits[i] = min(c.shared, resident[old])
                used -= resident[old]
            used += c.pages
            while used > capacity:
                if not idle:
                    raise ValueError("Peak exceeds budget")
                j = (
                    next(iter(idle.values()))
                    if model == "lru"
                    else max(idle.values(), key=priority)
                )
                take = min(used - capacity, resident[j])
                resident[j] -= take
                used -= take
                if not resident[j]:
                    del idle[rows[j].sid]
        elif signal and c.session_ms < 0:
            used -= c.pages
        elif c.pages:
            idle[c.sid] = i
            resident[i] = c.pages
    if used != sum(resident[j] for j in idle.values()) or (signal and used):
        raise ValueError("Unbalanced pool")
    return hits


def policies(group, rows, tables):
    timeline = events(rows)
    high = peak(rows, timeline)
    for factor in (1.25, 2.0):
        capacity = math.ceil(high * factor)
        for signal in (False, True):
            for model in ("lru", "age", *TARGETS):
                hits = replay(rows, timeline, capacity, model, tables, signal)
                for cohort in ("all", "second", "later"):
                    sample = [
                        (r, h)
                        for r, h in zip(rows, hits, strict=True)
                        if r.past
                        and (cohort == "all" or (r.k == 1) == (cohort == "second"))
                    ]
                    loss = [(c.past - h) * BLOCK for c, h in sample]
                    yield {
                        "group": group,
                        "peak": high,
                        "factor": factor,
                        "capacity": capacity,
                        "signal": "end" if signal else "none",
                        "model": model,
                        "cohort": cohort,
                        "n": len(sample),
                        "tokens": sum(loss),
                        "mean": sum(loss) / len(loss),
                        "branch_tokens": sum(
                            (c.past - c.shared) * BLOCK for c, h in sample
                        ),
                        "p99": quantile(loss, 99),
                        "miss": sum(not h for c, h in sample),
                        "affected": sum(v > 0 for v in loss),
                    }


def main(folder, output):
    output.mkdir(exist_ok=False)
    inputs = [
        (split, folder / f"{week}.csv.gz")
        for week, (split, _) in WEEKS.items()
        if split != "buffer"
    ]
    test = {group: load(path) for group, path in inputs if group != "train"}
    save(
        output / "evidence.csv",
        [r for g, rows in test.items() for r in evidence(g, rows)],
    )
    print("Block overlaps verified", flush=True)
    tables = fit(load(path) for group, path in inputs if group == "train")
    save(
        output / "forecast.csv",
        [r for g, rows in test.items() for r in forecasts(g, rows, tables)],
    )
    save(
        output / "replay.csv",
        [r for g, rows in test.items() for r in policies(g, rows, tables)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.folder, a.output)
