"""P18 CPU control: change the clock interpretation, not the calls."""

import argparse
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import mean

from agent_probe import pool
from cohort_gate_study import compare, metrics
from cohort_lane import gate
from cohort_sim import replay
from copilot_replay import save
from jct_probe import build

SIZE = 36
CLOCKS = ("end", "start")
ARMS = {
    "depth-16": ("q-depth", 16, None),
    "depth-6": ("q-depth", 6, None),
    "cold-65": ("q-depth", 16, gate("cold")),
    "pace-16": ("q-pace", 16, None),
}


def gaps(calls, clock):
    if clock not in CLOCKS:
        raise ValueError("Unknown timestamp interpretation")
    return [
        c[0] - p[0] - (c[1] if clock == "end" else p[1]) for p, c in pairwise(calls)
    ]


def as_ends(calls, clock):
    """Build expects completion timestamps. Clamp local gaps, not absolute arrivals."""
    raw = gaps(calls, clock)
    if clock == "end":
        if min(raw) < 0:
            raise ValueError("Negative end-stamped gap")
        return calls
    first = calls[0]
    finish = first[0] + first[1]
    out = [(finish, *first[1:])]
    for c, delta in zip(calls[1:], raw, strict=True):
        finish += max(0, delta) + c[1]
        out.append((finish, *c[1:]))
    return out


def describe(sid, calls):
    a, b = (gaps(calls, c) for c in CLOCKS)
    return {
        "sid": sid,
        "calls": len(calls),
        "gaps": len(a),
        "nonoverlap": min(b) >= 0,
        "both_6s": min(b) >= 0 and sum(b) <= 6_000_000,
        "overlaps": sum(g < 0 for g in b),
        "end_gap_s": sum(a) / 1e6,
        "start_gap_s": sum(max(0, g) for g in b) / 1e6,
        "max_start_gap_s": max(b) / 1e6,
    }


def batches(items, eligibility):
    for cohort in ("all", "nonoverlap", "both_6s"):
        sub = [
            (sid, c) for sid, c in items if cohort == "all" or eligibility[sid][cohort]
        ]
        for idx in range(len(sub) // SIZE):
            group = sub[idx * SIZE : (idx + 1) * SIZE]
            for clock in CLOCKS:
                plan, meta, _ = build(
                    [(sid, as_ends(c, clock)) for sid, c in group],
                    len(sub),
                    str(idx),
                    0,
                    size=SIZE,
                )
                key = {
                    "cohort": cohort,
                    "eligible": len(sub),
                    "group": idx,
                    "clock": clock,
                }
                yield key, group, plan, meta


def summarize(groups):
    parts = defaultdict(dict)
    for r in groups:
        parts[r["cohort"], r["clock"], r["arm"]][r["group"]] = r
    for (cohort, clock, arm), rows in parts.items():
        n = len(rows)
        s = mean(r["mean_s"] for r in rows.values())
        out = {
            "cohort": cohort,
            "eligible": rows[0]["eligible"],
            "groups": n,
            "sessions": SIZE * n,
            "clock": clock,
            "arm": arm,
            "mean_s": s,
            **{
                k: mean(r[k] for r in rows.values())
                for k in (
                    "max_s",
                    "span_s",
                    "mean_first_wait_s",
                    "mean_later_wait_s",
                    "return_s",
                    "lost",
                    "kv_blocks",
                    "deferred_steps",
                    "preemptions",
                )
            },
        }
        for ref in ("16", "6"):
            base = parts[cohort, clock, "depth-" + ref]
            field = f"mean_vs_{ref}_pct"
            other = parts[cohort, "end" if clock == "start" else "start", arm]
            out.update(
                {
                    f"pooled_vs_{ref}_pct": 100
                    * (s / mean(r["mean_s"] for r in base.values()) - 1),
                    f"groups_faster_{ref}": sum(v[field] < 0 for v in rows.values()),
                    f"groups_flip_{ref}": sum(
                        v[field] * other[i][field] < 0 for i, v in rows.items()
                    ),
                    f"agents_faster_{ref}": sum(
                        v[f"wins_vs_{ref}"] for v in rows.values()
                    ),
                    f"agents_slow25_{ref}": sum(
                        v[f"slow25_vs_{ref}"] for v in rows.values()
                    ),
                }
            )
        yield out


def run(out):
    items = pool("dev")[:504]
    if len(items) != 504:
        raise ValueError("Unexpected development cohort")
    eligible = {sid: describe(sid, c) for sid, c in items}
    groups, tasks, clock_rows = [], [], []
    for key, group, plan, meta in batches(items, eligible):
        for m in meta:
            i, k = m["agent"], m["call"]
            sid, raw = group[i]
            if m["sid"] != sid or (m["prompt"], m["output"]) != raw[k][2:4]:
                raise ValueError("Call changed while re-clocking")
            clock_rows.append(
                {
                    **key,
                    "sid": sid,
                    "call": k,
                    "raw_gap_us": gaps(raw, key["clock"])[k - 1] if k else None,
                    "scheduled_ms": m["scheduled_ms"],
                }
            )
        results = {
            arm: replay(plan, policy, slots=slots, defer=defer)
            for arm, (policy, slots, defer) in ARMS.items()
        }
        for arm, res in results.items():
            groups.append(
                {
                    **key,
                    "arm": arm,
                    **metrics(res),
                    **compare(res, results["depth-16"], "16"),
                    **compare(res, results["depth-6"], "6"),
                }
            )
            for task, (sid, _) in zip(res["tasks"], group, strict=True):
                tasks.append({**key, "arm": arm, "sid": sid, **task})
    out.mkdir(exist_ok=False)
    save(out / "sessions.csv", list(eligible.values()))
    save(out / "clocks.csv", clock_rows)
    save(out / "groups.csv", groups)
    save(out / "tasks.csv", tasks)
    save(out / "summary.csv", list(summarize(groups)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
