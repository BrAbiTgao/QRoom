"""P16: admission audit, decomposition and paired JCT gates."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from copilot_replay import save
from jct_probe import PAGES, N
from jct_report import audit, pct
from p11 import LAB, rid
from working_lane import GUARD_MS, LIMIT, POLICIES, bounded
from working_probe import matrix


def decompose(rows):
    by_group = defaultdict(list)
    for r in rows:
        if not int(r["call"]):
            label = "first"
        else:
            label = "long" if int(r["min_prefill"]) > 2048 else "short"
        by_group[r["case"], r["arm"], label].append(r)
    for (case, arm, label), part in by_group.items():
        yield {
            "case": case,
            "arm": arm,
            "group": label,
            "n": len(part),
            "per_session_queue_s": sum(float(r["queue_s"]) for r in part) / N,
            "per_session_duration_s": sum(float(r["duration_s"]) for r in part) / N,
            "max_queue_s": max(float(r["queue_s"]) for r in part),
            "lost_total": sum(int(r["lost"]) for r in part),
        }


def verify_decisions(snap, case, call_rows, capacity):
    """Reconstruct the FCFS ledger from the observed engine event order."""
    arm = snap["arm"]
    enq = {rid(k): t for k, t, *_ in snap["enqueue"]}
    # A nonzero hit at admission implies some prefix was still live earlier
    # on a private append-only chain. Offline lower bound only.
    retained = {rid(k) for k, _, hit, _ in snap["admit"] if hit}
    records = {rid(d[0]): d for d in snap["decisions"]}
    lengths = {
        rid(k): r["prompt"] for (k, *_), r in zip(snap["admit"], call_rows, strict=True)
    }
    if len(records) != len(snap["decisions"]):
        raise ValueError("Repeated successful decision")
    ledger = dict.fromkeys(enq, 0)
    for (full_id, t, hit, _), row in zip(snap["admit"], call_rows, strict=True):
        key = rid(full_id)
        if key in records:
            _, now, active, projected, view, pos = records.pop(key)
            window = [k for k in ledger if enq[k] <= now][:32]
            if not enq[key] <= now <= t or key not in window or window[pos] != key:
                raise ValueError("Decision timestamp or window")
            if projected != active + sum(lengths[k] for k in window):
                raise ValueError("Incorrect window footprint")
            expected = []
            for k in window:
                expected.append(ledger[k])
                if ledger[k] == LIMIT:
                    break
            if [v[3] for v in view] != expected:
                raise ValueError("Incorrect bypass ledger")
            for k, (prompt, matched, age, _) in zip(
                window[: len(view)], view, strict=True
            ):
                if (
                    prompt != lengths[k]
                    or not 0 <= age <= (now - enq[k]) / 1e6
                    or not 0 <= matched <= snap["entry_tokens"][k]
                ):
                    raise ValueError("Decision used invalid age or match")
            if view[pos][:2] != [row["prompt"], hit] or active < 0:
                raise ValueError("Chosen job does not match allocation")
            if pos != POLICIES[arm](view, projected / capacity):
                raise ValueError("Rank rule mismatch")
            aged = view[0][2] >= GUARD_MS
            if arm == "q-set" and aged and pos:
                raise ValueError("Passed an overdue head")
            yield {
                "case": case,
                "arm": arm,
                "sid": row["sid"],
                "call": row["call"],
                "rank": row["admit_rank"],
                "eligible": len(view),
                "position": pos,
                "active": active,
                "projected": projected,
                "pressure": projected > capacity,
                "other_retained": sum(k != key and k in retained for k in window),
                "head_passes": view[0][3],
                "aged": aged,
                "oldest_ms": view[0][2],
                "vs_bounded": pos != bounded(view, projected / capacity),
                "vs_no_pressure": arm == "q-set" and pos != POLICIES[arm](view, 0),
                "vs_no_age": arm == "q-set"
                and aged
                and pos
                != POLICIES[arm](
                    [(q, h, 0, b) for q, h, _, b in view], projected / capacity
                ),
            }
        elif key != next(iter(ledger)):
            raise ValueError("Missing promotion decision")
        for k in ledger:
            if k == key:
                break
            ledger[k] += 1
            if ledger[k] > LIMIT:
                raise ValueError("Bypass bound exceeded")
        if ledger.pop(key) != row["passed_by"]:
            raise ValueError("Mismatched number of passes")
    if ledger or records:
        raise ValueError("Extra decisions or unfinished queue")


def gates(totals):
    ref, trial = totals["q-depth"], totals["q-set"]
    gain = trial["mean_pct"] <= -3 and trial["faster"] >= 8 and trial["p95_pct"] <= 5
    fair = trial["peak_passes"] <= LIMIT and all(
        trial[k] <= ref[k] for k in ("cold_ttft_ms", "cold_max_ms", "wait_max_s")
    )
    return {
        "case": trial["case"],
        "vs_depth_pct": trial["mean_pct"],
        "wins": trial["faster"],
        "worst_jct_pct": trial["p95_pct"],
        "cold_pct": pct(trial["cold_ttft_ms"], ref["cold_ttft_ms"]),
        "worst_cold_pct": pct(trial["cold_max_ms"], ref["cold_max_ms"]),
        "worst_queue_pct": pct(trial["wait_max_s"], ref["wait_max_s"]),
        "max_passes": trial["peak_passes"],
        "performance": gain,
        "fair": fair,
        "pass": gain and fair,
        **{
            f"vs_{name}_pct": pct(trial["mean_s"], totals[name]["mean_s"])
            for name in ("q-bound", "q-pace")
            if name in totals
        },
    }


def measure(run, trial, hashes, *, batch=None):
    if batch is None:
        batch = matrix(trial)
    for case in batch[0]:
        totals, pairs, calls = audit(
            run, case[0], trial, hashes, batch=batch, reference="q-depth"
        )
        # Request caps reset each turn. A session may repeatedly pay the cap.
        passes = defaultdict(int)
        for r in calls:
            passes[r["arm"], r["sid"]] += r["passed_by"]
        for task in pairs:
            task["session_passes"] = passes[task["arm"], task["sid"]]
        decisions = []
        for arm, t in totals.items():
            subset = [r for r in calls if r["arm"] == arm]
            t["wait_max_s"] = max(r["queue_s"] for r in subset)
            t["max_session_passes"] = max(
                r["session_passes"] for r in pairs if r["arm"] == arm
            )
            t["return_wait_max_s"] = max(r["queue_s"] for r in subset if r["call"])
            if arm in POLICIES:
                snap = json.loads((run / case / f"{arm}.json").read_text())
                decisions.extend(
                    verify_decisions(snap, case, subset, PAGES[trial] * 16)
                )
        yield totals, pairs, calls, decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("first", type=Path)
    p.add_argument("repeat", type=Path)
    a = p.parse_args()
    summary, pairs, calls, checks, decisions = [], [], [], [], []
    hashes = {}
    for trial, path in enumerate([a.first, a.repeat], 1):
        for totals, paired, trace, log in measure(path, trial, hashes):
            checks.append(gates(totals))
            print(checks[-1])
            summary.extend(totals.values())
            pairs.extend(paired)
            calls.extend(trace)
            decisions.extend(log)
    with (LAB / "runs/p15-report/requests.csv").open() as f:
        old = [
            r
            for r in csv.DictReader(f)
            if r["arm"] in ("q-depth", "q-pace") and r["case"][1] in "12"
        ]
    a.out.mkdir(exist_ok=False)
    for name, table in [
        ("summary", summary),
        ("sessions", pairs),
        ("requests", calls),
        ("checks", checks),
        ("decisions", decisions),
        ("groups", list(decompose(calls))),
        ("previous", list(decompose(old))),
    ]:
        save(a.out / (name + ".csv"), table)
