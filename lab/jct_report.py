"""Reconstruct P15 paired session completion and time accounting from raw events."""

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from copilot_replay import save
from jct_probe import PAGES, N, matrix
from p11 import rid, validate
from report import quantile
from return_probe import profile


def sessions(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["agent"]].append(r)
    for agent, chain in grouped.items():
        chain.sort(key=lambda r: r["turn"])
        if [r["turn"] for r in chain] != list(range(len(chain))) or len(chain) < 2:
            raise ValueError("Incomplete session")
        jct = chain[-1]["end_ns"] - chain[0]["start_ns"]
        queue = sum(r["queue_ns"] for r in chain)
        to_first = sum(r["first_ns"] - r["start_ns"] for r in chain)
        after = sum(r["end_ns"] - r["first_ns"] for r in chain)
        idle = sum(b["start_ns"] - a["end_ns"] for a, b in itertools.pairwise(chain))
        if (
            jct != idle + to_first + after
            or min(queue, to_first - queue, after, idle) < 0
        ):
            raise ValueError("Broken JCT accounting")
        yield (
            agent,
            {
                "calls": len(chain),
                "jct_s": jct / 1e9,
                "queue_s": queue / 1e9,
                "other_ttft_s": (to_first - queue) / 1e9,
                "post_first_s": after / 1e9,
                "idle_s": idle / 1e9,
                "first_call_s": (chain[0]["end_ns"] - chain[0]["start_ns"]) / 1e9,
                "lost": sum(r["lost"] for r in chain),
                "queued_loss": sum(r["queued_loss"] for r in chain),
            },
        )


def pct(new, baseline):
    return 100 * (new / baseline - 1)


def requests(case, arm, sid, snap, rows):
    """Record per-call ranks and work before any queue-time evictions."""
    enq = {rid(k): i for i, (k, *_) in enumerate(snap["enqueue"], 1)}
    admitted = [rid(k) for k, *_ in snap["admit"]]
    by_id = {r["rid"]: r for r in rows}
    for i, key in enumerate(admitted):
        r = by_id[key]
        entry = snap["entry_tokens"][key]
        prior = r["api_hit"] + r["lost"]
        yield {
            "case": case,
            "arm": arm,
            "sid": sid[r["agent"]],
            "call": r["turn"],
            "enqueue_rank": enq[key],
            "admit_rank": i + 1,
            "passed_by": sum(enq[k] > enq[key] for k in admitted[:i]),
            "prompt": r["prompt"],
            "output": r["output"],
            "prior": prior,
            "entry_hit": entry,
            "admit_hit": r["api_hit"],
            "min_prefill": r["prompt"] - prior,
            "entry_prefill": r["prompt"] - entry,
            "lost": r["lost"],
            "queued_loss": r["queued_loss"],
            "queue_s": r["queue_ns"] / 1e9,
            "ttft_s": (r["first_ns"] - r["start_ns"]) / 1e9,
            "duration_s": (r["end_ns"] - r["start_ns"]) / 1e9,
        }


def audit(run, group, trial, hashes, *, batch=None, reference="lru"):
    jobs, metadata = batch if batch is not None else matrix(group, trial)
    case = f"{group}{trial}"
    arms, plan, _, _ = jobs[case]
    folder = run / case
    if not all((d / "complete").exists() for d in (run, folder)):
        raise ValueError(f"Incomplete cell: {run}")
    config = json.loads((run / "config.json").read_text())
    expected = {
        "APC_POLICY": "lru",
        "APC_QUEUE_BENCH": "1",
        "APC_MAX_SEQS": "4",
        "BUDGET": "2048",
        "KV_BLOCKS": str(PAGES[trial]),
        "matrix": [[key, list(job[0])] for key, job in jobs.items()],
    }
    if not all(config.get(k) == v for k, v in expected.items()):
        raise ValueError("Protocol mismatch")
    with (run / "calls.csv").open() as f:
        if list(csv.DictReader(f)) != [
            {k: "" if v is None else str(v) for k, v in r.items()} for r in metadata
        ]:
            raise ValueError("Source manifest mismatch")
    snapshots = [json.loads(s) for s in (run / "engine.jsonl").read_text().splitlines()]
    if len(snapshots) != sum(len(job[0]) for job in jobs.values()):
        raise ValueError("Incorrect snapshot count")
    offset = 0
    for name, (labels, *_) in jobs.items():
        if name == case:
            break
        offset += len(labels)
    snapshots = snapshots[offset : offset + len(arms)]
    sid = {f"apc-p11-a{r['agent']}": r["sid"] for r in metadata if r["group"] == group}
    totals, detail, calls = {}, {}, []
    for arm, snap in zip(arms, snapshots, strict=True):
        if json.loads((folder / f"{arm}.json").read_text()) != snap:
            raise ValueError("Engine log mismatch")
        h, rows = validate(folder / f"{arm}.jsonl", snap, arm, plan, relative=True)
        if hashes.setdefault(group, h) != h:
            raise ValueError("Content changed between arms or trials")
        if any(
            r["rid"] != f"{r['agent']}-t{r['turn']}"
            or r["start_ns"] < r["due_ns"] - 1_000_000
            for r in rows
        ):
            raise ValueError("Agent or submission mismatch")
        if arm.startswith("q-") != (snap["queued_pages"] is not None):
            raise ValueError("Missing or unplanned queue-aware eviction")
        first_order = [
            r["rid"] for r in sorted(rows, key=lambda r: r["due_ns"]) if not r["turn"]
        ]
        first_ids = set(first_order)
        actual_order = [rid(k) for k, *_ in snap["enqueue"] if rid(k) in first_ids]
        profiles = {p["group"]: p for p in profile(case, arm, snap, rows)}
        all_rows, first, ret = (profiles[k] for k in ("all", "first", "return"))
        tasks = dict(sessions(rows))
        if tasks.keys() != sid.keys() or len(tasks) != N:
            raise ValueError("Session mismatch")
        detail[arm] = tasks
        calls.extend(requests(case, arm, sid, snap, rows))
        jcts = [t["jct_s"] for t in tasks.values()]
        totals[arm] = dict(
            case=case,
            arm=arm,
            gpu=config["GPU"],
            pages=config["KV_BLOCKS"],
            agents=N,
            calls=len(rows),
            mean_s=mean(jcts),
            median_s=median(jcts),
            p95_s=quantile(jcts, 95),
            span_s=all_rows["seconds"],
            jobs_s=N / all_rows["seconds"],
            output_tps=all_rows["tps"],
            **{
                k: mean(t[k] for t in tasks.values())
                for k in [
                    "queue_s",
                    "other_ttft_s",
                    "post_first_s",
                    "idle_s",
                    "first_call_s",
                ]
            },
            cold_ttft_ms=first["mean_ms"],
            cold_max_ms=first["max_ms"],
            return_ttft_ms=ret["mean_ms"],
            return_p95_ms=ret["p95_ms"],
            lost_per_return=ret["lost"],
            in_queue=ret["queued_loss"],
            before_queue=ret["lost"] - ret["queued_loss"],
            lost_calls=sum(r["lost"] > 0 for r in rows),
            same_first_order=first_order == actual_order,
            max_submit_lag_ms=max(r["start_ns"] - r["due_ns"] for r in rows) / 1e6,
            max_return_lag_ms=max(
                r["start_ns"] - r["due_ns"] for r in rows if r["turn"]
            )
            / 1e6,
            **{
                k: all_rows[k]
                for k in [
                    "cpu_us",
                    "promoted",
                    "peak_passes",
                    "peak_live_sessions",
                    "peak_live_prompt_tokens",
                    "done_before_last_first",
                ]
            },
        )
    pairs = []
    for arm, tasks in detail.items():
        baseline = detail[reference]
        for key, r in tasks.items():
            b = baseline[key]["jct_s"]
            pairs.append(
                dict(
                    case=case,
                    arm=arm,
                    sid=sid[key],
                    agent=key,
                    **r,
                    delta_s=r["jct_s"] - b,
                    change_pct=pct(r["jct_s"], b),
                )
            )
        totals[arm].update(
            faster=sum(r["jct_s"] < baseline[k]["jct_s"] for k, r in tasks.items()),
            mean_pct=pct(totals[arm]["mean_s"], totals[reference]["mean_s"]),
            p95_pct=pct(totals[arm]["p95_s"], totals[reference]["p95_s"]),
            span_pct=pct(totals[arm]["span_s"], totals[reference]["span_s"]),
        )
    return totals, pairs, calls


def consistency(pairs):
    """Pair the same source session across reboots, not 28 independent draws."""
    by_id = defaultdict(dict)
    for r in pairs:
        group, run = r["case"]
        if run in "12":
            by_id[group, r["sid"]][run, r["arm"]] = r["jct_s"]
    for (group, sid), times in sorted(by_id.items()):
        for arm in ("lru", "q-lru", "pace", "q-depth"):
            changes = [pct(times[t, "q-pace"], times[t, arm]) for t in "12"]
            yield {
                "group": group,
                "sid": sid,
                "reference": arm,
                "first_pct": changes[0],
                "second_pct": changes[1],
                "faster_both": max(changes) < 0,
                "slower_both": min(changes) > 0,
            }


def compare(totals):
    joint = totals["q-pace"]
    pressure = totals["lru"]["lost_per_return"] >= 512
    gains = {
        f"vs_{arm}_pct": pct(joint["mean_s"], row["mean_s"])
        for arm, row in totals.items()
        if arm != "q-pace"
    }
    ok = (
        pressure
        and joint["mean_pct"] <= -5
        and joint["p95_pct"] <= 5
        and joint["faster"] >= 8
    )
    return dict(
        case=joint["case"],
        pressure=pressure,
        **gains,
        p95_pct=joint["p95_pct"],
        faster=joint["faster"],
        baseline_pass=ok,
        both_pass=ok and max(gains["vs_q-lru_pct"], gains["vs_pace_pct"]) <= -3,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args()
    summary, paired, calls, checks, seen, hashes = [], [], [], [], set(), {}
    for run in a.runs:
        case = json.loads((run / "config.json").read_text())["matrix"][0][0]
        if case in seen or case not in ("A1", "A2", "B1", "B2", "A3", "B3"):
            raise ValueError(f"Duplicate or unknown case: {case}")
        seen.add(case)
        totals, pairs, trace = audit(run, case[0], int(case[1]), hashes)
        calls.extend(trace)
        if case[1] != "3":
            checks.append(compare(totals))
            print(checks[-1])
        elif any(r["lost_calls"] for r in totals.values()):
            raise ValueError("Expected a fitting-capacity control")
        summary.extend(totals.values())
        paired.extend(pairs)
    if seen not in ({"A1", "A2", "B1", "B2"}, {"A1", "A2", "B1", "B2", "A3", "B3"}):
        raise ValueError("Need both restarts for both cohorts")
    a.out.mkdir(exist_ok=False)
    save(a.out / "summary.csv", summary)
    save(a.out / "requests.csv", calls)
    save(a.out / "sessions.csv", paired)
    save(a.out / "checks.csv", checks)
    save(a.out / "consistency.csv", list(consistency(paired)))
