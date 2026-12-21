"""Reconstruct GPU cohort JCT, inversion and pressure ledgers from paired logs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from cohort_floor import measured
from cohort_lane import GATES, RANKED
from cohort_probe import matrix
from cohort_verify import validate_gate, validate_rank
from copilot_replay import save
from jct_report import pct, requests, sessions
from p11 import events, rid, validate
from report import quantile
from return_probe import overtakes


def resumed(resources, rows):
    """A preempted continuation is not a new arrival or another bypass."""
    by_id = {r["rid"]: r for r in rows}
    paused = {}
    counts = Counter()
    finishes = {rid(k): (t, y) for k, t, y in resources.get("finishes", [])}
    if "finishes" in resources:
        if finishes.keys() != by_id.keys() or len(finishes) != len(
            resources["finishes"]
        ):
            raise ValueError("Completion coverage")
        for k, (t, y) in finishes.items():
            row = by_id[k]
            if not row["start_ns"] <= t <= row["end_ns"] or y != row["output"]:
                raise ValueError("Invalid finish")
    for key, at, computed, n, inflight in resources["preempt"]:
        k = rid(key)
        counts[k] += 1
        if n != counts[k] or not by_id[k]["start_ns"] <= at <= by_id[k]["end_ns"]:
            raise ValueError("Untracked preemption")
        paused[k, n] = (at, computed, inflight)
    cutoffs = {
        (k, n): paused[k, n + 1][0] if (k, n + 1) in paused else finishes[k][0]
        for k, n in paused
    }
    wait, redo = Counter(), Counter()
    for key, at, hit, n in resources["resumed"]:
        k = rid(key)
        start, computed, _ = paused.pop((k, n))
        if not start <= at <= cutoffs[k, n] or hit < 0 or hit % 16:
            raise ValueError("Invalid resume")
        wait[k] += (at - start) / 1e9
        redo[k] += max(0, computed - hit)
    # A preempted request can complete on in-flight async output before resume.
    for (k, n), (at, _, flight) in paused.items():
        if n != counts[k] or flight <= 0 or at > finishes[k][0]:
            raise ValueError("Missing resume")
    return counts, wait, redo, len(paused)


def resource_row(snap, config):
    resources = snap["resources"]
    counts = Counter(resources["counts"])
    steps = snap["steps"]
    if (
        not resources["reserve_full_isl"]
        or resources["slots"] != int(config["APC_MAX_SEQS"])
        or resources["budget"] != int(config["BUDGET"])
        or steps != counts["steps"]
        or resources["peak_running"] > resources["slots"]
        or sum(counts[k] for k in ("kv", "slots", "tokens", "other", "deferred"))
        != counts["backlog"]
    ):
        raise ValueError("Wrong scheduler settings or counts")
    return {
        "peak_running": resources["peak_running"],
        "mean_running": counts["active_sum"] / steps,
        "budget_fill": counts["scheduled"] / steps / resources["budget"],
        "scheduled": counts["scheduled"],
        "steps": steps,
        "slot_blocks": counts["slots"],
        "budget_blocks": counts["tokens"],
        "kv_blocks": counts["kv"],
        "other_blocks": counts["other"],
        "deferred": counts["deferred"],
        "fit_behind": counts["fit_behind"],
        "preemptions": len(resources["preempt"]),
        "cpu_us": (snap["schedule_ns"] + snap["update_ns"]) / steps / 1000,
    }


def progress(rows, js):
    """Area under unfinished jobs independently checks the mean task time."""
    ends = {}
    starts = {}
    for r in rows:
        agent = r["agent"]
        if not r["turn"]:
            starts[agent] = r["start_ns"]
        ends[agent] = max(ends.get(agent, 0), r["end_ns"])
    if starts.keys() != ends.keys() or len(ends) != len(js):
        raise ValueError("Incomplete completion curve")
    events = [(t, 1) for t in starts.values()] + [(t, -1) for t in ends.values()]
    origin = previous = min(starts.values())
    unfinished = area = 0
    for now, delta in sorted(events):
        area += unfinished * (now - previous)
        previous = now
        unfinished += delta
    if unfinished or abs(area / 1e9 - sum(js)) > 1e-6:
        raise ValueError("Integral of unfinished tasks does not match JCT")
    times = [(t - origin) / 1e9 for t in ends.values()]
    return {
        "area_agent_s": area / 1e9,
        **{f"finish_{q}_s": quantile(times, q) for q in (25, 50, 75, 90)},
    }


def cell(run, case, arm, snap, plan, group, sids, hashes, config):
    folder = run / case
    if (
        not (folder / "complete").is_file()
        or json.loads((folder / f"{arm}.json").read_text()) != snap
    ):
        raise ValueError("Incomplete cell or snapshot mismatch")
    h, rows = validate(folder / f"{arm}.jsonl", snap, arm, plan, relative=True)
    if hashes.setdefault(group, h) != h:
        raise ValueError("Input or generated token drift across configurations")
    if arm.startswith("q-") != (snap["queued_pages"] is not None):
        raise ValueError("Eviction policy mismatch")
    if any(
        r["rid"] != f"{r['agent']}-t{r['turn']}"
        or r["start_ns"] < r["due_ns"] - 1_000_000
        for r in rows
    ):
        raise ValueError("Client timing or identity mismatch")
    counts, wait, redo, unresumed = resumed(snap["resources"], rows)
    promoted, peak = overtakes(snap)
    tasks = dict(sessions(rows))
    if set(tasks) != set(sids) or len(tasks) != len(plan):
        raise ValueError("Incomplete session set")
    used = {r["agent"]: r for r in rows if not r["turn"]}
    origin = min(r["start_ns"] for r in used.values())
    initial = sorted(used.values(), key=lambda r: r["due_ns"])
    rank = {rid(k): idx for idx, (k, *_) in enumerate(snap["enqueue"])}
    observed = sorted(initial, key=lambda r: rank[r["rid"]])
    diff_order = sum(
        a["due_ns"] != b["due_ns"] for a, b in zip(initial, observed, strict=True)
    )
    info = {
        "run": run.name,
        "group": group,
        "case": case,
        "arm": arm,
        "slots": int(config["APC_MAX_SEQS"]),
        "pages": int(config["KV_BLOCKS"]),
        "budget": int(config["BUDGET"]),
    }
    calls = []
    by_agent = defaultdict(list)
    for row, (name, *_) in zip(
        requests(case, arm, sids, snap, rows), snap["admit"], strict=True
    ):
        k = rid(name)
        row.update(
            info, preemptions=counts[k], resume_wait_s=wait[k], recomputed=redo[k]
        )
        calls.append(row)
        by_agent[row["sid"]].append(row)
    paired = []
    for key, task in tasks.items():
        sid = sids[key]
        chain = by_agent[sid]
        first = used[key]
        total_wait = task["queue_s"] + sum(r["resume_wait_s"] for r in chain)
        paired.append(
            {
                **info,
                "sid": sid,
                **task,
                "start_s": (first["start_ns"] - origin) / 1e9,
                "finish_s": (first["start_ns"] - origin) / 1e9 + task["jct_s"],
                "planned_jct_s": task["jct_s"]
                + (first["start_ns"] - first["due_ns"]) / 1e9,
                "passes": sum(r["passed_by"] for r in chain),
                "repeated": sum(r["passed_by"] > 0 for r in chain) >= 2,
                "total_queue_s": total_wait,
                "cold_wait_s": sum(r["queue_s"] for r in chain if not r["call"]),
                "return_wait_s": sum(r["queue_s"] for r in chain if r["call"]),
            }
        )
    js = [r["jct_s"] for r in paired]
    total = {
        **info,
        "sessions": len(plan),
        "calls": len(rows),
        "mean_s": mean(js),
        "median_s": median(js),
        "p95_s": quantile(js, 95),
        "max_s": max(js),
        "span_s": (max(r["end_ns"] for r in rows) - min(r["start_ns"] for r in rows))
        / 1e9,
        "max_wait_s": max(r["total_queue_s"] for r in paired),
        "peak_session": max(r["passes"] for r in paired),
        "over12": sum(r["passes"] > 12 for r in paired),
        "repeated": sum(r["repeated"] for r in paired),
        "promoted": promoted,
        "peak": peak,
        "first_misordered": diff_order,
        "max_lag_ms": max(r["start_ns"] - r["due_ns"] for r in rows) / 1e6,
        "cold_s": mean(r["ttft_s"] for r in calls if not r["call"]),
        "return_s": mean(r["ttft_s"] for r in calls if r["call"]),
        "lost": mean(r["lost"] for r in calls if r["call"]),
        "queued_loss": mean(r["queued_loss"] for r in calls if r["call"]),
        "resume_wait_s": sum(wait.values()),
        "preempt_recompute": sum(redo.values()),
        "unresumed": unresumed,
        **{
            k: mean(r[k] for r in paired)
            for k in (
                "idle_s",
                "planned_jct_s",
                "queue_s",
                "total_queue_s",
                "cold_wait_s",
                "return_wait_s",
                "other_ttft_s",
                "post_first_s",
            )
        },
        **resource_row(snap, config),
        **progress(rows, js),
        **measured(snap, rows, int(config["KV_BLOCKS"]) * 16),
    }
    if arm in GATES:
        total.update(validate_gate(snap, calls, int(config["KV_BLOCKS"]) * 16))
    if arm in RANKED:
        total["rank_checks"] = validate_rank(snap, calls)
    if arm == "q-room-fair":
        from agent_report import decisions

        total["rank_checks"] = len(
            list(decisions(snap, calls, int(config["KV_BLOCKS"]) * 16))
        )
        if total["peak_session"] > 12:
            raise ValueError("Fair cap exceeded")
    return total, paired, calls


def inspect(run, batch, groups, hashes, slots, pages, budget):
    if not (run / "complete").exists():
        raise ValueError(f"Not complete: {run}")
    jobs, metadata = batch
    config = json.loads((run / "config.json").read_text())
    required = {
        "APC_POLICY": "lru",
        "APC_QUEUE_BENCH": "1",
        "APC_COHORT_BENCH": "1",
        "APC_MAX_SEQS": str(slots),
        "KV_BLOCKS": str(pages),
        "BUDGET": str(budget),
        "matrix": [[key, list(job[0])] for key, job in jobs.items()],
    }
    if any(config.get(k) != v for k, v in required.items()):
        raise ValueError("Configuration mismatch")
    with (run / "calls.csv").open() as f:
        if list(csv.DictReader(f)) != [
            {k: "" if v is None else str(v) for k, v in r.items()} for r in metadata
        ]:
            raise ValueError("Trace plan mismatch")
    snapshots = iter(events(run / "engine.jsonl"))
    for case, (arms, plan, *_) in jobs.items():
        group = groups[case]
        sids = {
            f"apc-p11-a{r['agent']}": r["sid"] for r in metadata if r["group"] == group
        }
        for arm in arms:
            yield cell(
                run, case, arm, next(snapshots), plan, group, sids, hashes, config
            )
    if next(snapshots, None) is not None:
        raise ValueError("Unplanned arms")


def save_tables(out, results):
    out.mkdir(exist_ok=False)
    for name, rows in results.items():
        save(out / (name + ".csv"), rows)


def compare(totals, pairs, ref="q-depth"):
    base = next(t for t in totals if t["arm"] == ref)
    js = {r["sid"]: r["jct_s"] for r in pairs if r["arm"] == ref}
    for r in pairs:
        r["change_pct"] = pct(r["jct_s"], js[r["sid"]])
    for t in totals:
        changes = [r["change_pct"] for r in pairs if r["arm"] == t["arm"]]
        t.update(
            mean_pct=pct(t["mean_s"], base["mean_s"]),
            max_pct=pct(t["max_s"], base["max_s"]),
            faster=sum(d < 0 for d in changes),
            worst_pct=max(changes),
            slow25=sum(d > 25 for d in changes),
        )


def report(out, runs):
    tables = defaultdict(list)
    hashes = {}
    for run in runs:
        config = json.loads((run / "config.json").read_text())
        n, blocks, budget = [
            int(config[k]) for k in ("APC_MAX_SEQS", "KV_BLOCKS", "BUDGET")
        ]
        mode = {1: "depth", 2: "compact", 4: "full"}[len(config["matrix"][0][1])]
        totals, pairs, calls = [], [], []
        for t, a, r in inspect(
            run, matrix(n, mode), {"G": "G"}, hashes, n, blocks, budget
        ):
            totals.append(t)
            pairs.extend(a)
            calls.extend(r)
        compare(totals, pairs)
        tables["summary"].extend(totals)
        tables["sessions"].extend(pairs)
        tables["requests"].extend(calls)
    save_tables(out, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    a = p.parse_args()
    report(a.out, a.runs)
