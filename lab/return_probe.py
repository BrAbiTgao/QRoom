"""P14: closed-loop GPU experiments. All comparisons use the same client protocol."""

import argparse
import json
import signal
from statistics import mean

from copilot_replay import save
from p11 import LAB, interrupted, launch, rid, validate
from report import quantile
from waiting_gpu import probe


def matrix(stage):
    if stage == "check":
        spread = [s[:3] for s in probe(16, 911)]
        for s in spread:
            ms, x, y = s[0]
            s[0] = (ms * 6, x, y)
        return {
            "reverse": (
                ("q-lru", "q-fit12", "q-pace", "q-depth"),
                [s[:4] for s in probe(16, 631)],
                631,
                None,
            ),
            "pressure": (
                ("q-pace", "q-depth", "q-lru", "pace", "lru"),
                [s[:3] for s in probe(20, 863)],
                863,
                None,
            ),
            "spread-check": (("q-lru", "q-pace"), spread, 911, None),
        }
    if stage == "pace":
        return {
            "pace": (
                ("q-pace", "q-fit12", "q-lru"),
                [s[:4] for s in probe(16, 517)],
                517,
                None,
            )
        }
    if stage == "pilot":
        return {
            "pilot": (
                ("q-lru", "q-depth", "q-fit"),
                [s[:4] for s in probe(16, 517)],
                517,
                None,
            )
        }
    if stage == "arrival":
        jobs = {}
        for name, factor in (("burst", 1), ("spread", 6)):
            plan = [s[:3] for s in probe(16, 417)]
            for s in plan:
                ms, x, y = s[0]
                s[0] = (ms * factor, x, y)
            jobs[name] = (("q-lru",), plan, 417, None)
        return jobs
    raise ValueError(stage)


def overtakes(snap):
    # Reconstruct each request's overtakers independently from engine events.
    ranks = {k: i for i, (k, *_) in enumerate(snap["enqueue"])}
    order = [ranks[k] for k, *_ in snap["admit"]]
    passes = [sum(x > v for x in order[:i]) for i, v in enumerate(order)]
    promoted = sum(any(x < v for x in order[i + 1 :]) for i, v in enumerate(order))
    peak = max(passes)
    if "peak_passes" in snap and (peak, promoted) != (
        snap["peak_passes"],
        snap["promoted"],
    ):
        raise ValueError("Admission budget accounting mismatch")
    if snap["arm"] in ("lru", "q-lru") and peak:
        raise ValueError("Non-FCFS baseline")
    if snap["arm"] in ("pace", "q-pace"):
        streak = 0
        for i, rank in enumerate(order):
            streak = streak + 1 if any(k < rank for k in order[i + 1 :]) else 0
            if streak > 2 or peak > 12:
                raise ValueError("Pacing violation")
    return promoted, peak


def overlap(rows, admit, last_end):
    """Offline overlap of admitted sessions, not physical KV residency."""
    events = [(admit[r["rid"]], r["agent"], r["prompt"]) for r in rows]
    events.extend((t, k, 0) for k, t in last_end.items())
    live = {}
    peak = tokens = 0
    for _, agent, prompt in sorted(events, key=lambda e: (e[0], e[2])):
        if prompt:
            live[agent] = prompt
        else:
            del live[agent]
        peak = max(peak, len(live))
        tokens = max(tokens, sum(live.values()))
    return peak, tokens


def profile(case, arm, snap, rows):
    promoted, peak = overtakes(snap)
    enq = {rid(k): t for k, t, *_ in snap["enqueue"]}
    admit = {rid(k): t for k, t, *_ in snap["admit"]}
    cold = [r["rid"] for r in rows if not r["turn"]]
    last_cold = max(admit[k] for k in cold)
    # Offline only: the scheduler never receives a completion-of-session flag.
    last_end = {}
    for r in rows:
        last_end[r["agent"]] = max(last_end.get(r["agent"], 0), r["end_ns"])
    finished = sum(t < last_cold for t in last_end.values())
    peak_live, peak_tokens = overlap(rows, admit, last_end)
    start = min(r["start_ns"] for r in rows)
    seconds = (max(r["end_ns"] for r in rows) - start) / 1e9
    for r in rows:
        k = r["rid"]
        pending = [j for j in cold if j != k and enq[j] <= enq[k] < admit[j]]
        r["pending"] = len(pending)
        r["ahead"] = sum(admit[j] <= admit[k] for j in pending)
    for group, part in [
        ("all", rows),
        ("first", [r for r in rows if not r["turn"]]),
        ("return", [r for r in rows if r["turn"]]),
        ("second", [r for r in rows if r["turn"] == 1]),
        ("later", [r for r in rows if r["turn"] > 1]),
    ]:
        if not part:
            continue
        times = [(r["first_ns"] - r["start_ns"]) / 1e6 for r in part]
        yield {
            "case": case,
            "arm": arm,
            "group": group,
            "n": len(part),
            "mean_ms": mean(times),
            "p50_ms": quantile(times, 50),
            "p95_ms": quantile(times, 95),
            "p99_ms": quantile(times, 99),
            "max_ms": max(times),
            "queue_ms": mean(r["queue_ns"] for r in part) / 1e6,
            "max_queue_ms": max(r["queue_ns"] for r in part) / 1e6,
            "cold_ahead": mean(r["ahead"] for r in part),
            "lost": mean(r["lost"] for r in part),
            "queued_loss": mean(r["queued_loss"] for r in part),
            "good": sum(t <= 300 for t in times),
            "seconds": seconds,
            "tps": sum(r["output"] for r in rows) / seconds,
            "cpu_us": (snap["schedule_ns"] + snap["update_ns"]) / 1000 / len(rows),
            "promoted": promoted,
            "peak_passes": peak,
            "done_before_last_first": finished,
            "last_first_rank": sum(t <= last_cold for t in admit.values()),
            "peak_live_sessions": peak_live,
            "peak_live_prompt_tokens": peak_tokens,
            "start_offset_ms": mean(r["start_ns"] - start for r in part) / 1e6,
            "cold_pending": mean(r["pending"] for r in part),
        }


def report(run, stage):
    jobs = matrix(stage)
    config = json.loads((run / "config.json").read_text())
    if not (run / "complete").exists() or config["matrix"] != [
        [case, list(job[0])] for case, job in jobs.items()
    ]:
        raise ValueError("Incomplete or mismatched run")
    if (
        config["APC_QUEUE_BENCH"],
        config["APC_MAX_SEQS"],
        config["KV_BLOCKS"],
        config["BUDGET"],
    ) != ("1", "4", "8191", "2048"):
        raise ValueError("Wrong protocol")
    pairs = {}
    for case, (arms, plan, seed, _) in jobs.items():
        folder = run / case
        if not (folder / "complete").exists():
            raise ValueError("Incomplete cell")
        for arm in arms:
            snap = json.loads((folder / f"{arm}.json").read_text())
            hashes, rows = validate(
                folder / f"{arm}.jsonl", snap, arm, plan, relative=True
            )
            if hashes != pairs.setdefault(seed, hashes):
                raise ValueError("Input/output drift")
            yield from profile(case, arm, snap, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("stage", choices=("arrival", "pilot", "pace", "check"))
    p.add_argument("--report-only", action="store_true")
    a = p.parse_args()
    if not a.tag.replace("-", "").isalnum():
        p.error("Use a fresh tag")
    run = LAB / "runs" / a.tag
    if not a.report_only:
        signal.signal(signal.SIGTERM, interrupted)
        launch(run, extension=matrix(a.stage), queue_slots=4)
    rows = list(report(run, a.stage))
    if not a.report_only:
        save(run / "summary.csv", rows)
    for r in rows:
        print(
            r["case"],
            r["arm"],
            r["group"],
            *(
                round(r[k], 2)
                for k in (
                    "mean_ms",
                    "p99_ms",
                    "queue_ms",
                    "cold_ahead",
                    "lost",
                    "seconds",
                )
            ),
        )
