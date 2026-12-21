"""P12: small, closed-loop GPU probes after CPU and V1 queue checks."""

import argparse
import json
import random
import signal
from statistics import mean

from copilot_replay import save
from p11 import LAB, interrupted, launch, validate
from report import quantile

ARMS = ("lru", "rr", "q-lru", "q-rr", "q-auto-base-lru", "q-auto-base-rr")


def probe(n, seed):
    rng = random.Random(seed)
    plan = [[(rng.randrange(3000), 6144 + (i % 3) * 1024, 16)] for i in range(n)]
    for k in range(1, 6):
        for i, steps in enumerate(plan):
            steps.append((rng.randint(300, 900), 128 + 16 * ((i + k) % 5), 16))
    return plan


def matrix(case):
    if case == "confirm":
        return {**matrix("repeat"), **matrix("light")}
    n, seed, order = {
        "pilot": (20, 104, ARMS),
        "repeat": (20, 233, ARMS[::-1]),
        "light": (16, 137, ("q-auto-base-rr", "lru", "q-lru")),
    }[case]
    return {case: (order, probe(n, seed), seed, None)}


def measurements(run):
    if not (run / "complete").exists():
        raise ValueError("Incomplete GPU run")
    with (run / "config.json").open() as f:
        config = json.load(f)
    if (config["APC_QUEUE_BENCH"], config["APC_MAX_SEQS"], config["KV_BLOCKS"]) != (
        "1",
        "4",
        "8191",
    ):
        raise ValueError("Wrong timing protocol")
    for case, order in config["matrix"]:
        arms, plan, _, _ = matrix(case)[case]
        if list(arms) != order or not (run / case / "complete").exists():
            raise ValueError("Incomplete cell")
        reference = None
        for arm in order:
            folder = run / case
            with (folder / f"{arm}.json").open() as f:
                result = json.load(f)
            hashes, rows = validate(
                folder / f"{arm}.jsonl", result, arm, plan, relative=True
            )
            if reference is not None and hashes != reference:
                raise ValueError("Pair drift")
            reference = hashes
            yield case, arm, config, result, rows


def report(run):
    for case, arm, config, result, rows in measurements(run):
        ret = [r for r in rows if r["turn"]]
        duration = (
            max(r["end_ns"] for r in rows) - min(r["start_ns"] for r in rows)
        ) / 1e9
        ttft = [(r["first_ns"] - r["start_ns"]) / 1e6 for r in ret]
        yield {
            "case": case,
            "slots": config["APC_MAX_SEQS"],
            "arm": arm,
            "n": len(ret),
            "mean": mean(r["lost"] for r in ret),
            "second": mean(r["lost"] for r in ret if r["turn"] == 1),
            "p99": quantile([r["lost"] for r in ret], 99),
            "unc99": quantile([r["prompt"] - r["api_hit"] for r in ret], 99),
            "affected": sum(r["lost"] > 0 for r in ret),
            "queued": sum(r["queued_loss"] for r in ret),
            "p50_ms": quantile(ttft, 50),
            "p99_ms": quantile(ttft, 99),
            "avg_ms": mean(ttft),
            "queue_ms": mean(r["queue_ns"] / 1e6 for r in ret),
            "good": sum(t <= 300 for t in ttft),
            "seconds": duration,
            "tps": sum(r["output"] for r in rows) / duration,
            "cpu_us": (result["schedule_ns"] + result["update_ns"]) / 1000 / len(rows),
            "horizon_us": result["horizon_us"],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument(
        "--case", choices=("pilot", "repeat", "light", "confirm"), default="pilot"
    )
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if not args.tag.replace("-", "").isalnum():
        p.error("Use a fresh tag")
    run = LAB / "runs" / args.tag
    if not args.report_only:
        signal.signal(signal.SIGTERM, interrupted)
        launch(run, extension=matrix(args.case), queue_slots=4)
    table = list(report(run))
    for row in table:
        print(row)
    if not args.report_only:
        save(run / "summary.csv", table)
