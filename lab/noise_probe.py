"""P18 control: back-to-back A/A on a fixed P17 development batch."""

import argparse
import signal
from statistics import mean

from agent_probe import batch
from copilot_replay import save
from jct_report import sessions
from p11 import LAB, events, interrupted, launch, rid, validate


def matrix():
    plan, rows, seed = batch("dev", 0, "C")
    return {f"C{i}": (("q-depth",), plan, seed, None) for i in range(6)}, rows


def measure(run):
    jobs, _ = matrix()
    if not (run / "complete").is_file():
        raise ValueError("incomplete A/A")
    reference = None
    for (case, (_, plan, *_)), snap in zip(
        jobs.items(), events(run / "engine.jsonl"), strict=True
    ):
        hashes, requests = validate(
            run / case / "q-depth.jsonl", snap, "q-depth", plan, relative=True
        )
        order = [(rid(key), hit) for key, _, hit, _ in snap["admit"]]
        if reference is None:
            reference = (hashes, order)
        if hashes != reference[0]:
            raise ValueError("changed workload")
        tasks = list(dict(sessions(requests)).values())
        yield {
            "case": case,
            "same_as_first": order == reference[1],
            "mean_s": mean(t["jct_s"] for t in tasks),
            "max_s": max(t["jct_s"] for t in tasks),
            "wait_s": mean(t["queue_s"] for t in tasks),
            "steps": snap["steps"],
            "lost": sum(t["lost"] for t in tasks),
            "span_s": (
                max(r["end_ns"] for r in requests)
                - min(r["start_ns"] for r in requests)
            )
            / 1e9,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    a = p.parse_args()
    if not a.tag.replace("-", "").isalnum():
        p.error("new alphanumeric tag")
    jobs, meta = matrix()
    folder = LAB / "runs" / a.tag
    signal.signal(signal.SIGTERM, interrupted)
    launch(folder, extension=jobs, queue_slots=4)
    save(folder / "calls.csv", meta)
    save(folder / "noise.csv", list(measure(folder)))
