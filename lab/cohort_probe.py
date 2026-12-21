"""Run P18 slot and memory probes on identical closed-loop streams."""

import argparse
import signal
import time

from agent_probe import pool
from copilot_replay import save
from jct_probe import build
from p11 import LAB, interrupted, launch

# Balanced positions; every arm occurs in each position across four slot caps.
BASE = ("lru", "q-lru", "q-pace", "q-depth")
ORDERS = {4: (0, 1, 3, 2), 8: (1, 2, 0, 3), 16: (2, 3, 1, 0), 32: (3, 0, 2, 1)}


def group(size=36):
    items = pool("dev")
    return build(items[28 : 28 + size], len(items), "G", 181, size=size)


def matrix(slots, mode="full"):
    plan, rows, seed = group()
    labels = tuple(BASE[k] for k in ORDERS[slots]) if mode != "depth" else ("q-depth",)
    if mode == "compact":
        labels = tuple(a for a in labels if a in ("q-depth", "q-pace"))
    elif mode == "depth":
        labels = ("q-depth",)
    elif mode != "full":
        raise ValueError("Unknown matrix")
    return {"G": (labels, plan, seed, None)}, rows


def run(tag, jobs, rows, slots, blocks, budget):
    if not tag.replace("-", "").isalnum():
        raise ValueError("Use a new alphanumeric tag")
    folder = LAB / "runs" / tag
    start = time.time_ns() - time.monotonic_ns()
    launch(
        folder,
        extension=jobs,
        queue_slots=slots,
        queue_blocks=blocks,
        budget=budget,
        cohort=True,
    )
    # Bound the wall-clock offset used to align 3-second GPU telemetry.
    stop = time.time_ns() - time.monotonic_ns()
    save(folder / "clock.csv", [{"before_ns": start, "after_ns": stop}])
    save(folder / "calls.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("slots", type=int, choices=(*ORDERS, 6))
    p.add_argument("--mode", choices=["full", "compact", "depth"], default="full")
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--blocks", type=int, default=8191)
    a = p.parse_args()
    if a.slots == 6 and a.mode != "depth":
        p.error("Six-slot static control only supports --mode depth")
    signal.signal(signal.SIGTERM, interrupted)
    run(a.tag, *matrix(a.slots, a.mode), a.slots, a.blocks, a.budget)
