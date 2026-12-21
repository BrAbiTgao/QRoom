"""P16: same P15 workloads, eviction and admission budgets across policies."""

import argparse
import signal

from copilot_replay import save
from jct_probe import workload
from p11 import LAB, interrupted, launch


def matrix(trial):
    jobs, rows = {}, []
    arms = (
        ("q-depth", "q-set", "q-bound", "q-pace")
        if trial == 1
        else ("q-depth", "q-set")
    )
    for g in "AB" if trial == 1 else "BA":
        plan, metadata, seed = workload(g)
        jobs[g + str(trial)] = (arms, plan, seed, None)
        rows.extend(metadata)
        arms = arms[::-1]
    return jobs, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("trial", type=int, choices=(1, 2))
    a = p.parse_args()
    if not a.tag.replace("-", "").isalnum():
        p.error("Use a new tag")
    jobs, metadata = matrix(a.trial)
    signal.signal(signal.SIGTERM, interrupted)
    folder = LAB / "runs" / a.tag
    launch(folder, extension=jobs, queue_slots=4)
    save(folder / "calls.csv", metadata)
