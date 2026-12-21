"""P20+ actual GPU probes; every cell has an independent empty prefix store."""

import argparse
import signal

from cohort_probe import group, run
from p11 import interrupted

DEVELOPMENT = {
    "G0": ("q-depth",),  # first complete workload warms the card, not scored
    "G1": (
        "q-fixed",
        "q-room",
        "q-five",
        "q-room55",
        "q-four",
        "q-depth",
        "q-room-all",
    ),
    "G2": ("q-depth", "q-four", "q-room55", "q-five", "q-room", "q-fixed"),
}
RANKING = {
    "G0": ("q-depth",),
    "G3": (
        "q-miss",
        "q-time",
        "q-depth",
        "q-job",
        "q-room-job",
        "q-room-miss",
        "q-room-fair",
        "q-room-program",  # supplementary first-arrival diagnostic
    ),
}

HOLD = {
    "G0": ("q-depth",),
    "H1": ("q-depth", "q-fixed", "q-room"),
    "I1": ("q-fixed", "q-room", "q-depth"),
    "I2": ("q-depth", "q-room", "q-fixed"),
    "H2": ("q-room", "q-fixed", "q-depth"),
    "J1": ("q-depth", "q-fixed", "q-room-fair", "q-room"),
    "J2": ("q-room", "q-room-fair", "q-fixed", "q-depth"),
}


def jobs(arms, plans):
    rows = [r for _, meta, _ in plans.values() for r in meta]
    data = {}
    for case, labels in arms.items():
        plan, _, seed = plans[case[:-1]]
        data[case] = (labels, plan, seed, None)
    return data, rows


def experiment(phase):
    if phase == "development":
        return jobs(DEVELOPMENT, {"G": group()})
    if phase == "ranking":
        return jobs(RANKING, {"G": group()})
    if phase == "hold":
        from cohort_data import make

        plans = {"G": group()}
        seen = set()
        for label, i, n in (("H", 0, 36), ("I", 1, 36), ("J", 6, 14)):
            plan = make("hold", i, n, group=label)
            ids = {r["sid"] for r in plan[1]}
            if len(ids) != n or seen & ids:
                raise ValueError("Invalid or overlapping confirmation groups")
            seen.update(ids)
            plans[label] = plan
        return jobs(HOLD, plans)
    raise ValueError(phase)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("phase")
    a = p.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    run(a.tag, *experiment(a.phase), 16, 8191, 2048)
