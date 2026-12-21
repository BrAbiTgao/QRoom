"""P15: replay complete, append-compatible Copilot call sequences on vLLM."""

import argparse
import hashlib
import itertools
import signal

from copilot_replay import save
from copilot_trace import read
from p11 import LAB, interrupted, launch

SOURCES = {
    "A": (
        "train",
        151,
        "110ed9631d6438e8b7ee3ce381d34efb7b3289f35bc35721e6b7e3cb7dc81085",
    ),
    "B": (
        "test",
        152,
        "7e32c98f2613c9bf6f7bed202ac38ed9adeb78fb4cc436fa27e7fd0c58e8cb6e",
    ),
}
ARMS = ("lru", "q-lru", "pace", "q-pace", "q-depth")
N = 14
PAGES = {1: 8191, 2: 8191, 3: 14335}


def eligible(calls, *, output_limit=1024):
    if not 2 <= len(calls) <= 10:
        return False
    if any(t or q < 16 or q + y > 32768 for _, _, q, y, _, t in calls):
        return False
    if output_limit is not None and sum(c[3] for c in calls) > output_limit:
        return False
    gap_sum = 0
    for prev, (at, dur, prompt, _, same, _) in itertools.pairwise(calls):
        gap = at - dur - prev[0]
        if not same or prompt <= prev[2] + prev[3] or gap < 0:
            return False
        gap_sum += gap
    return gap_sum <= 6_000_000


def workload(group):
    split, seed, digest = SOURCES[group]
    path = LAB / "runs" / "copilot-input" / f"{split}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Input partition changed")
    cases = read(path)
    pool = [(i, c) for i, c in sorted(cases.items()) if eligible(c)]
    return build(pool[:N], len(pool), group, seed)


def build(sessions, pool_size, group, seed, *, size=N, spread=3000):
    if len(sessions) != size:
        raise ValueError("Insufficient full sessions")
    first = [c[0][0] - c[0][1] for _, c in sessions]
    lo, hi = min(first), max(first)
    plan, metadata = [], []
    for i, (sid, calls) in enumerate(sessions):
        steps = []
        previous = 0
        for k, (at, dur, prompt, out, _, _) in enumerate(calls):
            gap = at - dur - calls[k - 1][0] if k else None
            delay = (
                (gap + 500) // 1000
                if k
                else round(spread * (first[i] - lo) / (hi - lo))
            )
            steps.append((delay, prompt - previous, out))
            metadata.append(
                {
                    "group": group,
                    "eligible": pool_size,
                    "agent": i,
                    "sid": sid,
                    "call": k,
                    "start_us": at - dur,
                    "gap_us": gap,
                    "scheduled_ms": delay,
                    "prompt": prompt,
                    "delta": prompt - previous,
                    "output": out,
                }
            )
            previous = prompt + out
        plan.append(steps)
    return plan, metadata, seed


def matrix(group, trial):
    plan, metadata, seed = workload(group)
    arms = ARMS if trial != 3 else ("lru", "q-pace")
    if (group == "A") == (trial == 2):
        arms = arms[::-1]
    return {f"{group}{trial}": (arms, plan, seed, None)}, metadata


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("group", choices=SOURCES)
    p.add_argument(
        "trial", type=int, choices=PAGES, help="1/2 pressure, 3 wide control"
    )
    p.add_argument("--inspect", action="store_true")
    a = p.parse_args()
    if not a.tag.replace("-", "").isalnum():
        p.error("Use a new tag")
    jobs, rows = matrix(a.group, a.trial)
    print(
        a.group,
        a.trial,
        rows[0]["eligible"],
        "eligible;",
        len(rows),
        "calls;",
        sum(r["output"] for r in rows),
        "output tokens",
        flush=True,
    )
    if not a.inspect:
        signal.signal(signal.SIGTERM, interrupted)
        folder = LAB / "runs" / a.tag
        launch(folder, extension=jobs, queue_slots=4, queue_blocks=PAGES[a.trial])
        save(folder / "calls.csv", rows)
