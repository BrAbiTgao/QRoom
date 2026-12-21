"""P12: separate resident agents, ready requests and executing requests."""

import argparse
import csv
import heapq
import random
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

from copilot_replay import WINDOW, metrics, replay, save
from copilot_trace import BLOCK, Call, events, pressure
from report import quantile

LAB = Path(__file__).resolve().parent
ARMS = (
    "lru",
    "rr",
    "tlru",
    "ra-tlru",
    "q-lru",
    "q-rr",
    "auto-base-rr",
    "q-auto-rr",
    "q-auto-base-lru",
    "q-auto-base-rr",
)
SPLITS = {"dev": (0, 104), "A": (96, 137), "B": (192, 233)}
ALL_SPLITS = {**SPLITS, "C": (288, 881)}
SLOTS = (8, 12, 14, 16, 18, 20, 22, 24, 32, 48, 64)
CAPS = (4095, 6143, 8191, 10239)


@cache
def lengths(source):
    data = defaultdict(list)
    with (LAB / "generalization.csv").open() as f:
        for r in csv.DictReader(f):
            if r["source"] != source:
                continue
            s = data[int(r["trajectory"])]
            if len(s) != int(r["turn"]):
                raise ValueError("Trajectory order")
            scale = 8 if source == "swe" else 1
            x, y = ((int(r[k]) + scale - 1) // scale for k in ("input_delta", "output"))
            s.append((max(1 if s else BLOCK, x), max(1, y)))
    return [(idx, s) for idx, s in data.items() if sum(x + y for x, y in s) <= 32768]


def sample(split, mix=False):
    offset, seed = ALL_SPLITS[split]
    group = lengths("swe")[offset : None if split == "C" else offset + 96]
    tasks = [s for _, s in group]
    if mix:
        tasks += [s for _, s in lengths("wild")[offset * 2 : (offset + len(group)) * 2]]
        random.Random(seed + 5).shuffle(tasks)
    return tasks


def schedule(tasks, slots, seed, workers=4, gap_ms=(1000, 3000)):
    """FCFS with policy-independent occupancy; durations are not latency estimates."""
    rng = random.Random(seed)
    idle = [0] * workers
    queue = []
    records = [[] for _ in tasks]
    starts = []
    for sid in range(min(slots, len(tasks))):
        heapq.heappush(queue, (rng.randrange(3000) * 1000, sid, 0))
    new = len(queue)
    while queue:
        ready, sid, k = heapq.heappop(queue)
        admitted = max(ready, heapq.heappop(idle))
        x, y = tasks[sid][k]
        end = admitted + 130 * x + 10000 * y
        heapq.heappush(idle, end)
        records[sid].append((admitted, end))
        starts.append((ready, sid, k))
        if k + 1 < len(tasks[sid]):
            if gap_ms == "spikes":
                gap = (
                    rng.randint(10000, 30000)
                    if rng.random() < 0.05
                    else rng.randint(1000, 3000)
                )
            elif gap_ms:
                gap = rng.randint(*gap_ms)
            else:
                gap = min(60000, max(20, round(rng.lognormvariate(7.3, 1.35))))
            due = end + gap * 1000
            heapq.heappush(queue, (due, sid, k + 1))
        elif new < len(tasks):
            heapq.heappush(queue, (end, new, 0))
            new += 1

    calls, roots = [], []
    for sid, trajectory in enumerate(tasks):
        root = len(calls)
        roots.append(root)
        total = prior = 0
        for k, (x, y) in enumerate(trajectory):
            a, b = records[sid][k]
            prompt = total + x
            total = prompt + y
            full = (total - 1) // BLOCK
            calls.append(Call(sid, k, root, a, b, prompt, total - 1, full, prior, ()))
            prior = full
    return calls, [(r, roots[i] + k) for r, i, k in starts]


def simulate(calls, timeline, ready, capacity, policy, mode):
    pending = set()
    released = OrderedDict()
    gaps = deque(maxlen=64)
    queued_pages = effective = 0
    protected = policy.startswith("q-")
    adaptive = "auto-" in policy or "bulk-" in policy
    floor = 128 if "base-" in policy else 0
    arm = policy.split("-")[-1] if policy not in ("ra-tlru", "tlru") else policy

    def stream():
        nonlocal effective
        n = 0
        last = None
        for now, arrival, i in timeline:
            while n < len(ready) and ready[n][0] <= now:
                at, j = ready[n]
                root = calls[j].root
                if root in pending:
                    raise ValueError("Concurrent request in private chain")
                if last is not None and at - last < WINDOW:
                    effective += at - last
                last = at
                if root in released:
                    gaps.append(at - released.pop(root))
                pending.add(root)
                n += 1
            if arrival:
                pending.remove(calls[i].root)
            yield now, arrival, i
            if not arrival:
                released[calls[i].root] = now
                if len(released) > 1024:
                    released.popitem(last=False)
        if pending or n != len(ready):
            raise ValueError("Unfinished requests")

    def choose(now, idle):
        # Independent count model. Expiry never preempts queued reuse.
        age = min(WINDOW, max(gaps) * 105 // 100) if len(gaps) >= 8 else WINDOW
        if "exp-" in policy:
            age = 3000000
        if "bulk-" in policy and len(gaps) >= 8:
            age = min(WINDOW, quantile(gaps, 80) * 5 // 4)
        available = [x for k, x in idle.items() if not protected or k not in pending]
        if (
            "guard-" in policy
            and len(gaps) >= 8
            and quantile(gaps, 80) > 4 * quantile(gaps, 20)
        ):
            oldest = min(available or idle.values(), key=lambda x: x.at)
            return oldest, 1, oldest.pages
        if available and (adaptive or "exp-" in policy):
            oldest = min(available, key=lambda x: x.at)
            if now - oldest.at >= age:
                return oldest, 1, oldest.pages
        for x in available:
            if x.pages > floor:
                return x, 0, x.pages - floor
        x = available[0] if available else next(iter(idle.values()))
        return x, 0, x.pages

    def observe(now, item, take, idle):
        nonlocal queued_pages
        if calls[item.index].root in pending:
            queued_pages += take

    hits, counts = replay(
        calls,
        stream(),
        capacity,
        arm,
        mode,
        {},
        on_take=observe,
        choose=choose if policy != arm else None,
        arrival_clock=lambda: effective,
    )
    if queued_pages > counts["useful"]:
        raise ValueError("Queued prefix not reused")
    return hits, counts, queued_pages


def cell(
    split,
    slots,
    mix=False,
    workers=4,
    gap_ms=(1000, 3000),
    arms=ARMS,
    caps=CAPS,
    signals=("none", "end"),
):
    tasks = sample(split, mix)
    calls, ready = schedule(tasks, slots, ALL_SPLITS[split][1], workers, gap_ms)
    timeline = events(calls)
    peak, active, intervals = pressure(calls, timeline)
    returns = [i for i, c in enumerate(calls) if c.prior]
    config = {
        "split": split,
        "mix": int(mix),
        "slots": slots,
        "workers": workers,
        "peak": peak,
        "active": active,
        "n": len(calls),
        "queued": sum(calls[i].start > t for t, i in ready),
    }
    for cap in caps:
        contest = sum(
            t for (live, idle, _), t in intervals.items() if live and live + idle > cap
        )
        base = dict(**config, cap=cap, contest_s=contest / 1e6)
        if peak > cap:
            yield dict(**base, region="infeasible")
            continue
        for signal in signals:
            for arm in arms:
                hits, counts, queued = simulate(
                    calls, timeline, ready, cap, arm, signal
                )
                m = metrics(calls, hits, counts)
                if arm == "lru":
                    ref = hits
                    rate = m["miss_pct"]
                    region = "inside" if contest and 5 <= rate <= 60 else "outside"
                uncached = [
                    c.prompt - h * BLOCK for c, h in zip(calls, hits, strict=True)
                ]
                yield dict(
                    **base,
                    region=region,
                    signal=signal,
                    arm=arm,
                    eligible=m["eligible"],
                    miss_pct=m["miss_pct"],
                    mean=m["mean"],
                    second=m["second_mean"],
                    p99=m["p99"],
                    unc99=quantile([uncached[i] for i in returns], 99),
                    all99=quantile(uncached, 99),
                    affected=sum(calls[i].prior > hits[i] for i in returns),
                    better=sum(hits[i] > ref[i] for i in returns),
                    worse=sum(hits[i] < ref[i] for i in returns),
                    useful=counts["useful"],
                    queued_pages=queued,
                )


def run_cell(job):
    split, slots, mix, gaps, extra = job
    if extra:
        return list(
            cell(split, slots, mix, gap_ms=gaps, caps=(8191, 10239), signals=("none",))
        )
    return list(cell(split, slots, mix))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("splits", choices=SPLITS, nargs="+")
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--stress", choices=("wide", "long"))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    slots = (12, 16, 20, 24) if args.stress else SLOTS
    gaps = (500, 6000) if args.stress == "wide" else None
    jobs = [(s, n, args.mixed, gaps, args.stress) for s in args.splits for n in slots]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job, batch in zip(jobs, pool.map(run_cell, jobs), strict=True):
            rows.extend(batch)
            print(job, len(rows), flush=True)
    save(args.output, rows)
