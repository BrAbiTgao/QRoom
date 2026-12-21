"""P11 GPU service matrix. Run with the pinned vLLM Python (aiohttp)."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import secrets
import signal
import subprocess
import time
from contextlib import nullcontext
from itertools import pairwise
from types import SimpleNamespace

import aiohttp

from analyze import events, rid
from eviction import RA_WINDOW_MS
from study import GPU, LAB, PORT, interrupted, ready, start, stop
from traffic import complete, turn_lengths

ARMS = ("lru", "tlru", "rr", "age-tlru", "ra-tlru")
FLOWS = {"A": (0, 101), "B": (64, 303)}
LEVELS = ("low", "mid", "high")


def matrix():
    cells = [(flow, level) for level in LEVELS for flow in FLOWS]
    for i in range(5):
        for flow, level in cells if i % 2 == 0 else reversed(cells):
            shift = (cells.index((flow, level)) + i) % len(ARMS)
            yield f"r{i + 1}-{flow}-{level}", ARMS[shift:] + ARMS[:shift]


def workload(flow, level):
    offset, seed = FLOWS[flow]
    lengths = turn_lengths(
        SimpleNamespace(
            lengths=LAB / "holdout.csv", offset=offset, sessions=14, turns=9, output=16
        )
    )
    rng = random.Random(seed)
    plan = []
    for i, series in enumerate(lengths):
        ms = rng.randrange(3500) if i < 12 else 11200 + (i - 12) * 800
        steps = []
        for t, (delta, output) in enumerate(series):
            if t:
                ms += rng.randint(2000, 3000) if i < 12 else rng.randint(1200, 1600)
            steps.append((ms, 8192 if i == 13 and not t else delta, output))
        plan.append(steps)
    for i in range(16):
        long = level == "high" or (
            level == "mid" and (i % 2 == 0 if flow == "A" else 4 <= i < 12)
        )
        plan.append([(4000 + 1000 * i, 8192 if long else 128, 1)])
    return plan


def pause_probe():
    # The last pre-gap request is long; an interarrival gap can contain GPU work.
    return [[(i * 80, 8192, 1), (15500 + i * 70, 144, 2)] for i in range(5)] + [
        [(16500 + i * 350, 8192, 1)] for i in range(13)
    ]


def digest(seq):
    return hashlib.sha256(json.dumps(seq).encode()).hexdigest()


async def play(
    client, url, plan, seed, path, limit=None, *, relative=False, prepare=False
):
    slots = asyncio.Semaphore(limit) if limit else nullcontext()
    initial = {}
    if prepare:
        # Do not charge the whole group's random token construction to the
        # first arrivals. Generated completions still come from the server.
        for i, steps in enumerate(plan):
            rng = random.Random(1000 * seed + i)
            tokens = [rng.randrange(1000, 30000) for _ in range(steps[0][1])]
            initial[i] = tokens, rng, digest(tokens)
    origin = time.monotonic_ns()
    with path.open("x") as out:

        async def agent(i, steps):
            tokens = []
            salt = f"apc-p11-a{i}"
            rng = random.Random(1000 * seed + i)
            anchor = origin
            for turn, (ms, delta, count) in enumerate(steps):
                due = anchor + ms * 1_000_000
                previous = len(tokens)
                if prepare and turn == 0:
                    tokens, rng, prompt_hash = initial.pop(i)
                else:
                    tokens.extend(rng.randrange(1000, 30000) for _ in range(delta))
                    prompt_hash = digest(tokens)
                await asyncio.sleep(max(0, (due - time.monotonic_ns()) / 1e9))
                async with slots:
                    generated, row = await complete(
                        client,
                        url,
                        f"{salt}-t{turn}",
                        salt,
                        tokens,
                        count,
                        1000 + i * 10 + turn,
                    )
                tokens.extend(generated)
                if relative:
                    anchor = row["end_ns"]
                row.update(
                    turn=turn,
                    previous=previous,
                    planned_ms=ms,
                    due_ns=due,
                    prompt_sha256=prompt_hash,
                )
                out.write(json.dumps(row, separators=(",", ":")) + "\n")
                out.flush()

        await asyncio.gather(*(agent(i, steps) for i, steps in enumerate(plan)))


def validate(path, probe, arm, plan, *, relative=False):
    if probe["arm"] != arm or probe["fallback"] or probe["steps"] <= 0:
        raise ValueError("Wrong or disabled policy")
    expected = {}
    for i, steps in enumerate(plan):
        previous = 0
        for t, (ms, delta, out) in enumerate(steps):
            expected[f"apc-p11-a{i}-t{t}"] = (t, ms, previous, previous + delta, out)
            previous += delta + out
    enq = {rid(k): ts for k, ts, _, _ in probe["enqueue"]}
    admitted = {rid(k): (ts, hit, pre) for k, ts, hit, pre in probe["admit"]}
    if not (
        len(probe["enqueue"]) == len(probe["admit"]) == len(expected)
        and enq.keys() == admitted.keys() == expected.keys()
    ):
        raise ValueError("Admission count, ID or preemption mismatch")
    if arm == "ra-tlru":
        gaps = [b - a for a, b in pairwise(enq.values())]
        if (
            probe["seen"] != len(plan)
            or probe["cold"] != probe["tiers"][0]
            or probe["effective_ns"] != sum(g for g in gaps if g < RA_WINDOW_MS * 10**6)
        ):
            raise ValueError("Identity, tier or clock mismatch")
    ends, hashes, rows = {}, {}, []
    origins = set()
    for r in events(path):
        key = r["rid"]
        t, ms, prev, prompt, output = expected.pop(key)
        a, hit, pre = admitted[key]
        if pre or (t, ms, prev, prompt, output) != tuple(
            r[k] for k in ("turn", "planned_ms", "previous", "prompt", "output")
        ):
            raise ValueError("Workload drift or preemption")
        start_ns = r["start_ns"]
        anchor = r["due_ns"] - ms * 10**6
        if relative and t:
            if anchor != ends.get(r["agent"]):
                raise ValueError("Wrong inter-call delay")
        else:
            origins.add(anchor)
        if not (
            ends.get(r["agent"], 0)
            <= start_ns
            <= enq[key]
            <= a
            <= r["first_ns"]
            <= r["end_ns"]
        ):
            raise ValueError("Invalid timing")
        ends[r["agent"]] = r["end_ns"]
        prior = max(0, prev - 1) // 16 * 16
        if hit != r["api_hit"] or not 0 <= hit <= prior or hit % 16:
            raise ValueError("API/BlockPool hit mismatch")
        if relative:
            on_entry = probe["entry_tokens"][key]
            if not hit <= on_entry <= prior or on_entry % 16:
                raise ValueError("Invalid prefix while queued")
            r["queued_loss"] = on_entry - hit
        hashes[key] = (r["prompt_sha256"], r["output_sha256"])
        rows.append(dict(r, queue_ns=a - enq[key], lost=prior - hit))
    if expected or len(origins) != 1:
        raise ValueError("Incomplete or unaligned client records")
    if (
        relative
        and probe["queued_pages"] is not None
        and sum(r["queued_loss"] for r in rows) != 16 * probe["queued_pages"]
    ):
        raise ValueError("Queue loss accounting mismatch")
    return hashes, rows


def check_gpu():
    data = subprocess.check_output(
        ["nvidia-smi", "-i", GPU, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    )
    pids = data.split()
    if len(pids) != 1:
        raise RuntimeError(f"Expected an exclusive engine on GPU {GPU}, got {pids}")
    return int(pids[0])


async def bench(run, nonce, only, first, extension, relative=False, cohort=False):
    url = f"http://127.0.0.1:{PORT}/v1/completions"
    engine = check_gpu()

    async def watch():
        with (run / "ownership.csv").open("x", buffering=1) as log:
            print("monotonic_ns,pid", file=log)
            while True:
                pid = await asyncio.to_thread(check_gpu)
                print(time.monotonic_ns(), pid, sep=",", file=log)
                if pid != engine:
                    raise RuntimeError("GPU ownership changed")
                await asyncio.sleep(3)

    async with (
        aiohttp.ClientSession(read_bufsize=1048576) as client,
        asyncio.TaskGroup() as group,
    ):
        monitor = group.create_task(watch())

        async def barrier(arm):
            await complete(client, url, "p11boundary", nonce + ":" + arm, [1234], 1)

        for i in range(2):
            await complete(client, url, f"warm{i}", f"warm{i}", [1234] * 4096, 8, 1001)
        cells = [("pause", ("ra-tlru",))] if only == "pause" else list(matrix())
        if extension:
            cells = [(case, job[0]) for case, job in extension.items()]
        if first:
            cells = cells[[c for c, _ in cells].index(first) :]
        n = 0
        for cell, arms in cells:
            if only and only not in ("pause", cell):
                continue
            limit = None
            if extension:
                _, plan, seed, limit = extension[cell]
            elif cell == "pause":
                plan, seed = pause_probe(), 99
            else:
                _, flow, level = cell.split("-")
                plan, seed = workload(flow, level), FLOWS[flow][1]
            folder = run / cell
            folder.mkdir()
            reference = None
            for arm in arms:
                if check_gpu() != engine:
                    raise RuntimeError("GPU ownership changed")
                print(time.strftime("%H:%M:%S"), cell, arm, flush=True)
                await barrier(arm)
                path = folder / f"{arm}.jsonl"
                await play(
                    client,
                    url,
                    plan,
                    seed,
                    path,
                    limit,
                    relative=relative,
                    prepare=cohort,
                )
                await barrier("end")
                n += 1
                snapshots = list(events(run / "engine.jsonl"))
                if len(snapshots) != n:
                    raise ValueError("Missing or duplicate policy snapshot")
                snapshot = snapshots[-1]
                hashes, rows = validate(path, snapshot, arm, plan, relative=relative)
                if reference is not None and hashes != reference:
                    raise ValueError("Input or output differs across paired arms")
                reference = hashes
                with (folder / f"{arm}.json").open("x") as f:
                    json.dump(snapshot, f, separators=(",", ":"))
                print(
                    "verified",
                    len(rows),
                    "requests, tiers:",
                    snapshot["tiers"],
                    flush=True,
                )
            if check_gpu() != engine:
                raise RuntimeError("GPU ownership changed")
            (folder / "complete").touch(exist_ok=False)
        monitor.cancel()


def launch(
    run,
    only=None,
    first=None,
    *,
    extension=None,
    queue_slots=None,
    queue_blocks=8191,
    cohort=False,
    budget=2048,
):
    nonce = secrets.token_hex(24)
    conf = {
        "APC_POLICY": "lru",
        "KV_BLOCKS": "8191",
        "TRACE": "0",
        "BUDGET": str(budget),
        "PORT": str(PORT),
        "GPU": GPU,
    }
    if queue_slots:
        conf.update(
            APC_QUEUE_BENCH="1",
            APC_MAX_SEQS=str(queue_slots),
            KV_BLOCKS=str(queue_blocks),
        )
    if cohort:
        conf["APC_COHORT_BENCH"] = "1"
    with run.with_suffix(".log").open("x") as log:
        proc = start(run, dict(os.environ, **conf, APC_P11_NONCE=nonce), log)
        monitor = None
        try:
            ready(proc)
            with (run / "config.json").open("x") as config:
                json.dump(
                    dict(
                        conf,
                        only=only,
                        first=first,
                        matrix=(
                            [(case, job[0]) for case, job in extension.items()]
                            if extension
                            else list(matrix())
                        ),
                    ),
                    config,
                    indent=2,
                )
            with (run / "gpu.csv").open("x") as samples:
                monitor = subprocess.Popen(
                    [
                        "stdbuf",
                        "-oL",
                        "nvidia-smi",
                        "-i",
                        GPU,
                        "--loop=3",
                        "--format=csv",
                        "--query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,memory.used,utilization.gpu",
                    ],
                    stdout=samples,
                )
                asyncio.run(
                    bench(run, nonce, only, first, extension, bool(queue_slots), cohort)
                )
        finally:
            try:
                if monitor is not None:
                    monitor.terminate()
                    monitor.wait(timeout=15)
            finally:
                stop(proc)
    if "APC fallback:" in run.with_suffix(".log").read_text():
        raise RuntimeError("Policy fallback")
    (run / "complete").touch(exist_ok=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", choices=["pause", *(cell for cell, _ in matrix())])
    group.add_argument("--first", choices=[cell for cell, _ in matrix()])
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum():
        parser.error("Use a new alphanumeric tag")
    signal.signal(signal.SIGTERM, interrupted)
    launch(LAB / "runs" / args.tag, args.only, args.first)
