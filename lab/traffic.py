"""Stream deterministic, isolated multi-turn sessions to the local vLLM server."""

import argparse
import asyncio
import csv
import hashlib
import json
import random
import time
from itertools import pairwise
from pathlib import Path

import aiohttp


async def complete(client, url, rid, agent, prompt, output, forced=None):
    payload = json.dumps(
        {
            "model": "apc-qwen",
            "request_id": rid,
            "cache_salt": agent,
            "prompt": prompt,
            "max_tokens": output,
            "ignore_eos": True,
            "temperature": 0,
            "return_token_ids": True,
            "stream": True,
            "stream_options": {"include_usage": True},
            **({"allowed_token_ids": [forced]} if forced is not None else {}),
        }
    )
    tokens = []
    first = None
    arrivals = []
    usage = None
    done = False
    start = time.monotonic_ns()
    async with client.post(
        url, data=payload, headers={"Content-Type": "application/json"}
    ) as resp:
        if resp.status != 200:
            raise RuntimeError((resp.status, (await resp.text())[:512]))
        async for line in resp.content:
            if not line.startswith(b"data:"):
                continue
            now = time.monotonic_ns()
            body = line[5:].strip()
            if body == b"[DONE]":
                done = True
                break
            chunk = json.loads(body)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            usage = chunk.get("usage") or usage
            for choice in chunk["choices"]:
                ids = choice.get("token_ids")
                if ids:
                    first = first or now
                    arrivals.append(now)
                    tokens.extend(ids)
    end = time.monotonic_ns()
    if (
        not done
        or not usage
        or first is None
        or len(tokens) != output
        or (forced is not None and tokens != [forced] * output)
        or usage["prompt_tokens"] != len(prompt)
        or usage["completion_tokens"] != output
    ):
        raise ValueError(f"Invalid stream: {rid} {len(tokens)} tokens, {usage=}")
    detail = usage.get("prompt_tokens_details") or {}
    return tokens, {
        "rid": rid,
        "agent": agent,
        "start_ns": start,
        "first_ns": first,
        "end_ns": end,
        "prompt": len(prompt),
        "output": output,
        "api_hit": detail.get("cached_tokens"),
        "stream_events": len(arrivals),
        "max_gap_ms": round(
            max((b - a for a, b in pairwise(arrivals)), default=0) / 1e6, 3
        ),
        "output_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }


def turn_lengths(args):
    if not args.lengths:
        fixed = [(args.initial, args.output)] + [(args.append, args.output)] * (
            args.turns - 1
        )
        return [fixed] * args.sessions
    sessions = {}
    with args.lengths.open() as f:
        for row in csv.DictReader(f):
            series = sessions.setdefault(row["trajectory"], [])
            if len(series) != int(row["turn"]):
                raise ValueError("Missing or reordered turn")
            series.append(
                (
                    (int(row["input_delta"]) + 7) // 8,
                    min(args.output, (int(row["output"]) + 7) // 8),
                )
            )
    runs = [s[: args.turns] for s in sessions.values() if len(s) >= args.turns]
    if len(runs) < args.offset + args.sessions:
        raise ValueError("Not enough trajectories")
    return runs[args.offset : args.offset + args.sessions]


def deadlines(seed, sessions, turns):
    """Independent planned starts, in milliseconds from one common origin."""
    rng = random.Random(seed)
    plan = []
    for _ in range(sessions):
        times = [rng.randrange(14000)]
        for _ in range(turns - 1):
            times.append(times[-1] + rng.randint(6000, 14000))
        plan.append(times)
    return plan


async def run(args):
    order = random.Random(args.seed)
    lengths = turn_lengths(args)
    if any(sum(a + b for a, b in s) > 32768 for s in lengths):
        raise ValueError("Trajectory exceeds the server context limit")
    histories = [[] for _ in range(args.sessions)]
    rng = [random.Random(args.seed * 1000 + i) for i in range(args.sessions)]
    url = f"http://127.0.0.1:{args.port}/v1/completions"
    path = args.run / f"{args.name}.jsonl"
    async with aiohttp.ClientSession(read_bufsize=1048576) as client:
        with path.open("x") as f:

            async def send(i, turn, due=None):
                previous = len(histories[i])
                delta, output = lengths[i][turn]
                histories[i].extend(rng[i].randrange(1000, 30000) for _ in range(delta))
                agent = f"apc-{args.name}-a{i}"
                rid = f"{agent}-t{turn}"
                forced = 1000 + i * args.turns + turn if args.fixed else None
                tokens, row = await complete(
                    client, url, rid, agent, histories[i], output, forced
                )
                if args.fixed:
                    row["prompt_sha256"] = hashlib.sha256(
                        json.dumps(histories[i]).encode()
                    ).hexdigest()
                if due is not None:
                    row.update(due_ns=due, planned_ms=plan[i][turn])
                histories[i].extend(tokens)
                row.update(case=args.name, turn=turn, previous=previous, seed=args.seed)
                f.write(json.dumps(row) + "\n")
                f.flush()

            if args.paced:
                plan = deadlines(args.seed, args.sessions, args.turns)
                origin = time.monotonic_ns()

                async def agent_loop(i):
                    # An overrun can delay the same agent, never other agents.
                    for turn, ms in enumerate(plan[i]):
                        due = origin + ms * 1_000_000
                        await asyncio.sleep(max(0, (due - time.monotonic_ns()) / 1e9))
                        await send(i, turn, due)

                await asyncio.gather(*(agent_loop(i) for i in range(args.sessions)))
                return

            for turn in range(args.turns):
                indices = list(range(args.sessions))
                order.shuffle(indices)
                for j in range(0, len(indices), args.concurrency):
                    await asyncio.gather(
                        *(send(i, turn) for i in indices[j : j + args.concurrency])
                    )
                print(
                    f"{args.name}: round {turn + 1}/{args.turns} complete", flush=True
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("name")
    p.add_argument("--port", type=int, default=18056)
    p.add_argument("--sessions", type=int, default=16)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--turns", type=int, default=5)
    p.add_argument("--initial", type=int, default=8192)
    p.add_argument("--append", type=int, default=128)
    p.add_argument("--output", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--paced", action="store_true")
    p.add_argument(
        "--fixed", action="store_true", help="Constrain output IDs for replay"
    )
    p.add_argument("--offset", type=int, default=0, help="Skip eligible trajectories")
    p.add_argument(
        "--lengths",
        type=Path,
        help="Use scaled trace lengths; --output caps generation",
    )
    args = p.parse_args()
    if (
        not args.name.isalnum()
        or args.offset < 0
        or (args.offset and not args.lengths)
        or min(
            args.sessions,
            args.concurrency,
            args.turns,
            args.initial,
            args.append,
            args.output,
        )
        < 1
    ):
        p.error("Use an alphanumeric name and positive counts")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
