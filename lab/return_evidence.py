"""Count observed continuations. Read only structural metadata, publish aggregates."""

import argparse
import csv
import gzip
import hashlib
import tarfile
from collections import Counter
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import msgspec
from eviction import RA_WINDOW_MS

LAB = Path(__file__).resolve().parent
# GitHub release Azure/AzurePublicDataset, tag ghcp-coding-agent-2026.
ARCHIVES = {
    "2026-06-01": "cacad69f23d3c87ac54d788fec3f8e9c84df82c0cc9638d693340423c14e68e9",
    "2026-06-06": "9546e3fd156d379e2420b8a0ada496ff507cf74aab32b9fc97bd1b6b353fa182",
}


class Tokens(msgspec.Struct):
    prompt: int | None = None
    completion: int | None = None


class Call(msgspec.Struct):
    timestamp: str
    result: str | None
    model: str | None
    tokens: Tokens | None = None
    duration_ms: float | None = None


class Turn(msgspec.Struct):
    llm_calls: list[Call]


class Session(msgspec.Struct):
    session_id: str
    turns: list[Turn]


def sessions(folder, date, *, sha256=None):
    path = folder / f"date.{date}.tar.gz"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != (sha256 or ARCHIVES[date]):
            raise ValueError(f"Unexpected archive: {path}")
    decoder = msgspec.json.Decoder(Session)
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".jsonl.gz"):
                with gzip.GzipFile(fileobj=tar.extractfile(member)) as lines:
                    for line in lines:
                        yield decoder.decode(line)


def counts(source, unit, hist):
    total = sum(hist.values())
    reached = total - hist[0]
    for k in range(1, max(hist) + 1):
        continued = reached - hist[k]
        yield {
            "source": source,
            "unit": unit,
            "records": total,
            "k": k,
            "at_risk": reached,
            "next": continued,
            "next_pct": round(100 * continued / reached, 5),
        }
        reached = continued


def plausible(a, b):
    # A necessary length test only: tokens and prefix hashes are unavailable.
    if not a.model or not b.model or not a.tokens or not b.tokens:
        return None
    p, c, q = a.tokens.prompt, a.tokens.completion, b.tokens.prompt
    if p is None or c is None or q is None or p + c - 1 < 16:
        return None
    return a.model == b.model and q > (p + c - 1) // 16 * 16


def production(source, stream):
    seen = set()
    hist = Counter()
    turns = Counter()
    eligible = Counter()
    possible = Counter()
    unknown = Counter()
    at_risk = Counter()
    soon = Counter()
    window = timedelta(milliseconds=RA_WINDOW_MS)
    for s in stream:
        if s.session_id in seen:
            raise ValueError("Repeated session in date partition")
        seen.add(s.session_id)
        calls = []
        for t in s.turns:
            successful = [c for c in t.llm_calls if c.result == "Success"]
            turns[len(successful)] += 1
            calls.extend(successful)
        calls.sort(key=lambda c: c.timestamp)
        hist[len(calls)] += 1
        # Timestamp-to-timestamp sensitivity only, not release-to-enqueue time.
        for k in (1, 2, 8):
            if len(calls) < k:
                continue
            gap = None
            if len(calls) > k:
                gap = datetime.fromisoformat(
                    calls[k].timestamp
                ) - datetime.fromisoformat(calls[k - 1].timestamp)
            for seconds in (1, 8):
                age = timedelta(seconds=seconds)
                if gap is None or gap > age:
                    at_risk[k, seconds] += 1
                    if gap is not None and gap <= age + window:
                        soon[k, seconds] += 1
        for k, (a, b) in enumerate(pairwise(calls), 1):
            compatible = plausible(a, b)
            if compatible is None:
                unknown[k] += 1
            else:
                eligible[k] += 1
                possible[k] += int(compatible)
    stats = list(counts(source, "session", hist)) + list(
        counts(source, "user_turn", turns)
    )
    check = []
    for r in stats:
        if r["unit"] != "session":
            continue
        k = r["k"]
        if eligible[k] + unknown[k] != r["next"]:
            raise ValueError("Bad continuation count")
        check.append(
            {
                "source": source,
                "k": k,
                "at_risk": r["at_risk"],
                "next": r["next"],
                "testable": eligible[k],
                "unknown": unknown[k],
                "compatible": possible[k],
            }
        )
    waiting = [
        {
            "source": source,
            "k": k,
            "elapsed_s": s,
            "window_ms": RA_WINDOW_MS,
            "at_risk": n,
            "next_in_window": soon[k, s],
            "pct": round(100 * soon[k, s] / n, 5),
        }
        for (k, s), n in sorted(at_risk.items())
    ]
    return stats, check, waiting


def original():
    lengths = {}
    for name in ("lengths.csv", "holdout.csv"):
        with (LAB / name).open() as f:
            for r in csv.DictReader(f):
                k = int(r["trajectory"])
                if lengths.get(k, 0) != int(r["turn"]):
                    raise ValueError("Duplicated or truncated trajectory")
                lengths[k] = int(r["turn"]) + 1
    return list(counts("SWE", "trajectory", Counter(lengths.values())))


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archives", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True)
    all_counts = original()
    all_checks = []
    waiting = []
    for day in ARCHIVES:
        stats, check, age = production(day, sessions(args.archives, day))
        waiting.extend(age)
        all_counts.extend(stats)
        all_checks.extend(check)
        print(day, stats[:2], flush=True)
    save(args.output / "continuation.csv", all_counts)
    save(args.output / "compatibility.csv", all_checks)
    save(args.output / "elapsed.csv", waiting)


if __name__ == "__main__":
    main()
