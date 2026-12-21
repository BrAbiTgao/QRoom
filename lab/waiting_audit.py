"""Check P12 overlap, arrival and victim semantics against the pinned vLLM pool."""

import argparse
import hashlib
import struct
from pathlib import Path

from copilot_audit import physical
from copilot_replay import save
from copilot_trace import events
from waiting_lab import SPLITS, sample, schedule, simulate


def audit(pressure):
    for split in ("A", "B"):
        tasks = sample(split, True)[: 72 if pressure else 32]
        calls, ready = schedule(tasks, 20 if pressure else 16, SPLITS[split][1])
        for arm in ("lru", "rr", "q-lru", "q-rr", "q-auto-base-lru", "q-auto-base-rr"):
            hits, _, queued = simulate(calls, events(calls), ready, 8191, arm, "none")
            if pressure and arm == "lru" and not queued:
                raise ValueError("Expected a queued eviction in the pressure probe")
            actual, _ = physical(calls, 8191, arm, "none", {}, ready=ready)
            if actual != hits:
                i = next(i for i, h in enumerate(actual) if h != hits[i])
                raise ValueError((split, arm, i, hits[i], actual[i]))
            print(split, arm, len(hits), queued, flush=True)
            yield {
                "split": split,
                "arm": arm,
                "calls": len(hits),
                "queued_pages": queued,
                "lost": sum(c.prior - h for c, h in zip(calls, hits)),
                "hits_sha256": hashlib.sha256(
                    struct.pack(f">{len(hits)}I", *hits)
                ).hexdigest(),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--pressure", action="store_true")
    args = p.parse_args()
    save(args.output, list(audit(args.pressure)))
