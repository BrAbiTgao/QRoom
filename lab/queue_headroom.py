"""P13 dev-only diagnostics. Future matches never flow back to the online ranker."""

import argparse
from collections import Counter
from math import ceil
from pathlib import Path

from copilot_replay import save
from copilot_trace import BLOCK, events
from queue_cadence import GROUPS, arrange, group, history, peak, records, simulate
from report import quantile


def queued_suffix(idle, pending, sid, limit):
    # The waiter's measured match at enqueue never grows while it waits.
    for key, c in idle.items():
        if key in pending and c.pages > pending[key]:
            return key, min(limit, c.pages - pending[key])
    return sid, limit


def future_table(calls):
    future = {}
    for i, c in enumerate(calls):
        nxt = calls[i + 1] if i + 1 < len(calls) and calls[i + 1].sid == c.sid else None
        future[c.sid, c.end] = (nxt.shared, nxt.start, i + 1) if nxt else (0, 0, 0)
    return future


def clairvoyant(future):
    # Offline unit-page comparator: unused suffixes, then farthest next lookup.
    def choose(idle, pending, sid, limit):
        for key, c in idle.items():
            spare = c.pages - future[key, c.at][0]
            if spare > 0:
                return key, min(limit, spare)
        return max(idle, key=lambda k: future[k, idle[k].at][1:]), limit

    return choose


def ledger(future, counts):
    def record(idle, pending, sid, limit):
        chain = idle[sid]
        after = max(0, chain.pages - limit)
        useful = max(0, min(chain.pages, future[sid, chain.at][0]) - after)
        if useful:
            free = [k for k in idle if k not in pending]
            if not free:
                counts["all_pending"] += useful
            elif len(free) == 1:
                counts["only_one"] += useful
            else:
                counts["multiple"] += useful
                if any(
                    idle[k].pages > future[k, idle[k].at][0] for k in free if k != sid
                ):
                    counts["alternative_suffix_present"] += useful
        return sid, limit

    return record


def audit(raw, seed, train):
    groups = [group(raw, i) for i in range(len(raw))]
    for slots in (16, 32):
        calls, at = arrange(raw, slots, seed)
        high = peak(calls, events(calls))
        future = future_table(calls)
        for factor in (1.15, 1.5):
            cap = ceil(high * factor)
            counts = Counter()
            for name, hook in [
                ("q-lru", ledger(future, counts)),
                ("q-gap", None),
                ("q-match", queued_suffix),
                ("offline", clairvoyant(future)),
            ]:
                hits, entry = simulate(
                    calls,
                    at,
                    groups,
                    cap,
                    train,
                    "q-gap" if name == "q-gap" else "q-lru",
                    diagnostic=hook,
                )
                loss = [
                    c.shared - h for c, h in zip(calls, hits, strict=True) if c.shared
                ]
                if name == "q-lru":
                    if sum(loss) != sum(
                        counts[k] for k in ("all_pending", "only_one", "multiple")
                    ):
                        raise ValueError("Victim ledger does not balance")
                    if counts["all_pending"] != sum(
                        e - h for e, h in zip(entry, hits, strict=True)
                    ):
                        raise ValueError(
                            "Pending victim count does not match the queue loss"
                        )
                    if hits != simulate(calls, at, groups, cap, None, "q-lru")[0]:
                        raise ValueError("Scorer affected Q-LRU")
                    reference = hits
                delta = [h - r for h, r in zip(hits, reference, strict=True)]
                yield {
                    "slots": slots,
                    "factor": factor,
                    "capacity": cap,
                    "arm": name,
                    "eligible": len(loss),
                    "lost_pages": sum(loss),
                    "saved_pages": sum(max(v, 0) for v in delta),
                    "extra_pages": sum(max(-v, 0) for v in delta),
                    "mean": BLOCK * sum(loss) / len(loss),
                    "affected": sum(v > 0 for v in loss),
                    "p99": BLOCK * quantile(loss, 99),
                    "unc99": BLOCK
                    * quantile(
                        [
                            c.pages - h
                            for c, h in zip(calls, hits, strict=True)
                            if c.shared
                        ],
                        99,
                    ),
                    **(
                        {
                            k: counts[k]
                            for k in (
                                "all_pending",
                                "only_one",
                                "multiple",
                                "alternative_suffix_present",
                            )
                        }
                        if name == "q-lru"
                        else {}
                    ),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    index, n, seed = GROUPS["dev"]
    save(
        args.output,
        list(
            audit([c for c in records(index) if c.sid < n], seed, history(records(0)))
        ),
    )
