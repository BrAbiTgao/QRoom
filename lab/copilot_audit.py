"""Physical CPU cross-check of the count model on overlapping private chains."""

import argparse
import hashlib
import struct
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from types import SimpleNamespace

from copilot_replay import COMPARISONS, fit, replay, save, test_groups
from copilot_trace import BLOCK, events, labels, score, trace
from eviction import RA_WINDOW_MS, RATLRU, TailPolicy


class SurvivalPolicy(TailPolicy):
    """Research-only: compare at eviction time, debit no T-LRU credits."""

    def __init__(self, clock, table, calls, age_only):
        super().__init__("tlru", BLOCK, budget=0, now_ns=clock)
        self.table = table
        self.calls = calls
        self.age_only = age_only
        self.origin = {}

    def _young_root(self):
        def key(root):
            c = self.calls[self.origin[root]]
            return score(
                self.table,
                () if self.age_only else c.features,
                self.now_ns() // 1000 - c.end,
            )

        return max(self.chains, key=key)


def physical(calls, capacity, arm, mode, table, *, purge=False, ready=None):
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    from waiting_policy import WaitingPolicy

    pool = BlockPool(capacity + 1, True, BLOCK)
    manager = FullAttentionManager.config()
    now = 0

    def clock():
        return now * 1000

    hook = None
    if arm in WaitingPolicy.ARMS:
        if ready is None:
            raise ValueError("Expected enqueue events")
        hook = WaitingPolicy(arm, now_ns=clock)
    elif arm in ("lri", "age-survival"):
        hook = SurvivalPolicy(clock, table, calls, arm == "age-survival")
    elif arm == "ra-tlru":
        hook = RATLRU(now_ns=clock)
    elif arm == "age-tlru":
        hook = TailPolicy(
            arm, BLOCK, horizon=RA_WINDOW_MS, clock_kind="time", now_ns=clock
        )
    elif arm != "lru":
        hook = TailPolicy(arm, BLOCK)
    if hook:
        hook.attach(pool)

    def touch(keys, limit):
        (blocks,), hit = FullAttentionManager.find_longest_cache_hit(
            keys, limit, [0], pool, BLOCK, manager, BLOCK
        )
        if hit != len(blocks) * BLOCK:
            raise ValueError("Inconsistent hit length")
        pool.touch(blocks)
        return blocks

    def discard(old_keys):
        stale = touch(old_keys, len(old_keys) * BLOCK)
        pool.evict_blocks({b.block_id for b in stale})
        pool.free_blocks(reversed(stale))

    terminal, reuse = labels(calls)
    active = {}
    versions = defaultdict(dict)
    hits = [0] * len(calls)
    live = 0
    pointer = 0

    def key(idx):
        return make_block_hash_with_group_id(struct.pack(">QQ", calls[idx].root, 0), 0)

    for stamp, arrival, i in events(calls):
        while ready and pointer < len(ready) and ready[pointer][0] <= stamp:
            now, idx = ready[pointer]
            if isinstance(hook, WaitingPolicy):
                hook.enqueue(key(idx))
            elif isinstance(hook, RATLRU):
                hook.arrival(clock())
            pointer += 1
        now = stamp
        pool.new_step_starts()
        c = calls[i]
        keys = versions[c.sid].setdefault(c.root, [])
        if arrival:
            if isinstance(hook, WaitingPolicy):
                hook.admit(key(i))
            elif isinstance(hook, RATLRU) and ready is None:
                hook.arrival(clock())
            if purge and c.k and not c.prior:
                discard(versions[c.sid].pop(calls[i - 1].root))
            keys.extend(struct.pack(">QQ", c.root, j) for j in range(len(keys), c.full))
            blocks = touch(keys, c.prompt - 1)
            hits[i] = len(blocks)
            while len(blocks) < c.prompt_pages:
                blocks.extend(
                    pool.get_new_blocks(min(128, c.prompt_pages - len(blocks)))
                )
            live += len(blocks)
            active[i] = blocks
        else:
            blocks = active.pop(i)
            live -= len(blocks)
            while len(blocks) < c.demand:
                blocks.extend(pool.get_new_blocks(1))
            if any(b.ref_cnt != 1 for b in blocks):
                raise ValueError("Shared or unpinned live block")
            pool.cache_full_blocks(
                SimpleNamespace(block_hashes=keys), blocks, hits[i], c.full, BLOCK, 0
            )
            if mode == "end" and i in terminal:
                # Older versions of this session may still own hash entries.
                for root, old_keys in versions[c.sid].items():
                    if root != c.root:
                        discard(old_keys)
            if (mode == "end" and i in terminal) or (
                mode == "last-use" and i not in reuse
            ):
                pool.evict_blocks({b.block_id for b in blocks})
            if isinstance(hook, SurvivalPolicy):
                hook.origin[blocks[0].block_id] = i
            pool.free_blocks(reversed(blocks))
            if i in terminal:
                del versions[c.sid]
        if pool.get_num_free_blocks() != capacity - live or (hook and hook.disabled):
            raise ValueError(
                f"Physical pool drift or fallback: {i}, {getattr(hook, 'disabled', None)}"
            )
    if active or (mode != "none" and len(pool.cached_block_hash_to_block)):
        raise ValueError("Unreleased calls or obsolete hashes after terminal cleanup")
    if isinstance(hook, WaitingPolicy) and hook.pending:
        raise ValueError("Unadmitted request")
    return hits, getattr(hook, "tier_blocks", None)


@cache
def scenario(folder, group, n):
    return trace(test_groups(folder)[group], n)[0]


def audit(job):
    folder, group, arm, mode, n, capacity, purge = job
    table = fit(folder, "start")
    calls = scenario(folder, group, n)
    observed, tiers = physical(calls, capacity, arm, mode, table, purge=purge)
    expected, counts = replay(
        calls, events(calls), capacity, arm, mode, table, purge=purge
    )
    if observed != expected:
        first = next(
            i for i, (x, y) in enumerate(zip(observed, expected, strict=True)) if x != y
        )
        raise ValueError((job, first, observed[first], expected[first]))
    if tiers is not None and tiers != [counts[f"tier{i}"] for i in range(1, 6)]:
        raise ValueError("RA tier mismatch")
    print(group, arm, mode, n, capacity, purge, len(observed), flush=True)
    return {
        "group": group,
        "policy": arm,
        "signal": mode,
        "sessions": n,
        "capacity": capacity,
        "purge": "on-change" if purge else "none",
        "checked": len(observed),
        "hits_sha256": hashlib.sha256(
            struct.pack(f">{len(observed)}I", *observed)
        ).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--check-change",
        action="store_true",
        help="Cross-check LRU and LRI-lite with and without on-change cleanup at 6,143 pages",
    )
    args = p.parse_args()
    if args.check_change:
        jobs = [
            (args.folder, g, a, "none", 1000, 6143, purge)
            for g in ("A", "B")
            for a in ("lru", "lri")
            for purge in (False, True)
        ]
    else:
        jobs = [
            (args.folder, g, a, m, 125, 2559, False)
            for g in ("A", "B")
            for a, m in COMPARISONS
        ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        save(args.output, list(pool.map(audit, jobs)))
