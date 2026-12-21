import unittest
from importlib.util import find_spec
from types import SimpleNamespace

from copilot_audit import physical
from copilot_trace import Call, events
from waiting_lab import ARMS, SPLITS, lengths, sample, schedule, simulate
from waiting_policy import WaitingPolicy


def blocks(root, n):
    return [
        SimpleNamespace(
            block_id=root * 1000 + i,
            block_hash=(root, i),
            block_hash_num_tokens=(i + 1) * 16,
            ref_cnt=0,
            prev_free_block=True,
            next_free_block=True,
        )
        for i in reversed(range(n))
    ]


class TestQueue(unittest.TestCase):
    def test_skip_only_after_enqueue_and_never_pin(self):
        q = WaitingPolicy("q-lru")
        for i in (1, 2, 3):
            q.register(blocks(i, 3))
        q.enqueue((1, 0))
        self.assertEqual(q.select(1)[0].block_hash, (2, 2))
        self.assertEqual(q.skipped_pages, 1)
        q.enqueue((2, 0))
        q.enqueue((3, 0))
        self.assertEqual(q.select(1)[0].block_hash, (1, 2))
        self.assertEqual(q.queued_pages, 1)
        q.admit((1, 0))
        self.assertEqual(q.select(1)[0].block_hash, (1, 1))
        self.assertEqual(q.queued_pages, 1)
        q._clear()
        self.assertFalse(q.pending or q.chains or q.recent)

    def test_soft_floor_and_expiry(self):
        now = 0
        q = WaitingPolicy("q-auto-base-rr", now_ns=lambda: now)
        q.register(blocks(1, 64))
        now = 10**9
        q.register(blocks(2, 160))
        self.assertEqual([b.block_hash[0] for b in q.select(33)], [2] * 32 + [1])
        now = 15 * 10**9
        self.assertEqual(q.select(1)[0].block_hash, (1, 62))
        self.assertEqual(q.aged_blocks, 1)
        q.enqueue((1, 0))
        self.assertEqual(q.select(1)[0].block_hash, (2, 127))

    def test_return_observed_after_full_eviction(self):
        now = 0
        q = WaitingPolicy("q-auto-base-rr", now_ns=lambda: now)
        for i in range(8):
            q.register(blocks(i, 1))
            q.select(1)
            now += 2 * 10**9
            q.enqueue((i, 0))
            q.admit((i, 0))
        self.assertEqual(q.horizon_us, 2100000)
        for i in range(1100):
            q.register(blocks(i, 1))
            q.select(1)
        self.assertEqual(len(q.recent), 1024)
        self.assertFalse(q.times)
        q.enqueue((0, 0))
        with self.assertLogs("eviction", "WARNING"):
            q.enqueue((0, 0))
        self.assertIsNotNone(q.disabled)
        self.assertFalse(q.pending)

    def test_fcfs_and_unseen_waiters(self):
        # After the first release, two unrelated requests need pages
        # before the first chain is re-submitted. A future turn must not pin it.
        tasks = [[(16, 1), (15, 1)], [(16, 1)], [(16, 1)]]
        c, r = schedule(tasks, 3, 2, 1, (3000, 3000))
        self.assertEqual([i for _, i in r], [0, 3, 2, 1])
        for policy in ("lru", "q-lru"):
            h, _, q = simulate(c, events(c), r, 2, policy, "none")
            self.assertEqual(q, 0)
            self.assertEqual(h[1], 0)

    def test_groups(self):
        for src, k in (("swe", 1), ("wild", 2)):
            data = lengths(src)
            ids = [
                i
                for start, _ in SPLITS.values()
                for i, _ in data[k * start : k * (start + 96)]
            ]
            self.assertEqual(len(set(ids)), 288 * k)
        self.assertEqual(len(sample("C", True)), 3 * (len(lengths("swe")) - 288))

    def test_move_only_enqueue_across_eviction(self):
        # A, B fill two pages. C must evict one before A is admitted again.
        calls = [
            Call(0, 0, 0, 1, 2, 16, 16, 1, 0, ()),
            Call(0, 1, 0, 8, 9, 32, 32, 2, 1, ()),
            Call(1, 0, 2, 3, 4, 16, 16, 1, 0, ()),
            Call(2, 0, 3, 5, 6, 16, 16, 1, 0, ()),
        ]
        for arm, at, hit, loss in [
            ("lru", 4, 0, 1),
            ("q-lru", 4, 1, 0),
            ("q-lru", 7, 0, 0),
        ]:
            ready = sorted([(1, 0), (3, 2), (5, 3), (at, 1)])
            hits, _, queued = simulate(calls, events(calls), ready, 2, arm, "none")
            self.assertEqual((hits[1], queued), (hit, loss))

    def test_broad_gap_guard(self):
        tasks = [
            [(2048 + i * 16, 8), (112, 9), (144, 3), (720, 5), (512, 1), (73, 5)]
            for i in range(36)
        ]
        calls, ready = schedule(tasks, 8, 18, 2, None)

        def hits(name):
            return simulate(calls, events(calls), ready, 1280, name, "none")[0]

        self.assertNotEqual(hits("q-bulk-base-rr"), hits("q-lru"))
        self.assertEqual(hits("q-guard-bulk-base-rr"), hits("q-lru"))

    @unittest.skipUnless(find_spec("vllm"), "requires the vLLM BlockPool")
    def test_blockpool(self):
        tasks = [[(2048 + i * 16, 8), (112, 9), (144, 3), (720, 5)] for i in range(16)]
        c, r = schedule(tasks, 12, 18, 2, (10, 90))
        for arm in ARMS:
            for mode in ("none", "end"):
                h, _, _ = simulate(c, events(c), r, 960, arm, mode)
                actual, _ = physical(c, 960, arm, mode, {}, ready=r)
                self.assertEqual(h, actual, (arm, mode))
