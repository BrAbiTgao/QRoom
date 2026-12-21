import unittest
from itertools import pairwise
from types import SimpleNamespace

from prefix_study import Entry
from queue_cadence import Empirical, arrange, dev_gate, group, simulate
from queue_headroom import queued_suffix


def call(sid, k, start, end, pages, shared=0):
    return Entry(sid, k, start, end, pages, shared, shared, 0, 0, -1, -1, -1, 1, 1, 1)


class TestCadence(unittest.TestCase):
    def test_age_does_not_count_arrived_or_drop_terminals(self):
        data = Empirical(
            [(500, 1), (501, 0.5), (2500, 0.25), (2501, 1), (float("inf"), 0)]
        )
        self.assertEqual(data.stats(500), (4, 2, 0.75))
        self.assertEqual(data.stats(2500), (2, 1, 1))

    def test_time_and_past_gap(self):
        raw = [
            call(1, 0, 0, 500, 4),
            call(1, 1, 1000, 1002, 5, 4),
            call(2, 0, 0, 5000, 3),
        ]
        c, ready = arrange(raw, 2, 77, workers=1)
        self.assertEqual(ready[1] - c[0].end, 500)
        self.assertEqual(group(raw, 0), 0)
        self.assertEqual(group(raw, 1), 2)
        self.assertEqual(sum(r.end - r.start for r in c), 5502)
        ordered = sorted(c, key=lambda r: r.start)
        self.assertTrue(all(a.end <= b.start for a, b in pairwise(ordered)))

    def test_visible_prefix_and_unsupported_future(self):
        raw = [
            call(0, 0, 1, 2, 3),
            call(0, 1, 10, 11, 1, 1),
            call(1, 0, 3, 4, 2),
            call(1, 1, 12, 13, 2, 2),
            call(2, 0, 6, 8, 2),
        ]
        ready = [1, 5, 3, 12, 6]

        def play(arm, hook=None):
            return simulate(raw, ready, [0] * len(raw), 5, None, arm, diagnostic=hook)

        self.assertEqual(play("q-lru")[0], [0, 1, 0, 0, 0])
        self.assertEqual(play("q-lru", queued_suffix)[0], [0, 1, 0, 2, 0])
        raw[0].future = 2000
        self.assertEqual(play("q-lru")[0], [0, 1, 0, 0, 0])
        ready[3] = 5
        hits, entry = play("q-lru")
        self.assertEqual(hits, [0, 1, 0, 2, 0])
        self.assertEqual(entry, hits)
        raw[1].pages = raw[1].shared = 2
        hits, entry = play("q-lru")
        self.assertEqual((entry[1], hits[1]), (2, 1))

    def test_gate_checks_both_measures(self):
        rows = []
        for slots, (m, p) in enumerate([(95, 105), (96, 100), (80, 106), (0, 0)], 1):
            for arm, x, y in (("q-lru", 100 if slots < 4 else 0, 100), ("q-gap", m, p)):
                rows.append(
                    {
                        "arm": arm,
                        "slots": slots,
                        "factor": 1.15,
                        "mean": x,
                        "unc99": y,
                        "group": "dev",
                    }
                )
        self.assertEqual(dev_gate(rows), 1)

    def test_only_unmatched_tail(self):
        idle = {0: SimpleNamespace(pages=3), 1: SimpleNamespace(pages=7)}
        self.assertEqual(queued_suffix(idle, {0: 2}, 1, 4), (0, 1))
        self.assertEqual(queued_suffix(idle, {0: 3}, 1, 4), (1, 4))
