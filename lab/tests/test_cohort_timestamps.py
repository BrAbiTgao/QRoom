import unittest

from agent_probe import pool
from cohort_timestamps import SIZE, as_ends, batches, describe, gaps


class TimestampTest(unittest.TestCase):
    def test_clip_pairwise_not_shifted_wall_time(self):
        raw = [
            (100, 80, 200, 1, 0, 0),
            (150, 10, 300, 2, 1, 0),
            (200, 20, 400, 3, 1, 0),
        ]
        self.assertEqual(gaps(raw, "end"), [40, 30])
        self.assertEqual(gaps(raw, "start"), [-30, 40])
        normalized = as_ends(raw, "start")
        self.assertEqual([r[0] for r in normalized], [180, 190, 250])
        self.assertEqual(gaps(normalized, "end"), [0, 40])
        self.assertEqual(as_ends(raw, "end"), raw)

    def test_two_intersections_and_paired_work(self):
        items = pool("dev")[:504]
        info = {sid: describe(sid, c) for sid, c in items}
        self.assertEqual(sum(r["gaps"] for r in info.values()), 961)
        self.assertEqual(sum(r["overlaps"] for r in info.values()), 364)
        self.assertEqual(sum(r["nonoverlap"] for r in info.values()), 204)
        self.assertEqual(sum(r["both_6s"] for r in info.values()), 127)
        seen = {}
        for key, group, plan, _ in batches(items, info):
            self.assertEqual(len(plan), SIZE)
            shape = [
                (sid, [(d, y) for _, d, y in seq])
                for (sid, _), seq in zip(group, plan, strict=True)
            ]
            idx = key["cohort"], key["group"]
            self.assertEqual(seen.setdefault(idx, shape), shape)
            clock = key["clock"]
            first = [c[0][0] - (c[0][1] if clock == "end" else 0) for _, c in group]
            for i, ((_, c), seq) in enumerate(zip(group, plan, strict=True)):
                target = round(
                    3000 * (first[i] - min(first)) / (max(first) - min(first))
                )
                self.assertEqual(seq[0][0], target)
                self.assertEqual(
                    [r[0] for r in seq[1:]],
                    [(max(g, 0) + 500) // 1000 for g in gaps(c, clock)],
                )
        self.assertEqual(len(seen), 14 + 5 + 3)
