import random
import unittest

from return_lane import ReturnLane


class TestReturnLane(unittest.TestCase):
    def test_two_promotions_require_a_head(self):
        lane = ReturnLane(12, spacing=1, burst=2)
        for k in range(8):
            lane.enqueue(k)
        order = []
        while lane.waiting:
            k = lane.choose(lambda _: 8192, lambda i: 0 if i < 3 else 7904)
            order.append(k)
            lane.admit(k)
        self.assertEqual(order, [3, 4, 0, 5, 6, 1, 7, 2])
        self.assertEqual(lane.peak, 5)

    def test_residual_not_prefix_or_identity(self):
        lane = ReturnLane(2)
        for i in range(5):
            lane.enqueue(i)
        prompts = [8000, 14000, 100, 6000, 16000]
        hits = [0, 10000, 0, 4000, 15000]

        def choose():
            return lane.choose(prompts.__getitem__, hits.__getitem__)

        self.assertEqual(choose(), 3)
        self.assertEqual(lane.peak, 0)
        # A failed admission must not spend the bypass budget. Re-probe the
        # prefix next step: an idle tail may have been recycled since then.
        hits[3] = 0
        self.assertEqual(choose(), 4)
        hits[0] = 6000
        self.assertEqual(choose(), 0)

    def test_finite_even_when_hot_stream_does_not_stop(self):
        lane = ReturnLane(8)
        lane.enqueue(0)
        for i in range(1, 20):
            lane.enqueue(i)
            k = lane.choose(lambda _: 8192, lambda key: 8000 if key else 0)
            lane.admit(k)
            if k == 0:
                break
        self.assertEqual(i, 9)
        self.assertEqual(lane.peak, 8)
        self.assertEqual(lane.promoted, 8)

    def test_sliding_window(self):
        lane = ReturnLane(1, window=2)
        for i in (0, 1, 2, 3):
            lane.enqueue(i)

        def pick():
            return lane.choose(lambda _: 4096, lambda k: 3072 if k > 1 else 0)

        self.assertEqual(pick(), 0)
        lane.admit(0)
        self.assertEqual(pick(), 2)
        lane.admit(2)
        self.assertEqual(pick(), 1)

    def test_reconstruct_limits(self):
        from return_probe import overtakes

        snap = {
            "arm": "q-pace",
            "enqueue": [(i,) for i in range(6)],
            "admit": [(i,) for i in (2, 3, 0, 4, 5, 1)],
        }
        self.assertEqual(overtakes(snap), (4, 4))
        snap["admit"] = [(i,) for i in (2, 3, 4, 0, 1, 5)]
        with self.assertRaisesRegex(ValueError, "Pacing"):
            overtakes(snap)

    def test_arrival_intervention_only_changes_first_time(self):
        from return_probe import matrix

        source = matrix("arrival")
        for x, y in zip(source["burst"][1], source["spread"][1], strict=True):
            self.assertEqual(x[1:], y[1:])
            self.assertEqual(x[0][1:], y[0][1:])
            self.assertEqual(6 * x[0][0], y[0][0])

    def test_overlap_updates_history_and_retires_at_end(self):
        from return_probe import overlap

        rows = [
            {"rid": "a1", "agent": "a", "prompt": 60},
            {"rid": "b1", "agent": "b", "prompt": 80},
            {"rid": "a2", "agent": "a", "prompt": 70},
            {"rid": "c1", "agent": "c", "prompt": 50},
        ]
        admit = {"a1": 1, "b1": 2, "a2": 3, "c1": 4}
        last_end = {"a": 4, "b": 6, "c": 7}
        self.assertEqual(overlap(rows, admit, last_end), (2, 150))

    def test_trace_accounting(self):
        rng = random.Random(11)
        for limit in (0, 1, 4, 8):
            lane = ReturnLane(limit)
            order = []
            for i in range(240):
                lane.enqueue(i)
                if i > 18:
                    k = lane.choose(
                        lambda _: 6000, lambda _: rng.choice([0, 4000, 5000])
                    )
                    lane.admit(k)
                    order.append(k)
            for k in list(lane.waiting):
                lane.admit(k)
                order.append(k)
            observed = max(sum(x > v for x in order[:i]) for i, v in enumerate(order))
            self.assertEqual(lane.peak, observed)
            self.assertLessEqual(observed, limit)
            self.assertEqual(sorted(order), list(range(240)))
