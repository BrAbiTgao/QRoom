import unittest

from agent_lane import AgentLane, choose
from agent_probe import matrix, pool
from agent_report import decisions, gates
from agent_screen import exposure, simulate
from working_lane import LIMIT


class TestAgent(unittest.TestCase):
    def test_across_turns_and_uncommitted_picks(self):
        clock = 0
        lane = AgentLane(100, clock=lambda: clock)
        # Under pressure, only the hard barrier stops a stream of hits.
        owner = object()
        for turn in range(2):
            key = ("pending", turn)
            lane.enqueue(key, owner)
            for i in range(6):
                hot = turn, i
                lane.enqueue(hot, object())
                clock += 1
                for _ in range(2):
                    self.assertEqual(
                        lane.select(
                            lambda _: 100,
                            lambda k, chosen=hot: 90 if k == chosen else 0,
                            0,
                        ),
                        hot,
                    )
                    self.assertEqual(lane.waiting[key], i)
                lane.admit(hot)
            clock += 1
            lane.admit(key)
        self.assertEqual(lane.history[owner], (14, LIMIT))
        lane.enqueue("head", object())
        lane.enqueue("next", owner)
        lane.enqueue("jump", object())
        self.assertEqual(
            lane.select(lambda _: 100, lambda k: 90 if k == "jump" else 0, 0), "head"
        )
        lane.admit("head")
        self.assertEqual(
            lane.select(lambda _: 100, lambda k: 90 if k == "jump" else 0, 0), "next"
        )
        with self.assertRaises(ValueError):
            lane.enqueue("concurrent", owner)

    def test_credit_changes_close_hits_but_is_capped(self):
        old = (9000, 4000, 0, 0, 100_000_000_000, 0)
        new = (9000, 6000, 0, 0, 0, 0)
        self.assertEqual(choose([old, new], 2, 0, "q-agent"), 0)
        self.assertEqual(choose([old, new], 2, 0, "q-release"), 1)
        self.assertEqual(choose([old, (9000, 6100, 0, 0, 0, 0)], 2, 0, "q-agent"), 1)

    def test_staggered_release_and_pressure_guards(self):
        hot = (5000, 4800, 10, 0, 0, 0)
        for passes, threshold in [(6, 3), (8, 2), (11, 1)]:
            pair = [(6000, 0, 20, passes, 0, 0), hot]
            self.assertEqual(choose(pair, 1, threshold, "q-agent"), 0)
            self.assertEqual(choose(pair, 1, threshold - 1, "q-agent"), 1)
            self.assertEqual(choose(pair, 1.01, threshold, "q-agent"), 1)
            self.assertEqual(choose(pair + [hot], 1, threshold, "q-agent"), 1)
            self.assertEqual(choose(pair, 1, threshold, "q-credit"), 1)
            pair[1] = (5000, 4800, 10, 0, 11, 0)
            self.assertEqual(choose(pair, 1, threshold, "q-agent"), 1)

    def test_multiple_passes_are_not_multiple_rounds(self):
        def count(xs):
            return exposure(
                [{"call": i, "passed_by": x, "queue_s": 0} for i, x in enumerate(xs)]
            )

        self.assertFalse(count([12, 0])["repeated"])
        self.assertTrue(count([1, 0, 1])["repeated"])
        self.assertFalse(count([5, 8])["severe"])
        self.assertTrue(count([6, 6])["severe"])
        self.assertFalse(count([6, 6])["over12"])
        self.assertTrue(count([12, 12])["twice12"])

    def test_tampered_cross_call_debt_fails_reconstruction(self):
        a, b, c = "apc-p11-a0-t0", "apc-p11-a1-t0", "apc-p11-a0-t1"
        snap = {
            "enqueue": [(a, 1), (b, 5), (c, 6)],
            "admit": [(a, 4, 0, 0), (c, 9, 32, 0), (b, 10, 0, 0)],
            "entry_tokens": {a: 0, b: 0, c: 32},
            "decisions": [
                [c, 8, 0, 150, [[50, 0, 3, 0, 0, 0], [100, 32, 2, 0, 3, 0]], 1]
            ],
        }
        rows = [
            {
                "sid": i,
                "prompt": q,
                "passed_by": i,
                "admit_hit": hit,
                "case": "X1",
                "call": t,
                "admit_rank": idx,
            }
            for idx, (i, q, t, hit) in enumerate(
                [(0, 50, 0, 0), (0, 100, 1, 32), (1, 50, 0, 0)], 1
            )
        ]
        self.assertEqual(len(list(decisions(snap, rows, 200))), 1)
        snap["decisions"][0][4][1][4] = 0
        with self.assertRaisesRegex(ValueError, "history"):
            list(decisions(snap, rows, 200))

    def test_no_confusion_of_cap_and_worst_agent(self):
        t = {
            "case": "X1",
            "mean_pct": -4,
            "faster": 8,
            "p95_pct": 5,
            "max_total_wait_s": 10,
            "max_session_passes": 12,
            "worst_pct": 25,
            "worst_sid": 7,
            "slower25": 0,
        }
        data = {"q-agent": t, "q-depth": {"max_total_wait_s": 10}}
        self.assertTrue(gates(data)["joint"])
        for key in ("max_session_passes", "worst_pct", "max_total_wait_s"):
            t[key] += 1
            self.assertFalse(gates(data)["fair"])
            self.assertTrue(gates(data)["speed"])
            t[key] -= 1

    def test_new_splits_and_counterbalancing(self):
        self.assertEqual([len(pool(k)) for k in ("dev", "test")], [509, 354])
        one, meta = matrix("test")
        two, again = matrix("repeat")
        self.assertCountEqual(meta, again)
        self.assertEqual(len({r["sid"] for r in meta}), 28)
        for g in "EF":
            arms, plan, seed, _ = one[g + "1"]
            rev, other, s2, _ = two[g + "2"]
            self.assertEqual((plan, seed), (other, s2))
            self.assertEqual(rev, tuple(a for a in reversed(arms) if a != "q-set"))
            tasks, _ = simulate(plan, "q-agent")
            self.assertFalse(any(r["over12"] for r in tasks))
