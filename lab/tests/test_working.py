import unittest

from working_lane import GUARD_MS, LIMIT, WorkingLane, bounded, rank
from working_probe import matrix
from working_report import gates, verify_decisions
from working_screen import replay


class TestWorkingLane(unittest.TestCase):
    def test_pressure_changes_new_chain_decision_not_order_within_bin(self):
        cold = [(18000, 0, 500, 0), (7000, 0, 200, 0), (4300, 0, 100, 0)]
        self.assertEqual(rank(cold, 1), 0)
        self.assertEqual(rank(cold, 1.01), 1)
        self.assertEqual(rank(cold + [(7000, 4400, 0, 0)], 1.01), 3)

    def test_warm_cost_and_guard(self):
        cold = (7000, 0, GUARD_MS - 1, 0)
        mixed = [cold, (23000, 16000, 120, 0), (12000, 9200, 110, 0)]
        self.assertEqual(rank(mixed, 1), 2)
        self.assertEqual(bounded(mixed, 1), 1)
        mixed[0] = (7000, 0, GUARD_MS, 0)
        self.assertEqual(rank(mixed, 1), 0)

    def test_unsuccessful_selection_and_hot_stream(self):
        lane = WorkingLane("q-set", 8191 * 16, clock=lambda: 1)
        lane.enqueue(0)
        for i in range(1, LIMIT + 2):
            lane.enqueue(i)

            def select():
                return lane.select(lambda _: 8000, lambda k: 6000 if k else 0, 40000)

            job = select()
            self.assertEqual(select(), job)
            self.assertEqual(lane.waiting[0], i - 1)
            lane.admit(job)
        self.assertEqual(job, 0)
        self.assertEqual(lane.peak, LIMIT)
        self.assertEqual(len(lane.decisions), LIMIT + 1)

    def test_must_not_jump_over_exhausted_job(self):
        lane = WorkingLane("q-set", 100)
        for k in range(3):
            lane.enqueue(k)
        lane.waiting[1] = LIMIT
        self.assertEqual(
            lane.select(lambda _: 5000, lambda k: 4900 if k == 2 else 0, 0), 0
        )

    def test_event_audit_detects_changed_demand(self):
        a, b = "apc-p11-a1-t0", "apc-p11-a0-t0"
        snap = {
            "arm": "q-set",
            "enqueue": [(a, 1), (b, 2)],
            "admit": [(b, 20, 0, 0), (a, 22, 0, 0)],
            "entry_tokens": {a: 0, b: 0},
            "decisions": [[b, 15, 0, 14000, [[9000, 0, 0, 0], [5000, 0, 0, 0]], 1]],
        }
        rows = [
            {"sid": i, "call": 0, "prompt": v, "passed_by": i, "admit_rank": i + 1}
            for i, v in enumerate((5000, 9000))
        ]
        self.assertTrue(
            next(verify_decisions(snap, "A1", rows, 10000))["vs_no_pressure"]
        )
        snap["decisions"][0][3] = 1000
        with self.assertRaisesRegex(ValueError, "footprint"):
            list(verify_decisions(snap, "A1", rows, 10000))

    def test_fairness_is_a_separate_gate(self):
        depth = {"cold_ttft_ms": 100, "cold_max_ms": 200, "wait_max_s": 30}
        trial = {
            **depth,
            "mean_pct": -5,
            "p95_pct": 1,
            "faster": 9,
            "peak_passes": 12,
            "case": "A1",
        }
        table = {"q-depth": depth, "q-set": trial}
        self.assertTrue(gates(table)["pass"])
        for key in ("cold_ttft_ms", "cold_max_ms", "wait_max_s", "peak_passes"):
            trial[key] += 1
            self.assertFalse(gates(table)["pass"])
            trial[key] -= 1

    def test_same_traces_reversed(self):
        one, rows = matrix(1)
        two, repeated = matrix(2)
        self.assertCountEqual(rows, repeated)
        for g in "AB":
            arms, plan, seed, _ = one[g + "1"]
            rev, again, seed2, _ = two[g + "2"]
            self.assertEqual((plan, seed), (again, seed2))
            self.assertEqual(rev, arms[:2][::-1] if g == "A" else arms[2:][::-1])
            result = replay(plan, rank)
            self.assertLessEqual(result["peak"], LIMIT)
            self.assertEqual(len(result["order"]), sum(map(len, plan)))
