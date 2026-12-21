import unittest
from types import SimpleNamespace as NS

from cohort_audit import signature
from cohort_choices import informed
from cohort_diag import ResourceProbe
from cohort_floor import floor_at_last_start
from cohort_lane import RankedLane, gate, hold
from cohort_origin import decompose
from cohort_probe import group
from cohort_rank import ranker
from cohort_report import progress, resumed
from cohort_sim import replay
from cohort_verify import validate_gate, validate_rank
from return_lane import ReturnLane
from room_probe import HOLD
from room_report import check


class Waiting(list):
    def remove_requests(self, head):
        for r in head:
            self.remove(r)

    def prepend_request(self, request):
        self.insert(0, request)


class TestCohort(unittest.TestCase):
    def test_balanced_confirmation_and_independent_criteria(self):
        for g in ("H", "I", "J"):
            self.assertEqual(HOLD[g + "1"], HOLD[g + "2"][::-1])
            self.assertTrue({"q-depth", "q-fixed", "q-room"} <= set(HOLD[g + "1"]))
        base = {
            "case": "H1",
            "arm": "q-depth",
            "peak_session": 12,
            **dict.fromkeys(
                (
                    "mean_s",
                    "planned_jct_s",
                    "max_s",
                    "max_wait_s",
                    "span_s",
                    "cold_wait_s",
                    "return_wait_s",
                    "resume_wait_s",
                ),
                100,
            ),
        }
        fast = check({**base, "mean_s": 96, "peak_session": 13}, base, [-5, -4])
        self.assertTrue(fast["speed"])
        self.assertFalse(fast["fair"])
        close = check({**base, "mean_s": 98}, base, [-2, -2])
        self.assertFalse(close["speed"])
        self.assertTrue(close["fair"])
        self.assertFalse(close["joint"])

    def test_pass_by_older_and_newer_chains(self):
        # A0, B0, C0 arrive first. A1 and C0 pass B0, from different origins.
        data = [
            {"agent": s, "call": t, "enqueue_rank": i, "admit_rank": a, "passed_by": p}
            for i, (s, t, a, p) in enumerate(
                [("A", 0, 0, 0), ("B", 0, 3, 2), ("C", 0, 1, 0), ("A", 1, 2, 0)]
            )
        ]
        snapshot = decompose(data)
        self.assertEqual(snapshot["earlier_pairs"], 1)
        self.assertEqual(snapshot["later_pairs"], 1)
        self.assertEqual(snapshot["later_affected"], 1)
        data[1]["passed_by"] = 1
        with self.assertRaisesRegex(ValueError, "attribution"):
            decompose(data)

    def test_input_hash_independent_of_order_not_content(self):
        a = {
            "rid": "a",
            "prompt": 48,
            "output": 5,
            "planned_ms": 10,
            "prompt_sha256": "0" * 64,
            "output_sha256": "1" * 64,
        }
        b = {**a, "rid": "b"}
        self.assertEqual(signature([a, b]), signature([b, a]))
        self.assertNotEqual(signature([a, b]), signature([{**a, "planned_ms": 11}, b]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            signature([a, a])

    def test_wall_clock_progress_includes_intercall_gap(self):
        rows = [
            {"agent": 0, "turn": 0, "start_ns": 0, "end_ns": 10**9},
            {"agent": 1, "turn": 0, "start_ns": 10**9, "end_ns": 3 * 10**9},
            {"agent": 0, "turn": 1, "start_ns": 4 * 10**9, "end_ns": 5 * 10**9},
        ]
        self.assertEqual(progress(rows, [5, 2])["area_agent_s"], 7)
        with self.assertRaisesRegex(ValueError, "Integral"):
            progress(rows, [2, 2])

    def test_gate_replay_uses_actual_active_set(self):
        a, b = "apc-p11-a0-t0", "apc-p11-a1-t0"
        snap = {
            "arm": "q-room",
            "entry_tokens": {a: 0, b: 0},
            "enqueue": [[a, 0], [b, 1]],
            "admit": [[a, 3, 0, 0], [b, 7, 0, 0]],
            "resources": {
                "preempt": [],
                "resumed": [],
                "finishes": [[a, 5, 17], [b, 9, 18]],
                "trials": [
                    [a, 2, 0, 0, 0, False],
                    [b, 4, 60, 1, 0, True],
                    [b, 6, 0, 0, 0, False],
                ],
                "counts": {"deferred": 1},
            },
        }
        rows = [{"prompt": 60, "admit_hit": 0}, {"prompt": 30, "admit_hit": 0}]
        self.assertEqual(validate_gate(snap, rows, 100)["held"], 1)
        snap["resources"]["trials"][1][2] = 40
        with self.assertRaisesRegex(ValueError, "running set"):
            validate_gate(snap, rows, 100)

    def test_rank_rejects_unsourced_output(self):
        a, b, c = "apc-p11-a0-t0", "apc-p11-a1-t0", "apc-p11-a0-t1"
        snap = {
            "arm": "q-miss",
            "entry_tokens": {a: 0, b: 0, c: 48},
            "enqueue": [[a, 1], [b, 4], [c, 5]],
            "admit": [[a, 2, 0, 0], [c, 7, 48, 0], [b, 9, 0, 0]],
            "resources": {"finishes": [[a, 3, 17], [b, 11, 8], [c, 12, 19]]},
            "decisions": [
                [c, 6, [[70, 0, [], 4 / 1e6], [60, 48, [[32, 17]], 1 / 1e6]], 1]
            ],
        }
        rows = [
            {"sid": 0, "call": 0, "prompt": 32, "output": 17, "admit_hit": 0},
            {"sid": 0, "call": 1, "prompt": 60, "output": 19, "admit_hit": 48},
            {"sid": 1, "call": 0, "prompt": 70, "output": 8, "admit_hit": 0},
        ]
        self.assertEqual(validate_rank(snap, rows), 1)
        view = snap["decisions"][0][2]
        view[1][1] = 32
        with self.assertRaisesRegex(ValueError, "feature"):
            validate_rank(snap, rows)
        view[1][1] = 48
        rows[0]["output"] = 18
        with self.assertRaisesRegex(ValueError, "history"):
            validate_rank(snap, rows)

    def test_cold_only_progress_and_boundary(self):
        self.assertFalse(hold("cold", 0, 0, 900, 0, 1000))
        self.assertFalse(hold("cold", 400, 1, 250, 0, 1000))
        self.assertTrue(hold("cold", 400, 1, 251, 0, 1000))
        self.assertFalse(hold("cold", 400, 1, 251, 16, 1000))
        self.assertTrue(hold("all", 400, 1, 251, 16, 1000))
        self.assertTrue(hold("fixed", 10, 6, 251, 16, 1000))

    def test_failed_promotion_restored_before_resume(self):
        lane = ReturnLane(12)
        a, b = NS(request_id="a"), NS(request_id="b")
        for k in ("a", "b"):
            lane.enqueue(k)
        waiting = Waiting([b, a])
        probe = ResourceProbe("q-pace")
        probe.proposal = ("b", [a, b])
        lane.attempt = ("b",)
        probe.restore(lane, waiting)
        self.assertEqual(waiting, [a, b])
        self.assertIsNone(lane.attempt)
        self.assertEqual(lane.waiting["a"], 0)
        waiting.prepend_request(NS(request_id="c"))
        self.assertEqual([r.request_id for r in waiting], ["c", "a", "b"])
        lane.admit("a")
        self.assertEqual(lane.peak, 0)

    def test_preemption_is_not_an_extra_admission(self):
        r = "apc-p11-a0-t0"
        resources = {
            "preempt": [(r, 3, 64, 1, 1), (r, 7, 96, 2, 1)],
            "resumed": [(r, 5, 32, 1)],
            "finishes": [(r, 8, 30)],
        }
        rows = [{"rid": r, "start_ns": 0, "end_ns": 9, "output": 30}]
        n, w, redo, left = resumed(resources, rows)
        self.assertEqual((n[r], w[r], redo[r], left), (2, 2e-9, 32, 1))
        resources["resumed"] = []
        with self.assertRaisesRegex(ValueError, "Missing resume"):
            resumed(resources, rows)
        resources["resumed"] = [(r, 8, 32, 1)]
        with self.assertRaisesRegex(ValueError, "Invalid resume"):
            resumed(resources, rows)

    def test_active_limit_matches_lower_slot_replay(self):
        plan = group()[0]
        low = replay(plan, slots=6)
        high = replay(plan, slots=16, defer=gate("fixed"))
        self.assertGreater(high["deferred_steps"], 0)
        for name in ["order", "mean_s", "max_s", "tasks", "peak_running"]:
            self.assertEqual(high[name], low[name])

    def test_no_dependent_calls_or_prompt_peeking(self):
        lane = RankedLane("q-job", clock=lambda: 1)
        first, second = object(), object()
        lane.enqueue(11, first, 0)
        lane.admit(11)
        lane.finished(11, 4096, 200)
        lane.enqueue(12, first, 2)
        lane.enqueue(21, second, 3)
        with self.assertRaisesRegex(ValueError, "Simultaneous"):
            lane.enqueue(22, second, 4)
        key = lane.select({12: 4500, 21: 18000}.get, {12: 4288, 21: 0}.get, 0)
        self.assertEqual(lane.attempt[2][0].history, ((4096, 200),))
        self.assertEqual(lane.attempt[2][1].history, ())
        self.assertFalse(hasattr(lane.attempt[2][1], "future"))
        self.assertEqual(key, 12)

    def test_length_and_session_oracles_are_distinct(self):
        a = NS(future=((0, 5, 5), (0, 10, 150)), prompt=5, hits=0)
        b = NS(future=((0, 10, 10),), prompt=10, hits=0)
        self.assertEqual(informed("true-call")([a, b], None), 0)
        self.assertEqual(informed("true-session")([a, b], None), 1)
        # Online rankers can be called with only these four observables.
        plain = [
            NS(history=(), prompt=p, hits=0, first_ms=t)
            for t, p in enumerate([2000, 5000])
        ]
        for name in ("length", "prefill", "session", "program"):
            self.assertIn(ranker(name)(plain, None), [0, 1])

    def test_prefix_pressure_floor(self):
        initial = [
            {
                "agent": i,
                "call": 0,
                "enq": i,
                "admit": i * 10,
                "first": i * 10 + 1,
                "prompt": 33,
            }
            for i in range(6)
        ]
        returns = [{"agent": 0, "call": 1, "enq": 6, "admit": 25}]
        f = floor_at_last_start(initial + returns, 96, cap=1)
        self.assertEqual((f["min_eligible_prefixes"], f["min_shortfall"]), (4, 32))
        self.assertFalse(
            floor_at_last_start(initial + returns, 96, cap=0)["applicable"]
        )

    def test_real_kv_and_policy_blocks_separate(self):
        r = ResourceProbe("q-room")
        s = NS(
            running=[NS(num_prompt_tokens=900)],
            _pages=100,
            waiting=[1],
            _lane=None,
            max_num_active_reqs=16,
            max_num_scheduled_tokens=2048,
        )
        self.assertTrue(r.postpone(s, NS(num_prompt_tokens=200, request_id="b"), 0))
        result = NS(total_num_scheduled_tokens=1)
        r.step(s, result)
        r.preempted = True
        r.step(s, result)
        self.assertEqual(r.counts["deferred"], 1)
        self.assertEqual(r.counts["kv"], 1)
        self.assertEqual(r.counts["backlog"], 2)
