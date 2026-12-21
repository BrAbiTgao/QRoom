import random
import unittest

from agent_probe import batch
from cohort_sim import replay


def tiny(plan, policy="fcfs", **kw):
    return replay(plan, policy, latency=1, prefill=0, **kw)


class TestCohortSim(unittest.TestCase):
    def test_chunking_final_token_and_gap(self):
        run = tiny([[(8, 32, 2), (12, 1, 1)]], budget=16)
        a, b = run["requests"]
        self.assertEqual((a["ttft_s"], a["duration_s"]), (0.002, 0.003))
        self.assertEqual((b["prompt"], b["admit_hit"]), (35, 32))
        self.assertEqual(run["steps"], 4)
        self.assertEqual(run["mean_s"], 0.016)
        self.assertEqual(run["mean_s"], run["span_s"])
        # The last sampled token is not part of the materialized KV history.
        run = tiny([[(0, 31, 1), (0, 16, 1)]])
        self.assertEqual(run["requests"][1]["admit_hit"], 16)

    def test_stopping_cause(self):
        plan = [[(0, 16, 3)], [(0, 16, 1)]]
        serial = tiny(plan, budget=16, slots=1)
        self.assertEqual(serial["slot_blocks"], 3)
        self.assertEqual(serial["budget_blocks"], 0)
        overlap = tiny(plan, budget=16, slots=2)
        self.assertEqual(overlap["budget_blocks"], 1)
        self.assertEqual(overlap["requests"][1]["ttft_s"], 0.003)

    def test_complete_input_blocks_before_first_chunk(self):
        # A leaves a single page free. B cannot enter despite chunking.
        plan = [[(0, 32, 4)], [(0, 48, 1)], [(0, 16, 1)]]
        rec = tiny(plan, budget=16, capacity=64)
        self.assertEqual(rec["kv_blocks"], 3)
        self.assertEqual(rec["fit_behind"], 3)
        self.assertLess(rec["requests"][2]["queue_s"], 0.01)

        def fit(view, state):
            return next((i for i, v in enumerate(view) if v.prompt <= state.free), 0)

        fill = tiny(plan, fit, budget=16, capacity=64)
        self.assertEqual(fill["order"], [(0, 0), (2, 0), (1, 0)])
        self.assertEqual(fill["fit_behind"], 0)

    def test_failed_choice_does_not_charge(self):
        seen = []

        def prefer_last(view, state):
            seen.append((view[0].passes, state.streak))
            return len(view) - 1

        plan = [[(0, 32, 4)], [(1, 48, 1)], [(1, 64, 1)]]
        rec = tiny(plan, prefer_last, capacity=64)
        self.assertGreater(len(seen), 1)
        self.assertEqual(set(seen), {(0, 0)})
        self.assertEqual((rec["promoted"], rec["peak"]), (1, 1))

    def test_resume_preserves_first_admission_and_first_token(self):
        plan = [[(0, 16, 2)], [(0, 16, 2)]]
        rec = tiny(plan, slots=2, capacity=32, budget=32)
        self.assertEqual(rec["preemptions"], 1)
        self.assertEqual(rec["preempt_recompute"], 16)
        self.assertEqual(rec["computed_tokens"], 50)
        self.assertEqual(rec["enqueue"], rec["order"])
        self.assertEqual(rec["order"], [(0, 0), (1, 0)])
        b = rec["requests"][1]
        self.assertEqual((b["ttft_s"], b["duration_s"]), (0.001, 0.003))
        self.assertEqual((b["initial_queue_s"], b["resume_wait_s"]), (0, 0.001))

    def test_soft_queue_protection(self):
        plan = [[(0, 16, 1), (0, 1, 1)], *([[(0, 16, 1)]] * 3)]
        soft = tiny(plan, slots=1, capacity=48)
        lru = tiny(plan, slots=1, capacity=48, eviction="lru")
        self.assertEqual(soft["order"], lru["order"])
        self.assertEqual((soft["queued_evicted"], lru["queued_evicted"]), (0, 16))
        self.assertEqual((soft["lost"], lru["lost"]), (0, 16))
        self.assertEqual(lru["requests"][-1]["queued_loss"], 16)

    def test_depth_stable_after_hit_eviction_and_window_limit(self):
        plan = [[(0, 16, 1), (1, 1, 1)], [(0, 14, 4)], [(0, 16, 1)]]
        depth = tiny(plan, "q-depth", slots=1, capacity=32, eviction="lru")
        # While B runs, A moves before C on its one-page hit. B subsequently
        # evicts that page but the native stable full-window sort keeps A first.
        self.assertEqual(depth["order"], [(0, 0), (1, 0), (0, 1), (2, 0)])
        self.assertEqual(depth["requests"][2]["admit_hit"], 0)
        full = [[(0, 16, 1), (0, 1, 1)], *([[(0, 16, 1)]] * 32)]
        self.assertEqual(
            tiny(full, "q-depth", slots=1)["order"][:3], [(0, 0), (1, 0), (0, 1)]
        )

    def test_no_future_or_ids_without_explicit_oracle(self):
        plan = [[(0, 16, 1), (0, 1, 1)], [(0, 16, 9)], [(0, 16, 3)]]

        def capture(oracle):
            seen = []

            def selector(view, state):
                seen.extend(view)
                return 0

            tiny(plan, selector, slots=1, oracle=oracle)
            return seen

        online = capture(False)
        self.assertEqual(online[0], online[1])
        self.assertTrue(all(x.future is None for x in online))
        self.assertTrue(any(x.history == ((16, 1),) for x in online))
        explicit = capture(True)
        self.assertEqual(explicit[0].future, tuple(plan[0]))
        self.assertEqual(explicit[1].future, tuple(plan[1]))

    def test_random_resource_and_ledger_invariants(self):
        rng = random.Random(1871)
        for _ in range(20):
            plan = [
                [
                    (rng.randint(0, 5), rng.randint(1, 24), rng.randint(1, 12))
                    for _ in range(rng.randint(1, 3))
                ]
                for _ in range(12)
            ]
            cap = 16 * rng.randint(7, 20)
            slots = rng.choice([4, 8, 16, 32])
            budget = rng.choice([8, 16, 32, 64])
            for policy in ("fcfs", "q-depth", "q-pace", "q-set", "q-agent"):
                result = tiny(plan, policy, capacity=cap, slots=slots, budget=budget)
                records = result["requests"]
                self.assertCountEqual(result["enqueue"], result["order"])
                self.assertEqual(len(records), sum(map(len, plan)))
                self.assertLessEqual(result["peak_running"], slots)
                self.assertLessEqual(
                    result["computed_tokens"], budget * result["steps"]
                )
                self.assertEqual(
                    result["computed_tokens"],
                    sum(
                        r["prompt"]
                        + r["output"]
                        - 1
                        - r["admit_hit"]
                        + r["preempt_recompute"]
                        for r in records
                    ),
                )
                if policy == "q-agent":
                    self.assertLessEqual(result["peak_session"], 12)
                if policy in ("q-pace", "q-set"):
                    self.assertLessEqual(result["peak"], 12)
                for i, r in enumerate(records):
                    count = sum(
                        x["enqueue_rank"] > r["enqueue_rank"] for x in records[:i]
                    )
                    self.assertEqual(r["passed_by"], count)
                    self.assertLessEqual(r["admit_hit"], r["entry_hit"])
                    self.assertLessEqual(r["queue_s"], r["duration_s"])
                for task in result["tasks"]:
                    i = task["agent"]
                    total = sum(r["duration_s"] for r in records if r["agent"] == i)
                    idle = sum(s[0] for s in plan[i][1:]) / 1000
                    self.assertAlmostEqual(task["jct_s"], total + idle)

    def test_dev_c_regression(self):
        plan, _, _ = batch("dev", 0, "C")
        for arm, mean_jct in [("q-depth", 45.739624), ("q-set", 55.974013)]:
            self.assertAlmostEqual(replay(plan, arm)["mean_s"], mean_jct, places=5)

    def test_defer_checks_every_admission_no_idle_and_first_submission(self):
        calls = []

        def reserve(candidate, state):
            calls.append(
                (candidate.first_ms, state.now_ms, state.running, state.remaining)
            )
            return True

        plan = [[(1, 16, 1), (0, 1, 1)], [(1, 16, 1)], [(2, 16, 1)]]
        rec = tiny(plan, budget=64, slots=4, defer=reserve)
        self.assertEqual(calls[:2], [(1, 1, 0, 64), (1, 1, 1, 48)])
        self.assertEqual(calls[4][:2], (1, 3))
        self.assertEqual(calls[-1][:2], (2, 4))
        self.assertEqual(rec["steps"], 4)
        self.assertEqual((rec["defer_checks"], rec["defer_requests"]), (7, 7))
        self.assertEqual(rec["deferred_steps"], 3)
        self.assertEqual(rec["kv_blocks"], 0)
        self.assertEqual(rec["slot_blocks"], 0)
        self.assertEqual(rec["budget_blocks"], 0)

    def test_defer_precedes_kv_and_never_intercepts_resumes(self):
        closed = tiny(
            [[(0, 16, 2)], [(0, 32, 1)]],
            capacity=32,
            defer=lambda v, s: v.prompt > s.free,
        )
        self.assertEqual((closed["kv_blocks"], closed["deferred_steps"]), (0, 2))
        rec = tiny(
            [[(0, 16, 2)], [(0, 16, 2)]], slots=2, capacity=32, defer=lambda v, s: False
        )
        self.assertEqual(
            (rec["preemptions"], rec["defer_checks"], rec["deferred_steps"]), (1, 2, 0)
        )

    def test_defer_does_not_spend_credit(self):
        rec = tiny(
            [[(0, 16, 3)], [(1, 16, 1)], [(1, 16, 1)]],
            lambda view, state: len(view) - 1,
            defer=lambda v, s: bool(s.running),
        )
        self.assertEqual(rec["order"], [(0, 0), (2, 0), (1, 0)])
        self.assertEqual(
            (rec["deferred_steps"], rec["peak"], rec["promoted"]), (3, 1, 1)
        )

    def test_invalid_calls(self):
        for plan in ([], [[]], [[(0, 16, 0)]], [[(0, 16, 1.5)]], [[(0, 65, 1)]]):
            with self.assertRaises(ValueError):
                replay(plan, capacity=64)
        with self.assertRaises(ValueError):
            replay([[(0, 3, 1)], [(0, 2, 1)]], lambda v, s: len(v))
