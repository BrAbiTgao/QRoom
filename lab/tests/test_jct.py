import unittest

from copilot_trace import read
from jct_probe import ARMS, LAB, PAGES, SOURCES, N, eligible, matrix
from jct_report import compare, consistency, requests, sessions


class TestWorkload(unittest.TestCase):
    def test_eligibility_excludes_rewrites_overlaps_or_second_user_turns(self):
        a = (300, 100, 100, 10, 0, 0)
        b = (600, 200, 111, 12, 1, 0)
        self.assertTrue(eligible([a, b]))
        for i, value in enumerate((450, 400, 110, 1015, 0, 1)):
            changed = list(b)
            changed[i] = value
            self.assertFalse(eligible([a, changed]))
        self.assertFalse(eligible([a]))

    def test_complete_sessions_no_length_scaling_or_cross_round_drift(self):
        for group, count in (("A", 37), ("B", 46)):
            source = read(LAB / "runs" / "copilot-input" / (SOURCES[group][0] + ".csv"))
            jobs, metadata = matrix(group, 1)
            arms, plan, seed, _ = jobs[group + "1"]
            self.assertEqual(len(metadata), count)
            self.assertEqual(len(plan), N)
            self.assertEqual(set(arms), set(ARMS))
            for trial in (2, 3):
                other, rows = matrix(group, trial)
                labels, schedules, salt, _ = other[group + str(trial)]
                self.assertEqual((rows, schedules, salt), (metadata, plan, seed))
                if trial == 2:
                    self.assertEqual(labels, arms[::-1])
                else:
                    self.assertEqual(set(labels), {"lru", "q-pace"})
            total_pages = 0
            for i, steps in enumerate(plan):
                sid = next(r["sid"] for r in metadata if r["agent"] == i)
                calls = source[sid]
                self.assertEqual(len(steps), len(calls))
                length = 0
                for k, ((delay, delta, n), (at, dur, q, y, _, _)) in enumerate(
                    zip(steps, calls)
                ):
                    self.assertEqual((length + delta, n), (q, y))
                    length += delta + n
                    if k:
                        self.assertLessEqual(
                            abs(1000 * delay - (at - dur - calls[k - 1][0])), 500
                        )
                total_pages += (length + 15) // 16
            self.assertTrue(PAGES[1] < total_pages <= PAGES[3])


class TestJCT(unittest.TestCase):
    def test_work_at_entry_is_not_work_at_admission(self):
        keys = ["apc-p11-a0-t1", "apc-p11-a1-t1"]
        snap = {
            "entry_tokens": dict.fromkeys(keys, 4096),
            "enqueue": [(k,) for k in keys],
            "admit": [(k,) for k in reversed(keys)],
        }
        rows = [
            {
                "rid": k,
                "agent": i,
                "turn": 1,
                "api_hit": 3072,
                "lost": 1024,
                "prompt": 5000,
                "output": 10,
                "queued_loss": 1024,
                "queue_ns": 1,
                "first_ns": 3,
                "start_ns": 1,
                "end_ns": 5,
            }
            for i, k in enumerate(keys)
        ]
        front, back = requests("A1", "q-pace", [2, 3], snap, rows)
        self.assertEqual((front["passed_by"], back["passed_by"]), (0, 1))
        self.assertEqual((back["entry_prefill"], back["admit_hit"]), (904, 3072))

    def test_closed_loop_jct_includes_gap_not_first_launch_offset(self):
        def request(turn, start, end):
            return {
                "agent": 1,
                "turn": turn,
                "start_ns": start * 10**9,
                "first_ns": (start + 2) * 10**9,
                "queue_ns": 10**9,
                "end_ns": end * 10**9,
                "lost": 0,
                "queued_loss": 0,
            }

        chain = [request(1, 30, 33), request(0, 20, 24)]
        r = dict(sessions(chain))[1]
        self.assertEqual(r["jct_s"], 13)
        self.assertEqual(
            (r["idle_s"], r["queue_s"], r["post_first_s"], r["other_ttft_s"]),
            (6, 2, 3, 2),
        )
        with self.assertRaises(ValueError):
            dict(sessions(chain[:1]))

    def test_improvement_over_native_is_not_joint_gain(self):
        totals = {
            arm: {"case": "A1", "mean_s": 10, "lost_per_return": 600} for arm in ARMS
        }
        totals["q-pace"].update(mean_pct=-10, p95_pct=1, mean_s=9, faster=10)
        self.assertTrue(compare(totals)["both_pass"])
        totals["pace"]["mean_s"] = 8
        self.assertTrue(compare(totals)["baseline_pass"])
        self.assertFalse(compare(totals)["both_pass"])
        totals["q-pace"]["faster"] = 7
        self.assertFalse(compare(totals)["baseline_pass"])
        totals["q-pace"]["faster"] = 10
        totals["lru"]["lost_per_return"] = 0
        self.assertFalse(compare(totals)["baseline_pass"])

    def test_same_id_across_dates_and_capacity_controls(self):
        rows = [
            {
                "case": g + t,
                "arm": arm,
                "sid": 12,
                "jct_s": 9
                if arm == "q-pace" and t == "1"
                else 11
                if arm == "q-pace"
                else 10,
            }
            for g in "AB"
            for t in "123"
            for arm in ARMS
        ]
        table = list(consistency(rows))
        self.assertEqual(len(table), 8)
        self.assertFalse(any(r["faster_both"] or r["slower_both"] for r in table))
