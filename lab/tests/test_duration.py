import unittest
from unittest.mock import patch

import numpy as np

from duration_model import COLD, RETURN, estimate, predict
from duration_study import examples, fit, load, ranking


class TestDuration(unittest.TestCase):
    def test_online_inputs_exclude_current_label_and_future(self):
        chain = [
            (100, 10, 64, 16, 0, 0),
            (200, 20, 90, 25, 1, 0),
            (300, 15, 140, 8, 1, 0),
        ]
        one = list(examples(chain, 2))
        other = list(examples([chain[0], (300, 11, 90, 99, 1, 0)], 7))
        self.assertEqual(one[0].history, ())
        self.assertEqual(one[0].labels(), (16, 33, 35, 1))
        self.assertEqual(one[0].gap_ms, 0.165)
        self.assertEqual(one[1].history, ((64, 16),))
        self.assertEqual(one[1].reusable(), 64)
        self.assertEqual(one[1].labels(), (25, 8, 25, 1))
        self.assertEqual(one[2].labels(), (8, 0, 0, 0))
        self.assertNotEqual(other[1].labels(), one[1].labels())
        self.assertEqual(
            predict(one[1].prompt, one[1].history),
            predict(other[1].prompt, other[1].history),
        )

    def test_frozen_coefficients_and_fast_path(self):
        train = load("dev")
        for stage, model in (("cold", COLD), ("return", RETURN)):
            self.assertEqual(model, fit(train[stage], model[0]))
            with patch("builtins.open", side_effect=AssertionError("Unexpected I/O")):
                for row in train[stage]:
                    got = predict(row.prompt, row.history)
                    self.assertEqual(got, estimate(model, row.prompt, row.history))
                    self.assertGreaterEqual(min(got), 0)
                    self.assertGreaterEqual(got[0], 1)
                    self.assertLessEqual(got[-1], 1)
        with self.assertRaises(ValueError):
            predict(100, ((91, 9),))

    def test_expectations_are_unconditional(self):
        model = ("mean", ((100.0,), (200.0,), (300.0,), (0.25,)))
        self.assertEqual(estimate(model, 5, ()), (100.0, 50.0, 75.0, 0.25))

    def test_concordance_excludes_within_agent_and_target_ties(self):
        ids = np.array([0, 0, 1, 2, 3])
        y = np.array([1, 2, 1, 3, 4])
        x = np.array([2, 1, 1, 0, 5])
        n, _, leave_one = ranking(ids, y, x)
        self.assertEqual(n, 8)
        self.assertEqual(ranking(ids, y, y)[1], 1.0)
        self.assertEqual(ranking(ids, y, -y)[1], 0.0)
        self.assertEqual(ranking(ids, y, np.ones_like(x))[1], 0.5)
        self.assertEqual(ranking(ids, y, y, stratum=ids), (0, None, None))
        for sid in np.unique(ids):
            keep = ids != sid
            self.assertAlmostEqual(
                leave_one[sid], ranking(ids[keep], y[keep], x[keep])[1]
            )

    def test_cross_cohort_misranking_is_visible_in_the_mixture(self):
        ids = np.arange(4)
        group = ids >= 2
        scores = np.array([2, 3, 0, 1])
        within = ranking(ids, ids, scores, stratum=group)
        across = ranking(ids, ids, scores, stratum=group, cross=True)
        self.assertEqual(within[:2], (2, 1.0))
        self.assertEqual(across[:2], (4, 0.0))
        self.assertAlmostEqual(ranking(ids, ids, scores)[1], 1 / 3)
