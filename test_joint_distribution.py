from itertools import combinations
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

from capacity_model import ticket_features
from hybrid_selector import CoveragePool
from joint_distribution import outcome_probabilities
from shared_data import History


class JointDistributionTests(unittest.TestCase):
    def test_exact_masses_for_every_outcome_in_coverage_order(self):
        rng = np.random.default_rng(411)
        for maximum in (5, 6, 9, 12, 17):
            history = History()
            for _ in range(35):
                history.observe(tuple(rng.choice(maximum, 5, replace=False) + 1), maximum)
            # Exercise the clipping branches and the possibility of a repeat.
            for _ in range(80):
                history.observe((1, 2, 3, 4, 5), maximum)
            sets = np.array(list(combinations(range(1, maximum + 1), 5)))
            ids = CoveragePool(sets, maximum).outcomes[:, 0]
            features = ticket_features(history, sets, maximum)
            for gates in (*np.eye(4), [-0.62, 0.3, -0.75, 0.41], [0, 0, 1, -1]):
                with self.subTest(maximum=maximum, gates=gates):
                    probabilities = outcome_probabilities(history, maximum, gates)
                    self.assertEqual(probabilities.dtype, np.float64)
                    np.testing.assert_allclose(probabilities[ids], softmax(features @ gates),
                                               atol=1e-16, rtol=2e-14)
                    self.assertAlmostEqual(probabilities.sum(), 1.)
                    self.assertGreater(probabilities[ids[0]], 0.)

    def test_uniform_shortcut_is_exact_and_avoids_lookups(self):
        with patch("joint_distribution._patterns") as patterns, patch("joint_distribution._lookups") as lookups:
            p = outcome_probabilities(History(), 45, [0., 0., 0., 0.])
            patterns.assert_not_called()
            lookups.assert_not_called()
        self.assertEqual(p.shape, (math.comb(45, 5),))
        np.testing.assert_array_equal(p, 1. / len(p))

    def test_history_updates_invalidate_only_dynamic_features(self):
        history = History()
        gates = np.array([-.31, .12, -.46, .71])
        a = outcome_probabilities(history, 14, gates)
        history.observe((1, 7, 9, 10, 14), 14)
        b = outcome_probabilities(history, 14, gates)
        self.assertFalse(np.allclose(a, b))
        np.testing.assert_array_equal(a, outcome_probabilities(History(), 14, gates))

    def test_invalid_inputs(self):
        for maximum in (4, 46, True, 8.5):
            with self.assertRaises(ValueError):
                outcome_probabilities(History(), maximum, np.zeros(4))
        for gates in (np.zeros((1, 4)), [1, 2, 3], [0, 1, 2, np.inf], [0, np.nan, 0, 0]):
            with self.assertRaises(ValueError):
                outcome_probabilities(History(), 9, gates)


if __name__ == "__main__":
    unittest.main()
