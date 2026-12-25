import math
import unittest

import numpy as np
from scipy.optimize import check_grad

from scoring import mixed_loss, point_scores
from spline_network import SplineNetwork


class ScoringTests(unittest.TestCase):
    def test_exact_match_always_gets_maximum(self):
        for previous in [0.0, 0.5, 1.0]:
            scores = point_scores([100], [100], [45], [previous])
            self.assertEqual(scores["total_points"][0], 100)

    def test_distance_is_divided_by_combination_count(self):
        scores = point_scores([300000, 300000], [400000, 400000], [38, 45], [0, 0])
        self.assertAlmostEqual(scores["error_fraction_of_combinations"][0], 100000 / math.comb(38, 5))
        self.assertAlmostEqual(scores["error_fraction_of_combinations"][1], 100000 / math.comb(45, 5))
        self.assertGreater(scores["total_points"][1], scores["total_points"][0])

    def test_equal_error_reward_prefers_correct_direction(self):
        scores = point_scores(
            [300000, 300000], [200000, 400000], [45, 45], [250000 / (math.comb(45, 5) - 1)] * 2)
        self.assertAlmostEqual(scores["total_points"][1] - scores["total_points"][0], 20)

    def test_closer_prediction_earns_more_and_only_exact_reaches_max(self):
        scores = point_scores([300000] * 3, [300000, 300001, 310000], [45] * 3, [0] * 3)
        self.assertTrue(np.all(np.diff(scores["total_points"]) < 0))
        self.assertEqual(scores["total_points"][0], 100)

    def test_mixed_loss_gradient(self):
        y = np.asarray([0.3, 0.8, 0.6, 0.1])
        weights = np.full(4, 1 - 1 / math.comb(45, 5))
        p = np.asarray([0.4, 0.2, 0.7, 0.15])
        self.assertLess(check_grad(lambda p: mixed_loss(p, y, weights)[0],
                                   lambda p: mixed_loss(p, y, weights)[1], p), 1e-5)

    def test_full_network_gradient_with_new_objective(self):
        x = np.arange(20, dtype=float)
        y = 0.5 + 0.2 * np.cos(x)
        network = SplineNetwork(knots=(4,), width=2, objective="points", max_iter=5).fit(
            x, y, np.full(20, math.comb(38, 5)))
        self.assertLess(check_grad(lambda p: network._objective(p)[0],
                                   lambda p: network._objective(p)[1], network.initial_parameters_), 2e-4)

    def test_prefix_integration_matches_explicit_matrix(self):
        network = SplineNetwork(knots=(4,), width=2, max_iter=5).fit(np.arange(20), np.sin(np.arange(20)))
        x = np.asarray([0, 0.5, 4.7, 19, 20, 33.9])
        intervals, fractions, bases = network._prediction_design(x)
        raw = network._raw_forward(network.parameters_, bases)[0]
        slopes = network._slopes(raw)
        matrix = np.clip(x[:, None] - np.arange(len(slopes))[None, :], 0, 1)
        np.testing.assert_allclose(network.predict(x), network.parameters_[0] + matrix @ slopes)


if __name__ == "__main__":
    unittest.main()
