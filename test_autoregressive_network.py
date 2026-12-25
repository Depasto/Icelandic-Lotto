"""Tiny CPU-only mathematical checks, not lottery forecasting experiments."""

import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from scipy.optimize import approx_fprime

from autoregressive_network import AutoregressiveSetNetwork


class AutoregressiveNetworkTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(128)
        self.x = rng.normal(size=(8, 4))
        self.x[:, -1] = np.linspace(0, 1, 8)
        self.p = np.asarray([2, 4, 7])
        self.q = rng.normal(size=(3, 3))
        self.targets = np.asarray([[1, 2, 3, 5, 7], [1, 3, 4, 6, 8], [2, 3, 5, 7, 9]])
        self.maxima = np.asarray([7, 8, 9])
        self.net = AutoregressiveSetNetwork(latent=2, hidden=3, threads=1,
                                           max_iter=4, max_seconds=2)
        self.net._initialize(4, 3)

    def test_all_parameter_gradients_including_weighted_pools_and_index(self):
        args = (self.x, self.p, self.q, self.targets, self.maxima)
        _, analytic = self.net._objective(self.net.theta_, *args)
        numerical = approx_fprime(self.net.theta_, lambda theta: self.net._objective(theta, *args)[0], epsilon=1e-6)
        np.testing.assert_allclose(analytic, numerical, atol=4e-7, rtol=5e-4)
        for name in ("encoder_weight", "prefix_weight", "index_weight"):
            self.assertGreater(np.linalg.norm(analytic[self.net.slices_[name]]), 1e-6)

    def test_small_pool_joint_probabilities_sum_to_one(self):
        for maximum in [5, 6, 8]:
            candidates = np.asarray(list(itertools.combinations(range(1, maximum + 1), 5)))[None]
            logp = self.net.log_prob(self.x, [4], self.q[:1], candidates, [maximum])
            with self.subTest(maximum=maximum):
                self.assertAlmostEqual(float(np.exp(logp).sum()), 1, places=12)
                self.assertTrue(np.isfinite(logp).all())
        self.assertEqual(self.net.log_prob(self.x, [4], self.q[:1], np.asarray([[[1, 2, 3, 4, 5]]]), [5])[0, 0], 0)

    def test_zero_residual_logits_are_uniform_over_whole_sets(self):
        self.net.theta_[:] = 0
        for maximum in [6, 8, 10]:
            candidates = np.asarray(list(itertools.combinations(range(1, maximum + 1), 5)))[None]
            logp = self.net.log_prob(self.x, [4], self.q[:1], candidates, [maximum])
            np.testing.assert_allclose(logp, -math.log(math.comb(maximum, 5)), atol=1e-14)
        np.testing.assert_array_equal(self.net.predict_index(self.x, self.p, self.q), 0.5)

    def test_training_objective_uses_the_same_joint_likelihood_as_prediction(self):
        loss, _ = self.net._objective(self.net.theta_, self.x, self.p, self.q,
                                      self.targets, self.maxima)
        logp = self.net.log_prob(self.x, self.p, self.q, self.targets[:, None], self.maxima)
        index = self.net.predict_index(self.x, self.p, self.q)
        labels = self.net._index_targets(self.targets, self.maxima)
        expected = (-float(logp.mean()) + self.net.index_loss_weight * np.mean((index - labels) ** 2)
                    + 0.5 * self.net.l2 * np.mean(self.net.theta_ ** 2))
        self.assertAlmostEqual(loss, expected, places=12)

    def test_samples_are_canonical_legal_and_reproducible_in_all_pools(self):
        for maximum in [5, 6, 38, 40, 42, 45]:
            sampled = self.net.sample(self.x, 4, self.q[0], maximum, count=64, seed=12)
            with self.subTest(maximum=maximum):
                self.assertEqual(sampled.shape, (64, 5))
                self.assertTrue(np.all(sampled[:, 1:] > sampled[:, :-1]))
                self.assertGreaterEqual(int(sampled.min()), 1)
                self.assertLessEqual(int(sampled.max()), maximum)
                np.testing.assert_array_equal(sampled, self.net.sample(self.x, 4, self.q[0], maximum, 64, 12))
        self.assertEqual(self.net.sample(self.x, 4, self.q[0], 45, 0).shape, (0, 5))

    def test_future_rows_cannot_influence_any_prediction(self):
        candidates = self.targets[:1, None, :]
        logp = self.net.log_prob(self.x, [4], self.q[:1], candidates, [9])
        index = self.net.predict_index(self.x, [4], self.q[:1])
        sample = self.net.sample(self.x, 4, self.q[0], 9, 20, 77)
        future = self.x.copy()
        future[4:] = np.nan
        np.testing.assert_array_equal(logp, self.net.log_prob(future, [4], self.q[:1], candidates, [9]))
        np.testing.assert_array_equal(index, self.net.predict_index(future, [4], self.q[:1]))
        np.testing.assert_array_equal(sample, self.net.sample(future, 4, self.q[0], 9, 20, 77))

    def test_history_pooling_is_permutation_invariant_with_dates_attached(self):
        order = [5, 3, 1, 0, 7, 2, 6, 4]
        candidates = self.targets[:1, None, :]
        before = self.net.log_prob(self.x, [8], self.q[:1], candidates, [9])
        after = self.net.log_prob(self.x[order], [8], self.q[:1], candidates, [9])
        np.testing.assert_allclose(before, after, atol=1e-14)
        np.testing.assert_allclose(self.net.predict_index(self.x, [8], self.q[:1]),
                                   self.net.predict_index(self.x[order], [8], self.q[:1]), atol=1e-14)

    def test_candidate_order_only_permutes_likelihoods(self):
        candidates = np.broadcast_to(self.targets, (3, 3, 5))
        maxima = np.full(3, 9)
        before = self.net.log_prob(self.x, self.p, self.q, candidates, maxima)
        after = self.net.log_prob(self.x, self.p, self.q, candidates[:, [2, 0, 1]], maxima)
        np.testing.assert_array_equal(before[:, [2, 0, 1]], after)

    def test_likelihood_optimization_and_serialization(self):
        targets = np.tile([1, 2, 3, 4, 5], (3, 1))
        maxima = np.full(3, 7)
        net = AutoregressiveSetNetwork(latent=2, hidden=4, threads=1, max_iter=30,
                                       max_seconds=2, index_loss_weight=1.0)
        net._initialize(4, 3)
        initial = net._objective(net.theta_, self.x, self.p, self.q, targets, maxima)[0]
        net.fit(self.x, self.p, self.q, targets, maxima)
        self.assertLess(net.loss_, initial - 1)
        self.assertLess(net.details()["training_index_mse"], 0.02)
        logp = net.log_prob(self.x, self.p, self.q, targets[:, None, :], maxima)
        self.assertTrue(np.all(np.exp(logp) > 0.9))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network.joblib"
            joblib.dump(net, path)
            loaded = joblib.load(path)
            np.testing.assert_array_equal(logp, loaded.log_prob(self.x, self.p, self.q, targets[:, None, :], maxima))
            np.testing.assert_array_equal(net.predict_index(self.x, self.p, self.q),
                                           loaded.predict_index(self.x, self.p, self.q))
            np.testing.assert_array_equal(net.sample(self.x, 4, self.q[0], 7, 12),
                                           loaded.sample(self.x, 4, self.q[0], 7, 12))

    def test_time_budget_keeps_finite_evaluated_parameters(self):
        net = AutoregressiveSetNetwork(latent=2, hidden=3, threads=1, max_seconds=0.5)
        with patch("autoregressive_network.time.monotonic", side_effect=[0, 1, 1]):
            net.fit(self.x, self.p, self.q, self.targets, self.maxima)
        self.assertEqual(net.evaluations_, 1)
        self.assertFalse(net.converged_)
        self.assertIn("Time budget", net.optimizer_message_)
        self.assertTrue(np.isfinite(net.predict_index(self.x, self.p, self.q)).all())
        self.assertTrue(np.isfinite(net.theta_).all())

    def test_nonfinite_optimizer_trial_keeps_last_finite_parameters(self):
        net = AutoregressiveSetNetwork(latent=2, hidden=3, threads=1, max_seconds=2)
        net._initialize(4, 3)
        original = net.theta_.copy()
        first = net._objective(original, self.x, self.p, self.q, self.targets, self.maxima)
        with patch.object(net, "_objective", side_effect=[first, (np.nan, np.zeros_like(original))]):
            net.fit(self.x, self.p, self.q, self.targets, self.maxima)
        np.testing.assert_array_equal(net.theta_, original)
        self.assertEqual(net.loss_, first[0])
        self.assertFalse(net.converged_)
        self.assertIn("Non-finite", net.optimizer_message_)

    def test_fixed_date_weight_clamp_stays_finite_for_extreme_dates(self):
        extreme = self.x.copy()
        extreme[:, -1] = [-1e20, 1e20] * 4
        weights = self.net._unpack(self.net.theta_)
        context, (_, date_weights, denominators) = self.net._context(weights, extreme, self.p, self.q)
        self.assertTrue(np.isfinite(context).all())
        self.assertTrue(np.all(date_weights > 0))
        self.assertTrue(np.all(denominators > 0))

    def test_invalid_shapes_targets_and_hyperparameters_are_rejected(self):
        for prefixes in [[0, 4, 7], [2, 4, 9], [2, 4, 7.0]]:
            with self.subTest(prefixes=prefixes), self.assertRaises(ValueError):
                self.net.predict_index(self.x, prefixes, self.q)
        for target in [[1, 1, 2, 3, 4], [2, 1, 3, 4, 5], [1, 2, 3, 4, 10], [1.0, 2, 3, 4, 5]]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.net.log_prob(self.x, [4], self.q[:1], np.asarray([[target]]), [9])
        for settings in [{"threads": 0}, {"latent": 2.5}, {"max_seconds": 0},
                         {"index_loss_weight": -1}, {"l2": np.nan}]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                AutoregressiveSetNetwork(**settings)


if __name__ == "__main__":
    unittest.main()
