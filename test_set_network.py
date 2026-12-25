"""Small CPU-only correctness checks; these are not forecasting benchmarks."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from scipy.optimize import approx_fprime

from set_network import SetNetwork


class SetNetworkTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(128)
        self.x = rng.normal(size=(8, 4))
        self.p = np.array([2, 4, 7])
        self.q = rng.normal(size=(3, 3))
        self.c = rng.normal(size=(3, 5, 6))
        self.r = rng.uniform(size=(3, 5))
        self.net = SetNetwork(latent=3, hidden=4, max_iter=4, max_seconds=2)
        self.net._initialize(4, 3, 6)

    def test_all_parameter_gradients_including_prefix_moments(self):
        args = (self.x, self.p, self.q, self.c, self.r)
        _, analytic = self.net._objective(self.net.theta_, *args)
        numerical = approx_fprime(self.net.theta_, lambda t: self.net._objective(t, *args)[0], epsilon=1e-6)
        np.testing.assert_allclose(analytic, numerical, atol=2e-7, rtol=2e-4)
        # Encoder must receive a learning signal, not only the candidate prior.
        self.assertGreater(np.linalg.norm(analytic[self.net.slices_["encoder_weight"]]), 1e-5)

    def test_future_records_cannot_change_predictions(self):
        before = self.net.score(self.x, [4], self.q[:1], self.c[:1])
        future = self.x.copy()
        future[4:] = 999
        after = self.net.score(future, [4], self.q[:1], self.c[:1])
        np.testing.assert_array_equal(before, after)

    def test_history_is_a_set_but_has_candidate_specific_effects(self):
        before = self.net.score(self.x, [8], self.q[:1], self.c[:1])
        permuted = self.net.score(self.x[[5, 3, 1, 0, 7, 2, 6, 4]], [8], self.q[:1], self.c[:1])
        np.testing.assert_allclose(before, permuted, atol=1e-14)
        changed = self.net.score(self.x + 2, [8], self.q[:1], self.c[:1])
        self.assertGreater(float(np.ptp(changed - before)), 1e-4)

    def test_candidate_order_only_permutes_scores(self):
        before = self.net.score(self.x, self.p, self.q, self.c)
        order = [4, 0, 3, 1, 2]
        after = self.net.score(self.x, self.p, self.q, self.c[:, order])
        np.testing.assert_allclose(before[:, order], after, atol=1e-14)

    def test_optimization_learns_candidate_preference_and_serializes(self):
        # A tiny known ranking problem checks the optimizer direction end-to-end.
        net = SetNetwork(latent=3, hidden=4, max_iter=35, max_seconds=2, entropy=0.005)
        rewards = np.zeros_like(self.r)
        rewards[:, 2] = 1
        net._initialize(4, 3, 6)
        initial = net._objective(net.theta_, self.x, self.p, self.q, self.c, rewards)[0]
        net.fit(self.x, self.p, self.q, self.c, rewards)
        self.assertLess(net.loss_, initial - 0.3)
        predictions = net.score(self.x, self.p, self.q, self.c)
        np.testing.assert_array_equal(np.argmax(predictions, axis=1), [2, 2, 2])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "network.joblib"
            joblib.dump(net, path)
            loaded = joblib.load(path)
            np.testing.assert_array_equal(predictions, loaded.score(self.x, self.p, self.q, self.c))

    def test_time_budget_preserves_evaluated_model(self):
        net = SetNetwork(latent=3, hidden=4, max_seconds=0.5)
        with patch("set_network.time.monotonic", side_effect=[0, 1, 1]):
            net.fit(self.x, self.p, self.q, self.c, self.r)
        self.assertEqual(net.evaluations_, 1)
        self.assertFalse(net.converged_)
        self.assertIn("Time budget", net.optimizer_message_)
        self.assertTrue(np.isfinite(net.score(self.x, self.p, self.q, self.c)).all())

    def test_invalid_prefix_or_rewards_are_rejected(self):
        for prefix in ([0, 4, 7], [2, 4, 9], [2, 4, 7.5]):
            with self.assertRaises(ValueError):
                self.net.score(self.x, prefix, self.q, self.c)
        with self.assertRaises(ValueError):
            self.net.fit(self.x, self.p, self.q, self.c, self.r + 1)


if __name__ == "__main__":
    unittest.main()
