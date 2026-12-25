"""Tiny synthetic checks for learned number and causal draw relations."""

import itertools
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import approx_fprime

from relational_network import RelationalSetNetwork
from set_data import RecordFeaturizer


def synthetic_records(combinations, maxima):
    draws = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=len(combinations), freq="7D"),
                          "combination": combinations, "maximum": maxima})
    old = RecordFeaturizer().fit(draws).transform(draws).astype(np.float64)
    delta = np.r_[0.0, np.diff(old[:, 95])]
    has_previous = np.r_[0.0, np.ones(len(draws) - 1)]
    return np.column_stack([old[:, :97], delta, np.sign(delta), has_previous, old[:, 97]])


class RelationalNetworkTests(unittest.TestCase):
    def setUp(self):
        self.x = synthetic_records([(1, 2, 3, 4, 5), (1, 2, 4, 5, 6), (2, 3, 4, 5, 7),
                                    (1, 3, 4, 6, 8), (2, 3, 5, 6, 8), (1, 4, 5, 7, 9)],
                                   [5, 6, 7, 8, 8, 9])
        self.p = np.asarray([2, 4, 6])
        self.q = np.asarray([[7 / 45, 0.4, 0.5], [8 / 45, 0.8, 0.8], [9 / 45, 1.2, 1.0]])
        self.targets = np.asarray([[1, 2, 3, 5, 7], [1, 3, 4, 6, 8], [2, 3, 5, 7, 9]])
        self.maxima = np.asarray([7, 8, 9])
        self.net = RelationalSetNetwork(latent=2, hidden=3, number_dim=2, key_dim=2,
                                       l2=0, threads=1, max_iter=4, max_seconds=2)
        self.net._initialize(101, 3)

    def test_all_parameter_gradients_include_real_attention_and_number_pair_signal(self):
        args = (self.x, self.p, self.q, self.targets, self.maxima)
        _, analytic = self.net._objective(self.net.theta_, *args)
        numerical = approx_fprime(self.net.theta_, lambda theta: self.net._objective(theta, *args)[0], epsilon=1e-6)
        np.testing.assert_allclose(analytic, numerical, atol=4e-7, rtol=1e-3)
        for name in ("number_embedding", "attention_query_weight", "attention_key_weight",
                     "attention_value_weight", "relation_weight", "index_weight"):
            with self.subTest(parameter=name):
                self.assertGreater(np.linalg.norm(analytic[self.net.slices_[name]]), 1e-8)
        encoder_gradient = analytic[self.net.slices_["encoder_weight"]].reshape(self.net.shapes_["encoder_weight"])
        self.assertGreater(np.linalg.norm(encoder_gradient[103:]), 1e-8)

    def test_number_pair_features_equal_all_ten_pair_products(self):
        weights = self.net._unpack(self.net.theta_)
        _, cache = self.net._relational_states(weights, self.x)
        expected = np.mean([cache["embedded"][:, left] * cache["embedded"][:, right]
                            for left, right in itertools.combinations(range(5), 2)], axis=0)
        np.testing.assert_allclose(cache["pair_mean"], expected, atol=1e-15)
        np.testing.assert_array_equal(cache["indices"][0], np.arange(5))

    def test_linear_attention_equals_explicit_strictly_past_attention(self):
        weights = self.net._unpack(self.net.theta_)
        _, cache = self.net._relational_states(weights, self.x)
        np.testing.assert_array_equal(cache["attention"][0], 0)
        for row in range(1, len(self.x)):
            scores = cache["key"][:row] @ cache["query"][row]
            expected = (scores / scores.sum()) @ cache["value"][:row]
            np.testing.assert_allclose(cache["attention"][row], expected, atol=1e-14)
        np.testing.assert_allclose(cache["attention"][1], cache["value"][0], atol=1e-14)

    def test_appending_draws_preserves_earlier_relational_states(self):
        weights = self.net._unpack(self.net.theta_)
        first, _ = self.net._relational_states(weights, self.x[:3])
        full, _ = self.net._relational_states(weights, self.x)
        np.testing.assert_array_equal(first, full[:3])

    def test_historical_change_features_enter_before_attention(self):
        weights = self.net._unpack(self.net.theta_)
        _, before = self.net._relational_states(weights, self.x)
        changed = self.x.copy()
        changed[2, 97:100] = [0.8, 1, 1]
        _, after = self.net._relational_states(weights, changed)
        self.assertGreater(np.linalg.norm(before["state"][2] - after["state"][2]), 1e-6)
        self.assertGreater(np.linalg.norm(before["key"][2] - after["key"][2]), 1e-6)
        self.assertGreater(np.linalg.norm(before["attention"][3:] - after["attention"][3:]), 1e-6)
        np.testing.assert_array_equal(before["relational"][:2], after["relational"][:2])

    def test_future_nan_rows_do_not_affect_outputs_or_samples(self):
        candidates = self.targets[:1, None, :]
        logp = self.net.log_prob(self.x, [3], self.q[:1], candidates, [9])
        index = self.net.predict_index(self.x, [3], self.q[:1])
        sample = self.net.sample(self.x, 3, self.q[0], 9, 20, 77)
        future = self.x.copy()
        future[3:] = np.nan
        np.testing.assert_array_equal(logp, self.net.log_prob(future, [3], self.q[:1], candidates, [9]))
        np.testing.assert_array_equal(index, self.net.predict_index(future, [3], self.q[:1]))
        np.testing.assert_array_equal(sample, self.net.sample(future, 3, self.q[0], 9, 20, 77))

    def test_small_pool_probabilities_normalize_and_zero_residual_is_uniform(self):
        for maximum in [5, 6, 8]:
            candidates = np.asarray(list(itertools.combinations(range(1, maximum + 1), 5)))[None]
            logp = self.net.log_prob(self.x, [4], self.q[:1], candidates, [maximum])
            self.assertAlmostEqual(float(np.exp(logp).sum()), 1, places=12)
        self.net.theta_[:] = 0
        candidates = np.asarray(list(itertools.combinations(range(1, 9), 5)))[None]
        logp = self.net.log_prob(self.x, [4], self.q[:1], candidates, [8])
        np.testing.assert_allclose(logp, -math.log(math.comb(8, 5)), atol=1e-14)
        np.testing.assert_array_equal(self.net.predict_index(self.x, self.p, self.q), 0.5)

    def test_sampling_is_legal_and_deterministic_for_all_historical_pools(self):
        for maximum in [5, 38, 40, 42, 45]:
            sample = self.net.sample(self.x, 4, self.q[0], maximum, 32, 12)
            with self.subTest(maximum=maximum):
                self.assertTrue(np.all(sample[:, 1:] > sample[:, :-1]))
                self.assertGreaterEqual(int(sample.min()), 1)
                self.assertLessEqual(int(sample.max()), maximum)
                np.testing.assert_array_equal(sample, self.net.sample(self.x, 4, self.q[0], maximum, 32, 12))

    def test_tiny_fit_learns_labels_and_survives_joblib_roundtrip(self):
        targets = np.tile([1, 2, 3, 4, 5], (3, 1))
        maxima = np.full(3, 7)
        net = RelationalSetNetwork(latent=2, hidden=4, number_dim=2, key_dim=2,
                                   threads=1, max_iter=35, max_seconds=2, index_loss_weight=1)
        net._initialize(101, 3)
        initial = net._objective(net.theta_, self.x, self.p, self.q, targets, maxima)[0]
        net.fit(self.x, self.p, self.q, targets, maxima)
        self.assertLess(net.loss_, initial - 1)
        self.assertLess(net.details()["training_index_mse"], 0.02)
        self.assertTrue(net.details()["change_features_enter_before_relations"])
        logp = net.log_prob(self.x, self.p, self.q, targets[:, None], maxima)
        self.assertTrue(np.all(np.exp(logp) > 0.9))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "relational.joblib"
            joblib.dump(net, path)
            loaded = joblib.load(path)
            np.testing.assert_array_equal(logp, loaded.log_prob(self.x, self.p, self.q, targets[:, None], maxima))
            np.testing.assert_array_equal(net.predict_index(self.x, self.p, self.q),
                                           loaded.predict_index(self.x, self.p, self.q))
            np.testing.assert_array_equal(net.sample(self.x, 4, self.q[0], 7, 12),
                                           loaded.sample(self.x, 4, self.q[0], 7, 12))

    def test_time_budget_retains_finite_model(self):
        net = RelationalSetNetwork(latent=2, hidden=3, number_dim=2, key_dim=2,
                                   threads=1, max_seconds=0.5)
        with patch("autoregressive_network.time.monotonic", side_effect=[0, 1, 1]):
            net.fit(self.x, self.p, self.q, self.targets, self.maxima)
        self.assertEqual(net.evaluations_, 1)
        self.assertFalse(net.converged_)
        self.assertIn("Time budget", net.optimizer_message_)
        self.assertTrue(np.isfinite(net.theta_).all())
        self.assertTrue(np.isfinite(net.predict_index(self.x, self.p, self.q)).all())

    def test_invalid_layout_chronology_or_number_membership_is_rejected(self):
        with self.assertRaises(ValueError):
            self.net.predict_index(self.x[:, :98], self.p, self.q)
        with self.assertRaises(ValueError):
            self.net.predict_index(self.x[::-1], self.p, self.q)
        for column, value in [(0, 3), (96, 1.1), (50, 1)]:
            invalid = self.x.copy()
            invalid[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                self.net.predict_index(invalid, self.p, self.q)


if __name__ == "__main__":
    unittest.main()
