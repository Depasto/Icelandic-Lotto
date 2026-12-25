import itertools
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import approx_fprime
from scipy.special import logsumexp

from shared_network import (SharedNumberNetwork, inclusion_probabilities,
                            log_partition, log_prob)


class SharedNetworkTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = rng.normal(size=(4, 45, 3))
        self.pools = np.array([5, 6, 8, 45])
        self.y = np.array([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6],
                           [8, 6, 5, 4, 1], [1, 3, 9, 19, 45]])

    def test_exact_five_set_distribution_matches_enumeration(self):
        for n in (5, 6, 9):
            scores = self.x[0, :n, 0]
            combos = np.array(list(itertools.combinations(range(n), 5)))
            energies = scores[combos].sum(axis=1)
            expected = logsumexp(energies)
            self.assertAlmostEqual(log_partition(scores[None], n)[0], expected)
            prob = np.exp(energies - expected)
            observed = log_prob(np.tile(scores, (len(combos), 1)), n, combos[:, ::-1] + 1)
            np.testing.assert_allclose(np.exp(observed), prob, atol=1e-14)
            inclusion = np.zeros(n)
            for combo, p in zip(combos, prob):
                inclusion[combo] += p
            np.testing.assert_allclose(inclusion_probabilities(scores[None], n)[0],
                                       inclusion, atol=1e-14)

    def test_uniform_start_and_pool_masks(self):
        net = SharedNumberNetwork().fit(self.x, self.pools, self.y, max_iter=0)
        logits = net.logits(self.x, self.pools)
        np.testing.assert_array_equal(logits, 0)
        reference = [-math.log(math.comb(n, 5)) for n in self.pools]
        np.testing.assert_allclose(log_prob(logits, self.pools, self.y), reference, atol=1e-13)
        valid = np.arange(45) < self.pools[:, None]
        logits[~valid] = np.nan
        actual = inclusion_probabilities(logits, self.pools)
        np.testing.assert_allclose(actual, 5 * valid / self.pools[:, None])
        np.testing.assert_allclose(actual.sum(axis=1), 5)

    def test_every_gradient_matches_finite_differences(self):
        net = SharedNumberNetwork(hidden=3, l2=0.01)
        net._initialize(3)
        x, valid = net._features(self.x, self.pools)
        theta = np.random.default_rng(42).normal(size=len(net.theta_))
        loss, grad = net._objective(theta, x, valid, self.y - 1)
        numerical = approx_fprime(theta, lambda p: net._objective(p, x, valid, self.y - 1)[0],
                                 epsilon=1e-7)
        np.testing.assert_allclose(grad, numerical, atol=2e-7, rtol=2e-5)
        nll = -log_prob(net.logits(x, self.pools, theta), self.pools, self.y).mean()
        self.assertAlmostEqual(loss, nll + 0.5 * net.l2 * (theta @ theta))

    def test_shared_rule_permutation_equivariance_and_no_cross_row_dependence(self):
        net = SharedNumberNetwork().fit(self.x, self.pools, self.y, max_iter=3)
        original = net.logits(self.x, self.pools)
        permuted = self.x.copy()
        order = np.random.default_rng(1).permutation(45)
        permuted[-1] = self.x[-1, order]
        permuted[1, 6:] = np.nan
        predicted = net.logits(permuted, self.pools)
        np.testing.assert_allclose(predicted[:-1], original[:-1], atol=1e-14)
        np.testing.assert_allclose(predicted[-1], original[-1, order], atol=1e-14)
        np.testing.assert_allclose(original.sum(axis=1), 0, atol=1e-13)
        np.testing.assert_array_equal(original[np.arange(45) >= self.pools[:, None]], 0)
        np.testing.assert_allclose(net.logits(self.x[:1], self.pools[:1]), original[:1])

    def test_fit_transfers_rule_to_previously_unavailable_numbers(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(100, 45, 1))
        # The target always contains the five highest-scoring numbers.
        train = np.argsort(x[:80, :10, 0], axis=1)[:, -5:] + 1
        test = np.argsort(x[80:, :, 0], axis=1)[:, -5:] + 1
        net = SharedNumberNetwork().fit(x[:80], 10, train, max_iter=20, max_seconds=3)
        start = net.logits(x[80:], 45, net.snapshots_[0])
        learned = net.logits(x[80:], 45, net.snapshots_[20])
        self.assertGreater(log_prob(learned, 45, test).mean(),
                           log_prob(start, 45, test).mean() + 1)
        self.assertFalse(net.timed_out_)
        self.assertTrue({0, 1, 3, 8, 20}.issubset(net.snapshots_))
        np.testing.assert_array_equal(net.snapshots_[20], net.theta_)

    def test_convergence_carries_last_weights_to_later_checkpoints(self):
        net = SharedNumberNetwork(l2=0).fit(self.x[:1], 5, self.y[:1], max_iter=10)
        self.assertTrue(net.converged_)
        self.assertLess(net.iterations_, 10)
        for k in (0, 1, 3, 8, 10):
            np.testing.assert_array_equal(net.snapshots_[k], net.theta_)
            self.assertFalse(np.shares_memory(net.snapshots_[k], net.theta_))

    def test_timeout_does_not_invent_unreached_checkpoints(self):
        with patch("shared_network.time.monotonic", side_effect=[0, 1, 2]):
            net = SharedNumberNetwork().fit(self.x, self.pools, self.y, max_seconds=0.1)
        self.assertTrue(net.details()["timed_out"])
        self.assertEqual(net.iterations_, 0)
        self.assertEqual(list(net.snapshots_), [0])
        np.testing.assert_array_equal(net.theta_, net.snapshots_[0])

    def test_invalid_targets_and_pools(self):
        for values in ([1, 1, 2, 3, 4], [1, 2, 3, 4, 6], [1, 2, 3, 4, 0],
                       [1, 2, 3, 4, 4.5]):
            with self.assertRaises(ValueError):
                log_prob(np.zeros((1, 45)), 5, [values])
        with self.assertRaises(ValueError):
            log_partition(np.zeros((1, 45)), 46)
        with self.assertRaises(ValueError):
            SharedNumberNetwork().fit(self.x, self.pools, self.y, max_seconds=0)


if __name__ == "__main__":
    unittest.main()
