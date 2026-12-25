from itertools import combinations
import unittest

import numpy as np
from scipy.optimize import check_grad
from scipy.special import softmax

from capacity_model import TicketGates, ticket_features, _objective
from shared_data import History


class TicketGateTests(unittest.TestCase):
    def test_features_wrap_and_permutation(self):
        tickets = np.array([[1, 45, 10, 17, 26], [3, 5, 7, 12, 26]])
        h = History()
        first = ticket_features(h, tickets, 45)
        np.testing.assert_array_equal(first[:, 0], [1, -1])
        self.assertEqual(first[1, 1], 1)
        np.testing.assert_array_equal(first[:, 2:], np.zeros((2, 2)))
        h.observe((1, 10, 17, 26, 45), 45)
        later = ticket_features(h, tickets, 45)
        self.assertTrue((later[0, 2:] > later[1, 2:]).all())
        np.testing.assert_allclose(later, ticket_features(h, tickets[:, ::-1], 45), atol=1e-14)

    def test_equal_number_marginals_despite_set_signal(self):
        n = 23
        sets = np.array(list(combinations(range(1, n + 1), 5)))
        h = History()
        feats = ticket_features(h, sets, n)
        for j in (0, 1):
            weights = softmax(0.9 * feats[:, j])
            self.assertGreater(weights.max(), 2 * weights.min())
            marginals = np.bincount(sets.ravel(), weights=np.repeat(weights, 5))[1:]
            np.testing.assert_allclose(marginals, 5 / n, atol=1e-12)

    def test_invalid_tickets(self):
        for row in ([1, 1, 3, 4, 5], [1, 2, 3, 4, 41], [1, 2, 3], [1, 2, 3, 4, 4.5]):
            with self.assertRaises(ValueError):
                ticket_features(History(), [row], 40)

    def test_gradient_and_scores(self):
        rng = np.random.default_rng(42)
        ctx = rng.normal(size=(11, 5))
        x = rng.normal(size=(11, 6, 4))
        labels = rng.integers(6, size=11)
        for width in (0, 3):
            theta = rng.normal(0, 0.1, size=10 * width + 4)
            args = (ctx, x, labels, width, 6.)
            err = check_grad(lambda v: _objective(v, *args)[0],
                             lambda v: _objective(v, *args)[1], theta)
            self.assertLess(err, 1e-5)
            net = TicketGates(width).fit(ctx, x, labels)
            np.testing.assert_allclose(net.scores(ctx, x[:, ::-1]), net.scores(ctx, x)[:, ::-1])
            if not width:
                np.testing.assert_allclose(net.gates(ctx)[0], net.gates(ctx)[-1])


if __name__ == "__main__":
    unittest.main()
