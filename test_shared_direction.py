import itertools
import math
import unittest

import numpy as np
from scipy.special import softmax

from shared_direction import direction_probs


class SharedDirectionTests(unittest.TestCase):
    def test_exact_direction_against_all_small_pool_outcomes(self):
        rng = np.random.default_rng(42)
        for n in (5, 6, 8, 9):
            scores = rng.normal(size=n)
            combinations = np.asarray(list(itertools.combinations(range(n), 5)))
            weights = softmax(scores[combinations].sum(axis=1))
            for old_n in (5, 6, 8, 9):
                count = math.comb(old_n, 5)
                for rank in range(count):
                    delta = (np.arange(len(weights)) * max(1, count - 1)
                             - rank * max(1, len(weights) - 1))
                    reference = [weights[delta < 0].sum(), weights[delta == 0].sum(),
                                 weights[delta > 0].sum()]
                    np.testing.assert_allclose(direction_probs(scores, n, rank, old_n),
                                               reference, rtol=1e-12, atol=1e-14)

    def test_uniform_exact_cdf_in_large_pool_and_cross_pool_ties(self):
        for maximum, prior in ((45, 45), (45, 42), (42, 40), (40, 38)):
            count, old_count = math.comb(maximum, 5), math.comb(prior, 5)
            for rank in (0, 1, old_count // 2, old_count - 1):
                cutoff, remainder = divmod(rank * (count - 1), old_count - 1)
                expected = np.array([cutoff + (remainder != 0), int(remainder == 0),
                                     count - cutoff - 1]) / count
                actual = direction_probs(np.zeros(45), maximum, rank, prior)
                np.testing.assert_allclose(actual, expected, rtol=1e-13)

    def test_mask_and_large_scores_are_stable(self):
        scores = np.linspace(-1000, 1000, 45)
        baseline = direction_probs(scores[:40], 40, 12, 38)
        self.assertAlmostEqual(baseline.sum(), 1)
        scores[40:] = np.nan
        np.testing.assert_array_equal(direction_probs(scores, 40, 12, 38), baseline)
        self.assertGreater(baseline[2], 0.99)

    def test_illegal_previous_ranks_and_pools(self):
        for args in ((45, -1, 45), (5, 1, 5), (10, 0.5, 10), (4, 0, 5), (5, 0, 46)):
            with self.assertRaises(ValueError):
                direction_probs(np.zeros(45), *args)
        with self.assertRaises(ValueError):
            direction_probs(np.zeros(44), 45, 0, 45)


if __name__ == "__main__":
    unittest.main()
