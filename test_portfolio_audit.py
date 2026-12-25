import math
import unittest
from itertools import combinations

import numpy as np

from portfolio_audit import best_hit_counts


class PortfolioAuditTests(unittest.TestCase):
    def test_best_of_all_tickets_matches_brute_force(self):
        rng = np.random.default_rng(42)
        for n in (5, 6, 8, 11, 13):
            outcomes = list(combinations(range(1, n + 1), 5))
            tickets = rng.permutation(outcomes)[:37, ::-1]
            lengths = (len(tickets), 1, min(5, len(tickets)), 1)
            histogram = best_hit_counts(tickets, n, lengths)
            self.assertEqual(histogram.dtype, np.int64)
            self.assertEqual(histogram.shape, (4, 6))
            for counts, length in zip(histogram, lengths):
                matches = [max(len(set(result).intersection(ticket)) for ticket in tickets[:length])
                           for result in outcomes]
                np.testing.assert_array_equal(counts, np.bincount(matches, minlength=6))

    def test_entire_pool_selected(self):
        tickets = list(combinations(range(1, 10), 5))
        counts = best_hit_counts(tickets, 9, [len(tickets)])
        np.testing.assert_array_equal(counts, [[0, 0, 0, 0, 0, len(tickets)]])

    def test_large_pool_defaults_and_closed_form(self):
        tickets = np.fromiter(combinations(range(1, 46), 5), dtype=(np.int8, 5), count=1000)
        counts = best_hit_counts(tickets)
        np.testing.assert_array_equal(counts[0], [math.comb(5, j) * math.comb(40, 5-j)
                                                   for j in range(6)])
        np.testing.assert_array_equal(counts[:, 5], [1, 10, 50, 100, 500, 1000])
        np.testing.assert_array_equal(counts.sum(axis=1), np.full(6, math.comb(45, 5)))
        self.assertTrue((counts >= 0).all())
        self.assertTrue((np.diff(counts.cumsum(axis=1), axis=0) <= 0).all())

    def test_invalid_cutoffs_and_tickets(self):
        row = [1, 2, 3, 4, 5]
        for lengths in ((), 1, [[1]], (0,), (2,), (1.,), (True,)):
            with self.assertRaises(ValueError):
                best_hit_counts([row], 9, lengths)
        for maximum in (4, 46, 9.0):
            with self.assertRaises(ValueError):
                best_hit_counts([row], maximum, [1])
        # Validate even rows beyond the longest prefix, including duplicates in a different order.
        for bad in ([2, 2, 3, 4, 5], [0, 2, 3, 4, 5], [257, 2, 3, 4, 5], row[::-1],
                    [1., 2., 3., 4., 5.], [1, 2, 3]):
            with self.assertRaises(ValueError):
                best_hit_counts([row, bad], 9, [1])


if __name__ == "__main__":
    unittest.main()
