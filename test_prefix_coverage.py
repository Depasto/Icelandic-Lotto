import itertools
import unittest

import numpy as np

from prefix_coverage import coverage_counts


class PrefixCoverageTests(unittest.TestCase):
    def test_intersecting_tickets_match_exhaustive_full_outcomes(self):
        rng = np.random.default_rng(42)
        for maximum in (5, 6, 8, 10, 12):
            outcomes = list(itertools.combinations(range(1, maximum + 1), 5))
            tickets = np.asarray(outcomes)[rng.permutation(len(outcomes))[:20], ::-1]
            cutoffs = (len(tickets), 1, min(5, len(tickets)), 1)
            counts = coverage_counts(tickets, maximum, cutoffs)
            self.assertEqual(counts.dtype, np.int64)
            expected = []
            for stop in cutoffs:
                best = [max(len(set(outcome).intersection(ticket)) for ticket in tickets[:stop])
                        for outcome in outcomes]
                expected.append([sum(k >= 3 for k in best), sum(k >= 4 for k in best)])
            np.testing.assert_array_equal(counts, expected)

    def test_duplicates_cannot_inflate_coverage_at_default_cutoffs(self):
        tickets = np.tile([5, 4, 3, 2, 1], (1000, 1))
        counts = coverage_counts(tickets, 10)
        np.testing.assert_array_equal(counts, np.tile([126, 26], (4, 1)))

    def test_disjoint_tickets_have_no_overlap_even_at_three_matches(self):
        # A five-number outcome cannot match triples from two disjoint tickets.
        tickets = np.arange(1, 46).reshape(9, 5)
        lengths = np.arange(1, 10)
        counts = coverage_counts(tickets, 45, lengths)
        np.testing.assert_array_equal(counts, lengths[:, None] * [8001, 201])

    def test_invalid_cutoffs_and_tickets(self):
        tickets = np.tile([1, 2, 3, 4, 5], (12, 1))
        for cutoffs in [(0,), (13,), (1.5,), (), [[2]]]:
            with self.assertRaises(ValueError):
                coverage_counts(tickets, 10, cutoffs)
        for row in ([1, 1, 2, 3, 4], [1, 2, 3, 4, 11], [0, 2, 3, 4, 5], [1., 2., 3., 4., 5.]):
            with self.assertRaises(ValueError):
                coverage_counts([row], 10, (1,))


if __name__ == "__main__":
    unittest.main()
