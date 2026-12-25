import itertools
import math
import unittest

import numpy as np

from model import rank_combination
from overlap_scoring import (DEFAULT_POINTS, hits_to_points, match_counts,
                             overlap_summary, uniform_hit_distribution)


class OverlapScoringTests(unittest.TestCase):
    def test_intersection_counts_ignore_number_order_and_use_each_pool(self):
        actual = [(1, 2, 3, 4, 38), (2, 8, 17, 26, 40), (3, 9, 20, 33, 42), (1, 2, 3, 4, 45)]
        predicted = [(38, 4, 3, 2, 1), (2, 8, 17, 26, 39), (3, 9, 20, 34, 41), (5, 6, 7, 8, 9)]
        np.testing.assert_array_equal(match_counts(actual, predicted, [38, 40, 42, 45]), [5, 4, 3, 0])
        np.testing.assert_array_equal(match_counts(actual, predicted, 45), [5, 4, 3, 0])
        self.assertEqual(match_counts([], [], []).shape, (0,))

    def test_four_matches_outrank_adjacent_rank_with_one_match(self):
        actual = (1, 3, 4, 5, 6)
        adjacent = (1, 2, 43, 44, 45)
        four_matches = (2, 3, 4, 5, 6)
        actual_rank = rank_combination(actual, 45)
        self.assertEqual(abs(actual_rank - rank_combination(adjacent, 45)), 1)
        self.assertGreater(abs(actual_rank - rank_combination(four_matches, 45)), 1000)
        hits = match_counts([actual, actual], [adjacent, four_matches], 45)
        np.testing.assert_array_equal(hits, [1, 4])
        self.assertGreater(hits_to_points(hits)[1], hits_to_points(hits)[0])

    def test_five_matches_receive_the_maximum_reward(self):
        rewards = hits_to_points(np.arange(6))
        np.testing.assert_array_equal(rewards, DEFAULT_POINTS)
        self.assertEqual(rewards[5], 100)
        self.assertTrue(np.all(rewards[:5] < rewards[5]))
        self.assertGreater(rewards[3] - rewards[2], rewards[2] - rewards[1])
        np.testing.assert_array_equal(hits_to_points([3, 5], points=(0, 0, 0, 1, 10, 100)), [1, 100])

    def test_summary_reports_events_and_zero_fills_histogram(self):
        summary = overlap_summary([0, 3, 3, 4, 5])
        self.assertEqual(summary["samples"], 5)
        self.assertEqual(summary["hit_histogram"], {"0": 1, "1": 0, "2": 0, "3": 2, "4": 1, "5": 1})
        self.assertEqual(summary["mean_hits"], 3)
        self.assertEqual(summary["at_least_3_count"], 4)
        self.assertEqual(summary["at_least_3_rate"], 0.8)
        self.assertEqual(summary["at_least_4_count"], 2)
        self.assertEqual(summary["at_least_4_rate"], 0.4)
        self.assertEqual(summary["exact5_count"], 1)
        self.assertEqual(summary["exact5_rate"], 0.2)
        self.assertEqual(summary["mean_overlap_points"], 40)

    def test_uniform_probabilities_match_exhaustive_small_pools(self):
        for maximum in [5, 6, 8, 10]:
            actual = tuple(range(maximum - 4, maximum + 1))
            combinations = list(itertools.combinations(range(1, maximum + 1), 5))
            hits = [len(set(actual).intersection(candidate)) for candidate in combinations]
            expected = np.bincount(hits, minlength=6) / len(combinations)
            with self.subTest(maximum=maximum):
                np.testing.assert_allclose(uniform_hit_distribution(maximum), expected)
                np.testing.assert_allclose(uniform_hit_distribution(maximum, actual), expected)
                self.assertAlmostEqual(float(np.dot(np.arange(6), expected)), 25 / maximum)

    def test_exclusion_probabilities_match_enumeration_and_deduplicate_sets(self):
        maximum = 8
        actual = (1, 3, 5, 7, 8)
        excluded = [actual, tuple(reversed(actual)), (1, 2, 3, 4, 5), (1, 2, 3, 4, 8)]
        unique = {tuple(sorted(candidate)) for candidate in excluded}
        remaining = [candidate for candidate in itertools.combinations(range(1, maximum + 1), 5)
                     if candidate not in unique]
        hits = [len(set(actual).intersection(candidate)) for candidate in remaining]
        expected = np.bincount(hits, minlength=6) / len(remaining)
        probabilities = uniform_hit_distribution(maximum, actual, excluded)
        np.testing.assert_allclose(probabilities, expected)
        self.assertEqual(probabilities[5], 0)
        self.assertAlmostEqual(float(probabilities.sum()), 1)

    def test_pool_change_exclusions_use_full_sets_and_ignore_unavailable_sets(self):
        actual = (1, 2, 3, 4, 5)
        history = [actual, tuple(reversed(actual)), (1, 2, 3, 4, 45)]
        np.testing.assert_allclose(uniform_hit_distribution(38, actual, history),
                                   uniform_hit_distribution(38, actual, [actual]))
        self.assertEqual(uniform_hit_distribution(45, actual, history)[5], 0)
        total = math.comb(45, 5)
        without_actual = uniform_hit_distribution(45, actual, [(1, 2, 3, 4, 45)])
        self.assertEqual(without_actual[5], 1 / (total - 1))

    def test_large_pool_formula_and_rare_event_expectations(self):
        probabilities = uniform_hit_distribution(45)
        self.assertAlmostEqual(float(probabilities.sum()), 1)
        self.assertEqual(probabilities[5], 1 / math.comb(45, 5))
        self.assertEqual(probabilities[4], 5 * 40 / math.comb(45, 5))
        self.assertEqual(probabilities[3], 10 * math.comb(40, 2) / math.comb(45, 5))
        self.assertLess(float(1000 * probabilities[5]), 1)

    def test_invalid_combinations_pools_and_lengths_are_rejected(self):
        valid = (1, 2, 3, 4, 5)
        for invalid in [(1, 1, 2, 3, 4), (0, 2, 3, 4, 5), (1, 2, 3, 4, 46),
                        (1, 2, 3, 4), (True, 2, 3, 4, 5), (1.0, 2, 3, 4, 5), None]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                match_counts([valid], [invalid], 45)
        for maximum in [4, 46, True, 45.0]:
            with self.subTest(maximum=maximum), self.assertRaises(ValueError):
                uniform_hit_distribution(maximum)
        with self.assertRaises(ValueError):
            match_counts([valid], [], 45)
        with self.assertRaises(ValueError):
            match_counts([valid], [valid], [38, 45])
        with self.assertRaises(ValueError):
            match_counts([valid], [(1, 2, 3, 4, 40)], 38)
        with self.assertRaises(ValueError):
            uniform_hit_distribution(38, (1, 2, 3, 4, 40))

    def test_invalid_hits_rewards_and_empty_summary_are_rejected(self):
        for hits in [[-1], [6], [1.0], [True, 1], [[1]], 1]:
            with self.subTest(hits=hits), self.assertRaises(ValueError):
                hits_to_points(hits)
        for points in [(0, 1), (0, 1, 3, 20, 60, np.nan), (0, 1, 3, 20, 60, np.inf),
                       (-1, 1, 3, 20, 60, 100), (0, 1, 20, 3, 60, 100)]:
            with self.subTest(points=points), self.assertRaises(ValueError):
                hits_to_points([3], points)
        with self.assertRaises(ValueError):
            overlap_summary([])

    def test_exclusion_requires_actual_and_cannot_exhaust_prediction_space(self):
        actual = (1, 2, 3, 4, 5)
        with self.assertRaisesRegex(ValueError, "actual_combination is required"):
            uniform_hit_distribution(45, excluded=[actual])
        with self.assertRaisesRegex(ValueError, "No unseen"):
            uniform_hit_distribution(5, actual, [actual])
        all_six = list(itertools.combinations(range(1, 7), 5))
        with self.assertRaisesRegex(ValueError, "No unseen"):
            uniform_hit_distribution(6, actual, all_six)
        with self.assertRaises(ValueError):
            uniform_hit_distribution(38, actual, [(1, 2, 3, 4, 46)])
        with self.assertRaises(ValueError):
            uniform_hit_distribution(38, actual, [(1, 1, 2, 3, 4)])


if __name__ == "__main__":
    unittest.main()
