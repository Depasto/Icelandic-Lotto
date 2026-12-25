import itertools
import unittest

import numpy as np
import pandas as pd

from draw_stability import _fixed_contrasts, analyze, null_moments, sample_histories, statistics


class DrawStabilityTests(unittest.TestCase):
    def test_exact_moments_match_all_small_pool_outcomes(self):
        for n in (6, 7, 10):
            current = np.array(list(itertools.combinations(range(1, n + 1), 5)))
            previous = np.tile([5, 1, 4, 3, 2], (len(current), 1))
            actual = statistics(np.stack([previous, current], axis=2))[:, :, 1]
            means, variances = null_moments([n])
            np.testing.assert_allclose(actual.mean(axis=0), means[:, 0], atol=1e-14)
            np.testing.assert_allclose(actual.var(axis=0), variances[:, 0], atol=1e-14)

    def test_uniform_subsets_respect_every_pool_and_repeat_across_draws(self):
        pools = np.array([6] * 1000 + [38, 40, 42, 45])
        samples = sample_histories(np.random.default_rng(42), pools, 10)
        self.assertTrue(np.all(samples >= 1))
        self.assertTrue(np.all(samples <= pools))
        self.assertTrue(np.all(np.diff(np.sort(samples, axis=1), axis=1) > 0))
        # For N=6 each of the six possible subsets should occur about 1/6 of the time.
        omissions = 21 - samples[:, :, :1000].sum(axis=1)
        np.testing.assert_allclose(np.bincount(omissions.ravel())[1:] / omissions.size,
                                   1 / 6, atol=0.02)

    def test_fixed_comparison_uses_only_within_period_overlaps(self):
        numbers = np.array([[[1, 2, 3, 4, 5]] * 3 + [[6, 7, 8, 9, 10]] * 3]).transpose(0, 2, 1)
        z, means, counts = _fixed_contrasts(numbers, statistics(numbers), 3, 3, 10)
        self.assertEqual(means[0][0, 3], 5)
        self.assertEqual(means[1][0, 3], 5)
        self.assertEqual(z[0, 3], 0)
        self.assertEqual(z.shape, (1, 14))
        self.assertEqual(counts[0][0, 0], 3)
        self.assertEqual(counts[1][0, 0], 0)

    def test_detects_large_planted_shift_and_returns_correct_date(self):
        draws = pd.DataFrame({"date": pd.date_range("2008-05-17", periods=78, freq="7D"),
                              "maximum": 40, "combination": [(1, 2, 3, 4, 5)] * 39
                              + [(36, 37, 38, 39, 40)] * 39})
        report = analyze(draws, repetitions=99, min_side=10)
        self.assertEqual(report["primary_scan"]["first_date_after_split"], "2009-02-14")
        self.assertEqual(report["primary_scan"]["p"], 0.01)
        self.assertEqual(report["secondary_fixed_2009_02_14"]["p"], 0.01)
        self.assertEqual(report["by_pool"][0]["indicators"]["overlap_with_previous"]["samples"], 77)
        self.assertEqual(report["secondary_pool_changes"], [])


if __name__ == "__main__":
    unittest.main()
