import itertools
import math
import unittest

import numpy as np
import pandas as pd

from calibrated_interval import calibrated_interval_features
from model import unrank_combination


def _draws(pools, ranks):
    return pd.DataFrame({
        "date": pd.date_range("2020-01-04", periods=len(pools), freq="D"),
        "maximum": pools,
        "combination": [unrank_combination(int(rank), int(n)) for n, rank in zip(pools, ranks)],
    })


class CalibratedIntervalTests(unittest.TestCase):
    def test_prequential_weights_and_lifts_match_small_exhaustive_reference(self):
        pools = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10]
        ranks = [1, 41, 5, 41, 8, 95, 95, 95, 251, 251]
        values, details = calibrated_interval_features(_draws(pools, ranks))
        q = [r / (math.comb(n, 5) - 1) for n, r in zip(pools, ranks)]
        contexts = [None, None] + [(min(3, int(4 * q[t - 1])), np.sign(q[t - 1] - q[t - 2]))
                                    for t in range(2, len(pools))]
        past_bins = []
        prior = np.ones(3)
        for t, n in enumerate(pools):
            outcomes = np.array(list(itertools.combinations(range(n), 5)))
            edges = [i * len(outcomes) // 10 for i in range(11)]
            same = [b for i, b in enumerate(past_bins) if t >= 2 and contexts[i] == contexts[t]]
            probabilities = []
            for j in range(10):
                uniform = (edges[j + 1] - edges[j]) / len(outcomes)
                marginal = (past_bins.count(j) + 50 * uniform) / (len(past_bins) + 50)
                local = (same.count(j) + 50 * marginal) / (len(same) + 50)
                probabilities.append(np.array([uniform, marginal, local]))
            posterior = prior / prior.sum()
            row = details.iloc[t]
            np.testing.assert_allclose([row.w_uniform, row.w_global, row.w_context], posterior)
            windows = [sum(p @ posterior for p in probabilities[j:j + 3]) for j in range(8)]
            first = next(j for j, p in enumerate(windows) if abs(p - max(windows)) < 1e-14)
            low, stop = edges[first], edges[first + 3]
            self.assertEqual((row.lower_rank, row.upper_rank), (low, stop - 1))
            self.assertAlmostEqual(row.predicted_mass, windows[first])
            self.assertAlmostEqual(row.uniform_mass, (stop - low) / len(outcomes))
            weights = np.full(len(outcomes), (1 - windows[first]) / (len(outcomes) - stop + low))
            weights[low:stop] = windows[first] / (stop - low)
            inclusion = [weights[(outcomes == number).any(axis=1)].sum() for number in range(n)]
            np.testing.assert_allclose(values[t, :n, 0], np.array(inclusion) / (5 / n) - 1, atol=1e-13)
            np.testing.assert_array_equal(values[t, n:], 0)
            bucket = next(j for j in range(10) if edges[j] <= ranks[t] < edges[j + 1])
            prior *= probabilities[bucket]
            past_bins.append(bucket)

    def test_current_and_future_outcomes_are_excluded_from_all_weights(self):
        draws = _draws([38, 40, 42, 42, 45, 45], [0, 100000, 50, 400000, 700000, 0])
        prefix, forecast = calibrated_interval_features(draws.iloc[:4], next_maximum=45)
        for changed in [False, True]:
            if changed:
                draws.at[4, "combination"] = (1, 2, 3, 4, 5)
                draws.at[5, "combination"] = (41, 42, 43, 44, 45)
            values, details = calibrated_interval_features(draws)
            np.testing.assert_array_equal(values[:5], prefix)
            pd.testing.assert_frame_equal(details.iloc[:5], forecast)

    def test_seeded_uniform_and_alternating_decile_histories(self):
        count = 500
        n = 10
        total = math.comb(n, 5)
        random_ranks = np.random.default_rng(42).integers(total, size=count)
        _, random = calibrated_interval_features(_draws([n] * count, random_ranks), next_maximum=n)
        self.assertGreater(random.w_uniform.iloc[-1], 0.9)
        alternating = _draws([n] * count, [0, total - 1] * (count // 2))
        values, strong = calibrated_interval_features(alternating, next_maximum=n)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.isfinite(strong.to_numpy()).all())
        self.assertGreater(strong.w_context.iloc[-1], 0.99)
        self.assertGreater(strong.predicted_mass.iloc[-1], 0.85)
        self.assertEqual(strong.lower_rank.iloc[-1], 0)
        self.assertEqual(strong.upper_rank.iloc[-2], total - 1)

    def test_tiny_pools_and_flat_prediction_stay_neutral(self):
        draws = _draws([5, 6, 6], [0, 5, 2])
        values, details = calibrated_interval_features(draws, next_maximum=25)
        np.testing.assert_array_equal(values, 0)
        np.testing.assert_array_equal(details.predicted_mass, details.uniform_mass)
        np.testing.assert_allclose(details[["w_uniform", "w_global", "w_context"]], 1 / 3)
        self.assertEqual(details.lower_rank.tolist(), [0, 0, 0, 0])
        self.assertEqual(details.upper_rank.tolist(), [0, 5, 5, 3 * math.comb(25, 5) // 10 - 1])
        with self.assertRaises(ValueError):
            calibrated_interval_features(draws.iloc[::-1])
        with self.assertRaises(ValueError):
            calibrated_interval_features(draws, next_maximum=46)


if __name__ == "__main__":
    unittest.main()
