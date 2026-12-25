import itertools
import math
import unittest

import numpy as np
import pandas as pd

from model import unrank_combination
from rank_interval import _deciles, rank_interval_features


def _draws(pools, ranks):
    return pd.DataFrame({
        "date": pd.date_range("2020-01-04", periods=len(pools), freq="7D"),
        "maximum": pools,
        "combination": [unrank_combination(r, n) for n, r in zip(pools, ranks)],
    })


class RankIntervalTests(unittest.TestCase):
    def test_decile_counts_match_exhaustive_enumeration(self):
        for n in (7, 8, 10, 12):
            outcomes = list(itertools.combinations(range(n), 5))
            edges, counts = _deciles(n)
            for j in range(10):
                start = j * len(outcomes) // 10
                stop = (j + 1) * len(outcomes) // 10
                observed = np.bincount(np.ravel(outcomes[start:stop]), minlength=n)
                self.assertEqual(edges[j], start)
                np.testing.assert_array_equal(counts[j + 1] - counts[j], observed)

    def test_context_probabilities_and_inclusions_across_pool_changes(self):
        pools = [8, 8, 8, 8, 9, 9, 9, 9, 10, 10]
        ranks = [1, 41, 5, 41, 8, 95, 95, 95, 251, 251]
        features, details = rank_interval_features(_draws(pools, ranks))
        self.assertEqual(features.shape, (len(pools), 45, 1))
        q = [rank / (math.comb(n, 5) - 1) for n, rank in zip(pools, ranks)]
        contexts = [None, None] + [(min(3, int(4 * q[t - 1])), np.sign(q[t - 1] - q[t - 2]))
                                    for t in range(2, len(pools))]
        past_bins = []
        for t, n in enumerate(pools):
            outcomes = np.array(list(itertools.combinations(range(n), 5)))
            edges = [i * len(outcomes) // 10 for i in range(11)]
            probabilities = []
            for j in range(8):
                prior = (edges[j + 3] - edges[j]) / len(outcomes)
                hits = np.array([j <= bucket < j + 3 for bucket in past_bins], dtype=float)
                global_prob = (hits.sum() + 50 * prior) / (len(hits) + 50)
                same = [hits[i] for i in range(t) if t >= 2 and contexts[i] == contexts[t]]
                probabilities.append((sum(same) + 50 * global_prob) / (len(same) + 50))
            first = next(i for i, p in enumerate(probabilities) if abs(p - max(probabilities)) < 1e-14)
            low, stop = edges[first], edges[first + 3]
            row = details.iloc[t]
            self.assertEqual((row.lower_rank, row.upper_rank), (low, stop - 1))
            self.assertAlmostEqual(row.predicted_mass, probabilities[first])
            self.assertAlmostEqual(row.uniform_mass, (stop - low) / len(outcomes))
            weights = np.full(len(outcomes), (1 - row.predicted_mass) / (len(outcomes) - stop + low))
            weights[low:stop] = row.predicted_mass / (stop - low)
            inclusion = [weights[(outcomes == number).any(axis=1)].sum() for number in range(n)]
            np.testing.assert_allclose(features[t, :n, 0], np.array(inclusion) / (5 / n) - 1, atol=1e-13)
            np.testing.assert_array_equal(features[t, n:], 0)
            past_bins.append(next(j for j in range(10) if edges[j] <= ranks[t] < edges[j + 1]))

    def test_next_forecast_matches_prefix_and_target_cannot_change_it(self):
        draws = _draws([38, 40, 42, 42, 45, 45], [0, 100000, 50, 400000, 700000, 0])
        values, details = rank_interval_features(draws)
        prefix, forecast = rank_interval_features(draws.iloc[:4], next_maximum=45)
        np.testing.assert_array_equal(prefix, values[:5])
        pd.testing.assert_frame_equal(forecast, details.iloc[:5])
        changed = draws.copy()
        changed.at[4, "combination"] = (1, 2, 3, 4, 5)
        changed.at[5, "combination"] = (41, 42, 43, 44, 45)
        other, diagnostics = rank_interval_features(changed)
        np.testing.assert_array_equal(other[:5], prefix)
        pd.testing.assert_frame_equal(diagnostics.iloc[:5], forecast)
        self.assertEqual(forecast["index"].tolist(), list(range(5)))
        self.assertEqual(forecast.maximum.iloc[-1], 45)
        self.assertEqual(set(forecast), {"index", "maximum", "lower_rank", "upper_rank",
                                         "predicted_mass", "uniform_mass"})

    def test_tiny_pools_and_tied_deciles(self):
        draws = _draws([5, 6, 6], [0, 5, 2])
        values, details = rank_interval_features(draws, next_maximum=25)
        np.testing.assert_array_equal(values, 0)
        self.assertEqual(details.lower_rank.tolist(), [0, 0, 0, 0])
        self.assertEqual(details.upper_rank.tolist(), [0, 5, 5, 3 * math.comb(25, 5) // 10 - 1])
        np.testing.assert_array_equal(details.predicted_mass, details.uniform_mass)
        with self.assertRaises(ValueError):
            rank_interval_features(draws.iloc[::-1])
        with self.assertRaises(ValueError):
            rank_interval_features(draws, next_maximum=46)


if __name__ == "__main__":
    unittest.main()
