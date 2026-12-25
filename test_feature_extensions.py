import unittest

import numpy as np
import pandas as pd

from feature_extensions import EXTRA_NAMES, extra_features


def _draws(combinations, maxima):
    return pd.DataFrame({"date": pd.date_range("2020-01-04", periods=len(combinations), freq="7D"),
                         "combination": combinations, "maximum": maxima})


class FeatureExtensionTests(unittest.TestCase):
    def test_waiting_uses_each_eligible_pool_and_centers_only_previously_seen(self):
        draws = _draws([(1, 2, 3, 4, 5), (2, 3, 4, 5, 6), (2, 3, 4, 5, 6),
                        (1, 2, 3, 4, 7), (1, 2, 3, 4, 5)], [6, 6, 8, 9, 9])
        values = extra_features(draws)
        self.assertEqual(values.shape, (5, 45, len(EXTRA_NAMES)))
        np.testing.assert_array_equal(values[0], 0)
        np.testing.assert_array_equal(values[1, :, 0], 0)
        expected = np.array([1 - 2 * (1 - 5 / 6) * (1 - 5 / 8)] + [-1.] * 5)
        np.testing.assert_allclose(values[3, :6, 0], expected - expected.mean())
        np.testing.assert_array_equal(values[3, 6:, 0], 0)
        self.assertEqual(values[4, 0, 0], values[4, 6, 0])  # Reappearance resets the wait.
        self.assertLess(values[4, 0, 0], values[4, 4, 0])

    def test_trend_matches_direct_weighted_differences_with_covariance(self):
        rng = np.random.default_rng(42)
        pools = np.repeat([10, 12, 14], [90, 60, 30])
        draws = _draws([tuple(rng.choice(n, 5, replace=False) + 1) for n in pools], pools)
        values = extra_features(draws)
        for t in (1, 89, 90, 91, 110, 150, 179):
            np.testing.assert_array_equal(values[t, pools[t]:], 0)
            for number in range(1, pools[t] + 1):
                eligible = np.flatnonzero(pools[:t] >= number)
                n = len(eligible)
                if not n:
                    np.testing.assert_array_equal(values[t, number - 1], 0)
                    continue
                p = 5 / pools[eligible]
                y = np.array([number in c for c in draws.combination.iloc[eligible]])
                w = 0.5 ** ((t - 1 - eligible) / 52)
                a = w / w.sum() - 1 / n
                var = np.sum(a**2 * p * (1 - p))
                expected = (a @ (y - p)) / np.sqrt(var + 4 / n**2)
                self.assertAlmostEqual(values[t, number - 1, 1], expected, places=11)

    def test_trend_distinguishes_recent_rise_from_fall_at_equal_total_frequency(self):
        low, high = (1, 2, 3, 4, 5), (6, 7, 8, 9, 10)
        values = extra_features(_draws([low] * 52 + [high] * 52 + [low], [10] * 105))
        self.assertLess(values[-1, 0, 1], 0)
        self.assertGreater(values[-1, 9, 1], 0)
        self.assertAlmostEqual(values[-1, 0, 1], -values[-1, 9, 1])

    def test_no_current_or_future_outcome_leakage_and_chronological_guard(self):
        draws = _draws([(1, 2, 3, 4, 5)] * 8, [5, 5, 6, 6, 7, 7, 8, 8])
        before = extra_features(draws)
        changed = draws.copy()
        changed.at[4, "combination"] = (2, 3, 4, 5, 7)
        changed.at[5, "combination"] = (1, 3, 4, 6, 7)
        after = extra_features(changed)
        np.testing.assert_array_equal(before[:5], after[:5])
        self.assertFalse(np.array_equal(before[5:], after[5:]))
        for invalid in [draws.iloc[::-1], draws.assign(date=draws.date.iloc[0]), draws.assign(date=pd.NaT)]:
            with self.assertRaises(ValueError):
                extra_features(invalid)


if __name__ == "__main__":
    unittest.main()
