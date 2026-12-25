import unittest

import numpy as np
import pandas as pd

from feature_context import analyze_context


class FeatureContextTests(unittest.TestCase):
    def setUp(self):
        self.draws = pd.DataFrame({
            "date": pd.date_range("2021-01-01", periods=10),
            "maximum": [6] * 6 + [7] * 4,
            "normalized_rank": [.9, .2, .2, .8, .2, .8, .7, .5, .5, .3],
        })
        self.labels = {"a": "A", "b": "B", "c": "C"}
        self.x = np.zeros((8, 3, 45))
        self.x[:, 0, :2] = [1., -1.]
        self.x[:5, 1, :2] = [-1., 1.]
        self.x[5, 1, :2] = [1., -1.]
        self.x[6, 1, 2:4] = [1., -1.]
        self.x[7, 1, :2] = [1e-12, -1e-12]
        self.x[:, 2, 40:42] = [1., -1.]  # Outside both historical pools.
        self.gains = np.array([[1., -1., 0.], [-1., 1., 0.], [.2, .1, 0.], [-.3, -.2, 0.],
                               [1e-13, .1, 0.], [1., -1., 0.], [1., 1., 0.], [1., 0., 0.]])

    def evaluate(self):
        return analyze_context(self.draws, np.arange(2, 10), self.x, self.gains,
                               -self.gains, self.labels)

    def test_conflict_is_a_prior_comparison_not_an_ex_post_disagreement(self):
        result = self.evaluate()
        pair = result["pairs"].iloc[0]
        self.assertEqual((pair.samples, pair.active, pair.conflicts, pair.aligned, pair.mixed),
                         (8, 7, 5, 1, 1))
        self.assertAlmostEqual(pair.conflict_rate, 5 / 7)
        self.assertAlmostEqual(pair.mean_cosine, -4 / 7)
        self.assertAlmostEqual(pair.opposite_rate, 3 / 7)
        self.assertEqual((pair.a_helps_b_hurts, pair.b_helps_a_hurts, pair.both_help,
                          pair.neither_helps, pair.conflict_ties), (1, 1, 1, 1, 1))
        daily = result["by_date"]
        self.assertEqual(daily.iloc[0].conflict_features, "b")
        self.assertEqual(daily.iloc[1].conflict_features, "a")
        self.assertAlmostEqual(float(daily.iloc[0].conflict_cosines), -1.)
        self.assertEqual(daily.iloc[12].outcome, "tie")
        self.assertEqual(daily.iloc[15].aligned, 1)

    def test_grouping_by_observed_context_omits_inactive_dates_from_rates(self):
        result = self.evaluate()
        contexts = result["contexts"]
        inactive = contexts[contexts.feature == "c"]
        self.assertTrue((inactive.active == 0).all())
        self.assertTrue(inactive.help_rate.isna().all())
        self.assertTrue(result["pairs"].iloc[1:].conflict_rate.isna().all())
        pooled = contexts[(contexts.feature == "b") & (contexts.context == "all")].iloc[0]
        self.assertEqual((pooled.samples, pooled.active, pooled.helps, pooled.hurts), (8, 7, 4, 3))
        self.assertAlmostEqual(pooled.mean_gain, self.gains[:7, 1].mean())
        self.assertAlmostEqual(pooled.mean_flip_vs_off, -pooled.mean_gain)
        grouped = result["pair_contexts"]
        pair = grouped[(grouped.feature_a == "a") & (grouped.feature_b == "b")]
        pool = pair[(pair.context == "pool") & (pair.value == "6")].iloc[0]
        self.assertEqual((pool.samples, pool.conflicts), (4, 4))
        lower = pair[(pair.context == "previous_half") & (pair.value == "lower")].iloc[0]
        self.assertEqual((lower.samples, lower.conflicts), (3, 3))
        tie = pair[(pair.context == "previous_direction") & (pair.value == "equal")].iloc[0]
        self.assertEqual((tie.samples, tie.active), (2, 1))

    def test_future_and_current_answers_cannot_affect_context(self):
        def summarize(frame):
            return analyze_context(frame, [2], self.x[:1], self.gains[:1],
                                   -self.gains[:1], self.labels)
        original = summarize(self.draws)
        changed = self.draws.copy()
        changed.loc[2:, "normalized_rank"] = np.nan
        changed.loc[3:, "maximum"] = 45
        revised = summarize(changed)
        for key in original:
            pd.testing.assert_frame_equal(original[key], revised[key])
        self.assertEqual(original["by_date"].iloc[0].previous_direction, "down")

    def test_all_pairs_and_no_active_effects(self):
        labels = {str(i): str(i) for i in range(11)}
        zero = np.zeros((1, 11))
        report = analyze_context(self.draws, [2], np.zeros((1, 11, 45)), zero, zero, labels)
        self.assertEqual(len(report["pairs"]), 55)
        self.assertTrue(report["pairs"].mean_cosine.isna().all())
        self.assertTrue((report["by_date"].outcome == "inactive").all())
        with self.assertRaises(ValueError):
            analyze_context(self.draws, [1], np.zeros((1, 11, 45)), zero, zero, labels)

    def test_exact_cosine_thresholds_are_inclusive(self):
        self.x[0, 1, :3] = [-1., 0., 1.]
        self.x[0, 2, :3] = [1., 0., -1.]
        date = self.evaluate()["by_date"].iloc[0]
        self.assertEqual((date.conflicts, date.aligned), (1, 1))


if __name__ == "__main__":
    unittest.main()
