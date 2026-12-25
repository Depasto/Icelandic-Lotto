import unittest
from unittest.mock import patch

import numpy as np

from feature_refit import _comparison, _predictions, evaluate_refits
from gated_model import fit_gated
from shared_data import FEATURES, build_features
from synthetic_history import synthetic_draws


class FeatureRefitTests(unittest.TestCase):
    def test_paired_statistics_have_full_minus_removed_sign(self):
        full = np.array([-12., -10., -11.])
        removed = np.array([-14., -11., -10.])
        stats = _comparison(full, removed, np.full(3, -13.))
        self.assertAlmostEqual(stats["full_vs_uniform"], 2.)
        self.assertAlmostEqual(stats["removed_vs_uniform"], 4 / 3)
        self.assertAlmostEqual(stats["full_minus_removed"], 2 / 3)
        self.assertAlmostEqual(stats["paired_se"], np.std([2, 1, -1], ddof=1) / np.sqrt(3))
        self.assertEqual(stats["positive_dates"], 2)

    def test_removal_masks_training_and_evaluation_without_mutating_inputs(self):
        draws = synthetic_draws(60, True)
        x, _ = build_features(draws)
        before = x.copy()
        maxima = draws.maximum.to_numpy()
        targets = np.stack(draws.combination)
        config = dict(warmup=8, seed=12, threads=1)
        feature = "previous_direction"
        with patch("gated_model.base_iterations", return_value=1):
            scores = _predictions(x, maxima, targets, 40, 60, config, feature)
            altered = x.copy()
            altered[:, :, FEATURES.index(feature)] = 100
            revised = _predictions(altered, maxima, targets, 40, 60, config, feature)
            direct = before.copy()
            direct[:, :, FEATURES.index(feature)] = 0
            model = fit_gated(direct[:40], maxima[:40], targets[:40], **config)
            expected, _, _ = model.predict(direct[40:], maxima[40:])
        self.assertEqual(model.details["inner_iterations"], [1, 1, 1])
        for name in ("gated", "network"):
            np.testing.assert_array_equal(scores[name], revised[name])
            np.testing.assert_allclose(scores[name], expected[name], atol=1e-13)
        np.testing.assert_array_equal(x, before)

    def test_three_windows_ignore_posttest_rows_and_reuse_full_comparator(self):
        draws = synthetic_draws(65, False)
        draws.at[64, "combination"] = ()  # Beyond the last score window.
        with patch("gated_model.base_iterations", side_effect=AssertionError("Must fix inner steps")):
            table = evaluate_refits(draws, [(32, 48), (48, 56), (56, 64)], warmup=4)
        self.assertEqual(len(table), 3 * len(FEATURES))
        for (_, group), n in zip(table.groupby("period", sort=False), [16, 8, 8], strict=True):
            self.assertEqual(group.feature.tolist(), list(FEATURES))
            self.assertTrue((group.samples == n).all())
            for mode in ("network", "gated"):
                full = group[f"{mode}_full_vs_uniform"]
                self.assertEqual(full.nunique(), 1)
                np.testing.assert_allclose(full - group[f"{mode}_removed_vs_uniform"],
                                           group[f"{mode}_full_minus_removed"], atol=1e-13)


if __name__ == "__main__":
    unittest.main()
