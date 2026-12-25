import unittest
from types import SimpleNamespace

import numpy as np

from capacity_baselines import score_baselines
from prefix_experiment import INPUTS, fit_compact
from shared_data import build_features
from synthetic_history import synthetic_draws


class CapacityBaselineTests(unittest.TestCase):
    def setUp(self):
        self.draws = synthetic_draws(140, True)
        self.boundary = 110
        true = np.array(self.draws.combination.to_list())
        fixed = np.broadcast_to([1, 3, 5, 7, 9], true.shape)
        self.options = np.stack((fixed, true, true[:, ::-1]), axis=1)

    def test_exact_compact_and_member_order(self):
        b = self.boundary
        result = score_baselines(self.draws, self.options, b, seed=77)
        self.assertEqual(set(result), {"compact", "number6", "number21"})
        for values in result.values():
            self.assertEqual(values.shape, (30, 3))
            self.assertTrue(np.all(np.isfinite(values)))
            np.testing.assert_allclose(values[:, 1], values[:, 2], atol=1e-12)
        x = build_features(self.draws)[0][:, :, INPUTS]
        model = fit_compact(x, self.draws.iloc[:b], SimpleNamespace(seed=77, warmup=64), None)
        logits = model.predict(x[b:], self.draws.maximum.to_numpy()[b:])[0]["gated"]
        expected = [[sum(s[n - 1] for n in ticket) for ticket in choices]
                    for s, choices in zip(logits, self.options[b:])]
        np.testing.assert_allclose(result["compact"], expected, atol=1e-12)

    def test_first_test_outcome_affects_only_later_predictions(self):
        b = self.boundary
        before = score_baselines(self.draws, self.options, b)
        changed = self.draws.copy()
        changed.at[b, "combination"] = tuple(self.options[b, 0])
        after = score_baselines(changed, self.options, b)
        for key in before:
            np.testing.assert_allclose(before[key][0], after[key][0], atol=1e-12, rtol=0)
            self.assertFalse(np.allclose(before[key][1], after[key][1]))

    def test_invalid_boundary_and_illegal_choices(self):
        for b in (67, 140):
            with self.assertRaises(ValueError):
                score_baselines(self.draws, self.options, b)
        for value in (0, 3, 45):
            self.options[0, 0, 0] = value
            with self.assertRaises(ValueError):
                score_baselines(self.draws, self.options, self.boundary)


if __name__ == "__main__":
    unittest.main()
