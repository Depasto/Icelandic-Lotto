from argparse import Namespace
import math
import unittest

import numpy as np
import pandas as pd

from capacity_experiment import make_study
from capacity_silence import fit_modes
from joint_experiment import fit_bundle, forecast, next_rankings, run_window, score
from model import rank_combination


class JointExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        calendar = pd.DataFrame(dict(date=pd.date_range("2020-01-01", periods=121), maximum=16))
        cls.draws = make_study(calendar, "switch", 8101, 16).draws
        cls.args = Namespace(seed=42, choice_seed=9400, model_seed=142,
                             warmup=64, tickets=20, proposal_count=95)

    def test_scoring_and_modes_match_choice_experiment_without_test_labels(self):
        study = make_study(self.draws, "real", self.args.choice_seed)
        boundary = 118
        modes, predicted = fit_modes(study.context, study.features, study.labels, boundary, 142)
        bundle = fit_bundle(self.draws.iloc[:boundary], self.args)
        np.testing.assert_array_equal(modes, bundle["modes"].modes)
        for j in range(boundary, len(self.draws)):
            lists, gates, distributions = forecast(bundle, 16)
            for method in gates:
                np.testing.assert_allclose(gates[method], predicted[method][j-boundary])
            actual = self.draws.combination.iloc[j]
            rows = score(lists, distributions, actual, 16, "test", j, self.draws.date.iloc[j])
            self.assertEqual(len(rows), 4 * 3)
            for row in rows:
                choices = lists[row["policy"]].tickets[:row["k"]]
                self.assertEqual(row["best_hits"], max(len(set(c) & set(actual)) for c in choices))
                if row["policy"] == "uniform":
                    self.assertEqual(row["log_gain"], 0.)
                self.assertLessEqual(row["expected4"], min(1., row["k"] * 56 / math.comb(16, 5)))
            bundle["known"].append(actual)
            bundle["history"].observe(actual, 16)
            bundle["index"] += 1

    def test_inactive_and_active_filter_and_no_history_in_proposals(self):
        bundle = fit_bundle(self.draws, self.args)
        bundle["modes"].modes[:] = 0
        lists, _, _ = forecast(bundle, 16)
        np.testing.assert_array_equal(lists["filtered6"].ranks, lists["uniform"].ranks)
        # Activate a single known synthetic effect, holding the proposal pool fixed.
        bundle["modes"].modes[:] = [1, 0, 0, 0]
        bundle["modes"].fixed.theta_[0] = 2.
        other, weights, _ = forecast(bundle, 16)
        np.testing.assert_array_equal(weights["filtered6"], [2., 0., 0., 0.])
        self.assertFalse(np.array_equal(other["uniform"].ranks, other["filtered6"].ranks))
        np.testing.assert_array_equal(other["uniform"].ranks, lists["uniform"].ranks)
        for key, result in other.items():
            self.assertEqual(len(set(result.ranks)), 20)
            self.assertFalse(bundle["known"].seen.intersection(map(tuple, result.tickets)))
            np.testing.assert_array_equal(result.ranks, [rank_combination(row, 16) for row in result.tickets])

    def test_date_validation_and_deterministic_forecast(self):
        bundle = fit_bundle(self.draws, self.args)
        bundle["schedule"] = [{"first_draw": "2010-01-01", "maximum": 16}]
        with self.assertRaises(ValueError):
            next_rankings(bundle, bundle["last_date"])
        a, _ = next_rankings(bundle, "2024-01-01")
        b, _ = next_rankings(bundle, "2024-01-01")
        for key in a:
            pd.testing.assert_frame_equal(a[key], b[key])

    def test_changing_future_draw_cannot_change_first_predictions(self):
        first = self.draws.iloc[:-1].copy()
        other = self.draws.copy()
        other.at[119, "combination"] = (1, 2, 3, 5, 6)
        a, ga, ma = run_window("test", first, 119, self.args, None)
        b, gb, mb = run_window("test", other, 119, self.args, None)
        self.assertEqual(ma, mb)
        self.assertEqual(ga, gb[:2])
        for old, changed in zip(a, b):
            for field in ("policy", "rank_one", "common", "k", "covered4", "covered3", "same_order"):
                self.assertEqual(old[field], changed[field])


if __name__ == "__main__":
    unittest.main()
