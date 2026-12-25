import argparse
import unittest

import numpy as np
import pandas as pd

from direction_check import movement_inputs, policies, summarize, switches
from feature_extensions import extra_features
from gated_model import fit_gated
from interval_experiment import run_window
from model import rank_combination
from shared_data import FEATURES, build_features
from synthetic_history import synthetic_draws


class DirectionCheckTests(unittest.TestCase):
    def test_switches_use_previous_movement_and_keep_gates_on_ties(self):
        base = {"network": np.ones((3, 2)), "gated": np.zeros((3, 2))}
        result = switches(base, np.full((3, 2), 2), [-1, 0, 1])
        np.testing.assert_array_equal(result["switch"][:, 0], [0, 0, 1])
        np.testing.assert_array_equal(result["mirror"][:, 0], [1, 0, 0])
        np.testing.assert_array_equal(result["conditional"][:, 0], [0, 0, 2])

    def test_mask_and_fixed_budget_apply_to_all_internal_blocks(self):
        draws = synthetic_draws(60, False)
        x, _ = build_features(draws)
        for keep in (False, True):
            z = movement_inputs(x, keep)
            self.assertFalse(np.shares_memory(z, x))
            np.testing.assert_array_equal(z[:, :, FEATURES.index("previous_change")], 0)
            j = FEATURES.index("previous_direction")
            np.testing.assert_array_equal(z[:, :, j], x[:, :, j] if keep else 0)
        args = (x, draws.maximum.to_numpy(), np.asarray(list(draws.combination)))
        net = fit_gated(*args, warmup=5, fixed_steps=1)
        self.assertEqual(net.details["inner_iterations"], [1, 1, 1])
        with self.assertRaises(ValueError):
            fit_gated(*args, warmup=5, fixed_steps=1, frozen_iterations=2)

    def test_holdout_poisoning_cannot_change_first_scores_or_interval_selection(self):
        draws = synthetic_draws(60, False)
        altered = draws.copy()
        for i in range(56, 60):
            altered.at[i, "combination"] = (1, 2, 3, 4, 5)
            altered.at[i, "normalized_rank"] = 0.
        def evaluate(history):
            history["rank"] = [rank_combination(r.combination, r.maximum) for r in history.itertuples()]
            x, _ = build_features(history)
            scores, _ = policies(x, extra_features(history), history.maximum.to_numpy(),
                                 np.asarray(list(history.combination)), 56, {"warmup": 5})
            args = argparse.Namespace(seed=42, tickets=10, proposal_count=30, warmup=5)
            frame, intervals = run_window(("test", history, 56, args, None))
            return scores, frame, intervals
        s1, f1, i1 = evaluate(draws)
        s2, f2, i2 = evaluate(altered)
        for name in s1:
            np.testing.assert_array_equal(s1[name][0], s2[name][0])
        for column in ["lower_rank", "upper_rank", "gate", "predicted_mass"]:
            self.assertEqual(i1[column].iloc[0], i2[column].iloc[0])
        columns = ["policy", "rank_one_combination_index", "covered_probability", "covered_outcomes"]
        pd.testing.assert_frame_equal(f1.iloc[:3][columns], f2.iloc[:3][columns])
        self.assertTrue((i1.inside == i1.actual_rank.between(i1.lower_rank, i1.upper_rank)).all())
        self.assertEqual(len(f1), 12)

    def test_summary_does_not_count_several_tickets_as_several_successes(self):
        data = pd.DataFrame(dict(period=["test"] * 4, policy=["gated", "uniform"] * 2,
                                 index=[1, 1, 2, 2], maximum=[42, 42, 45, 45],
                                 target_log_probability=[-12, -13, -12, -13],
                                 best_hits=[5, 3, 3, 4], direction_correct=[True] * 4))
        rows = summarize(data)
        full = rows[(rows.policy == "gated") & (rows.period == "test")].iloc[0]
        self.assertEqual((full.hit3, full.hit4, full.hit5, full.gain_vs_uniform), (2, 1, 1, 1))
        self.assertEqual(rows[rows.period == "test45"].samples.tolist(), [1, 1])


if __name__ == "__main__":
    unittest.main()
