import itertools
import math
import unittest

import numpy as np

from shared_data import FEATURES, History, build_features
from shared_model import CHECKPOINTS, choose_checkpoint, fit_and_evaluate
from synthetic_history import synthetic_draws


class SharedHistoryTests(unittest.TestCase):
    def test_expansion_counts_eligible_draws_and_pairs_only(self):
        state = History()
        state.observe((1, 2, 3, 4, 5), 6)
        state.observe((1, 2, 3, 6, 7), 7)
        now = state.features(8)
        # Independent reference probabilities from every legal small-pool outcome.
        def probability(n, group):
            outcomes = list(itertools.combinations(range(1, n + 1), 5))
            return sum(group.issubset(draw) for draw in outcomes) / len(outcomes)

        def residual(count, group):
            p = [probability(n, group) for n in (6, 7)]
            return (count - sum(p)) / math.sqrt(4 + sum(q * (1 - q) for q in p))

        freq = FEATURES.index("frequency_residual")
        pairs = FEATURES.index("pair_residual_with_previous")
        self.assertAlmostEqual(now[0, freq], residual(2, {1}))
        self.assertAlmostEqual(now[6, freq], residual(1, {7}))
        self.assertAlmostEqual(now[6, pairs], residual(1, {1, 7}))
        # Number 5 was absent from the last set. Its pairs with 1,2,3 occurred
        # once each, with 6 never, and with 7 only became eligible on draw two.
        self.assertAlmostEqual(now[4, pairs],
                               (3 * residual(1, {1, 5}) + residual(0, {5, 6})
                                + residual(0, {5, 7})) / 5)
        self.assertEqual(now[7, FEATURES.index("newly_eligible")], 1)
        np.testing.assert_array_equal(now[7, [freq, pairs, FEATURES.index("exposure")]], 0)
        np.testing.assert_array_equal(now[8:], 0)

    def test_changed_answer_affects_features_only_starting_next_draw(self):
        frame = synthetic_draws(80, False)
        features, _ = build_features(frame)
        for transition in np.flatnonzero(np.diff(frame.maximum)) + 1:
            changed = frame.copy()
            changed.at[transition, "combination"] = (1, 2, 3, 4, 5)
            changed.loc[transition:, "normalized_rank"] = np.nan
            altered, _ = build_features(changed)
            np.testing.assert_array_equal(features[:transition + 1], altered[:transition + 1])
            self.assertFalse(np.array_equal(features[transition + 1], altered[transition + 1]))
            before, after = frame.normalized_rank.iloc[transition - 1:transition + 1]
            row = features[transition + 1, 0]
            self.assertAlmostEqual(row[FEATURES.index("previous_change")], after - before)
            self.assertEqual(row[FEATURES.index("previous_direction")], np.sign(after - before))

    def test_out_of_order_or_repeated_dates_are_rejected(self):
        frame = synthetic_draws(10, False)
        with self.assertRaises(ValueError):
            build_features(frame.iloc[::-1])
        frame.at[1, "date"] = frame.date.iloc[0]
        with self.assertRaises(ValueError):
            build_features(frame)


class SharedSelectionTests(unittest.TestCase):
    def test_both_blocks_and_pooled_error_must_support_challenger(self):
        for left, right, expected in [
                ([-0.01] * 4, [1.] * 4, "uniform"),
                ([1.] * 4, [0.] * 4, "uniform"),
                ([-2., 2.1], [-2., 2.1], "uniform"),
                ([0.1, 0.2], [0.2, 0.3], "network")]:
            with self.subTest(left=left, right=right):
                folds = [{k: np.array(block) if k == 3 else -np.ones(len(block))
                          for k in CHECKPOINTS} for block in (left, right)]
                choice, _ = choose_checkpoint(folds)
                self.assertEqual(choice["policy"], expected)
                self.assertEqual(choice["challenger_iteration"], 3)
                self.assertEqual(choice["deployed_iteration"], 3 if expected == "network" else 0)

    def test_unequal_blocks_are_pooled_by_draw(self):
        folds = []
        for size, gain in [(2, 0.75), (4, 0.15)]:
            folds.append({step: np.full(size, gain if step == 1 else 0.4) for step in CHECKPOINTS})
        # The unweighted block mean for step 1 would win with 0.45, but the
        # pooled gain is 0.35, so one of the later checkpoints should win.
        selected, rows = choose_checkpoint(folds)
        self.assertEqual(selected["policy"], "network")
        self.assertNotEqual(selected["challenger_iteration"], 1)
        self.assertAlmostEqual(next(row["gain"] for row in rows if row["iteration"] == 1), 0.35)

    def test_held_out_targets_cannot_change_training_or_checkpoint(self):
        frame = synthetic_draws(100, True)
        boundary, stop = 80, 99
        report, model, scores = fit_and_evaluate(frame, boundary, stop, warmup=8)
        changed = frame.copy()
        for i in range(boundary, stop):
            changed.at[i, "combination"] = (1, 2, 3, 4, 5)
        changed.at[stop, "combination"] = ()  # Beyond stop, not part of this evaluation.
        second, other, revised = fit_and_evaluate(changed, boundary, stop, warmup=8)
        self.assertEqual(report["selected"], second["selected"])
        self.assertEqual(report["validation"]["checkpoints"], second["validation"]["checkpoints"])
        np.testing.assert_array_equal(model.theta_, other.theta_)
        np.testing.assert_array_equal(scores[0], revised[0])
        self.assertNotEqual(report["challenger_test"]["nll"], second["challenger_test"]["nll"])
        self.assertEqual(report["train"]["draws"], boundary - 8)
        self.assertEqual(report["test"]["draws"], stop - boundary)
        expected = np.mean([math.log(math.comb(n, 5)) for n in frame.maximum.iloc[boundary:stop]])
        self.assertAlmostEqual(report["test"]["uniform_nll"], expected)
        self.assertEqual(set(report["by_pool"]), {"40", "42", "45"})


if __name__ == "__main__":
    unittest.main()
