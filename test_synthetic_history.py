import unittest

import pandas as pd

from model import rank_combination, rank_scale
from synthetic_history import synthetic_draws


class SyntheticHistoryTests(unittest.TestCase):
    def test_schedule_membership_and_historical_rank(self):
        frame = synthetic_draws(1809, True)
        self.assertEqual(frame.maximum.value_counts().to_dict(), {38: 854, 40: 737, 42: 151, 45: 67})
        self.assertTrue(frame.maximum.is_monotonic_increasing)
        self.assertTrue(frame.date.is_monotonic_increasing and frame.date.is_unique)
        for row in frame.itertuples():
            self.assertEqual(row.combination, tuple(sorted(set(row.combination))))
            self.assertEqual(len(row.combination), 5)
            self.assertTrue(1 <= row.combination[0] < row.combination[-1] <= row.maximum)
            self.assertEqual(row.normalized_rank,
                             rank_combination(row.combination, row.maximum) / rank_scale(row.maximum))

    def test_same_seed_reproduces_both_conditions(self):
        for planted in (True, False):
            frame = synthetic_draws(60, planted, seed=103)
            pd.testing.assert_frame_equal(frame, synthetic_draws(60, planted, seed=103))
            self.assertFalse(frame.equals(synthetic_draws(60, planted, seed=104)))

    def test_only_planted_history_switches_previous_membership_preference(self):
        for planted in (False, True):
            frame = synthetic_draws(1000, planted)
            residuals = {True: [], False: []}
            for previous, current in zip(frame.itertuples(), frame.iloc[1:].itertuples()):
                overlap = len(set(previous.combination).intersection(current.combination))
                # Conditional mean overlap for an independent uniform draw.
                residuals[previous.normalized_rank < 0.5].append(overlap - 25 / current.maximum)
            below, above = (sum(residuals[key]) / len(residuals[key]) for key in (True, False))
            if planted:
                self.assertGreater(below, 0.35)
                self.assertLess(above, -0.15)
            else:
                self.assertLess(max(abs(below), abs(above)), 0.15)


if __name__ == "__main__":
    unittest.main()
