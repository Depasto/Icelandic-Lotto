import unittest

import numpy as np
import pandas as pd

from model import rank_combination, rank_scale
from relational_data import RelationalFeaturizer
from set_data import RecordFeaturizer


class RelationalDataTests(unittest.TestCase):
    def setUp(self):
        self.draws = pd.DataFrame({
            "date": pd.date_range("2025-05-10", periods=4, freq="7D"),
            "combination": [(1, 3, 9, 19, 42), (10, 20, 30, 40, 42),
                            (1, 3, 9, 19, 45), (1, 3, 9, 19, 45)],
            "maximum": [42, 42, 45, 45],
        })

    def test_features_use_known_indices_with_correct_historical_pool(self):
        featurizer = RelationalFeaturizer().fit(self.draws.iloc[:2])
        values = featurizer.transform(self.draws)
        q = np.array([rank_combination(row.combination, row.maximum) / rank_scale(row.maximum)
                      for row in self.draws.itertuples()])
        self.assertEqual(values.shape, (4, 101))
        np.testing.assert_array_equal(values[:, 95], q)
        np.testing.assert_array_equal(values[:, 97], np.r_[0, np.diff(q)])
        np.testing.assert_array_equal(values[:, 98], [0, 1, -1, 0])
        np.testing.assert_array_equal(values[:, 99], [0, 1, 1, 1])
        self.assertGreater(values[-1, -1], 1)
        base = RecordFeaturizer().fit(self.draws.iloc[:2]).transform(self.draws)
        np.testing.assert_array_equal(values[:, :95], base[:, :95])
        np.testing.assert_array_equal(values[:, 96], base[:, 96])
        np.testing.assert_array_equal(values[:, -1], base[:, -1])

    def test_every_prefix_matches_full_history_and_future_changes_cannot_affect_it(self):
        featurizer = RelationalFeaturizer().fit(self.draws.iloc[:2])
        full = featurizer.transform(self.draws)
        for prefix in range(1, 5):
            np.testing.assert_array_equal(full[:prefix], featurizer.transform(self.draws.iloc[:prefix]))
        altered = self.draws.copy(deep=True)
        altered.at[2, "combination"] = (12, 21, 33, 40, 44)
        altered.at[3, "combination"] = (20, 21, 30, 40, 45)
        np.testing.assert_array_equal(full[:2], featurizer.transform(altered)[:2])
        self.assertEqual(featurizer.training_count_, 2)

    def test_first_row_tie_and_unavailable_numbers_are_distinguished(self):
        values = RelationalFeaturizer().fit(self.draws).transform(self.draws)
        self.assertEqual(values[0, 98], values[3, 98])
        self.assertNotEqual(values[0, 99], values[3, 99])
        np.testing.assert_array_equal(values[:2, 87:90], 0)
        np.testing.assert_array_equal(values[2:, 87:90], 1)
        self.assertEqual(len(values), 4)  # Actual historical repeats are retained.

    def test_chronological_dates_are_required(self):
        for frame in [self.draws.iloc[::-1], self.draws.assign(date=self.draws.date.iloc[0]),
                      self.draws.assign(date=pd.NaT)]:
            with self.assertRaises(ValueError):
                RelationalFeaturizer().fit(frame)
            with self.assertRaises(ValueError):
                RelationalFeaturizer().fit(self.draws).transform(frame)

    def test_single_and_empty_transform_have_explicit_validity(self):
        featurizer = RelationalFeaturizer().fit(self.draws.iloc[:1])
        self.assertEqual(featurizer.transform(self.draws.iloc[:0]).shape, (0, 101))
        np.testing.assert_array_equal(featurizer.transform(self.draws.iloc[:1])[0, 97:100], 0)
        self.assertEqual(featurizer.feature_metadata()["date_column"], 100)


if __name__ == "__main__":
    unittest.main()
