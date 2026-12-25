import itertools
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from model import (exclude_history, load_draws, metrics,
                   rank_combination, unrank_combination, unused_rank,
                   decode_predictions, rank_scale, random_expectations, regime_metrics, predict_next)
from number_ranges import load_schedule, maximum_on_date
from spline_network import SplineNetwork


class ModelTests(unittest.TestCase):
    def test_encoding_matches_lexicographic_order(self):
        for rank, combination in enumerate(itertools.combinations(range(1, 10), 5)):
            self.assertEqual(rank_combination(combination, 9), rank)
            self.assertEqual(unrank_combination(rank, 9), list(combination))

    def test_full_range_round_trip(self):
        for rank in [0, 1, 123456, math.comb(45, 5) - 1]:
            self.assertEqual(rank_combination(unrank_combination(rank)), rank)

    def test_invalid_combinations(self):
        for values in [[1, 1, 2, 3, 4], [0, 2, 3, 4, 5], [1, 2, 3, 4, 46], [1, 2], [1.5, 2, 3, 4, 5]]:
            with self.assertRaises(ValueError):
                rank_combination(values)
        with self.assertRaises(ValueError):
            unrank_combination(math.comb(45, 5))

    def test_loader_sorts_deduplicates_and_rejects_conflicts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            nested = root / "nested"
            nested.mkdir()
            frame = pd.DataFrame({"date": ["12.1.2020", "5.1.2020"],
                                  "numbers": ["5,4,3,2,1", "2,3,4,5,6"]})
            frame.to_excel(root / "a.xlsx", index=False)
            frame.to_excel(nested / "b.xlsx", index=False)
            draws = load_draws(root)
            self.assertEqual(len(draws), 2)
            self.assertTrue(draws.date.is_monotonic_increasing)
            self.assertEqual(draws.combination.iloc[1], (1, 2, 3, 4, 5))
            frame.iloc[0, 1] = "1,2,3,4,6"
            frame.to_excel(nested / "b.xlsx", index=False)
            with self.assertRaisesRegex(ValueError, "Sprzeczne"):
                load_draws(root)

    def test_invalid_row_is_not_silently_discarded(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.xlsx"
            pd.DataFrame({"date": ["5.1.2020"], "numbers": ["1,2,3,4,4"]}).to_excel(path, index=False)
            with self.assertRaisesRegex(ValueError, "wiersz 2"):
                load_draws(temporary)

    def test_metrics_measure_actual_number_overlap(self):
        actual = np.asarray([rank_combination([1, 2, 3, 4, 5])])
        predicted = [rank_combination([1, 2, 3, 4, 6])]
        result = metrics(actual, predicted, 45)
        self.assertEqual(result["mean_hits"], 4)
        self.assertEqual(result["exact_matches"], 0)

    def test_used_combinations_are_excluded(self):
        self.assertEqual(unused_rank(3, {2, 3, 4}, 6), 1)
        self.assertEqual(unused_rank(0, {0, 1}, 6), 2)
        self.assertEqual(unused_rank(5, {4, 5}, 6), 3)
        with self.assertRaisesRegex(ValueError, "Wszystkie"):
            unused_rank(0, set(range(6)), 6)

    def test_exclusion_does_not_use_future_outcomes(self):
        ranks = np.asarray([0, 1, 2, 3, 4, 5])
        result = exclude_history([1, 3], ranks, [2, 3], 6)
        np.testing.assert_array_equal(result, [2, 3])

    def test_repeated_combination_is_retained_and_strict_mode_rejects_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            pd.DataFrame({"date": ["5.1.2020", "12.1.2020"],
                          "numbers": ["1,2,3,4,5", "5,4,3,2,1"]}).to_excel(
                              Path(temporary) / "repeated.xlsx", index=False)
            self.assertEqual(len(load_draws(temporary)), 2)
            with self.assertRaisesRegex(ValueError, "Powtórzona kombinacja"):
                load_draws(temporary, strict_unique=True)

    def test_exact_dates_of_range_changes(self):
        schedule = load_schedule()
        for date, previous, current in [("1988-09-10", 32, 38), ("2008-05-17", 38, 40),
                                        ("2022-07-02", 40, 42), ("2025-05-24", 42, 45)]:
            self.assertEqual(maximum_on_date(date, schedule), current)
            self.assertEqual(maximum_on_date(pd.Timestamp(date) - pd.Timedelta(days=1), schedule), previous)
        with self.assertRaisesRegex(ValueError, "Nieznany dokładny dzień"):
            maximum_on_date("1986-11-15", schedule)
        with self.assertRaisesRegex(ValueError, "Brak znanego zakresu"):
            maximum_on_date("1980-01-01", schedule)

    def test_loader_applies_historical_range_and_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "draws.xlsx"
            frame = pd.DataFrame({"date": ["25.6.2022", "2.7.2022", "24.5.2025"],
                                  "numbers": ["1,2,3,4,40", "1,2,3,4,42", "1,2,3,4,45"]})
            frame.to_excel(path, index=False)
            draws = load_draws(temporary)
            self.assertEqual(list(draws.maximum), [40, 42, 45])
            for row in draws.itertuples():
                self.assertAlmostEqual(row.normalized_rank, row.rank / rank_scale(row.maximum))
            frame.iloc[0, 1] = "1,2,3,4,41"
            frame.to_excel(path, index=False)
            with self.assertRaisesRegex(ValueError, "1–40"):
                load_draws(temporary)
            self.assertTrue((load_draws(temporary, maximum=45).maximum == 45).all())

    def test_exclusion_reencodes_combinations_across_ranges(self):
        combination = (2, 10, 18, 22, 27)
        old_rank = rank_combination(combination, 40)
        current_rank = rank_combination(combination, 45)
        self.assertNotEqual(old_rank, current_rank)
        draws = pd.DataFrame({"combination": [combination, (1, 2, 3, 4, 45)],
                              "maximum": [40, 45]})
        predicted = decode_predictions([current_rank / rank_scale(45)], draws, [1])
        self.assertNotEqual(unrank_combination(int(predicted[0]), 45), list(combination))
        self.assertEqual(int(predicted[0]), current_rank - 1)
        # Właściwy wynik nie jest wykluczany jako przyszła informacja.
        target = rank_combination(draws.combination.iloc[1], 45)
        self.assertEqual(int(decode_predictions([target / rank_scale(45)], draws, [1])[0]), target)

    def test_random_expectation_matches_exhaustive_small_pool(self):
        previous, actual = (1, 2, 3, 4, 5), (1, 2, 3, 4, 6)
        draws = pd.DataFrame({"combination": [previous, actual], "maximum": [5, 6]})
        expected = random_expectations(draws, [1])["uniform_unused_expectation"]
        allowed = [c for c in itertools.combinations(range(1, 7), 5) if c != previous]
        self.assertAlmostEqual(expected["mean_hits"], np.mean([len(set(c) & set(actual)) for c in allowed]))
        self.assertAlmostEqual(expected["mean_exact_match_probability"], 1 / len(allowed))

    def test_metrics_decode_each_row_in_its_own_range(self):
        combinations = [(2, 3, 4, 5, 40), (3, 4, 5, 6, 45)]
        ranks = [rank_combination(c, n) for c, n in zip(combinations, [40, 45])]
        draws = pd.DataFrame({"combination": combinations, "maximum": [40, 45], "rank": ranks,
                              "normalized_rank": [r / rank_scale(n) for r, n in zip(ranks, [40, 45])]})
        result = regime_metrics(draws, [0, 1], ranks)
        self.assertEqual(result["exact_matches"], 2)
        self.assertEqual(result["normalized_rank_mae"], 0)
        self.assertEqual(set(result["by_range"]), {"40", "45"})

    def test_next_prediction_uses_next_dates_range(self):
        class ConstantNetwork:
            def predict(self, x):
                self.last_input = x[0]
                return [1.0]
        network = ConstantNetwork()
        bundle = {"model": network, "last_date": "2025-05-17",
                  "history": np.linspace(0, 1, 8), "historical_maxima": np.full(8, 42),
                  "fixed_maximum": None, "schedule": load_schedule(),
                  "combinations": [(1, 2, 3, 4, 5)]}
        result = predict_next(bundle)
        self.assertEqual(result["date"], "2025-05-24")
        self.assertEqual(result["maximum"], 45)
        self.assertEqual(result["combination"], [41, 42, 43, 44, 45])
        self.assertEqual(network.last_input, pd.Timestamp("2025-05-24").toordinal())
        with self.assertRaisesRegex(ValueError, "późniejsza"):
            predict_next(bundle, "2025-05-17")


if __name__ == "__main__":
    unittest.main()
