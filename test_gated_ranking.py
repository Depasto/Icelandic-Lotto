import itertools
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from gated_ranking import next_rankings
from hybrid_selector import CoveragePool
from model import rank_combination, rank_scale
from shared_data import FEATURES, build_features
from shared_experiment import next_rankings as shared_rankings


class FakeModel:
    def logits(self, x, maximum):
        return x[:, :, 0] + x[:, :, 2]

    def predict(self, x, maxima):
        if maxima.shape != (1,) or maxima.dtype.kind not in "iu" or x.shape != (1, 45, len(FEATURES)):
            raise ValueError("Unexpected feature or pool shape.")
        network = self.logits(x, maxima[0])
        diagnostics = np.arange(len(FEATURES))[None, :]
        return ({"gated": network.copy(), "network": network, "uniform": np.zeros_like(network),
                 "static": -network}, diagnostics, diagnostics + 1)


class GatedRankingTests(unittest.TestCase):
    def setUp(self):
        draws = pd.DataFrame({
            "date": pd.date_range("2020-01-04", periods=3, freq="7D"),
            "combination": [(1, 2, 3, 4, 5), (1, 2, 3, 4, 5), (1, 3, 4, 6, 8)],
            "maximum": [8, 8, 8],
        })
        draws["rank"] = [rank_combination(row, 8) for row in draws.combination]
        _, history = build_features(draws)
        self.date = "2020-01-25"
        self.bundle = {
            "draws": draws, "history": history, "model": FakeModel(),
            "schedule": [{"first_draw": "2020-01-04", "maximum": 8},
                         {"first_draw": self.date, "maximum": 9}],
            "ranking_args": {"seed": 1, "proposal_count": 50, "tickets": 6},
            "selected": {"policy": "gated"}}

    def test_paired_rankings_match_original_controls_and_exclude_history(self):
        with patch("gated_ranking.CoveragePool", wraps=CoveragePool) as graph:
            tables, numbers, prediction, gates, norms = next_rankings(self.bundle, self.date)
            graph.assert_called_once()
        controls, _, _ = shared_rankings({**self.bundle, "network": self.bundle["model"]}, self.date)
        for policy in ("network", "uniform"):
            pd.testing.assert_frame_equal(tables[policy], controls[policy])
        pd.testing.assert_frame_equal(tables["gated"], tables["network"])
        self.assertEqual(set(tables), {"network", "uniform", "gated", "static"})
        self.assertEqual(prediction["policy"], "gated")
        self.assertEqual(prediction["maximum"], 9)
        np.testing.assert_array_equal(gates, np.arange(len(FEATURES)))
        np.testing.assert_array_equal(norms, gates + 1)
        np.testing.assert_array_equal(numbers.number, np.arange(1, 10))
        np.testing.assert_array_equal(numbers[list(FEATURES)], self.bundle["history"].features(9)[:9])
        for policy, table in tables.items():
            combinations = [tuple(map(int, row.split(","))) for row in table.combination]
            self.assertEqual(len(set(combinations)), 6)
            self.assertTrue(set(combinations).isdisjoint(self.bundle["draws"].combination))
            self.assertEqual(table.position.tolist(), list(range(1, 7)))
            self.assertEqual(table["rank"].tolist(), [rank_combination(row, 9) for row in combinations])
            self.assertEqual(prediction[policy]["rank_one"], table.combination.iloc[0])
            self.assertEqual(prediction[policy]["covered_outcomes"], table.marginal_new_outcomes.sum())
            self.assertAlmostEqual(prediction[policy]["covered_probability"], table.marginal_probability.sum())

    def test_probabilities_and_direction_match_enumeration_at_pool_change(self):
        _, numbers, prediction, _, _ = next_rankings(self.bundle, self.date)
        outcomes = np.array(list(itertools.combinations(range(9), 5)))
        previous = self.bundle["draws"]["rank"].iloc[-1]
        direction = np.sign(np.arange(len(outcomes)) * rank_scale(8) - previous * rank_scale(9))
        for policy in ("network", "uniform", "gated", "static"):
            weights = np.exp(numbers[f"{policy}_logit"].to_numpy()[outcomes].sum(axis=1))
            weights /= weights.sum()
            expected = [weights[direction == step].sum() for step in (-1, 0, 1)]
            actual = prediction[policy]["direction"]
            np.testing.assert_allclose([actual[key] for key in ("down", "equal", "up")], expected)
            marginals = [weights[(outcomes == number).any(axis=1)].sum() for number in range(9)]
            np.testing.assert_allclose(numbers[f"{policy}_inclusion_probability"], marginals)

    def test_rejects_prediction_inside_history(self):
        for bad_date in ("2020-01-18", "2020-01-04", pd.NaT):
            with self.assertRaises(ValueError):
                next_rankings(self.bundle, bad_date)


if __name__ == "__main__":
    unittest.main()
