import argparse
import itertools
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from hybrid_selector import CoveragePool
from inversion_portfolio import compare_portfolios
from model import rank_combination
from shared_experiment import backtest
from weighted_selection import select_mass


class InversionPortfolioTests(unittest.TestCase):
    def setUp(self):
        self.draws = pd.DataFrame({
            "date": pd.date_range("2020-01-04", periods=5, freq="7D"),
            "combination": [(1, 2, 3, 4, 5), (2, 3, 4, 6, 8), (1, 3, 4, 6, 7),
                            (1, 2, 3, 4, 5), (1, 2, 7, 8, 9)],
            "maximum": [8, 8, 8, 9, 9],
        })
        self.draws["rank"] = [rank_combination(row.combination, row.maximum)
                              for row in self.draws.itertuples()]
        self.args = argparse.Namespace(seed=91, tickets=10, proposal_count=30)
        network = np.random.default_rng(42).normal(size=(3, 45))
        self.scores = {"network": network, "neutral": network.copy(), "inverted": -network,
                       "uniform": np.zeros_like(network)}

    def test_paired_results_match_existing_network_and_uniform_controls(self):
        with patch("inversion_portfolio.CoveragePool", wraps=CoveragePool) as graph:
            frame = compare_portfolios(self.draws, 2, self.scores, self.args, None)
            self.assertEqual(graph.call_count, 3)
        self.assertEqual(len(frame), 12)
        network = frame[frame.policy == "network"].drop(columns="policy")
        neutral = frame[frame.policy == "neutral"].drop(columns="policy")
        pd.testing.assert_frame_equal(network.reset_index(drop=True), neutral.reset_index(drop=True))
        baseline, _ = backtest(self.draws, 2, self.scores["network"], self.args, time.monotonic() + 10)
        paired = frame[frame.policy.isin(["network", "uniform"])].reset_index(drop=True)
        common = list(frame.columns.intersection(baseline.columns))
        pd.testing.assert_frame_equal(paired[common], baseline[common])

    def test_ticket_counts_match_individual_intersections_and_exclude_history(self):
        scores = {name: values[:1] for name, values in self.scores.items()}
        proposals = sorted(set(itertools.combinations(range(1, 9), 5)) - set(self.draws.combination[:2]))
        args = argparse.Namespace(seed=42, tickets=len(proposals), proposal_count=len(proposals))
        frame = compare_portfolios(self.draws, 2, scores, args, None)
        hits = [len(set(ticket).intersection(self.draws.combination.iloc[2])) for ticket in proposals]
        for k in (3, 4, 5):
            np.testing.assert_array_equal(frame[f"exact_{k}"], hits.count(k))
        self.assertTrue((frame.best_hits == 5).all())
        self.assertTrue((frame.exact_5 == 1).all())

    def test_target_changes_cannot_affect_any_selection(self):
        def capture(draws):
            ranked = []

            def record(graph, ranks, logits, partition, tickets):
                result = select_mass(graph, ranks, logits, partition, tickets)
                ranked.append(ranks[result["selected_indices"]].tolist())
                return result

            with patch("inversion_portfolio.select_mass", side_effect=record):
                frame = compare_portfolios(draws, 2, self.scores, self.args, None)
            return ranked, frame

        altered = self.draws.copy()
        altered.at[4, "combination"] = (2, 3, 4, 5, 6)
        altered.at[4, "rank"] = rank_combination(altered.combination.iloc[4], 9)
        original, before = capture(self.draws)
        changed, after = capture(altered)
        self.assertEqual(original, changed)
        self.assertFalse(before.target_log_probability.equals(after.target_log_probability))
        self.assertTrue((before[before["index"] == 3].exact_5 == 0).all())

    def test_expired_deadline_and_misaligned_rows_fail(self):
        with self.assertRaises(TimeoutError):
            compare_portfolios(self.draws, 2, self.scores, self.args, time.monotonic() - 0.1)
        with self.assertRaises(ValueError):
            compare_portfolios(self.draws, 2, {**self.scores, "neutral": np.zeros((2, 45))},
                               self.args, None)


if __name__ == "__main__":
    unittest.main()
