import itertools
import unittest

import numpy as np
import pandas as pd

from model import rank_combination, rank_scale
from portfolio import evaluate_portfolios, rank_portfolio, uniform_portfolio_probability
from set_data import RecordFeaturizer


class RankScorer:
    def score(self, records, prefixes, queries, candidates):
        return candidates[:, :, 50]


def history_frame():
    values = [(1, 2, 3, 4, 5), (1, 2, 3, 6, 8), (2, 3, 5, 6, 7), (1, 4, 5, 7, 8)]
    ranks = [rank_combination(c, 8) for c in values]
    return pd.DataFrame({"date": pd.date_range("2020-01-04", periods=4, freq="7D"),
                         "combination": values, "maximum": 8, "rank": ranks,
                         "normalized_rank": np.asarray(ranks) / rank_scale(8)})


class PortfolioTests(unittest.TestCase):
    def test_exact_random_probability_matches_enumeration(self):
        total, good, size = 9, 3, 4
        portfolios = list(itertools.combinations(range(total), size))
        expected = np.mean([any(i < good for i in values) for values in portfolios])
        self.assertAlmostEqual(uniform_portfolio_probability(good, total, size), expected)
        self.assertEqual(uniform_portfolio_probability(0, 9, 4), 0)
        self.assertEqual(uniform_portfolio_probability(6, 9, 4), 1)

    def test_ranked_distinct_tickets_exclude_history(self):
        history = history_frame()
        f = RecordFeaturizer().fit(history)
        ranked = rank_portfolio(RankScorer(), f, history, "2020-02-01", 8, 10, 30)
        self.assertEqual(list(ranked.position), list(range(1, 11)))
        self.assertTrue(ranked.model_score.is_monotonic_decreasing)
        self.assertTrue(ranked["rank"].is_unique)
        for combination in ranked.combination:
            self.assertNotIn(tuple(map(int, combination.split(','))), set(history.combination))

    def test_whole_portfolio_is_evaluated_against_answer(self):
        draws = history_frame()
        f = RecordFeaturizer().fit(draws.iloc[:2])
        result = evaluate_portfolios(RankScorer(), f, draws, [3, 2], 10, 30)
        self.assertEqual(list(result["per_draw"]["index"]), [3, 2])
        for index in (2, 3):
            predicted = rank_portfolio(RankScorer(), f, draws.iloc[:index], draws.date.iloc[index], 8, 10, 30)
            actual = set(draws.combination.iloc[index])
            hits = [len(actual.intersection(map(int, c.split(',')))) for c in predicted.combination]
            measured = result["per_draw"].set_index("index").loc[index]
            self.assertEqual(measured.best_hits, max(hits))
            self.assertEqual(measured.exact4_tickets, hits.count(4))
            self.assertEqual(measured.rank_one_hits, hits[0])

    def test_invalid_budget_and_dates_fail(self):
        history = history_frame()
        f = RecordFeaturizer().fit(history)
        with self.assertRaises(ValueError):
            rank_portfolio(RankScorer(), f, history, "2020-02-01", 8, 31, 30)
        with self.assertRaises(ValueError):
            rank_portfolio(RankScorer(), f, history, "2020-01-25", 8, 10, 30)
        with self.assertRaises(TimeoutError):
            evaluate_portfolios(RankScorer(), f, history, [2], 10, 30, deadline=0)


if __name__ == "__main__":
    unittest.main()
