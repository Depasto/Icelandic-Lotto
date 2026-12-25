import itertools
import math
import unittest

import numpy as np

from hybrid_selector import CoveragePool, index_compatibility, select_portfolio
from model import rank_combination


class HybridSelectorTests(unittest.TestCase):
    def test_exact_outcome_coverage_matches_exhaustive_enumeration(self):
        for maximum in (5, 6, 8, 10):
            outcomes = list(itertools.combinations(range(1, maximum + 1), 5))
            candidates = np.asarray(outcomes[::max(1, len(outcomes) // 7)])
            graph = CoveragePool(candidates, maximum)
            for length in (1, len(candidates)):
                expected = sum(any(len(set(outcome) & set(c)) >= 4 for c in candidates[:length])
                               for outcome in outcomes)
                self.assertEqual(graph.covered_count(np.arange(length)), expected)
            for row in graph.outcomes:
                self.assertEqual(len(set(row)), 1 + 5 * (maximum - 5))

    def test_greedy_marginals_match_brute_force_each_step(self):
        maximum = 9
        all_sets = list(itertools.combinations(range(1, maximum + 1), 5))
        candidates = np.asarray(all_sets[::4])
        ranks = np.asarray([rank_combination(tuple(c), maximum) for c in candidates]) / (len(all_sets) - 1)
        logp = np.linspace(-7, -4, len(candidates))
        graph = CoveragePool(candidates, maximum)
        result = select_portfolio(candidates, logp, ranks, 0.3, 0.6, 10,
                                  index_weight=0.15, coverage=graph, maximum=maximum)
        from scipy.special import expit
        modular = expit(logp + math.log(len(all_sets))) + 0.15 * index_compatibility(ranks, 0.3, 0.6)
        covered, picked = set(), []
        for step in range(10):
            scores = []
            for index in range(len(candidates)):
                gain = len(set(graph.outcomes[index]) - covered)
                scores.append(-np.inf if index in picked else modular[index] + gain / graph.outcomes_per_ticket)
            chosen = int(np.argmax(scores))
            self.assertEqual(result["selected_indices"][step], chosen)
            self.assertAlmostEqual(result["selection_scores"][step], scores[chosen])
            self.assertEqual(result["marginal_new_outcomes"][step], len(set(graph.outcomes[chosen]) - covered))
            covered.update(graph.outcomes[chosen])
            picked.append(chosen)
        self.assertEqual(result["covered_outcomes"], len(covered))

    def test_zero_weight_fully_disables_index_influence(self):
        candidates = np.asarray(list(itertools.combinations(range(1, 10), 5))[::5])
        ranks = np.linspace(0, 1, len(candidates))
        logp = np.linspace(-8, -4, len(candidates))
        a = select_portfolio(candidates, logp, ranks, 0.1, 0.8, 12, maximum=9)
        b = select_portfolio(candidates, logp, ranks, 0.9, 0.2, 12, maximum=9)
        np.testing.assert_array_equal(a["selected_indices"], b["selected_indices"])
        np.testing.assert_array_equal(a["selection_scores"], b["selection_scores"])

    def test_index_bonus_is_bounded_and_never_a_hard_filter(self):
        q = np.linspace(0, 1, 100)
        bonus = index_compatibility(q, 0.8, 0.3)
        self.assertTrue(np.all((bonus > 0) & (bonus <= 1)))
        self.assertGreater(bonus[80], bonus[5])
        candidates = np.asarray(list(itertools.combinations(range(1, 9), 5)))
        result = select_portfolio(candidates, np.full(len(candidates), -5.),
                                  np.linspace(0, 1, len(candidates)), 0.8, 0.3,
                                  len(candidates), index_weight=0.35, maximum=8)
        self.assertEqual(len(set(result["selected_indices"])), len(candidates))

    def test_no_coverage_weight_is_plain_combined_ranking(self):
        candidates = np.asarray(list(itertools.combinations(range(1, 9), 5)))
        result = select_portfolio(candidates, np.linspace(-9, -4, len(candidates)),
                                  np.linspace(0, 1, len(candidates)), 0.5, 0.2,
                                  10, coverage_weight=0, maximum=8)
        np.testing.assert_array_equal(result["selected_indices"], np.arange(len(candidates) - 1, len(candidates) - 11, -1))
        self.assertTrue(np.all(np.diff(result["selection_scores"]) <= 0))

    def test_invalid_inputs_and_mismatched_cache_are_rejected(self):
        with self.assertRaises(ValueError):
            CoveragePool([[1, 2, 3, 4, 4]], 8)
        with self.assertRaises(ValueError):
            CoveragePool([[1, 2, 3, 4, 5]] * 2, 8)
        with self.assertRaises(ValueError):
            index_compatibility([0.3], 1.1, 0.5)
        candidates = np.asarray([[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]])
        with self.assertRaises(ValueError):
            select_portfolio(candidates, [-3., -2.], [0., 0.1], 0.5, 0.7, 3, maximum=8)


if __name__ == "__main__":
    unittest.main()
