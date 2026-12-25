import itertools
import math
import unittest

import numpy as np
from scipy.special import logsumexp

from hybrid_selector import CoveragePool, select_portfolio
from weighted_selection import select_distribution, select_mass


class WeightedSelectionTests(unittest.TestCase):
    def test_every_greedy_step_matches_exhaustive_outcome_enumeration(self):
        maximum = 10
        all_sets = list(itertools.combinations(range(1, maximum + 1), 5))
        rng = np.random.default_rng(42)
        ranks = rng.choice(len(all_sets), size=37, replace=False)
        tickets = np.asarray(all_sets)[ranks]
        graph = CoveragePool(tickets, maximum)
        logits = rng.normal(size=45)
        scores = np.array([sum(logits[i - 1] for i in outcome) for outcome in all_sets])
        partition = logsumexp(scores)
        masses = np.exp(scores - partition)
        result = select_mass(graph, ranks, logits, partition, len(ranks))
        self._check_steps(result, all_sets, tickets, ranks, masses)

    def test_joint_rule_matches_brute_force_and_preserves_input(self):
        maximum = 10
        all_sets = list(itertools.combinations(range(1, maximum + 1), 5))
        rng = np.random.default_rng(413)
        ranks = rng.choice(len(all_sets), size=31, replace=False)
        tickets = np.asarray(all_sets)[ranks]
        graph = CoveragePool(tickets, maximum)
        # Interactions inside a ticket, with continuous noise to avoid ties.
        scores = rng.normal(0, .1, len(all_sets))
        scores += [1.4 * ({1, 4} <= set(s)) - 2. * ({2, 5, 6} <= set(s)) for s in all_sets]
        masses = np.exp(scores - logsumexp(scores))
        order = sorted(range(len(all_sets)), key=lambda i: all_sets[i][::-1])
        colex = masses[order]
        colex.flags.writeable = False
        result = select_distribution(graph, ranks, colex, len(ranks))
        np.testing.assert_array_equal(colex, masses[order])
        self._check_steps(result, all_sets, tickets, ranks, masses)

    def _check_steps(self, result, all_sets, tickets, ranks, masses):
        neighborhoods = [
            {i for i, outcome in enumerate(all_sets) if len(set(ticket).intersection(outcome)) >= 4}
            for ticket in tickets
        ]
        remaining, covered = set(range(len(ranks))), set()
        for step, chosen in enumerate(result["selected_indices"]):
            gain = {i: math.fsum(masses[j] for j in neighborhoods[i] - covered) for i in remaining}
            best = max(remaining, key=lambda i: (gain[i], -ranks[i]))
            self.assertEqual(chosen, best)
            self.assertAlmostEqual(result["marginal_probability"][step], gain[best], places=13)
            self.assertEqual(result["marginal_new_outcomes"][step], len(neighborhoods[best] - covered))
            covered.update(neighborhoods[best])
            remaining.remove(best)
        self.assertAlmostEqual(result["covered_probability"], float(masses[list(covered)].sum()))
        self.assertEqual(result["covered_outcomes"], len(covered))
        self.assertEqual(result["uniform_future_coverage"], len(covered) / len(all_sets))

    def test_equal_eligible_logits_exactly_reproduce_control_and_ties(self):
        rng = np.random.default_rng(33)
        for maximum in (5, 6, 9, 12):
            all_sets = list(itertools.combinations(range(1, maximum + 1), 5))
            total = len(all_sets)
            ranks = rng.permutation(total)[:80]
            tickets = np.asarray(all_sets)[ranks]
            graph = CoveragePool(tickets, maximum)
            scaled = ranks / max(1, total - 1)
            control = select_portfolio(tickets, np.full(len(ranks), -math.log(total)), scaled,
                                       0.5, 0.5, len(tickets), maximum=maximum, coverage=graph)
            logits = rng.normal(size=45)
            for value, input_ranks in [(0.0, ranks), (0.25, scaled)]:
                logits[:maximum] = value
                result = select_mass(graph, input_ranks, logits, math.log(total) + 5 * value, len(tickets))
                for key in ("selected_indices", "marginal_new_outcomes", "covered_outcomes"):
                    np.testing.assert_array_equal(result[key], control[key])
                self.assertAlmostEqual(result["covered_probability"], control["uniform_future_coverage"])
                joint = select_distribution(graph, input_ranks, np.full(total, 1 / total), len(tickets))
                for key in result:
                    np.testing.assert_array_equal(joint[key], result[key])

    def test_zero_joint_gains_tie_by_rank_but_still_count_coverage(self):
        # The first colex outcome can be reached by two of the proposals.
        graph = CoveragePool([[1, 2, 3, 4, 7], [1, 2, 3, 4, 6], [3, 4, 5, 6, 7]], 7)
        mass = np.zeros(graph.total_outcomes)
        mass[0] = 1.
        result = select_distribution(graph, [2, 1, 20], mass, 3)
        np.testing.assert_array_equal(result["selected_indices"], [1, 0, 2])
        np.testing.assert_array_equal(result["marginal_probability"], [1., 0., 0.])
        self.assertEqual(result["covered_outcomes"], graph.covered_count([0, 1, 2]))
        self.assertEqual(result["covered_probability"], 1.)

    def test_invalid_joint_distributions_are_rejected(self):
        graph = CoveragePool([[1, 2, 3, 4, 5]], 6)
        for bad in (np.ones(6), np.zeros(6), np.ones(5) / 5, np.ones((6, 1)) / 6,
                    [2., -1., 0., 0., 0., 0.], [np.nan] * 6, [np.inf] * 6):
            with self.assertRaises(ValueError):
                select_distribution(graph, [0], bad, 1)

    def test_ticket_exclusion_does_not_remove_outcome_probability(self):
        # A previous draw [1,2,3,4,5] cannot be proposed, but is a 4/5 hit
        # for the only remaining proposal, and must count in its probability.
        maximum = 7
        graph = CoveragePool([[1, 2, 3, 4, 6]], maximum)
        logits = np.array([3.] * 5 + [-3., -3.])
        outcomes = np.array(list(itertools.combinations(range(maximum), 5)))
        scores = logits[outcomes].sum(axis=1)
        partition = logsumexp(scores)
        result = select_mass(graph, [1], logits, partition, 1)
        self.assertGreater(result["covered_probability"], np.exp(scores[0] - partition))
        self.assertGreater(result["covered_probability"], 0.99)
        self.assertEqual(result["covered_outcomes"], 11)

    def test_invalid_budget_dimensions_or_nonfinite_scores(self):
        graph = CoveragePool([[1, 2, 3, 4, 5]], 6)
        for ranks, logits, partition, budget in [
                ([], np.zeros(6), 1., 1), ([0], np.zeros(5), 1., 1),
                ([0], np.full(6, np.nan), 1., 1), ([0], np.zeros(6), np.inf, 1),
                ([0], np.zeros(6), 1., 2), ([0], np.zeros(6), 1., False)]:
            with self.assertRaises(ValueError):
                select_mass(graph, ranks, logits, partition, budget)


if __name__ == "__main__":
    unittest.main()
