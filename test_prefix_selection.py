import argparse
from itertools import combinations
import math
import unittest

import numpy as np
import pandas as pd

from model import rank_combination
from prefix_coverage import _colex, _tables, coverage_counts
from prefix_experiment import run_window
from prefix_selection import _gains, pair_cost, rerank
from synthetic_history import synthetic_draws


class PrefixTests(unittest.TestCase):
    def test_overlap_cost_and_exact_increment_agree_with_enumeration(self):
        n = 11
        tickets = np.array(list(combinations(range(n), 5)))
        first = set(tickets[0])
        covered = np.array([len(first.intersection(t)) >= 3 for t in tickets])
        for overlap in range(6):
            second = set(range(5 - overlap, 10 - overlap))
            count = sum(len(second.intersection(t)) >= 3 and c for c, t in zip(covered, tickets))
            self.assertEqual(pair_cost(n)[overlap], count)
        available = np.ones(math.comb(n, 5), dtype=bool)
        available[_colex(tickets[covered])] = False
        (p3, t3), (p4, t4) = _tables(n)
        choices = tickets[::13]
        gains = _gains(available, t3[_colex(choices[:, p3])],
                       t4[_colex(choices[:, p4])], _colex(choices))
        expected = [sum(len(set(ticket).intersection(t)) >= 3 for t in tickets[~covered])
                    for ticket in choices]
        np.testing.assert_array_equal(gains, expected)

    def test_fallback_when_three_shared_numbers_are_unavoidable(self):
        tickets = np.array(list(combinations(range(1, 8), 5)))
        order, old, new = rerank(tickets, 7, (1, 10))
        np.testing.assert_array_equal(order, np.arange(len(order)))
        np.testing.assert_array_equal(old, new)
        with self.assertRaises(ValueError):
            rerank(np.vstack([tickets, tickets[0, ::-1]]), 7, (1, 10))

    def test_rerank_preserves_every_ticket_and_coverage_at_each_cutoff(self):
        rng = np.random.default_rng(42)
        n = 30
        tickets = np.array([rng.choice(n, 5, replace=False) + 1 for _ in range(260)])
        tickets = np.unique(np.sort(tickets), axis=0)
        cutoffs = (1, 10, 25, 50)
        order, before, after = rerank(tickets, n, cutoffs)
        self.assertEqual(order[0], 0)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(tickets)))
        np.testing.assert_array_equal(after, coverage_counts(tickets[order], n, cutoffs))
        self.assertTrue((before <= after).all())
        self.assertGreater(after[1, 0], before[1, 0])
        self.assertEqual(after[-1, 1], 50 * (1 + 5 * (n - 5)))
        self.assertTrue((np.diff(order[50:]) > 0).all())
        np.testing.assert_array_equal(order, rerank(tickets, n, cutoffs)[0])

    def test_last_draw_cannot_change_its_own_prefixes(self):
        draws = synthetic_draws(60, False)
        # Use a single pool so the test only needs one small lookup table.
        draws["maximum"] = 20
        rng = np.random.default_rng(4)
        draws["combination"] = [tuple(sorted(rng.choice(20, 5, replace=False) + 1)) for _ in range(60)]
        changed = draws.copy()
        changed.at[59, "combination"] = (1, 2, 3, 4, 5)
        def replay(data):
            data["rank"] = [rank_combination(row.combination, 20) for row in data.itertuples()]
            args = argparse.Namespace(seed=42, tickets=25, proposal_count=60, warmup=5)
            frame = run_window("test", data, 58, args, None)
            for name in ("compact", "uniform"):
                full = frame[frame.k == 25].set_index(["policy", "index"])
                cols = ["best_hits", "rank_one", "exact_3", "exact_4", "exact_5", "covered3", "covered4"]
                pd.testing.assert_frame_equal(full.loc[name, cols], full.loc[name + "_new", cols])
            return frame[["index", "policy", "k", "rank_one", "covered3", "covered4", "old_members"]]
        pd.testing.assert_frame_equal(replay(draws), replay(changed))


if __name__ == "__main__":
    unittest.main()
