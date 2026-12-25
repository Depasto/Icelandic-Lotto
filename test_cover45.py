from itertools import combinations
from pathlib import Path
import tempfile
import unittest

import numpy as np
from openpyxl import load_workbook
import pandas as pd

from cover45 import _transversals, make_ranking, TOTAL
from cover45_experiment import CUTOFFS, audit, exact_hits, replay, run
from portfolio_audit import best_hit_counts


class Cover45Tests(unittest.TestCase):
    def test_all_three_group_projections_are_complete(self):
        blocks = _transversals()
        self.assertEqual(blocks.shape, (729, 5))
        for cols in combinations(range(5), 3):
            values = blocks[:, cols]
            self.assertTrue(np.all(values // 9 == np.array(cols)))
            self.assertEqual(len(set(map(tuple, values))), 729)

    def test_triples_are_unique_and_every_result_covered(self):
        rows = make_ranking([], 101)
        self.assertEqual(len({t for row in rows for t in combinations(row, 3)}), 10000)
        hist = best_hit_counts(rows, 45, CUTOFFS)
        np.testing.assert_array_equal(hist[-1], [0, 0, 0, TOTAL-201000, 200000, 1000])
        np.testing.assert_array_equal(hist[:, 4], 200*np.array(CUTOFFS))
        np.testing.assert_array_equal(hist[:, 5], CUTOFFS)
        self.assertEqual(hist[0, 3:].sum(), 8001)

    def test_history_exclusion_and_relabelled_invariance(self):
        first = make_ranking([], seed=9)
        forbidden = [tuple(first[1][::-1]), tuple(first[1]), tuple(first[2])]
        with self.assertRaises(RuntimeError):
            make_ranking(forbidden, seed=9, attempts=1)
        second = make_ranking(forbidden, seed=9)
        self.assertTrue(set(map(tuple, second)).isdisjoint(map(tuple, first[1:3])))
        np.testing.assert_array_equal(second, make_ranking(forbidden, seed=9))
        np.testing.assert_array_equal(best_hit_counts(first), best_hit_counts(second))

    def test_exact_thresholds_are_not_cumulative(self):
        row = np.array([[1, 4, 16, 29, 45]])
        self.assertEqual(exact_hits(row), dict(exact_3=7800, exact_4=200, exact_5=1,
                                              covered3=8001, covered4=201))

    def test_replay_can_match_unseen_answer_and_reject_a_repeat(self):
        first = tuple(make_ranking([], 42)[0])
        data = pd.DataFrame(dict(maximum=[45, 45], combination=[first, first],
                                 date=pd.to_datetime(["2025-05-24", "2025-05-31"])))
        _, results = replay(data)
        self.assertEqual(results.best.iloc[0], 5)
        self.assertIn(results.best.iloc[1], (3, 4))
        for bad in ([1, 2, 3, 4, 4], [1, 2, 3, 4, 46], [1, 2, 3, 4.5, 6]):
            with self.assertRaises(ValueError):
                make_ranking([bad])
        with self.assertRaises(ValueError):
            run(data, data.date.iloc[-1], None)

    def test_checker_export(self):
        from cover45_export import save_book
        tickets = make_ranking([], 7)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "check.xlsx"
            save_book(tickets, pd.DataFrame(audit(tickets, "design")),
                      {"date":"2026-09-19", "last_date":"2026-09-12"}, pd.DataFrame(), path)
            book = load_workbook(path)
            s = book["Sprawdź"]
            self.assertIn("MAX(G6:G1005)", s["F3"].value)
            self.assertIn("COUNTIF($A$3:$E$3,F1005)", s["G1005"].value)
            self.assertEqual(s.max_row, 1005)
            np.testing.assert_array_equal(list(s.iter_rows(min_row=6, min_col=2, max_col=6,
                                                         values_only=True)), tickets)
            book.close()


if __name__ == "__main__":
    unittest.main()
