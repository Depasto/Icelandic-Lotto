import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from feature_inversion import (diagnostic, evaluate_features, main, parser, portfolio_scores,
                               training_reference, validation_table)
from shared_data import FEATURES
from shared_network import log_prob
from synthetic_history import synthetic_draws


class FirstFeature:
    def logits(self, x, maxima):
        return x[:, :, 0]


class InversionTests(unittest.TestCase):
    def test_reflection_reverses_conditional_odds_and_renormalizes(self):
        x = np.zeros((20, 45, len(FEATURES)))
        x[:, 0, 0] = 1.0
        x[:, 1, 0] = -1.0
        pools = np.full(20, 6)
        actual = np.tile([2, 3, 4, 5, 6], (20, 1))
        fold = evaluate_features(FirstFeature(), x, pools, actual, np.zeros(len(FEATURES)))
        scores = fold.policies(FEATURES[0])
        np.testing.assert_array_equal(scores["inverted"], -scores["network"])
        np.testing.assert_array_equal(scores["neutral"], 0)
        np.testing.assert_allclose(fold.original + fold.flip[:, 0], log_prob(scores["inverted"], pools, actual))
        self.assertTrue(np.all(fold.flip[:, 0] > fold.off[:, 0]))
        self.assertTrue(np.all(fold.off[:, 0] > 0))
        table = validation_table([fold, fold], 42)
        self.assertEqual(table.feature.iloc[0], FEATURES[0])
        self.assertEqual(list(table[table.eligible].feature), [FEATURES[0]])
        opposite = evaluate_features(FirstFeature(), x, pools, np.tile([1, 3, 4, 5, 6], (20, 1)),
                                     np.zeros(len(FEATURES)))
        self.assertFalse(validation_table([fold, opposite], 42).eligible.any())

    def test_reference_excludes_ineligible_slots(self):
        x = np.full((2, 45, 2), 500.0)
        x[0, :5] = [1, 3]
        x[1, :6] = [1, 5]
        np.testing.assert_allclose(training_reference(x, [5, 6]), [1, 45 / 11])

    def test_conditional_pair_intervention_stops_at_half(self):
        x = np.zeros((3, 45, len(FEATURES)))
        j = FEATURES.index("pair_residual_with_previous")
        x[:, :2, j] = [1., -1.]
        class PairFeature:
            def logits(self, x, maxima):
                return x[:, :, j]
        effects = evaluate_features(PairFeature(), x, np.full(3, 6),
                                    np.tile([1, 2, 3, 4, 5], (3, 1)), np.zeros(len(FEATURES)))
        scores = portfolio_scores(effects, FEATURES[0], [.49, .5, .99])
        np.testing.assert_array_equal(scores["pair_neutral_lower"][0], 0)
        np.testing.assert_array_equal(scores["pair_inverted_lower"][0], -scores["network"][0])
        for key in ("pair_neutral_lower", "pair_inverted_lower"):
            np.testing.assert_array_equal(scores[key][1:], scores["network"][1:])

    def test_test_targets_never_choose_feature_or_first_forecasts(self):
        draws = synthetic_draws(100, True)
        args = parser().parse_args(["--warmup", "5", "--threads", "1",
                                    "--test-start-date", str(draws.date.iloc[80].date()),
                                    "--test-end-date", str(draws.date.iloc[-1].date())])
        table, report, contexts, scores = diagnostic(draws, args)
        changed = draws.copy()
        for i in range(80, 100):
            changed.at[i, "combination"] = (1, 2, 3, 4, 5)
            changed.at[i, "normalized_rank"] = 0.0
        altered, other, revised, new_scores = diagnostic(changed, args)
        pd.testing.assert_frame_equal(table.filter(regex="^(?!test_)"), altered.filter(regex="^(?!test_)"))
        for key in ["worst_feature", "neutral_values", "eligible", "most_frequent_conflict"]:
            self.assertEqual(report[key], other[key])
        self.assertTrue(all(ref["newly_eligible"] == 0 for ref in report["neutral_values"]))
        pd.testing.assert_frame_equal(contexts["validation"]["pairs"], revised["validation"]["pairs"])
        for policy in scores:
            np.testing.assert_array_equal(scores[policy][0], new_scores[policy][0])

    def test_end_to_end_shared_sets_and_workbook(self):
        draws = synthetic_draws(65, False)
        draws.date = pd.date_range("2025-06-07", periods=65, freq="7D")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "report"
            pd.DataFrame({"date": draws.date, "numbers": [",".join(map(str, c))
                         for c in draws.combination]}).to_excel(root / "draws.xlsx", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                report = main(["--data", folder, "--output", str(out), "--warmup", "4", "--threads", "1",
                               "--test-start-date", str(draws.date.iloc[60].date()),
                               "--test-end-date", str(draws.date.iloc[63].date()), "--tickets", "7",
                               "--proposal-count", "36"])
            self.assertEqual(report["status"], "complete")
            self.assertEqual(sum(report["paired_4plus"]["network"].values()), 4)
            self.assertEqual(len(pd.read_csv(out / "portfolios.csv")), 24)
            self.assertEqual(len(pd.read_csv(out / "pairs.csv")), 110)
            workbook = load_workbook(out / "diagnostics.xlsx", read_only=True)
            self.assertIn("Konflikty w grupach", workbook.sheetnames)
            workbook.close()


if __name__ == "__main__":
    unittest.main()
