"""Tiny end-to-end checks; no full-data training is started by these tests."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from model import rank_combination, rank_scale
from set_data import RecordFeaturizer
from set_model import evaluate, main, prepare_examples, split_plan, test_end_index


def synthetic_draws(count=48):
    rng = np.random.default_rng(59)
    combinations = [tuple(sorted(map(int, rng.choice(np.arange(1, 39), 5, replace=False)))) for _ in range(count)]
    ranks = [rank_combination(combination, 38) for combination in combinations]
    return pd.DataFrame({"date": pd.date_range("1992-01-04", periods=count, freq="7D"),
                         "combination": combinations, "maximum": 38, "rank": ranks,
                         "normalized_rank": np.asarray(ranks) / rank_scale(38)})


class SetPipelineTests(unittest.TestCase):
    def test_holdout_independent_of_warmup(self):
        draws = synthetic_draws()
        self.assertEqual(split_plan(draws, 4), split_plan(draws, 8))
        self.assertEqual(split_plan(draws, 4)[0], int(0.8 * len(draws)))

    def test_fixed_test_date_survives_appended_record(self):
        first = synthetic_draws(48)
        enlarged = synthetic_draws(49)
        test_date = str(first.date.iloc[38].date())
        self.assertEqual(split_plan(first, 4, test_date)[0], 38)
        self.assertEqual(split_plan(enlarged, 4, test_date)[0], 38)
        self.assertEqual(len(enlarged) - split_plan(enlarged, 4, test_date)[0], 11)
        self.assertEqual(test_end_index(enlarged, 38), 49)
        self.assertEqual(test_end_index(enlarged, 38, str(first.date.iloc[-1].date())), 48)
        with self.assertRaises(ValueError):
            test_end_index(enlarged, 38, str(first.date.iloc[37].date()))

    def test_overlap_reward_prefers_four_hits_over_nearer_index_with_one_hit(self):
        draws = synthetic_draws()
        for index, combination in ((19, (1, 2, 3, 4, 5)), (20, (5, 10, 15, 20, 25))):
            draws.at[index, "combination"] = combination
            draws.at[index, "rank"] = rank_combination(combination, 38)
            draws.at[index, "normalized_rank"] = draws.at[index, "rank"] / rank_scale(38)
        four_hits, one_hit = (1, 10, 15, 20, 25), (5, 11, 16, 21, 26)
        ranks = np.asarray([rank_combination(four_hits, 38), rank_combination(one_hit, 38)])
        actual_rank = int(draws.at[20, "rank"])
        self.assertGreater(abs(ranks[0] - actual_rank), abs(ranks[1] - actual_rank))
        featurizer = RecordFeaturizer().fit(draws.iloc[:16])
        with patch("set_model.CandidateHistory.candidates", return_value=ranks):
            overlap = prepare_examples(draws, [20], featurizer, candidate_count=2, with_rewards=True)
            legacy = prepare_examples(draws, [20], featurizer, candidate_count=2,
                                      with_rewards=True, objective="rank_points")
        np.testing.assert_allclose(overlap["rewards"], [[0.6, 0.01]])
        self.assertGreater(legacy["rewards"][0, 1], legacy["rewards"][0, 0])
        summary, scores = evaluate(draws, [20], [ranks[0]])
        self.assertEqual(summary["at_least_4_count"], 1)
        self.assertEqual(summary["mean_overlap_points"], 60)
        self.assertEqual(summary["by_range"]["38"]["mean_overlap_points"], 60)
        self.assertEqual(int(scores["hits"][0]), 4)

    def test_future_outcomes_cannot_change_example_inputs(self):
        draws = synthetic_draws()
        featurizer = RecordFeaturizer().fit(draws.iloc[:16])
        before = prepare_examples(draws, [20], featurizer, candidate_count=8)
        changed = draws.copy()
        for index in range(20, len(draws)):
            replacement = (1, 2, 3, 4, 38)
            changed.at[index, "combination"] = replacement
            changed.at[index, "rank"] = rank_combination(replacement, 38)
            changed.at[index, "normalized_rank"] = changed.at[index, "rank"] / rank_scale(38)
        after = prepare_examples(changed, [20], featurizer, candidate_count=8)
        for key in ("records", "prefixes", "queries", "candidates", "ranks"):
            np.testing.assert_array_equal(before[key], after[key])

    def test_unsorted_prefixes_match_independent_candidates(self):
        draws = synthetic_draws()
        featurizer = RecordFeaturizer().fit(draws.iloc[:16])
        batch = prepare_examples(draws, [25, 16, 25, 21], featurizer, candidate_count=8)
        for position, index in enumerate([25, 16, 25, 21]):
            independent = prepare_examples(draws, [index], featurizer, candidate_count=8)
            np.testing.assert_array_equal(batch["ranks"][position], independent["ranks"][0])
            np.testing.assert_array_equal(batch["candidates"][position], independent["candidates"][0])

    def test_fractional_target_index_rejected(self):
        draws = synthetic_draws()
        with self.assertRaises(ValueError):
            prepare_examples(draws, [12.5], RecordFeaturizer().fit(draws), candidate_count=8)

    def test_prepare_and_short_synthetic_training(self):
        draws = synthetic_draws()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            pd.DataFrame({"date": draws.date,
                          "numbers": [",".join(map(str, combination)) for combination in draws.combination]}).to_excel(data / "tiny.xlsx", index=False)
            for objective in ("overlap", "rank_points"):
                with self.subTest(objective=objective):
                    output = root / objective
                    arguments = ["--data", str(data), "--output", str(output), "--warmup", "4",
                                 "--candidates", "8", "--max-iter", "2", "--max-seconds", "0.2",
                                 "--objective", objective, "--tickets", "2", "--proposal-count", "8",
                                 "--test-end-date", str(draws.date.iloc[-2].date())]
                    with contextlib.redirect_stdout(io.StringIO()):
                        prepared = main(arguments)
                    self.assertEqual(prepared["status"], "not_trained")
                    self.assertEqual(prepared["objective"], objective)
                    self.assertFalse((output / "model.joblib").exists())
                    with contextlib.redirect_stdout(io.StringIO()):
                        trained = main(arguments + ["--train"])
                    self.assertEqual(trained["status"], "trained")
                    self.assertEqual(trained["test"]["samples"], 9)
                    self.assertEqual(trained["split"]["records_after_test"], 1)
                    self.assertEqual(trained["split"]["test_last_date"], str(draws.date.iloc[-2].date()))
                    self.assertEqual(trained["planned_training"]["optimizer_fits"], 6)
                    self.assertTrue(np.isfinite(trained["test"]["mean_points"]))
                    self.assertTrue(np.isfinite(trained["test"]["mean_overlap_points"]))
                    saved = json.loads((output / "report.json").read_text())
                    self.assertEqual(saved["data_sha256"], prepared["data_sha256"])
                    self.assertEqual(joblib.load(output / "evaluation_model.joblib")["train_records"], 38)
                    bundle = joblib.load(output / "model.joblib")
                    self.assertEqual(len(bundle["draws"]), 48)
                    self.assertEqual(bundle["objective"], objective)
                    self.assertEqual(bundle["hit_points"], [0, 1, 3, 20, 60, 100])
                    backtest = pd.read_csv(output / "backtest.csv")
                    for row in backtest.itertuples():
                        combination = tuple(map(int, row.predicted_combination.split(",")))
                        self.assertEqual(len(set(combination)), 5)
                        self.assertNotIn(combination, set(draws.combination.iloc[:row.index]))
                    if objective == "overlap":
                        self.assertEqual(saved["selection_metric"], "mean_best_overlap_points")
                        self.assertEqual(saved["portfolio_test"]["samples"], 9)
                        saved_ranking = pd.read_csv(output / "ranking2.csv")
                        self.assertEqual(len(saved_ranking), 2)
                        from portfolio import rank_portfolio
                        direct_ranking = rank_portfolio(
                            bundle["model"], bundle["featurizer"], bundle["draws"],
                            draws.date.iloc[-1] + pd.Timedelta(days=7), 38,
                            ticket_count=2, proposal_count=8, seed=bundle["seed"])
                        self.assertEqual(list(saved_ranking["rank"]), list(direct_ranking["rank"]))
                        self.assertEqual(list(saved_ranking.combination), list(direct_ranking.combination))
                        np.testing.assert_allclose(saved_ranking.model_score, direct_ranking.model_score)
                        self.assertTrue((output / "portfolio_backtest.csv").exists())
                        self.assertEqual(len(pd.read_csv(output / "next_candidates.csv")), 2)
                    else:
                        self.assertEqual(saved["selection_metric"], "mean_points")
                        self.assertIsNone(saved["portfolio_test"])
                        self.assertEqual(len(pd.read_csv(output / "next_candidates.csv")), 8)


if __name__ == "__main__":
    unittest.main()
