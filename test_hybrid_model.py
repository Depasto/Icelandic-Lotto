"""Tiny checks for the direct generator and shared-pool portfolio pipeline."""

import argparse
import contextlib
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from hybrid_model import (KnownHistory, evaluate_strategies, main, propose_candidates,
                          rank_next, ranks_from_combinations, strategies)
from model import rank_combination, rank_scale
from set_data import RecordFeaturizer, unrank_many


def synthetic_draws(count=48):
    rng = np.random.default_rng(59)
    combinations = [tuple(sorted(map(int, rng.choice(np.arange(1, 39), 5, replace=False)))) for _ in range(count)]
    ranks = np.asarray([rank_combination(combination, 38) for combination in combinations])
    return pd.DataFrame({"date": pd.date_range("1992-01-04", periods=count, freq="7D"),
                         "combination": combinations, "maximum": 38, "rank": ranks,
                         "normalized_rank": ranks / rank_scale(38)})


class FixedSampler:
    def sample(self, records, prefix, query, maximum, count, seed):
        rows = np.asarray([(1, 2, 3, 4, 5), (1, 3, 4, 6, 8)], dtype=int)
        return rows[np.arange(count) % 2]

    def log_prob(self, records, prefixes, queries, candidates, maxima):
        return -candidates.sum(axis=-1) / 10.0

    def predict_index(self, records, prefixes, queries):
        return np.full(len(prefixes), 0.5)


class HybridPipelineTests(unittest.TestCase):
    def test_vector_ranks_match_existing_encoder_and_roundtrip(self):
        for maximum in (5, 8, 38, 42, 45):
            count = min(32, math.comb(maximum, 5))
            ranks = np.linspace(0, math.comb(maximum, 5) - 1, count).astype(int)
            candidates = unrank_many(ranks, maximum)
            computed = ranks_from_combinations(candidates, maximum)
            np.testing.assert_array_equal(computed, ranks)
            self.assertEqual(list(computed), [rank_combination(tuple(row), maximum) for row in candidates])

    def test_neural_duplicates_and_history_are_filled_uniformly(self):
        known = KnownHistory()
        known.append((1, 2, 3, 4, 5))
        inputs = (FixedSampler(), np.zeros((1, 98)), 1, np.zeros(3), 8, known)
        candidates, ranks, details = propose_candidates(*inputs, proposal_count=16, seed=42)
        repeated, repeated_ranks, _ = propose_candidates(*inputs, proposal_count=16, seed=42)
        self.assertEqual(len(set(map(tuple, candidates))), 16)
        self.assertNotIn((1, 2, 3, 4, 5), set(map(tuple, candidates)))
        self.assertEqual(details["neural_raw_draws"], 12)
        self.assertEqual(details["neural_unique_unseen"], 1)
        self.assertEqual(details["uniform_fill"], 15)
        np.testing.assert_array_equal(candidates, repeated)
        np.testing.assert_array_equal(ranks, repeated_ranks)

    def test_zero_index_ablation_is_required(self):
        with self.assertRaises(ValueError):
            strategies(argparse.Namespace(index_weights=[0.15, 0.35], coverage_weight=1))

    def test_shared_pool_and_target_blind_selection(self):
        import hybrid_selector

        draws = synthetic_draws()
        features = RecordFeaturizer().fit(draws.iloc[:16])
        args = argparse.Namespace(tickets=3, proposal_count=16, seed=42,
                                  hit_points=(0, 1, 3, 20, 60, 100),
                                  index_weights=[0, 0.15, 0.35], coverage_weight=1)
        variants = strategies(args)
        pools = []
        real_selector = hybrid_selector.select_portfolio
        def capture(candidates, *rest, **kwargs):
            pools.append(candidates.copy())
            return real_selector(candidates, *rest, **kwargs)
        with patch("hybrid_selector.select_portfolio", side_effect=capture):
            before = evaluate_strategies(FixedSampler(), features, draws, np.asarray([20]), variants, args)
        self.assertEqual(len(pools), 4)
        for pool in pools[1:]:
            np.testing.assert_array_equal(pools[0], pool)
        changed = draws.copy()
        changed.at[20, "combination"] = (1, 2, 3, 4, 38)
        changed.at[20, "rank"] = rank_combination((1, 2, 3, 4, 38), 38)
        changed.at[20, "normalized_rank"] = changed.at[20, "rank"] / rank_scale(38)
        after = evaluate_strategies(FixedSampler(), features, changed, np.asarray([20]), variants, args)
        for variant in variants:
            name = variant["name"]
            self.assertEqual(before[name]["per_draw"].rank_one_combination_index.iloc[0],
                             after[name]["per_draw"].rank_one_combination_index.iloc[0])
            self.assertEqual(before[name]["per_draw"].covered_outcomes.iloc[0],
                             after[name]["per_draw"].covered_outcomes.iloc[0])

    def test_tiny_end_to_end_and_saved_ranking(self):
        draws = synthetic_draws()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, output = root / "data", root / "result"
            data.mkdir()
            pd.DataFrame({"date": draws.date,
                          "numbers": [",".join(map(str, combination)) for combination in draws.combination]}).to_excel(data / "tiny.xlsx", index=False)
            arguments = ["--data", str(data), "--output", str(output), "--warmup", "4",
                         "--tickets", "3", "--proposal-count", "16", "--max-iter", "2",
                         "--max-seconds", "0.2", "--threads", "1", "--latent", "4", "--hidden", "6",
                         "--test-start-date", str(draws.date.iloc[38].date()),
                         "--test-end-date", str(draws.date.iloc[46].date()), "--max-total-seconds", "20"]
            with contextlib.redirect_stdout(io.StringIO()):
                prepared = main(arguments)
            self.assertEqual(prepared["status"], "not_trained")
            self.assertFalse((output / "model.joblib").exists())
            with contextlib.redirect_stdout(io.StringIO()):
                trained = main(arguments + ["--train"])
            self.assertEqual(trained["schema_version"], 2)
            self.assertEqual(trained["test"]["samples"], 9)
            self.assertEqual(trained["training"]["optimizer_fits"], 4)
            self.assertEqual(trained["split"]["records_after_test"], 1)
            self.assertEqual(len(trained["test_ablation_strategies"]), 4)
            summary = trained["test"]
            self.assertTrue(np.isfinite(summary["mean_target_negative_log_likelihood"]))
            self.assertAlmostEqual(summary["mean_uniform_negative_log_likelihood"], math.log(math.comb(38, 5)))
            self.assertAlmostEqual(summary["mean_nll_improvement_over_uniform"],
                                   summary["mean_uniform_negative_log_likelihood"] - summary["mean_target_negative_log_likelihood"])
            self.assertGreaterEqual(summary["uniform_future_expected_at_least_4_count"], 0)
            self.assertLessEqual(summary["uniform_future_expected_at_least_4_count"], summary["samples"])
            self.assertEqual(trained["next_prediction"]["ranking_excel_file"], "next_ranking.xlsx")
            from openpyxl import load_workbook
            workbook = load_workbook(output / "next_ranking.xlsx", read_only=True, data_only=True)
            self.assertEqual(workbook.sheetnames, ["Ranking", "Opis"])
            self.assertEqual(workbook["Ranking"].max_row, 4)
            workbook.close()
            chosen = trained["selected_strategy"]["name"]
            self.assertEqual(trained["validation_mean_best_overlap_points"][chosen],
                             max(trained["validation_mean_best_overlap_points"].values()))
            final = joblib.load(output / "model.joblib")
            self.assertEqual(final["train_records"], 48)
            self.assertEqual(joblib.load(output / "evaluation_model.joblib")["train_records"], 38)
            args = argparse.Namespace(tickets=3, proposal_count=16, seed=42, next_date=None)
            direct, _ = rank_next(final["model"], final["featurizer"], final["draws"],
                                  final["schedule"], final["selected_strategy"], args)
            saved = pd.read_csv(output / "ranking3.csv")
            self.assertEqual(list(saved["rank"]), list(direct["rank"]))
            self.assertEqual(list(saved.combination), list(direct.combination))
            self.assertEqual(len(set(saved.combination)), 3)
            for combination in saved.combination:
                self.assertNotIn(tuple(map(int, combination.split(","))), set(draws.combination))
            backtest = pd.read_csv(output / "backtest.csv")
            self.assertEqual(len(backtest), 9)
            self.assertAlmostEqual(summary["uniform_future_expected_at_least_4_count"],
                                   backtest.uniform_future_coverage.sum())
            self.assertEqual(len(pd.read_csv(output / "ablations.csv")), 9 * 5)
            self.assertEqual(trained["test_baselines"]["uniform_coverage"]["samples"], 9)


if __name__ == "__main__":
    unittest.main()
