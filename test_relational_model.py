"""Tiny end-to-end checks for the relational architecture and shared pipeline."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

from hybrid_model import rank_next
from relational_model import main, parser, previous_hybrid_comparison
from test_hybrid_model import synthetic_draws


class RelationalPipelineTests(unittest.TestCase):
    def test_default_artifacts_are_separate(self):
        arguments = parser().parse_args([])
        self.assertEqual(arguments.output, Path("artifacts/set_relational"))
        self.assertFalse(arguments.train)
        self.assertEqual(arguments.number_dim, 8)
        self.assertEqual(arguments.key_dim, 8)
        self.assertEqual(arguments.test_start_date, "2019-09-21")
        self.assertEqual(arguments.test_end_date, "2026-09-05")

    def test_previous_comparison_checks_window_data_and_budget(self):
        manifest = {"split": {"test_first_date": "2020-01-01", "test_last_date": "2020-02-01", "test_records": 5},
                    "data_sha256": "full-new", "test_data_sha256": "same-test",
                    "proposal_generation": {"ticket_count": 1000}}
        old = {"status": "trained", "split": manifest["split"], "data_sha256": "full-old",
               "test_data_sha256": "same-test", "test": {"ticket_count": 1000, "at_least_4_count": 1}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old-report.json"
            path.write_text(json.dumps(old))
            snapshot = path.read_bytes()
            comparison = previous_hybrid_comparison(manifest, path)
            self.assertTrue(comparison["same_test_data_sha256"])
            self.assertFalse(comparison["same_full_history_data_sha256"])
            self.assertEqual(path.read_bytes(), snapshot)
            mismatched = {**manifest, "test_data_sha256": "different-test"}
            self.assertIsNone(previous_hybrid_comparison(mismatched, path))
            mismatched = {**manifest, "proposal_generation": {"ticket_count": 500}}
            self.assertIsNone(previous_hybrid_comparison(mismatched, path))

    def test_tiny_end_to_end_uses_relational_factory_and_serializes_features(self):
        from relational_data import RelationalFeaturizer
        from relational_network import RelationalSetNetwork

        draws = synthetic_draws()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, output = root / "data", root / "relational"
            data.mkdir()
            pd.DataFrame({"date": draws.date,
                          "numbers": [",".join(map(str, combination)) for combination in draws.combination]}).to_excel(data / "tiny.xlsx", index=False)
            arguments = ["--data", str(data), "--output", str(output), "--warmup", "4",
                         "--tickets", "3", "--proposal-count", "16", "--max-iter", "2",
                         "--max-seconds", "0.2", "--threads", "1", "--latent", "4", "--hidden", "6",
                         "--number-dim", "2", "--key-dim", "2",
                         "--test-start-date", str(draws.date.iloc[38].date()),
                         "--test-end-date", str(draws.date.iloc[46].date()), "--max-total-seconds", "20"]
            with contextlib.redirect_stdout(io.StringIO()):
                prepared = main(arguments)
            self.assertEqual(prepared["status"], "not_trained")
            self.assertEqual(prepared["model_metadata"]["record_features"], 101)
            self.assertFalse((output / "model.joblib").exists())
            with contextlib.redirect_stdout(io.StringIO()):
                trained = main(arguments + ["--train"])
            self.assertEqual(trained["test"]["samples"], 9)
            self.assertEqual(trained["training"]["optimizer_fits"], 4)
            self.assertEqual(trained["split"]["records_after_test"], 1)
            self.assertEqual(len(trained["test_ablation_strategies"]), 4)
            self.assertIn("uniform_coverage", trained["test_baselines"])
            chosen = trained["selected_strategy"]["name"]
            self.assertEqual(trained["validation_mean_best_overlap_points"][chosen],
                             max(trained["validation_mean_best_overlap_points"].values()))
            final = joblib.load(output / "model.joblib")
            evaluation = joblib.load(output / "evaluation_model.joblib")
            self.assertIsInstance(final["model"], RelationalSetNetwork)
            self.assertIsInstance(final["featurizer"], RelationalFeaturizer)
            self.assertEqual(final["featurizer"].transform(draws).shape, (48, 101))
            self.assertEqual(final["model_metadata"]["name"], "RelationalSetNetwork")
            self.assertEqual(final["train_records"], 48)
            self.assertEqual(evaluation["train_records"], 38)
            self.assertEqual(trained["model_metadata"]["parameters"]["number_dim"], 2)
            self.assertTrue(np.isfinite(trained["test"]["mean_target_negative_log_likelihood"]))
            direct, _ = rank_next(final["model"], final["featurizer"], final["draws"],
                                  final["schedule"], final["selected_strategy"],
                                  argparse.Namespace(tickets=3, proposal_count=16, seed=42, next_date=None))
            saved = pd.read_csv(output / "ranking3.csv")
            self.assertEqual(list(saved["rank"]), list(direct["rank"]))
            self.assertEqual(len(set(saved.combination)), 3)
            for combination in saved.combination:
                self.assertNotIn(tuple(map(int, combination.split(","))), set(draws.combination))
            self.assertTrue((output / "next_ranking.xlsx").is_file())
            self.assertEqual(len(pd.read_csv(output / "backtest.csv")), 9)
            self.assertEqual(len(pd.read_csv(output / "ablations.csv")), 45)


if __name__ == "__main__":
    unittest.main()
