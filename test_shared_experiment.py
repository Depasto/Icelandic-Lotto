import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from shared_experiment import main, next_rankings
from synthetic_history import synthetic_draws


class SharedExperimentTests(unittest.TestCase):
    def test_both_policies_scored_and_saved_ranking_recreated(self):
        frame = synthetic_draws(70, True)
        frame["date"] = pd.date_range("2025-06-07", periods=len(frame), freq="7D")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            out = path / "results"
            pd.DataFrame({"date": frame.date, "numbers": [",".join(map(str, row))
                         for row in frame.combination]}).to_excel(path / "draws.xlsx", index=False)
            args = ["--train", "--data", folder, "--output", str(out), "--threads", "1",
                    "--warmup", "5", "--tickets", "7", "--proposal-count", "36",
                    "--test-start-date", str(frame.date.iloc[60].date()),
                    "--test-end-date", str(frame.date.iloc[68].date())]
            with contextlib.redirect_stdout(io.StringIO()):
                report = main(args)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["development_records"], 60)
            self.assertEqual(report["test"]["draws"], 9)
            self.assertEqual(report["final_optimizer"]["training_samples"], 65)
            self.assertEqual(len(pd.read_csv(out / "comparison.csv")), 18)
            self.assertEqual(len(pd.read_csv(out / "backtest.csv")), 9)
            for name, stats in report["portfolios"].items():
                self.assertEqual(stats["samples"], 9)
                expected = report["challenger_test"]["nll" if name == "network" else "uniform_nll"]
                self.assertAlmostEqual(stats["mean_negative_log_likelihood"], expected)
            saved = joblib.load(out / "model.joblib")
            tables, numbers, prediction = next_rankings(saved, report["forecast_date"])
            self.assertAlmostEqual(numbers.network_inclusion_probability.sum(), 5)
            self.assertEqual(prediction["date"], str((frame.date.iloc[-1] + pd.Timedelta(7, "D")).date()))
            table = tables[report["selected"]["policy"]]
            pd.testing.assert_frame_equal(table, pd.read_csv(out / "ranking7.csv"))
            tickets = [tuple(map(int, row.split(","))) for row in table.combination]
            self.assertEqual(len(set(tickets)), 7)
            self.assertTrue(set(tickets).isdisjoint(frame.combination))
            book = load_workbook(out / "next_ranking.xlsx", read_only=True)
            rows = list(book["Ranking"].iter_rows(min_row=2, values_only=True))
            book.close()
            np.testing.assert_array_equal([row[1:6] for row in rows], tickets)


if __name__ == "__main__":
    unittest.main()
