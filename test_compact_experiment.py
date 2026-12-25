import argparse
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from compact_experiment import (COMPACT, METHODS, channels, choose, main, matrix,
                                next_rankings, run_window)
from gated_model import build_context, fit_gated
from model import rank_combination
from synthetic_history import synthetic_draws


class CompactTests(unittest.TestCase):
    def test_feature_reduction_includes_gate_context_and_named_neutral_value(self):
        data = synthetic_draws(60, False)
        inputs, _ = channels(data)
        self.assertEqual(len(COMPACT), 8)
        pools = data.maximum.to_numpy()
        targets = np.asarray(list(data.combination))
        for key in ("compact", "calibrated"):
            names = METHODS[key]
            x = matrix(inputs, names, slice(None))
            model = fit_gated(x, pools, targets, feature_names=names, fixed_steps=1, warmup=4)
            self.assertEqual(model.weights.shape, (len(names), 6))
            self.assertEqual(model.reference[names.index("newly_eligible")], 0.)
            self.assertEqual(model.network.feature_count_, len(names))
            self.assertEqual(model.details["context"], ("bias", "previous_direction", "pool",
                                                       "mean_exposure", "conflict_share", "agreement_share"))
            effects = np.zeros((len(data), len(names), 45))
            context, _ = build_context(x, pools, effects, names)
            np.testing.assert_array_equal(context[:, 0, 1], inputs["previous_direction"][:, 0])
        with self.assertRaises(ValueError):
            fit_gated(x, pools, targets, feature_names=COMPACT, warmup=4)

    def test_selection_rejects_test_data_ties_and_worse_log_score(self):
        validation = pd.DataFrame([
            dict(policy=key, period=period, samples=20, hit4=hits, gain_vs_uniform=gain)
            for period in ("validation1", "validation2")
            for key, hits, gain in [("uniform", 3, 0), ("empty", 2, -.01), ("raw", 4, .01),
                                    ("compact", 5, .02), ("calibrated", 6, .03)]])
        self.assertEqual(choose(validation), "calibrated")
        validation.loc[validation.policy.eq("calibrated") & validation.period.eq("validation2"), "hit4"] = 5
        self.assertEqual(choose(validation), "compact")
        validation.loc[validation.policy.eq("compact"), "gain_vs_uniform"] = -.01
        self.assertEqual(choose(validation), "uniform")
        with self.assertRaises(ValueError):
            choose(pd.concat([validation, validation.assign(period="test")]))

    def test_altered_answers_cannot_affect_first_portfolios_or_forecast(self):
        data = synthetic_draws(55, False)
        changed = data.copy()
        for i in range(52, 55):
            changed.at[i, "combination"] = (1, 2, 3, 4, 5)
        def replay(draws):
            draws["rank"] = [rank_combination(row.combination, row.maximum) for row in draws.itertuples()]
            args = argparse.Namespace(warmup=4, tickets=10, proposal_count=36, seed=42)
            f, intervals = run_window("test", draws, 52, args, None)
            return (f[f["index"] == 52][["policy", "rank_one_combination_index", "covered_outcomes",
                                         "covered_probability"]],
                    intervals[intervals["index"] == 52].drop(columns=["actual_rank", "inside"]))
        for first, second in zip(replay(data), replay(changed)):
            pd.testing.assert_frame_equal(first, second)

    def test_reconstruct_saved_model_and_list(self):
        draws = synthetic_draws(60, True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "report"
            dates = pd.date_range("2025-06-07", periods=60, freq="7D")
            pd.DataFrame({"date": dates, "numbers": [",".join(map(str, c))
                         for c in draws.combination]}).to_excel(root / "draws.xlsx", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                report = main(["--data", folder, "--output", str(out), "--warmup", "5", "--workers", "1",
                               "--test-start-date", str(dates[52].date()), "--test-end-date", str(dates[57].date()),
                               "--tickets", "7", "--proposal-count", "36"])
            self.assertEqual(report["status"], "complete")
            bundle = joblib.load(out / "model.joblib")
            tables, _, prediction, interval, _ = next_rankings(bundle, report["date"])
            self.assertEqual(prediction, report["next_prediction"])
            self.assertEqual(interval, report["next_interval"])
            self.assertEqual(report["selected"], bundle["selected"])
            pd.testing.assert_frame_equal(tables[report["selected"]], pd.read_csv(out / "ranking7.csv"))
            workbook = load_workbook(out / "ranking.xlsx", read_only=True)
            self.assertEqual(workbook["Ranking"].max_row, 8)
            workbook.close()
            with self.assertRaises(ValueError):
                next_rankings(bundle, report["last_date"])


if __name__ == "__main__":
    unittest.main()
