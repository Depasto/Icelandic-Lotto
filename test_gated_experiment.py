import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from gated_experiment import choose_policy, evaluate, main
from gated_ranking import next_rankings
from shared_data import build_features
from synthetic_history import synthetic_draws


class GatedExperimentTests(unittest.TestCase):
    def test_decision_requires_consistent_advantage_over_static_too(self):
        zero = np.zeros(10)
        fold = {"gated": zero + .05, "uniform": zero, "static": zero + .02, "network": zero + .01}
        self.assertEqual(choose_policy([fold, fold])["policy"], "gated")
        weaker = dict(fold, static=zero + .06)
        self.assertEqual(choose_policy([fold, weaker])["policy"], "uniform")
        noisy = dict(fold, gated=np.array([-5, 6] * 5))
        self.assertEqual(choose_policy([noisy, noisy])["policy"], "uniform")

    def test_changed_test_answers_cannot_affect_first_prediction_or_weights(self):
        draws = synthetic_draws(80, True)
        changed = draws.copy()
        for i in range(60, 80):
            changed.at[i, "combination"] = (1, 2, 3, 4, 5)
            changed.at[i, "normalized_rank"] = 0.
        config = [(30, 45), (45, 60)], 60, 80, dict(warmup=5, threads=1)
        before, model, scores, _, traces = evaluate(draws, *config)
        after, revised, new_scores, _, new_traces = evaluate(changed, *config)
        self.assertEqual(before["selected"], after["selected"])
        self.assertEqual(before["periods"]["validation2"], after["periods"]["validation2"])
        np.testing.assert_array_equal(model.weights, revised.weights)
        np.testing.assert_array_equal(model.static_weights, revised.static_weights)
        np.testing.assert_array_equal(model.reference, revised.reference)
        for mode in scores:
            np.testing.assert_array_equal(scores[mode][0], new_scores[mode][0])
        pd.testing.assert_frame_equal(traces[traces["index"] <= 60], new_traces[new_traces["index"] <= 60])
        self.assertNotEqual(before["periods"]["test"]["log_scores"],
                            after["periods"]["test"]["log_scores"])

    def test_small_experiment_reload_and_recreate_ranking(self):
        draws = synthetic_draws(65, False)
        draws.date = pd.date_range("2025-06-07", periods=65, freq="7D")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "report"
            pd.DataFrame({"date": draws.date, "numbers": [",".join(map(str, c))
                         for c in draws.combination]}).to_excel(root / "draws.xlsx", index=False)
            with contextlib.redirect_stdout(io.StringIO()):
                report = main(["--data", folder, "--output", str(out), "--warmup", "5", "--threads", "1",
                               "--test-start-date", str(draws.date.iloc[60].date()),
                               "--test-end-date", str(draws.date.iloc[63].date()), "--tickets", "7",
                               "--proposal-count", "36"])
            self.assertEqual(report["status"], "complete")
            self.assertEqual(sum(report["paired_4plus"]["static"].values()), 4)
            self.assertEqual(len(pd.read_csv(out / "comparison.csv")), 16)
            bundle = joblib.load(out / "model.joblib")
            self.assertEqual(bundle["model"].details["training_stop"], 65)
            evaluation = joblib.load(out / "evaluation_model.joblib")
            self.assertEqual(evaluation.details["training_stop"], 60)
            x, _ = build_features(bundle["draws"])
            _, gates, _ = evaluation.predict(x[60:64], np.full(4, 45))
            trace = pd.read_csv(out / "gate_trace.csv")
            np.testing.assert_allclose(trace[trace.period == "test"].gate, gates.ravel(), atol=1e-12)
            tables, numbers, prediction, gates, norms = next_rankings(bundle, report["next_prediction"]["date"])
            self.assertEqual(prediction, report["next_prediction"])
            np.testing.assert_allclose(pd.read_csv(out / "next_gates.csv").gate, gates, atol=1e-12)
            for name, table in tables.items():
                pd.testing.assert_frame_equal(table, pd.read_csv(out / f"{name}_ranking.csv"))
            workbook = load_workbook(out / "next_ranking.xlsx", read_only=True)
            self.assertIn("Bramki w grupach", workbook.sheetnames)
            self.assertEqual(workbook["Ranking"].max_row, 8)
            workbook.close()


if __name__ == "__main__":
    unittest.main()
