import unittest

import numpy as np
import pandas as pd

from feature_inversion import LABELS
from gated_summary import gate_trace, next_gate_table, summarize_gates


class GateSummaryTests(unittest.TestCase):
    def setUp(self):
        self.draws = pd.DataFrame({
            "date": pd.date_range("2025-05-01", periods=10),
            "maximum": [42] * 6 + [45] * 4,
            "normalized_rank": [.7, .2, .5, .5, .6, .3, .7, .4, .9, .8],
        })
        self.indices = np.arange(2, 10)
        self.gates = np.zeros((8, len(LABELS)))
        self.gates[:, 0] = [-.101, -.1, 0, .1, .101, 1, 1.01, 5]
        self.norms = np.zeros_like(self.gates)
        self.norms[:, 0] = 1
        self.norms[-1, 0] = 1e-10

    def test_exact_gate_boundaries_and_inactive_norms(self):
        report = summarize_gates(self.draws, self.indices, self.gates, self.norms, "test")
        pooled = report[report.context == "all"]
        row = pooled.iloc[0]
        self.assertEqual((row.samples, row.active), (8, 7))
        self.assertAlmostEqual(row.mean_gate, self.gates[:-1, 0].mean())
        self.assertEqual((row.reversed_count, row.muted_count, row.attenuated_count,
                          row.amplified_count), (1, 3, 2, 1))
        self.assertTrue(pooled.iloc[1:].mean_gate.isna().all())
        np.testing.assert_array_equal(report.filter(regex="_count$").sum(axis=1), report.active)
        first = report[report.feature == row.feature]
        self.assertEqual(first[first.value == "45"].iloc[0].active, 3)
        self.assertEqual(first[first.value == "upper"].iloc[0].samples, 5)
        self.assertEqual(first[first.value == "equal"].iloc[0].muted_count, 1)

    def test_context_does_not_read_current_or_future_outcomes(self):
        changed = self.draws.copy()
        changed.loc[4:, "normalized_rank"] = np.nan
        changed.loc[5:, "maximum"] = 38
        args = (self.indices[:3], self.gates[:3], self.norms[:3], "validation1")
        for fn in (gate_trace, summarize_gates):
            pd.testing.assert_frame_equal(fn(self.draws, *args), fn(changed, *args))
        trace = gate_trace(changed, *args)
        self.assertEqual(trace.period.unique().tolist(), ["validation1"])
        self.assertEqual(trace.previous_direction.iloc[::len(LABELS)].tolist(), ["down", "up", "equal"])
        self.assertEqual(trace.iloc[-1].previous_index, .5)

    def test_trace_rows_and_next_gate_table_preserve_feature_order(self):
        trace = gate_trace(self.draws, self.indices, self.gates, self.norms, "validation2")
        for step, index in enumerate(self.indices):
            next_table = next_gate_table(self.gates[step], self.norms[step])
            self.assertEqual(next_table.feature.tolist(), list(LABELS))
            expected = trace.loc[trace["index"] == index, next_table.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(next_table, expected)
        self.assertFalse(next_table.active.any())

    def test_invalid_prior_and_mismatched_gate_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            gate_trace(self.draws, [1], self.gates[:1], self.norms[:1], "test")
        with self.assertRaises(ValueError):
            next_gate_table(self.gates, self.norms)
        with self.assertRaises(ValueError):
            summarize_gates(self.draws, self.indices, self.gates, -self.norms, "test")


if __name__ == "__main__":
    unittest.main()
