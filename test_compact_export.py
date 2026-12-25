import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from compact_export import save_compact_excel


class CompactExportTests(unittest.TestCase):
    def setUp(self):
        periods = ("validation1", "validation2", "test", "test45", "all")
        policies = ("compact", "calibrated", "empty", "raw", "previous", "uniform")
        self.report = {"selected": "uniform", "date": "2026-09-19", "last_date": "2026-09-12",
                       "tickets": 2, "proposal_count": 8, "next_interval": {
                           "lower_rank": 123, "upper_rank": 303, "predicted_mass": 0.32,
                           "uniform_mass": 0.30, "w_uniform": 0.8, "w_global": 0.15, "w_context": 0.05}}
        self.summary = pd.DataFrame([
            dict(policy=key, period=p, samples=100, hit3=99, hit4=10 + i, hit5=1,
                 direction_correct=72, gain_vs_uniform=-0.0003 * i)
            for i, key in enumerate(policies) for p in periods])
        self.intervals = pd.DataFrame([
            dict(method=name, period=p, samples=100, hits=30 + i, coverage=(30 + i) / 100,
                 predicted_mass=0.36, uniform_mass=0.30, brier=0.21 - i / 100)
            for p in periods for i, name in enumerate(("raw", "calibrated"))])
        self.tables = {
            key: pd.DataFrame({"position": [2, 1], "rank": [70 + i, 20 + i],
                               "combination": [f"1,3,7,9,{18 + i}", f"1,2,3,4,{10 + i}"],
                               "marginal_new_outcomes": [196, 201], "marginal_probability": [0.002, 0.001],
                               "date": self.report["date"], "maximum": 45})
            for i, key in enumerate(policies)}

    def _open(self, directory):
        path = Path(directory) / "nested" / "test.xlsx"
        result = save_compact_excel(self.tables, self.report, self.summary, self.intervals, path)
        self.assertEqual(result, path)
        return load_workbook(path, data_only=True)

    def test_selected_list_and_both_comparators_are_unique(self):
        for i, key in enumerate(self.tables):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                self.report["selected"] = key
                book = self._open(directory)
                self.assertEqual(book.sheetnames[:3], ["Porównanie", "Przedziały", "Ranking"])
                self.assertEqual(len(book.sheetnames), 2 + len({key, "compact", "calibrated"}))
                ranks = [sheet["G2"].value for sheet in book.worksheets[2:]]
                self.assertEqual(ranks[0], 20 + i)
                self.assertEqual(set(ranks), {20 + i, 20, 21})
                self.assertEqual(book["Ranking"]["F2"].value, 10 + i)
                self.assertAlmostEqual(book["Ranking"]["J3"].value, 0.003)
                book.close()

    def test_historical_stats_and_forecast_weights_are_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            book = self._open(directory)
            summary, intervals = book.worksheets[:2]
            self.assertEqual(summary.auto_filter.ref, "A3:J33")
            self.assertEqual([c.value for c in summary[12]],
                             ["8 + nowy przedział", "Test 1–45", 100, 99, 11, 0.11, 1, 72, 0.72, -0.3])
            self.assertEqual(intervals.auto_filter.ref, "A3:H13")
            self.assertEqual(intervals["A4"].value, "Stary przedział")
            self.assertEqual(intervals["A5"].value, "Nowy przedział")
            self.assertAlmostEqual(intervals["H4"].value, 0.21)
            self.assertAlmostEqual(intervals["H5"].value, 0.20)
            forecast = intervals[intervals.max_row]
            self.assertEqual(forecast[0].value.date().isoformat(), self.report["date"])
            self.assertEqual([c.value for c in forecast[1:]], [123, 303, 0.32, 0.30, 0.8, 0.15, 0.05])
            book.close()
