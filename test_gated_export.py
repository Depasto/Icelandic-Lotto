import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from gated_export import save_gated_excel


class GatedExportTests(unittest.TestCase):
    def setUp(self):
        self.tables = {}
        self.report = {"selected": {"policy": "uniform"}, "portfolios": {},
                       "next_prediction": {"date": "2026-09-19", "maximum": 45,
                                           "ticket_count": 2, "proposal_count": 10}}
        for i, key in enumerate(("gated", "network", "uniform", "static")):
            self.tables[key] = pd.DataFrame({
                "position": [2, 1], "rank": [70 + i, 20 + i],
                "combination": [f"1,3,7,9,{18 + i}", f"1,2,3,4,{10 + i}"],
                "marginal_new_outcomes": [196, 201], "marginal_probability": [0.002, 0.001],
                "date": "2026-09-19", "maximum": 45})
            stats = {"samples": 90, "at_least_3_count": 88, "at_least_4_count": i + 10,
                     "exact5_count": 1, "direction_correct": 60 + i}
            self.report["portfolios"][key] = dict(stats, by_pool={
                "45": dict(stats, samples=20, at_least_3_count=17, at_least_4_count=i + 1,
                           direction_correct=12 + i)})
        self.upcoming = pd.DataFrame([
            dict(feature=str(i), label=f"Cecha {i}", active=i != 0, gate=gate,
                 effect_norm=0.0 if i == 0 else 0.00001)
            for i, gate in enumerate((-0.9, -0.11, -0.1, 0.1, 0.6, 1, 1.1))])
        self.summary = pd.DataFrame([
            dict(feature="1", label="Cecha 1", period=period, context=context, value=value,
                 samples=9, active=n, mean_gate=0.1 if n else float("nan"),
                 reversed_count=1 if n else 0, muted_count=0, attenuated_count=2 if n else 0,
                 amplified_count=1 if n else 0)
            for period, context, value, n in [("validation1", "all", "all", 4),
                                               ("validation2", "previous_half", "lower", 0),
                                               ("test", "previous_direction", "up", 4),
                                               ("test", "pool", "45", 4)]])

    def test_selected_and_gated_rankings_match_sources(self):
        for i, policy in enumerate(self.tables):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as folder:
                self.report["selected"]["policy"] = policy
                path = Path(folder) / "reports" / "example.xlsx"
                save_gated_excel(self.tables, self.report, self.summary, self.upcoming, path)
                book = load_workbook(path, data_only=True)
                self.assertEqual("Ranking z bramkami" in book.sheetnames, policy != "gated")
                for sheet, offset in [("Ranking", i), ("Ranking z bramkami", 0)]:
                    if sheet not in book.sheetnames:
                        continue
                    ranking = book[sheet]
                    self.assertEqual(ranking.auto_filter.ref, "A1:L3")
                    self.assertEqual([c.value for c in ranking[2][:8]],
                                     [1, 1, 2, 3, 4, 10 + offset, 20 + offset, 201])
                    self.assertAlmostEqual(ranking["J3"].value, 0.003)
                    self.assertEqual(ranking["K2"].value.date().isoformat(), "2026-09-19")
                summary = book["Porównanie"]
                self.assertEqual(summary["B1"].value, summary.cell(4 + i, 1).value)
                for j in range(4):
                    self.assertEqual([c.value for c in summary[4 + j][1:]], [90, 88, 10 + j, 1, 60 + j])
                    self.assertEqual([c.value for c in summary[9 + j][1:]], [20, 17, 1 + j, 1, 12 + j])
                book.close()

    def test_gate_thresholds_and_inactive_periods(self):
        with tempfile.TemporaryDirectory() as folder:
            path = save_gated_excel(self.tables, self.report, self.summary, self.upcoming,
                                    Path(folder) / "test.xlsx")
            book = load_workbook(path, data_only=True)
            gates = book["Bramki na prognozę"]
            self.assertEqual([c.value for c in gates["E"][1:]],
                             ["Nieaktywna", "Odwrócenie", "Wyciszenie", "Wyciszenie",
                              "Osłabienie", "Bez zmiany", "Wzmocnienie"])
            self.assertEqual(gates["C2"].value, "Nie")
            self.assertAlmostEqual(gates["F3"].value, 0.00001)
            groups = book["Bramki w grupach"]
            self.assertEqual(groups.auto_filter.ref, "A1:J5")
            self.assertEqual([c.value for c in groups["B"][1:]],
                             ["Walidacja 1", "Walidacja 2", "Test", "Test"])
            self.assertEqual(groups["C4"].value, "Po wzroście indeksu")
            self.assertEqual(groups["C5"].value, "Zakres 1–45")
            self.assertIsNone(groups["F3"].value)
            self.assertEqual([c.value for c in groups[2][3:]], [9, 4, 0.1, 1, 0, 2, 1])
            book.close()
