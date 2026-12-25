import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from inversion_export import save_inversion_excel


class InversionExportTests(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame([
            dict(feature="index", label="Indeks", validation_active=20, validation_off=0.001,
                 fold1_off=-0.002, fold2_off=0.004, validation_flip=0.0007,
                 validation_flip_vs_off=-0.0003, test_off=-0.001, test_flip=0.003,
                 test_flip_vs_off=0.004, test_active=8),
            dict(feature="change", label="Zmiana", validation_active=0, validation_off=0.0,
                 fold1_off=0.0, fold2_off=0.0, validation_flip=0.0, validation_flip_vs_off=0.0,
                 test_off=0.005, test_flip=0.006, test_flip_vs_off=0.001, test_active=5)])
        self.report = {"worst_feature": "index", "eligible": False, "portfolios": {},
                       "tickets": 10, "proposal_count": 40}
        for i, method in enumerate(("network", "neutral", "inverted", "uniform")):
            stats = dict(samples=8, at_least_3_count=7, at_least_4_count=i, exact5_count=0,
                         direction_correct=5)
            self.report["portfolios"][method] = dict(**stats, by_pool={"45": dict(stats, samples=7)})

    def test_feature_order_scales_and_portfolios(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "test.xlsx"
            save_inversion_excel(self.features, self.report, path)
            book = load_workbook(path, data_only=True)
            self.assertEqual(book.sheetnames, ["Porównanie", "Wpływ cech"])
            summary, data = book.worksheets
            self.assertEqual(summary["B2"].value, "Indeks")
            self.assertIn("nie spełniła", summary["B3"].value)
            self.assertIn("„Nowość liczby” przyjmujemy wartość 0", summary["B16"].value)
            self.assertNotIn("Warunkowe odwrócenie", [cell.value for cell in summary["A"]])
            for i in range(4):
                self.assertEqual((summary.cell(5 + i, 2).value, summary.cell(5 + i, 4).value), (8, i))
                self.assertEqual((summary.cell(10 + i, 2).value, summary.cell(10 + i, 4).value), (7, i))
            self.assertEqual(data.auto_filter.ref, "A3:K5")
            self.assertEqual([cell.value for cell in data[4]],
                             ["Indeks", 20, 1, -2, 4, 0.7, -0.3, 8, -1, 3, 4])
            self.assertEqual(data["I5"].value, 5)
            book.close()

    def test_extra_pair_variants_use_the_entire_test(self):
        rows = self.report["portfolios"]
        rows["pair_neutral_lower"] = dict(rows["neutral"], at_least_4_count=5)
        rows["pair_inverted_lower"] = dict(rows["inverted"], at_least_4_count=6)
        with tempfile.TemporaryDirectory() as directory:
            path = save_inversion_excel(self.features, self.report, Path(directory) / "test.xlsx")
            book = load_workbook(path, data_only=True)
            summary = list(book["Porównanie"].values)
            self.assertIn("Po obejrzeniu przekrojów", summary[-6][1])
            self.assertEqual([x[0] for x in summary[-3:]],
                             ["Sieć bez zmian", "Warunkowe wyłączenie", "Warunkowe odwrócenie"])
            self.assertEqual([x[1] for x in summary[-3:]], [8, 8, 8])
            self.assertEqual([x[3] for x in summary[-3:]], [0, 5, 6])
            book.close()

    def test_paired_conditions_and_inactive_pairs(self):
        contexts = {}
        for part, active in (("validation", 0), ("test", 4)):
            gain = 0.0001 if active else float("nan")
            rate = 0.5 if active else float("nan")
            contexts[part] = {
                "contexts": pd.DataFrame([dict(
                    label="Indeks", context=context, value=value, samples=5, active=active,
                    helps=active // 2, hurts=active // 2, ties=0, help_rate=rate,
                    mean_gain=gain, mean_flip_vs_off=-gain)
                    for context, value in [("pool", "45"), ("previous_half", "lower"),
                                           ("previous_direction", "up")]]),
                "pairs": pd.DataFrame([dict(
                    label_a="Indeks", label_b="Zmiana", samples=5, active=active,
                    conflicts=active // 2, conflict_rate=rate, aligned=0,
                    a_helps_b_hurts=active // 2, b_helps_a_hurts=0, both_help=0,
                    neither_helps=0, conflict_ties=0, conflict_mean_gain_a=gain,
                    conflict_mean_gain_b=-gain)])}
            pair = contexts[part]["pairs"]
            contexts[part]["pair_contexts"] = pd.concat([
                pair.assign(context=context, value=value)
                for context, value in [("pool", "45"), ("previous_half", "lower"),
                                       ("previous_direction", "up")]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.xlsx"
            save_inversion_excel(self.features, self.report, path, contexts)
            book = load_workbook(path, data_only=True)
            effects, pairs = book["Kiedy pomagają"], book["Konflikty"]
            self.assertEqual(effects["B4"].value, "Po wzroście indeksu")
            self.assertEqual(effects["C4"].value, "Walidacja")
            self.assertEqual(effects["C5"].value, "Test")
            self.assertEqual(effects["F4"].value, 5)
            self.assertIsNone(effects["K4"].value)
            self.assertAlmostEqual(effects["K5"].value, 0.1)
            self.assertAlmostEqual(effects["L5"].value, -0.1)
            self.assertIsNone(pairs["G4"].value)
            self.assertEqual(pairs["G5"].value, 0.5)
            self.assertEqual(pairs["I5"].value, 2)
            self.assertAlmostEqual(pairs["O5"].value, -0.1)
            groups = book.worksheets[4]
            self.assertEqual(groups.title, "Konflikty w grupach")
            self.assertEqual(groups.auto_filter.ref, "A3:P9")
            self.assertEqual(groups.freeze_panes, "E4")
            for row in range(4, 10):
                group = [cell.value for cell in groups[row]]
                self.assertEqual(group[3], effects.cell(row, 2).value)
                self.assertEqual(group[:3] + group[4:], [cell.value for cell in pairs[4 + row % 2]])
            book.close()
