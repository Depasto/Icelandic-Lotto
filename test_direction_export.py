import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from direction_export import save_direction_excel


class DirectionExportTests(unittest.TestCase):
    def setUp(self):
        periods = ("validation1", "validation2", "test", "test45")
        policies = ("uniform", "network", "gated", "off", "conditional", "switch", "mirror",
                    "no_movement", "sign_only", "augmented", "padded")
        self.summary = pd.DataFrame([
            dict(policy=key, period=period, samples=120 - j * 20, hit3=55, hit4=10 + i - j, hit5=1,
                 direction_correct=40, gain_vs_uniform=-0.0001 * i)
            for i, key in enumerate(policies) for j, period in enumerate(periods)])
        self.refit = pd.DataFrame([
            dict(period=period, feature="previous_direction", label="Kierunek zmiany indeksu",
                 samples=120 - j * 20, gated_full_vs_uniform=0.0001, gated_removed_vs_uniform=-0.0002,
                 gated_full_minus_removed=0.0003, gated_paired_se=0.00015, gated_positive_dates=15,
                 network_full_vs_uniform=-0.0005, network_removed_vs_uniform=0.0002,
                 network_full_minus_removed=-0.0007, network_paired_se=0.0004, network_positive_dates=20)
            for j, period in enumerate(periods[:-1])])

    def test_roundtrip_policy_counts_and_paired_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reports" / "test.xlsx"
            result = save_direction_excel(self.summary, self.refit, path)
            self.assertEqual(result, path)
            book = load_workbook(result, data_only=True)
            self.assertEqual(book.sheetnames, ["Trafienia 4+", "Wyniki metod", "11 cech"])
            overview, detail, refit = book.worksheets
            self.assertEqual(overview.auto_filter.ref, "A3:F14")
            self.assertIn("Test 1–45", overview["E3"].value)
            self.assertIn("60", overview["E3"].value)
            for i in range(11):
                self.assertEqual([cell.value for cell in overview[i + 4][1:5]], [10 + i - j for j in range(4)])
                self.assertEqual(overview.cell(i + 4, 1).value, detail.cell(4 + i * 4, 1).value)
            self.assertEqual(detail["B11"].value, "Test 1–45")
            self.assertAlmostEqual(detail["H11"].value, 40 / 60)
            self.assertAlmostEqual(detail["I11"].value, -0.1)
            self.assertEqual(refit.auto_filter.ref, "A3:M6")
            self.assertEqual(refit["D2"].value, "Sieć z bramkami")
            self.assertEqual(refit["I2"].value, "Sieć bez bramek")
            self.assertEqual([cell.value for cell in refit[6][3:]],
                             [0.1, -0.2, 0.3, 0.15, 15, -0.5, 0.2, -0.7, 0.4, 20])
            book.close()

    def test_comparison_rejects_mismatched_denominators(self):
        self.summary.loc[0, "samples"] -= 1
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            save_direction_excel(self.summary, self.refit, Path(folder) / "test.xlsx")
