import itertools
from pathlib import Path
import tempfile
import unittest

from openpyxl import load_workbook
import pandas as pd

from capacity_model import FEATURES
from joint_export import save_joint_excel


class JointExportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "reports" / "test.xlsx"
        self.report = dict(date="2026-09-19", last_date="2026-09-12", tickets=10, proposal_count=40)
        options = list(itertools.islice(itertools.combinations(range(1, 46), 5), 40))
        self.tables = {}
        scores = []
        for method, start in (("uniform", 0), ("filtered6", 0), ("raw6", 10), ("compact", 20)):
            self.tables[method] = pd.DataFrame([
                dict(position=i+1, rank=start+i, maximum=45, date=self.report["date"],
                     combination=",".join(map(str, options[start+i]))) for i in reversed(range(10))])
            for period in ("validation1", "validation2", "test", "test45", "all"):
                for k in (1, 10):
                    scores.append(dict(period=period, policy=method, k=k, samples=20,
                                       hit3=k, hit4=2 + start // 10 if k == 10 else 0, hit5=0,
                                       expected3=float("nan") if k == 10 else 1.1, expected4=1.5))
        self.summary = pd.DataFrame(scores)
        self.modes = pd.DataFrame([dict(period=period, feature=feature,
                                       mode="off" if period != "validation1" else mode)
                                   for period in ("validation1", "validation2", "test", "next")
                                   for feature, mode in zip(FEATURES, ("static", "dynamic", "off", "off"))])

    def save(self):
        return save_joint_excel(self.tables, self.summary, self.modes, self.report, self.path)

    def test_summary_modes_and_complete_rankings(self):
        self.assertEqual(self.save(), self.path)
        book = load_workbook(self.path, data_only=True)
        self.addCleanup(book.close)
        self.assertEqual(book.sheetnames, ["Porównanie", "Wyniki", "Tryby cech", "Równe szanse",
                                          "Piątki z filtrem", "Piątki bez filtra", "Sieć 8 cech"])
        summary, details, modes = book.worksheets[:3]
        self.assertIn("2026-09-12", summary["A1"].value)
        self.assertEqual(summary.auto_filter.ref, "A3:I23")
        self.assertEqual([cell.value for cell in summary[6]],
                         ["Piątki bez filtra", "Cały test", 20, 10, 3, 0.15, 1.5, 1, 0])
        self.assertEqual(details.auto_filter.ref, "A3:L43")
        self.assertIsNone(details["G4"].value)
        self.assertEqual(details["G8"].value, 1.1)
        self.assertIn("identyczna", modes["A1"].value)
        self.assertEqual([c.value for c in modes[4][1:]], ["Wyłączona"] * 4)
        self.assertEqual([c.value for c in modes[6][1:3]], ["Stała waga", "Zmienna waga"])
        for method, sheet in zip(("uniform", "filtered6", "raw6", "compact"), book.worksheets[3:]):
            self.assertEqual(sheet.auto_filter.ref, "A1:I11")
            actual = list(sheet.iter_rows(min_row=2, values_only=True))
            self.assertEqual([r[0] for r in actual], list(range(1, 11)))
            expected = self.tables[method].sort_values("position")
            self.assertEqual([",".join(map(str, r[1:6])) for r in actual], expected.combination.tolist())
            self.assertEqual([r[6] for r in actual], expected["rank"].tolist())
            self.assertEqual(actual[0][7].date().isoformat(), self.report["date"])
            self.assertEqual(actual[0][8], 45)

    def test_different_draw_counts_are_rejected(self):
        self.summary.loc[0, "samples"] -= 1
        with self.assertRaises(ValueError):
            self.save()

    def test_missing_ticket_is_rejected(self):
        self.tables["filtered6"] = self.tables["filtered6"].iloc[:-1]
        with self.assertRaises(ValueError):
            self.save()


if __name__ == "__main__":
    unittest.main()
