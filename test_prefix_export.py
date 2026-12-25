import itertools
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from openpyxl import load_workbook

from prefix_export import save_prefix_excel


class PrefixExportTests(unittest.TestCase):
    def setUp(self):
        self.report = {"date": "2026-09-19", "last_date": "2026-09-12", "tickets": 101,
                       "selected": "uniform", "compact_selected": "compact_new"}
        combinations = list(itertools.islice(itertools.combinations(range(1, 46), 5), 202))
        self.tables = {}
        self.summary = []
        for i, method in enumerate(("uniform", "compact")):
            for new in (False, True):
                key = method + "_new" if new else method
                rows = []
                for position in range(1, 102):
                    old = 102 - position if new else position
                    rank = old - 1 + 101 * i
                    rows.append(dict(position=position, old_position=old, rank=rank, maximum=45,
                                     combination=",".join(map(str, combinations[rank])), date=self.report["date"]))
                self.tables[key] = pd.DataFrame(rows[::-1])
                for k, hit in ((1, 0), (10, 4), (50, 7), (100, 8), (101, 10)):
                    for period in ("validation1", "validation2", "test", "test45", "all"):
                        self.summary.append(dict(policy=key, k=k, period=period, samples=20,
                                                 hit3=hit + 2, hit4=hit + int(new and k == 10), hit5=0,
                                                 expected3=hit + 1.22 if k < 101 else float("nan"),
                                                 expected4=hit - 0.1 if hit else 0.01))
        self.summary = pd.DataFrame(self.summary[::-1])

    def test_comparisons_rates_and_reversible_ticket_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reports" / "test.xlsx"
            self.assertEqual(save_prefix_excel(self.tables, self.report, self.summary, path), path)
            book = load_workbook(path, data_only=True)
            self.assertEqual(book.sheetnames, ["Porównanie", "Wyniki", "Równe szanse", "Sieć"])
            comparison, detail = book.worksheets[:2]
            self.assertIn("Równe szanse · pierwotna kolejność", comparison["A1"].value)
            self.assertIn("Sieć · nowa kolejność", comparison["A1"].value)
            self.assertEqual(comparison.auto_filter.ref, "A3:M53")
            self.assertEqual([c.value for c in comparison[6][2:]], [10, 20, 6, 6, 0, 4, 5, 1, 0, 0, 0])
            self.assertEqual(detail.auto_filter.ref, "A3:L103")
            self.assertEqual([c.value for c in detail[9][2:]], [10, 20, 6, 0.3, 5.22, 5, 0.25, 3.9, 0, 0])
            self.assertIsNone(detail["G20"].value)
            for policy, title in (("uniform", "Równe szanse"), ("compact", "Sieć")):
                sheet = book[title]
                self.assertEqual(sheet.auto_filter.ref, "A1:J102")
                rows = list(sheet.iter_rows(min_row=2, values_only=True))
                self.assertEqual([r[0] for r in rows], list(range(1, 102)))
                original = self.tables[policy].sort_values("position")
                restored = sorted(rows, key=lambda row: row[1])
                self.assertEqual([r[7] for r in restored], list(original["rank"]))
                self.assertEqual([",".join(map(str, r[2:7])) for r in restored], list(original.combination))
                self.assertEqual(restored[0][8].date().isoformat(), self.report["date"])
                colors = [sheet.cell(i + 1, 1).fill.fgColor.rgb for i in (1, 10, 11, 50, 51, 100, 101)]
                self.assertEqual(len(set(colors)), 4)
                self.assertEqual(colors[::2][:3], colors[1::2])
            book.close()

    def test_mismatched_comparison_is_rejected(self):
        self.summary.loc[0, "samples"] -= 1
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            save_prefix_excel(self.tables, self.report, self.summary, Path(directory) / "result.xlsx")
