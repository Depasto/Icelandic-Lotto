import tempfile
import unittest
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from shared_export import save_excel


class SharedExportTests(unittest.TestCase):
    def test_selected_policy_first_and_comparison_preserved(self):
        labels = {"network": "Sieć", "uniform": "Równe szanse"}
        tables = {}
        portfolios = {}
        for i, method in enumerate(labels):
            tables[method] = pd.DataFrame({
                "position": [2, 1], "rank": [7 + i, 3 + i],
                "combination": [f"1,2,3,4,{12 + i}", f"1,2,3,4,{8 + i}"],
                "marginal_new_outcomes": [144, 201],
                "marginal_probability": [0.002, 0.003 + i * 0.001],
                "date": ["2026-09-19"] * 2, "maximum": [45] * 2,
            })
            portfolios[method] = {"samples": 50, "at_least_3_count": 40, "at_least_4_count": 10 + i,
                                  "exact5_count": i, "uniform_expected_4": 9.5 + i}

        for first, second in [("uniform", "network"), ("network", "uniform")]:
            with self.subTest(first=first), tempfile.TemporaryDirectory() as directory:
                report = {"selected": {"policy": first, "challenger_iteration": 8,
                                       "deployed_iteration": 8 if first == "network" else 0},
                          "records": 1809, "last_date": "2026-09-12", "portfolios": portfolios,
                          "next_prediction": {"date": "2026-09-19", "maximum": 45,
                                              "ticket_count": 2, "proposal_count": 10}}
                path = Path(directory) / "results" / "example.xlsx"
                save_excel(tables, report, path)
                workbook = load_workbook(path, data_only=True)
                self.assertEqual(workbook.sheetnames, ["Ranking", labels[second], "Opis"])
                for sheet, policy in zip(workbook.worksheets[:2], [first, second]):
                    self.assertEqual(sheet.freeze_panes, "B2")
                    self.assertEqual(sheet.auto_filter.ref, "A1:L3")
                    cumulative = 0.0
                    for row, original in zip(sheet.iter_rows(min_row=2, values_only=True),
                                             tables[policy].sort_values("position").itertuples()):
                        self.assertEqual(row[0], original.position)
                        self.assertEqual(row[1:6], tuple(map(int, original.combination.split(","))))
                        self.assertEqual(row[6:8], (original.rank, original.marginal_new_outcomes))
                        self.assertAlmostEqual(row[8], original.marginal_probability)
                        cumulative += original.marginal_probability
                        self.assertAlmostEqual(row[9], cumulative)
                        self.assertEqual(row[10].date().isoformat(), original.date)
                        self.assertEqual(row[11], 45)
                info = list(workbook["Opis"].values)
                self.assertEqual(info[0][1], labels[first])
                for policy in [first, second]:
                    result = next(row for row in info if row[0] == labels[policy] and row[1] == 50)
                    self.assertEqual(result[3], portfolios[policy]["at_least_4_count"])
                    self.assertAlmostEqual(result[5], portfolios[policy]["uniform_expected_4"])
                workbook.close()


if __name__ == "__main__":
    unittest.main()
