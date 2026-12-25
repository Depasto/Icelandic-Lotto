"""Polish workbook for compact-model rankings and rank-interval calibration."""

from datetime import date
from pathlib import Path

from openpyxl import Workbook

from direction_export import _GAIN, _PERIODS, _band, _table
from gated_export import _CENTER, _HIGHLIGHT, _NAVY, _TEAL, _header, _ranking


_METHODS = {"compact": "8 cech", "calibrated": "8 + nowy przedział",
            "empty": "8 + cecha zerowa", "raw": "8 + stary przedział",
            "previous": "11 + stary przedział", "uniform": "Równe szanse"}
_INTERVALS = {"raw": "Stary przedział", "calibrated": "Nowy przedział"}
_PERCENT = "0.0000%"


def _comparison(sheet, report, summary):
    selected = report["selected"]
    _band(sheet, 1, 1, 10, f'Arkusz „Ranking” przedstawia wariant „{_METHODS[selected]}” na {report["date"]}. '
          f'Historia sięga {report["last_date"]}. Każda metoda wybiera {report["tickets"]} zestawów '
          f'z {report["proposal_count"]} propozycji.')
    _band(sheet, 2, 1, 10, "Analiza ma charakter eksploracyjny. Okresy historyczne były już analizowane. "
          "Test 1–45 jest częścią całego testu. Każdy próg liczy losowania z przynajmniej jednym trafieniem.", _TEAL)
    rows = []
    for r in summary.itertuples(index=False):
        rows.append([_METHODS[r.policy], _PERIODS[r.period], int(r.samples), int(r.hit3), int(r.hit4),
                     r.hit4 / r.samples if r.samples else None, int(r.hit5), int(r.direction_correct),
                     r.direction_correct / r.samples if r.samples else None, 1000 * r.gain_vs_uniform])
    _table(sheet, [29, 21, 14, 11, 11, 14, 11, 18, 17, 24],
           ["Wariant", "Okres", "Losowania", "3+", "4+", "Odsetek 4+", "5/5", "Trafny kierunek indeksu",
            "Trafność kierunku", "Zmiana log P względem równych szans × 1000"],
           rows, "C4", {6: "0.00%", 9: "0.00%", 10: _GAIN})
    for i, row in enumerate(rows, 4):
        if row[0] == _METHODS[selected]:
            for cell in sheet[i]:
                cell.fill = _HIGHLIGHT
    _band(sheet, len(rows) + 4, 1, 10, "Zielone wiersze odpowiadają wybranej metodzie. Dodatnia zmiana "
          "średniego logarytmu prawdopodobieństwa rzeczywistego wyniku oznacza poprawę względem równych szans.")


def _interval_scores(sheet, report, intervals):
    _band(sheet, 1, 1, 8, "Trafienie oznacza, że indeks rzeczywistej piątki mieścił się w wyznaczonym przedziale. "
          "Porównaj odsetek trafień ze średnią prognozą i z szansą przy równych prawdopodobieństwach.")
    _band(sheet, 2, 1, 8, "Błąd Briera mierzy średni kwadrat różnicy między prognozowaną szansą "
          "a faktycznym trafieniem (1) lub brakiem trafienia (0). Niższy wynik jest lepszy.", _TEAL)
    rows = [[_INTERVALS[r.method], _PERIODS[r.period], int(r.samples), int(r.hits), float(r.coverage),
             float(r.predicted_mass), float(r.uniform_mass), float(r.brier)]
            for r in intervals.itertuples(index=False)]
    _table(sheet, [23, 21, 16, 16, 18, 20, 19, 17],
           ["Metoda", "Okres", "Losowania", "Trafienia", "Odsetek trafień", "Średnia prognoza",
            "Przy równych szansach", "Błąd Briera"], rows, "C4",
           {5: _PERCENT, 6: _PERCENT, 7: _PERCENT, 8: "0.000000"})
    # Keep the forecast outside the filtered historical table.
    _band(sheet, len(rows) + 5, 1, 8, "Nowy przedział dla kolejnego losowania po końcu historii "
          "oraz wagi trzech składowych prognozy")
    _header(sheet, ["Data prognozy", "Dolny indeks", "Górny indeks", "Prognoza", "Przy równych szansach",
                    "Waga równych szans", "Waga historii", "Waga kontekstu"], _TEAL, height=48)
    forecast = report["next_interval"]
    sheet.append([date.fromisoformat(report["date"]), int(forecast["lower_rank"]), int(forecast["upper_rank"]),
                  *[float(forecast[k]) for k in ("predicted_mass", "uniform_mass", "w_uniform", "w_global", "w_context")]])
    sheet.row_dimensions[sheet.max_row].height = 29
    for cell in sheet[sheet.max_row]:
        cell.alignment = _CENTER
        cell.fill = _HIGHLIGHT
        cell.number_format = "yyyy-mm-dd" if cell.column == 1 else ("0" if cell.column < 4 else _PERCENT)
    sheet.page_setup.fitToHeight = 1


def save_compact_excel(tables, report, summary, intervals, path):
    """Include the selected list and each distinct compact comparison policy once."""
    workbook = Workbook()
    workbook.active.title = "Porównanie"
    _comparison(workbook.active, report, summary)
    _interval_scores(workbook.create_sheet("Przedziały"), report, intervals)
    selected = report["selected"]
    for key in dict.fromkeys((selected, "calibrated", "compact")):
        title = "Ranking" if key == selected else _METHODS[key]
        _ranking(workbook.create_sheet(title), tables[key], _NAVY if key == selected else _TEAL)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path
