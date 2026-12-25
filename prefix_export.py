"""Compare how reordering the same tickets affects short lists and full lists."""

from datetime import date
from math import isfinite
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from direction_export import _PERIODS, _band, _table
from gated_export import _CENTER, _NAVY, _TEAL, _header, _layout


_LISTS = {"uniform": "Równe szanse", "compact": "Sieć"}
_METHODS = {key + suffix: f"{name} · {order}" for key, name in _LISTS.items()
            for suffix, order in (("", "pierwotna kolejność"), ("_new", "nowa kolejność"))}
_BANDS = [(10, PatternFill("solid", fgColor="BEEADA")),
          (50, PatternFill("solid", fgColor="DAEAF8")),
          (100, PatternFill("solid", fgColor="FFF1CF"))]


def _comparisons(sheet, summary, report):
    _band(sheet, 1, 1, 13, f'Wybór główny — {_METHODS[report["selected"]]}. '
          f'Wybór dla sieci — {_METHODS[report["compact_selected"]]}. '
          f'Prognoza na {report["date"]} korzysta z historii do {report["last_date"]}.')
    _band(sheet, 2, 1, 13, f'Porównujemy pierwsze k pozycji przed zmianą kolejności i po niej. '
          f'Każda lista zachowuje te same {report["tickets"]} zestawów. '
          'Dodatnia zmiana oznacza więcej losowań z trafieniem.', _TEAL)
    if summary.duplicated(["period", "policy", "k"]).any():
        raise ValueError("Each policy needs one result per period and list length.")
    records = {(r.period, r.k, r.policy): r for r in summary.itertuples(index=False)}
    differences, detail = [], []
    for period in ("test", "test45", "validation1", "validation2", "all"):
        for k in sorted(summary.loc[summary.period == period, "k"].unique()):
            for policy, name in _LISTS.items():
                old, new = (records[period, k, key] for key in (policy, policy + "_new"))
                if old.samples != new.samples:
                    raise ValueError("Both orders must be evaluated on the same number of draws.")
                row = [name, _PERIODS[period], int(k), int(old.samples)]
                for field in ("hit3", "hit4", "hit5"):
                    before, after = int(getattr(old, field)), int(getattr(new, field))
                    row.extend([before, after, after - before])
                differences.append(row)
                for r in (old, new):
                    stats = [_METHODS[r.policy], _PERIODS[period], int(k), int(r.samples)]
                    for threshold in (3, 4, 5):
                        hits = int(getattr(r, f"hit{threshold}"))
                        stats.extend([hits, hits / r.samples if r.samples else None])
                        if threshold != 5:
                            expected = getattr(r, f"expected{threshold}")
                            stats.append(float(expected) if isfinite(expected) else None)
                    detail.append(stats)
    metrics = [f"{threshold} {stage}" for threshold in ("3+", "4+", "5/5")
               for stage in ("przed", "po", "zmiana")]
    _table(sheet, [20, 22, 12, 14] + [12] * 9,
           ["Lista", "Okres", "Pierwsze k", "Losowania", *metrics], differences, "D4",
           {7: "+0;-0;0", 10: "+0;-0;0", 13: "+0;-0;0"}, height=24)
    for number, row in enumerate(differences, 4):
        for column in (7, 10, 13):
            change = row[column - 1]
            if change:
                sheet.cell(number, column).font = Font(bold=True, color=_TEAL if change > 0 else "A13826")
    _band(sheet, len(differences) + 4, 1, 13, "Arkusze „Równe szanse” i „Sieć” pokazują nową kolejność. "
          "Aby przywrócić pierwotną, posortuj całą listę rosnąco według kolumny „Poprzednie miejsce”.")
    _band(sheet, len(differences) + 5, 1, 13, "Kolory wyróżniają miejsca 1–10, 11–50 i 51–100. "
          "Wyniki historyczne mają charakter eksploracyjny i wymagają sprawdzenia na kolejnych losowaniach.", _TEAL)
    return detail


def _results(sheet, rows):
    _band(sheet, 1, 1, 12, "Dla każdego progu liczymy losowania, w których choć jeden z pierwszych k zestawów "
          "osiągnął ten próg. Pełne trafienie wliczamy też do 3+ i 4+. Test 1–45 jest częścią całego testu.")
    _band(sheet, 2, 1, 12, "Oczekiwane liczby trafień zakładają równe szanse wszystkich możliwych wyników "
          "dla danej listy. Puste pole oznacza brak obliczenia.", _TEAL)
    _table(sheet, [39, 21, 12, 14, 10, 14, 16, 10, 14, 16, 10, 14],
           ["Wariant", "Okres", "Pierwsze k", "Losowania", "3+", "Odsetek 3+", "Oczekiwane 3+",
            "4+", "Odsetek 4+", "Oczekiwane 4+", "5/5", "Odsetek 5/5"], rows, "D4",
           {6: "0.00%", 7: "0.000", 9: "0.00%", 10: "0.000", 12: "0.00%"}, height=30)


def _ranking(sheet, table):
    _layout(sheet, [13, 19, 12, 12, 12, 12, 12, 20, 18, 12], _TEAL)
    sheet.freeze_panes = "C2"
    sheet.print_title_rows = "1:1"
    _header(sheet, ["Miejsce", "Poprzednie miejsce", *[f"Liczba {i}" for i in range(1, 6)],
                    "Indeks kombinacji", "Data losowania", "Zakres"], _TEAL)
    for number, r in enumerate(table.sort_values("position").itertuples(index=False), 2):
        sheet.append([int(r.position), int(r.old_position), *map(int, r.combination.split(",")),
                      int(r.rank), date.fromisoformat(r.date), int(r.maximum)])
        shade = next((fill for end, fill in _BANDS if r.position <= end), None)
        for cell in next(sheet.iter_rows(min_row=number, max_row=number, max_col=10)):
            cell.alignment = _CENTER
            if shade is not None:
                cell.fill = shade
        sheet.cell(number, 9).number_format = "yyyy-mm-dd"
        sheet.cell(number, 10).number_format = '"1–"0'
    sheet.auto_filter.ref = sheet.dimensions


def save_prefix_excel(tables, report, summary, path):
    """Write paired history results and the two reversible reordered lists."""
    workbook = Workbook()
    workbook.active.title = "Porównanie"
    detail = _comparisons(workbook.active, summary, report)
    _results(workbook.create_sheet("Wyniki"), detail)
    for policy, title in _LISTS.items():
        _ranking(workbook.create_sheet(title), tables[policy + "_new"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path
