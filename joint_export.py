"""Polish comparison of baseline, additive and whole-ticket rankings."""

from datetime import date
from math import isfinite
from pathlib import Path

from openpyxl import Workbook

from direction_export import _PERIODS, _band, _table
from gated_export import _HIGHLIGHT, _NAVY, _TEAL, _table as _list_table
from prefix_export import _BANDS, _results


_METHODS = {"uniform": "Równe szanse", "filtered6": "Piątki z filtrem",
            "raw6": "Piątki bez filtra", "compact": "Sieć 8 cech"}
_FEATURES = {"adjacent_pair": "Sąsiednia para", "spaced_triple": "Równoodległa trójka",
             "pair_history": "Historia par", "recent_numbers": "Ważona częstość liczb"}
_MODES = {"off": "Wyłączona", "static": "Stała waga", "dynamic": "Zmienna waga"}


def _comparison(sheet, summary, report):
    count = int(report["tickets"])
    _band(sheet, 1, 1, 9, f'Odtworzenie prognozy na {report["date"]} na podstawie danych do '
          f'{report["last_date"]}. Każda lista zawiera {count} piątek z {report["proposal_count"]} propozycji.')
    _band(sheet, 2, 1, 9, 'Lista główna „Równe szanse” jest zaznaczona na zielono. '
          '„Piątki z filtrem” to wariant eksperymentalny. Test 1–45 jest częścią całego testu.', _TEAL)
    if summary.duplicated(["period", "policy", "k"]).any():
        raise ValueError("Duplicate summary for period, policy and list length.")
    records = {(r.period, r.k, r.policy): r for r in summary.itertuples(index=False)}
    rows, detail = [], []
    for period in ("test", "test45", "validation1", "validation2", "all"):
        lengths = sorted(summary.loc[summary.period == period, "k"].unique(), reverse=True)
        for k in lengths:
            baseline = records[period, k, "uniform"]
            for key, name in _METHODS.items():
                r = records[period, k, key]
                if r.samples != baseline.samples:
                    raise ValueError("Each method must cover the same draws.")
                if k == count:
                    rows.append([name, _PERIODS[period], int(r.samples), int(r.hit3), int(r.hit4),
                                 r.hit4 / r.samples if r.samples else None, float(r.expected4),
                                 int(r.hit4 - baseline.hit4), int(r.hit5)])
                stats = [name, _PERIODS[period], int(k), int(r.samples)]
                for threshold in (3, 4, 5):
                    hits = int(getattr(r, f"hit{threshold}"))
                    stats.extend([hits, hits / r.samples if r.samples else None])
                    if threshold < 5:
                        expected = getattr(r, f"expected{threshold}")
                        stats.append(float(expected) if isfinite(expected) else None)
                detail.append(stats)
    _table(sheet, [24, 21, 14, 11, 11, 15, 18, 22, 11],
           ["Pełna lista", "Okres", "Losowania", "3+", "4+", "Odsetek 4+", "Oczekiwane 4+",
            "Różnica 4+ względem listy głównej", "5/5"], rows, "C4",
           {6: "0.00%", 7: "0.00", 8: "+0;-0;0"}, height=26)
    for i, row in enumerate(rows, 4):
        if row[0] == _METHODS["uniform"]:
            for cell in sheet[i]:
                cell.fill = _HIGHLIGHT
    _band(sheet, len(rows) + 4, 1, 9, "4+ liczy losowania z co najmniej jedną czwórką lub piątką. "
          "Wartość oczekiwana dla danej listy zakłada jednakowe szanse wszystkich wyników.")
    _band(sheet, len(rows) + 5, 1, 9, "Modele piątek oceniają całe zestawy. Wcześniejsza sieć z 8 cechami "
          "sumuje oceny liczb. Przewaga historyczna wymaga sprawdzenia na nowych danych.", _TEAL)
    return detail


def _modes(sheet, modes, report):
    _band(sheet, 1, 1, 5, "Jeśli filtr wyłączy wszystkie cztery cechy, lista „Piątki z filtrem” "
          "jest identyczna z listą „Równe szanse”.")
    _band(sheet, 2, 1, 5, "Filtr wybiera tryb każdej cechy na wcześniejszych danych. "
          "Zmienna waga zależy od kontekstu przed losowaniem i może zmieniać znak.", _TEAL)
    selected = modes.pivot(index="period", columns="feature", values="mode")
    rows = []
    for period in ("next", "test", "validation1", "validation2"):
        if period in selected.index:
            label = f'Lista na {report["date"]}' if period == "next" else _PERIODS[period]
            rows.append([label, *(_MODES[selected.at[period, f]] for f in _FEATURES)])
    _table(sheet, [28, 22, 25, 22, 26], ["Okres", *_FEATURES.values()], rows, "B4", {})


def _ranking(sheet, table, color):
    rows = ([int(r.position), *map(int, r.combination.split(",")), int(r.rank),
             date.fromisoformat(r.date), int(r.maximum)]
            for r in table.sort_values("position").itertuples(index=False))
    _list_table(sheet, ["Miejsce", *[f"Liczba {i}" for i in range(1, 6)],
                        "Indeks piątki od 0", "Data losowania", "Zakres"],
                [13, 12, 12, 12, 12, 12, 19, 20, 13], rows,
                {8: "yyyy-mm-dd", 9: '"1–"0'}, color)
    for i in range(1, min(len(table), 100) + 1):
        fill = next(shade for end, shade in _BANDS if i <= end)
        for cell in sheet[i + 1]:
            cell.fill = fill


def save_joint_excel(tables, summary, modes, report, path):
    """Save four complete ranked lists and their chronological comparison."""
    book = Workbook()
    book.active.title = "Porównanie"
    detail = _comparison(book.active, summary, report)
    _results(book.create_sheet("Wyniki"), detail)
    _modes(book.create_sheet("Tryby cech"), modes, report)
    for key, name in _METHODS.items():
        table = tables[key]
        if len(table) != report["tickets"]:
            raise ValueError(f"Incomplete ranking for {key}.")
        _ranking(book.create_sheet(name), table, _NAVY if key == "uniform" else _TEAL)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path
