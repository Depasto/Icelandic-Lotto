"""Polish comparison of direction-dependent policies and per-feature refits."""

import json
from pathlib import Path

import pandas as pd

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


_PERIODS = {"validation1": "Walidacja 1", "validation2": "Walidacja 2",
            "test": "Cały test", "test45": "Test 1–45", "all": "Walidacje i test"}
_METHODS = {
    "uniform": ("Równe szanse", "Każdy możliwy wynik ma takie samo prawdopodobieństwo."),
    "network": ("Sieć bez bramek", "Podstawowa sieć ocenia liczby bez regulacji wpływu cech."),
    "gated": ("Sieć z bramkami", "Bramki regulują wpływ 11 cech na podstawie znanej historii."),
    "off": ("Ekspozycja zawsze wyłączona", "W sieci z bramkami ustawiamy ekspozycję na zero."),
    "conditional": ("Ekspozycja wyłączona po wzroście",
                    "Po spadku działa sieć z bramkami. Po wzroście wyłączamy ekspozycję."),
    "switch": ("Bramki po spadku", "Po spadku działa sieć z bramkami, po wzroście sieć podstawowa."),
    "mirror": ("Bramki po wzroście", "Po wzroście działa sieć z bramkami, po spadku sieć podstawowa."),
    "no_movement": ("Bez informacji o zmianie",
                    "Ponowne uczenie bez kierunku i wielkości ostatniej zmiany indeksu."),
    "sign_only": ("Tylko kierunek zmiany",
                  "Ponowne uczenie z kierunkiem ostatniej zmiany. Wielkość zmiany ustawiamy na zero."),
    "augmented": ("13 cech", "Dodajemy czas oczekiwania na liczbę i trend odchylenia od oczekiwanej częstości."),
    "padded": ("13 cech z dwiema zerowymi",
               "Wariant kontrolny ma taki sam rozmiar jak model z 13 cechami. Dwie dodatkowe cechy mają wartość zero."),
    "interval": ("11 cech i przedział indeksu",
                 "Dwunasta cecha ocenia związek liczby z przewidywanym zakresem indeksu."),
    "interval_control": ("12 cech z jedną zerową",
                         "Rozmiar i inicjalizacja jak w sieci z przedziałem. Dodatkowe wejście jest zawsze zerowe."),
    "interval_gate_off": ("Wyzerowana bramka przedziału",
                          "Te same wyuczone wagi i pozostałe bramki. Usuwamy tylko bezpośredni wpływ przedziału."),
}
_NAVY, _TEAL = "173956", "096B68"
_PALE = PatternFill("solid", fgColor="EDF4F7")
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_TEXT = Alignment(vertical="center", wrap_text=True, indent=1)
_GAIN = "+0.0000;-0.0000;0.0000"


def _band(sheet, row, start, end, text, color=_NAVY):
    sheet.merge_cells(start_row=row, start_column=start, end_row=row, end_column=end)
    cell = sheet.cell(row, start, text)
    cell.fill = PatternFill("solid", fgColor=color)
    cell.font = Font(bold=True, color="FFFFFF")
    cell.alignment = _CENTER
    sheet.row_dimensions[row].height = 32


def _table(sheet, widths, headers, rows, freeze, formats, height=32):
    sheet.sheet_view.showGridLines = False
    sheet.sheet_view.zoomScale = 80
    sheet.page_setup.orientation = "landscape"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1 if height > 32 else 0
    sheet.freeze_panes = freeze
    sheet.print_title_rows = "1:3"
    for i, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    sheet.append(headers)
    sheet.row_dimensions[3].height = 50
    for cell in sheet[3]:
        cell.font = Font(bold=True, color=_NAVY)
        cell.fill = PatternFill("solid", fgColor="D9F0EB")
        cell.alignment = _CENTER
    for number, row in enumerate(rows, 4):
        sheet.append(row)
        sheet.row_dimensions[number].height = height
        for i in range(1, len(headers) + 1):
            cell = sheet.cell(number, i)
            cell.alignment = _TEXT if isinstance(cell.value, str) else _CENTER
            if i in formats:
                cell.number_format = formats[i]
            if number % 2 == 0:
                cell.fill = _PALE
    sheet.auto_filter.ref = f"A3:{get_column_letter(len(headers))}{sheet.max_row}"


def _overview(sheet, summary):
    periods = [p for p in _PERIODS if p in summary.period.values]
    _band(sheet, 1, 1, len(periods) + 2, "Losowania z przynajmniej jednym trafieniem 4/5 lub 5/5 wśród 1000 zestawów "
          "wybranych z 4096 propozycji")
    _band(sheet, 2, 1, len(periods) + 2, "Reguły po wzroście i spadku porównują indeksy dwóch poprzednich losowań. "
          "Pomysły powstały po analizie historii. Wyniki wymagają sprawdzenia na nowych danych.", _TEAL)
    grouped = summary.set_index(["policy", "period"])
    if not grouped.index.is_unique:
        raise ValueError("Provide only one result per method and period.")
    headings = []
    for period in periods:
        counts = summary.loc[summary.period == period, "samples"].unique()
        if len(counts) != 1:
            raise ValueError(f"Inconsistent number of draws within {period}.")
        headings.append(f"{_PERIODS[period]}\nLosowania · {int(counts[0])}")
    rows = []
    for policy, (label, explanation) in _METHODS.items():
        if policy in summary.policy.values:
            hits = [int(grouped.at[(policy, p), "hit4"]) for p in periods]
            rows.append([label, *hits, explanation])
    _table(sheet, [35, *([19] * len(periods)), 58], ["Metoda", *headings, "Jak działa wariant"],
           rows, "B4", {}, height=50)


def _details(sheet, summary):
    _band(sheet, 1, 1, 9, "Każdy próg liczy losowania z co najmniej jednym takim zestawem. "
          "Trafienie 5/5 wliczamy też do 4+ i 3+. Test 1–45 jest częścią całego testu.")
    _band(sheet, 2, 1, 9, "Dodatnia zmiana średniego logarytmu prawdopodobieństwa wyniku oznacza poprawę "
          "względem równych szans. Zmiany pomnożono przez 1000.", _TEAL)
    rows = ([_METHODS[r.policy][0], _PERIODS[r.period], int(r.samples), int(r.hit3), int(r.hit4),
             int(r.hit5), int(r.direction_correct), r.direction_correct / r.samples if r.samples else None,
             1000 * r.gain_vs_uniform] for r in summary.itertuples(index=False))
    _table(sheet, [35, 18, 14, 11, 11, 11, 17, 18, 23],
           ["Metoda", "Okres", "Losowania", "3+", "4+", "5/5", "Trafny kierunek indeksu",
            "Trafność kierunku", "Zmiana log P względem równych szans × 1000"],
           rows, "C4", {8: "0.00%", 9: _GAIN})


def _refits(sheet, refit):
    _band(sheet, 1, 1, 13, "Po usunięciu jednej cechy uczymy model ponownie. Dodatnia różnica oznacza "
          "przewagę pełnego modelu. Kolumny log P i błąd standardowy są pomnożone przez 1000.")
    _band(sheet, 2, 1, 3, "Porównanie na tych samych datach")
    _band(sheet, 2, 4, 8, "Sieć z bramkami", _TEAL)
    _band(sheet, 2, 9, 13, "Sieć bez bramek")
    headers = ["Pełny model względem równych szans", "Bez cechy względem równych szans",
               "Różnica pełny − bez cechy", "Błąd standardowy różnicy", "Daty z poprawą dzięki cesze"]
    rows = []
    for r in refit.itertuples(index=False):
        values = [r.label, _PERIODS[r.period], int(r.samples)]
        for key in ("gated", "network"):
            values.extend(1000 * getattr(r, f"{key}_{field}") for field in
                          ("full_vs_uniform", "removed_vs_uniform", "full_minus_removed", "paired_se"))
            values.append(int(getattr(r, f"{key}_positive_dates")))
        rows.append(values)
    formats = {column: _GAIN for column in (4, 5, 6, 9, 10, 11)}
    formats.update({7: "0.0000", 12: "0.0000"})
    _table(sheet, [35, 18, 13, *([18] * 10)], ["Cecha", "Okres", "Losowania", *headers, *headers],
           rows, "D4", formats)


def _intervals(book, details, forecast, ranking):
    sheet = book.create_sheet("Przedział indeksu")
    _band(sheet, 1, 1, 8, "Zakres obejmuje trzy sąsiednie dziesiąte całej skali indeksu. "
          "Ostatni wiersz to prognoza tuż po końcu dostępnej historii.")
    _band(sheet, 2, 1, 8, "Przy równych szansach oczekujemy około 30% trafień. "
          "Kolumna „Prognoza” podaje średnią szansę według estymatora.", _TEAL)
    rows = []
    for period, group in [*details.groupby("period", sort=False),
                          ("test45", details[(details.period == "test") & (details.maximum == 45)]),
                          ("all", details)]:
        if len(group):
            rows.append([_PERIODS[period], len(group), int(group.inside.sum()), float(group.inside.mean()),
                         float(group.predicted_mass.mean()), float(group.uniform_mass.mean()), None, None])
    item = forecast["next_interval"]
    rows.append([forecast["next_date"], None, None, None, item["predicted_mass"], item["uniform_mass"],
                 item["lower_rank"], item["upper_rank"]])
    _table(sheet, [20, 14, 17, 15, 16, 16, 16, 16],
           ["Okres", "Losowania", "W zakresie", "Trafność", "Prognoza", "Równe szanse",
            "Od indeksu", "Do indeksu"], rows, "B4", {4: "0.00%", 5: "0.00%", 6: "0.00%"}, 36)
    sheet = book.create_sheet("Przedziały według dat")
    _band(sheet, 1, 1, 10, "Przedział jest obliczany przed losowaniem. Granice są włączne. Indeks zaczyna się od zera.")
    _band(sheet, 2, 1, 10, "Bramka mnoży wpływ dopasowania liczby do przedziału. "
          "Ujemna wartość odwraca kierunek tego wpływu.", _TEAL)
    rows = [[r.date, _PERIODS[r.period], int(r.maximum), int(r.lower_rank), int(r.upper_rank),
             float(r.predicted_mass), float(r.uniform_mass), int(r.actual_rank), "Tak" if r.inside else "Nie",
             float(r.gate)] for r in details.itertuples(index=False)]
    _table(sheet, [17, 17, 12, 14, 14, 15, 15, 14, 15, 14],
           ["Data", "Okres", "Pula", "Od", "Do", "Prognoza", "Równe szanse", "Wynik",
            "W zakresie", "Bramka"], rows, "C4", {6: "0.00%", 7: "0.00%", 10: "0.0000"}, 22)
    sheet = book.create_sheet("Ranking z przedziałem")
    _band(sheet, 1, 1, 9, f'Lista badawcza na {forecast["next_date"]} po wyniku z {forecast["last_date"]}. '
          "Nie zmienia głównego rankingu.")
    _band(sheet, 2, 1, 9, "Przedział wpływa na oceny liczb. Zestawy spoza niego również mogą trafić na listę.", _TEAL)
    rows = [[int(r.position), *map(int, r.combination.split(",")), int(r.rank),
             "Tak" if item["lower_rank"] <= r.rank <= item["upper_rank"] else "Nie",
             int(r.marginal_new_outcomes)] for r in ranking.itertuples(index=False)]
    _table(sheet, [14, 12, 12, 12, 12, 12, 16, 16, 19], ["Miejsce", *[f"Liczba {i}" for i in range(1, 6)],
           "Indeks", "W zakresie", "Nowe wyniki 4+"], rows, "B4", {}, 22)


def save_direction_excel(summary, refit, path, *, interval_data=None):
    """Write comparative counts, direction accuracy and paired refit diagnostics."""
    workbook = Workbook()
    workbook.active.title = "Trafienia 4+"
    _overview(workbook.active, summary)
    _details(workbook.create_sheet("Wyniki metod"), summary)
    _refits(workbook.create_sheet("11 cech"), refit)
    if interval_data is not None:
        _intervals(workbook, *interval_data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path


def export_results(directory):
    from direction_check import summarize
    directory = Path(directory)
    def read(name):
        return pd.read_csv(directory / f"{name}.csv")

    details = read("intervals")
    report = json.loads((directory / "interval_report.json").read_text())
    frame = pd.concat([read("comparison"), read("interval_comparison")], ignore_index=True)
    if frame.duplicated(["index", "policy"]).any() or frame.groupby("index").policy.nunique().ne(len(_METHODS)).any():
        raise ValueError("Incomplete or overlapping method comparisons.")
    summary = summarize(frame)
    combined = summarize(frame.assign(period="all"))
    summary = pd.concat([summary, combined], ignore_index=True)
    summary.to_csv(directory / "all_methods.csv", index=False)
    return save_direction_excel(summary, read("refit"), directory / "wyniki.xlsx",
                                interval_data=(details, report, read("interval_ranking")))


if __name__ == "__main__":
    print(export_results("artifacts/set_direction"))
