"""Polish workbook for the portfolio comparison and conditional feature weights."""

from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


_METHODS = {"gated": "Bramki zależne od historii", "network": "Sieć bez bramek",
            "uniform": "Równe szanse", "static": "Stałe bramki"}
_PERIODS = {"validation1": "Walidacja 1", "validation2": "Walidacja 2", "test": "Test"}
_CONDITIONS = {"all": "Wszystkie losowania", "lower": "Poprzedni indeks < 0,5",
               "upper": "Poprzedni indeks ≥ 0,5", "up": "Po wzroście indeksu",
               "down": "Po spadku indeksu", "equal": "Po braku zmiany indeksu"}
_NAVY, _TEAL = "173956", "096B68"
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_TEXT = Alignment(vertical="center", wrap_text=True, indent=1)
_SHADE = PatternFill("solid", fgColor="EDF4F7")
_HIGHLIGHT = PatternFill("solid", fgColor="D9F0EB")


def _layout(sheet, widths, color):
    sheet.sheet_view.showGridLines = False
    sheet.sheet_properties.tabColor = color
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    for i, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(i)].width = width


def _header(sheet, labels, color, height=35):
    sheet.append(labels)
    number = sheet.max_row
    sheet.row_dimensions[number].height = height
    for cell in sheet[number]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=color)
        cell.alignment = _CENTER


def _summary(sheet, report):
    _layout(sheet, [35, 18, 14, 14, 14, 23], _NAVY)
    sheet.page_setup.fitToHeight = 1
    selected, prediction = report["selected"]["policy"], report["next_prediction"]

    def note(label, text):
        sheet.append([label, text])
        row = sheet.max_row
        sheet.merge_cells(start_row=row, start_column=2, end_row=row, end_column=6)
        sheet.row_dimensions[row].height = 42
        key, value = sheet[row][:2]
        key.font = Font(bold=True, color=_NAVY)
        key.fill = _SHADE
        key.alignment = value.alignment = _TEXT

    note("Metoda w arkuszu „Ranking”", _METHODS[selected])
    note("Prognoza", f'Na {prediction["date"]} wybrano {prediction["ticket_count"]} zestawów '
         f'z {prediction["proposal_count"]} propozycji w zakresie 1–{prediction["maximum"]}. '
         + ("Arkusz „Ranking z bramkami” zawiera wariant porównawczy." if selected != "gated"
            else "Wybrana metoda korzysta z bramek zależnych od historii."))
    metrics = ("samples", "at_least_3_count", "at_least_4_count", "exact5_count", "direction_correct")
    for title, pool in (("Cały test historyczny", None), ("Tylko zakres 1–45", "45")):
        _header(sheet, [title, "Losowania", "3+", "4+", "5/5", "Trafny kierunek indeksu"], _NAVY)
        for policy, label in _METHODS.items():
            summary = report["portfolios"][policy]
            stats = summary if pool is None else summary["by_pool"].get(pool)
            sheet.append([label] + ([int(stats[m]) for m in metrics] if stats else ["Brak danych"] * 5))
            number = sheet.max_row
            sheet.row_dimensions[number].height = 25
            for cell in sheet[number]:
                cell.alignment = _CENTER
                if policy == selected:
                    cell.fill = _HIGHLIGHT
    note("Jak czytać wyniki", "Każdy próg liczy losowania z co najmniej jednym takim zestawem. "
         "Pełne trafienie wlicza się też do 4+ i 3+. Zielone wiersze wskazują wybraną metodę.")
    note("Kierunek indeksu", "Liczba trafnych prognoz spadku, braku zmiany lub wzrostu indeksu "
         "względem poprzedniego wyniku. Każdy indeks uwzględnia zakres liczb w swoim losowaniu.")
    note("Pokrycie 4+", "Przyrost to prawdopodobieństwo dodatkowych wyników z co najmniej czterema trafieniami. "
         "Łączna wartość uwzględnia wszystkie wcześniejsze pozycje w pierwotnym rankingu.")
    note("Bramki na prognozę", "Bramka określa mnożnik wpływu cechy na oceny liczb. Norma mierzy wielkość "
         "tego wpływu przed mnożeniem. Nieaktywna cecha nie zmienia ocen w danym dniu.")
    note("Bramki w grupach", "Średnie i liczebności działań obejmują tylko aktywne daty. "
         "Pusta średnia oznacza brak aktywnych dat. To samo losowanie może należeć do kilku grup.")
    note("Interpretacja", "Wartość 1 pozostawia wpływ cechy bez zmian. Trafność historyczna i "
         "prawdopodobieństwa wynikające z założeń modelu wymagają sprawdzenia na kolejnych losowaniach.")


def _table(sheet, headers, widths, rows, formats, color, freeze="B2"):
    _layout(sheet, widths, color)
    sheet.freeze_panes = freeze
    sheet.print_title_rows = "1:1"
    sheet.sheet_view.zoomScale = 85
    _header(sheet, headers, color, height=56)
    for number, values in enumerate(rows, 2):
        sheet.append(values)
        sheet.row_dimensions[number].height = 35 if isinstance(values[0], str) else 21
        for i in range(1, len(headers) + 1):
            cell = sheet.cell(number, i)
            cell.alignment = _TEXT if i == 1 and isinstance(cell.value, str) else _CENTER
            if i in formats:
                cell.number_format = formats[i]
            if number % 2 == 0:
                cell.fill = _SHADE
    sheet.auto_filter.ref = sheet.dimensions


def _ranking(sheet, table, color):
    def rows():
        cumulative = 0.0
        for r in table.sort_values("position").itertuples(index=False):
            marginal = float(r.marginal_probability)
            cumulative += marginal
            yield [int(r.position), *map(int, r.combination.split(",")), int(r.rank),
                   int(r.marginal_new_outcomes), marginal, cumulative, date.fromisoformat(r.date), int(r.maximum)]

    _table(sheet, ["Miejsce", *[f"Liczba {i}" for i in range(1, 6)], "Indeks kombinacji",
                   "Nowe wyniki 4+", "Przyrost P(4+)", "Łączne P(4+)", "Data losowania", "Zakres"],
           [13, 11, 11, 11, 11, 11, 18, 17, 18, 18, 18, 12], rows(),
           {9: "0.00000%", 10: "0.00000%", 11: "yyyy-mm-dd", 12: '"1–"0'}, color)


def _action(active, gate):
    if not active:
        return "Nieaktywna"
    if gate < -0.1:
        return "Odwrócenie"
    if gate <= 0.1:
        return "Wyciszenie"
    if gate <= 1:
        return "Bez zmiany" if gate == 1 else "Osłabienie"
    return "Wzmocnienie"


def _gate_tables(workbook, gate_summary, next_gates, forecast_date):
    upcoming = ([r.label, forecast_date, "Tak" if r.active else "Nie", float(r.gate),
                 _action(r.active, r.gate), float(r.effect_norm)]
                for r in next_gates.itertuples(index=False))
    _table(workbook.create_sheet("Bramki na prognozę"),
           ["Cecha", "Data prognozy", "Aktywna", "Mnożnik", "Działanie", "Norma wpływu"],
           [44, 18, 13, 16, 21, 20], upcoming,
           {2: "yyyy-mm-dd", 4: "0.000000", 6: "0.000000E+00"}, _TEAL)
    groups = ([r.label, _PERIODS[r.period],
               f"Zakres 1–{r.value}" if r.context == "pool" else _CONDITIONS[r.value],
               int(r.samples), int(r.active), float(r.mean_gate) if r.active else None,
               int(r.reversed_count), int(r.muted_count), int(r.attenuated_count), int(r.amplified_count)]
              for r in gate_summary.itertuples(index=False))
    _table(workbook.create_sheet("Bramki w grupach"),
           ["Cecha", "Okres", "Warunki", "Losowania", "Aktywne daty", "Średni mnożnik g",
            "Odwrócenie\ng < −0,1", "Wyciszenie\n|g| ≤ 0,1", "Osłabienie lub bez zmiany\n0,1 < g ≤ 1",
            "Wzmocnienie\ng > 1"],
           [37, 17, 29, 13, 13, 16, 16, 16, 21, 17], groups, {6: "0.000000"}, _TEAL, freeze="D2")


def save_gated_excel(tables, report, gate_summary, next_gates, path):
    """Write the selected ranking and always make the context-gated ranking available."""
    workbook = Workbook()
    workbook.active.title = "Porównanie"
    _summary(workbook.active, report)
    selected = report["selected"]["policy"]
    _ranking(workbook.create_sheet("Ranking"), tables[selected], _NAVY)
    if selected != "gated":
        _ranking(workbook.create_sheet("Ranking z bramkami"), tables["gated"], _TEAL)
    _gate_tables(workbook, gate_summary, next_gates, date.fromisoformat(report["next_prediction"]["date"]))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path
