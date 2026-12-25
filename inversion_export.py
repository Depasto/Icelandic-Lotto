"""Polish workbook comparing removal and reversal of one feature's influence."""

from math import isfinite
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


_METHODS = {"network": "Sieć bez zmian", "neutral": "Bez wpływu cechy",
            "inverted": "Odwrócony wpływ", "uniform": "Równe szanse"}
_COUNTS = ("samples", "at_least_3_count", "at_least_4_count", "exact5_count", "direction_correct")
_NAVY, _TEAL = "173956", "096B68"
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_TEXT = Alignment(vertical="center", wrap_text=True, indent=1)


def _layout(sheet, widths):
    sheet.sheet_view.showGridLines = False
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = sheet.page_setup.fitToHeight = 1
    for i, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(i)].width = width


def _band(sheet, row, start, end, text, color):
    if start < end:
        sheet.merge_cells(start_row=row, start_column=start, end_row=row, end_column=end)
    cell = sheet.cell(row, start, text)
    cell.fill = PatternFill("solid", fgColor=color)
    cell.font = Font(bold=True, color="FFFFFF")
    cell.alignment = _CENTER


def _comparison(sheet, features, report):
    _layout(sheet, [35, 18, 14, 14, 14, 23])
    sheet.sheet_properties.tabColor = _NAVY
    selected = features.loc[features.feature == report["worst_feature"], "label"].item()
    _band(sheet, 1, 1, 6, "Jak zmieniają się wyniki po odwróceniu wpływu jednej cechy?", _NAVY)
    sheet.row_dimensions[1].height = 30

    def note(label, text):
        number = sheet.max_row + 1
        sheet.merge_cells(start_row=number, start_column=2, end_row=number, end_column=6)
        key = sheet.cell(number, 1, label)
        key.font = Font(bold=True, color=_NAVY)
        key.fill = PatternFill("solid", fgColor="E4EFF5")
        key.alignment = sheet.cell(number, 2, text).alignment = _TEXT
        sheet.row_dimensions[number].height = 43

    note("Badana cecha", selected)
    note("Wybór przed testem", "Pierwsze miejsce zajęła cecha o największej średniej poprawie po wyłączeniu w walidacji. "
         + ("Wybrana cecha spełniła warunek walidacji."
            if report["eligible"] else "Wybrana cecha nie spełniła warunku walidacji. To porównanie diagnostyczne."))
    def outcomes(title, methods, pool=None):
        row = sheet.max_row + 1
        for column, heading in enumerate([title, "Losowania", "3+", "4+", "5/5", "Trafny kierunek indeksu"], 1):
            _band(sheet, row, column, column, heading, _TEAL)
        sheet.row_dimensions[row].height = 33
        for number, (key, name) in enumerate(methods.items(), row + 1):
            summary = report["portfolios"][key]
            stats = summary if pool is None else summary["by_pool"].get(pool)
            sheet.append([name] + ([int(stats[k]) for k in _COUNTS] if stats else ["Brak danych"] * 5))
            for cell in next(sheet.iter_rows(min_row=number, max_row=number, max_col=6)):
                cell.alignment = _CENTER
                if (number - row) % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="EDF4F7")
            sheet.row_dimensions[number].height = 22

    outcomes("Cały test historyczny", _METHODS)
    outcomes("Tylko zakres 1–45", _METHODS, pool="45")
    note("Porównywalne zestawy", f'W każdym losowaniu wszystkie warianty wybierają po {report["tickets"]} '
         f'zestawów z tych samych {report["proposal_count"]} propozycji. Trzy warianty sieci mają identyczne, stałe wagi.')
    note("Jak liczymy trafienia", "Każde losowanie liczymy raz dla każdego osiągniętego progu. "
         "Wystarczy jeden zestaw. Pełne trafienie 5/5 wliczamy też do 4+ i 3+.")
    note("Bez wpływu cechy", "Dla cechy „Nowość liczby” przyjmujemy wartość 0. Dla każdej innej cechy "
         "stosujemy jej średnią z treningu obliczoną tylko dla dostępnych liczb.")
    note("Odwrócony wpływ", "Od podwojonej oceny liczby po wyłączeniu cechy odejmujemy pierwotną ocenę. "
         "Następnie ponownie normalizujemy prawdopodobieństwa wszystkich piątek.")
    note("Co sprawdzamy", "Porównanie odwrócenia z wyłączeniem pokazuje, czy odwrócenie daje dodatkową "
         "poprawę w teście. Sam wynik tej próby nie potwierdza trwałej zależności.")
    if {"pair_neutral_lower", "pair_inverted_lower"}.issubset(report["portfolios"]):
        note("Próba po analizie grup", "Po obejrzeniu przekrojów sprawdziliśmy wyłączenie i odwrócenie "
             "wpływu współwystępowania z ostatnią piątką tylko po indeksie w dolnej połowie.")
        note("Zakres porównania", "Tabela obejmuje cały test. Gdy poprzedni indeks był w górnej połowie, "
             "wszystkie trzy warianty działały identycznie. Wynik wymaga sprawdzenia na nowych danych.")
        outcomes("Cały test historyczny", {"network": "Sieć bez zmian",
                                         "pair_neutral_lower": "Warunkowe wyłączenie",
                                         "pair_inverted_lower": "Warunkowe odwrócenie"})


def _feature_changes(sheet, features, selected):
    _layout(sheet, [42, 14, 15, 15, 15, 15, 15, 14, 15, 15, 15])
    sheet.sheet_properties.tabColor = _TEAL
    sheet.sheet_view.zoomScale = 80
    sheet.freeze_panes = "B4"
    _band(sheet, 1, 1, 11, "Zmiana średniego logarytmu prawdopodobieństwa rzeczywistego wyniku × 1000", _NAVY)
    _band(sheet, 2, 1, 1, "Kolejność z walidacji", _NAVY)
    _band(sheet, 2, 2, 7, "Walidacja", _TEAL)
    _band(sheet, 2, 8, 11, "Test historyczny", _NAVY)
    sheet.row_dimensions[1].height = 30
    sheet.row_dimensions[2].height = 24
    headers = ["Aktywne losowania", "Wyłączenie", "Odwrócenie", "Odwrócenie względem wyłączenia"]
    sheet.append(["Cecha", *headers[:2], "Wyłączenie w okresie 1", "Wyłączenie w okresie 2",
                  *headers[2:], *headers])
    for cell in sheet[3]:
        cell.alignment = _CENTER
        cell.font = Font(bold=True, color=_NAVY)
        cell.fill = PatternFill("solid", fgColor="E4EFF5")
    sheet.row_dimensions[3].height = 66
    for number, row in enumerate(features.itertuples(index=False), 4):
        sheet.append([row.label, int(row.validation_active), 1000 * row.validation_off,
                      1000 * row.fold1_off, 1000 * row.fold2_off, 1000 * row.validation_flip,
                      1000 * row.validation_flip_vs_off, int(row.test_active), 1000 * row.test_off,
                      1000 * row.test_flip, 1000 * row.test_flip_vs_off])
        sheet.row_dimensions[number].height = 35
        for cell in next(sheet.iter_rows(min_row=number, max_row=number, max_col=11)):
            cell.alignment = _TEXT if cell.column == 1 else _CENTER
            if cell.column not in (1, 2, 8):
                cell.number_format = '+0.0000;-0.0000;0.0000'
            if row.feature == selected or cell.row % 2:
                cell.fill = PatternFill("solid", fgColor="D9F0EB" if row.feature == selected else "F1F6FA")
    sheet.auto_filter.ref = f"A3:K{sheet.max_row}"
    for text in ("Dodatnia zmiana oznacza poprawę. Wyłączenie i odwrócenie odnosimy do sieci bez zmian, "
                 "chyba że nagłówek wskazuje porównanie z wyłączeniem.",
                 "Aktywne losowania to liczba dat, w których zmieniła się ocena. Zielony wiersz wskazuje badaną cechę."):
        row = sheet.max_row + 1
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=11)
        sheet.cell(row, 1, text).alignment = _TEXT
        sheet.row_dimensions[row].height = 28


def _conditional_table(sheet, notes, headers, widths, rows, percent, gains, freeze="D4"):
    _layout(sheet, widths)
    sheet.sheet_properties.tabColor = _TEAL
    sheet.sheet_view.zoomScale = 75
    sheet.freeze_panes = freeze
    sheet.page_setup.fitToHeight = 0
    sheet.print_title_rows = "1:3"
    for i, note in enumerate(notes, 1):
        _band(sheet, i, 1, len(headers), note, _NAVY if i == 1 else _TEAL)
        sheet.row_dimensions[i].height = 30
    sheet.append(headers)
    for cell in sheet[3]:
        cell.alignment = _CENTER
        cell.font = Font(bold=True, color=_NAVY)
        cell.fill = PatternFill("solid", fgColor="E4EFF5")
    sheet.row_dimensions[3].height = 60
    test_fill = PatternFill("solid", fgColor="EDF4F7")
    for number, row in enumerate(rows, 4):
        sheet.append(row)
        sheet.row_dimensions[number].height = 38
        for cell in next(sheet.iter_rows(min_row=number, max_row=number, max_col=len(headers))):
            cell.alignment = _TEXT if cell.column <= 2 else _CENTER
            if cell.column in (*gains, percent):
                if not isfinite(cell.value):
                    cell.value = None
                elif cell.column == percent:
                    cell.number_format = "0.0%"
                else:
                    cell.value *= 1000
                    cell.number_format = '+0.0000;-0.0000;0.0000'
            if row[2] == "Test":
                cell.fill = test_fill
    sheet.auto_filter.ref = f"A3:{get_column_letter(len(headers))}{sheet.max_row}"


def _contexts(workbook, contexts, order):
    conditions = {"all": "Wszystkie losowania", "lower": "Poprzedni indeks w dolnej połowie",
                  "upper": "Poprzedni indeks w górnej połowie", "down": "Po spadku indeksu",
                  "up": "Po wzroście indeksu", "equal": "Po braku zmiany indeksu"}
    def condition(row):
        return f"Zakres 1–{row.value}" if row.context == "pool" else conditions[row.value]

    effects, conflicts, grouped = [], [], []
    for key, period in (("validation", "Walidacja"), ("test", "Test")):
        for r in contexts[key]["contexts"].itertuples(index=False):
            effects.append([r.label, condition(r), period, r.samples, r.active, r.samples - r.active,
                            r.helps, r.hurts, r.ties, r.help_rate, r.mean_gain, r.mean_flip_vs_off])
        for table, rows in (("pairs", conflicts), ("pair_contexts", grouped)):
            for r in contexts[key][table].itertuples(index=False):
                group = [condition(r)] if table == "pair_contexts" else []
                rows.append([r.label_a, r.label_b, period, *group, r.active, r.samples - r.active,
                             r.conflicts, r.conflict_rate, r.aligned, r.a_helps_b_hurts,
                             r.b_helps_a_hurts, r.both_help, r.neither_helps, r.conflict_ties,
                             r.conflict_mean_gain_a, r.conflict_mean_gain_b])
    # Stable sorting keeps validation and test adjacent, in that order.
    effects.sort(key=lambda row: (order[row[0]], row[1]))
    conflicts.sort(key=lambda row: (order[row[0]], order[row[1]]))
    grouped.sort(key=lambda row: (order[row[0]], order[row[1]], row[3]))
    _conditional_table(
        workbook.create_sheet("Kiedy pomagają"),
        ["Dodatni wkład oznacza, że sieć z cechą wypada lepiej niż po jej wyłączeniu. "
         "Znak jest odwrotny niż dla kolumny „Wyłączenie” w arkuszu „Wpływ cech”.",
         "Średnie i odsetki obejmują aktywne daty. Norma wpływu ≤ 10⁻¹⁰ oznacza brak aktywności. "
         "Puste pola oznaczają brak danych. Te same daty występują w kilku przekrojach."],
        ["Cecha", "Warunki", "Okres", "Daty", "Aktywne", "Nieaktywne", "Pomaga", "Szkodzi",
         "Remis", "Odsetek poprawy", "Wkład cechy × 1000", "Odwrócenie względem wyłączenia × 1000"],
        [38, 29, 15, 10, 11, 14, 12, 12, 10, 14, 15, 19], effects, 10, (11, 12))
    notes = ["Konflikt oznacza przeciwne zmiany ocen liczb przed poznaniem wyniku "
             "(cosinus ≤ −0,5). Odsetek dotyczy dat, gdy obie cechy były aktywne.",
             "Ostatnie siedem kolumn dotyczy tylko dat konfliktu. Dodatni wkład wskazuje poprawę "
             "po uwzględnieniu cechy. Puste pola oznaczają brak danych."]
    headers = ["Cecha A", "Cecha B", "Okres", "Obie aktywne", "Brak aktywności A lub B",
               "Konflikty", "Odsetek konfliktów", "Zgodne", "A pomaga, B szkodzi", "B pomaga, A szkodzi",
               "Obie pomagają", "Obie szkodzą", "Remis A lub B", "Wkład A × 1000", "Wkład B × 1000"]
    widths = [31, 31, 14, 11, 15, 12, 13, 11, 13, 13, 12, 12, 11, 14, 14]
    _conditional_table(workbook.create_sheet("Konflikty"), notes, headers, widths, conflicts, 7, (14, 15))
    _conditional_table(workbook.create_sheet("Konflikty w grupach"), notes,
                       [*headers[:3], "Warunki", *headers[3:]], [*widths[:3], 29, *widths[3:]],
                       grouped, 8, (15, 16), freeze="E4")


def save_inversion_excel(features, report, path, contexts=None):
    """Export validation-ordered feature diagnostics and paired historical results."""
    workbook = Workbook()
    workbook.active.title = "Porównanie"
    _comparison(workbook.active, features, report)
    _feature_changes(workbook.create_sheet("Wpływ cech"), features, report["worst_feature"])
    if contexts is not None:
        _contexts(workbook, contexts, {name: i for i, name in enumerate(features.label)})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path
