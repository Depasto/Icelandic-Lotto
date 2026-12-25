"""Polish workbook for the selected portfolio and its paired comparison."""

from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


_LABEL = {"network": "Sieć", "uniform": "Równe szanse"}
_NAVY, _TEAL = "173956", "096B68"
_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
_TEXT = Alignment(vertical="center", wrap_text=True)
_PERCENT = "0.00000%"


def _header(sheet, color):
    row = sheet.max_row
    for cell in sheet[row]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=color)
        cell.alignment = _CENTER
    sheet.row_dimensions[row].height = 36


def _ranking(sheet, table, policy, color):
    sheet.sheet_properties.tabColor = color
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "B2"
    sheet.append(["Miejsce", *[f"Liczba {i}" for i in range(1, 6)], "Indeks kombinacji",
                  "Nowe wyniki 4+", "Przyrost P(4+)", "Łączne P(4+)", "Data losowania", "Zakres"])
    _header(sheet, color)
    for i, width in enumerate([13, 12, 12, 12, 12, 12, 19, 18, 19, 19, 19, 13], start=1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    sheet["I1"].comment = Comment(
        f'{_LABEL[policy]}. Prawdopodobieństwo nowych wyników z przynajmniej czterema trafieniami.',
        "Z_Numbers")
    sheet["J1"].comment = Comment(
        "Suma przyrostów od pierwszego miejsca do bieżącego według pierwotnego rankingu.", "Z_Numbers")
    cumulative = 0.0
    rows = table.sort_values("position").itertuples(index=False)
    for number, row in enumerate(rows, start=2):
        gain = float(row.marginal_probability)
        cumulative += gain
        sheet.append([int(row.position), *map(int, row.combination.split(",")), int(row.rank),
                      int(row.marginal_new_outcomes), gain, cumulative,
                      date.fromisoformat(row.date), int(row.maximum)])
        cells = [sheet.cell(number, col) for col in range(1, 13)]
        for cell in cells:
            cell.alignment = _CENTER
            if row.position <= 5 or row.position % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="D9F0EB" if row.position <= 5 else "F1F6FA")
        cells[8].number_format = cells[9].number_format = _PERCENT
        cells[10].number_format = "yyyy-mm-dd"
        cells[11].number_format = '"1–"0'
    sheet.auto_filter.ref = sheet.dimensions


def _description(sheet, report, policies):
    sheet.sheet_properties.tabColor = _NAVY
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "B2"
    for column, width in zip("ABCDEF", (31, 19, 14, 14, 14, 22)):
        sheet.column_dimensions[column].width = width

    def note(label, text):
        sheet.append([label, text])
        number = sheet.max_row
        sheet.merge_cells(start_row=number, start_column=2, end_row=number, end_column=6)
        sheet.row_dimensions[number].height = 43
        key, value = sheet[number][:2]
        key.font = Font(bold=True, color=_NAVY)
        key.fill = PatternFill("solid", fgColor="E4EFF5")
        key.alignment = value.alignment = _TEXT

    selected, prediction = report["selected"], report["next_prediction"]
    first, second = policies
    sheet.append(["Arkusz Ranking", _LABEL[first]])
    sheet.merge_cells("B1:F1")
    _header(sheet, _NAVY)
    note("Porównanie", f'Arkusz „{_LABEL[second]}” pokazuje wariant porównawczy dla tego samego losowania. '
         "Obie metody wybierają z tej samej puli propozycji.")
    note("Dane", f'Historia obejmuje {report["records"]} losowań do {report["last_date"]}. '
         f'Data prognozy to {prediction["date"]}.')
    note("Zestawy", f'Każdy wariant wybiera {prediction["ticket_count"]} z {prediction["proposal_count"]} '
         f'propozycji w zakresie 1–{prediction["maximum"]}. Każdy zestaw zawiera pięć różnych liczb. '
         'Wykluczono pełne zestawy znane z historii.')
    note("Sieć", "Sieć uczy się jednej reguły dla wszystkich liczb. Na podstawie ich ocen przypisuje "
         "prawdopodobieństwo każdej możliwej kombinacji pięciu liczb.")
    note("Równe szanse", "Każdy możliwy wynik ma jednakowe prawdopodobieństwo. "
         "Kolejny zestaw pokrywa możliwie dużo nowych wyników z trafieniem 4+.")
    note("Wybór przed testem", "W dwóch wcześniejszych okresach porównano średni logarytm "
         "prawdopodobieństwa rzeczywistych wyników. Wybrano liczbę iteracji z najlepszym średnim wynikiem sieci.")
    note("Kryterium użycia sieci", "Sieć musi wyprzedzić równe szanse w obu okresach. Średnia przewaga musi "
         "przekroczyć jeden błąd standardowy. To praktyczna reguła ostrożności.")
    note("Iteracje uczenia", f'Liczba iteracji wybrana dla sieci wynosi {selected["challenger_iteration"]}. '
         f'Dla metody z arkusza Ranking wynosi {selected["deployed_iteration"]}. '
         'Zero oznacza dobór przy równych szansach.')

    sheet.append(["Test historyczny", "Losowania", "3+", "4+", "5/5", "Oczekiwane 4+"])
    _header(sheet, _TEAL)
    for policy in policies:
        stats = report["portfolios"][policy]
        sheet.append([_LABEL[policy], stats["samples"], stats["at_least_3_count"],
                      stats["at_least_4_count"], stats["exact5_count"], float(stats["uniform_expected_4"])])
        for cell in sheet[sheet.max_row]:
            cell.alignment = _CENTER
        sheet.cell(sheet.max_row, 6).number_format = "0.00"
    note("Jak liczymy trafienia", "Każda kolumna z trafieniami liczy losowania, w których choć jeden "
         "zestaw spełnił próg. Pełne trafienie 5/5 wlicza się również do 4+ i 3+.")
    note("Oczekiwane 4+", "Oczekiwana liczba takich losowań przy równych szansach wszystkich wyników. "
         "Obliczenie uwzględnia rzeczywiste pokrycie zestawów wybranych przez daną metodę.")
    note("Miejsce i indeks", "Miejsce oznacza kolejność dodawania zestawu do listy. Indeks określa "
         "pozycję kombinacji w porządku leksykograficznym liczonym od zera.")
    note("Nowe wyniki 4+", "Tyle dodatkowych wyników ma co najmniej cztery wspólne liczby z tym zestawem. "
         "Wynik pokryty przez wcześniejszy zestaw liczymy tylko raz.")
    note("Przyrost P(4+)", "Suma prawdopodobieństw nowych wyników 4+ według metody danego arkusza. "
         "Przy każdym wyborze szukamy największego przyrostu spośród pozostałych propozycji.")
    note("Łączne P(4+)", "Suma przyrostów od pierwszego miejsca do danego wiersza w pierwotnym rankingu. "
         "Pokazuje szansę co najmniej jednego trafienia 4+ przy założeniach danej metody.")
    note("Ograniczenia", "Podane procenty wynikają z założeń modelu. Okres historyczny był już analizowany. "
         "Przewaga prognostyczna wymaga potwierdzenia na nowych losowaniach.")


def save_excel(tables, report, path):
    """Write the selected portfolio first and the other policy for comparison."""
    first = report["selected"]["policy"]
    second = "uniform" if first == "network" else "network"
    workbook = Workbook()
    workbook.active.title = "Ranking"
    _ranking(workbook.active, tables[first], first, _NAVY)
    _ranking(workbook.create_sheet(_LABEL[second]), tables[second], second, _TEAL)
    _description(workbook.create_sheet("Opis"), report, (first, second))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path
