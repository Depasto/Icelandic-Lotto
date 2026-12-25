"""Polish offline workbook for checking the 5/45 design against any legal result."""

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from direction_export import _band, _table, _TEAL, _NAVY
from gated_export import _layout, _header, _CENTER


def _checker(book, tickets, report):
    sheet = book.create_sheet("Sprawdź")
    _layout(sheet, [12, 12, 12, 12, 12, 16, 20], _TEAL)
    _band(sheet, 1, 1, 7, "Wpisz pięć różnych liczb od 1 do 45 w żółtych polach. Początkowe liczby są przykładowe.")
    _header(sheet, ["Liczba 1", "Liczba 2", "Liczba 3", "Liczba 4", "Liczba 5", "Najwięcej trafień", "Pierwsze miejsce z tym wynikiem"], _TEAL, 46)
    sheet.append([1, 2, 3, 4, 5])
    sheet.row_dimensions[3].height = 30
    for cell in sheet[3][:5]:
        cell.fill = PatternFill("solid", fgColor="FFF1BC")
        cell.alignment = _CENTER
        cell.font = Font(size=14, bold=True, color=_NAVY)
    valid = DataValidation(type="whole", operator="between", formula1="1", formula2="45", allow_blank=True)
    valid.showErrorMessage = True
    valid.error = "Podaj liczbę całkowitą od 1 do 45."
    sheet.add_data_validation(valid)
    valid.add("A3:E3")
    rules = ['COUNT(A3:E3)=5', 'MIN(A3:E3)>=1', 'MAX(A3:E3)<=45']
    for col in "ABCDE":
        rules.extend([f'COUNTIF(A3:E3,{col}3)=1', f'INT({col}3)={col}3'])
    sheet["F3"] = '=IFERROR(IF(AND(' + ','.join(rules) + '),MAX(G6:G1005),"Sprawdź liczby"),"Błąd")'
    sheet["G3"] = '=IF(ISNUMBER(F3),MATCH(F3,G6:G1005,0),"")'
    for col in "FG":
        sheet[col+"3"].alignment = _CENTER
        sheet[col+"3"].font = Font(bold=True, color=_TEAL)
    _band(sheet, 4, 1, 7, f'Lista na {report["date"]} według plików do {report["last_date"]}. Odtworzenie historyczne.', _TEAL)
    _header(sheet, ["Miejsce", "A", "B", "C", "D", "E", "Liczba trafień"], _NAVY)
    for i, ticket in enumerate(tickets, 1):
        formula = "+".join(f"COUNTIF($A$3:$E$3,{col}{i+5})" for col in "BCDEF")
        sheet.append([i, *map(int, ticket), "=" + formula])
        for cell in sheet[i+5]:
            cell.alignment = _CENTER
    sheet.conditional_formatting.add("G6:G1005", CellIsRule(operator="greaterThanOrEqual",
        formula=["3"], fill=PatternFill("solid", fgColor="B8E5CE")))
    sheet.freeze_panes = "B6"
    sheet.print_title_rows = "1:5"


def save_book(tickets, coverage, report, history, path):
    book = Workbook()
    sheet = book.active
    sheet.title = "Pokrycie"
    _band(sheet, 1, 1, 9, "5 z 45   ·   Każdy z 1 221 759 wyników porównano z listą. Podane szanse zakładają równomierne losowanie.")
    _band(sheet, 2, 1, 9, "3+ i 4+ obejmują lepsze trafienia. Kolumny z najlepszym wynikiem rozdzielają przypadki. Sprawdź dowolną piątkę w drugim arkuszu.", _TEAL)
    rows = (["Nowa lista" if r.policy == "design" else "Poprzednia lista", int(r.k),
             r.p3plus, r.p4plus, r.p5, int(r.below3), int(r.best3), int(r.best4), int(r.best5)]
            for r in coverage.itertuples())
    _table(sheet, [23, 12, 15, 15, 15, 17, 18, 18, 18],
           ["Wariant", "Pierwsze pozycje", "Szansa 3+", "Szansa 4+", "Szansa 5/5",
            "Najlepszy wynik 0–2", "Najlepszy wynik 3/5", "Najlepszy wynik 4/5", "Najlepszy wynik 5/5"],
           rows, "C4", {3:"0.0000%", 4:"0.0000%", 5:"0.0000%"})
    _checker(book, tickets, report)
    if "exact" in report:
        sheet = book.create_sheet("Dokładne trafienia")
        _band(sheet, 1, 1, 5, "Zliczamy wyniki, dla których co najmniej jedna z 1000 piątek trafia dokładnie wskazaną liczbę.")
        _band(sheet, 2, 1, 5, "Różne piątki mogą trafić np. trzy i cztery liczby w tym samym losowaniu. Tych procentów nie dodajemy.", _TEAL)
        total = report["possibilities"]
        rows = []
        for j in (3, 4, 5):
            old, new = (report["exact"][name][f"exact_{j}"] for name in ("uniform", "design"))
            rows.append([f"Dokładnie {j}/5", old, old/total, new, new/total])
        _table(sheet, [24, 28, 22, 28, 22], ["Próg", "Poprzednia lista · wyniki", "Szansa wcześniej",
                "Nowa lista · wyniki", "Szansa teraz"], rows, "B4", {3:"0.0000%", 5:"0.0000%"})
    if not history.empty:
        sheet = book.create_sheet("Test historyczny")
        _band(sheet, 1, 1, 6, "Dla każdej daty zbudowano osobną listę 1000 piątek bez wyników znanych przed losowaniem.")
        _band(sheet, 2, 1, 6, "Tylko pula 1–45 do 05.09.2026. Wynik historyczny zależy od przypisania liczb do szablonu.", _TEAL)
        _table(sheet, [19, 16, 20, 17, 17, 17], ["Data", "Najlepszy wynik", "Pierwsze miejsce z tym wynikiem",
            "Piątki z 3/5", "Piątki z 4/5", "Piątki z 5/5"], history.itertuples(index=False, name=None), "B4", {})
    book.save(path)
