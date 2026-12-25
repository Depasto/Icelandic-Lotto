"""User-facing Excel export of a ranked hybrid portfolio and its context."""

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill


def save_hybrid_excel(table, path, report):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Ranking"
    strategy = report["selected_strategy"]
    index_weight = float(strategy["index_weight"])
    headers = ["Miejsce", "Liczba 1", "Liczba 2", "Liczba 3", "Liczba 4", "Liczba 5",
               "Indeks kombinacji", "Ocena liczb", "Premia indeksu po wadze",
               "Nowe wyniki z 4+", "Ocena wyboru", "Data losowania", "Zakres"]
    sheet.append(headers)
    for row in table.itertuples(index=False):
        numbers = list(map(int, row.combination.split(",")))
        sheet.append([int(row.position), *numbers, int(row.rank), float(row.model_preference),
                      index_weight * float(row.index_bonus), int(row.marginal_new_outcomes),
                      float(row.selection_score), row.date, int(row.maximum)])
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    widths = {"A": 12, "B": 11, "C": 11, "D": 11, "E": 11, "F": 11,
              "G": 21, "H": 18, "I": 25, "J": 22, "K": 20, "L": 18, "M": 12}
    for column, width in widths.items():
        sheet.column_dimensions[column].width = width
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(horizontal="center")
        for index in (7, 8, 10):
            row[index].number_format = "0.000000"
        if row[0].value <= 10:
            for cell in row:
                cell.fill = PatternFill("solid", fgColor="EAF2F8")

    info = workbook.create_sheet("Opis")
    prediction = report["next_prediction"]
    test = report["test"]
    notes = [
        ("Opis", "Wartość"),
        ("Data prognozy", prediction["date"]),
        ("Historia do", prediction["after_date"]),
        ("Liczba znanych losowań", report["records"]),
        ("Wybrana strategia", strategy["name"]),
        ("Waga wskaźnika indeksu", index_weight),
        ("Waga pokrycia pakietu", float(strategy["coverage_weight"])),
        ("Znaczenie miejsca", "Kolejność dodawania zestawów według ich oceny i wkładu do pakietu."),
        ("Ocena liczb", "Ograniczona do 0–1 preferencja sieci. Nie jest szansą trafienia."),
        ("Premia indeksu", "Zgodność z przewidywanym obszarem i kierunkiem indeksu, pomnożona przez wybraną wagę. Zero oznacza wyłączenie wpływu."),
        ("Nowe wyniki z 4+", "Liczba dodatkowych możliwych wyników pięcioelementowych, dla których ten zestaw zapewnia przynajmniej 4 trafienia."),
        ("Ocena wyboru", "Łączy preferencję sieci, premię indeksu i przyrost pokrycia. Nie jest prawdopodobieństwem."),
        ("Wykluczenia", "Pięć różnych liczb w każdej kombinacji; brak powtórzonych zestawów i zestawów znanych z historii."),
        ("Liczba zestawów", len(table)),
        ("Liczba ocenionych propozycji", prediction["proposal_count"]),
        ("Prognoza indeksu 0–1", float(prediction["predicted_index"])),
        ("Wybór ustawień", "Waga indeksu wybrana przed testem, wyłącznie w walidacji chronologicznej; sprawdzany również wariant zero."),
        ("Liczba losowań testowych", test["samples"]),
        ("Losowania z przynajmniej 3 trafieniami", test["at_least_3_count"]),
        ("Losowania z przynajmniej 4 trafieniami", test["at_least_4_count"]),
        ("Losowania z 5 trafieniami", test["exact5_count"]),
        ("Losowy punkt odniesienia: 4+", float(test["uniform_random_expected_counts"]["at_least_4"])),
        ("Ograniczenia", "Wcześniej oglądany okres testowy jest eksploracyjny. Wyniki nie gwarantują przyszłej przewagi; kalibracja prawdopodobieństw nie została potwierdzona."),
    ]
    for row in notes:
        info.append(row)
    info.freeze_panes = "B2"
    info.column_dimensions["A"].width = 45
    info.column_dimensions["B"].width = 110
    for row in info:
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    for target in (sheet, info):
        for cell in target[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="183D5A")
            cell.alignment = Alignment(horizontal="center", wrap_text=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path
