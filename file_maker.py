# file_maker.py

import pandas as pd
from pathlib import Path

# ==========================================
# USTAWIENIA
# ==========================================

FOLDER = Path("/home/nemo/Work/Z_Numbers/tylkoexcel/tylkoexcel")

# ==========================================
# WCZYTANIE I ŁĄCZENIE PLIKÓW XLSX
# ==========================================

frames = []

for file in FOLDER.glob("*.xlsx"):

    

    try:
        df = pd.read_excel(file)

        if not df.empty:
            frames.append(df)

    except Exception as e:
        print(f"Błąd w pliku {file.name}: {e}")

if not frames:
    raise Exception("Nie znaleziono żadnych plików XLSX.")

numbers = pd.concat(frames, ignore_index=True)

# ==========================================
# SORTOWANIE PO DACIE (1. kolumna)
# ==========================================

date_column = numbers.columns[0]

numbers[date_column] = pd.to_datetime(
    numbers[date_column],
    dayfirst=True,
    errors="coerce"
)

numbers = (
    numbers
    .sort_values(by=date_column,)
    .reset_index(drop=True)
)

# ==========================================
# GOTOWY DATAFRAME DO IMPORTU
# ==========================================

# W innym pliku:
#
# from file_maker import numbers
#
#print(numbers.head(120))
#