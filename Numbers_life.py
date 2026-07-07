import pandas as pd
from file_maker import numbers

# ==========================================
# USTAWIENIA
# ==========================================
MIN_NUMBER = 1
MAX_NUMBER = 40

STEP = 1


global_counts = {str(i): [] for i in range(MIN_NUMBER, MAX_NUMBER + 1, STEP)}
# ==========================================
# WCZYTANIE DANYCH
# ==========================================



# kolumna 0 = data
# kolumna 1 = losowanie np. "3,6,13,26,31"
n_set = numbers.iloc[:, [0, 1]]

# wszystkie oczekiwane liczby
target = {str(i) for i in range(MIN_NUMBER, MAX_NUMBER + 1,STEP)}


def cycle(start_index):

    counts = {str(i): 0 for i in range(MIN_NUMBER, MAX_NUMBER + 1,STEP)}
    seen = set()

    start_date = None
    end_date = None
    end_index = None

    for row_index in range(start_index, len(n_set)):

        date = n_set.iloc[row_index, 0]
        draw = n_set.iloc[row_index, 1]

        if start_date is None:
            start_date = date

        for number in str(draw).split(","):

            number = number.strip()

            if number in counts:
                counts[number] += 1
                seen.add(number)

        # wszystkie liczby już wystąpiły
        if seen == target:
            end_date = date
            end_index = row_index
            break

    print("\n===================================")
    print("CYKL")
    print("===================================")
    print("Start :", start_date)

    if end_date is not None:
        print("Koniec:", end_date)
    else:
        print("Koniec: BRAK (cykl niepełny)")

    print(f"\nPojawiło się {len(seen)} z {MAX_NUMBER} liczb")

    # liczby których nie było
    missing = target - seen

    print("\nBRAKUJĄCE LICZBY")
    print("-----------------------------------")

    if len(missing) == 0:
        print("Brak - wszystkie liczby wystąpiły.")
    else:
        for number in sorted(missing, key=int):
            print(number)

    print("\nWYSTĄPIENIA")
    print("-----------------------------------")

    for number in sorted(counts.keys(), key=int):
        print(f"{number:>2} -> {counts[number]:>3}")

    # pełny cykl
    if end_index is not None:
        return end_index + 1

    # niepełny cykl
    return None


# ==========================================
# ANALIZA WSZYSTKICH CYKLI
# ==========================================

start_index = 0
cycle_number = 1

while start_index is not None and start_index < len(n_set):

    print(f"\n\n########## CYKL {cycle_number} ##########")

    start_index = cycle(start_index)

    cycle_number += 1