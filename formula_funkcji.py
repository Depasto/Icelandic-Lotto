from file_maker import numbers
import itertools
import matplotlib.pyplot as plt
import numpy as np

elementy = [0, 1, 2, 3, 4]
permutacje = list(itertools.permutations(elementy, 5))

# 1. Generate all 5-element  combinations
liczby = list(range(1, 46))
wszystkie_kombinacje = list(itertools.combinations(liczby, 5))

# 2. Create a fast lookup dictionary
mapa_indeksow = {kombinacja: i for i, kombinacja in enumerate(wszystkie_kombinacje)}

n_set = numbers.iloc[:, 1] 

indexy_losowan = []
for x in n_set:
    x_split = [int(i) for i in str(x).split(',') if i.strip().isdigit()]
    if len(x_split) == 5:
        losowanie_posortowane = tuple(sorted(x_split))
        if losowanie_posortowane in mapa_indeksow:
            indeks = mapa_indeksow[losowanie_posortowane]
            indexy_losowan.append(indeks)


# ... [Początek kodu generujący 'indexy_losowan' pozostaje bez zmian] ...
# (Zakładamy, że masz już wypełnioną listę indexy_losowan)

# Przygotowanie danych wejściowych w NumPy
x_vals = np.arange(1, 300) # Tablica [1, 2, ..., 299]
y_true = np.array(indexy_losowan[:299]) # Prawdziwe indeksy dla x=1 do 299
n_mod = 1200000

# Definiujemy zakres 'a' jako tablicę NumPy
zakres_a = np.arange(1, 3000000)

sprw_pp = []

# Przetwarzamy 'a' w dużych paczkach, aby nie zapchać pamięci RAM, zachowując pełną szybkość
chunk_size = 50000
for chunk_start in range(0, len(zakres_a), chunk_size):
    a_chunk = zakres_a[chunk_start:chunk_start + chunk_size]
    
    # Macierzowe obliczenie etapu 1 i 2 dla całej paczki 'a' na raz
    # Wynik ma kształt: (liczba_a, 299)
    wyniki = (a_chunk[:, None] * x_vals[None, :]) % n_mod + 1
    odchylenia = wyniki - y_true[None, :] 
    

    # Nowy Etap 3 & 4: Średni błąd bezwzględny odległości od prawdziwych losowań
    srednie = np.mean(np.abs(odchylenia), axis=1)

    
    # Zapisanie wyników
    for i in range(len(a_chunk)):
        sprw_pp.append((srednie[i], int(a_chunk[i])))

# Sortowanie globalne
sprw_pp.sort()

# Wyświetlenie TOP 10
print("\n--- TOP 10 NAJLEPSZYCH WYNIKÓW (Zoptymalizowany NumPy) ---")
for n in range(min(10, len(sprw_pp))):
    print(f"Miejsce {n+1}: Średnia zmienność = {sprw_pp[n][0]:.4f} dla a = {sprw_pp[n][1]}")
