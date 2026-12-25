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
do_oddania = []
indexy_losowan = []
for x in n_set:
    x_split = [int(i) for i in str(x).split(',') if i.strip().isdigit()]
    if len(x_split) == 5:
        losowanie_posortowane = tuple(sorted(x_split))
        if losowanie_posortowane in mapa_indeksow:
            indeks = mapa_indeksow[losowanie_posortowane]
            indexy_losowan.append(indeks)



#wykres radialny dataXdane : modulo data lub modulo dane  


#matrix mozliwosci : data, cyfra , kombinacja  (zbior)
print(indexy_losowan)
'''

dl = 1
while True:
    ns = []
    for i in range(0,len(indexy_losowan),dl):

        paczka = indexy_losowan[i:i+dl] 

        # Oblicza średnią z aktualnej paczki
        sr = sum(paczka) / len(paczka)
        ns.append(sr)
    
    
    dl = dl +1
    print(dl)
    print(ns)
    plt.plot(ns)
    plt.show()

'''



