# Pokrycie trójek, czwórek i piątek w 5 z 45

[Excel z polem do sprawdzenia wyniku](artifacts/set_cover45/ranking.xlsx)
oraz [1000 uporządkowanych piątek](artifacts/set_cover45/ranking.csv)
odtwarzają listę na 19.09.2026, tydzień po ostatnim wpisie z 12.09.2026.
W arkuszu „Sprawdź” można zmienić pięć żółtych pól w wierszu 3.
Obok pojawi się najlepszy wynik i pierwsza pozycja, która go osiąga.

## Co poprawia wybór zestawów

Poniższe prawdopodobieństwa dotyczą jednego losowania z równymi szansami
wszystkich piątek. 3+ oznacza co najmniej trzy liczby na jednej pozycji,
a 4+ obejmuje również pięć trafień. Porównujemy z listą główną
z [poprzedniego eksperymentu](JOINT.md) na tę samą datę.

| Próg | Poprzednie 1000 | Nowe 1000 | Liczba wyników pokrytych przez nową listę |
|---|---:|---:|---:|
| Co najmniej 3/5 | 99,9944% | 100% | 1 221 759 |
| Co najmniej 4/5 | 16,0484% | 16,4517% | 201 000 |
| 5/5 | 0,08185% | 0,08185% | 1000 |

Jeśli liczymy **dokładnie trzy** na co najmniej jednym zestawie, nawet gdy inny
trafiał lepiej, szansa spada z 99,9705% do 99,8661%. Dla dokładnie czterech
rośnie z 15,9666% do 16,3698%. Pełne pokrycie 3+ dotyczy całej listy
w jednym losowaniu. Nie gwarantuje zwrotu kosztów.

| Liczba pierwszych pozycji | Poprzednie 3+ | Nowe 3+ | Nowe 4+ |
|---|---:|---:|---:|
| 100 | 54,17% | 56,32% | 1,65% |
| 250 | 79,50% | 88,61% | 4,11% |
| 500 | 97,84% | 99,30% | 8,23% |

## Jak działa konstrukcja

1. [Generator](cover45.py) dzieli 45 liczb na pięć grup po dziewięć.
   Pierwsze 729 piątek to wartości wielomianów stopnia najwyżej dwa
   w pięciu różnych punktach ciała o dziewięciu elementach. Elementy
   zapisujemy jako `x + yi`, gdzie współczynniki liczymy modulo 3,
   a `i² = −1`. Każde trzy wartości w różnych punktach jednoznacznie
   wyznaczają wielomian. Każda trójka liczb z trzech różnych grup
   występuje więc w jednej z tych piątek.
2. Pozostają wyniki zawierające liczby z jednej lub dwóch grup. Przeglądamy
   wszystkie takie zestawy w ustalonej kolejności. Dodajemy piątkę, jeśli
   żadna z jej trójek nie występuje już na liście. Otrzymujemy 271 piątek.
   Każdy pominięty wynik ma wspólną trójkę z piątką przyjętą wcześniej.
   Kolejność dobrano na podstawie samej liczby zestawów, bez historii losowań.
3. Żadna trójka się nie powtarza. Gdyby dwie pozycje miały co najmniej
   cztery trafienia w tym samym losowaniu, musiałyby mieć przynajmniej
   `4 + 4 − 5 = 3` liczby wspólne. To wykluczone. Każda piątka pokrywa
   siebie i `5 × 40 = 200` zamian jednej liczby. Stąd górna granica
   dla 1000 piątek wynosi 201 000 wyników z 4+. Konstrukcja ją osiąga.
4. W każdej kolejnej pozycji wybieramy z tego tysiąca zestaw dodający
   najwięcej nowych wyników 3+. To algorytm zachłanny. Nie zakładamy,
   że krótsze listy dają maksymalne możliwe pokrycie 3+.
5. Zmieniamy etykiety liczb za pomocą wspólnej permutacji. Odrzucamy
   przypisania zawierające choć jedną piątkę znaną z wcześniejszych losowań.
   Przestawienie etykiet zachowuje wszystkie przecięcia i liczby pokrytych wyników.
   W samej ocenie dopuszczamy również powtórzenie wyniku historycznego.

## Jak sprawdziliśmy wynik

[Niezależna kontrola](portfolio_audit.py) przelicza najlepsze trafienie dla
każdego z 1 221 759 wyników. [Drugi algorytm](cover45_experiment.py)
liczy trójki i czwórki z korektą wielokrotnego zliczania lepszych trafień.
Na pełnej liście w 1 020 759 przypadkach najlepszy wynik to 3/5,
w 200 000 to 4/5, a w 1000 to komplet. Dostępne są
[wyniki dla krótszych list](artifacts/set_cover45/coverage.csv) i
[pełny raport](artifacts/set_cover45/report.json).

W [odtworzeniu 66 losowań](artifacts/set_cover45/replay.csv) od 24.05.2025
do 05.09.2026 każdą listę tworzyliśmy z informacjami dostępnymi przed daną datą.
Najlepszy wynik wyniósł 3/5 w 57 losowaniach i 4/5 w 9. Nie trafiliśmy 5/5.
Te wyniki zależą od przypisania liczb. Dane historyczne były już wielokrotnie
używane w projekcie. Nowa konstrukcja nie wykazuje przewagi predykcyjnej sieci.

Przy równym prawdopodobieństwie każdych pięciu liczb dowolna lista 1000
różnych piątek ma identyczną szansę na komplet. Dalszy test sieci dla 5/5
powinien oceniać logarytm prawdopodobieństwa faktycznego wyniku na kolejnych
nowych losowaniach. Zmianę etykiet można wykorzystać do porównania preferencji
sieci z losowym przypisaniem przy identycznym pokryciu 3+ i 4+.

```bash
venv/bin/python cover45_experiment.py
venv/bin/python -m unittest discover
```
