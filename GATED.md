# Warstwa sterująca wpływem 11 cech

W [Excelu](artifacts/set_gated/next_ranking.xlsx) arkusz „Ranking z bramkami”
zawiera listę nowej sieci. „Ranking” pokazuje metodę wybraną na wcześniejszych
danych. „Bramki na prognozę” zawierają 11 mnożników i siłę sygnału przed
ich zastosowaniem. „Bramki w grupach” pozwalają sprawdzić, czy sieć podejmuje
podobne decyzje w dwóch okresach walidacji i w teście.

Historia obejmuje 1809 losowań od 04.01.1992 do 12.09.2026. Data obu list to
19.09.2026, czyli tydzień po ostatnim wpisie z plików. Tej daty nie ma w teście.

## Jak sieć zmienia ocenę liczby

[Sieć bazowa](SHARED.md) ma 78 parametrów. Tworzy wektor ocen `s` dla
dostępnych liczb. Przed każdym losowaniem obliczam również 11 wektorów
`mⱼ`. W każdym z nich jedna cecha ma wartość neutralną według
[wcześniejszej diagnostyki](INVERSION.md). To średnia z treningu obliczona
po dostępnych liczbach, a dla nowości liczby zero.

```text
dⱼ = s − mⱼ
gⱼ = 2 tanh(wⱼ · kontekstⱼ)
oceny po zmianie = s + suma po j z (gⱼ − 1) dⱼ
```

Wektor `dⱼ` pokazuje, które liczby cecha podnosi i które obniża.
Jeden mnożnik steruje całym takim wektorem. Przy wszystkich mnożnikach
równych 1 odtwarzamy pierwotną sieć. Przy zmianie jednego mnożnika na 0
otrzymujemy dokładnie efekt wyłączenia tej cechy. Przy −1 otrzymujemy
odwrócenie `2mⱼ − s`. Dla przykładu, jeśli ocena z cechą wynosi 0,8, a bez
niej 0,5, mnożnik −1,2 zmienia ocenę na `0,5 − 1,2 × 0,3 = 0,14`.

Przy jednoczesnej zmianie wielu mnożników korekty sumują się. Ponieważ sieć
bazowa jest nieliniowa, po wyzerowaniu wszystkich mnożników może pozostać
składnik `s − suma dⱼ`. Dlatego równe szanse liczę jako osobny wariant
z dokładnie zerowymi ocenami.

Każda bramka ma dziewięć uczonych wag, łącznie **99 dodatkowych parametrów**.
Kontekst ma następujące składowe.

| Wejście | Obliczenie przed losowaniem |
|---|---|
| Stała | 1, aby dopuścić stałą preferencję dla danej cechy |
| Ostatni indeks | `2q − 1`, gdzie q jest numerem ostatniej piątki podzielonym przez `C(N,5) − 1` z jej daty |
| Połowa indeksu | −1 dla q poniżej 0,5, w pozostałych przypadkach +1 |
| Zmiana | Różnica dwóch ostatnich znanych q |
| Kierunek | Znak tej różnicy |
| Zakres | `(N − 40) / 8` dla bieżącej puli |
| Ekspozycja | Dwukrotność średniej cechy ekspozycji dostępnych liczb pomniejszona o 1 |
| Konflikt | Udział pozostałych aktywnych cech z cosinusem wpływu ≤ −0,5 |
| Zgodność | Udział pozostałych aktywnych cech z cosinusem wpływu ≥ 0,5 |

Cecha jest aktywna, gdy norma wektora `dⱼ` przekracza 10⁻¹⁰. Przy braku
aktywnych pozostałych cech oba udziały wynoszą zero. W podsumowaniach
wartości `|g| ≤ 0,1` oznaczają wyciszenie. Obliczenia zachowują pełną
wartość mnożnika.

## Jak uczą się bramki

1. Dla każdej ocenianej części historii dostępne są tylko wcześniejsze wyniki.
   Pierwsze 64 losowania budują stan historii. Pozostałe dane treningowe dzielę
   chronologicznie na cztery bloki.
2. Na pierwszym bloku uczę sieć, która wylicza oceny i wpływy dla drugiego
   bloku. Następnie uczę sieć na dwóch pierwszych blokach dla trzeciego
   i na trzech dla czwartego. Przed każdą datą aktualizuję cechy wyłącznie
   o już poznane wyniki. Każdy model oblicza własne wartości neutralne.
3. Na trzech blokach prognoz uczę bramki i osobny wariant kontrolny
   z 11 stałymi mnożnikami. Funkcja kosztu to suma ujemnych logarytmów
   prawdopodobieństwa rzeczywistych piątek oraz połowa sumy kwadratów wag.
   Kara ogranicza skrajne mnożniki przy słabym sygnale. Używam L-BFGS-B.
   Pochodna kosztu względem oceny liczby to jej prawdopodobieństwo włączenia
   do piątki pomniejszone o 1, jeśli ją wylosowano. Mnożę te pochodne przez
   `dⱼ`, sumuję po liczbach i stosuję pochodną bramki `2 − gⱼ² / 2`.
4. Ponownie uczę sieć bazową na całej dostępnej części treningowej. Każde
   dopasowanie korzysta z chronologicznego wyboru spośród 1, 3, 8, 20 i 40
   kroków. Przy braku stabilnej przewagi na wcześniejszych danych pozostaje
   jeden krok. Liczbę kroków ostatniego modelu bazowego zamrażam przed testem.
5. Walidacja obejmuje kolejno 361 i 362 daty od 12.11.2005 do 14.09.2019.
   Do zastąpienia dotychczasowych równych szans wymagam przewagi logarytmicznej
   nad każdym z trzech porównań w obu okresach oraz przewagi łącznej większej
   od jednego błędu standardowego sparowanych różnic. Jest to pomocniczy filtr.
   Model testowy korzysta z 1446 wcześniejszych losowań, w tym 1037 prognoz
   do nauki bramek. Po teście oddzielny model do rankingu korzysta z 1809
   wpisów i 1309 prognoz do nauki bramek.

## Co dał kontekst

Każdy wariant wybierał po 1000 piątek z tych samych 4096 propozycji
na daną datę. W jednej piątce jest pięć różnych liczb. Propozycje wykluczają
wcześniej znane piątki i nie powtarzają się na tej samej liście. Zachowuję
wszystkie prawdziwe wyniki, w tym powtórzenia. Algorytm doboru kolejno
maksymalizuje szansę na dodatkowe wyniki pokryte przynajmniej czterema
trafieniami. Każda data liczy się najwyżej raz dla danego progu.

| Wariant | 4+ w 1–40 na 145 | 4+ w 1–42 na 151 | 4+ w 1–45 na 66 | 4+ na 362 | 5/5 | Trafny kierunek |
|---|---:|---:|---:|---:|---:|---:|
| Bramki zależne od historii | 31 | 30 | 12 | 73 | 0 | 259 |
| Stałe mnożniki | 35 | 25 | 12 | 72 | 1 | 259 |
| Sieć bazowa | 42 | 31 | 8 | 81 | 0 | 260 |
| Równe szanse z doborem pokrycia | 32 | 39 | 8 | 79 | 1 | 259 |

We wszystkich wariantach co najmniej jedna piątka miała 3+ w każdej z 362 dat
od 21.09.2019 do 05.09.2026. W porównaniu ze stałymi mnożnikami bramki
dały 41 dodatkowych sukcesów 4+ i straciły 40. W samej puli 1–45 było
7 zysków i 7 strat. W obu okresach walidacji bramki wypadły gorzej od stałych
mnożników w średnim logarytmie prawdopodobieństwa, o 0,004664 i 0,001156.
Główną metodą pozostały równe szanse.

W teście średni mnożnik kierunku zmiany indeksu wyniósł +0,896 po indeksie
w dolnej połowie i −1,114 po indeksie w górnej połowie. W pierwszej walidacji
było to +0,521 i +0,595, w drugiej +0,885 i −0,053. Sieć zmienia sposób
użycia cechy, lecz ten podział nie był stabilny. To wpływ na oceny liczb,
a nie bezpośrednia prognoza wzrostu lub spadku. Test był już oglądany
w poprzednich eksperymentach, więc wyniki mają charakter rozpoznawczy.

## Sprawdzenie na znanej regule

[Kontrole syntetyczne](artifacts/set_gated/synthetic.json) korzystają z dwóch
historii po 1809 wpisów. W pierwszej losowania są niezależne. W drugiej waga
piątki wynosi `exp(K)` po niskim indeksie i `exp(−K)` po wysokim, gdzie K
liczy wspólne liczby z ostatnim losowaniem. Przy wymuszeniu jednego kroku
sieci bazowej bramki uzyskały na tej drugiej historii wynik −0,000568
w średnim logarytmie prawdopodobieństwa względem równych szans.
Po przywróceniu wyboru długości treningu uzyskały +0,229369 na historii
z regułą i −0,000912 na niezależnych losowaniach. Na historii z regułą
sieć bazowa uzyskała +0,217997, a stałe mnożniki +0,225419. Przewaga bramek
nad tymi dwoma wariantami nie utrzymała się w obu okresach walidacji.
To kontrola zachowania warstwy na jednym przykładzie każdej historii.
Na prawdziwych danych dobór długości treningu pozostawił wynik bez zmian.

## Pliki i odtworzenie

```bash
venv/bin/python gated_experiment.py --threads 4
venv/bin/python gated_controls.py
venv/bin/python -m unittest discover
```

[Model](gated_model.py), [eksperyment](gated_experiment.py) i
[generator rankingu](gated_ranking.py) zapisują [raport](artifacts/set_gated/report.json),
[porównanie według dat](artifacts/set_gated/comparison.csv),
[decyzje bramek](artifacts/set_gated/gate_trace.csv) i
[podsumowanie grup](artifacts/set_gated/gate_summary.csv).
W katalogu `artifacts/set_gated/` plik `evaluation_model.joblib` zawiera
model sprzed testu, a `model.joblib` model oraz historię do odtworzenia
rankingu przez `gated_ranking.next_rankings`.
[Kontrola odtworzenia](artifacts/set_gated/verification.json) obejmuje wszystkie
testowe oceny rzeczywistych wyników, mnożniki, cztery wybrane daty testowe,
cztery końcowe listy i zgodność rankingów z Excelem.
