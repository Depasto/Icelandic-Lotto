# Z_Numbers — relacje liczb i całej historii kombinacji

Ta wersja rozwija model opisany w [HYBRID.md](HYBRID.md). Do analizy trafiają
kompletne historyczne kombinacje, daty, dostępne wtedy liczby oraz indeksy
i kierunki ich znanych zmian. Sieć uczy się relacji między liczbami w zestawie
oraz między kombinacjami z całej wcześniejszej historii, zanim ją podsumuje.
Wyniki poprzednich modeli pozostają w oddzielnych katalogach.

Gotowa lista na **2026-09-19**: [Excel — 1000 kombinacji](artifacts/set_relational/next_ranking.xlsx)
lub [CSV](artifacts/set_relational/ranking1000.csv). Pierwsza kombinacja to
`6,14,17,26,32`. Implementacja i pomiar są ukończone. **Wynik głównego celu
prognostycznego pogorszył się; nie wykazano przewagi nad punktami odniesienia.**

## Dane wejściowe i chronologia

[relational_data.py](relational_data.py) tworzy 101 cech każdego znanego wyniku:

- 45 wycentrowanych wskaźników wylosowanych liczb;
- 45 wskaźników historycznej dostępności liczb;
- pięć uporządkowanych liczb podzielonych przez historyczny rozmiar puli;
- indeks leksykograficzny podzielony przez `C(N,5)-1` i rozmiar puli podzielony przez 45;
- zmianę znormalizowanego indeksu, jej znak oraz informację, czy istnieje poprzednia obserwacja;
- datę na skali dopasowanej wyłącznie do danych treningowych.

Każdy z dwóch porównywanych indeksów używa swojego historycznego zakresu.
Pierwszy rekord ma brak wcześniejszej obserwacji, co jest oznaczone oddzielnie
od rzeczywistego braku zmiany. Przekształcenie wymaga historii uporządkowanej
chronologicznie; cechy obliczamy przed wybraniem prefiksów do prognozowania.

Kierunek w rekordzie oznacza zmianę, która już nastąpiła. Prognoza dla daty `t`
może korzystać tylko z rekordów wcześniejszych niż `t`. Nowy rzeczywisty wynik
staje się częścią historii dopiero przy następnej prognozie. Rzeczywiste
powtórzenia kombinacji pozostają obserwacjami treningowymi.

## Co sieć łączy

Pierwszy poziom używa wspólnie uczonych reprezentacji 45 liczb. Dla każdej
znanej kombinacji tworzy średnią reprezentację jej pięciu liczb i średnie
iloczyny reprezentacji dziesięciu par. Są to zwarte, uczone cechy relacji
wewnątrz zestawu, a nie osobne parametry dla wszystkich możliwych piątek.
Razem z cechami daty, puli i zmian indeksu trafiają do kodera kombinacji.

W [relational_network.py](relational_network.py) każda liczba ma osiem uczonych
współrzędnych. Koder otrzymuje 101 cech wejściowych oraz dwa ośmiowymiarowe
podsumowania liczb i par, czyli 117 wartości. Tworzy z nich 12-wymiarowy stan
kombinacji. Zmiana indeksu i jej kierunek wpływają na ten stan przed wyliczeniem
zapytań, kluczy i wartości uwagi.

Drugi poziom stosuje przyczynową uwagę między kombinacjami. Reprezentacja
znanego losowania odczytuje ważoną informację z wcześniejszych losowań.
Wagi zależą od uczonych cech obu kombinacji. Własny rekord nie jest kluczem
dla swojej uwagi; nie ma też dostępu do późniejszych rekordów.

Uwaga używa dodatniego iloczynowego podobieństwa i sum narastających.
Nie tworzy pełnej macierzy wszystkich par dat. Jest to ograniczona rodzina
uczonych relacji, nie dowolne porównanie każdego szczegółu z każdym innym.
Ponieważ uwaga uwzględnia wcześniejszość rekordów, ten koder jest zależny od
chronologii. Nie należy opisywać go jako niezmiennego przy przestawieniu dat.

Zapytania i klucze mają po osiem współrzędnych. Wynik uwagi jest uczoną
poprawką dodawaną do stanu rekordu, a suma przechodzi przez `tanh`.
Przy ustalonych wagach i cechach dopisanie następnych rekordów nie zmienia
wcześniejszych stanów relacyjnych. Koszt rośnie liniowo z liczbą rekordów
przy stałych rozmiarach warstw; nie przechowujemy macierzy wszystkich par dat.

Dopiero tak przetworzone rekordy są agregowane w opis całej historii:
średnią, drugi moment i dwie średnie ważone datą. Nie ma odcięcia do ostatnich
16 obserwacji. Wszystkie wcześniejsze rekordy mają udział w opisie ogólnym.
Skale wag czasowych wynoszą 4 i 16; stały punkt odniesienia i ograniczenie
wykładnika chronią obliczenia bez korzystania z przyszłych dat. Cztery
podsumowania po 12 wartości i trzy cechy zapytania dają kontekst długości 51.

Z tego stanu wspólnie uczą się generator pięciu liczb i pomocnicza głowica
znormalizowanego indeksu. Generator zachowuje legalność zestawu i normalizację
rozkładu dzięki dekoderowi z poprzedniej wersji. Kierunek prognozy jest
wyprowadzany z przewidywanego indeksu względem ostatniego znanego indeksu;
nie jest wynikiem osobnej głowicy klasyfikującej trzy kierunki.

## Cel uczenia i porównanie

Cel uczenia pozostaje taki sam: ujemny logarytm prawdopodobieństwa prawdziwej
kombinacji, pomocniczy błąd indeksu oraz regularyzacja L2. Gradienty przechodzą
przez reprezentacje liczb, cechy par, uwagę między kombinacjami i dekoder.
Powiązania w historii są użyteczne tylko wtedy, gdy pomagają przewidywać
nieznane kolejne wyniki.

W tym porównaniu zachowujemy dotychczasowe generowanie 4096 propozycji i dobór
1000 zestawów. Selekcja nadal łączy preferencję sieci, pomocniczy indeks i
dokładny przyrost geometrycznego pokrycia wyników z co najmniej czterema
wspólnymi liczbami. Nie zastępujemy jej w tym samym eksperymencie selekcją
ważoną prawdopodobieństwami wszystkich pokrywanych wyników. Dzięki temu
porównujemy zmianę reprezentacji historii przy tym samym sposobie doboru listy.

Wagi wskaźnika indeksu 0, 0,15 i 0,35 oraz wariant bez pokrycia są oceniane
w dwóch wcześniejszych podziałach chronologicznych. Wyboru dokonujemy przed
stałym testem 362 dat od 2019-09-21 do 2026-09-05. Niezależny wariant losowych
propozycji dobieranych wyłącznie według pokrycia pozostaje punktem odniesienia.
Ostatni znany wynik z 2026-09-12 trafia wyłącznie do końcowego dopasowania.

Wcześniejszy model hybrydowy miał 70 losowań z trafieniem 4+ na 362, przy
79 dla porównania bez sieci. Ten oglądany już okres testowy pozostaje
eksploracyjny. Sama nowa struktura nie dowodzi przewagi ani odporności na
przeuczenie.

## Uruchomienie i limity

Domyślnie program tylko sprawdza dane i zapisuje plan do
`artifacts/set_relational/preparation.json`:

```bash
venv/bin/python relational_model.py
```

Uruchomiony przebieg korzysta z następujących ustawień:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
venv/bin/python relational_model.py --train --output artifacts/set_relational \
  --threads 4 --max-iter 250 --max-seconds 40 \
  --evaluation-seconds 360 --max-total-seconds 900
```

Domyślne parametry zachowują 1000 zestawów z 4096 propozycji, wagi indeksu
0, 0,15 i 0,35 oraz stałe daty testu 2019-09-21–2026-09-05. Cztery dopasowania
obejmują dwa podziały walidacyjne, model przed testem oraz model końcowy.
Ostatni używa wszystkich 1809 obserwacji do 2026-09-12, a prognoza dotyczy
2026-09-19, siedmiu dni po ostatnim znanym wyniku.

Limit 40 s dotyczy pojedynczego optymalizatora; przygotowanie i ocena są poza
tym limitem. Ten przebieg dopuszcza 360 s na fazę oceny i 900 s łącznie.
Domyślne limity bez jawnych argumentów pozostają równe 180 i 600 s.
Program używa czterech wątków obliczeń numerycznych. Limit czasu jest sprawdzany
między rozpoczętymi obliczeniami; niedokończona ocena nie jest pełnym testem.

Przed uruchomieniem danych rzeczywistych przeszło **125 testów w 1,593 s**,
w tym **19 nowych**. Obejmują gradienty wszystkich parametrów, rzeczywisty
przepływ gradientu przez relacje par i uwagę, legalność zestawów, normalizację
rozkładu, wykluczenie przyszłych rekordów, zapis modelu i mały przebieg całości.
Testy można uruchomić bez pełnego treningu na rzeczywistej historii:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/z-numbers-matplotlib venv/bin/python -m unittest discover -v
```

## Wyniki ukończonego przebiegu

Walidacja wybrała `hybrid_0.35`, z wagą wskaźnika indeksu 0,35 i wagą pokrycia 1.
Wyboru dokonano przed testem; po obejrzeniu wyników nie dostrajano parametrów
ani nie zastąpiono strategii innym wariantem. Wszystkie poniższe liczby dotyczą
tych samych 362 dat i list po 1000 zestawów:

| Wariant | Losowania z 3+ | Losowania z 4+ | Losowania z 5 |
| --- | ---: | ---: | ---: |
| Poprzedni wybrany model hybrydowy | 359 | 70 | 0 |
| Relacyjny: sama ocena generatora | 334 | 44 | 1 |
| Relacyjny: generator i pokrycie, bez wskaźnika | 353 | 59 | 1 |
| Relacyjny: generator, pokrycie i indeks 0,15 | 353 | 56 | 2 |
| **Relacyjny: wybrany indeks 0,35** | **351** | **57** | **1** |
| Jednostajne propozycje i samo pokrycie | 362 | 79 | 1 |

Wybrany wariant osiągnął **57/362 trafień 4+ — 15,75%**, wobec 70 poprzedniej
sieci i 79 wariantu bez sieci. Miał 351/362 trafień 3+ i jedno pełne trafienie.
Dwa pełne trafienia innego wariantu są wynikiem porównania eksploracyjnego;
nie uzasadniają wybierania strategii po poznaniu testu. Dodanie wskaźnika
indeksu nie poprawiło testowego wyniku względem nowej sieci bez tej premii.

Pełne trafienie pochodzi z **historycznego testu**: 2025-05-24, zestaw
`17,21,29,38,45`, miejsce 893/1000. Odtworzono je z modelu wyuczonego przed
testem; szczegóły są w [exact5_verification.json](artifacts/set_relational/exact5_verification.json).

Dla zwykłych losowych list, z właściwymi historycznymi pulami i wykluczeniami,
oczekiwana liczba trafień 4+ wynosi **73,739**. Dokładne pokrycie konkretnych list
wybranego modelu daje **70,044** oczekiwanych trafień 4+ przy jednostajnych
przyszłych wynikach, podczas gdy zaobserwowano 57.

Średni testowy błąd ujemnego logarytmu prawdopodobieństwa wyniósł **15,1705**,
wobec **13,6169** dla rozkładu jednostajnego i **14,8440** poprzedniego generatora.
Mniejszy błąd jest lepszy: relacje nie poprawiły więc również bezpośredniej
oceny przewidywanego rozkładu. Kierunek indeksu był poprawny w **262/362**
przypadkach — **72,38%**. To trzy przypadki więcej niż poprzednia sieć i tylko
dwa więcej niż historyczna mediana; nie jest to potwierdzona przewaga.

Przebudowa działa zgodnie z projektem, lecz **cel poprawy prognoz nie został
osiągnięty**. Główny wynik 4+ i jakość prawdopodobieństw pogorszyły się.
Wielokrotnie oglądany test pozostaje eksploracyjny; same relacje i niewielka
zmiana trafności kierunku nie dowodzą znalezienia użytecznej prawidłowości.

Cały przebieg trwał **240,260 s — około 4 min**, na czterech wątkach CPU.
Szczytowe użycie pamięci wyniosło **240,62 MiB**. Model ma **5921 parametrów**;
wszystkie cztery dopasowania zatrzymały się na limicie 250 iteracji i żadne
nie zgłosiło zbieżności.

Końcowy model uwzględnia wszystkie 1809 obserwacji do 2026-09-12. Lista na
2026-09-19 pokrywa w sensie trafienia 4+ dokładnie **171316** z 1221759 możliwych
wyników puli 45, czyli **14,0221%**. To geometryczne pokrycie przy założeniu
jednostajnych wyników, nie potwierdzona empirycznie szansa przyszłej wygranej.

Raport: [report.json](artifacts/set_relational/report.json).
Wyniki kolejnych dat: [backtest.csv](artifacts/set_relational/backtest.csv).
Porównania wariantów: [ablations.csv](artifacts/set_relational/ablations.csv).
Audyt [verification.json](artifacts/set_relational/verification.json) potwierdza
odtworzenie rankingu z zapisanego modelu, zgodność CSV z Excelem, legalność
1000 unikalnych zestawów i ich brak w historii. Odtworzono cztery zapisane
prognozy testowe z różnych historycznych pul; zachowano 98 wcześniejszych
plików: 58 artefaktów, 36 źródłowych plików XLSX i cztery niezwiązane pliki
użytkownika. Sumy kontrolne kodu zgadzają się z raportem, a wszystkie 362
wyniki punktu odniesienia `uniform_coverage` są identyczne z poprzednim przebiegiem.
