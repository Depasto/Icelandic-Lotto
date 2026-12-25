# Z_Numbers — wcześniejszy generator, wskaźnik indeksowy i pokrycie listy

**Ten dokument opisuje poprzednią wersję**, zachowaną w `artifacts/set_hybrid/`.
Aktualna sieć relacji liczb i historycznych kombinacji jest opisana w
[RELATIONAL.md](RELATIONAL.md). Poniższe wyniki i pliki pozostają zapisem
wcześniejszego przebiegu, bez przypisywania ich nowej architekturze.

Opisany model **uczy się bezpośrednio rozkładu pięciu liczb** na podstawie
całej znanej historii. Wspólny encoder zasila generator kombinacji oraz
pomocniczą prognozę indeksu wyniku. Następnie osobny algorytm wybiera ranking
1000 różnych zestawów na jedno losowanie, biorąc pod uwagę ocenę sieci,
wskaźnik indeksowy i nowe możliwe wyniki pokryte przez każdą dodaną kombinację.

Cel użytkownika pozostaje ten sam: choć jedna kombinacja z co najmniej czterema
trafieniami, przydatne trafienia trzech i najlepsze trafienie wszystkich pięciu.
To przebudowa wcześniejszego rankera z [RANKING.md](RANKING.md). Poprzednie
wyniki i artefakty w `artifacts/set_overlap/` pozostają osobno.

Gotowa lista na **2026-09-19**: [Excel — 1000 kombinacji](artifacts/set_hybrid/next_ranking.xlsx)
lub [CSV](artifacts/set_hybrid/ranking1000.csv). Pierwsza kombinacja to
`7,9,14,17,45`. Przebudowa jest ukończona; **pomiar nie wykazał przewagi
prognostycznej**. Wyniki i porównania podano niżej.

## Co rzeczywiście uczy sieć

Kod modelu to [autoregressive_network.py](autoregressive_network.py).
Każdy wcześniejszy rekord zawiera pięć liczb, historyczną dostępność liczb,
wielkość puli, własny znormalizowany indeks i datę. Wspólna uczona warstwa
`tanh` zamienia jego 98 cech w 12 wartości. Dla całego znanego prefiksu liczymy
średnią, drugi moment oraz dwie średnie ważone datą, ze skalami wykładniczymi
4 i 16. Razem z trzema cechami zapytania daje to kontekst długości 51.

Nie ma odcięcia do ostatnich 16 ani innej ustalonej liczby losowań. Każdy
wcześniejszy rekord pozostaje w kontekście. Wagi czasu używają stałego punktu
odniesienia i stałego zabezpieczenia numerycznego; nie korzystają z maksimum
dat przyszłych rekordów. Skala dat jest dopasowana wyłącznie do części
treningowej. Przestawienie datowanych rekordów wewnątrz tego samego prefiksu
nie zmienia znaczenia zbioru.

Historyczne pule i maski dostępności są cechami sieci. Nie ma oddzielnych,
jawnych modeli reżimów dla puli 38, 40, 42 i 45 ani dowodu, że trzy zmiany
puli wystarczają do wyuczenia powtarzalnej reguły przejścia.

Dekoder ma 24 neurony `tanh` i wybiera kolejne liczby w porządku rosnącym.
Na każdym z pięciu kroków widzi kontekst historii, już wybrane liczby tej
kombinacji oraz numer kroku. Maska dopuszcza tylko liczbę większą od poprzedniej
i taką, po której pozostaje wystarczająco dużo liczb na dokończenie zestawu.
Powstają więc zawsze kanoniczne, legalne kombinacje pięciu różnych liczb.

Do uczonych logitów dodajemy `log C(N−liczba, pozostałe_miejsca)`. Dzięki temu
zerowe poprawki sieci oznaczają rozkład jednostajny **po pełnych zestawach**,
a nie po numerach dostępnych na każdym kroku. Rozkład łączny jest iloczynem
pięciu kolejnych rozkładów warunkowych i sumuje się do jedności po wszystkich
legalnych kombinacjach.

Uczenie używa prawdziwych historycznych zestawów: minimalizuje ujemny logarytm
ich prawdopodobieństwa. Podczas uczenia kolejne kroki dekodera otrzymują
wcześniejsze liczby tego samego prawdziwego zestawu. Przy generowaniu otrzymują
liczby już wylosowane przez model. Nie trzeba trafić odpowiedzi na losowej liście
64 kandydatów, aby model dostał sygnał o jej pięciu liczbach.

Druga głowica, uczona wspólnie z encoderem, przewiduje przez sigmoid liczbę
`q̂` z zakresu 0–1. Jej celem jest własny indeks rzeczywistego zestawu:

```text
q = indeks_leksykograficzny / (C(pula, 5) − 1)
strata = −log P(prawdziwy zestaw | historia)
         + 0,1 × (q̂ − q)² + regularyzacja L2
```

Dla jednoelementowej przestrzeni z puli 5 mianownik technicznie wynosi 1.
Waga 0,1 jest jawna i zmienialna przez `--index-loss-weight`. Kierunek nie jest
osobną twardą etykietą generatora. Normalizacja prawdopodobieństw jest własnością
matematyczną modelu; nie potwierdza ich kalibracji względem rzeczywistych losowań.

## Wskaźnik indeksu i wybór 1000 zestawów

Kod łączący model z oceną to [hybrid_model.py](hybrid_model.py), a wybór listy
implementuje [hybrid_selector.py](hybrid_selector.py).

Na każdą datę przygotowujemy 4096 różnych, historycznie niewykorzystanych
kandydatów. Najpierw pobieramy 3072 surowe próbki z generatora neuronowego.
Usuwamy powtórzenia i zestawy znane już z historii, po czym uzupełniamy pulę
jednostajnym losowaniem bez powtórzeń. Co najmniej 25% propozycji pochodzi więc
z uzupełnienia; udział ten rośnie, jeśli próbki sieci się powtarzają. Generowanie
nie zna przyszłego wyniku. Powtórzone prawdziwe rekordy pozostają w treningu,
a wykluczenie dotyczy pełnych rekomendowanych zestawów, także między pulami.

Dla kandydata o znormalizowanym indeksie `q` wskaźnik daje miękką premię za
bliskość `q̂` z szerokością 0,2 oraz zgodność kierunku z szerokością 0,1:

```text
bliskość = exp(−0,5 × ((q − q̂) / 0,2)²)
kierunek = sigmoid(sign(q̂ − q_poprzedni) × (q − q_poprzedni) / 0,1)
premia_indeksu = (bliskość + kierunek) / 2
```

`q_poprzedni` oznacza **ostatni rzeczywisty wynik**, znormalizowany według jego
własnej historycznej puli. Sieć nie dostaje go jako osobnego wejścia; pozostaje
jednym z rekordów historii. Porównanie następuje w selektorze i diagnostyce.
Premia nie usuwa żadnego kandydata i dopuszcza zestawy po obu stronach wskaźnika.
Wagi 0, 0,15 i 0,35 porównujemy wyłącznie w walidacji chronologicznej; zero
pozwala sprawdzić, czy wskaźnik w ogóle pomaga.

Jedna kombinacja pokrywa siebie i wszystkie możliwe wyniki różniące się jedną
liczbą: `1 + 5 × (N−5)` pełnych wyników z co najmniej czterema trafieniami.
`CoveragePool` oblicza **dokładną sumę zbiorów pokrytych wyników**, bez podwójnego
liczenia przecięć. Przestrzeń obejmuje wszystkie `C(N,5)` możliwe przyszłe
wyniki, również te, które zdarzyły się już historycznie. Zakaz proponowania
starej kombinacji nie oznacza zakazu jej rzeczywistego ponownego wylosowania.

Listę budujemy zachłannie, za każdym razem wybierając kandydata według sumy:

```text
sigmoid(log P_modelu(zestaw) + log C(N,5))
+ waga_indeksu × premia_indeksu
+ waga_pokrycia × nowe_pokryte_wyniki / (1 + 5 × (N−5))
```

Domyślna waga pokrycia wynosi 1. Pierwsza składowa jest ograniczoną preferencją
wynikającą ze stosunku prawdopodobieństwa sieci do rozkładu jednostajnego.
**Cała suma jest heurystyczną oceną wyboru, nie prawdopodobieństwem sukcesu.**
Liczenie pokrycia jest dokładne; zachłanny wybór nie gwarantuje optymalnej listy
spośród wszystkich możliwości. Miejsce 1–1000 oznacza kolejność dodawania do
listy. Każdy kolejny zestaw oceniamy w odniesieniu do już wybranych.

## Co porównuje walidacja i test

Na tych samych propozycjach porównujemy samą ocenę generatora (`scores_only`),
ocenę generatora z pokryciem (`nn_coverage`) oraz pokrycie z dwiema wagami
wskaźnika (`hybrid_0.15`, `hybrid_0.35`). Jedna sieć jest uczona dla każdego
podziału; różne strategie nie powodują osobnych treningów sieci.

Wybór strategii maksymalizuje średnią punktację najlepszego zestawu z listy
w dwóch wcześniejszych podziałach chronologicznych. Tabela nagród za 0–5
trafień wynosi `[0,1,3,20,60,100]` i pozostaje jawnym początkowym założeniem.
Ta tabela służy wyborowi strategii i raportowaniu. Generator uczy się przez
wiarygodność prawdziwych zestawów i pomocniczy błąd indeksu opisane wyżej.

Test obejmuje te same **362 losowania, od 2019-09-21 do 2026-09-05**. Strategia
jest wybrana przed testem. Wagi sieci pozostają zamrożone, a przed kolejną datą
do kontekstu dochodzą rzeczywiste wcześniejsze wyniki. Raport pokazuje także
pozostałe wcześniej ustalone strategie, ale test nie wybiera wdrażanej strategii.

Punkt odniesienia dla zwykłego losowego rankingu uwzględnia 1000 różnych
zestawów, historyczne wykluczenia i właściwą pulę na każdą datę. Dodatkowy
wariant testowy `uniform_coverage` dostaje niezależną pulę 4096 jednostajnych
propozycji, stałe prawdopodobieństwa, wagę pokrycia 1 i wagę indeksu 0.
Nie korzysta z preferencji generatora. Służy odróżnieniu korzyści z konstrukcji
listy od wartości sieci; nie uczestniczy w wyborze strategii na teście.

Raport porównuje także ujemny logarytm prawdopodobieństwa prawdziwych zestawów
z jednostajnym rozkładem po `C(N,5)` wynikach — mniejszy błąd jest lepszy.
Ten pomiar ocenia generator bezpośrednio, niezależnie od doboru listy.
Osobno sumujemy dokładne pokrycie wybranych list, aby uzyskać oczekiwaną liczbę
trafień 4+ przy jednostajnych przyszłych wynikach dla tych konkretnych list.
Wyższe pokrycie samo nie dowodzi wykrycia trendu ani przewagi wyuczonych wag.

Końcowe dopasowanie wykorzystuje wszystkie **1809** znanych obserwacji, w tym
potwierdzony wynik z 2026-09-12. Ten ostatni rekord nie trafia do wskazanego
testu ani wcześniejszej walidacji. Domyślna kolejna data to **2026-09-19**,
siedem dni po ostatnim rekordzie, a nie data wybrana względem dzisiejszego dnia.

## Uruchomienie i zasoby

Bez `--train` program tylko sprawdza dane i zapisuje plan:

```bash
venv/bin/python hybrid_model.py
```

Konfiguracja przewidziana dla udostępnionego laptopa z ośmioma wątkami CPU
i 32 GB RAM korzysta z **czterech wątków obliczeń numerycznych**, bez GPU:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
venv/bin/python hybrid_model.py --train --output artifacts/set_hybrid \
  --threads 4 --max-iter 250 --max-seconds 40 \
  --tickets 1000 --proposal-count 4096 \
  --index-weights 0 0.15 0.35 --index-loss-weight 0.1 \
  --test-start-date 2019-09-21 --test-end-date 2026-09-05 \
  --evaluation-seconds 240 --max-total-seconds 600
```

Są cztery dopasowania: dwa do walidacji, jedno przed testem i jedno końcowe.
Limit 40 s dotyczy każdego optymalizatora; przygotowanie, generowanie i dobór
list wymagają dodatkowego czasu. Powyższe polecenie daje limit 240 s na fazę
oceny i 600 s na cały przebieg. Domyślne limity bez tych dwóch argumentów to
180 i 600 s. Kontrole czasu działają między rozpoczętymi obliczeniami, więc
nie są gwarancją zatrzymania w dokładnej milisekundzie. Przerwanej oceny nie
wolno przedstawiać jako kompletnego testu.

Przed właściwym przebiegiem przeszło **106 testów w 1,509 s**, w tym 24 nowe
testy generatora, selektora i integracji. Sprawdzają między innymi gradienty,
normalizację rozkładu, legalność generowanych zestawów, niezależność od przyszłych
rekordów, dokładność liczenia pokrycia i działanie na małych danych syntetycznych.
To kontrola poprawności implementacji, nie dowód skuteczności prognostycznej.

## Wyniki ukończonego przebiegu

Walidacja wybrała `hybrid_0.15`: wagę indeksu 0,15 i wagę pokrycia 1.
Ten wybór zamrożono przed testem. Poniższe wyniki dotyczą tych samych 362 dat
od 2019-09-21 do 2026-09-05; w każdej dacie wybierano 1000 zestawów:

| Metoda | Losowania z 3+ | Losowania z 4+ | Losowania z 5 |
| --- | ---: | ---: | ---: |
| Wcześniejszy model `set_overlap` | 350 | 68 | 0 |
| Sam wynik nowego generatora | 339 | 55 | 0 |
| Generator i pokrycie, bez wskaźnika indeksu | 358 | 73 | 0 |
| **Wybrany wariant: generator, pokrycie i indeks 0,15** | **359** | **70** | **0** |
| Jednostajne propozycje i samo pokrycie | 362 | 79 | 1 |

Wybrany wariant uzyskał **70/362 trafień 4+ — 19,34%** oraz 359/362 trafień
3+ — 99,17%. Wskaźnik indeksu wygrał walidację, lecz nie poprawił wyniku
testowego względem tej samej sieci i pokrycia bez wskaźnika: 70 zamiast 73
trafień 4+, przy średniej punktacji 27,594 zamiast 27,878. Po obejrzeniu testu
nie zmieniono strategii ani nie dostrajano parametrów do tych wyników.

Zwykły jednostajny ranking, z poprawnymi pulami i wykluczeniami historycznymi,
ma w tym teście oczekiwaną liczbę **73,739** trafień 4+. Dokładne pokrycie
konkretnych list wybranej strategii daje **71,261** oczekiwanych trafień 4+
przy jednostajnych przyszłych wynikach. Dla list wariantu `uniform_coverage`
ta druga wartość wynosi **79,033**, a zaobserwowano 79. Te wielkości opisują
różne punkty odniesienia: losowanie listy oraz losowanie wyniku dla ustalonej listy.

Generator ma testowy średni błąd ujemnego logarytmu prawdopodobieństwa
**14,8440**, wobec **13,6169** dla rozkładu jednostajnego. Mniejsza wartość jest
lepsza, więc generator wypada gorzej o **1,2271 nata na losowanie**. Wskaźnik
indeksu wskazał poprawny kierunek w 259/362 przypadkach — 71,55%; sam ten wynik
nie potwierdza dodatkowej przewagi.

**Cel wykazania użytecznej przewagi prognostycznej nie został osiągnięty.**
Listy z preferencjami sieci miały mniejsze pokrycie niż wariant jednostajny
z doborem pokrycia, a bezpośrednia ocena prawdopodobieństw generatora także
była gorsza od rozkładu jednostajnego. Niewielki wzrost z wcześniejszych 68
do 70 trafień 4+ nie zmienia tej oceny. To ukończona i sprawdzona implementacja,
której wyniki pozostają eksploracyjne, bez dowodu skutecznego trendu.

Cały przebieg trwał **333,936 s, czyli około 5 min 34 s**. Korzystał z czterech
wątków CPU; szczytowe użycie pamięci wyniosło **244,28 MiB**. Cztery optymalizacje
zajęły łącznie 21,214 s; każda zatrzymała się na limicie 250 iteracji i **żadna
nie zgłosiła zbieżności**. Sieć ma 4813 uczonych parametrów. Pozostały czas
obejmował przygotowanie, generowanie, porównanie strategii i dobór list.

Końcowy model uwzględnia wszystkie 1809 obserwacji do 2026-09-12. Lista na
2026-09-19 pokrywa 171087 z 1221759 możliwych wyników puli 45 w sensie trafienia
4+, czyli **14,0033%** przy założeniu jednostajnego przyszłego wyniku. Jest to
dokładny wynik geometryczny dla zapisanej listy, nie wyuczona i potwierdzona
szansa sukcesu. Do 4096 propozycji weszły 2934 różne, wcześniej niewidziane
próbki generatora i 1162 zestawy z uzupełnienia jednostajnego.

Audyt [verification.json](artifacts/set_hybrid/verification.json) potwierdza
odtworzenie całego rankingu z zapisanego modelu, zgodność CSV z Excelem,
legalność 1000 unikalnych zestawów i ich brak w historii. Odtworzono też cztery
wiersze testowe, obejmujące historyczne zmiany puli. Wszystkie 26 wcześniejszych
artefaktów pozostały niezmienione; sumy kontrolne kodu zgadzają się z raportem.
Wyniki są w [report.json](artifacts/set_hybrid/report.json), a pojedyncze daty
w [backtest.csv](artifacts/set_hybrid/backtest.csv).

## Pliki

Nowa wersja zapisuje osobny katalog `artifacts/set_hybrid/`:

- `preparation.json`: plan, dane, daty testu, strategie i limity; sam plik nie potwierdza treningu.
- `progress.json`: etap pracy i informacja, czy przebieg został ukończony.
- `report.json`: wyniki walidacji, wybrana strategia, test, porównania i stan optymalizatorów.
- `backtest.csv`: każda data testowa dla strategii wybranej w walidacji.
- `ablations.csv`: wyniki wcześniej ustalonych wariantów strategii.
- `ranking1000.csv`: końcowa lista z miejscem, kombinacją, logarytmem prawdopodobieństwa modelu, premią indeksową i przyrostem pokrycia.
- `next_ranking.xlsx`: eksport końcowej listy do Excela, tworzony przez `ranking_export.save_hybrid_excel`.
- `evaluation_model.joblib`: model wyuczony wyłącznie przed testem.
- `model.joblib`: końcowy model wyuczony na całej historii wraz z danymi.
- `verification.json`: kontrola zgodności modeli, rankingów i zachowania wcześniejszych artefaktów.

Kolumna `position` to miejsce na liście; `rank` to leksykograficzny indeks
kombinacji. `uniform_future_coverage` opisuje dokładną część jednostajnej
przestrzeni przyszłych wyników, dla której lista zawiera co najmniej jedno
trafienie 4+. Nie jest empirycznie potwierdzoną szansą w następnym losowaniu.

Wielokrotnie oglądany okres testowy pozostaje eksploracyjny. Potwierdzenie
skuteczności wymaga nowych danych i przewagi nad właściwymi punktami odniesienia.
