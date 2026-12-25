# Z_Numbers — wcześniejszy ranking z punktacją wspólnych liczb

**To dokument poprzedniej wersji**, zapisanej w `artifacts/set_overlap/`.
Aktualny generator uczący się bezpośrednio pięciu liczb, pomocniczy wskaźnik
indeksowy i dobór całej listy według pokrycia opisano w [HYBRID.md](HYBRID.md).
Poniższe wyniki i pliki zachowano jako historyczny punkt porównania; nie są
wynikami przebudowanego modelu uruchamianego przez `hybrid_model.py`.

Model tworzy **1000 różnych kombinacji po pięć liczb na tę samą datę**,
uporządkowanych od miejsca 1 do 1000 według oceny sieci. Cel użytkownika to choć
jedna kombinacja z co najmniej czterema trafieniami; trzy trafienia też są
użyteczne, a pięć jest najlepszym wynikiem. Wyniki całej listy oceniamy osobno
od wyniku kombinacji na pierwszym miejscu.

Gotowa lista na **2026-09-19**: [Excel — 1000 kombinacji](artifacts/set_overlap/ranking1000.xlsx)
lub [CSV](artifacts/set_overlap/ranking1000.csv). Pierwsze miejsce zajmuje
`3,12,18,40,45`. Jest to ranking preferencji modelu, nie potwierdzona przewaga
prognostyczna; wynik testu podano niżej.

Każda kombinacja zawiera pięć różnych liczb z obowiązującej puli. Lista nie
zawiera duplikatów ani pełnych zestawów, które wystąpiły już w znanej historii.
Tożsamość zestawu sprawdzana jest po jego pięciu liczbach, także między pulami
38, 40, 42 i 45. Dwa historyczne powtórzenia pozostają w danych; jeśli znany już
zestaw pojawi się ponownie, wykluczenie uniemożliwi jego dokładne trafienie.

## Co uczy się i wybiera

Jedna sieć ocenia kandydatów na podstawie całego zbioru wcześniejszych datowanych
losowań, daty prognozy i puli liczb. Wspólny encoder historii oraz funkcja oceny
kandydata uczą się razem. Ostatnie losowanie jest zwykłym elementem historii;
nie stanowi osobnego punktu startowego do przekształcenia w kolejną kombinację.
Daty i historyczne pule są cechami rekordów, a przestawienie ich kolejności
przechowywania nie zmienia kontekstu. Szczegóły wspólnej architektury opisano
w [SET_MODEL.md](SET_MODEL.md); zapisany tam cel indeksowy i wyniki są wcześniejsze.

Nowa punktacja zależy od liczby wspólnych liczb:

| Wspólne liczby | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Punkty | 0 | 1 | 3 | 20 | 60 | 100 |

To jawne **początkowe założenie o wartości trafień**, a nie wyuczone lub
potwierdzone empirycznie wagi. Można je zmienić przez
`--hit-points 0 1 3 20 60 100`. Trening maksymalizuje średnią nagrodę kandydatów
ważoną preferencjami softmax, z regularyzacją. Odległość indeksów nie jest już
stratą tego celu. Indeksy nadal służą do kodowania kombinacji i jako cechy,
a dawny kierunek i punkty indeksowe pozostają diagnostyką raportu.

W krótkim treningu na każdy historyczny prefiks przypada **64 kandydatów**.
Przy ocenie całej listy i prognozie generator tworzy **4096 kandydatów** bez
znajomości odpowiedzi. Sieć ocenia ich i zachowuje 1000 najwyżej ocenionych.
To skończona próbka przestrzeni, nie przeszukanie wszystkich `C(N,5)` zestawów.
Generator używa siatki indeksów, próbek pseudolosowych oraz punktów przy
historycznej średniej i medianie indeksu; odpowiedź nie jest dopisywana do listy.

Walidacja chronologiczna wybiera konfigurację według punktów za **najlepszy
zestaw z całej listy** (`mean_best_overlap_points`). Sam gradient treningowy
uczy jednak oceny pojedynczego kandydata. Nie optymalizuje bezpośrednio
różnorodności ani wspólnego pokrycia przestrzeni przez 1000 zestawów. Unikalność
pełnych zestawów nie oznacza, że nie będą one bardzo podobne do siebie.
Oceny i pozycje w rankingu nie są skalibrowanymi prawdopodobieństwami wygranej.

## Przygotowanie i krótki trening

Samo `venv/bin/python set_model.py` sprawdza dane i zapisuje plan do
`artifacts/set_overlap/preparation.json`; **nie uruchamia treningu**.
Aby utrzymać wcześniejszy test obejmujący dokładnie 362 losowania, użyj dat:

```bash
venv/bin/python set_model.py \
  --test-start-date 2019-09-21 --test-end-date 2026-09-05
```

Krótki przebieg na jednym wątku CPU, obejmujący walidację, test i końcowy ranking:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
venv/bin/python set_model.py --objective overlap --output artifacts/set_overlap \
  --train --candidates 64 --max-iter 30 --max-seconds 5 \
  --tickets 1000 --proposal-count 4096 \
  --test-start-date 2019-09-21 --test-end-date 2026-09-05
```

Dwa warianty sieci w dwóch podziałach walidacyjnych oraz dopasowania przed testem
i na końcu dają sześć optymalizacji. Limit pięciu sekund dotyczy **każdego
optymalizatora**, nie całego procesu. Łączny budżet optymalizacji wynosi 30 s;
odczyt danych, przygotowanie i ocena rankingów zajmują dodatkowy czas. Rozpoczęte
obliczenie funkcji celu kończy się przed zatrzymaniem. Limit 30 iteracji może
zatrzymać uczenie wcześniej. Jeden wątek może nadal intensywnie używać jednego
rdzenia. Stan zbieżności każdego dopasowania jest zapisany w raporcie.

Historia zawiera obecnie 1809 obserwacji. Wynik z 2026-09-12 jest poza wskazanym
testem i trafia dopiero do końcowego dopasowania. Test zachowuje zakres od
2019-09-21 do 2026-09-05. Prognoza po końcowym dopasowaniu dotyczy 2026-09-19,
czyli siedmiu dni po ostatnim rekordzie; nie jest to data wyznaczona względem
dzisiejszego dnia. Można ją jawnie zmienić przez `--next-date`.

## Jak czytać wynik całej listy

Główna ocena to `portfolio_test` w raporcie i `portfolio_backtest.csv`. Dla
każdego losowania podają najlepsze trafienie wśród 1000 zestawów, trafienia
pierwszego zestawu oraz liczbę zestawów z dokładnie 3, 4 i 5 wspólnymi liczbami.
Podsumowanie podaje odsetek losowań z choć jednym trafieniem 3+, 4+ oraz 5.
Pole `test` i plik `backtest.csv` opisują pomocniczy wybór jednego kandydata
z mniejszej listy używanej do treningu; nie są wynikiem całego rankingu ani
wynikiem jego pierwszego miejsca.

Duża lista sama z siebie zwiększa szansę trafienia. Dla **1000 różnych,
jednostajnie losowanych zestawów z pełnej puli 1–45**, bez wykluczeń historycznych:

| Zdarzenie w jednym losowaniu | Prawdopodobieństwo |
| --- | ---: |
| Co najmniej jeden zestaw z 3+ trafieniami | 99,86023854% |
| Co najmniej jeden zestaw z 4+ trafieniami | 15,17651537% |
| Jeden zestaw z 5 trafieniami | 0,0818492% |

Wyniki te pochodzą z kombinatoryki. Dla ustalonego rzeczywistego zestawu liczba
kombinacji z dokładnie `h` trafieniami wynosi `C(5,h) × C(N−5,5−h)`. Jeśli `G`
z `M` dostępnych kombinacji spełnia próg trafienia, to dla `K` różnych losowych
zestawów szansa co najmniej jednego sukcesu wynosi:

```text
P(co najmniej jeden sukces) = 1 − C(M−G, K) / C(M, K)
```

Historyczny punkt odniesienia obliczamy oddzielnie dla każdej daty, z właściwą
pulą i dokładnie tymi samymi wykluczeniami wcześniejszych pełnych kombinacji.
Usuwamy z liczników odpowiednie zestawy według ich przecięcia z rzeczywistym
wynikiem, a następnie stosujemy powyższy wzór. Suma prawdopodobieństw daje
oczekiwaną liczbę udanych losowań w teście. To analityczny punkt odniesienia,
nie dodatkowo wytrenowany model ani pojedynczy losowy eksperyment. Tabela dla
pełnej puli 45 nie zastępuje go w teście obejmującym różne historyczne pule.

Przy 64 kandydatach treningowych przykłady czterech i pięciu trafień są rzadkie;
pełnych trafień może nie być wcale. Wysoka nagroda nie tworzy brakujących
przykładów. Częste trafienie 3+ przy 1000 zestawach także samo w sobie nie
dowodzi przewagi. Okres testowy był już wielokrotnie oglądany przy wcześniejszych
modelach, więc wyniki pozostają eksploracyjne. Potwierdzenie przewagi wymaga
nowych obserwacji; ten przebieg nie gwarantuje skuteczności ani braku przeuczenia.

## Wynik krótkiego pomiaru

Wykonano powyższy krótki przebieg na 1809 obserwacjach, z niezmienionym testem
362 dat od 2019-09-21 do 2026-09-05. Cały proces trwał **35,158 s**,
zużył 34,601 s czasu użytkownika CPU i osiągnął około **314,34 MiB** pamięci.
Biblioteki numeryczne korzystały z jednego wątku; proces miał priorytet
`nice 10` i zewnętrzny limit 90 s, którego nie osiągnął. To pomiar konkretnego
uruchomienia, nie gwarancja czasu na innym sprzęcie.

Sześć optymalizacji zajęło łącznie 7,106 s. Wszystkie zatrzymały się na limicie
30 iteracji i **żadna nie zgłosiła zbieżności**. Wybrany wariant ma encoder
8-wymiarowy, 16 neuronów warstwy oceniającej i **1976 uczonych parametrów**.
Ocena każdej daty używała 1000 zestawów wybranych spośród 4096 propozycji.

| Zdarzenie wśród 1000 zestawów | Model: liczba losowań i odsetek | Losowy ranking: oczekiwana liczba i odsetek |
| --- | ---: | ---: |
| Co najmniej jeden zestaw z 3+ trafieniami | 350 / 362 — 96,685% | 361,849 — 99,958% |
| Co najmniej jeden zestaw z 4+ trafieniami | 68 / 362 — 18,785% | 73,739 — 20,370% |
| Zestaw z 5 trafieniami | 0 / 362 — 0% | 0,452 — 0,125% |

Najlepszy zestaw miał dokładnie 2 trafienia w 12 losowaniach, 3 w 282,
4 w 68 i 5 w żadnym. Średnia punktacja najlepszego zestawu wyniosła 26,950/100.
To punkty według zadanej tabeli nagród, nie procent poprawnych prognoz.

**Ten przebieg nie wykazał przewagi nad losowym rankingiem.** Wyniki 3+ i 4+
były niższe od właściwych historycznych wartości oczekiwanych. Nie należy
porównywać testowych 18,785% z ogólnym 15,177% dla puli 45: test obejmuje także
mniejsze pule, więc jego losowy punkt odniesienia dla 4+ wynosi 20,370%.
Krótki trening, rzadkie przykłady 4/5 oraz brak bezpośredniej optymalizacji
pokrycia całej listy ograniczają obecną wersję. Dłuższy trening sam w sobie
nie gwarantuje poprawy.

Wyniki i pomiar zasobów są zapisane w
[report.json](artifacts/set_overlap/report.json), a każda lista testowa jest
podsumowana w [portfolio_backtest.csv](artifacts/set_overlap/portfolio_backtest.csv).
Końcowy model uwzględnia potwierdzony wynik z 2026-09-12 i tworzy ranking na
2026-09-19. Pierwsza kombinacja `3,12,18,40,45` ma indeks 327235; jej miejsce
w rankingu to 1.

Przeszły **82 testy** w 0,880 s czasu samych testów. Sprawdzono także gotowe
1000 wierszy: pozycje, unikalność, pięć różnych legalnych liczb i wykluczenia
historyczne. Ponownie wygenerowana lista zgadza się z zapisanym modelem;
odtworzono też cztery wiersze testowe z różnych historycznych pul.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
MPLCONFIGDIR=/tmp/z-numbers-matplotlib venv/bin/python -m unittest -v \
  test_model test_spline_network test_scoring test_direction \
  test_set_data test_set_network test_set_pipeline test_overlap_scoring test_portfolio
```

Testy używają małych przykładów syntetycznych; to polecenie nie uruchamia
pełnego treningu na rzeczywistej historii.

## Pliki

Nowy przebieg zapisuje pliki w `artifacts/set_overlap/`:

- `preparation.json`: plan, dane, daty, cel i budżet; sam ten plik nie potwierdza treningu.
- `report.json`: wyniki walidacji, `portfolio_test`, punkty odniesienia i stan optymalizatorów.
- `portfolio_backtest.csv`: wynik każdej testowej listy 1000 zestawów.
- `ranking1000.csv`: prognoza uporządkowana w kolumnie `position` od 1 do 1000.
- `ranking1000.xlsx`: eksport gotowego rankingu do Excela z tego przebiegu.
- `next_candidates.csv`: ta sama końcowa lista z ocenami sieci.
- `evaluation_model.joblib`: model wyuczony wyłącznie przed testem.
- `model.joblib`: model końcowy wyuczony na całej dostępnej historii.
- `backtest.csv`: pomocnicze wyniki pojedynczych prognoz z mniejszej listy.

Kolumna `rank` w CSV jest indeksem kombinacji; **miejscem w rankingu jest
`position`**. Poprzednie raporty pozostają w `artifacts/set_model/` i `artifacts/`.
Powtórne uruchomienie z tym samym `--output` zastępuje pliki w danym katalogu.
Wyniki wcześniejszego celu indeksowego pozostają opisane w `SET_MODEL.md`.
