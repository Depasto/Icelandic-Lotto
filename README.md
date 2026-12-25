# Z_Numbers — modele neuronowe kombinacji

[Pokrycie wyników 3+, 4+ i 5/5 w grze 5 z 45](COVER45.md) opisuje osobną
listę 1000 piątek. Każdy z 1 221 759 wyników daje na tej liście co najmniej
trzy trafienia w jednej piątce. [Arkusz do sprawdzenia wyniku](artifacts/set_cover45/ranking.xlsx)
pozwala wpisać własne pięć liczb. Listę odtwarza `venv/bin/python cover45_experiment.py`.

[Porównanie czterech rankingów 1000 piątek](JOINT.md) sprawdza,
czy ocena relacji wewnątrz piątki pomaga uzyskać co najmniej cztery
trafienia. [Excel z wynikami i listami](artifacts/set_joint/ranking.xlsx)
obejmuje sieć z filtrem i bez niego, poprzednią sieć i równe szanse.
Polecenie `venv/bin/python joint_experiment.py --workers 3` odtwarza porównanie.

[Test 6 i 21 neuronów oraz wyciszania cech](CAPACITY.md) sprawdza,
jak modele odtwarzają znane reguły ukryte w sztucznych historiach.
[Interaktywny wykres](artifacts/set_capacity/gates.html) pozwala porównać
wagę używaną przez generator z wagą wyliczoną przez sieć. To osobny
eksperyment, który nie zmienia opublikowanych list 1000 piątek.

[Nowy ranking i analiza zmian w losowaniach](PREFIX.md) opisują wyniki dla
pierwszych 10, 50, 100 i wszystkich 1000 piątek. Polecenie
`venv/bin/python prefix_experiment.py --workers 3` odtwarza test i zapisuje
[Excel z obiema listami](artifacts/set_prefix/ranking.xlsx).
Pierwsze 100 pozycji można pobrać osobno dla [wariantu równych szans](artifacts/set_prefix/uniform_top100.csv)
i [sieci](artifacts/set_prefix/compact_top100.csv). Polecenie
`venv/bin/python draw_stability.py` sprawdza zmiany w historii losowań.

Porównanie [ośmiu cech i opcjonalnego przedziału indeksu](COMPACT.md)
można odtworzyć poleceniem `venv/bin/python compact_experiment.py --workers 3`.
[Pierwotny Excel](artifacts/set_compact/ranking.xlsx) oraz
[lista wybrana w walidacji](artifacts/set_compact/ranking1000.csv)
zachowują kolejność sprzed zmiany.

[Warstwa bramek](GATED.md) dobiera mnożniki 11 cech do stanu historii
przed losowaniem. [Porównanie i rankingi](artifacts/set_gated/next_ranking.xlsx)
pokazują wynik nowej warstwy oraz wybór walidacji. Polecenie
`venv/bin/python gated_experiment.py --threads 4` uczy warstwę, sprawdza
cztery warianty i zapisuje modele w `artifacts/set_gated/`.

[SHARED.md](SHARED.md) opisuje algorytm, gradient, sprawdzanie przeuczenia,
testy syntetyczne i rachunek dla liczby 45. Polecenie `venv/bin/python shared_experiment.py`
sprawdza dane i zapisuje plan w `artifacts/set_shared/`. Flaga `--train`
uruchamia trening, porównanie i zapis rankingów.

[Badanie kierunku i przedziału indeksu](DIRECTION_CHECK.md) porównuje
14 wariantów. [Excel z wynikami](artifacts/set_direction/wyniki.xlsx)
zawiera także wpływ usunięcia każdej cechy oraz ranking z estymatorem przedziału.

[INVERSION.md](INVERSION.md) pokazuje, w jakich warunkach każda z 11 cech
pomaga, kiedy dwie cechy przesuwają oceny liczb w przeciwnych kierunkach
i co zmienia odwrócenie wpływu cechy. [Arkusz diagnostyczny](artifacts/set_inversion/diagnostics.xlsx)
obejmuje wszystkie 55 par. Polecenie `venv/bin/python feature_inversion.py --threads 4`
odtwarza porównanie bez zmiany zapisanego rankingu.

[RELATIONAL.md](RELATIONAL.md) opisuje wcześniejszą sieć relacyjną.
[HYBRID.md](HYBRID.md) zachowuje wcześniejszy generator bez uwagi
między losowaniami, [RANKING.md](RANKING.md) poprzedni model oceniania kandydatów
za wspólne liczby, a [SET_MODEL.md](SET_MODEL.md) cel kierunku i odległości indeksu.
Poniższy opis dotyczy wersji splajnowej. Zapisane wyniki starszych modeli nie
są wynikami aktualnego eksperymentu.

Model uczy się jednej funkcji czasu na całej dostępnej historii. Jej lokalne
odcinki mają trzy stany: **rośnie**, **spada**, **stała**. Nie ma wejścia z ostatnich
16 losowań ani oddzielnego modelu dla każdego odcinka.

## Uruchomienie

```bash
venv/bin/python model.py
venv/bin/python -m unittest -v test_model test_spline_network test_scoring test_direction
```

Zależności: `python -m pip install -r requirements-model.txt`.
W środowisku bez zapisu do konfiguracji Matplotlib:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/z-numbers-matplotlib venv/bin/python model.py
```

Domyślne dane to wszystkie pliki XLSX z `tylkoexcel`, także podfoldery.
Pierwsza kolumna zawiera datę, druga pięć liczb oddzielonych przecinkami.
Opcje: `--data`, `--output`, `--ranges`, `--seed`, `--next-date RRRR-MM-DD`,
`--direction-points 20`, `--value-points 80`.
Opcja `--maximum 45` jawnie wyłącza historyczne zakresy i wymusza jeden zakres;
nie należy jej używać do zwykłego treningu tych danych.

## Konstrukcja funkcji

Na każdym odcinku:

```text
F(t) = F(t_i) + s_i * (t - t_i)

s_i > 0  → rośnie
s_i < 0  → spada
s_i = 0  → stała
```

Każdy odcinek rozpoczyna się na końcu poprzedniego. Wartość funkcji jest ciągła.
Nachylenie może zmieniać się skokowo: ostre przejście nie jest automatycznie błędem.
Pierwsza pochodna wewnątrz odcinka jest jego nachyleniem. Na połączeniu program
zwraca pochodną prawostronną. Druga pochodna wewnątrz odcinka wynosi zero;
na połączeniu ze zmianą nachylenia klasyczna druga pochodna nie istnieje.
Nie traktujemy takiego skoku jako zwykłej skończonej drugiej pochodnej.

Sieć w `spline_network.py` uczy kontekst nachylenia z kilku poziomów:

1. Wspólny poziom początkowy i globalne nachylenie.
2. Szerokie korekty z naturalnych splajnów kubicznych o 4 węzłach.
3. Dokładniejsze korekty o 8 i 16 węzłach.
4. Opcjonalne składowe okresowe do powtarzalnych układów wzrostu i spadku.

Każda gałąź kontekstu zawiera cztery neurony `tanh` z uczonymi wagami, biasami
oraz wagami wyjściowymi. Ich wspólny wynik `z_i` przechodzi przez regułę:

```text
slope_i = ReLU(z_i - próg) - ReLU(-z_i - próg)
```

Daje ona dodatnie nachylenie, ujemne nachylenie albo **dokładnie zero** w strefie
stałości. Domyślny próg wynosi 0,005 w jednostkach znormalizowanej wartości na
odcinek. Następnie model całkuje te nachylenia i porównuje wynikową funkcję F
z całą historią, uwzględniając kierunek i bliskość wyniku w punktacji opisanej niżej.
Gradient błędu przechodzi przez sumowanie odcinków do wszystkich
gałęzi sieci. Parametry uczone są wspólnie metodą L-BFGS-B.

W tej wersji granice odcinków leżą na siatce co 7 dni od pierwszej obserwacji.
Sieć uczy nachylenia i stany tych odcinków; nie uczy dowolnych położeń granic.
Kolejne odcinki tego samego stanu tworzą dłuższe fazy. Czas wynika z dat, więc
brakujące tygodnie nie zostają ściśnięte do jednej obserwacji.

Kara L2 jest mocniejsza dla drobnych korekt niż dla szerokich. Dodatkowa kara
ogranicza zmienność nachylenia części nieokresowej. **Nie obejmuje składowych
okresowych**, które mogą odtworzyć regularne ostre zmiany. Kandydatów na okresy
szuka się wyłącznie w aktualnej części treningowej. Walidacja wybiera wariant
bez składowych okresowych albo z maksymalnie trzema. Wykryty okres jest hipotezą,
a nie potwierdzonym prawem losowań.

Test syntetyczny sprawdza, że model uczony na `7,9,7,9…` przewiduje dalszą
oscylację zamiast samej średniej 8. Oddzielny test wymaga dokładnie zerowych
nachyleń dla stałego szeregu 8. Są też testy gradientów, ciągłości połączeń,
reguły liniowej każdego odcinka, całkowania i zapisu modelu.

## Historyczne zakresy i kombinacje

Harmonogram `number_ranges.json` używa podanych przez użytkownika dat pierwszych
losowań w nowych zakresach:

| Od pierwszego losowania | Zakres |
| --- | --- |
| listopad 1986, dzień nieustalony | 1–32 |
| 1988-09-10 | 1–38 |
| 2008-05-17 | 1–40 |
| 2022-07-02 | 1–42 |
| 2025-05-24 | 1–45 |

Daty pierwszych losowań różnią się od dat wejścia zasad: dla zmiany 40 → 42
przepisy obowiązywały od 2022-06-26 ([historyczny dokument](https://files.reglugerd.is/pdf/1170-2012/d/2022-06-26)),
a zmianę 42 → 45 organizator ogłosił 2025-05-18
([komunikat](https://games.lotto.is/um-okkur/frett/18-5-2025-lotto-breytist-i-ur-5-42-i-5-45)).
Dzień `1986-11-01` w konfiguracji jest znacznikiem miesiąca, a nie ustaloną datą
pierwszego losowania. Wiersze z listopada 1986 zostaną zatrzymane do wyjaśnienia
dokładnego dnia. Nie dotyczy to obecnych danych z lat 1992–2026.

Kombinacja to pięć różnych liczb. Sortowanie usuwa znaczenie kolejności.
W okresie z pulą N liczbowy indeks kombinacji ma zakres `0 … C(N,5)-1`.
Cel uczenia wynosi `indeks / (C(N,5)-1)`, więc w każdym okresie mieści się w 0–1.
Po prognozie wynik przeliczany jest na indeks według zakresu dla daty prognozy.
Zaokrąglenie i ograniczenie do dostępnego zakresu następują dopiero przy
zamianie funkcji na pięć liczb. Surowa funkcja nie jest przycinana na wykresie.

Ta sama kombinacja ma inny indeks dla N=40 niż dla N=45. Dlatego zakaz powtórzeń
sprawdza tożsamość pięciu liczb i przekodowuje wykorzystane zestawy do zakresu
prognozy. Zajęty indeks zastępowany jest najbliższym wolnym. Przy remisie
wybierany jest mniejszy. Zakaz ponownego wystąpienia kombinacji jest regułą
użytkownika. Nowe pliki ujawniły dwie kombinacje występujące po dwa razy.
Zgodnie z decyzją użytkownika zachowujemy wszystkie takie obserwacje w treningu,
ale zakaz powtórzeń w prognozach pozostaje. Takich ponownych wystąpień model
nie może trafić dokładnie. Nietrafiona prognoza nie jest faktycznym losowaniem.

## Trening, test i interpretacja

W folderze jest 1809 obserwacji: 854 z zakresu 1–38, 737 z 1–40, 151 z 1–42
i 67 z 1–45. Pierwsza data to 1992-01-04, ostatnia 2026-09-12. Największa przerwa
to 21 dni. Dwie różne kombinacje występują po dwa razy; pozostałe są unikalne.
Powtórzenia to `{2,17,18,20,24}` (2001-02-10 i 2011-12-10) oraz
`{1,7,10,14,38}` (2012-07-21 i 2024-05-04).

Wynik `1,3,9,19,45` z 2026-09-12, z datą potwierdzoną przez użytkownika,
dopisano w `tylkoexcel/uzupelnienia_uzytkownika.xlsx`. Wszystkie wcześniejsze
rekordy zachowano. Poniższe zapisane wyniki treningu i testu dotyczą wcześniejszych
1808 obserwacji do 2026-09-05; po dopisaniu wyniku nie uruchamiano treningu.

Końcowe 20% obserwacji stanowi test. Wcześniejsze 80% służy do uczenia i trzech
chronologicznych podziałów walidacyjnych. Węzły, skala czasu i kandydaci na
okresy wynikają tylko z treningu w danym podziale. W teście funkcja pozostaje
zamrożona i jest ekstrapolowana na kolejne daty. Wykluczanie wykorzystanych
kombinacji i punkty odniesienia korzystają z faktycznych wcześniejszych wyników.

Wybór parametrów maksymalizuje średnią punktację na walidacji. Raport osobno
podaje liczbę trafionych liczb, pełne trafienia, wyniki według zakresu i wartości
oczekiwane dla losowego wyboru z właściwej puli. Mały błąd indeksu nie gwarantuje
trafienia podobnego zestawu liczb. Normalizacja nie dowodzi, że dynamika jest
identyczna we wszystkich historycznych zakresach.

Po zakończeniu testu wybrana architektura uczy się ponownie na całej historii.
Wykres tej funkcji opisuje dopasowanie, a nie niezależny wynik prognostyczny.
Ostatni okres danych był już oglądany przy wcześniejszych modelach; potwierdzenie
skuteczności wymaga nowych obserwacji. Złożona funkcja może opisywać historię,
nie będąc zdolna przewidywać losowych przyszłych wyników.

Zapisany podział dla 1808 obserwacji to 1446 przed testem oraz 362 testowe, od 2019-09-21.
Nie należy bezpośrednio porównywać tego wyniku ze starym testem na 80 obserwacjach.
Surowa prognoza przed przycięciem, ostrzeżenia optymalizatora, punkty i metryki
kierunku są zapisywane w raporcie. Każdy punkt odniesienia oceniany jest na tych
samych datach i według tych samych reguł.

## Punktacja: kierunek i trafienie wyniku

Wynik przebiegu na 1808 obserwacjach (seed 42; test: 362 obserwacje):

| Metoda | Punkty / 100 | Poprawny kierunek względem ostatniego wyniku |
| --- | ---: | ---: |
| Sieć | 58,89 | 58,29% (211/362) |
| Średnia historyczna | 74,77 | 71,55% |
| Mediana historyczna | 74,84 | 71,82% |

Dokładnych trafień sieci: 0. Kierunek samej krzywej: 45,58% (165/362),
raportowany osobno. Wszystkie dopasowania w tym przebiegu osiągnęły kryterium
zbieżności optymalizatora przy limicie 5000 iteracji. Sieć nie wykazuje przewagi
nad prostymi punktami odniesienia.

Domyślnie maksymalnie 100 punktów za prognozę:

```text
M = C(N,5)                         # liczba kombinacji w zakresie 1–N
E = abs(indeks_prognozy - indeks_wyniku) / M
punkty = 20 * poprawny_kierunek + 80 * (1 - E)
```

Kierunek w tej punktacji jest porównaniem prognozy z ostatnim rzeczywistym
wynikiem na skali 0–1. To gwarantuje, że dokładne trafienie daje 100 punktów.
Im większy błąd indeksu, tym mniej punktów za wartość; za poprawny kierunek
przyznawana jest oddzielna premia. Wagi można zmieniać argumentami CLI.

| Pula | Liczba kombinacji M |
| --- | ---: |
| 1–38 | 501 942 |
| 1–40 | 658 008 |
| 1–42 | 850 668 |
| 1–45 | 1 221 759 |

Są to kombinacje bez znaczenia kolejności. Punktacja nie odejmuje liczb
powstałych przez sklejenie cyfr. Odejmowane są jednoznaczne indeksy kombinacji,
a odległość dzielona jest przez właściwe M. Cel sieci pozostaje na skali
`indeks/(M-1)`; strata odległości ma dodatkowy mnożnik `(M-1)/M`.

Dokładny bonus za poprawny znak i zaokrąglanie indeksu nie mają użytecznego
gradientu. Dlatego trening minimalizuje gładkie przybliżenie utraty punktów:
znormalizowany błąd bezwzględny oraz karę `1-sigmoid(znak_rzeczywisty *
(prognoza-poprzedni_wynik)/0.05)`. Pierwsza obserwacja nie ma etykiety kierunku.
Do wyboru parametrów i raportu używane są już dokładne punkty, po odkodowaniu
prognozy i wykluczeniu historycznych kombinacji. Nie jest to uczenie ze
wzmocnieniem. Obie składowe uczą się wspólnie z gradientu.

Domyślna prognoza dotyczy daty 7 dni po ostatniej obserwacji, a nie automatycznie
najbliższego przyszłego losowania względem dzisiejszej daty. Przy obecnych danych
jest to 2026-09-19. Zachowane artefakty sprzed aktualizacji zawierają prognozę na
2026-09-12. Parametr `--next-date` pozwala wskazać inną późniejszą datę.

## Wyniki i dostęp do funkcji

Trafność samego kierunku można odtworzyć poleceniem:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 venv/bin/python evaluate_direction.py --thresholds 0
```

Raport `direction_report.json` i tabela `direction_backtest.csv` podają dwa
odrębne kierunki: końcowej prognozy względem ostatniego rzeczywistego wyniku
(używany w punktacji) oraz `F(t)-F(t_poprzednie)` samej krzywej. Wielkość błędu
nie wpływa na samą trafność kierunku. Wskazanie stałości przy rzeczywistej zmianie
jest błędem. Skrypt odtwarza model wyłącznie na danych sprzed testu i weryfikuje
zgodność z zapisanymi prognozami; nie używa do oceny sieci ponownie wyuczonej na
całej historii. Progi podobieństwa są opcjonalne, domyślne kryterium punktacji
kierunku ma próg zero.

- `artifacts/model.joblib`: wyuczona sieć i dane potrzebne do odkodowania prognozy.
- `artifacts/function.json`: jawna definicja funkcji, reguły i wszystkie wyuczone wagi.
- `artifacts/segments.csv`: każdy odcinek, stan, nachylenie oraz wyraz wolny w `y=ax+b`.
- `artifacts/function.csv`: wartości funkcji, pochodne, stany, całka i składowe.
- `artifacts/function.png`: funkcja na całej historii, składowe, nachylenia, stany i całka.
- `artifacts/report.json`, `backtest.csv`, `backtest.png`: oddzielna ocena prognostyczna.

```python
import joblib
import pandas as pd
from model import predict_next

bundle = joblib.load('artifacts/model.joblib')
f = bundle['model']
t = pd.Timestamp('2026-09-12').toordinal()
print(f.predict([t]))       # jedna funkcja F(t)
print(f.derivative([t]))    # nachylenie / dzień, na łączeniu prawostronne
print(f.states([t]))        # +1 wzrost, -1 spadek, 0 stałość
print(f.integral(f.origin_, t))
print(predict_next(bundle)) # pięć liczb z właściwego zakresu, bez powtórzeń
```

Rozkład na składowe w CSV pokazuje kolejne poprawki do funkcji po dodaniu każdej
gałęzi; ich suma odtwarza F. Z powodu nieliniowej reguły stałości nie jest to
jedyny możliwy sposób przypisania wkładu poszczególnym gałęziom.

Wyniki są zastępowane przy kolejnym uruchomieniu z tym samym katalogiem wyjścia.
Poprzednie wersje wyników zachowano w podkatalogach `artifacts/random_forest`,
`artifacts/mlp_fixed_45`, `artifacts/mlp_historical_ranges` oraz
`artifacts/three_states_399_draws`.
