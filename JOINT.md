# Ocena całych piątek w rankingu 1000

[Skoroszyt](artifacts/set_joint/ranking.xlsx) zawiera porównanie czterech
metod, stan filtra i listy 1000 zestawów. To odtworzenie prognozy na
19.09.2026 po ostatnim wpisie z 12.09.2026. Lista główna nadal zakłada
równe szanse. Porównanie zachowuje wcześniejsze pliki.

| Lista | Jak określa wagę możliwego wyniku |
|---|---|
| [Równe szanse](artifacts/set_joint/uniform_ranking.csv) | Każdy legalny wynik ma jednakową wagę. |
| [Sieć 8 cech](artifacts/set_joint/compact_ranking.csv) | [Poprzednia sieć](COMPACT.md) sumuje oceny pięciu liczb. |
| [Piątki bez filtra](artifacts/set_joint/raw6_ranking.csv) | Sześć neuronów dostosowuje wagi czterech cech zestawu do stanu historii. |
| [Piątki z filtrem](artifacts/set_joint/filtered6_ranking.csv) | Każda cecha może zostać wyłączona, mieć stałą wagę lub wagę zależną od kontekstu. |

## Wyniki dla pełnego tysiąca

Liczby oznaczają losowania, w których przynajmniej jedna z 1000 piątek
trafiła co najmniej cztery liczby. Test od 21.09.2019 do 05.09.2026
obejmuje 66 losowań w zakresie 1–45. W kolumnie łącznej liczymy je raz.

| Metoda | Walidacja 1 / 361 | Walidacja 2 / 362 | Test / 362 | 1–45 / 66 | Łącznie / 1085 |
|---|---:|---:|---:|---:|---:|
| Równe szanse | 104 | 77 | 79 | 8 | 260 |
| Sieć 8 cech | 100 | 86 | 83 | 14 | 269 |
| Piątki bez filtra | 94 | 75 | 85 | 11 | 254 |
| Piątki z filtrem | 104 | 77 | 79 | 8 | 260 |

Filtr wyłączył wszystkie cztery cechy w każdym z trzech okresów
i w odtworzonej prognozie. Na wszystkich 1085 datach zwrócił tę samą
listę co równe szanse. W teście wersja bez filtra trafiła 4+ w 53
losowaniach, w których wariant równych szans nie trafił. W przeciwną stronę
było 47 takich dat. W obu wcześniejszych walidacjach wynik był gorszy.
W żadnej z czterech list nie było 5/5 w podgrupie 1–45.

Przy równomiernym rozkładzie rzeczywistych wyników dla list bez filtra
można oczekiwać 265,51 sukcesu 4+ na 1085 dat. Dla wcześniejszej sieci
oczekiwanie wynosi 268,68. Przewaga żadnego modelu nie została potwierdzona.
Te okresy były już wykorzystywane do porównań wcześniejszych wersji.

[Podsumowanie](artifacts/set_joint/summary.csv) obejmuje też pierwsze
1, 10, 50 i 100 miejsc. Dostępne są [wyniki każdej daty](artifacts/set_joint/comparisons.csv),
[porównanie trafień na tych samych datach](artifacts/set_joint/paired.csv),
[tryby cech](artifacts/set_joint/modes.csv) i [wagi przed losowaniami](artifacts/set_joint/weights.csv).
W pliku porównawczym `mean_log_gain` oznacza średni logarytm stosunku
prawdopodobieństwa faktycznego wyniku do jego prawdopodobieństwa
przy równych szansach.

## Od treningu do listy

1. Uczymy model na poprzedzających dany okres losowaniach.
   [Zadanie treningowe](CAPACITY.md) polega na wskazaniu rzeczywistej piątki
   pośród 31 innych propozycji. Wewnętrzna walidacja decyduje osobno
   dla każdej cechy o jej trybie. Wykorzystujemy pierwsze ziarna drugiej
   serii testów, 9400 dla propozycji treningowych i 142 dla sieci.
2. Przed kolejnym losowaniem [model](capacity_model.py) wyznacza cztery
   wagi. Dotyczą sąsiadujących par, równoodległych trójek, częstości
   współwystępowania par w historii oraz ważonej częstości liczb.
   [Filtr](capacity_silence.py) zmniejsza wpływ słabych sygnałów. Przy
   wyłączeniu wszystkich cech otrzymujemy dokładnie listę równych szans,
   łącznie z kolejnością rozstrzygania remisów.
3. [Obliczamy](joint_distribution.py) wynik każdej możliwej piątki jako
   sumę iloczynów jej cech i wag. Stosujemy funkcję softmax po wszystkich
   legalnych wynikach. Przy zakresie 1–45 jest ich 1 221 759.
   Takie rozszerzenie ocen z treningu na 32 opcjach na całą przestrzeń
   jest założeniem modelu. Test pozwala sprawdzić jego użyteczność.
4. W teście [generator](joint_experiment.py) tworzy te same 4096 różnych
   propozycji dla każdej z czterech metod. Wyklucza wcześniej wylosowane
   pełne piątki. Prawdziwy wynik nie jest wstawiany do propozycji.
   Historyczna piątka pozostaje możliwym wynikiem losowania.
5. Dla każdej propozycji liczymy masę prawdopodobieństwa wyników, które
   dają jej co najmniej cztery trafienia. Przy 1–45 jest to sama piątka
   oraz 200 zamian jednej liczby. [Algorytm zachłanny](weighted_selection.py)
   wybiera propozycję o największej masie i usuwa pokryte już wyniki
   z kolejnych obliczeń. Powtarza to do 1000 zestawów. [Kolejność](PREFIX.md)
   pierwszej setki uwzględnia dodatkowo pokrycie 3+.
6. Po ustaleniu wszystkich list sprawdzamy wynik. Każda data daje najwyżej
   jeden sukces dla danego progu. Dopiero wtedy uzupełniamy historię.
   W czasie ocenianego okresu parametry sieci i tryby cech pozostają stałe.
   Ich wejścia i kontekst zmieniają się po każdym losowaniu.

## Odtworzenie

```bash
venv/bin/python joint_experiment.py --workers 3
venv/bin/python -m unittest discover
```

Wariant z `--workers 1` uruchamia okresy kolejno. Zapisany model można
odczytać przez `joblib.load("artifacts/set_joint/model.joblib")` i przekazać
wraz z datą do `joint_experiment.next_rankings(bundle, date)`.
Wybranie późniejszej daty nie uzupełnia brakujących wyników.
