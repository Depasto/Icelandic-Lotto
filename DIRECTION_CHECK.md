# Czy informacja o kierunku i przewidywanym zakresie indeksu pomaga

[Arkusz wyników](artifacts/set_direction/wyniki.xlsx) zawiera porównanie 14 metod,
ocenę 11 podstawowych cech, przedziały indeksu i listę badawczą na 19.09.2026.
To data tydzień po ostatnim wpisie z plików. Główny ranking w `set_shared`
pozostaje bez zmian.

## Podział danych

| Okres | Daty | Liczba losowań |
|---|---|---:|
| Walidacja 1 | 12.11.2005 – 06.10.2012 | 361 |
| Walidacja 2 | 13.10.2012 – 14.09.2019 | 362 |
| Test | 21.09.2019 – 05.09.2026 | 362 |
| W tym 1–45 | 24.05.2025 – 05.09.2026 | 66 |

Przed każdym okresem [sieć z bramkami](GATED.md) uczy się na wcześniejszych
wynikach. Sieć bazowa wykonuje jeden krok optymalizatora w każdym dopasowaniu,
tak jak w poprzednim badaniu rzeczywistej historii. Bramki są uczone do zbieżności.
Przed każdą datą aktualizuję stan z wcześniejszych wyników. Każda metoda
wybiera 1000 różnych zestawów z tej samej puli 4096 propozycji spoza historii.
Próg 4+ oznacza przynajmniej jeden zestaw z czterema lub pięcioma trafieniami.
Na 1085 dat składają się obie walidacje i test. Warianty powstały po obejrzeniu
wyników historycznych. Suma trzech okresów jest opisowa.

## Co daje poprzedni kierunek

Różnicę obliczam między dwoma ostatnimi znanymi indeksami, każdy w skali 0–1
z właściwego zakresu. Przy remisie zostawiam wariant z bramkami. Wyłączenie
ekspozycji po wzroście dało 78 trafień 4+ w teście wobec 73 dla bramek
oraz 75 przy stale wyłączonej ekspozycji. Przełączenie po wzroście całej
metody na podstawową sieć podniosło wynik do 85. Sama sieć uzyskała 81.
Przełączenie zyskało 21 i straciło 17 dat. W dwóch wcześniejszych okresach
przełączenie i sama sieć uzyskały po 168 sukcesów.

W osobnym porównaniu usunąłem samą różnicę indeksów, zachowując jej znak.
W kolejnym usunąłem oba pola. Kolumny są zerowane przed uczeniem i prognozą,
również we wszystkich dopasowaniach wewnętrznych. Inne informacje o historii
nadal są dostępne. Wariant z samym znakiem miał 83 trafienia 4+ w teście,
a wariant bez obu pól 78. W walidacjach łącznie było odpowiednio 189 i 190.
Przy ocenie samego kierunku kolejnego losowania znak dał 261 poprawnych
prognoz na 362 wobec 259 przy równych szansach.

## Co wnoszą podstawowe cechy

[Ponowne uczenie](feature_refit.py) mierzy różnicę średnich logarytmów
prawdopodobieństwa rzeczywistej piątki między pełnym modelem a modelem bez
jednej kolumny. Dodatnia różnica przemawia za zachowaniem cechy.
W sieci z bramkami ekspozycja miała dodatnią różnicę w każdym okresie.
Surowe wejście ostatniego indeksu i odchylenie częstości w całej historii
miały ujemną różnicę w każdym okresie. W teście różnice były mniejsze
niż dwa błędy standardowe. Inne wejścia mogą zawierać podobne informacje.
Wielkość puli nadal wyznacza legalne liczby i jest dostępna w kontekście bramek.

[Dwie dodatkowe cechy](feature_extensions.py) przetestowałem łącznie.
Czas oczekiwania uwzględnia iloczyn szans niewystąpienia liczby od poprzedniego
trafienia. Dla każdej dostępnej daty czynnik wynosi `1 − 5/N`. Drugie wejście
mierzy różnicę między odchyleniem częstości ważonym z okresem połowicznego
zaniku 52 losowań i odchyleniem z całej dostępnej historii. Skalowanie
uwzględnia współzależność tych dwóch średnich. Sieć z 13 wejściami uzyskała
80 sukcesów wobec 76 przy dwóch zerowych wejściach. W walidacjach uzyskała
179 wobec 189. Zerowe wejścia kontrolują zmianę skali inicjalizacji sieci.

## Jak działa estymator przedziału

[Estymator](rank_interval.py) dzieli wszystkie indeksy od 0 do `C(N,5) − 1`
na dziesięć kolejnych przedziałów o prawie równych rozmiarach. Dla każdej
historycznej daty zapamiętuje, do której dziesiątej trafił wynik i jakie były
przed nim położenie ostatniego indeksu w jednej z czterech ćwiartek oraz
kierunek jego zmiany. Zliczenia są aktualizowane po wyznaczeniu przedziału.

1. Częstość dziesiątej w całej historii wygładzam w stronę równych szans
   z wagą 50 umownych obserwacji. Częstość w danym kontekście wygładzam
   w stronę tej pierwszej oceny z taką samą wagą.
2. Wybieram trzy sąsiednie dziesiąte o największej łącznej masie `a`.
   Przy remisie wybieram najniższy początek. Szerokość około 30% i obie wagi
   wygładzania są założeniami tej próby.
3. Dla każdej liczby i liczę dokładny udział zawierających ją piątek wewnątrz
   przedziału `p_in` i poza nim `p_out`. Dwunasta cecha ma postać
   `(a × p_in + (1 − a) × p_out) / (5/N) − 1`. Przy równych szansach
   daje zero. Sieć zachowuje możliwość wyboru piątek spoza przedziału.

Przedział objął wynik w 104 z 362 dat testowych (28,7%) wobec około 108,6
oczekiwanych przy równych szansach. Estymator przypisywał mu średnio 33,8%.
W zakresie 1–45 trafił 10 razy na 66. Słaba kalibracja ma znaczenie zwłaszcza
przy interpretowaniu kolejnego przedziału. W plikach danych ostatni wynik
to 12.09.2026. Prognoza na następny wpis obejmuje indeksy od 244 351 do
610 878 włącznie i przypisuje im 32,44% wobec bazowych 30%.

## Ile daje sam przedział

| Sieć z 12 wejściami | Walidacja 1 | Walidacja 2 | Test | Łącznie 4+ |
|---|---:|---:|---:|---:|
| Estymator przedziału | 77 | 87 | 88 | 252 |
| Te same wagi, wyzerowana bramka przedziału | 80 | 90 | 90 | 260 |
| Model uczony z zerowym dwunastym wejściem | 95 | 87 | 72 | 254 |

W teście mnożnik przedziału wynosił od 0,005 do 0,091, średnio 0,048.
Pozostawał w przedziale wyciszenia dla każdej z 362 prognoz. Przy zachowanych
wagach i pozostałych bramkach bezpośrednia korekta za przedział nie dodała
żadnego sukcesu 4+ w teście, a odebrała dwa. Ta kontrola pozostawia wpływ
przedziału na trening i pozostałe bramki. Ponowny trening z zerowym wejściem
usuwa także ten wpływ. Duża różnica w samym teście (88 wobec 72) zmienia
znak w pierwszej walidacji. Łącznie wariant z przedziałem uzyskał o dwa
sukcesy mniej od wariantu uczonego z zerowym wejściem. Brakuje potwierdzenia
przewagi na kolejnych losowaniach.

## Odtworzenie

```bash
venv/bin/python feature_refit.py --threads 1
venv/bin/python direction_check.py --workers 3
venv/bin/python interval_experiment.py --workers 3
venv/bin/python direction_export.py
venv/bin/python -m unittest discover
```

W katalogu `artifacts/set_direction/` znajdują się [wszystkie metody](artifacts/set_direction/all_methods.csv),
[przedziały według dat](artifacts/set_direction/intervals.csv), [raport estymatora](artifacts/set_direction/interval_report.json)
i [ranking](artifacts/set_direction/interval_ranking.csv). Funkcja
`interval_experiment.interval_rankings` odtwarza listy z pliku `interval_model.joblib`.
