# Osiem wejść sieci i kalibracja przedziału indeksu

[Ranking i wyniki](artifacts/set_compact/ranking.xlsx) obejmują trzy okresy
historyczne i listy po 1000 propozycji na 19.09.2026. Data wynika z dodania
tygodnia do ostatniego wyniku w danych, z 12.09.2026. To odtworzenie prognozy
na koniec dostępnej historii.

## Co zmieniło się w sieci

Zachowałem pozycję liczby, ekspozycję, odchylenie częstości ważone w czasie,
obecność w ostatniej piątce, współwystępowanie z jej członkami, kierunek
zmiany indeksu, wielkość puli i wskaźnik nowej liczby. Dokładne wzory zawiera
[opis sieci bazowej](SHARED.md).

Usunąłem wejścia odchylenia częstości w całej historii, poziomu ostatniego
indeksu i wielkości jego zmiany. W [badaniu usuwania cech](DIRECTION_CHECK.md)
pierwsze dwa pogarszały średnią ocenę logarytmiczną sieci z bramkami
w każdym z trzech okresów. Zmiana zawierała już informację o kierunku.
Poprzednie wyniki wpłynęły na wybór wejść, więc ten sam test historyczny
nie jest niezależnym potwierdzeniem.

[Bramki](GATED.md) nie dostają już poziomu indeksu, jego połowy ani wartości
zmiany. Zostały im stała, kierunek, zakres, średnia ekspozycja i dwa udziały
opisujące konflikty i zgodność cech. Wariant podstawowy ma 60 parametrów
sieci oraz 48 parametrów bramek. Wariant z przedziałem ma 66 i 54.
Stara sieć z 11 wejściami i bramkami miała odpowiednio 78 i 99. Liczby
dotyczą parametrów używanych do prognozy z bramkami.

## Jak obliczany jest przedział

[Estymator](calibrated_interval.py) prognozuje rozkład na dziesięciu kolejnych
częściach skali indeksu. Łączy trzy prognozy.

1. Równe szanse każdej piątki dają prawdopodobieństwa proporcjonalne
   do dokładnych rozmiarów dziesięciu części.
2. Rozkład ze wszystkich wcześniejszych wyników jest wygładzany w stronę
   równych szans z wagą 50 umownych obserwacji.
3. Rozkład z dat o tej samej ćwiartce poprzedniego indeksu i kierunku jego
   zmiany jest wygładzany w stronę drugiej prognozy z taką samą wagą.
   W tym wariancie położenie poprzedniego indeksu działa pośrednio.

Trzy prognozy zaczynają z wagami po 1/3. Przed każdym losowaniem estymator
liczy ich średnią ważoną i wybiera trzy sąsiednie części o największej
łącznej masie. Po poznaniu wyniku mnoży każdą wagę przez prawdopodobieństwo,
jakie dana metoda przypisała dziesiątej zawierającej wynik. Następnie
normalizuje wagi do sumy 1. Obliczenia odbywają się w skali logarytmicznej.

Dla każdej liczby i dziewiąte wejście wynosi
`(a − u) × (p_in − p_out) / (5/N)`. Tutaj a jest prognozowaną masą
przedziału, u jego udziałem w liczbie wszystkich możliwych piątek, a p_in
i p_out to proporcje piątek zawierających daną liczbę w przedziale i poza nim.
Gdy a jest bliskie u, wpływ tej informacji jest niewielki. Zestawy spoza
przedziału mogą się pojawiać w rankingu.

## Wybór listy

Przed każdym okresem sieć uczy się wyłącznie na wcześniejszych losowaniach.
Wszystkie dopasowania bazowe używają tego samego budżetu jednego kroku
optymalizatora co w poprzednim porównaniu. Bramki uczą się na prognozach
przygotowanych wewnątrz zbioru treningowego przez trzy wcześniejsze
wersje sieci. Po dopasowaniu wagi neuronowe pozostają stałe przez cały
oceniany okres, a stan historii i wagi estymatora przedziału są aktualizowane
po poznaniu kolejnych wyników.

Każda metoda otrzymuje te same 4096 propozycji w danym losowaniu. Wybiera
1000 różnych piątek spoza dotychczasowej historii. Każda piątka zawiera
pięć różnych liczb dostępnych w danej dacie. Wystarczy jeden zestaw
z czterema lub pięcioma trafieniami, aby zaliczyć datę do 4+.

W obu walidacjach osobno wymagam wzrostu liczby sukcesów 4+ i średniego
logarytmu prawdopodobieństwa prawdziwej piątki. Wariant ośmiu cech musi
wyprzedzić równe szanse. Wariant z nowym przedziałem musi wyprzedzić
również osiem cech, osiem cech ze starym przedziałem i wariant dziewięciu
wejść z ostatnim wejściem stale równym zero. To ostatnie porównanie kontroluje
zmianę skali inicjalizacji sieci. W razie braku przewagi pozostają równe szanse
z doborem pokrycia. Jest to reguła wyboru, a nie test istotności statystycznej.

## Wyniki na obecnej historii

Komórki pokazują, w ilu losowaniach na liście 1000 zestawów znalazło się co
najmniej jedno trafienie 4/5 lub 5/5. Test trwał od 21.09.2019 do 05.09.2026.
Kolumna 1–45 obejmuje ostatnich 66 dat tego testu. Łącznie liczę obie
walidacje i test, bez powtórnego liczenia zakresu 1–45.

| Metoda | Walidacja 1 / 361 | Walidacja 2 / 362 | Test / 362 | 1–45 / 66 | Łącznie / 1085 |
|---|---:|---:|---:|---:|---:|
| 8 cech | 100 | 86 | 83 | 14 | 269 |
| 8 i nowy przedział | 95 | 82 | 80 | 12 | 257 |
| 8 i wejście zerowe | 96 | 82 | 86 | 13 | 264 |
| 8 i poprzedni przedział | 97 | 86 | 78 | 17 | 261 |
| 11 i poprzedni przedział | 77 | 87 | 88 | 14 | 252 |
| Równe szanse | 104 | 77 | 79 | 8 | 260 |

Osiem cech zyskało względem równych szans 47 dat testowych i straciło 43.
Dwa trafienia 5/5 w teście przypadły na 21.09.2019 i 19.10.2019, miejsca 88
i 729 w puli 1–40. Żadna z sześciu metod nie uzyskała 5/5 przy 1–45.
Kierunek indeksu dla ośmiu cech był prawidłowy 261 razy na 362 wobec 259
dla równych szans. W pierwszej walidacji model ośmiu cech miał mniej
trafień 4+ niż równe szanse. W drugiej miał słabszą ocenę logarytmiczną.
Arkusz główny „Ranking” zachowuje równe szanse, a arkusze „8 cech” oraz
„8 + nowy przedział” pokazują listy nowych modeli.

Nowy przedział objął wynik w 122 z 362 dat wobec 104 dla starego. Jednak
przez cały test odpowiadał temu samemu odcinkowi od 20% do 50% skali.
W zakresie 1–45 trafił 13 razy na 66. Dla ostatniej prognozy waga równych
szans to 99,9989%. Estymator przypisał przedziałowi 244 351–610 878
prawdopodobieństwo 30,000047% przy bazowym 30,000025%. Przewidywany
wpływ na liczby jest więc znikomy. Częstsze trafianie w przedział nie
dowodzi, że model potrafi przewidywać jego przesunięcia.

## Odtworzenie wyników

```bash
venv/bin/python compact_experiment.py --workers 3
venv/bin/python -m unittest discover
```

Wariant z jednym procesem obliczeniowym można uruchomić przez `--workers 1`.
Program domyślnie czyta pliki z `tylkoexcel` i wybiera datę siedem dni po
ostatnim wpisie. Do ponownego odtworzenia zapisanych list bez uczenia służy
`compact_experiment.next_rankings(bundle, date)`, gdzie `bundle` pochodzi
z lokalnego pliku `artifacts/set_compact/model.joblib`.

[Wyniki metod](artifacts/set_compact/summary.csv),
[wyniki na każdą datę](artifacts/set_compact/comparison.csv),
[przedziały i ich wagi](artifacts/set_compact/intervals.csv) oraz
[raport](artifacts/set_compact/report.json) zawierają szczegóły próby.
[Weryfikacja](artifacts/set_compact/verification.json) obejmowała odtworzenie
list, zgodność z Excelem, sprawdzenie wykluczenia historycznych piątek
oraz zgodność obu starszych metod z poprzednim badaniem na wszystkich datach.
