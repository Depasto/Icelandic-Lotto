# Kiedy cechy pomagają i kiedy sobie przeczą

W [arkuszu Excel](artifacts/set_inversion/diagnostics.xlsx) można filtrować
11 cech i 55 par. Arkusz „Kiedy pomagają” mierzy wpływ cechy na ocenę prawdziwej
piątki. „Konflikty w grupach” pokazują, czy dwie cechy promowały przeciwne
zbiory liczb w określonych warunkach i jak później wypadły obie podpowiedzi.
„Porównanie” liczy losowania z trafieniami na listach po 1000 zestawów.

## Jak zmierzyłem wpływ cechy

[Sieć](SHARED.md) oblicza ocenę każdej dostępnej liczby. Ma 11 wejść, 6 neuronów
ukrytych i jedno wyjście na liczbę. Powtarzam wybrany wcześniej wariant z jednym
krokiem optymalizatora. Zamiana znaku wejścia przed treningiem mogłaby zostać
skompensowana przez zmianę znaku jego wag. Dlatego w danym okresie wszystkie
porównania wykonuję przy tych samych wyuczonych wagach.

1. Dla każdej liczby obliczam ocenę sieci `s`. Następnie zastępuję jedną cechę
   jej średnią z dostępnych w treningu wierszy liczbowych i obliczam ocenę `m`.
   Dla „Nowości liczby” przyjmuję zero, czyli brak nowych liczb. Ta cecha zadziałała
   tylko 17.05.2008, 02.07.2022 i 24.05.2025. Nawet przy wyłączeniu cechy
   wielkości puli zawsze obowiązuje zakres liczb z daty losowania.
2. Wpływ cechy na liczbę to `d = s − m`. Po odwróceniu ocena wynosi
   `m − d = 2m − s`. Przykładowo z `s = 0,8` i `m = 0,5` dostajemy `0,2`.
   To oceny przed przeliczeniem na prawdopodobieństwo.
3. Dla każdego wariantu ponownie liczę prawdopodobieństwa. Wagę piątki
   obliczam ze wzoru `exp(s₁ + … + s₅)`, gdzie s₁, …, s₅ to oceny jej liczb.
   Dzielę ją przez sumę wag wszystkich możliwych piątek bieżącej puli.
4. Po poznaniu wyniku `Y` mierzę wkład `ln P(Y | sieć) − ln P(Y | wyłączenie)`.
   Dodatni oznacza, że cecha podniosła prawdopodobieństwo rzeczywistej piątki.
   Wartości bezwzględne do 10⁻¹² liczę jako remis. W arkuszu „Wpływ cech” kolumna
   „Wyłączenie” ma odwrotny znak, bo mierzy korzyść z usunięcia wpływu.
   Wyniki logarytmiczne w Excelu pomnożyłem przez 1000 dla czytelności.

Wyłączenie opisuje wrażliwość wyuczonej sieci. Przy powiązanych wejściach
zastąpienie jednego średnią może stworzyć konfigurację, która nie występuje
w historii. Wkładów poszczególnych cech nie należy sumować.

## Jak rozpoznaję konflikt przed losowaniem

Każda cecha daje wektor zmian `d` po dostępnych liczbach. Dla dwóch aktywnych
cech obliczam `cos = (dA · dB) / (‖dA‖ ‖dB‖)`. Wektory ocen są wycentrowane
w obrębie puli. Zakładam konflikt przy cosinusie ≤ −0,5, zgodność przy ≥ 0,5
i wpływ mieszany pomiędzy nimi. Pomijam wektory o normie ≤ 10⁻¹⁰.
Cosinus opisuje kierunek, więc nawet dwa słabe sygnały mogą być w konflikcie.
Obie cechy mogą mimo to pomóc, bo rzeczywista piątka zawiera pięć różnych liczb.

Grupy wyznaczam z bieżącego zakresu, poprzedniego indeksu `q` i zmiany
między dwoma ostatnimi znanymi indeksami. Dla każdego losowania dzielę numer
piątki w porządku leksykograficznym, liczony od zera, przez `C(N,5) − 1` dla
ówczesnego zakresu. Dolna połowa oznacza `q < 0,5`. Jedna data występuje
w kilku przekrojach. Średnie w grupach dotyczą aktywnych dat, a przy wyborze
cechy liczą się wszystkie daty, także te z zerowym wpływem.

| Obserwacja | Walidacja | Test |
|---|---:|---:|
| Konflikt zmiany indeksu z samym znakiem zmiany | 557/723 | 322/362 |
| Konflikt częstości historycznej z poprzednim indeksem, gdy q < 0,5 | 2/370 | 1/190 |
| Ta sama para, gdy q ≥ 0,5 | 345/353 | 172/172 |
| Współwystępowanie z ostatnią piątką pomaga, gdy q < 0,5 | 185/370 | 80/190 |
| Ta sama cecha pomaga, gdy q ≥ 0,5 | 184/353 | 101/172 |

Zmiana indeksu i jej znak pochodzą z tych samych danych. W 322 konfliktach
tylko znak pomógł 124 razy, tylko zmiana 117 razy, obie cechy 42 razy,
a obie zaszkodziły 39 razy. Dla zakresu 1–45 w 52 konfliktach obie strony
wygrały po 21 razy, obie pomogły 3 razy i obie zaszkodziły 7 razy.

W przypadku częstości i poprzedniego indeksu warunek górnej połowy odtwarza
konflikt bardzo regularnie. Wśród 172 takich dat tylko częstość pomogła 70 razy,
tylko indeks 67, obie cechy 19, obie zaszkodziły 16. Z samego konfliktu trudno
więc wyznaczyć zwycięzcę. Kierunek wpływu indeksu może zmieniać się blisko
środka skali już z powodu zastąpienia go średnią z treningu.

## Wybór cechy do odwrócenia

Historia zaczyna się 04.01.1992. Dla każdego okresu dopasowuję sieć do
wszystkich wcześniejszych losowań po pierwszych 64, które budują stan historii.
Stan aktualizuję po każdym poznanym wyniku. Wagi pozostają stałe do końca okresu.

| Okres | Pierwsza data | Ostatnia data | Losowania |
|---|---|---|---:|
| Walidacja 1 | 12.11.2005 | 06.10.2012 | 361 |
| Walidacja 2 | 13.10.2012 | 14.09.2019 | 362 |
| Test historyczny | 21.09.2019 | 05.09.2026 | 362 |

W obu okresach walidacji szukam cech, dla których średnia ocena logarytmiczna
rośnie po wyłączeniu, następnie po odwróceniu, a odwrócenie wyprzedza równe
szanse. Wymagam też co najmniej ośmiu aktywnych dat w każdym okresie.
Do sprawdzenia stabilności losuję ze zwracaniem bloki ośmiu kolejnych dat
z zawijaniem na końcu każdego okresu, osobno w obu okresach. Tworzę 5000
takich powtórzeń, wspólnych dla wszystkich 11 cech. Sprawdzam, czy dolny
kwantyl rzędu `0,05/11` dla średniej różnicy między odwróceniem i wyłączeniem
jest powyżej zera. To pomocniczy warunek odsiewający niestabilne wyniki.
Nie obejmuje dodatkowego przeglądania grup i par.

Żadna z 11 cech nie spełniła wszystkich warunków. Do porównania list wybrałem
cechę, której wyłączenie najbardziej poprawiło ocenę w 723 datach walidacji.
Była to **pozycja liczby w bieżącym zakresie**, np. 1 ma wartość −1,
23 ma 0, a 45 ma +1 w puli 1–45. Wyłączenie poprawiło średni logarytm
prawdopodobieństwa o 0,002315 w walidacji i o 0,000021 w teście. Odwrócenie
poprawiło go o 0,004063 w walidacji, ale pogorszyło o 0,000013 w teście.
Dolna granica przewagi odwrócenia nad wyłączeniem w walidacji wyniosła −0,000571.

## Ile razy wśród 1000 zestawów był co najmniej jeden z czterema trafieniami

Wszystkie warianty dostają te same 4096 różnych propozycji w danej dacie.
Każda piątka ma pięć różnych, dostępnych liczb i nie wystąpiła w znanej
do tej daty historii. Faktyczne powtórzenia w danych zachowuję. Algorytm
[doboru zestawów](weighted_selection.py) dodaje kolejno 1000 piątek, maksymalizując
prawdopodobieństwo dotąd niepokrytych wyników dających co najmniej 4 trafienia.
Każdą datę liczę raz na próg. Pełne trafienie wlicza się również do 4+.

| Wariant | 4+ na 362 | 4+ przy 1–45 na 66 | 5/5 na 362 | Kierunek na 362 |
|---|---:|---:|---:|---:|
| Sieć bez zmian | 81 | 8 | 0 | 260 |
| Wyłączona pozycja liczby | 88 | 15 | 1 | 259 |
| Odwrócony wpływ pozycji liczby | 82 | 11 | 3 | 260 |
| Równe szanse z doborem pokrycia | 79 | 8 | 1 | 259 |
| Warunkowe wyłączenie współwystępowania | 80 | 10 | 1 | 260 |
| Warunkowe odwrócenie współwystępowania | 81 | 10 | 2 | 260 |

Każdy wariant miał 3+ w 362 losowaniach. Żaden nie miał 5/5 w zakresie 1–45.
Trzy pełne trafienia po odwróceniu pozycji przypadają na 21.09.2019, 19.10.2019
i 01.06.2024. Były to odpowiednio miejsca 733, 287 i 327 na liście.

Wyłączenie pozycji dało 4+ w 40 datach, w których sieć bez zmian zawiodła.
W 33 datach sytuacja była odwrotna. Dokładny dwustronny test McNemara
dla 40 z 73 rozbieżnych wyników daje orientacyjnie p = 0,483. W zakresie 1–45
było 9 zysków i 2 straty przy zaledwie 11 różnicach, p = 0,065. Te wartości
zakładają niezależność rozbieżnych prób i nie uwzględniają oglądania wielu
wariantów. Wyniki nie potwierdzają trwałej przewagi.

## Próba warunkowa po obejrzeniu wyników

Gdy poprzedni indeks był w dolnej połowie, cecha współwystępowania z ostatnią
piątką podnosiła prawdopodobieństwo wyniku w 42,1% dat testowych. W górnej
połowie pomagała w 58,7%. Podział był słabszy w walidacji, odpowiednio 50,0%
i 52,1%. Dlatego sprawdziłem wyłączenie lub odwrócenie tej cechy tylko
po niskim indeksie. W 190 takich datach sieć uzyskała 44 trafienia 4+,
wyłączenie 43, odwrócenie 44. W pozostałych 172 datach listy były identyczne.
Odwrócenie poprawiło średni logarytm prawdopodobieństwa względem sieci
o 0,000847 w całym teście, ale liczba losowań z 4+ pozostała taka sama.

Ten okres testowy wykorzystano już w poprzednich eksperymentach. Warunek
dotyczący współwystępowania powstał po obejrzeniu przekrojów. Do potwierdzenia
potrzeba nowych danych z prognozami zapisanymi przed losowaniem. Główny ranking
nadal stosuje równe szanse z doborem pokrycia.

## Odtworzenie analizy

```bash
venv/bin/python feature_inversion.py --threads 4
venv/bin/python -m unittest discover
```

[Eksperyment](feature_inversion.py) zapisuje wyniki w `artifacts/set_inversion/`.
[Raport](artifacts/set_inversion/report.json) zawiera podział dat, wartości
neutralne i wyniki metod. [Wpływ cech](artifacts/set_inversion/features.csv)
i [przekroje](artifacts/set_inversion/contexts.csv) zawierają wartości
logarytmiczne w oryginalnej skali. [Analiza par](feature_context.py) zapisuje
[wszystkie pary](artifacts/set_inversion/pairs.csv),
[pary w grupach](artifacts/set_inversion/pair_contexts.csv) oraz
[wpływ i konflikty według dat](artifacts/set_inversion/by_date.csv).
[Porównanie list](inversion_portfolio.py) zapisuje
[wyniki na każdą datę](artifacts/set_inversion/portfolios.csv), w tym pozycję
najlepszego zestawu i liczbę zestawów z dokładnie 3, 4 i 5 trafieniami.
