# Pierwsze 100 piątek i zmiany w historii losowań

[Skoroszyt](artifacts/set_prefix/ranking.xlsx) zawiera dwie listy po 1000 piątek.
Kolumna B pozwala przywrócić pierwotną kolejność. Dane kończą się 12.09.2026.
Listy na 19.09.2026 odtwarzają prognozę na tydzień po ostatnim wpisie w plikach.

| Wariant | 10 | 50 | 100 | 1000 |
|---|---|---|---|---|
| Równe szanse, lista główna | [CSV](artifacts/set_prefix/uniform_top10.csv) | [CSV](artifacts/set_prefix/uniform_top50.csv) | [CSV](artifacts/set_prefix/uniform_top100.csv) | [CSV](artifacts/set_prefix/uniform_ranking.csv) |
| Sieć z ośmioma cechami | [CSV](artifacts/set_prefix/compact_top10.csv) | [CSV](artifacts/set_prefix/compact_top50.csv) | [CSV](artifacts/set_prefix/compact_top100.csv) | [CSV](artifacts/set_prefix/compact_ranking.csv) |

## Jak zmienił się ranking

Zachowałem [wcześniejszy wybór wariantu głównego](COMPACT.md) i sposób
uczenia sieci. Dla każdej daty oba warianty wybierają po 1000 piątek
z tej samej puli 4096 propozycji. W każdej piątce jest pięć różnych liczb
z zakresu obowiązującego w danym dniu. Z prognozy wykluczamy pełne piątki,
które już padły. Powtórzone wyniki pozostają w danych i w zbiorze możliwych
wyników losowania.

Za trafienie 3+ uznajemy losowanie, w którym co najmniej jedna z pierwszych
`k` piątek ma przynajmniej trzy wspólne liczby z wynikiem. Analogicznie
liczymy 4+ oraz 5/5. Każde losowanie liczy się raz dla danego progu.
Pokrycie to liczba różnych możliwych wyników, dla których lista daje takie
trafienie. Można je obliczyć przed losowaniem.

1. [Algorytm](prefix_selection.py) zachowuje pierwszą pozycję. Kolejne
   pozycje do setnej dobiera z całego tysiąca. Kandydat może mieć najwyżej
   dwie liczby wspólne z każdą już wybraną piątką. Dzięki temu żaden wynik
   nie może dać 4+ w dwóch wybranych piątkach jednocześnie.
2. Dla każdego kandydata zlicza osobno dla każdej wybranej piątki, ile
   wyników daje 3+ w obu. Sumuje te liczby i bierze czterech kandydatów
   z najmniejszą sumą. To przybliżenie pozwala szybko zawęzić wybór.
3. Dla tych czterech liczy dokładnie, ile nowych wyników z 3+ wnosi każdy
   kandydat. [Tablice trójek i czwórek](prefix_coverage.py) pozwalają
   policzyć ten przyrost jako `T − 3Q + 6F`. T i Q zliczają dotąd niepokryte
   wyniki zawierające każdą z trójek i czwórek kandydata, z powtórzeniami.
   F wynosi 1, gdy sam kandydat pozostaje niepokryty, w pozostałych przypadkach 0.
   Dla dokładnie czterech trafień wzór daje `4 − 3 = 1`, a dla pięciu
   `10 − 15 + 6 = 1`. Wygrywa największy przyrost, przy remisie wcześniejsza pozycja.
4. Pozostałe piątki zachowują kolejność względem siebie. Jeśli nie da się
   skompletować setki albo dokładne pokrycie 3+ lub 4+ spadnie po 1, 10,
   50 lub 100 pozycjach, program przywraca starą kolejność. Faktyczny wynik
   poznaje dopiero etap oceny. Wyższe pokrycie nie gwarantuje trafienia.

## Wyniki historyczne

W każdym z trzech okresów sieć uczy się na historii poprzedzającej okres.
Podczas oceny stan historii aktualizuje się po każdym losowaniu. W dwóch
walidacjach sieć poprawiła wynik 3+ w pierwszej setce z 200 do 254 na 361
losowań i ze 183 do 240 na 362. Dla 4+ wyniki zmieniły się z 16 do 11
i z 8 do 10. Poniżej jest osobno test 362 losowań od 21.09.2019 do 05.09.2026.
Strzałka prowadzi od starej kolejności do nowej.

| Pierwsze pozycje | Sieć 3+ | Sieć 4+ | Sieć 5/5 | Równe szanse 3+ | Równe szanse 4+ | Równe szanse 5/5 |
|---|---|---|---|---|---|---|
| 1 | 2 → 2 | 0 → 0 | 0 → 0 | 4 → 4 | 0 → 0 | 0 → 0 |
| 10 | 22 → 27 | 1 → 0 | 0 → 0 | 23 → 34 | 0 → 1 | 0 → 0 |
| 50 | 99 → 127 | 3 → 2 | 0 → 0 | 97 → 146 | 1 → 7 | 0 → 0 |
| 100 | 171 → 219 | 10 → 10 | 1 → 1 | 166 → 240 | 4 → 10 | 0 → 0 |
| 1000 | 362 → 362 | 83 → 83 | 2 → 2 | 362 → 362 | 79 → 79 | 1 → 1 |

Przy jednakowym prawdopodobieństwie każdej piątki dla pierwszej setki sieci
oczekiwalibyśmy 172,6 trafień 3+ w starej kolejności i 230,2 w nowej.
Liczby te wynikają z sumowania dokładnego udziału pokrytych wyników dla
każdej daty. Poprawę dobrze tłumaczy mniejsze nakładanie się zestawów.
Sieć nie wykazała przewagi nad wariantem równych szans. W ciągu wszystkich
1085 ocenianych losowań liczba trafień 4+ w pierwszej setce sieci spadła
z 34 do 31. Okres testowy był już używany do wcześniejszych badań modelu,
więc potrzebne są nowe losowania do niezależnego sprawdzenia hipotez.

### Obecny zakres 1–45

W teście znalazło się tylko 66 losowań z tą pulą. Pierwsza setka sieci
uzyskała 3+ w 37 zamiast 23 losowań, 4+ w 5 zamiast 1 i ani razu 5/5.
Wyniki tej małej podgrupy warto sprawdzić na kolejnych losowaniach.

Przy 1–45 jedna piątka daje 4+ dla `1 + 5 × 40 = 201` wyników. Setka
może więc pokryć najwyżej 20 100 z 1 221 759 wyników, czyli 1,645% przy
równych szansach. Obie nowe setki osiągnęły tę granicę. Dla listy sieci
na 19.09.2026 pokrycie 3+ wzrosło z 40,18% do 54,01%, a dla listy głównej
z 39,19% do 54,17%. Wartości dla obecnego zakresu różnią się od odsetków
historycznych, które obejmują również mniejsze pule.

Zapisane są [wyniki każdej daty](artifacts/set_prefix/comparisons.csv),
[podsumowanie](artifacts/set_prefix/summary.csv) i [pokrycie ostatnich list](artifacts/set_prefix/forecast_coverage.csv).
Dla całego tysiąca pomijamy kosztowne teoretyczne pokrycie 3+.
Rzeczywiste trafienia liczymy dla wszystkich długości listy.

## Czy zmienił się sposób losowania

14 lutego 2009 r. wprowadzono nową maszynę i kule z chipami. Komputer
odczytywał numery kul, co opisał [dyrektor Íslensk getspá w „Fréttablaðið”](https://www.visir.is/paper/fbl/090219.pdf#page=52).
[Artykuł 7 regulaminu Lottó 5/45 z maja 2025 r.](https://www.datocms-assets.com/107385/1747649809-reglugerd_fyrir_getspa_05_25.pdf#page=4)
opisuje publiczne losowanie pięciu liczb w maszynie, a następnie liczby bonusowej.
W tych źródłach nie ma potwierdzenia, że program generował zwycięskie piątki.

[Analiza](draw_stability.py) obejmuje 1809 losowań od 04.01.1992 do 12.09.2026.
Dla sumy liczb, liczby nieparzystych, par kolejnych liczb i liczby wspólnych
elementów z poprzednim wynikiem odejmujemy wartość oczekiwaną i dzielimy
przez odchylenie standardowe dla puli z danej daty. Przykładowo oczekiwana
suma rośnie z 97,5 dla puli 38 do 115 dla puli 45 nawet przy idealnie
równych szansach.

* Porównaliśmy po 39 losowań przed wymianą sprzętu i od dnia wymiany.
  Przez cały ten czas pula wynosiła 40. Oprócz czterech wskaźników
  sprawdziliśmy częstość każdej liczby. Dla największej różnicy po
  standaryzacji uzyskaliśmy p = 0,927.
* W całej historii sprawdziliśmy 1706 możliwych dat podziału, zachowując
  po co najmniej 52 losowania po obu stronach. Najsilniejszą różnicę
  dały pary kolejnych liczb przy podziale 01.07.2023. W 4999 symulacjach
  odtworzyliśmy historyczne pule i w każdej symulacji ponownie wybraliśmy
  największą różnicę ze wszystkich dat i czterech wskaźników. Tak samo dużą
  lub większą różnicę uzyskiwaliśmy w około 71% symulacji (p = 0,7122).

[Wyniki testów stabilności](artifacts/set_stability/report.json) nie dają
podstaw do dzielenia treningu w dacie wymiany maszyny. Krótkie i niewielkie
zmiany mogły pozostać niewykryte. Z samych wyników nie da się rozróżnić
dwóch mechanizmów o tym samym rozkładzie losowań.

## Odtworzenie obliczeń

```bash
venv/bin/python prefix_experiment.py --workers 3
venv/bin/python draw_stability.py
venv/bin/python -m unittest discover
```
