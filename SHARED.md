# Jak jedna sieć ocenia liczby i jak z tych ocen powstaje ranking

W projekcie występują trzy różne pytania. Każde ma własną miarę jakości.

| Pytanie | Co dokładnie liczy program | Skutek |
|---|---|---|
| Czy rozkład pasuje do obserwacji? | Średni ujemny logarytm prawdopodobieństwa rzeczywistej piątki (NLL) i kara za duże wagi | Zmiana wag sieci podczas treningu |
| Czy można ufać wyuczonym odchyleniom od równych szans? | Przewaga w logarytmie prawdopodobieństwa na dwóch późniejszych okresach | Wybór liczby iteracji i decyzja o użyciu sieci |
| Który zestaw dodać do listy? | Suma prawdopodobieństw jeszcze niepokrytych wyników dających przynajmniej 4 trafienia | Kolejne miejsce na liście 1000 zestawów |

W [poprzedniej wersji](RELATIONAL.md) sieć dostawała błąd prawdziwej piątki oraz indeksu.
Punkty `[0, 1, 3, 20, 60, 100]` za 0–5 trafień służyły do wyboru ustawień rankingu.
Zmiana 60 na 90 mogła zmienić wybór ustawień, ale nie zmieniłaby gradientu sieci.
Z kolei poprzedni selektor dodawał do oceny jednej piątki premię za indeks i za
liczbę nowych pokrytych wyników. Nie wyceniał szans pozostałych wyników w tym pokryciu.

## 1. Stan historii przed losowaniem

[shared_data.py](shared_data.py) przechodzi chronologicznie przez całą historię.
Przed każdą datą tworzy macierz `45 × 11`. Wiersz oznacza jedną liczbę. Dopiero
po utworzeniu macierzy program aktualizuje liczniki faktycznym wynikiem z tej daty.
Zestawy powtórzone w historii aktualizują liczniki tak samo jak pozostałe.

| Cecha | Znaczenie |
|---|---|
| `relative_position` | Położenie liczby w bieżącym zakresie, od −1 do 1 |
| `exposure` | Oczekiwana liczba wystąpień E przekształcona do E/(E+10) |
| `frequency_residual` | Odchylenie liczby wystąpień od E w całej historii |
| `weighted_residual` | Podobne odchylenie z większą wagą nowszych danych. Waga maleje o połowę co 52 losowania |
| `previous_member` | Czy liczba wystąpiła w ostatniej znanej piątce |
| `pair_residual_with_previous` | Średnie historyczne odchylenie współwystąpień tej liczby z członkami ostatniej piątki, bez pary z samą sobą |
| `previous_index` | Ostatni znany indeks q przeskalowany do 2q−1 |
| `previous_change` | Różnica dwóch ostatnich znanych indeksów q |
| `previous_direction` | Znak tej różnicy, czyli −1, 0 lub +1 |
| `pool` | Bieżące N podzielone przez 45 |
| `newly_eligible` | Liczba należy do puli po raz pierwszy w dostępnej historii |

Indeks q jest numerem kombinacji w porządku leksykograficznym, liczonym od zera,
podzielonym przez `C(N,5)−1` dla zakresu z dnia losowania. W przypadku N=5
mianownik technicznie wynosi 1. Dane zaczynają się od puli 38.

Dla liczby i w dostępnym dla niej losowaniu s przyjmujemy punkt odniesienia
`pₛ = 5/Nₛ`. Dla pary dwóch różnych dostępnych liczb to `20/(Nₛ·(Nₛ−1))`.
Gdy liczba lub para była niedostępna, wkład wynosi 0. Odchylenie ma postać

```text
E = suma pₛ
V = suma pₛ(1−pₛ)
odchylenie = (liczba wystąpień − E) / √(4 + V)
```

W wersji ważonej każdy składnik licznika mnożymy przez wagę daty, a składnik V
przez kwadrat tej wagi. Stałe 4, 10 i 52 są założeniami tej wersji. Ograniczają
wpływ małych próbek i określają tempo zanikania wagi. Nie wyprowadzono ich
z prawidłowości w danych. Odchylenie samo w sobie nie sugeruje, że liczba
„musi nadrobić” brak wystąpień. Znak i siłę zależności ma ustalić trening.

## 2. Od wiersza cech do piątki

W [shared_network.py](shared_network.py) wszystkie liczby korzystają z tych samych
wag. Ten wybór usuwa potrzebę wyuczenia osobnego wyjścia dla 45, której nie było
w danych na początku historycznego testu. Macierz wag ma rozmiar 11 × 6, wektor
przesunięć ma 6 elementów, a wektor wyjściowy kolejne 6. Łącznie to **78 parametrów**.

```text
hᵢ = tanh(xᵢ W + b)
rᵢ = 2 tanh((hᵢ · v)/2)
sᵢ = rᵢ − średnia r po dostępnych liczbach
wᵢ = exp(sᵢ)
P(S) = iloczyn wᵢ dla i należących do S / Z
```

S to dowolny pięcioelementowy zbiór dostępnych liczb. Z sumuje iloczyny po wszystkich
takich zbiorach. Kod liczy tę sumę dokładnie przez programowanie dynamiczne.
Po rozpatrzeniu liczby i można ją pominąć albo dołożyć do grupy o jeden mniejszej.

```text
E(i, k) = E(i−1, k) + wᵢ · E(i−1, k−1)
E(i, 0) = 1, E(0, k>0) = 0, Z = E(N, 5)
```

Implementacja używa równoważnych sum prefiksowych. Wystarcza pięć poziomów obliczeń
dla N liczb. Nie trzeba generować wszystkich 1 221 759 zestawów do każdej aktualizacji.
Przy równych ocenach każda piątka ma szansę `1/C(N,5)`. Dostępne liczby mogą
powtarzać się pomiędzy zestawami. W jednym zestawie każda może wystąpić tylko raz.

Kosztem prostoty jest ograniczenie modelu. Historia par zmienia cechy pojedynczych liczb,
ale wynik piątki jest sumą ich ocen w skali logarytmicznej. Dwie piątki różniące się
wyłącznie zamianą a na b mają stosunek szans `exp(s_b − s_a)` niezależnie od pozostałych
czterech liczb. Model nie ma swobodnego parametru dla każdej konkretnej pary w nowym wyniku.

## 3. Co powoduje uczenie

Minimalizujemy średnią stratę `log Z − suma sᵢ dla liczb prawdziwej piątki`
powiększoną o `0,003/2 · suma kwadratów wag i przesunięć`. W poprzednim modelu
regularyzacja używała średniej kwadratów. Oba współczynniki mają więc różną siłę.

Pochodna straty pojedynczego losowania względem oceny i jest dokładnie równa
`P(i należy do S) − 1[i wystąpiła]`. Podczas treningu liczymy ją dla każdej
dostępnej liczby przez sumy obejmujące wszystkie możliwe cztery uzupełniające liczby.
Prawdopodobieństwa wystąpienia poszczególnych liczb sumują się do 5. Przy równych szansach
w puli 45 pochodna wynosi −8/9 dla każdej z pięciu trafionych liczb i +1/9 dla
każdej z pozostałych 40. Przez wspólne wagi i funkcję tanh te sygnały składają się
na gradient całej sieci. Optymalizator L-BFGS-B wybiera krok dla wszystkich wag razem.

Indeks ma dwa zastosowania. Jego ostatnie wartości są częścią stanu na wejściu.
Na wyjściu [shared_direction.py](shared_direction.py) sumuje prawdopodobieństwa
wszystkich piątek o indeksie mniejszym, równym i większym od ostatniego q.
Próg oblicza na liczbach całkowitych z uwzględnieniem obu historycznych zakresów.
Kierunek z największą sumą jest prognozą. Nie dodajemy do rankingu drugiej premii za indeks.

## 4. Jak weryfikujemy przeuczenie

Liczba możliwych piątek rośnie wraz z N, więc surowy NLL wzrasta nawet dla modelu
zawsze przypisującego równe szanse. Porównujemy każde losowanie z jego własnym punktem
odniesienia. Dla rzeczywistej piątki S liczymy

```text
g = log P_sieci(S) + log C(N,5)
```

Dodatnia średnia g oznacza, że w sensie średniej logarytmicznej sieć przyznawała
prawdziwym wynikom więcej prawdopodobieństwa niż rozkład jednostajny.
Bliskość g na treningu i na późniejszych danych mówi o stabilności. Jeśli obie
wartości są bliskie zeru, stabilność można uzyskać, przewidując prawie równe szanse.

[shared_model.py](shared_model.py) dopasowuje najpierw sieć na 723 rekordach
i sprawdza następne 361. Następnie dopasowuje ją na 1084 i sprawdza kolejne 362.
Pierwsze 64 rekordy w każdym treningu budują historię. Porównujemy te same
numery iteracji w obu okresach. Jedna iteracja to zaakceptowany krok optymalizatora
na całej części treningowej. Sieć startuje z zerowymi wagami wyjściowymi.

| Iteracja | Średnie g w pierwszym okresie | W drugim | Łącznie, ważone liczbą losowań |
|---:|---:|---:|---:|
| 1 | −0,00623 | +0,00104 | −0,00259 |
| 3 | −0,00809 | −0,00131 | −0,00470 |
| 8 | −0,01360 | −0,00206 | −0,00783 |
| 20 | −0,01775 | +0,00066 | −0,00853 |
| 40 | −0,04949 | +0,00681 | −0,02130 |

Przyjąłem następującą regułę przed testem. Wybieramy iterację z największą
łączną średnią g. Używamy jej w głównym rankingu tylko wtedy, gdy oba okresy
mają dodatnią średnią, a łączna przewaga przekracza `odchylenie standardowe(g)/√n`.
To próg roboczy. Nie koryguje przeszukiwania wielu iteracji ani możliwej zależności
między losowaniami. Nie jest testem istotności. W przeciwnym razie główny ranking
stosuje równe szanse. Wynik sieci zawsze zapisujemy oddzielnie.

Najlepszy wariant sieciowy przypadł po **jednej iteracji**. Już jego średnia g
była ujemna, więc próg ostrożności nie wpłynął na decyzję. W tym pierwszym kroku
zerowa warstwa wyjściowa blokowała bezpośredni gradient błędu danych do warstwy
ukrytej. Trening dopasował głównie wyjście do początkowych cech neuronów. To ważne
ograniczenie przy interpretowaniu wyuczonych reguł. Wagi ukryte podlegały już karze L2.

Po tej decyzji program dopasował wariant sieciowy na 1446 obserwacjach, zamroził
jego wagi i porównał oba warianty na kolejnych 362 datach. Po każdej prognozie
rzeczywisty wynik aktualizował liczniki. Osobny model do następnej daty wykorzystał
1809 obserwacji łącznie z 12 września 2026.

## 5. Co oblicza selektor

[shared_experiment.py](shared_experiment.py) losuje dla obu metod tę samą pulę
4096 unikalnych propozycji spoza znanej historii. Zachowuje ziarno losowania
wcześniejszej próby kontrolnej. Historycznie znana piątka nie może być propozycją,
ale może wystąpić ponownie jako rzeczywisty wynik.

W zakresie 1–45 każdy zestaw pokrywa siebie i `5 × (45−5)` wyników z jedną
podmienioną liczbą. To 201 wyników z trafieniem 4 lub 5. Dla zestawu T oraz
zbioru U wyników już pokrytych przez wybrane zestawy liczymy

```text
przyrost(T) = suma P(S) dla S poza U, gdy |S ∩ T| ≥ 4
```

[weighted_selection.py](weighted_selection.py) wybiera największy dostępny
przyrost i aktualizuje U. Przy równych szansach wystarczy liczyć nowe wyniki.
W razie remisu pierwszeństwo ma niższy indeks. Algorytm jest zachłanny,
więc nie gwarantuje najlepszego pakietu ze wszystkich możliwych piątek.
Wyniki 3+ oraz 5/5 rejestrujemy oddzielnie. Pełne trafienie liczy się do 4+,
ale nie ma tu dodatkowej premii względem 4/5.

### Przykład z zapisanej listy sieciowej

Na miejscu 6 znalazł się zestaw **1, 11, 12, 29, 30**. Kandydat na miejsce 39
to **7, 11, 12, 29, 44**. Oba zawierają 11, 12 i 29. Do tych trzech liczb
można dołożyć jedną z pary {1, 30} oraz jedną z {7, 44}. Cztery tak zbudowane
piątki dają co najmniej cztery trafienia w obu zestawach. Były już objęte miejscem 6.
Pozostałe wcześniejsze zestawy nie odebrały kolejnych wyników temu kandydatowi.
Dlatego na miejscu 39 widzimy **197 nowych wyników**, a przyrost prawdopodobieństwa
według sieci wynosi 0,017365%. Można to sprawdzić w [network_ranking.csv](artifacts/set_shared/network_ranking.csv).

## 6. Przykład liczby 45 i kierunku indeksu

W danych do 12 września 2026 liczba 45 była dostępna przez 67 losowań i wystąpiła
10 razy. Oczekiwanie to `67 × 5/45 = 7,4444`. Po przeskalowaniu
`(10−7,4444)/√(4+67×(5/45)×(40/45)) = 0,7843`.
Wystąpiła także w ostatnim wyniku. Wszystkie wejścia można odczytać z ostatniego
wiersza [number_scores.csv](artifacts/set_shared/number_scores.csv).

```text
x₄₅ = [1  0,42675  0,78429  0,76126  1  0,61232  −0,97323  −0,67579  −1  1  0]
h₄₅ = [0,39114  −0,28516  0,38424  −0,19758  −0,08604  −0,03294]
r₄₅ ≈ −0,0106095
s₄₅ ≈ −0,0106095 − 0,0059856 = −0,0165951
```

Wartość s jest względną oceną. Prawdopodobieństwo wystąpienia 45 uzyskujemy
przez zsumowanie prawdopodobieństw wszystkich piątek zawierających tę liczbę.
Wychodzi **10,9433%** przy bazowych **11,1111%**. To wyliczenie modelu porównawczego.

Ostatni wynik **1, 3, 9, 19, 45** ma indeks 16 355 na skali 0–1 221 758.
Jest aż 1 205 403 wyższych indeksów. Nawet przy równych szansach
`P(wzrost) = 1 205 403 / 1 221 759 ≈ 98,6613%`. Sieć daje 98,6743%.
Sama wysoka trafność kierunku w takim przypadku wynika w dużej mierze
z położenia poprzedniego wyniku.

## 7. Jak odczytać wyniki

Test obejmuje 362 losowania od 21 września 2019 do 5 września 2026.
W tabeli g jest średnią przewagą logarytmiczną nad równymi szansami. Więcej oznacza lepiej.
Wyniki treningowe dotyczą tych samych 1382 celów po 64 obserwacjach wstępnych.

| Model | g na treningu | g w teście | 3+ | 4+ | 5/5 | Poprawny kierunek |
|---|---:|---:|---:|---:|---:|---:|
| Poprzednia sieć relacyjna | +0,93691 | −1,55358 | 351 | 57 | 1 | 262 |
| Nowa sieć po 1 iteracji | +0,00099 | −0,00050 | 362 | 81 | 0 | 260 |
| Równe szanse z doborem pokrycia | 0 | 0 | 362 | 79 | 1 | 259 |

Zmniejszyła się różnica między treningiem a testem. Nowa sieć jest bardzo bliska
rozkładowi jednostajnemu. W porównaniu ze starą siecią zmieniły się zarówno
reprezentacja, jak i regularyzacja, sposób uczenia, generowanie propozycji i selektor.
Nie można przypisać całego wzrostu z 57 do 81 pojedynczej zmianie.

Porównanie dwóch nowych list izoluje wpływ ocen sieci przy tej samej puli propozycji.
W 34 datach obie listy miały 4+, w 47 wyłącznie sieć, w 45 wyłącznie równe szanse,
w 236 żadna. Przy równych szansach przyszłych wyników dokładne pokrycie list
odpowiada oczekiwanym 78,78 i 79,03 sukcesu. Dla całkowicie losowych 1000
różnych kuponów z wykluczeniem historii oczekiwanie wynosi 73,74.

| Zakres | Daty | 4+ sieci | 4+ przy równych szansach i doborze pokrycia |
|---|---:|---:|---:|
| 1–40 | 145 | 42 | 32 |
| 1–42 | 151 | 31 | 39 |
| 1–45 | 66 | 8 | 8 |

Różnica w liczbie sukcesów zmienia znak między okresami. Warianty wskazały
inny kierunek indeksu tylko raz. Okres testowy był oglądany w poprzednich
eksperymentach. Nie ma potwierdzenia trwałej przewagi. Po wyniku testu
pozostawiliśmy wybraną wcześniej metodę równych szans.

## 8. Kontrola na sztucznych historiach

[synthetic_history.py](synthetic_history.py) buduje niezależne losowania oraz
próbę z konkretną zależnością. W drugiej próbie K oznacza liczbę wspólnych
elementów z ostatnim losowaniem. Gdy ostatni znormalizowany indeks był poniżej
0,5, waga następnego zestawu jest proporcjonalna do `exp(K)`. Gdy indeks był
co najmniej 0,5, waga jest proporcjonalna do `exp(−K)`. Samą liczbę K losujemy
z wagą `C(5,K) · C(N−5,5−K) · exp(±K)`. Następnie wybieramy bez zwracania
K liczb z poprzedniej piątki i pozostałe z jej dopełnienia.

| Długość historii | Testowe g sieci przy losowych wynikach | Testowe g sieci z zaszytą regułą |
|---:|---:|---:|
| 1809 | −0,00115 | +0,21788 |
| 5000 | −0,00106 | +0,21818 |
| 20 000 | −0,00044 | +0,22053 |

Walidacja trzykrotnie wybrała równe szanse w próbach losowych i sieć po 40
iteracjach w próbach z regułą. Mierzymy tu tylko prognozowanie rozkładu.
W każdej próbie ostatnie 20% obserwacji służy do testu. Długości mają
proporcjonalnie dopasowane harmonogramy zmian puli. To jedna realizacja
każdego wariantu z ustalonym ziarnem. Zależność jest silna i pasuje do
dostępnych cech, więc ten eksperyment potwierdza zdolność wykrycia właśnie tej
reguły. Nie określa minimalnej liczby danych dla dowolnego nieznanego wzorca.

## 9. Uruchomienie i pliki

```bash
venv/bin/python shared_experiment.py --train --threads 4
venv/bin/python synthetic_history.py --threads 2
venv/bin/python -m unittest discover
```

W [raporcie](artifacts/set_shared/report.json) pola `train` i `test` opisują
metodę wybraną przed testem. `challenger_train`, `challenger_test` oraz
`by_pool` pokazują samą sieć. [Porównanie według dat](artifacts/set_shared/comparison.csv)
zawiera obie metody. [Wyniki syntetyczne](artifacts/set_shared/synthetic.json)
zapisują parametry i przebieg kontroli.

[Ranking Excel](artifacts/set_shared/next_ranking.xlsx) dotyczy **19 września 2026**,
czyli siedmiu dni po ostatniej znanej dacie. Arkusz „Ranking” pokazuje wybór
przy równych szansach, arkusz „Sieć” wynik modelu porównawczego. W każdej liście
jest 1000 różnych zestawów spoza historii. Pozycja oznacza kolejność dodawania.
Przy równych szansach pierwszy zestaw wygrywa remis według indeksu.

W katalogu `artifacts/set_shared/` plik `evaluation_model.joblib` zawiera
sieć dopasowaną wyłącznie przed testem. Plik `model.joblib` zawiera model
końcowy, stan historii oraz wybór metody. Funkcja `next_rankings` odtwarza obie
listy. [Kontrola zapisu](artifacts/set_shared/verification.json) obejmowała
zgodność Excela i CSV, odtworzenie obu list, wszystkich testowych
prawdopodobieństw prawdziwych wyników oraz czterech wybranych dat testowych.
