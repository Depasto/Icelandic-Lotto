# Po czym poznać, czy sieć potrafi nauczyć się reguły

[Wykres włączania, osłabiania i wyciszania cech](artifacts/set_capacity/gates.html)
pokazuje pierwszą historię drugiej serii. Można zmienić siłę reguły,
cechę, model i fragment testu. Zielona linia pokazuje rzeczywisty wpływ
cechy na losowanie w symulatorze, pomarańczowa pokazuje ocenę modelu.

## Ile informacji mieści 21 bitów

Z 45 liczb można wybrać 1 221 759 różnych piątek. Mamy
`2²⁰ = 1 048 576 < 1 221 759 ≤ 2²¹ = 2 097 152`. Używany już w projekcie
[indeks kombinacji](model.py) można zapisać na 21 bitach. Pozostaje
875 393 niewykorzystanych kodów. Gdy wynik jest zawsze jeden, indeks
jednoznacznie wskazuje zwycięską piątkę.

Jeśli dla każdej z 1 221 759 piątek wolno niezależnie ustawić „tak” lub „nie”,
to dowolna taka tabela wymaga w najgorszym przypadku 1 221 759 bitów.
Gdy istnieje krótka reguła, może wystarczyć zapis samej reguły.
Z żadnego z tych rachunków nie wynika potrzebna liczba neuronów.

## Co sprawdzamy

Każda historia ma 1808 kroków i takie same zakresy 38, 40, 42 i 45 jak
w danych projektu do 05.09.2026. Wynik z 12.09.2026 pozostaje poza próbą.
Pierwsze 64 kroki budują stan historii. Model uczy się na kolejnych 1382,
a ostatnie 362 służą ocenie. Wagi sieci pozostają stałe w teście. Historia
jest aktualizowana dopiero po ocenie kolejnych wyników.

W każdym kroku [symulator](capacity_experiment.py) tworzy 32 różne legalne
piątki. Wybiera jedną z prawdopodobieństwem proporcjonalnym do
`exp(Σⱼ wⱼ × xⱼ)`, gdzie xⱼ jest cechą piątki, a wⱼ jej wagą.
Sieć otrzymuje przykłady wyboru.
Prawdziwe wagi generatora służą wyłącznie do symulacji i oceny.
W próbie z rzeczywistymi danymi wstawiamy faktyczny wynik w losowym miejscu
wśród 31 równomiernie próbkowanych innych piątek. Osiem powtórzeń na danych
rzeczywistych korzysta z tych samych wyników i różnych alternatyw.

Ten eksperyment ocenia rozróżnianie kandydatów pod warunkiem, że właściwa
piątka znajduje się wśród nich. Nie wyznacza szansy trafienia 4/5 ani 5/5
w rankingu 1000. Pełne piątki mogą powtarzać się w historiach. Dotychczasowy
[generator list](PREFIX.md) nadal wyklucza wyniki historyczne.

## Reprezentacja całej piątki

W [nowym modelu](capacity_model.py) są cztery cechy kandydata.

1. Obecność pary sąsiadów na okręgu, w tym 1 i N.
2. Obecność trójki, w której jedna liczba jest środkiem dwóch pozostałych
   na okręgu, czyli `a + c = 2b modulo N`.
3. Suma odchyleń częstości dziesięciu par kandydata w całej historii.
   Dla pary uwzględniamy oczekiwaną częstość `20 / (N × (N − 1))` tylko
   w losowaniach, w których obie liczby były dostępne.
4. Suma odchyleń częstości pięciu liczb z większą wagą ostatnich losowań.
   Waga danych maleje o połowę co 52 losowania.

Pierwsze dwie cechy mają wartości +1 i −1. Obrót etykiet na okręgu
zachowuje relacje, więc w próbie z pojedynczą regułą kołową każda liczba
przed wylosowaniem listy 32 opcji ma szansę 5/N. Popularność pojedynczych
liczb nie ujawnia wtedy, które zestawy są preferowane.

Dla każdej daty sieć oblicza cztery wagi jako
`tanh(kontekst × W + b) × V + d`. Dostaje poprzedni znormalizowany indeks,
znak jego zmiany, sinus i cosinus cyklu 52 kroków oraz wielkość puli.
Znak wagi odwraca kierunek wpływu. Wartość bliska zeru wycisza cechę.
Sieć 6-neuronowa ma 64 parametry, 21-neuronowa ma 214. Porównujemy je
z modelem stałych wag na tych samych czterech cechach oraz
[trzema sieciami sumującymi oceny liczb](capacity_baselines.py).
Sieci oceniające liczby z 6 i 21 neuronami mają po 12 kroków optymalizacji,
a wcześniejszy model ośmiu cech zachowuje jeden krok i osobny trening bramek.
Zwiększyliśmy limit iteracji optymalizatora tych bramek ze 150 do 1000,
ponieważ silny sztuczny sygnał powodował przerwanie treningu.

## Jak mierzymy poprawę

W symulacji znamy prawdziwy rozkład prawdopodobieństwa p wśród 32 kandydatów.
Dla prognozy q liczymy oczekiwany zysk nad równymi szansami
`G(q) = suma pᵢ × ln(32 × qᵢ)`. Wynik w procentach to średni G(q) podzielony
przez średni G(p) po datach i historiach. Model znający regułę osiąga 100%,
równe szanse 0%. Wynik ujemny oznacza gorszą ocenę od równych szans. Przy
braku reguły mianownik jest zerowy i nie podajemy procentu.

Przed pierwszym porównaniem przyjęliśmy trzy robocze progi dla silnych reguł.

* Co najmniej 80% możliwego zysku w każdej z czterech silnych prób.
* Co najmniej 90% poprawnych znaków przy pełnej aktywacji dla obu cech
  i obu kierunków w próbie zmiennej.
* Średnia wartość bezwzględna pozostałej wagi w okresach ciszy najwyżej
  20% pełnej siły, oddzielnie dla pary i trójki.

W próbie zmiennej para zależy od poprzedniego indeksu przeskalowanego
do [−1, 1], a trójka od cosinusa cyklu. Dla każdej z tych zmiennych u
wpływ jest zerowy przy `|u| ≤ 0,25`, rośnie liniowo do pełnej siły
przy `|u| = 0,75`, a dalej utrzymuje siłę i znak u. Pełna siła to 0,90
w silnej próbie i 0,15 w słabej. Model dostaje cechy i możliwy okres
cyklu. Musi dopasować ich wagi, kierunki i zmiany w czasie. Próba nie
sprawdza samodzielnego odkrywania dowolnych nowych cech ani długości cyklu.

## Pierwsza seria

Osiem historii na scenariusz, ziarna od 7100 do 7107. Wartości w tabeli
oznaczają odzyskany zysk, w procentach. [Pełne wyniki](artifacts/set_capacity/summary.csv)
zawierają także warianty sumujące oceny liczb o obu szerokościach.

| Silna reguła | Dotychczasowa sieć | Stałe wagi piątki | 6 neuronów | 21 neuronów |
|---|---:|---:|---:|---:|
| Sąsiednia para | −0,1% | 99,6% | 94,6% | 94,6% |
| Równoodległa trójka | −0,3% | 99,3% | 92,5% | 92,5% |
| Pary z całej historii | 50,2% | 99,9% | 98,0% | 98,0% |
| Zmienna reguła | −0,5% | 0,1% | 87,4% | 87,3% |

Przy pełnej aktywacji w próbie zmiennej obie sieci odtworzyły każdy znak.
W gorszym z dwóch przypadków wyciszenia pozostało 20,5% i 20,3% pełnej siły.
Obie minimalnie przekroczyły przyjęty próg. Przy słabej regule obie uzyskały
ujemny średni zysk. [Wyniki według stanu cechy](artifacts/set_capacity/states.csv)
obejmują także fazy częściowego wygaszenia.

## Druga seria z dodatkowym wyciszaniem

Po pierwszej próbie dodaliśmy [filtr](capacity_silence.py). Z ostatniej
ćwiartki danych treningowych wydzielamy walidację, a na poprzedzających
ją danych dopasowujemy sieć i model stały. Dla każdej cechy osobno
porównujemy wyłączenie, wagę stałą i wagę zmienną. Wagę zmienną g
zmniejszamy do `g³ / (g² + 0,25²)`. Dla g = 0,05 zostaje około 0,002,
a dla g = 0,90 około 0,836. Znak jest zachowany.

Walidacja sumuje logarytmy stosunków prawdopodobieństwa prawdziwych
wyników do równych szans. Cecha pozostaje wyłączona, gdy żadna wersja
nie osiąga `ln(8 / 0,05)`. Osiem to cztery cechy razy dwa warianty.
Po wyborze trybu modele uczą się ponownie na całym okresie treningowym.
Takie kryterium może pominąć słabą cechę lub zależność użyteczną tylko
w połączeniu z inną cechą. Skala 0,25 i progi są założeniami eksperymentu.

Nowe ziarna od 9400 do 9407 pozwalają porównać oba warianty na tych samych
nowych sztucznych historiach. [Druga seria](artifacts/set_capacity/filtered/summary.csv)
dała następujące wyniki.

| Miara | 6 neuronów | 6 neuronów z filtrem |
|---|---:|---:|
| Zysk dla zmiennej reguły | 88,7% | 91,8% |
| Poprawny znak przy pełnej aktywacji | 100% | 100% |
| Największy średni wpływ podczas ciszy względem pełnej siły | 19,3% | 9,1% |
| Zysk dla słabej reguły | poniżej zera | 0% |

W tej serii oba warianty przeszły robocze progi dla silnych reguł.
W każdej z ośmiu prób z silną zmianą filtr aktywował parę i trójkę
i wyciszył dwie pozostałe cechy. Przy czystym przypadku, słabej regule
i rzeczywistej historii wyłączył wszystkie cztery. Można to sprawdzić
w [decyzjach filtra](artifacts/set_capacity/filtered/modes.csv).

Kolumna `detected` w plikach z wynikami liczy przekroczenia progu dla
zaobserwowanego wyniku testu. Próg wynosi `ln(liczba modeli / 0,05)`
dla sześciu modeli w pierwszej i dwóch w drugiej serii. To porównanie
z równymi szansami w danej próbie. Nie uwzględnia wszystkich wcześniejszych
eksperymentów na rzeczywistej historii. Ocena rzeczywistych danych jest
eksploracyjna. Nie potwierdziliśmy przewagi predykcyjnej w grze.

## Odtworzenie

W plikach CSV scenariusz czysto losowy nosi nazwę `null`.
Przy wczytywaniu przez pandas użyj `pd.read_csv(path, keep_default_na=False, na_values=[""])`,
aby zachować tę nazwę.

```bash
venv/bin/python capacity_experiment.py --workers 2
venv/bin/python capacity_silence.py --workers 2
venv/bin/python capacity_view.py
venv/bin/python -m unittest discover
```
