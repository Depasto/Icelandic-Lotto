# Z_Numbers — wcześniejsza sieć z punktacją odległości indeksu

Ten dokument zachowuje opis i pomiary wcześniejszego celu `rank_points`:
kierunku oraz odległości indeksu jednej prognozy. **Aktualny cel to wspólne
liczby w rankingu 1000 kombinacji na jedno losowanie**, opisany w
[RANKING.md](RANKING.md). Domyślne ustawienia programu zmieniły się na
`--objective overlap --output artifacts/set_overlap`. Polecenia odtwarzające
wcześniejszy cel muszą jawnie zawierać
`--objective rank_points --output artifacts/set_model`.

`set_model.py` implementuje architekturę bez splajnów. Jej wejściem jest
cała znana historia jako zbiór datowanych rekordów. Ostatnie losowanie nie
jest osobnym wejściem sieci. Poprzedni rzeczywisty wynik służy wyłącznie do
oceny kierunku przy naliczaniu punktów; pozostaje także zwykłym rekordem w zbiorze.

## Uruchomienie i obciążenie laptopa

Poniższe polecenie **nie trenuje sieci**. Wczytuje i sprawdza Excela, daty,
zakresy liczb i podziały, a następnie zapisuje plan do
`artifacts/set_model/preparation.json` ze statusem `not_trained`:

```bash
venv/bin/python set_model.py --objective rank_points --output artifacts/set_model
```

Jawne uruchomienie krótkiego treningu, z jednym wątkiem CPU, bez GPU:

```bash
venv/bin/python set_model.py --objective rank_points --output artifacts/set_model \
  --train --candidates 64 --max-iter 30 --max-seconds 5 \
  --test-start-date 2019-09-21 --test-end-date 2026-09-05
```

Skrypt ogranicza pule wątków bibliotek numerycznych do jednego. Są dwa warianty
sieci, każdy w dwóch podziałach walidacyjnych, następnie jedno dopasowanie przed
testem i jedno końcowe: **łącznie sześć dopasowań**. `--max-seconds 5` daje
30 sekund łącznego budżetu optymalizatorów. Odczyt danych, przygotowanie przykładów
i ocena zajmują dodatkowy czas. Pojedyncze rozpoczęte obliczenie funkcji celu
kończy się przed zatrzymaniem, więc limit nie jest twardym limitem całego procesu.
Limit iteracji także może zakończyć dopasowanie wcześniej. Raport zapisuje stan
optymalizatora każdego dopasowania; krótki trening może nie osiągnąć zbieżności.
Jeden wątek może nadal intensywnie korzystać z jednego rdzenia.

Domyślny limit przy jawnym `--train` to 10 sekund na dopasowanie, 150 iteracji
i 128 kandydatów. Nie uruchamia się automatycznie żaden trening w tle. Dotychczasowe
artefakty splajnów w `artifacts/` pozostają osobno. Kolejny trening w tym samym
katalogu `--output` zastępuje zapisane tam artefakty. Zachowane raporty poprzedniego
pomiaru nie są automatycznie aktualizowane po zmianie celu programu ani danych.

Do treningu na innej maszynie wystarczy skopiować projekt wraz z folderem
`tylkoexcel` i plikiem `number_ranges.json`, zainstalować `requirements-model.txt`
w tamtejszym środowisku Python i wykonać polecenie z `--train`. Minimum kodu:
`set_model.py`, `set_network.py`, `set_data.py`, `model.py`, `spline_network.py`,
`number_ranges.py`, `scoring.py`, `overlap_scoring.py` i `portfolio.py`.
Program sam niczego nie wysyła, nie wybiera
usługi chmurowej ani nie nalicza opłat. Wysyłka danych i wybór płatnej usługi
wymagają osobnej decyzji.

## Co sieć rzeczywiście uczy

Dla rekordu historycznego model otrzymuje 98 cech: obecność liczb 1–45,
wycentrowaną względem dostępnej wtedy puli; maskę dostępności liczb; pięć
uporządkowanych liczb podzielonych przez wielkość puli; znormalizowany indeks
kombinacji; rozmiar puli oraz datę. Skala dat jest ustalana tylko na danych
treningowych. Maska dostępności pozwala odróżnić liczbę nieobecną w losowaniu
od liczby, która wtedy jeszcze nie należała do puli.

Wspólna uczona warstwa `tanh` koduje każdy rekord w wektor 8 lub 12 wartości.
Średnie tych wektorów i ich kwadratów tworzą kontekst całego zbioru.
Obie operacje są niezmienne na przestawienie rekordów, jeśli daty pozostają
przypisane do właściwych wyników. Nie usuwa to informacji o czasie: data jest
cechą każdego rekordu. Powtórzone kombinacje z różnych dat pozostają rekordami.
Do kontekstu dochodzą data prognozy, bieżąca pula i liczba wcześniejszych rekordów.

Druga część sieci łączy kontekst z 53 cechami konkretnej legalnej kombinacji.
Warstwa 16 neuronów `tanh` zawiera nieliniową interakcję historii z kandydatem,
a liniowe wyjście daje ocenę kandydata. Encoder historii i sieć oceniająca uczą
się razem przez gradient. To jedna warunkowa funkcja `S(kombinacja, historia, data, pula)`.
Nie jest to bezpośrednia ekstrapolacja poprzedniej kombinacji.

Sieć ocenia skończoną listę kandydatów: deterministyczną siatkę indeksów,
próbkę pseudolosową oraz kandydatów przy średniej i medianie dotychczasowych
znormalizowanych indeksów. Kandydaci powstają bez znajomości przyszłego wyniku.
Pełna odpowiedź nie jest dopisywana do listy ani w treningu, ani w teście.
To ogranicza koszt obliczeń, ale oznacza, że model **nie przeszukuje wszystkich
C(N,5) kombinacji**. Liczba kandydatów jest raportowana. Każda kombinacja ma
pięć różnych liczb w odpowiedniej puli i nie wystąpiła wcześniej w historii.

Podczas uczenia softmax ocen określa preferencje wyboru. Maksymalizowana jest
średnia punktacja kandydatów, z karą L2 i regularyzacją entropii. Punktacja celu
`rank_points`:

```text
20 × poprawny kierunek + 80 × (1 − |indeks prognozy − indeks wyniku| / C(N,5))
```

Kierunek porównuje znormalizowany indeks prognozy i wyniku z ostatnim rzeczywistym
indeksem, znormalizowanym według jego własnej historycznej puli. Te preferencje
**nie są skalibrowanymi prawdopodobieństwami następnego losowania**. W prognozie
wybierany jest kandydat o największej ocenie.

## Sprawdzenie regularności i przeuczenia

Bez jawnych dat granica testu zależy od liczby wszystkich rekordów, nie od liczby
przykładów po pominięciu początkowych celów. Polecenie powyżej ustala daty, aby
zachować wcześniejsze 362 obserwacje testowe także po dopisaniu nowego wyniku.
W historycznym pomiarze dla 1808 losowań pierwsze 1446 tworzyło część
rozwojową, a ostatnie 362 — test od 2019-09-21 do 2026-09-05. Początkowe
64 losowania tworzą kontekst, choć nie mają własnej etykiety treningowej.

Dwa podziały wewnętrzne są chronologiczne: uczymy na pierwszej połowie części
rozwojowej i oceniamy następną ćwiartkę, potem uczymy na pierwszych trzech
czwartych i oceniamy ostatnią ćwiartkę. Parametry wybiera średnia punktacja tych
walidacji. Normalizacja i wagi powstają wyłącznie z odpowiednich prefiksów.

Podczas testu wagi są zamrożone. Przed każdą kolejną prognozą do zbioru znanych
rekordów dochodzą faktyczne wcześniejsze wyniki. Jest to test sekwencyjny, bez
ponownego uczenia wag po każdym losowaniu. Średnia, mediana i poprzednia wartość
korzystają z tej samej przeszłości i reguły wykluczania całych kombinacji.
Sam wysoki procent poprawnego kierunku nie wystarcza: trzeba pobić te punkty
odniesienia. Ostatni okres był oglądany przy wcześniejszych modelach, więc wyniki
pozostają eksploracyjne; potwierdzenie przewagi wymaga późniejszych obserwacji.
Taki protokół ogranicza wyciek danych, ale nie dowodzi braku przeuczenia.

Historia zawiera dwa ponowne wystąpienia pełnych kombinacji. Zostają w danych,
ale zakaz powtórzeń w prognozie uniemożliwia ich dokładne trafienie. Raport
pokazuje te przypadki, także oddzielnie dla testu. Błąd indeksu nie jest tym
samym co liczba trafionych kul; oba wyniki są podawane oddzielnie.

## Artefakty po treningu

- `report.json`: walidacja, test, baselines, punktacja według puli, limity i stan optymalizatorów.
- `backtest.csv`: każda prognoza testowa, kierunek, punkty i porównania.
- `evaluation_model.joblib`: model wyuczony wyłącznie przed testem.
- `model.joblib`: końcowy model wyuczony na całej dostępnej historii.
- `next_candidates.csv`: uporządkowana lista ocenionych kandydatów na kolejną datę.

Domyślna kolejna data to siedem dni po ostatnim rekordzie, a nie pierwsze
przyszłe losowanie względem dzisiejszego dnia. Po dopisaniu wyniku z 2026-09-12
byłaby to data 2026-09-19. Zapisane wcześniej artefakty nadal zawierają oryginalną
prognozę na 2026-09-12; dodanie rekordu do Excela nie zmienia wag ani tych artefaktów.
Można podać późniejszą datę przez `--next-date RRRR-MM-DD`.

Wyników zapisanej wcześniejszej sieci splajnowej nie należy przedstawiać jako
wyników tej architektury. Własny krótki pomiar nowej sieci opisano poniżej.

## Wyniki krótkiego pomiaru

Wykonano wcześniejszy trening celu odpowiadającego obecnemu `--objective rank_points`
z `--candidates 64 --max-iter 30 --max-seconds 5`, zapisany w `artifacts/set_model`,
na jednym wątku CPU, bez GPU. Cały proces z odczytem Excela, walidacją, testem
oraz zapisem artefaktów trwał **18,43 s**. Zużył 17,90 s czasu użytkownika CPU,
a szczytowe użycie pamięci wyniosło około **313,71 MiB**. Proces miał obniżony
priorytet (`nice 10`) i dodatkowy zewnętrzny limit 90 s, którego nie osiągnął.
To pomiar tego uruchomienia, nie gwarancja czasu na innym sprzęcie.

Sześć optymalizacji zajęło łącznie 7,09 s. Każda zatrzymała się na limicie
30 iteracji; **żadna nie zgłosiła zbieżności**. Wybrany wariant ma 12 neuronów
encodera, 16 neuronów wspólnej warstwy oceniającej i **2500 uczonych parametrów**.
Jest to krótka próba architektury, a nie jej ostatecznie wyuczony wariant.

Wyniki 362 prognoz testowych od 2019-09-21 do 2026-09-05:

| Metoda | Poprawny kierunek | Średnia punktacja / 100 | Pełne trafienia |
| --- | ---: | ---: | ---: |
| Sieć zbiorowa — dawny cel indeksowy | 259/362 — 71,55% | 74,654 | 0 |
| Historyczna mediana | 260/362 — 71,82% | 74,836 | 0 |
| Historyczna średnia | 259/362 — 71,55% | 74,770 | 0 |

Sieć uzyskała o 0,182 punktu mniej niż mediana. Ten pomiar **nie wykazał
przewagi nad prostymi punktami odniesienia ani wartościowego trendu**.
Dłuższy trening może zmienić wynik, ale nie gwarantuje poprawy. Obserwowany już
wcześniej test pozostaje eksploracyjny i nie dowodzi braku przeuczenia.

W żadnej z 362 testowych list po 64 kandydatów nie znalazła się rzeczywista
pełna kombinacja. W tym konkretnym przebiegu nawet idealny wybór z listy
nie mógł więc dać pełnego trafienia. Jest to ograniczenie generatora kandydatów,
które trzeba uwzględnić obok jakości ich oceny przez sieć. Raport zapisuje
liczbę rzeczywistych odpowiedzi obecnych na listach oddzielnie od trafień modelu.

Pomiary i szczegóły wszystkich dopasowań zapisano w
`artifacts/set_model/report.json`, a pojedyncze prognozy w `backtest.csv`.
Testy poprawności obejmują gradienty, przepływ informacji przez historię,
niezmienniczość na przestawienie rekordów, wykluczenia kombinacji i mały pełny
przebieg syntetyczny. Przy tamtym pomiarze przechodziły **62 testy** ówczesnych wersji:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/z-numbers-matplotlib venv/bin/python -m unittest -v test_model test_spline_network test_scoring test_direction test_set_data test_set_network test_set_pipeline
```

Ten zestaw testów nie uruchamia pełnego treningu na rzeczywistych danych.

## Aktualizacja historii i analiza wyniku z 2026-09-12

Użytkownik podał wynik `1,3,9,19,45` i potwierdził datę 2026-09-12. Rekord
zapisano w `tylkoexcel/uzupelnienia_uzytkownika.xlsx`, wczytywanym przez wspólny
loader. Historia zawiera teraz **1809 losowań i 1807 unikalnych kombinacji**,
w tym 67 losowań z puli 1–45. Poprzednie rekordy zachowano. Wagi modelu oraz
historia zapisana w jego starym pliku pozostają z przebiegu do 2026-09-05.
Przy kolejnej prognozie trzeba wczytać aktualną historię z Excela; nie wolno
traktować dopisania rekordu jako ponownego wyuczenia wag.

Oryginalny typ `5,14,19,22,41` miał indeks 529428, a rzeczywisty wynik ma indeks
16355. Błąd wynosi **513073**, czyli około **41,99%** wszystkich C(45,5) kombinacji.
Kierunek spadku względem poprzedniego losowania był prawidłowy; punktacja wyniosła
66,40/100. Nie zmieniono wcześniejszej prognozy po poznaniu wyniku.

Lista 64 propozycji obejmowała cały zakres indeksów 0–1221758. Zawierała kandydata
o indeksie **11059**, tylko **5296** od odpowiedzi, ale sieć umieściła go na
63. miejscu z 64. Sama prawidłowa kombinacja, oceniona później tymi samymi wagami
i na historii kończącej się 2026-09-05, zajęłaby 63. miejsce wśród 65 propozycji.
Jest to analiza po poznaniu odpowiedzi, nie dodatkowy wynik prognostyczny.

Większa lista poprawiłaby pokrycie przestrzeni, lecz ten przypadek ujawnia też
błędną preferencję sieci. Punktacja za odległość indeksu może sprzyjać wynikom
środkowym, jeśli sieć nie wykrywa użytecznej zależności warunkowej. Nie dostrajano
modelu ani generatora do tej jednej ujawnionej kombinacji. Szczegóły aktualizacji
i analizy są w `artifacts/set_model/history_update_2026-09-12.json`.
