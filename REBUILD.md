# Przebudowa modelu Z_Numbers

## Aktualny stan, sprawdzony w kodzie

To opis działającej wersji i projekt jej następcy. Poniższa proponowana
architektura nie została jeszcze zaimplementowana ani wytrenowana.

Aktualny model to własna implementacja sieci typu Deep Sets w NumPy i SciPy.
Wybrany wariant ma 1976 uczonych parametrów. Zapisany model końcowy wykorzystuje
1809 losowań do 2026-09-12. Wagi testowe pochodziły wyłącznie z 1446 obserwacji
sprzed okresu 2019-09-21–2026-09-05; test obejmował 362 losowania.

Przepływ danych:

1. Każde historyczne losowanie otrzymuje 98 cech: 45 wycentrowanych wskaźników
   obecności liczb, 45 wskaźników dostępności w historycznej puli, pięć
   uporządkowanych liczb podzielonych przez wielkość puli, indeks kombinacji
   w skali 0–1, wielkość puli i datę.
2. Wspólna warstwa `98 -> 8`, z aktywacją `tanh`, koduje każdy rekord.
3. Średnie ośmiu aktywacji i średnie ich kwadratów dają 16 wartości opisujących
   całą wcześniejszą historię. Data prognozy, bieżąca pula i liczba rekordów
   dodają trzy cechy. Kontekst ma więc 19 wartości.
4. Oddzielny, nieuczony generator tworzy 4096 legalnych kandydatów. Używa siatki
   indeksów, próbek pseudolosowych i punktów przy średniej oraz medianie historii.
   Każdy kandydat ma 53 cechy.
5. Projekcje kontekstu i kandydata spotykają się w warstwie 16 neuronów `tanh`.
   Wyjście daje jedną ocenę. Sortowanie tych ocen wybiera ranking 1000 zestawów.

Wzory działającej sieci:

```text
e_i = tanh(W_e x_i + b_e)
h_t = [mean(e_i), mean(e_i^2), data_t, pula_t, liczność_t], dla i < t
s(C,H_t) = v^T tanh(W_c x_C + W_h h_t + b)
```

Uczenie korzysta z 64 kandydatów na historyczny cel. Punkty za 0–5 wspólnych
liczb wynoszą odpowiednio `0, 1, 3, 20, 60, 100`. Softmax ocen wyznacza preferencje
wyboru, a gradient maksymalizuje średnią nagrodę pojedynczego kandydata.
Dochodzi regularyzacja L2 i kara za nadmierną koncentrację preferencji.
Oceny nie są skalibrowanymi prawdopodobieństwami następnego wyniku.

Wybór konfiguracji w walidacji uwzględnia najlepsze trafienie całego pakietu
1000, ale funkcja straty podczas uczenia nie optymalizuje tego pakietu
bezpośrednio. Ostatni krótki trening zatrzymał się na 30 iteracjach L-BFGS;
optymalizator nie zgłosił zbieżności.

## Ograniczenia, które ma usunąć przebudowa

- Historia jest mocno kompresowana do momentów ośmiu uczonych cech. To może
  utrudniać reprezentowanie różnych okresów i lokalnych zależności; sam wymiar
  nie dowodzi jednak, że właśnie to spowodowało słaby wynik.
- Przy 64 kandydatach przypadki 4/5 i 5/5 są rzadkimi zdarzeniami treningowymi.
  Duża nagroda nie zastępuje brakujących przykładów.
- Generator nie jest uczony. Sieć ocenia tylko jego propozycje.
- Wysokie oceny pojedynczych zestawów mogą prowadzić do dużego pokrywania się
  możliwości oferowanych przez cały pakiet.
- Dane do rozwoju i wielokrotnie oglądany test pozostają eksploracyjne.
  Zmiana architektury nie pozwala obiecać przewagi prognostycznej.

## Proponowana architektura

### 1. Kontekst historii na kilku poziomach

Zachować wspólny encoder i całą wcześniejszą historię, a obok globalnej agregacji
udostępnić uczone agregacje czasowe oraz informacje o zmianach puli. Nie wprowadzać
sztywnego ograniczenia do ostatnich 16 rekordów. Rozdzielić informację
„liczba nie wystąpiła” od „liczba nie była jeszcze dostępna”. Dobór rozmiarów
warstw i regularizacji opierać na chronologicznej walidacji.

### 2. Uczenie rzeczywistej kombinacji

Model ma otrzymywać bezpośredni sygnał z każdego prawidłowego wyniku, zamiast
polegać wyłącznie na trafieniach w małej próbce propozycji.

Proponowany decoder opisuje pięć rosnąco uporządkowanych liczb:

```text
P(a,b,c,d,e | H,N) =
  P(a | H,N)
  P(b | a,H,N)
  P(c | a,b,H,N)
  P(d | a,b,c,H,N)
  P(e | a,b,c,d,H,N)
```

To zależności wewnątrz jednego prognozowanego zestawu. Poprzednie losowanie
pozostaje zwykłym rekordem w historii. Maski dopuszczalnych wartości wymuszają
rosnący porządek, brak powtórzeń i miejsce na pozostałe liczby. Każda kombinacja
ma wówczas jeden kanoniczny zapis, a decoder może tworzyć legalne propozycje.

Podstawowym celem uczenia byłaby ujemna logarytmiczna wiarygodność rzeczywistej
kombinacji. Pomocnicza gałąź obecności liczb może dostarczać dodatkowy sygnał,
z pomijaniem liczb niedostępnych w danym okresie. Nie zastępuje ona modelowania
zależności między pięcioma liczbami. Kalibrację ocen trzeba sprawdzić osobno.

### 3. Wybór całego pakietu 1000

Dobierać zestawy według przyrostu pokrycia wyników, z uwzględnieniem ocen modelu.
Główny cel użytkownika:

```text
P(istnieje C w pakiecie: |C przecięcie Y| >= 4 | H,N), przy |pakiet| = 1000
```

Uwzględnić dodatkowo trafienia 3/5 i 5/5 zgodnie z ustalonymi wagami. Ten cel
zależy od sumy możliwości oferowanych przez listę, a nie tylko od ocen jej
elementów. Liczba unikalnych czwórek jest pomocniczym wskaźnikiem; dokładne
pokrycie wymaga unii pełnych pięcioelementowych wyników, aby nie liczyć ich
wielokrotnie. Zakaz wcześniejszych pełnych kombinacji nadal obowiązuje
przy budowaniu listy prognoz.

## Kolejność wdrażania i oceny

1. Zaimplementować i sprawdzić selektor pakietu na niezmienionych ocenach sieci.
   Pozwoli to oddzielić poprawę pokrycia od poprawy uczenia.
2. Wprowadzić bezpośrednie uczenie kombinacji i sprawdzić decoder na małych
   pulach, gdzie można wyliczyć wszystkie prawdopodobieństwa i maski.
3. Porównać obie zmiany osobno oraz łącznie, wybierając ustawienia wyłącznie
   wewnątrz części rozwojowej.
4. Porównać po 1000 zestawów: losowanie, dobór według samego pokrycia, obecny
   model i nowy model. Dodatkowy wariant bez historycznej zawartości liczb
   ma sprawdzić, czy historia dostarcza użytecznej informacji.
5. Raportować 4+ jako główną miarę, 3+ i 5 jako dodatkowe; zachować równe pule,
   wykluczenia, daty testu oraz limit liczby proponowanych zestawów.

Pierwsze sprawdzenia mają pozostać krótkie, na jednym wątku CPU. Zachować
dotychczasowe modele, raporty i ranking jako punkt odniesienia. Wynik przyszłego
eksperymentu może nie wykazać przewagi — projekt nie zakłada istnienia sygnału.
