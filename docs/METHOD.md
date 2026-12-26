# Opis metody

**Status: wersja robocza z 25 grudnia 2026, niepotwierdzona przez promotorkę.**
Ten dokument jest aktualną specyfikacją projektu. Temat, zakres i pytania badawcze pochodzą z koncepcji
pracy (dokument poza repozytorium).

Gotowe są rama do oceny metod (patrz [README](../README.md)), generator
[danych syntetycznych](#dane-syntetyczne), [modele bazowe](#modele-bazowe-i-podział-w-czasie),
[korekta kalibracji](#4-korekta-kalibracji), [stały krok i proste punkty
odniesienia](#stały-krok-i-punkty-odniesienia) oraz [pięć metod porównawczych](#metody-porównawcze). Trzy zbiory
rzeczywiste i wyniki na ich okresach strojenia opisują osobne dokumenty: [Elec2](ELEC2.md), [NBA](NBA.md)
i [Bank Marketing](BANK.md). Autorska część algorytmu, czyli sygnały, propozycja z kilku kroków i bramka, nie jest jeszcze zaimplementowana ani sprawdzona
eksperymentalnie.

## Pomysł w skrócie

Kilka modeli zwraca prawdopodobieństwo klasy 1. Zespół tworzy ich średnią ważoną. Gdy dane się
zmieniają, wagi też powinny się zmienić, ale nie z powodu przypadkowych wahań. Dlatego jedna część
algorytmu szybko **proponuje** nowe wagi, a druga, nazywana **bramką**, sprawdza na nowych danych, czy
propozycja naprawdę zmniejsza błąd, i decyduje, jak daleko przesunąć wagi.

Po ujawnieniu etykiet paczki algorytm wykonuje cztery kroki, zawsze w tej kolejności:

1. **dowody**: czy wcześniejsza propozycja była lepsza od obecnych wag,
2. **propozycja**: nowe wagi z części szybkiej,
3. **decyzja**: bramka ustala długość kroku,
4. **korekta**: ponowne dopasowanie kalibracji.

Wyniki działają dopiero od następnej paczki.

## Oznaczenia

| Symbol | Znaczenie |
|---|---|
| $p_{ij}$ | prawdopodobieństwo klasy 1 dla obserwacji $i$ według modelu $j$ |
| $y_i$ | etykieta, 0 lub 1 |
| $M$ | liczba modeli bazowych |
| $w$ | wagi modeli: nieujemne, o sumie 1 |
| $w_{prev}$ | obecne wagi, przed aktualizacją |
| $v$, $v_{prev}$ | nowa propozycja wag i propozycja wcześniejsza |
| $q_i = \sum_j w_j p_{ij}$ | połączona predykcja przed korektą |
| $c(q)$, $c'(q)$ | korekta kalibracji i jej nachylenie |
| $\hat p_i(w) = c(q_i)$ | predykcja końcowa dla wag $w$ |

W koncepcji korekta ma symbol $g$, a jej drugi parametr symbol $c$. Tutaj korekta to $c(q)$ z parametrami
$a$ i $d$, ponieważ $g_i$ oznacza zysk.

## 1. Dowody: sygnały Q, U i D

**Status: niezaimplementowane.**

Wagi $w_{prev}$ są porównywane z wcześniejszą propozycją $v_{prev}$, wyłącznie na paczkach, których
etykiet ani te wagi, ani ta propozycja nie widziały. Domyślnie jest to jedna, najnowsza paczka.

Przy oknie 2, 4 lub 8 paczek na każdej paczce porównywane są wagi i propozycja, które obowiązywały **tuż
przed ujawnieniem jej etykiet**. Dla starszych paczek $w_{prev}$ i $v_{prev}$ oznaczają więc wartości
z tamtej chwili, a nie obecne wagi i najnowszą propozycję. Zyski ze wszystkich paczek okna są potem
łączone.

**Zysk** z propozycji dla jednej obserwacji (dodatni, gdy propozycja ma mniejszy błąd):

$$g_i = (\hat p_i(w_{prev}) - y_i)^2 - (\hat p_i(v_{prev}) - y_i)^2$$

Obie predykcje są liczone po korekcie. $\bar g$ to średnia z $g_i$.

**Propozycja, niezaimplementowana: jedna wspólna korekta.** Dla każdej paczki obie predykcje, $\hat p_i(w_{prev})$
i $\hat p_i(v_{prev})$, są liczone pod tą samą korektą: tą, która obowiązywała tuż przed ujawnieniem etykiet tej
paczki. Dzięki temu zysk pokazuje różnicę między wagami, a nie między korektami, a korekta nie zna ocenianych etykiet.

**Q, wielkość zysku.** $L$ to średni błąd kwadratowy wag $w_{prev}$ na tych samych paczkach,
a $r_{max}$ to względna poprawa uznawana za wyraźną:

$$Q = \min\left(1, \frac{\max(\bar g, 0)}{r_{max} \cdot L}\right)$$

**U, niepewność zysku.** Zyski $g_i$ są wielokrotnie losowane ze zwracaniem, blokami po 10 kolejnych
obserwacji. $U = 0$ oznacza zysk dodatni w każdym losowaniu:

$$U = \min(1,\ 2 \cdot \text{odsetek losowań, w których średni zysk} \le 0)$$

**D, zmiana danych widziana przez modele.** Statystyka Kołmogorowa-Smirnowa (KS) mierzy, jak bardzo
różnią się dwa rozkłady. Dla każdego modelu porównuje jego predykcje bez korekty z 4 ostatnich paczek
z okresem referencyjnym:

$$D = \text{clip}\left(\frac{\overline{KS} - \kappa_0}{\kappa_1 - \kappa_0},\ 0,\ 1\right)$$

$\overline{KS}$ to średnia po modelach. $\kappa_0$ to 95. percentyl tej samej statystyki w kolejnych oknach,
a $\kappa_1 = 2\kappa_0$. Okres referencyjny i zakres paczek do wyznaczenia $\kappa_0$ podają
[zasady strojenia](#progi-sygnału-d). D nie potrzebuje etykiet, ale nie wykrywa zmiany samego P(Y|X), czyli
zależności etykiety od cech.

## 2. Propozycja: część szybka

**Status: niezaimplementowane w całości.** Gotowy jest jeden [stały krok](#stały-krok-i-punkty-odniesienia), czyli
pojedyncza wersja z tego samego wzoru. Nie ma jeszcze kilku wersji działających równolegle ani ich łączenia. To
rozwiązanie znane z literatury. Będzie też osobną metodą porównawczą.

Nie wiadomo z góry, jak szybko reagować. Działają więc równolegle cztery wersje $m$ o stałych krokach
$\varepsilon_m$ równych 2, 5, 15 i 50%. Każda ma własne wagi $w_m$ i na 2 ostatnich paczkach szuka
nieujemnych wag o sumie 1, które minimalizują błąd oraz karę za odejście od jej poprzednich wag:

$$w^\top R\, w + \lambda_m \lVert w - w_{m,prev} \rVert^2, \qquad
\lambda_m = \bar m \left(\frac{1}{\varepsilon_m} - 1\right)$$

**Macierz R** opisuje błędy modeli i ich współzależność ($N$ to liczba obserwacji w oknie):

$$R = \frac{E^\top E}{N}, \qquad e_{ij} = c'(q_{0,i})\,(p_{ij} - q_{0,i}) + c(q_{0,i}) - y_i$$

$c$ to korekta z poprzedniego kroku, a $q_{0,i}$ to predykcja bez korekty, policzona z poprzednimi wagami
danej wersji. Wzór zastępuje korektę linią prostą wokół $q_{0,i}$, dzięki czemu zadanie pozostaje
kwadratowe. Bez korekty $e_{ij} = p_{ij} - y_i$.

**Skala kary** $\bar m$ to średnia po obserwacjach z wariancji $e_{ij}$ między modelami (dzielnik $M - 1$).
Dzięki niej ten sam krok znaczy to samo na różnych zbiorach.

**Połączenie wersji.** Większy udział ma wersja, która ostatnio miała mniejszy Log Loss:

$$\ell_m = 0{,}95 \cdot \ell_{m,prev} + \sum_{i \in \text{nowa paczka}} \text{LogLoss}_{i}(w_{m,prev}), \qquad
v = \frac{\sum_m e^{-\ell_m}\, w_m}{\sum_m e^{-\ell_m}}$$

Log Loss na nowej paczce jest liczony wagami $w_{m,prev}$, czyli **sprzed aktualizacji**. Nowe wagi $w_m$
znają już etykiety tej paczki, więc ocena nimi byłaby nieuczciwa.

**Stałe ustawienia wewnątrz bramki.** Propozycja używana przez bramkę ma zawsze okno 2 paczek i zapominanie
0,95. Nie przejmuje ustawień dostrojonych dla osobnej metody porównawczej z kilkoma stałymi krokami.

**Piąte źródło propozycji. Status: przyjęte, niezaimplementowane.** Obok czterech wersji o stałych krokach propozycja
dostanie piąte wagi: z DMA ze stałym zapominaniem 0,9. Cztery kroki i sama bramka zostają bez zmian. Wersja bez bramki
też dostanie to piąte źródło, bo inaczej porównanie z nią nie pokazywałoby wpływu samej bramki.

- Zmianę wybrano po próbie na 16 ziarnach, wykonanej poza tym repozytorium. Tutaj nie została jeszcze sprawdzona.
- Promotorka jeszcze jej nie potwierdziła.

## 3. Decyzja: bramka

**Status: niezaimplementowane.**

$$s = (1 - U) \cdot Q^{\,1 / (1 + bD)}, \qquad \eta = 0{,}02 + 0{,}98\, s, \qquad
w = w_{prev} + \eta\,(v - w_{prev})$$

- $s$ to siła dowodów, od 0 do 1.
- $\eta$ to długość kroku: 2% drogi do propozycji bez dowodów, 100% przy pełnych dowodach.
- D może tylko wzmocnić dowody pośrednie. Gdy nie ma zysku ($Q = 0$), sama zmiana danych nie wywołuje
  adaptacji.

To nadal regularyzacja o zmiennej sile, tak jak w pierwszej koncepcji. Te same wagi $w$ minimalizują:

$$\lVert w - v \rVert^2 + \lambda \lVert w - w_{prev} \rVert^2, \qquad \lambda = \frac{1}{\eta} - 1$$

Bez dowodów $\lambda = 49$, przy pełnych dowodach $\lambda = 0$.

**Przykład.** Propozycja zmniejsza błąd z 0,180 do 0,176, czyli o 2,2%. Przy $r_{max} = 0{,}05$ daje to
$Q \approx 0{,}44$. Dla $U = 0{,}2$ i $D = 0$ mamy $s \approx 0{,}36$ i $\eta \approx 0{,}37$. Waga
modelu równa 0,50 przy propozycji 0,72 wzrośnie do około 0,58.

## 4. Korekta kalibracji

**Status: zaimplementowana i przetestowana.** To znana metoda: skalowanie Platta zastosowane po połączeniu modeli.

**Intuicja.** Połączona predykcja może być systematycznie za wysoka, za niska, zbyt ostrożna albo zbyt pewna. Korekta
porównuje niedawne predykcje z etykietami i poprawia taki wspólny błąd. $d$ przesuwa wszystkie predykcje w górę lub
w dół, a $a$ zmienia ich pewność: $a > 1$ odsuwa je od 0,5, a $a < 1$ przybliża.

$$c(q) = \sigma(a \cdot \text{logit}(q) + d), \qquad c'(q) = \frac{a \, c(q)\,(1 - c(q))}{q\,(1 - q)}$$

$\sigma$ to funkcja logistyczna. Przed obliczeniami $q$ jest przycinane do przedziału [0,001; 0,999]. Nachylenie
$c'(q)$ jest potrzebne przy [doborze wag](#stały-krok-wzory).

**Dopasowanie.** Po każdej zmianie wag $a$ i $d$ są liczone od nowa na 12 ostatnich ujawnionych paczkach (na początku
na tylu, ile jest), z $q$ policzonym **z nowych wag**:

$$\min_{a,\,d}\ \sum_i \text{LogLoss}_i + 0{,}5\left((a - 1)^2 + d^2\right), \qquad
\text{LogLoss}_i = \ln(1 + e^{z_i}) - y_i z_i, \quad z_i = a \cdot \text{logit}(q_i) + d$$

- Drugi składnik łagodnie przyciąga do $a = 1$ i $d = 0$, czyli do braku korekty. Dzięki niemu parametry są zawsze
  skończone, więc etykiety nie są wygładzane. Przed pierwszym dopasowaniem $a = 1$ i $d = 0$.
- Zadanie jest wypukłe, ma więc jedno minimum. Znajduje je metoda Newtona, zawsze startująca z $a = 1$ i $d = 0$. Krok,
  który zwiększyłby wartość funkcji, jest skracany.
- Postać LogLoss z $z_i$ nie wymaga liczenia logarytmu z liczby bliskiej 0. Newton ze skracaniem kroku i taka
  postać straty to podejście opisane przez Lina, Lina i Wenga (2007).

**Przykład.** 400 obserwacji ma $q = 0{,}5$, a 320 z nich ma etykietę 1. $\text{logit}(0{,}5) = 0$, więc $a$ nie ma
wpływu na wynik i zostaje równe 1. Z równania $400\,(\sigma(d) - 0{,}8) + d = 0$ wychodzi $d \approx 1{,}3651$, czyli
$c(0{,}5) \approx 0{,}7966$. To trochę mniej niż 0,8 z powodu przyciągania.

**Kolejność.** Wagi są dobierane z korektą z poprzedniego kroku, a dopiero potem korekta jest dopasowywana do nowych
wag. Obie działają od następnej paczki.

**Gdzie to jest.** `PlattCorrection` i `fit_platt` w `correction.py`, okno w `config/default.toml` (sekcja `[fusion]`).
Testy w `tests/test_correction.py` sprawdzają ręczny przykład, zerowy gradient w znalezionym punkcie, dane, które
nie wymagają korekty, zgodność nachylenia z pochodną liczbową oraz to, że z 20 paczek liczy się dokładnie 12 ostatnich.

**Dlaczego okno ma 12 paczek, a nie 8.** Pierwsza wersja miała okno 8 paczek. Zmianę trzeba opisać uczciwie:

- Wprowadzono ją **po zobaczeniu wyników** z oknem 8, w których korekta pogorszyła stały krok w siedmiu z ośmiu
  scenariuszy. Nie jest to więc ustawienie wybrane z góry.
- Wybrano ją w próbie poza tym repozytorium, na osobnych ziarnach: warianty porównano na ziarnach 200-205, a sprawdzono
  na 300-315. Okno 12 dodano do tego sprawdzenia dopiero po zobaczeniu wyników dla okien 8 i 16.
- Ziarna testowe 5000-5099 nie były przy tym użyte.
- Zmiana ma koszt: korekta wolniej reaguje na zmianę udziału klas, bo dłużej pamięta stare dane.
- Promotorka jeszcze jej nie potwierdziła.

Siła przyciągania 0,5 została bez zmian i nie jest strojona. Porównanie obu okien jest w części
[Okno korekty: 8 i 12 paczek](#okno-korekty-8-i-12-paczek).

**Wynik.** Korekta jest konieczna przy zmianie udziału klas, ale w pozostałych scenariuszach nadal lekko zwiększa błąd
stałego kroku. Liczby są w części [Co daje korekta](#co-daje-korekta).

## Wartości startowe

Poniższe wartości dotyczą algorytmu z bramką, są punktem wyjścia i **nie pochodzą z literatury**. Sprawdzane
wartości strojonych parametrów są w [siatkach](#siatki-po-24-ustawienia).

| Parametr | Wartość | Strojony |
|---|---|---|
| $r_{max}$ | 0,05 | tak |
| okno dowodów | 1 paczka (do wyboru 1, 2, 4 lub 8) | tak |
| $b$ | 1 | nie |
| kroki $\varepsilon_m$ | 2, 5, 15, 50% | nie |
| zapominanie w piątym źródle (DMA) | 0,9 | nie |
| zapominanie w propozycji | 0,95 | nie |
| okno propozycji / D / korekty | 2 / 4 / 12 paczek | nie |

## Różnice względem pierwszej koncepcji

| Obszar | Pierwsza koncepcja | Obecnie | Powód |
|---|---|---|---|
| Reguła adaptacji (8.1) | $\lambda$ liczona wprost z D, Q i U według przykładowego wzoru | osobna propozycja i bramka; $\lambda = 1/\eta - 1$ | stary wzór przy D = 0 nigdy nie pozwalał na pełną adaptację, a skala $\lambda$ zależała od zbioru |
| Sygnał Q | dowody zmiany jakości, bez wzoru | względny zysk propozycji na danych, których nie widziała | odpowiada wprost na pytanie, czy zmiana się opłaca |
| Sygnał U | niepewność oszacowań, bez wzoru | jak często zysk znika w losowaniu blokowym | uwzględnia wielkość próby i zależność kolejnych obserwacji |
| Sygnał D | zmiana rozkładu cech | zmiana rozkładu predykcji modeli; wersja z cech jako ablacja | pomija zmiany cech, których modele nie używają |
| Kalibracja (składnik C) | opcjonalny składnik funkcji celu | korekta Platta po połączeniu modeli, uwzględniona przy doborze wag | Brier Score już zawiera błąd kalibracji, a średnia skalibrowanych prognoz nie musi być skalibrowana |
| Element autorski | optymalizacja wag z dynamiczną regularyzacją | tylko reguła z bramką i warunki jej opłacalności | samo zadanie optymalizacji wag jest znane z literatury |
| Metoda literaturowa | DMA lub DWM | DMA, QP-Bayes i BOA | DWM zwraca etykiety, a nie prawdopodobieństwa; BOA samo ustala tempo zmian, więc jest wymagającym rywalem |

Koncepcja opisuje także zmiany hipotezy, protokołu oceny, scenariuszy i zbiorów danych.

## Co jest znane, a co sprawdzamy

- Sama idea bramki jest znana: model warto zmieniać tylko wtedy, gdy zysk przewyższa koszt
  (Žliobaitė i in., 2015). Częściowy krok zależny od zysku stosują Metelli i in. (2021), a aktualizację
  tylko po istotnej poprawie Davis i in. (2019).
- Niesystematyczny przegląd nie znalazł pracy z takim samym połączeniem dla wag klasyfikatorów
  w strumieniu danych. To za mało, aby nazwać rozwiązanie nowym.
- Han, Zhang i Wang (2026) rozwiązują zadanie optymalizacji o tej samej postaci co część szybka.
- Kilka kroków działających równolegle to pomysł z prac Zhanga i in. (2018) oraz Bernaciaka i Griffina
  (2024).

**Teza do sprawdzenia:** podobny błąd przy stabilniejszych wagach. To nie jest wynik.

## Dane syntetyczne

**Status: zaimplementowane i przetestowane.** Na ziarnach rozwojowych potwierdzone są oba założenia
o modelach bazowych: [zamiana miejsc](#sprawdzenie-czy-wagi-mają-na-co-reagować) i
[uzupełnianie się](#sprawdzenie-czy-mieszanka-modeli-jest-lepsza-od-najlepszego-modelu).

### Intuicja

W danych rzeczywistych nie wiadomo dokładnie, co się zmieniło i kiedy. Dlatego najpierw używamy
sztucznych danych, w których znamy rodzaj, siłę i moment zmiany oraz prawdziwe prawdopodobieństwo $p$
klasy 1 dla każdego wiersza. Etykieta jest losowana z tym prawdopodobieństwem, więc nawet idealny model
będzie się czasem mylił.

Prawdziwe $p$ służy wyłącznie do oceny. Nie trafia do strumienia ani do historii, więc żadna metoda nie
może go zobaczyć.

### Wzory

Każdy wiersz ma pięć niezależnych cech $x_1, \dots, x_5$ z rozkładu $N(0, 1)$. $\sigma$ to funkcja
logistyczna, a $k$ to siła zmiany (`concept_strength`, a w `concept_partial` osobne `partial_strength`):

$$p_{stare} = \sigma(x_1 + x_2 + x_3 x_4), \qquad
p_{nowe} = \sigma(x_1 + x_2 + (1 - 2k)\, x_3 x_4), \qquad y \sim \text{Bernoulli}(p)$$

Przy $k = 0$ nic się nie zmienia, przy $k = 0{,}5$ iloczyn $x_3 x_4$ znika całkowicie, a przy $k = 1$
wraca z odwrotnym znakiem. W `concept_partial` $k = 0{,}3$, więc iloczyn zostaje, ale z mnożnikiem
$1 - 2 \cdot 0{,}3 = 0{,}4$.

**Przykład.** Dla $x = (1, 0, 1, 1, 0)$ stare $p = \sigma(2) \approx 0{,}8808$. Po zmianie częściowej
$p = \sigma(1 + 0{,}4) \approx 0{,}8022$, a gdy iloczyn znika, $p = \sigma(1) \approx 0{,}7311$.

Cecha $x_5$ nie wpływa na etykietę i nigdy nie jest przekazywana modelom bazowym. Modele dostają cechy
$x_1, \dots, x_4$.

**Zmiana stopniowa.** Udział nowej relacji $m_i$ rośnie liniowo od 0 do 1. $i$ to numer wiersza,
a $i_0$ to pierwszy wiersz po zmianie:

$$p_i = (1 - m_i)\, p_{stare} + m_i\, p_{nowe}, \qquad
m_i = \text{clip}\left(\frac{i - i_0}{\text{gradual\_batches} \cdot \text{batch\_size}},\ 0,\ 1\right)$$

To to samo, co losowanie każdej etykiety ze starej albo nowej relacji, przy czym nowa jest wybierana
z prawdopodobieństwem $m_i$.

**Zmiana udziału klas.** Udział klasy 1 zmienia się z 0,5 na $\pi$ (`class_share_after`), a rozkład cech
wewnątrz każdej klasy, czyli P(X|Y), zostaje taki sam. Najpierw losowana jest etykieta, a potem cechy:
wiersz z $N(0, 1)$ jest przyjmowany z prawdopodobieństwem $p_{stare}(x)$ dla klasy 1
i $1 - p_{stare}(x)$ dla klasy 0. Odrzucony wiersz jest losowany ponownie. Prawdziwe prawdopodobieństwo
wynosi wtedy:

$$p = \sigma\left(x_1 + x_2 + x_3 x_4 + \ln\frac{\pi}{1 - \pi}\right)$$

Wzór wynika z twierdzenia Bayesa i z tego, że stary udział klasy 1 to dokładnie 0,5. Zmiana znaków
$x_1$, $x_2$ i $x_3$ nie zmienia rozkładu cech, a zamienia $p_{stare}$ na $1 - p_{stare}$, więc obie
klasy są równie częste. To samo dotyczy nowej relacji, dlatego zmiana samej relacji nie zmienia udziału
klas.

### Scenariusze

Paczki są liczone od 0. Zmiana zaczyna się w pierwszym wierszu paczki `change_batch`. Wyjątkiem jest `concept_gradual`: ze wzoru
wychodzi tam w pierwszym wierszu $m_i = 0$, więc pierwszy zmieniony wiersz to drugi wiersz tej paczki.

| Scenariusz | Co się zmienia | Co zostaje bez zmian | Skutek uboczny |
|---|---|---|---|
| `no_drift` | nic | wszystko | brak |
| `unused_feature` | średnia $x_5$ | P(Y\|X), $x_1, \dots, x_4$, etykiety | brak |
| `data_drift` | średnia $x_1$ | P(Y\|X), pozostałe cechy | rośnie udział klasy 1 |
| `concept_sudden` | P(Y\|X), od razu | P(X), udział klasy 1 | brak |
| `concept_gradual` | P(Y\|X), stopniowo | P(X), udział klasy 1 | brak |
| `both` | średnia $x_1$ i P(Y\|X), jednocześnie | pozostałe cechy | rośnie udział klasy 1 |
| `class_share` | udział klasy 1 | P(X\|Y) | zmieniają się też P(X) i P(Y\|X) |
| `concept_partial` | P(Y\|X), od razu, ale słabiej niż w `concept_sudden` | P(X), udział klasy 1 | brak |

- **`unused_feature` daje dokładnie te same wyniki co `no_drift`.** Modele nie dostają $x_5$, więc ich prognozy są
  identyczne. [Spokojny przypadek liczy się przez to podwójnie](#spokojny-przypadek-liczy-się-podwójnie) w każdej średniej
  z ośmiu scenariuszy.
- W `data_drift` przy domyślnych ustawieniach udział klasy 1 rośnie do około 0,73. To konsekwencja: większe
  $x_1$ oznacza większe $p$, choć zależność etykiety od cech jest ta sama.
- W `class_share` średnia $x_1$ spada do około -0,2, bo wiersze klasy 1, których jest teraz mniej, mają
  przeciętnie większe $x_1$.
- `concept_sudden` sprawdza **przełączanie się** między modelami, bo po zmianie jeden jest po prostu najlepszy.
  `concept_partial` sprawdza **łączenie** modeli, bo po zmianie żaden pojedynczy nie wystarcza.

Dla tego samego ziarna wszystkie scenariusze mają identyczne wiersze przed zmianą. Różnice między
scenariuszami wynikają więc ze zmiany, a nie z innego losowania. Cechy, etykiety i losowanie
z odrzucaniem korzystają z osobnych strumieni liczb losowych.

### Wartości startowe

Wartości **nie pochodzą z literatury**.

| Ustawienie | Wartość | Znaczenie |
|---|---|---|
| `n_batches` | 200 | liczba paczek |
| `change_batch` | 150 | pierwsza paczka po zmianie |
| `gradual_batches` | 20 | długość zmiany stopniowej w paczkach |
| `data_shift` | 1,5 | przesunięcie średniej cechy |
| `concept_strength` | 0,5 | siła zmiany relacji |
| `partial_strength` | 0,3 | siła zmiany relacji w `concept_partial` |
| `class_share_after` | 0,2 | udział klasy 1 po zmianie |

Modele bazowe uczą się na pierwszych 40% paczek, czyli przed każdą zmianą, a test obejmuje ostatnie 40%.
Zmiana w paczce 150 wypada więc wewnątrz testu: 30 paczek przed nią i 50 od niej do końca.

### Założenie o modelach

Regresja logistyczna korzystająca z samych cech nie może odtworzyć iloczynu $x_3 x_4$, a pozostałe modele
mogą się go nauczyć. **Założyliśmy**, że gdy iloczyn zniknie, modele zamienią się miejscami pod względem
błędu, więc wagi będą miały na co reagować. Wynik jest w części
[Sprawdzenie: czy wagi mają na co reagować](#sprawdzenie-czy-wagi-mają-na-co-reagować).

**Założyliśmy też**, że gdy iloczyn tylko osłabnie, LR będzie go pomijać, a pozostałe modele przeceniać.
Mieszanka powinna wtedy trafiać pomiędzy. Wynik jest w części
[Sprawdzenie: czy mieszanka modeli jest lepsza od najlepszego modelu](#sprawdzenie-czy-mieszanka-modeli-jest-lepsza-od-najlepszego-modelu).

### Nadwyżka błędu

Oczekiwany Brier Score prognozy $\hat p$ dzieli się na dwie części:

$$E[(\hat p - y)^2] = E[(\hat p - p)^2] + E[p(1 - p)]$$

Druga część wynika z losowości etykiet i żaden model jej nie usunie. Pierwsza to **nadwyżka błędu**.
Pokazuje, ile dałoby się jeszcze poprawić, ale można ją policzyć tylko wtedy, gdy znane jest $p$.

### Gdzie to jest w kodzie

| Element | Miejsce |
|---|---|
| ustawienia i ich sprawdzanie | `config/default.toml`, sekcja `[synthetic]`; `SyntheticSettings` w `config.py` |
| $p_{stare}$, $p_{nowe}$ | `old_probability`, `new_probability` w `synthetic.py` |
| $p$ po zmianie udziału klas | `class_share_probability` w `synthetic.py` |
| $m_i$ | `transition` w `synthetic.py` |
| scenariusze | `generate` w `synthetic.py` |
| nadwyżka błędu | `excess_error` w `metrics.py` |
| wykresy scenariuszy | `synthetic_figures.py` |
| testy | `tests/test_synthetic.py`, `tests/test_synthetic_figures.py` |

## Modele bazowe i podział w czasie

**Status: zaimplementowane i przetestowane.** Wyniki pochodzą wyłącznie z ziaren rozwojowych.

### Trzy okresy

Dane są dzielone na okresy w kolejności czasowej, zawsze na granicy paczki. Krótsza ostatnia paczka należy
do testu.

| Okres | Udział paczek | Paczki przy 200 | Do czego służy |
|---|---|---|---|
| uczenie | pierwsze 40% | 0-79 | uczenie modeli bazowych, potem modele są zamrożone |
| strojenie | następne 20% | 80-119 | rozgrzewka metod fuzji; w danych rzeczywistych także dobór parametrów |
| test | ostatnie 40% | 120-199 | ocena; w danych rzeczywistych używany raz, na samym końcu |

W danych syntetycznych parametry są dobierane na paczkach 120-199, ale tylko na ziarnach rozwojowych. Końcowa
ocena używa innych ziaren. Szczegóły są w [zasadach strojenia](#zasady-strojenia).

Strumień (`Stream`) zaczyna się po okresie uczenia, więc numeruje paczki od nowa: paczka 150 pełnych danych
to paczka 70 strumienia.

### Paczki różnej wielkości

Na danych syntetycznych i na Elec2 wszystkie paczki są równe. Na [NBA](NBA.md#podział) i [Bank Marketing](BANK.md#podział) paczka to całe
dni z co najmniej 50 meczami albo rozmowami, więc wielkości się różnią. Obowiązują wtedy trzy zasady:

- metody i korekta liczą **obserwacje, a nie paczki**: suma strat w oknie jest dzielona przez liczbę jego obserwacji,
- błąd, różnice między metodami i $\delta$ to średnie po obserwacjach, więc większa paczka waży więcej. W każdym losowaniu bloków
  suma strat jest dzielona przez wylosowaną liczbę obserwacji,
- okno, zapominanie i krok działają **raz na paczkę**, a ruch wag to zwykła suma po paczkach.

**Przykład.** Paczki mają 2 i 4 obserwacje, a ich średnie błędy to 0,1 i 0,4. Błąd wynosi $(2 \cdot 0{,}1 + 4 \cdot 0{,}4)/6 = 0{,}3$,
a nie 0,25. Przy równych paczkach obie średnie są takie same.

### Opóźnione etykiety a okres uczenia

Gdy etykiety przychodzą z opóźnieniem $k$ paczek (`label_delay`), na początku strumienia nie znamy jeszcze etykiet ostatnich
$k$ paczek okresu uczenia. **Dlatego nic, czego uczymy się w okresie uczenia, nie używa tych $k$ paczek:**

- końcowe uczenie modeli bazowych, razem ze skalowaniem cech, kończy się $k$ paczek wcześniej,
- walidacja, na której wybieramy ustawienia modeli, też kończy się $k$ paczek wcześniej; jej początek się nie zmienia,
- udziały klas z okresu uczenia są liczone bez tych paczek. Dotyczy to też P(UP) przy znanej poprzedniej etykiecie na Elec2
  i udziału wygranych gospodarzy na NBA.

Pominięte paczki nie wracają później: nie wchodzą do strumienia ani do udziału klasy 1. Strumień zaczyna się w tym samym
miejscu co bez opóźnienia. Gdyby dla walidacji nie została ani jedna paczka, program zatrzymuje się z komunikatem.

**Przykład.** Przy 200 paczkach i $k = 2$ modele uczą się na paczkach 0-77, a ustawienia są porównywane na 60-77. Pierwszą
prognozą strumienia jest nadal paczka 80, przed którą znamy etykiety paczek do 77.

Zasadę przyjęto po audycie kodu. Wszystkie dotychczasowe wyniki mają opóźnienie 0, więc nic się w nich nie zmienia.

### Dlaczego wag nie wolno liczyć na wierszach uczących

Model widział etykiety swoich wierszy uczących, więc jego błąd na nich jest sztucznie mały. Najbardziej
zyskują na tym modele, które łatwo zapamiętują dane, a nie te, które dobrze przewidują nowe. Wagi policzone
na takich wierszach nagradzałyby więc zapamiętywanie. Dlatego do strumienia trafiają tylko wiersze
późniejsze. Granicę wyznaczają same modele, a kod odrzuca dane, które nie zaczynają się dokładnie od wierszy
użytych do uczenia.

### Modele

Każdy model zwraca prawdopodobieństwo klasy 1. Kolumny macierzy P mają zawsze kolejność LR, RF, XGB, MLP.

| Model | Na czym polega | Sprawdzane ustawienia |
|---|---|---|
| regresja logistyczna (LR) | $\sigma$ z ważonej sumy cech, więc bez iloczynów cech | `C`: 0,01; 0,1; 1; 10 |
| Random Forest (RF) | średnia z wielu drzew uczonych na losowanych wierszach i cechach (Breiman, 2001) | 300 drzew; `min_samples_leaf`: 5, 20; `max_features`: `sqrt`, wszystkie |
| XGBoost (XGB) | suma drzew, z których każde poprawia błędy poprzednich (Chen i Guestrin, 2016) | krok 0,05; `max_depth`: 2, 4; liczba drzew: 100, 300 |
| MLP | sieć neuronowa z jedną warstwą ukrytą | neurony: 8, 32; `alpha`: 0,01, 1; do 1000 iteracji |

Siatki są wartościami startowymi i **nie pochodzą z literatury**.

- LR i MLP dostają cechy standaryzowane. Skalowanie jest częścią modelu i uczy się na tych samych wierszach.
- Modele nie są osobno kalibrowane. [Korekta](#4-korekta-kalibracji) działa dopiero po ich połączeniu.
- `random_state` każdego modelu wynika z ziarna, więc powtórzone uczenie daje identyczne P.
- **Tasowanie w MLP.** Sieć w każdej epoce czyta wiersze uczące w innej, losowej kolejności
  (`shuffle=True`, wartość domyślna). To nie jest wyciek, bo tasowanie dotyczy tylko wierszy uczących.
  Zakaz tasowania obejmuje podział na okresy i walidację. Wczesne zatrzymywanie jest wyłączone
  (`early_stopping=False`), ponieważ odkładałoby losową część wierszy na własną walidację.

### Wybór ustawień

Wybór korzysta tylko z okresu uczenia, również w kolejności czasowej:

1. każde ustawienie jest uczone na pierwszych 75% okresu uczenia (paczki 0-59),
2. Brier Score jest liczony na ostatnich 25% (paczki 60-79),
3. najlepsze ustawienie jest uczone ponownie na całym okresie uczenia.

Dla danych syntetycznych każdy model ma jedno ustawienie, o najniższym średnim Brier Score dla dziesięciu
ziaren rozwojowych. Dla każdego ziarna powtarzane jest tylko uczenie. Przy remisie wygrywa ustawienie
wcześniejsze w siatce.

**Dwa zestawy ziaren.** Ziarna 1000-1009 są rozwojowe: na nich wolno oglądać wyniki w trakcie budowy metody.
Ziarna 5000-5099 są zarezerwowane dla końcowych eksperymentów i nie były jeszcze użyte. Wykresy samych
danych syntetycznych korzystają z osobnego ziarna 42.

| Model | Wybrane ustawienie | Brier Score na walidacji | Na brzegu siatki |
|---|---|---|---|
| LR | `C` = 1 | 0,1949 | nie |
| RF | `min_samples_leaf` = 5, `max_features` = `sqrt` | 0,1832 | `min_samples_leaf` |
| XGB | `max_depth` = 4, 300 drzew | 0,1790 | `max_depth`, liczba drzew |
| MLP | 32 neurony, `alpha` = 1 | 0,1707 | neurony, `alpha` |

W siatkach z dwiema wartościami każda leży na brzegu, więc ta informacja jest naprawdę istotna tylko dla
LR. Nie wiadomo, czy większe drzewa w XGB albo większa sieć nie dałyby lepszego wyniku. Siatek modeli
bazowych nie rozszerzaliśmy. Żadne uczenie nie zostało przerwane limitem iteracji.

### Sprawdzenie: czy wagi mają na co reagować

**Wynik: założenie potwierdzone na ziarnach rozwojowych 1000-1009.**

Kryterium było ustalone przed obliczeniami: w `concept_sudden`, `concept_gradual` i `both` średnio najlepszy
model po zmianie musi być inny niż przed nią, i musi się to zdarzyć w co najmniej 8 z 10 ziaren.

Scenariusz `concept_partial` dodaliśmy później. Nie należy do tego kryterium, a w tabeli jest dla porównania.

Średnia nadwyżka błędu pomnożona przez 1000 (mniej znaczy lepiej). „Przed” to paczki 80-149, „po” to paczki
150-199, a w `concept_gradual` 170-199, czyli po zakończeniu przejścia. Przed zmianą wszystkie scenariusze
mają te same dane, więc wiersz „przed” jest wspólny.

| Scenariusz | LR | RF | XGB | MLP | Równe wagi | Najlepszy model | Inny niż przed zmianą |
|---|---|---|---|---|---|---|---|
| **przed zmianą**, wszystkie | 25,77 | 13,78 | 8,78 | 2,23 | 7,22 | MLP | |
| **po:** `no_drift` | 25,64 | 13,99 | 8,90 | 2,24 | 7,27 | MLP | 0 z 10 ziaren |
| `unused_feature` | 25,64 | 13,99 | 8,90 | 2,24 | 7,27 | MLP | 0 z 10 |
| `data_drift` | 20,80 | 14,25 | 10,27 | 2,44 | 6,82 | MLP | 0 z 10 |
| `concept_sudden` | 1,05 | 18,95 | 25,57 | 20,28 | 11,04 | LR | 10 z 10 |
| `concept_gradual` | 1,06 | 18,80 | 25,59 | 20,26 | 11,00 | LR | 10 z 10 |
| `both` | 0,93 | 17,94 | 24,71 | 14,98 | 9,52 | LR | 10 z 10 |
| `class_share` | 77,80 | 65,51 | 60,33 | 54,10 | 58,94 | MLP | 0 z 10 |
| `concept_partial` | 6,28 | 11,19 | 12,26 | 6,12 | 3,53 | MLP | 4 z 10 |

- **Gdy iloczyn znika**, LR przechodzi z ostatniego miejsca na pierwsze. Pozostałe modele nadal przewidują
  z iloczynem, którego już nie ma, więc tracą.
- **W `class_share`** kolejność modeli się nie zmienia, ale wszystkie zawyżają prawdopodobieństwo, bo znają
  stary udział klas. Wagi nie usuną wspólnego błędu. To zadanie dla [korekty kalibracji](#co-daje-korekta).
- **Równe wagi** nie są najlepsze ani przed zmianą, ani po niej, z wyjątkiem `concept_partial`. W pozostałych
  scenariuszach zawsze jest pojedynczy model o mniejszym błędzie.
- **W `concept_partial`** LR i MLP mają po zmianie prawie równy błąd, a równe wagi są lepsze od obu. To, który
  z tych dwóch modeli jest najlepszy, zależy od ziarna.

**Co z tego nie wynika.** Zmiana jest celowo silna i wyraźna, a w danych rzeczywistych różnice mogą być dużo
mniejsze. Wynik mówi tylko, że wagi mają na co reagować. Nie mówi, że zaplanowany algorytm zareaguje dobrze.

### Sprawdzenie: czy mieszanka modeli jest lepsza od najlepszego modelu

**Wynik: potwierdzone na ziarnach rozwojowych 1000-1009, w 10 z 10 ziaren.**

Kryterium było ustalone przed obliczeniami: po zmianie w `concept_partial` najlepsze stałe wagi mają mieć mniej
niż połowę nadwyżki błędu najlepszego pojedynczego modelu, średnio i w co najmniej 8 z 10 ziaren. Średnio
najlepszy model to ten o najniższym średnim błędzie, a w pojedynczym ziarnie najlepszy model tego ziarna.

**Najlepsze stałe wagi** to jeden zestaw wag dla całego okresu, który minimalizuje nadwyżkę błędu. $E$ to
macierz błędów $\hat p_j - p$ (wiersz: obserwacja, kolumna: model), a $n$ to liczba wierszy:

$$\min_w\ w^\top R\, w, \qquad R = \frac{E^\top E}{n}, \qquad w_j \ge 0, \quad \sum_j w_j = 1$$

Modele z dodatnią wagą tworzą jeden z 15 niepustych podzbiorów czterech modeli. Dla każdego podzbioru minimum
przy samym warunku sumy wynika z układu równań liniowych. Najlepsze z rozwiązań bez ujemnych wag jest więc
wynikiem dokładnym, a nie przybliżeniem.

**To nie jest metoda fuzji.** Te wagi korzystają z prawdziwego $p$ tych samych wierszy, na których są oceniane.
Są dolną granicą: żadne stałe wagi nie dadzą w tym okresie mniejszej nadwyżki błędu. Wagi zmieniane w czasie mogą
teoretycznie zejść niżej.

Wagi i błędy policzono osobno dla każdego ziarna, a potem uśredniono. Błędy są pomnożone przez 1000, a iloraz to
błąd najlepszych stałych wag podzielony przez błąd najlepszego modelu. Okresy są takie same jak wyżej.

| Scenariusz | LR | RF | XGB | MLP | Błąd najlepszych stałych wag | Błąd najlepszego modelu | Iloraz | Ziarna z ilorazem < 0,5 |
|---|---|---|---|---|---|---|---|---|
| **przed zmianą**, wszystkie | 0,00 | 0,00 | 0,07 | 0,93 | 2,18 | 2,23 (MLP) | 0,98 | 0 z 10 |
| **po:** `no_drift` | 0,00 | 0,00 | 0,07 | 0,93 | 2,20 | 2,24 (MLP) | 0,98 | 0 z 10 |
| `unused_feature` | 0,00 | 0,00 | 0,07 | 0,93 | 2,20 | 2,24 (MLP) | 0,98 | 0 z 10 |
| `data_drift` | 0,00 | 0,00 | 0,08 | 0,92 | 2,35 | 2,44 (MLP) | 0,97 | 0 z 10 |
| `concept_sudden` | 1,00 | 0,00 | 0,00 | 0,00 | 1,05 | 1,05 (LR) | 1,00 | 0 z 10 |
| `concept_gradual` | 1,00 | 0,00 | 0,00 | 0,00 | 1,06 | 1,06 (LR) | 1,00 | 0 z 10 |
| `both` | 1,00 | 0,00 | 0,00 | 0,00 | 0,93 | 0,93 (LR) | 1,00 | 0 z 10 |
| `class_share` | 0,00 | 0,00 | 0,12 | 0,88 | 53,94 | 54,10 (MLP) | 1,00 | 0 z 10 |
| `concept_partial` | 0,49 | 0,00 | 0,03 | 0,48 | 1,42 | 6,12 (MLP) | 0,23 | 10 z 10 |

W pojedynczych ziarnach iloraz w `concept_partial` wynosi od 0,15 do 0,32.

**Skąd bierze się zysk.** LR w ogóle nie widzi iloczynu, a MLP nadal liczy go z pełną siłą. Prawdziwa relacja
jest po zmianie pomiędzy, więc gdy iloczyn jest duży i dodatni, LR zwykle zaniża prawdopodobieństwo, a MLP je
zawyża. Dla wag po połowie błąd mieszanki wynosi:

$$\tfrac14 R_{LR,LR} + \tfrac14 R_{MLP,MLP} + \tfrac12 R_{LR,MLP}
\approx \tfrac14 \cdot 6{,}28 + \tfrac14 \cdot 6{,}12 - \tfrac12 \cdot 3{,}32 \approx 1{,}44$$

Ostatni składnik jest ujemny, bo błędy mają zwykle przeciwne znaki i częściowo się znoszą. Gdyby oba modele myliły
się tak samo, mieszanka miałaby błąd około 6, czyli nic by nie dała.

**Co z tego nie wynika.** W siedmiu pozostałych scenariuszach mieszanka daje najwyżej około 3% mniejszą nadwyżkę
błędu niż najlepszy model. Wynik pokazuje, że w `concept_partial` jest co zyskać. Nie pokazuje, że algorytm, który
nie zna $p$, ten zysk osiągnie.

### Zależność błędów modeli

Korelacja błędów $\hat p - p$ między modelami, policzona osobno dla każdego ziarna i uśredniona:

| Para modeli | Przed zmianą | Po: `concept_sudden` | Po: `both` | Po: `class_share` | Po: `concept_partial` |
|---|---|---|---|---|---|
| LR i RF | 0,58 | 0,26 | 0,26 | 0,56 | -0,02 |
| LR i XGB | 0,33 | 0,18 | 0,16 | 0,38 | -0,36 |
| LR i MLP | 0,59 | 0,24 | 0,21 | 0,46 | -0,57 |
| RF i XGB | 0,67 | 0,84 | 0,79 | 0,78 | 0,67 |
| RF i MLP | 0,54 | 0,74 | 0,68 | 0,66 | 0,42 |
| XGB i MLP | 0,37 | 0,84 | 0,78 | 0,73 | 0,61 |

W `concept_gradual` wartości różnią się od `concept_sudden` o najwyżej 0,01, a w `no_drift`
i `unused_feature` od wartości sprzed zmiany także o najwyżej 0,01. W `data_drift` są zbliżone do tych sprzed
zmiany (różnica do 0,08).

Uśrednianie pomaga najbardziej wtedy, gdy modele mylą się w różnych miejscach, bo błędy częściowo się znoszą.
Po zniknięciu iloczynu RF, XGB i MLP mylą się podobnie, więc ich średnia usuwa mniej błędu, a LR wnosi coś
innego. W `concept_partial` błędy LR i MLP są nawet ujemnie skorelowane i stąd duży zysk z mieszania. Dlatego
macierz R w części szybkiej uwzględnia także współzależność błędów, a nie tylko ich wielkość.

Korelacja pomija błąd wspólny dla wszystkich wierszy, na przykład stałe zawyżanie w `class_share`. Macierz
R go uwzględnia, bo korzysta z błędów bez odejmowania średniej.

### Gdzie to jest w kodzie

| Element | Miejsce |
|---|---|
| udziały okresów, ziarna, siatki | `config/default.toml`, sekcje `[split]`, `[seeds]`, `[base_models]` |
| okresy i numery paczek | `split.py` |
| wybór ustawień, uczenie, macierz P, budowa strumienia | `base_models.py` |
| sprawdzenie obu założeń i tabele | `base_model_check.py` |
| najlepsze stałe wagi | `best_fixed_weights` w `base_model_check.py`, korzysta z `simplex.py` |
| wykresy | `base_model_figures.py` |
| testy | `tests/test_split.py`, `tests/test_base_models.py`, `tests/test_base_model_check.py` |

## Stały krok i punkty odniesienia

**Status: zaimplementowane i przetestowane.** Wyniki pochodzą wyłącznie z ziaren rozwojowych. Stały krok jest
metodą porównawczą, a nie autorską częścią pracy.

### Stały krok: intuicja

Po każdej paczce etykiet liczymy, które wagi byłyby najlepsze na kilku ostatnich paczkach. Taka odpowiedź jest
niepewna, bo zależy od małej liczby obserwacji. Dlatego nie przechodzimy do niej od razu, tylko robimy krok
w jej stronę, zawsze tak samo długi, na przykład 10% drogi. Stały krok nie ocenia, czy zmiana jest prawdziwa.
Po to ma powstać bramka.

### Stały krok: wzory

Metoda ma dwa ustawienia: okno $L$ paczek i krok $\varepsilon \in (0, 1]$. Zaczyna od równych wag.

**1. Błędy, które widzą korektę.** $c$ to korekta z poprzedniego kroku:

$$q_{0,i} = \sum_j w_{prev,j}\, p_{ij}, \qquad
e_{ij} = c'(q_{0,i})\,(p_{ij} - q_{0,i}) + c(q_{0,i}) - y_i$$

To styczna do korekty w punkcie $q_{0,i}$. Wagi najlepsze przed korektą nie muszą być najlepsze po niej, a liczy
się błąd po korekcie. Bez korekty $e_{ij} = p_{ij} - y_i$. Do $c$ i $c'$ wchodzi $q_{0,i}$ po przycięciu.

**2. Kara i nowe wagi.** $N$ to liczba obserwacji w oknie, $\bar m$ to średnia po obserwacjach z wariancji $e_{ij}$
między modelami (dzielnik $M - 1$):

$$R = \frac{E^\top E}{N}, \qquad \lambda = \bar m \left(\frac{1}{\varepsilon} - 1\right), \qquad
w = \arg\min_{w \ge 0,\ \sum w_j = 1}\ w^\top R\, w + \lambda \lVert w - w_{prev} \rVert^2$$

Dla dwóch modeli $\varepsilon$ to dokładnie część drogi do najlepszych wag, o ile najlepsze wagi bez warunku
nieujemności są nieujemne. Dla większej liczby modeli to długość typowa. Gdy $\bar m < 10^{-12}$, wszystkie modele
mówią to samo i wagi zostają bez zmian.

**3. Rozwiązanie dokładne.** Po rozwinięciu kwadratu jest to minimum $w^\top A w - 2 b^\top w$ dla $A = R + \lambda I$
i $b = \lambda w_{prev}$. Program rozwiązuje układ równań dla każdego z 15 niepustych podzbiorów czterech modeli
i wybiera najlepsze rozwiązanie bez ujemnych wag. Ten sam kod liczy [najlepsze stałe
wagi](#sprawdzenie-czy-mieszanka-modeli-jest-lepsza-od-najlepszego-modelu), wtedy z $b = 0$.

**Przykład.** Dwa modele mają w czterech obserwacjach błędy (0,6; 0,2), (0,5; 0,7), (0,3; 0,1) i (0,2; 0,6).

- $R_{11} = (0{,}36 + 0{,}25 + 0{,}09 + 0{,}04) / 4 = 0{,}185$, podobnie $R_{22} = 0{,}225$ i $R_{12} = 0{,}155$.
- Najlepsza waga pierwszego modelu: $(0{,}225 - 0{,}155) / (0{,}185 + 0{,}225 - 2 \cdot 0{,}155) = 0{,}7$.
- $\bar m = 0{,}05$, więc przy $\varepsilon = 0{,}2$ kara wynosi $\lambda = 0{,}05 \cdot 4 = 0{,}2$.
- Z wag (0,5; 0,5) metoda przechodzi 20% drogi do (0,7; 0,3), czyli do (0,54; 0,46).

**Przełącznik do ablacji.** Z `see_correction=False` wagi są dobierane dla błędów $p_{ij} - y_i$, jakby korekty nie
było, ale korekta nadal poprawia wynik końcowy.

### Punkty odniesienia

| Metoda | Jak działa | Po co jest |
|---|---|---|
| pojedynczy model | waga 1 dla jednego modelu | czy łączenie modeli w ogóle pomaga |
| równe wagi | zawsze 1/4 | czy warto dobierać wagi |
| stałe zoptymalizowane wagi | równe wagi do ujawnienia etykiet paczek 80-119, potem raz minimum $w^\top R w$ z $e_{ij} = p_{ij} - y_i$ i koniec zmian | czy warto zmieniać wagi, czy wystarczy raz je dobrze dobrać |
| dotychczasowy udział klasy 1 | udział klasy 1 wśród wszystkich znanych etykiet, także z okresu uczenia; bez modeli, wag i korekty | jaki błąd ma prognoza, która nie używa cech |

Wszystkie metody poza ostatnią przechodzą przez tę samą pętlę z tą samą korektą.

### Sprawdzenie: czy zmienianie wag się opłaca

**Wynik na ziarnach rozwojowych 1000-1009: tak, gdy zmienia się relacja między cechami a etykietą. Gdy najlepszy
model pozostaje ten sam, wagi dobrane raz są lepsze.**

Oceniane są paczki 120-199, a paczki 80-119 to rozgrzewka. Błąd to średnia nadwyżka błędu prognozy końcowej,
uśredniona po ziarnach i pomnożona przez 1000. Liczby dotyczą okna korekty 12 paczek, poza
[porównaniem z oknem 8](#okno-korekty-8-i-12-paczek).

**Uwaga.** Ustawienie stałego kroku wybrano na tych samych przebiegach, na których podajemy jego błąd, więc ten błąd
jest lekko zaniżony. Uczciwe porównanie da dopiero test na ziarnach 5000-5099.

#### Wybór ustawienia

| Sposób wyboru | Okno | Krok | Na brzegu siatki |
|---|---|---|---|
| **wszystkie scenariusze z równą wagą** | **2 paczki** | **10%** | okno (najmniejsze) |
| bez `class_share` | 2 paczki | 10% | okno |
| błąd scenariusza podzielony przez błąd równych wag | 4 paczki | 10% | nie |

`class_share` nie decyduje o wyborze. Trzeci sposób zmienia okno, ale różnica jest minimalna. Średni błąd całej
[siatki](#siatki-po-24-ustawienia):

| Okno | Krok 1% | Krok 2% | Krok 5% | Krok 10% | Krok 20% | Krok 50% |
|---|---|---|---|---|---|---|
| 2 | 5,03 | 4,02 | 3,22 | **3,08** | 3,24 | 3,81 |
| 4 | 5,09 | 4,09 | 3,27 | 3,08 | 3,14 | 3,43 |
| 8 | 5,21 | 4,25 | 3,40 | 3,14 | 3,08 | 3,15 |
| 32 | 5,94 | 5,25 | 4,49 | 4,09 | 3,85 | 3,69 |

Krok 1%, krok 2% i okno 32 dodano przy poszerzeniu siatki. Żadne nowe ustawienie nie jest lepsze od starych, a wszystkie trzy
wybory zostały takie same. Przy dłuższym oknie najlepszy jest dłuższy krok. Najlepsze ustawienia okien 2, 4 i 8 różnią się
o mniej niż 0,01, więc brzeg siatki ma tu małe znaczenie.

**Margines $\delta$ (tymczasowy):** 2% średniego zysku stałego kroku względem równych wag, czyli
$0{,}02 \cdot (7{,}65 - 3{,}08) / 1000 \approx 0{,}0000915$. Przy oknie korekty 8 było to 0,0000916.

#### Wyniki z korektą

Błąd w paczkach 120-199:

| Scenariusz | LR | RF | XGB | MLP | Równe wagi | Stałe zoptymalizowane wagi | Stały krok | Udział klasy 1 |
|---|---|---|---|---|---|---|---|---|
| `no_drift` | 26,30 | 14,42 | 9,18 | **2,48** | 7,08 | 2,55 | 2,86 | 82,78 |
| `unused_feature` | 26,30 | 14,42 | 9,18 | **2,48** | 7,08 | 2,55 | 2,86 | 82,78 |
| `data_drift` | 23,36 | 14,24 | 9,90 | **2,64** | 6,81 | 2,68 | 3,03 | 94,69 |
| `concept_sudden` | 10,49 | 16,62 | 16,90 | 12,72 | 9,79 | 12,46 | **2,86** | 73,75 |
| `concept_gradual` | 12,68 | 15,17 | 14,37 | 9,66 | 8,23 | 9,48 | **2,32** | 74,63 |
| `both` | 10,45 | 15,11 | 15,13 | 9,41 | 8,40 | 9,38 | **2,67** | 89,49 |
| `class_share` | 23,15 | 14,43 | 10,44 | **5,08** | 8,75 | 5,14 | 5,53 | 100,15 |
| `concept_partial` | 13,94 | 12,49 | 10,43 | 4,93 | 5,11 | 4,82 | **2,50** | 75,64 |
| **średnia z 8** | 18,33 | 14,61 | 11,94 | 6,17 | 7,65 | 6,13 | **3,08** | 84,24 |
| średnia bez `concept_partial` | 18,96 | 14,92 | 12,16 | 6,35 | 8,02 | 6,32 | **3,16** | 85,47 |

Prognoza z udziału klasy 1 nie używa korekty.

Błąd w 20 paczkach po zmianie (150-169). W `no_drift` i `unused_feature` nic istotnego się nie zmienia, więc te
wiersze są tylko do porównania. W `concept_gradual` jest to cały okres przejściowy:

| Scenariusz | LR | RF | XGB | MLP | Równe wagi | Stałe zoptymalizowane wagi | Stały krok | Udział klasy 1 |
|---|---|---|---|---|---|---|---|---|
| `no_drift` | 26,22 | 14,52 | 9,12 | **2,37** | 7,02 | 2,46 | 2,62 | 82,44 |
| `unused_feature` | 26,22 | 14,52 | 9,12 | **2,37** | 7,02 | 2,46 | 2,62 | 82,44 |
| `data_drift` | 21,34 | 14,23 | 10,33 | **2,58** | 6,55 | 2,62 | 2,98 | 108,84 |
| `concept_sudden` | **0,84** | 18,20 | 21,72 | 19,10 | 11,51 | 18,61 | 5,43 | 67,57 |
| `concept_gradual` | 9,64 | 12,38 | 11,59 | 6,85 | 5,27 | 6,67 | **2,78** | 71,06 |
| `both` | **0,86** | 16,16 | 19,53 | 13,91 | 9,34 | 13,81 | 4,75 | 101,35 |
| `class_share` | 29,25 | 22,10 | 18,79 | **13,73** | 17,04 | 13,79 | 14,23 | 122,86 |
| `concept_partial` | 6,26 | 11,41 | 11,10 | 6,34 | 3,85 | 6,11 | **2,59** | 70,68 |

**Ruch wag**, czyli suma długości L2 zmian wag między kolejnymi paczkami 120-199, wynosi 0 dla wszystkich metod
o stałych wagach. Dla stałego kroku:

| `no_drift` | `unused_feature` | `data_drift` | `concept_sudden` | `concept_gradual` | `both` | `class_share` | `concept_partial` |
|---|---|---|---|---|---|---|---|
| 4,26 | 4,26 | 4,34 | 4,69 | 4,66 | 4,69 | 4,91 | 5,14 |

Wagi poruszają się prawie tak samo mocno bez zmiany danych (4,26) jak przy nagłej zmianie relacji (4,69). W `no_drift`
cały ten ruch to reakcja na przypadkowe wahania. To jest problem, który ma rozwiązać bramka.

#### Odpowiedzi

- **Czy zmienianie wag jest lepsze od równych wag?** Tak, w każdym z ośmiu scenariuszy i w 10 z 10 ziaren. Średni błąd
  spada z 7,65 do 3,08. To jednak łatwy przeciwnik, bo równe wagi przegrywają też z samym MLP i ze stałymi
  zoptymalizowanymi wagami.
- **Czy jest lepsze od wag dobranych raz i od najlepszego modelu?** Średnio tak, w 10 z 10 ziaren: 3,08 wobec 6,13 dla
  stałych zoptymalizowanych wag, 6,17 dla MLP i 5,89, gdy w każdym scenariuszu z góry znamy najlepszy model.
  Cała przewaga pochodzi z czterech scenariuszy, w których zmienia się relacja: `concept_sudden`, `concept_gradual`,
  `both` i `concept_partial`.
- **W czterech pozostałych scenariuszach stały krok przegrywa** z MLP w 10 z 10 ziaren, a ze stałymi zoptymalizowanymi
  wagami w co najmniej 9 z 10. Jego błąd jest tam większy o 8-15%. To koszt poruszania wagami bez potrzeby.

#### Okno korekty: 8 i 12 paczek

Średni błąd w paczkach 120-199, z oknem 8 (poprzednie wyniki) i 12 (obecne). Ustawienie stałego kroku jest w obu
przypadkach to samo:

| Scenariusz | Równe wagi, 8 | Równe wagi, 12 | Stałe zoptymalizowane wagi, 8 | Stałe zoptymalizowane wagi, 12 | Stały krok, 8 | Stały krok, 12 | Stały krok bez korekty |
|---|---|---|---|---|---|---|---|
| `no_drift` | 7,27 | 7,08 | 2,74 | 2,55 | 3,05 | 2,86 | 2,54 |
| `unused_feature` | 7,27 | 7,08 | 2,74 | 2,55 | 3,05 | 2,86 | 2,54 |
| `data_drift` | 7,02 | 6,81 | 2,90 | 2,68 | 3,25 | 3,03 | 2,68 |
| `concept_sudden` | 10,00 | 9,79 | 12,65 | 12,46 | 3,07 | 2,86 | 2,83 |
| `concept_gradual` | 8,44 | 8,23 | 9,68 | 9,48 | 2,52 | 2,32 | 2,20 |
| `both` | 8,56 | 8,40 | 9,50 | 9,38 | 2,85 | 2,67 | 2,62 |
| `class_share` | 8,19 | 8,75 | 4,59 | 5,14 | 4,96 | 5,53 | 34,89 |
| `concept_partial` | 5,32 | 5,11 | 5,02 | 4,82 | 2,71 | 2,50 | 2,38 |
| **średnia z 8** | 7,76 | 7,65 | 6,23 | 6,13 | 3,18 | 3,08 | 6,59 |
| średnia bez `class_share` | 7,70 | 7,50 | 6,46 | 6,28 | 2,93 | 2,73 | 2,54 |

- **Zysk:** w siedmiu scenariuszach poza `class_share` błąd stałego kroku spada średnio z 2,93 do 2,73. Korekta nadal
  jest tam gorsza niż jej brak (2,54), ale strata zmalała mniej więcej o połowę.
- **Koszt:** w `class_share` błąd stałego kroku rośnie z 4,96 do 5,53, a w 20 paczkach po zmianie z 11,35 do 14,23.
  Okno dłużej zawiera etykiety sprzed zmiany, więc korekta reaguje wolniej.
- **Razem** średni błąd stałego kroku spada z 3,18 do 3,08, czyli o około 3%. Do zmiany okna skłoniły nas wyniki
  z oknem 8 na tych właśnie ziarnach, więc ta tabela nie jest niezależnym potwierdzeniem.

#### Co daje korekta

| Scenariusz | Równe wagi bez korekty | Równe wagi z korektą | Stały krok bez korekty | Stały krok z korektą | Stały krok, wagi nie widzą korekty |
|---|---|---|---|---|---|
| `no_drift` | 7,24 | 7,08 | 2,54 | 2,86 | 2,71 |
| `unused_feature` | 7,24 | 7,08 | 2,54 | 2,86 | 2,71 |
| `data_drift` | 6,97 | 6,81 | 2,68 | 3,03 | 2,89 |
| `concept_sudden` | 9,60 | 9,79 | 2,83 | 2,86 | 2,91 |
| `concept_gradual` | 8,06 | 8,23 | 2,20 | 2,32 | 2,33 |
| `both` | 8,65 | 8,40 | 2,62 | 2,67 | 2,68 |
| `class_share` | 39,54 | 8,75 | 34,89 | 5,53 | 5,32 |
| `concept_partial` | 4,91 | 5,11 | 2,38 | 2,50 | 2,49 |
| **średnia z 8** | 11,53 | 7,65 | 6,59 | 3,08 | 3,00 |
| średnia bez `concept_partial` | 12,47 | 8,02 | 7,19 | 3,16 | 3,08 |
| średnia bez `class_share` | 7,53 | 7,50 | 2,54 | 2,73 | 2,67 |

Pozostałe dwie miary dla tych samych wersji. „Po” to błąd w paczkach 150-169, „ruch” to ruch wag:

| Scenariusz | Równe wagi bez korekty, po | Stały krok bez korekty, po | Stały krok bez korekty, ruch | Wagi nie widzą korekty, po | Wagi nie widzą korekty, ruch |
|---|---|---|---|---|---|
| `no_drift` | 7,24 | 2,43 | 3,97 | 2,50 | 3,97 |
| `unused_feature` | 7,24 | 2,43 | 3,97 | 2,50 | 3,97 |
| `data_drift` | 6,78 | 2,76 | 4,12 | 2,84 | 4,12 |
| `concept_sudden` | 11,09 | 5,52 | 4,83 | 5,78 | 4,83 |
| `concept_gradual` | 4,91 | 2,57 | 4,71 | 2,98 | 4,71 |
| `both` | 9,48 | 4,82 | 4,61 | 5,07 | 4,61 |
| `class_share` | 59,08 | 54,22 | 4,01 | 13,96 | 4,01 |
| `concept_partial` | 3,53 | 2,62 | 5,33 | 2,81 | 5,33 |

- **W `class_share` korekta jest konieczna.** Wszystkie modele zawyżają tam prawdopodobieństwo, a wagi nie usuną
  wspólnego błędu. Korekta zmniejsza błąd stałego kroku z 34,89 do 5,53, a równych wag z 39,54 do 8,75. Potrzebuje na
  to około 12 paczek, bo tyle trwa zapełnienie jej okna nowymi danymi.
- **W pozostałych siedmiu scenariuszach korekta nadal szkodzi stałemu krokowi**, choć mniej niż przy oknie 8. Błąd
  rośnie średnio z 2,54 do 2,73, czyli o około 7%, a wersja z korektą jest lepsza tylko w 2 z 10 ziaren. Prawdopodobna
  przyczyna: $a$ i $d$ są szacowane z 600 obserwacji, więc same wnoszą losowy błąd, a tam niewiele jest do poprawiania.
  Pasuje do tego spadek kosztu po wydłużeniu okna.
- **Dobieranie wag z uwzględnieniem korekty średnio nie pomogło.** Wersja, która ją ignoruje, ma średni błąd 3,00
  zamiast 3,08 i jest lepsza w 10 z 10 ziaren, choć różnica to tylko około 2,4%. Wynik zależy od sytuacji:
  - gdy najlepszy model się nie zmienia (`no_drift`, `unused_feature`, `data_drift`, `class_share`), wersja widząca
    korektę przegrywa w każdym ziarnie,
  - w `concept_sudden` wygrywa w 8 z 10 ziaren (2,86 wobec 2,91), a w trzech pozostałych scenariuszach ze zmianą
    relacji obie wersje są prawie równe,
  - w 20 paczkach po zmianie relacji wersja widząca korektę ma mniejszy błąd we wszystkich czterech scenariuszach,
    na przykład 5,43 wobec 5,78 w `concept_sudden`.
- **Wniosek nie zależy od strojenia.** Każda wersja ma tu to samo ustawienie (okno 2, krok 10%). Przy własnym
  najlepszym ustawieniu wersja ignorująca korektę też ma 3,00, a wersja bez korekty 6,58.

**Parametry korekty.** $a \le 0$ nie zdarzyło się ani razu w 76 800 dopasowaniach (osiem metod z korektą, osiem
scenariuszy, dziesięć ziaren, 120 dopasowań w przebiegu). $a$ mieściło się między 0,43 a 1,62, a $d$ między -1,73
a 0,74. Najniższe $d$ pochodzi z `class_share`. Sama zmiana udziału klas z 0,5 na 0,2 wymagałaby przesunięcia
o $\ln(0{,}2 / 0{,}8) \approx -1{,}39$.

**Co z tego nie wynika.** Zmiany w danych syntetycznych są silne i nagłe, a jeden model (MLP) jest przed zmianą wyraźnie
najlepszy. Na danych rzeczywistych przewaga zmieniania wag może być mniejsza albo żadna.

### Gdzie to jest w kodzie i jak jest testowane

| Element | Miejsce | Testy |
|---|---|---|
| minimum na zbiorze dozwolonych wag | `minimise_on_simplex` w `simplex.py` | `tests/test_simplex.py`: ręczny przykład i zgodność z niezależną metodą gradientową dla 2-4 modeli, także gdy część wag wynosi 0 |
| błędy widzące korektę | `tangent_errors` w `constant_step.py` | `tests/test_constant_step.py`: ręczny przykład; bez korekty wychodzi $p - y$ |
| stały krok i przełącznik | `step_weights`, `ConstantStep` w `constant_step.py` | tamże: ręczny przykład, równe modele, bardzo mały krok |
| punkty odniesienia | `reference_methods.py` | `tests/test_reference_methods.py`: wagi nie zależą od późniejszych etykiet, ręczny przykład udziału klasy |
| brak wycieku i kolejność kroków | `prequential.py` | `tests/test_leakage.py`, `tests/test_prequential.py`: pętla z zamienioną kolejnością nie przechodzi testu |
| ustawienia | `config/default.toml`, sekcja `[fusion]` | `tests/test_config.py` |
| sprawdzenie, tabele i wykresy | `fusion_check.py`, `fusion_figures.py` | `tests/test_fusion_check.py` |

## Metody porównawcze

**Status: zaimplementowane i przetestowane.** Wyniki pochodzą wyłącznie z ziaren rozwojowych. To rywale przyszłej
bramki, a nie autorska część pracy.

### Wspólne zasady

- Każda metoda zaczyna od równych wag, przechodzi przez tę samą pętlę i ma na wyjściu tę samą korektę z oknem 12 paczek.
- Każda ma 24 ustawienia (DMA 23 różne, bo dla $g = 1$ obie jej wersje są identyczne). Wspólne ustawienie dla wszystkich scenariuszy jest wybierane tak samo jak dla stałego kroku.
- DMA, QP-Bayes i BOA pamiętają przeszłość w swoim stanie. Każda ujawniona paczka wchodzi do niego dokładnie raz i po
  kolei, także przy opóźnionych etykietach.
- **Na czym uczy się korekta.** Zasada jest jedna dla wszystkich metod: $q$ z ostatnich 12 paczek jest liczone od nowa
  obecnym sposobem łączenia modeli, tak jak w części [Korekta kalibracji](#4-korekta-kalibracji). Dla metod z wagami to
  średnia z nowymi wagami. Dla stackingu to średnia z równymi wagami, a od chwili dopasowania regresji sama regresja,
  także dla starszych paczek w oknie.

W czterech metodach poniżej $w_{prev}$ to wagi sprzed aktualizacji, a „paczka” to najnowsza ujawniona paczka.

### Stacking

**Intuicja.** Drugi model uczy się, jak łączyć prognozy pierwszych czterech. Uczy się raz i potem się nie zmienia, więc
sprawdza, ile daje dobre, ale nieruchome połączenie.

**Wzór.** Do ujawnienia etykiet paczek 80-119 obowiązują równe wagi. Potem raz jest dopasowywana regresja logistyczna
z wyrazem wolnym:

$$q_i = \sigma\Big(\beta_0 + \sum_j \beta_j\, z_{ij}\Big), \qquad
\min_{\beta_0,\, \beta}\ C \sum_i \text{LogLoss}_i + \tfrac12 \lVert \beta \rVert^2$$

$z_{ij}$ to $p_{ij}$ albo $\text{logit}(p_{ij})$ po przycięciu do [0,001; 0,999]. Siatka: dwa rodzaje wejścia i `C` od
0,00001 do 1 000 000, co dziesięć razy.

**Różnice względem oryginału.** Pomysł pochodzi z pracy Tinga i Wittena (1999): drugi poziom łączy prawdopodobieństwa
modeli, a nie same etykiety. U nas drugim poziomem jest regresja logistyczna, a jej dane to późniejszy okres, a nie
prognozy z walidacji krzyżowej. Podział czasowy zastępuje walidację krzyżową, bo dane są ułożone w czasie.

**Ruch wag.** Współczynniki mogą być ujemne i nie sumują się do 1, więc nie są wagami. Ruchu wag dla stackingu nie podajemy.

### Ważenie według ostatniej straty

**Intuicja.** Im mniejszy błąd modelu w ostatnich paczkach, tym większa waga. To nasz własny, prosty wariant, a nie
metoda z konkretnej publikacji.

**Wzór.** $b_j$ to średni Brier Score modelu $j$ na $L$ ostatnich ujawnionych paczkach:

$$w_j = \frac{b_j^{-k}}{\sum_m b_m^{-k}}$$

**Przykład.** Dla $b = (0{,}16;\ 0{,}20)$ i $k = 10$ iloraz wag to $(0{,}20 / 0{,}16)^{10} \approx 9{,}31$, więc wagi wynoszą
(0,9030; 0,0970).

Siatka: $L$ = 4, 8, 16, 32 i $k$ = 10, 20, 40, 80, 160, 320. Potęgi są tak duże, bo Brier Score modeli niewiele się różnią. Dlatego
program liczy na logarytmach. Brier Score równy 0 jest podnoszony do $10^{-12}$, bo 0 nie ma logarytmu.

**Czego metoda nie widzi.** Ocenia każdy model osobno. Pomija korektę i to, że błędy modeli mogą się znosić.

### DMA: tylko warstwa wag

**Intuicja.** Waga to prawdopodobieństwo, że dany model jest teraz najlepszy. Każda paczka mnoży wagę przez to, jak
dobrze model przewidział etykiety. Przed każdą paczką wagi są lekko spłaszczane w stronę równych. To jest zapominanie:
bez niego stara przewaga jednego modelu trwałaby bardzo długo.

**Wzór.** Stan to wagi $\pi$. $g$ to zapominanie, a $f_j$ to wiarygodność modelu $j$ w paczce, z $p$ przyciętym do
[0,001; 0,999]:

$$\text{flat}_\alpha(\pi)_j = \frac{\pi_j^\alpha}{\sum_m \pi_m^\alpha}, \qquad
\ln f_j = \sum_i \big(y_i \ln p_{ij} + (1 - y_i) \ln(1 - p_{ij})\big), \qquad
\pi_j \propto \text{flat}_\alpha(\pi_{prev})_j\, f_j$$

Potem, już po aktualizacji, do każdej wagi jest dodawane $0{,}001 / M$ i wagi są znów dzielone przez sumę. Dzięki temu żaden model nie znika
na stałe. Wagi na następną paczkę to $\text{flat}_\alpha(\pi)$.

- **Wersja stała:** $\alpha = g$.
- **Wersja przełączana:** $\alpha$ to ta z wartości $g$ i 1, dla której $\sum_j \text{flat}_\alpha(\pi_{prev})_j\, f_j$ jest większe,
  czyli ta, która lepiej przewidziała paczkę. Przy remisie $\alpha = 1$, czyli brak zapominania. Remis to różnica
  logarytmów poniżej $10^{-12}$, żeby nie decydowały błędy zaokrągleń.

[Siatka](#siatki-po-24-ustawienia): 12 wartości $g$ od 0,5 do 1, w wersji stałej albo przełączanej. Dla $g = 1$ obie wersje są
identyczne.

**Przykład.** $\pi = (0{,}7;\ 0{,}3)$, jedna obserwacja, $p = (0{,}8;\ 0{,}6)$, $\alpha = 0{,}9$. Po spłaszczeniu wagi to (0,682; 0,318).

- Dla $y = 1$: iloczyny $0{,}682 \cdot 0{,}8 = 0{,}546$ i $0{,}318 \cdot 0{,}6 = 0{,}191$ dają $\pi = (0{,}741;\ 0{,}259)$.
- Dla $y = 0$: iloczyny $0{,}682 \cdot 0{,}2$ i $0{,}318 \cdot 0{,}4$ dają $\pi = (0{,}517;\ 0{,}483)$.
- Przełączanie z $g = 0{,}9$: dla $y = 1$ sumy to 0,736 wobec 0,740 bez zapominania, więc $\alpha = 1$. Dla $y = 0$ to 0,264
  wobec 0,260, więc $\alpha = 0{,}9$.

**Różnice względem oryginału.** To adaptacja DMA. U McCormicka i in. (2012) oraz Raftery'ego i in. (2010) modele składowe
same uczą się w czasie, a ich parametry mają osobne zapominanie. Nasze modele bazowe są zamrożone, więc zostaje tylko
warstwa wag. Wybór między zapominaniem a jego brakiem pochodzi z pracy McCormicka i in. Aktualizacja obejmuje u nas całą
paczkę, a nie jedną obserwację. **DMA celowo nie widzi korekty**, gdy liczy wagi.

- **Miejsce dodawanej stałej.** U nas $0{,}001 / M$ jest dodawane po aktualizacji. Raftery i in. (2010, równanie 17) dodają
  swoją stałą w kroku spłaszczania, czyli przed aktualizacją.
- **Prostsza wiarygodność.** $f_j$ to zwykłe prawdopodobieństwo etykiet według zamrożonego modelu. To druga
  uproszczona część tej adaptacji, obok zamrożonych modeli.

### QP-Bayes dla dwóch klas

**Intuicja.** Metoda pamięta nie tylko najlepsze wagi, lecz także to, jak bardzo jest ich pewna. Gdy jest pewna, nowa
paczka przesuwa je słabo. Przed każdą paczką pewność trochę spada, bo najlepsze wagi mogły się zmienić.

**Wzór.** Stan to średnia $\mu$ (na początku równe wagi) i macierz niepewności $S$ (na początku $s_0 I$). Dla paczki
z $q_0 = P w_{prev}$ i poprzednią korektą $c$:

$$A_{ij} = c'(q_{0,i})\, p_{ij}, \qquad b_i = y_i - c(q_{0,i}) + c'(q_{0,i})\, q_{0,i}$$

$$K = (S + rI)^{-1}, \qquad H = K + 5{,}6\, A^\top A, \qquad S_{new} = H^{-1}, \qquad
\mu_{new} = S_{new}\,(K\mu + 5{,}6\, A^\top b)$$

$$w = \arg\min_{w \ge 0,\ \sum w_j = 1}\ (w - \mu_{new})^\top H\, (w - \mu_{new})$$

- $Aw - b$ to dokładnie te same błędy widzące korektę co w [stałym kroku](#stały-krok-wzory).
- $r$ mówi, jak szybko mogą się zmieniać najlepsze wagi. $s_0$ to niepewność na starcie.
- Liczba $5{,}6 = 2 \cdot 2{,}8$ ustala, ile waży jedna obserwacja. Jest stała i nie jest strojona. **Wartość 2,8 to wybór
  autora pracy.** Han i in. nie podają wartości $\lambda$ ani $R$. Liczba 2,8 ustala samą skalę tylko wtedy, gdy $r$ i $s_0$
  skaluje się razem z nią: przy dwa razy większej wadze obserwacji i dwa razy mniejszych $r$ i $s_0$ wagi modeli są
  identyczne. Nasza siatka $r$ i $s_0$ jest stała, więc 2,8 wpływa też na to, jakie tempa zmian w ogóle sprawdzamy.
- $\mu$ może wyjść poza dozwolone wagi. Rzutowane są tylko wagi używane do prognozy.

[Siatka](#siatki-po-24-ustawienia): 12 wartości $r$ od 0 do 0,1 i $s_0$ = 0,01; 0,1. Przy $r = 0$ metoda zakłada, że najlepsze wagi
nigdy się nie zmieniają, więc z każdą paczką jest ich coraz pewniejsza.

**Druga wersja, bez widzenia korekty:** $A = P$ i $b = y$, jak w oryginale. Korekta nadal poprawia wynik końcowy. Ta wersja jest
strojona osobno na tej samej siatce i ma własny wiersz w tabelach.

**Związek ze stałym krokiem.** Pierwszy krok bez korekty to dokładnie zadanie stałego kroku z karą
$\lambda = 1 / (5{,}6\, N\, (s_0 + r))$. Dla $R = \begin{pmatrix} 0{,}185 & 0{,}155 \\ 0{,}155 & 0{,}225 \end{pmatrix}$, $N = 50$
i $s_0 + r = 0{,}01$ wychodzi $\lambda \approx 0{,}3571$ i wagi (0,5246; 0,4754). Później QP-Bayes się różni, bo $S$ pamięta
wszystkie wcześniejsze paczki i dla każdego kierunku ma inną pewność.

**Różnice względem oryginału.** Han i in. (2026) łączą prognozy rozkładów, oceniane miarą CRPS. Wersja dla dwóch klas jest
**wyprowadzeniem autora pracy**: dla etykiety 0 lub 1 CRPS prognozy $p$ to $(p - y)^2$, czyli Brier Score. Widzenie korekty
też jest naszym dodatkiem.

- **Najbliższa oryginałowi jest wersja, której wagi nie widzą korekty.**
- **Wersja widząca korektę, czyli ze styczną, to własna modyfikacja autora pracy.**

### BOA z zapominaniem

**Intuicja.** Metoda zbiera dla każdego modelu jego przewagę nad obecną mieszanką. Model z trwałą przewagą dostaje większą
wagę. Każdy model ma własne tempo $\eta_j$, które maleje, gdy jego przewaga jest duża lub niestabilna. BOA sama ustala więc,
jak szybko zmieniać wagi.

**Wzór.** Stan każdego modelu: $R_j = 0$ (zebrana przewaga), $V_j = 0$ (suma jej kwadratów) i $Z_j = 10^{-6}$ (największa przewaga).
$e_{ij}$ to błędy widzące korektę, a $e_i = \sum_j w_{prev,j}\, e_{ij}$ to błąd mieszanki. $\xi$ to zapominanie, a $\varphi$ to
stały udział. Dla paczki:

$$r_{ij} = 2 e_i (e_i - e_{ij}), \qquad Z_j \leftarrow \max\big((1 - \xi) Z_j,\ \max_i |r_{ij}|\big), \qquad
V_j \leftarrow (1 - \xi) V_j + \sum_i r_{ij}^2$$

$$\eta_j = \min\left(\frac{0{,}5}{Z_j},\ \sqrt{\frac{\ln M}{V_j + 10^{-12}}}\right), \qquad
R_j \leftarrow (1 - \xi) R_j + \sum_i r_{ij}\,(1 - \eta_j r_{ij})$$

$$u_j \propto \eta_j\, e^{\eta_j R_j}, \qquad w_j = (1 - \varphi)\, u_j + \varphi / M$$

[Siatka](#siatki-po-24-ustawienia): 12 wartości $\xi$ od 0 do 0,5 i $\varphi$ = 0; 0,02.

**Przykład.** Wagi (0,5; 0,5), jedna obserwacja, $p = (0{,}8;\ 0{,}4)$, $y = 1$, bez korekty, $\xi = 0$.

- Błędy to -0,2 i -0,6, a błąd mieszanki to -0,4.
- Przewagi: $2 \cdot (-0{,}4) \cdot (-0{,}4 + 0{,}2) = 0{,}16$ i $2 \cdot (-0{,}4) \cdot (-0{,}4 + 0{,}6) = -0{,}16$.
- $Z = 0{,}16$, więc $\eta = 0{,}5 / 0{,}16 = 3{,}125$. Drugi człon, $\sqrt{0{,}693 / 0{,}0256} \approx 5{,}2$, jest większy.
- $R = (0{,}16 \cdot 0{,}5;\ -0{,}16 \cdot 1{,}5) = (0{,}08;\ -0{,}24)$.
- Wagi: (0,7311; 0,2689) dla $\varphi = 0$ i (0,7264; 0,2736) dla $\varphi = 0{,}02$.

**Różnice względem oryginału.** To adaptacja BOA Wintenbergera (2017). Jego algorytm jest podstawą CRPS Learning Berrischa
i Ziela (2023), którzy opisują także zapominanie i stały udział.

- Wagi zmieniają się po całej paczce, a nie po każdej obserwacji.
- Wszystkie trzy wielkości stanu są zapominane w tempie $\xi$, a stały udział $\varphi$ jest dodany na końcu.
- $\eta_j$ jest liczone razem z bieżącą paczką, więc zawsze $\eta_j |r_{ij}| \le 0{,}5$. Dlatego nie ma dodatkowego składnika,
  którym oryginał karze zbyt duże wartości.
- W oryginale przewaga ma jeszcze mnożnik 1/2. Tutaj go nie ma, więc przy tym samym $\eta_j$ wagi reagują mocniej.

### Gdzie to jest w kodzie i jak jest testowane

| Element | Miejsce | Testy |
|---|---|---|
| stacking | `Stacking` w `stacking.py` | `tests/test_stacking.py`: zerowy gradient w znalezionym punkcie, brak zmian po paczce 119, niezależność od późniejszych etykiet, korekta przelicza całe okno obecnym sposobem łączenia |
| ważenie według straty | `LossWeighting` w `loss_weighting.py` | `tests/test_loss_weighting.py`: ręczny przykład, duże potęgi, model bez błędu |
| DMA | `dma_update`, `DynamicModelAveraging` w `dma.py` | `tests/test_dma.py`: ręczny przykład, przełączanie, remisy, dodawana stała |
| QP-Bayes, obie wersje | `linear_model`, `QPBayes` w `qp_bayes.py` | `tests/test_qp_bayes.py`: ręczny przykład, zgodność ze stałym krokiem i z filtrem Kalmana na losowych danych |
| BOA | `BernsteinOnlineAggregation` w `boa.py` | `tests/test_boa.py`: ręczny przykład, zapominanie, spadek tempa przy niestabilnej przewadze |
| wspólne własności | jak wyżej | `tests/test_adaptive_methods.py`: poprawne wagi także dla prognoz 0 i 1, równe wagi przy identycznych modelach, każda paczka dokładnie raz |
| brak wycieku, powtarzalność | `prequential.py` | `tests/test_leakage.py`, `tests/test_prequential.py`, z opóźnieniem 0 i 2 |
| siatki | `config/default.toml`, sekcja `[comparison]` | `tests/test_config.py` |
| wybór ustawień, tabele, wykresy | `comparison_check.py`, `comparison_figures.py` | `tests/test_comparison_check.py` |

### Sprawdzenie: stały krok na tle metod porównawczych

**Wynik na ziarnach rozwojowych 1000-1009: DMA i obie wersje QP-Bayes mają wyraźnie mniejszy średni błąd niż stały krok,
ale tylko o 4-5%.** BOA i ważenie według straty nie różnią się od niego wyraźnie. Stacking jest wyraźnie gorszy.

**Wniosek o DMA zależy od tego, że [spokojny przypadek liczy się podwójnie](#spokojny-przypadek-liczy-się-podwójnie).** Przy
siedmiu scenariuszach różnica między DMA a stałym krokiem nie jest wyraźna. Wniosek o QP-Bayes się nie zmienia.

Zasady są takie jak w [sprawdzeniu stałego kroku](#sprawdzenie-czy-zmienianie-wag-się-opłaca): te same ziarna, modele
bazowe i paczki, a błąd to średnia nadwyżka błędu pomnożona przez 1000.

**Kiedy różnica jest wyraźna.** Dla każdego ziarna liczymy błąd metody minus błąd stałego kroku. Zasadę ustaliliśmy przed
obejrzeniem wyników. Różnica jest wyraźna, gdy spełnione są oba warunki:

- 95% przedział dla średniej różnicy (średnia ± 2,26 błędu standardowego) nie zawiera zera,
- ta sama strona wygrywa w co najmniej 8 z 10 ziaren.

**Uwaga.** Ustawienia wybrano na tych samych przebiegach, na których podajemy błędy, więc są one lekko zaniżone. Dotyczy
to stałego kroku i wszystkich rywali, bo każda metoda miała 24 ustawienia (DMA 23 różne). Rozstrzygnie dopiero test na ziarnach 5000-5099.

#### Wybrane ustawienia

| Metoda | Ustawienie | Na brzegu siatki |
|---|---|---|
| stały krok | okno 2, krok 10% | okno (najmniejsze) |
| stacking | logity, `C` = 0,01 | nie |
| ważenie według straty | okno 8, potęga 80 | nie |
| DMA | zapominanie 0,9, stałe | nie |
| QP-Bayes | $r$ = 0,01, $s_0$ = 0,1 | $s_0$ |
| QP-Bayes, wagi nie widzą korekty | $r$ = 0,01, $s_0$ = 0,1 | $s_0$ |
| BOA | zapominanie 0,05, stały udział 0,02 | stały udział |

$s_0$ i stały udział mają w siatce tylko dwie wartości, więc każda z nich leży na brzegu. Prawie nic od nich tu nie
zależy: przy wybranej wartości drugiego parametru druga możliwość zmienia średni błąd najwyżej o 0,001.

**Co zmieniło poszerzenie siatek z 12 do 24 ustawień?** Na danych syntetycznych prawie nic:

- wszystkie najdokładniejsze ustawienia, ich błędy, ruch wag i kolejność metod zostały takie same,
- $\delta$ została taka sama, około 0,0000915,
- zmieniło się tylko [najspokojniejsze ustawienie](#ustawienia-najspokojniejsze) DMA,
- na brzegu nadal leżą okno 2 stałego kroku oraz $s_0$ i stały udział, które mają po dwie wartości.

Wszystkie dopasowania stackingu się zbiegły.

#### Ustawienia najspokojniejsze

[Zasada](#wybór-ustawień-do-porównań) została przyjęta później, po obejrzeniu wyników z tej części. Ruch wag był zapisany
dla każdego ustawienia, więc obliczeń nie trzeba było powtarzać. $\delta \approx 0{,}0000915$, a błędy są pomnożone przez 1000:

| Metoda | Wybór | Ustawienie | Średni błąd | Tuż po zmianie relacji | Ruch wag, średnio | Ruch wag, `no_drift` |
|---|---|---|---|---|---|---|
| stały krok | najdokładniejsze | okno 2, krok 10% | 3,08 | 3,89 | 4,62 | 4,26 |
| | najspokojniejsze | okno 8, krok 10% | 3,14 | 5,48 | 1,95 | 1,54 |
| DMA | najdokładniejsze | zapominanie 0,9, stałe | 2,96 | 4,16 | 4,27 | 2,80 |
| | najspokojniejsze | zapominanie 1 | 3,01 | 4,73 | 2,04 | 0,42 |
| QP-Bayes | najdokładniejsze | $r$ = 0,01, $s_0$ = 0,1 | 2,97 | 3,68 | 6,91 | 6,57 |
| | najspokojniejsze | $r$ = 0,003, $s_0$ = 0,1 | 3,01 | 4,92 | 4,13 | 3,78 |
| QP-Bayes, wagi nie widzą korekty | oba | $r$ = 0,01, $s_0$ = 0,1 | 2,93 | 4,13 | 6,18 | 5,51 |
| BOA | najdokładniejsze | zapominanie 0,05, stały udział 0,02 | 3,01 | 4,68 | 3,49 | 2,62 |
| | najspokojniejsze | zapominanie 0,05, stały udział 0 | 3,01 | 4,86 | 3,37 | 2,44 |

W siatce z 12 ustawieniami najspokojniejsze DMA miało zapominanie 0,99 z przełączaniem: błąd 3,01, tuż po zmianie 4,68, ruch wag
2,13, a w `no_drift` 0,49. Pozostałe wiersze się nie zmieniły. $g = 1$ oznacza brak zapominania.

Spokój kosztuje tuż po zmianie: najspokojniejszy stały krok ma tam błąd 5,48 zamiast 3,89. Tabelę zapisuje `elec2_check`
w `results/elec2/synthetic_settings.csv`.

#### Wyniki

„Tuż po zmianie” to błąd w paczkach 150-169. Kolumna o relacji to średnia z `concept_sudden`, `concept_gradual`, `both`
i `concept_partial`. Stacking nie ma wag, więc nie ma też ich ruchu.

| Metoda | Średni błąd | Tuż po zmianie relacji | Tuż po zmianie `class_share` | Ruch wag, średnio | Ruch wag, `no_drift` |
|---|---|---|---|---|---|
| stały krok | 3,08 | 3,89 | 14,23 | 4,62 | 4,26 |
| stacking | 6,59 | 10,21 | 14,83 | - | - |
| ważenie według straty | 3,17 | 4,71 | 13,99 | 6,60 | 6,25 |
| DMA | 2,96 | 4,16 | 13,78 | 4,27 | 2,80 |
| QP-Bayes | 2,97 | 3,68 | 13,97 | 6,91 | 6,57 |
| QP-Bayes, wagi nie widzą korekty | 2,93 | 4,13 | 13,91 | 6,18 | 5,51 |
| BOA | 3,01 | 4,68 | 13,90 | 3,49 | 2,62 |
| równe wagi | 7,65 | 7,49 | 17,04 | 0,00 | 0,00 |
| stałe zoptymalizowane wagi | 6,13 | 11,30 | 13,79 | 0,00 | 0,00 |
| najlepszy pojedynczy model (MLP) | 6,17 | 11,55 | 13,73 | 0,00 | 0,00 |

Błąd w każdym scenariuszu:

| Metoda | `no_drift` | `unused_feature` | `data_drift` | `concept_sudden` | `concept_gradual` | `both` | `class_share` | `concept_partial` |
|---|---|---|---|---|---|---|---|---|
| stały krok | 2,86 | 2,86 | 3,03 | 2,86 | 2,32 | 2,67 | 5,53 | 2,50 |
| stacking | 3,86 | 3,86 | 3,98 | 11,62 | 9,08 | 9,24 | 6,21 | 4,85 |
| ważenie według straty | 2,73 | 2,73 | 2,91 | 2,85 | 2,25 | 2,58 | 5,35 | 3,92 |
| DMA | 2,53 | 2,53 | 2,67 | 2,36 | 2,21 | 2,20 | 5,13 | 4,03 |
| QP-Bayes | 2,77 | 2,77 | 2,91 | 2,68 | 2,20 | 2,50 | 5,34 | 2,56 |
| QP-Bayes, wagi nie widzą korekty | 2,63 | 2,63 | 2,78 | 2,79 | 2,23 | 2,57 | 5,28 | 2,54 |
| BOA | 2,64 | 2,64 | 2,80 | 2,84 | 2,33 | 2,68 | 5,22 | 2,89 |
| równe wagi | 7,08 | 7,08 | 6,81 | 9,79 | 8,23 | 8,40 | 8,75 | 5,11 |
| stałe zoptymalizowane wagi | 2,55 | 2,55 | 2,68 | 12,46 | 9,48 | 9,38 | 5,14 | 4,82 |
| najlepszy pojedynczy model (MLP) | 2,48 | 2,48 | 2,64 | 12,72 | 9,66 | 9,41 | 5,08 | 4,93 |

**Różnice względem stałego kroku, liczone w parach.** Minus oznacza mniejszy błąd niż stały krok:

| Metoda | Średnia różnica | Błąd standardowy | Ziarna z mniejszym błędem | Ocena |
|---|---|---|---|---|
| stacking | +3,51 | 0,08 | 0 z 10 | wyraźnie większy błąd |
| ważenie według straty | +0,09 | 0,06 | 2 z 10 | brak wyraźnej różnicy |
| DMA | -0,12 | 0,04 | 10 z 10 | wyraźnie mniejszy błąd |
| QP-Bayes | -0,11 | 0,03 | 9 z 10 | wyraźnie mniejszy błąd |
| QP-Bayes, wagi nie widzą korekty | -0,15 | 0,03 | 10 z 10 | wyraźnie mniejszy błąd |
| BOA | -0,07 | 0,05 | 5 z 10 | brak wyraźnej różnicy |
| równe wagi | +4,58 | 0,08 | 0 z 10 | wyraźnie większy błąd |
| stałe zoptymalizowane wagi | +3,05 | 0,12 | 0 z 10 | wyraźnie większy błąd |
| najlepszy pojedynczy model (MLP) | +3,10 | 0,12 | 0 z 10 | wyraźnie większy błąd |

#### Spokojny przypadek liczy się podwójnie

`no_drift` i `unused_feature` dają dla każdej metody te same liczby, bo modele nie dostają zmienionej cechy $x_5$. Przypadek
„nic się nie zmienia” ma więc w średniej z ośmiu scenariuszy wagę 2/8, a każdy inny 1/8. Sprawdziliśmy, co się stanie, gdy
policzymy go raz. Ustawienia metod są te same co wyżej, wybrane na ośmiu scenariuszach. Nie stroimy ich od nowa. Różnica to błąd
metody minus błąd stałego kroku, razy 1000:

| Metoda | 8 scenariuszy | Ziarna z mniejszym błędem | Ocena | 7 scenariuszy | Ziarna z mniejszym błędem | Ocena |
|---|---|---|---|---|---|---|
| DMA | -0,12 | 10 z 10 | wyraźnie mniejszy błąd | -0,09 | **6 z 10** | **brak wyraźnej różnicy** |
| QP-Bayes | -0,11 | 9 z 10 | wyraźnie mniejszy błąd | -0,12 | 9 z 10 | wyraźnie mniejszy błąd |
| QP-Bayes, wagi nie widzą korekty | -0,15 | 10 z 10 | wyraźnie mniejszy błąd | -0,14 | 10 z 10 | wyraźnie mniejszy błąd |
| ważenie według straty | +0,09 | 2 z 10 | brak wyraźnej różnicy | +0,12 | 2 z 10 | brak wyraźnej różnicy |
| BOA | -0,07 | 5 z 10 | brak wyraźnej różnicy | -0,05 | 5 z 10 | brak wyraźnej różnicy |

- **DMA** ma nadal mniejszy średni błąd, ale wygrywa tylko w 6 z 10 ziaren, a [nasza zasada](#sprawdzenie-stały-krok-na-tle-metod-porównawczych)
  wymaga co najmniej 8. Zdanie „DMA ma wyraźnie mniejszy błąd niż stały krok” jest więc prawdziwe tylko przy ośmiu
  scenariuszach. W spokojnym przypadku DMA wygrywa we wszystkich 10 ziarnach (2,53 wobec 2,86), więc podwójne liczenie jej
  pomaga.
- Osiem scenariuszy o równej wadze zostaje głównym wynikiem. Siatek ani wybranych ustawień nie zmieniamy. Co trzeba podawać
  obok, mówi [zasada](#dane-syntetyczne-1) o końcowych eksperymentach.

#### Odpowiedzi

- **Które metody mają mniejszy błąd niż stały krok?** Wyraźnie: DMA (o 4%) i QP-Bayes w obu wersjach (o 4 i 5%). Dla DMA
  tylko wtedy, gdy [spokojny przypadek liczy się podwójnie](#spokojny-przypadek-liczy-się-podwójnie).
  - **QP-Bayes jest najrówniejszy.** Wersja widząca korektę jest wyraźnie lepsza od stałego kroku w siedmiu
    scenariuszach, a w `concept_partial` nie ma wyraźnej różnicy.
  - **DMA działa inaczej.** Prawie całą wagę oddaje jednemu modelowi. Dlatego wygrywa tam, gdzie jeden model jest
    najlepszy (na przykład 2,36 wobec 2,86 w `concept_sudden`), i wyraźnie przegrywa w `concept_partial`, gdzie
    najlepsza jest mieszanka (4,03 wobec 2,50).
  - **BOA** ma średni błąd mniejszy o 2%, ale jest lepsza tylko w 5 z 10 ziaren. To za mało, żeby mówić o przewadze.
  - **Ważenie według straty** przegrywa wyraźnie w jednym scenariuszu, `concept_partial` (3,92 wobec 2,50), najpewniej
    z tego samego powodu co DMA.
  - **Stacking** jest wyraźnie gorszy w każdym scenariuszu. Jest dopasowany raz, więc nie reaguje na zmianę relacji.
    Wspólne ustawienie jest kompromisem: `C` = 0,1 daje w `no_drift` 2,63 zamiast 3,86, ale w `concept_sudden` 13,54
    zamiast 11,62.
- **Która metoda ma najspokojniejsze wagi i ile za to płaci?** Wśród metod, które zmieniają wagi, najspokojniejsza jest
  BOA: ruch wag 3,49 wobec 4,62 dla stałego kroku, a bez zmiany danych 2,62 wobec 4,26. Płaci wolniejszą reakcją. Tuż po
  zmianie relacji jej błąd to 4,68 wobec 3,89, a w `concept_partial` 2,89 wobec 2,50. Obie różnice są wyraźne. Wagi,
  które w ogóle się nie zmieniają, są jeszcze spokojniejsze, ale ich średni błąd jest co najmniej dwa razy większy.
- **Czy QP-Bayes zyskuje na tym, że widzi korektę?** Średnio nie. Porównany w parach z wersją, która jej nie widzi, ma
  błąd większy o 0,04 (błąd standardowy 0,01) i jest lepszy tylko w 2 z 10 ziaren. To różnica wyraźna, ale mała, około
  1%. Tuż po zmianie relacji jest odwrotnie: wersja widząca korektę ma błąd mniejszy o 0,44 (błąd standardowy 0,11),
  w 10 z 10 ziaren. Podobnie było przy [stałym kroku](#co-daje-korekta).

#### Co to znaczy dla bramki

- **Stały krok to za słaby punkt odniesienia.** Żeby pokazać, że bramka jest potrzebna, trzeba ją porównać także z DMA,
  QP-Bayes i BOA.
- **Same spokojne wagi nie wystarczą.** BOA już teraz ma ruch wag mniejszy o 24% niż wybrany stały krok i nie ma większego
  średniego błędu. Spełniałaby więc na tych ziarnach warunki błędu i stabilności bez żadnej bramki, gdyby stabilność
  porównywać z najdokładniejszym stałym krokiem.
- **Dlatego stabilność porównujemy teraz z ustawieniem najspokojniejszym.** Najspokojniejszy stały krok ma ruch wag 1,95,
  więc próg to 1,56. Żadna z metod zmieniających wagi z powyższej tabeli go nie osiąga.
- **Stały krok też może być spokojniejszy.** Z oknem 4 i krokiem 10% ma prawie taki sam błąd (różnica 0,001), a ruch wag
  3,05 zamiast 4,62. Płaci za to tuż po zmianie relacji: 4,41 zamiast 3,89. Warunek stabilności zależy więc mocno od tego,
  które z dwóch prawie równych ustawień uznamy za najlepszy stały krok. To drugi powód przyjęcia
  [nowej zasady](#wybór-ustawień-do-porównań).
- **W spokojnych okresach zmienianie wag nadal nie daje zysku.** W `no_drift` najlepszy jest sam MLP (2,48). DMA ma 2,53,
  prawie tyle samo co stałe zoptymalizowane wagi (2,55), a stały krok 2,86.

**Co z tego nie wynika.** To wyniki tylko na danych syntetycznych, z silnymi zmianami i jednym modelem wyraźnie
najlepszym przed zmianą. Porównań jest dużo, więc pojedyncza „wyraźna” różnica w jednym scenariuszu może być
przypadkiem.

## Plan oceny

**Status: częściowo zaimplementowany.** Gotowe są miary (Brier Score, Log Loss, nadwyżka błędu i zmienność wag) oraz
metody i ablacje oznaczone na listach słowem „gotowe”. Pozostałych jeszcze nie ma.

Miara główna: Brier Score. Miara dodatkowa: Log Loss, liczony po przycięciu prawdopodobieństw do
[0,001; 0,999]. Na danych syntetycznych także nadwyżka błędu.

**Metody porównawcze**

- modele pojedyncze: LR, RF, XGBoost, MLP (gotowe),
- stała prognoza równa dotychczasowemu udziałowi klasy (gotowe),
- jednakowe wagi z tą samą korektą oraz stałe zoptymalizowane wagi (gotowe),
- stacking (gotowe),
- dynamiczne ważenie według bieżącej straty (gotowe),
- optymalizacja ze stałym krokiem (gotowe),
- sama część szybka, bez bramki, z własnymi dostrojonymi ustawieniami,
- ta sama część szybka z oknem 2 i zapominaniem 0,95, czyli z takimi ustawieniami jak wewnątrz bramki; różnica
  między nią a algorytmem z bramką pokazuje wpływ samej bramki,
- część szybka ze stałym wygładzaniem zamiast bramki,
- pierwsza wersja reguły, bez części szybkiej,
- QP-Bayes dla dwóch klas, w wersji widzącej korektę i w wersji bez niej (gotowe),
- DMA w wersji dostosowanej do fuzji (gotowe),
- BOA z zapominaniem (gotowe); tej metody nie ma jeszcze na liście w koncepcji pracy.

Wszystkie metody fuzji korzystają z tych samych modeli bazowych i tej samej korekty.

**Ablacje**, czyli wersje z usuniętym jednym elementem

- bez D,
- bez Q,
- bez U,
- tylko z Q,
- bez zależności błędów między modelami,
- bez korekty kalibracji (gotowe dla równych wag i stałego kroku),
- D liczone z cech,
- wagi dobierane bez uwzględnienia korekty (gotowe dla stałego kroku).

Usunięty sygnał Q lub U zastępuje stała wartość z danych użytych do strojenia. Inaczej jego brak mógłby przypadkowo
zablokować adaptację.

## Zasady strojenia

**Status: wykonane dla stałego kroku i metod porównawczych na danych syntetycznych i na okresach strojenia Elec2, NBA
i Bank Marketing, reszta zaplanowana.** To wartości startowe i zasady wybrane przez autora pracy. **Nie pochodzą z literatury.** Część z nich zmieniono po
wynikach na danych do strojenia, ale przed użyciem danych testowych, i jest to zaznaczone. Paczki są numerowane w pełnych
danych.

### Dane syntetyczne

- Strojenie używa całych przebiegów ziaren rozwojowych, we wszystkich scenariuszach.
- Wynik ustawienia to średnia nadwyżka błędu w paczkach 120-199. Każdy scenariusz ma równą wagę.
- Paczki 80-119 to rozgrzewka, tak samo jak w teście. Metoda już działa, ale jej błąd się nie liczy.
- Każda metoda dostaje jedno ustawienie, wspólne dla wszystkich scenariuszy i zamrożone przed testem.
- **W końcowych eksperymentach obok głównego wyniku z ośmiu scenariuszy zawsze podajemy wynik z siedmiu**, w którym
  `no_drift` i `unused_feature` liczą się razem jako jeden przypadek. Oba [dają te same liczby](#spokojny-przypadek-liczy-się-podwójnie).
  Ustawienia metod są w obu wynikach te same: wybrane na ośmiu scenariuszach i zamrożone. Dla siedmiu scenariuszy nie
  stroimy ich od nowa, zmienia się tylko średnia. Gdy wnioski się różnią, piszemy o tym wprost. Zasadę przyjęto
  po audycie kodu i po obejrzeniu wyników na ziarnach rozwojowych, ale przed użyciem ziaren testowych 5000-5099.

**Dlaczego nie oceniamy paczek 80-119.** Każda metoda zaczyna od równych wag. Ocena tych paczek nagradzałaby
głównie szybki start, a nie dobrą reakcję na zmianę.

### Dane rzeczywiste

- Pierwsza trzecia część okresu strojenia to rozgrzewka i okres referencyjny dla D.
- Ustawienia są oceniane na pozostałych dwóch trzecich.
- Dla sprawdzenia test jest powtarzany z ustawieniem wybranym na danych syntetycznych. Podajemy oba wyniki,
  a wniosek jest mocny tylko wtedy, gdy są zgodne.
- Prawdziwe $p$ nie jest znane, więc błędem jest Brier Score prognozy po korekcie.
- Metody uczone raz (stałe zoptymalizowane wagi i stacking) uczą się w okresie strojenia tylko na rozgrzewce. Inaczej byłyby
  oceniane na danych, które już widziały.
- Ustawienia modeli bazowych są wybierane po Log Loss na końcu okresu uczenia: na Elec2 na jego ostatniej ćwiartce, na NBA
  na całym ostatnim sezonie, 2018/19, a na Bank Marketing na październiku-grudniu 2008.
- Przedziały 95% powstają z losowania bloków kolejnych paczek: po 10 na Elec2 i po 5 na NBA i Bank Marketing, gdzie paczek jest
  trzy razy mniej. Na tych dwóch zbiorach podajemy też wyniki dla bloków po 3 i po 10.
- **Końcowe wyniki na danych rzeczywistych podajemy jako średnią z 10 ziaren modeli bazowych.** Ustawienia modeli wybieramy
  od nowa dla każdego ziarna. Uśredniamy błędy i ruch wag, a nie prognozy. Promotorka jeszcze tego nie potwierdziła.

Podział i wyniki są w dokumentach [Elec2](ELEC2.md), [NBA](NBA.md) i [Bank Marketing](BANK.md).

### Wybór ustawień do porównań

**Status: zaimplementowane w `setting_choice.py` dla metod porównawczych i stosowane od sprawdzenia Elec2. Część o bramce to
tylko zasada, bo bramki jeszcze nie ma. Promotorka jeszcze niczego z tej części nie potwierdziła.**

Każda strojona metoda dostaje ustawienie **najdokładniejsze**, czyli o najmniejszym błędzie. Stały krok, DMA, obie wersje
QP-Bayes i BOA dostają też ustawienie **najspokojniejsze**: o najmniejszym ruchu wag spośród tych, których błąd jest większy
od najmniejszego błędu tej metody najwyżej o $\delta$. Może to być to samo ustawienie. Przy równym ruchu wag wygrywa mniejszy
błąd, a potem wcześniejsze miejsce w siatce.

**Bramka będzie miała jedno ustawienie do wszystkich warunków: najspokojniejsze.** Wybiera się je tak samo: spośród tych,
których błąd jest większy od jej najmniejszego błędu najwyżej o $\delta$, z tymi samymi zasadami przy remisie.

- **Błąd** bramki porównujemy z najdokładniejszym ustawieniem rywala, a **stabilność wag** z jego ustawieniem
  najspokojniejszym.
- Stały krok do **warunku adaptacji** dobieramy do ruchu wag tego samego ustawienia bramki.

**Przykład.** Trzy ustawienia mają błędy 0,100, 0,101 i 0,103 oraz ruch wag 5, 3 i 1. Dla $\delta = 0{,}0015$ najdokładniejsze
jest pierwsze, a najspokojniejsze drugie. Trzecie jest spokojniejsze, ale ma za duży błąd.

**Skąd ta zasada.** Trzeba to opisać uczciwie:

- Dwa ustawienia rywali przyjęto **po zobaczeniu wyników** porównania metod na ziarnach rozwojowych i po próbie poza tym
  repozytorium. Utrudnia to bramce zadanie, bo wymaga małego błędu i dużego spokoju wobec dwóch różnych ustawień tej samej
  metody.
- Wcześniejsza wersja tego dokumentu dawała bramce ustawienie najdokładniejsze. Obecną zasadę, czyli najspokojniejsze,
  przyjęto **po wynikach pierwszego sprawdzenia Elec2 i po próbach poza tym repozytorium**. Ułatwia ona bramce warunek
  stabilności, a utrudnia warunek błędu.

### Warunki hipotezy i margines $\delta$

Koncepcja uznaje hipotezę za potwierdzoną, gdy spełnione są trzy warunki. „Najlepszy stały krok” z koncepcji ma teraz dwa
[ustawienia](#wybór-ustawień-do-porównań):

1. **Błąd:** Brier Score nie jest gorszy niż przy **najdokładniejszym** stałym kroku o więcej niż $\delta$.
2. **Stabilność:** zmienność wag jest mniejsza o co najmniej 20% niż przy **najspokojniejszym** stałym kroku.
3. **Adaptacja:** w 20 paczkach po znanej zmianie błąd jest mniejszy niż przy stałym kroku, który zmienia wagi
   równie mocno jak bramka. Ten warunek się nie zmienił.

**Hipotezę rozstrzygają tylko dane syntetyczne.** Warunek 3 wymaga znanego momentu zmiany, a na zbiorach rzeczywistych go nie znamy.
Wyniki z danych rzeczywistych pokazują warunki błędu i stabilności, każdy osobno, ale same nie potwierdzają hipotezy.

**Hipotezę rozstrzyga tylko porównanie ze stałym krokiem.** Osobny wniosek, że sama bramka jest przydatna, wymaga spełnienia
warunków 1 i 2 także względem **każdej** z metod DMA, QP-Bayes (w obu wersjach) i BOA. Błąd tuż po zmianie podajemy dla
wszystkich metod.

**Dane syntetyczne:** $\delta$ to 2% średniego zysku, jaki najlepszy stały krok daje względem równych wag z tą samą korektą,
w paczkach 120-199 ziaren rozwojowych. Wynosi około
0,0000915, tak samo dla starych i nowych siatek.

**Dane rzeczywiste:** $\delta$ to większa z dwóch liczb, policzona na ostatnich dwóch trzecich okresu strojenia:

$$\delta = \max\big(0{,}02 \cdot (BS_{r\acute{o}wne} - BS_{krok}),\ 0{,}003 \cdot BS_{r\acute{o}wne}\big)$$

$BS$ to Brier Score z korektą równych wag i najlepszego stałego kroku. Druga liczba jest potrzebna, bo gdy zysk jest bardzo
mały, 2% z niego to margines prawie zerowy. **Przykład:** przy błędzie równych wag 0,10 i zysku 0,02 wychodzi
$\max(0{,}0004;\ 0{,}0003) = 0{,}0004$, a przy zysku 0,01 wychodzi $\max(0{,}0002;\ 0{,}0003) = 0{,}0003$. Każda wersja cech Elec2
ma własną $\delta$: 0,0002967 dla „relative” i 0,0004458 dla „levels”. W obu zdecydowała druga liczba. W pierwszym sprawdzeniu,
z samą regułą 2%, $\delta$ dla „levels” wynosiła 0,0003353.

**Warunek 3 ma własny stały krok.** Spośród ustawień stałego kroku, których ruch wag wynosi od 100 do 125% ruchu wag
bramki, wybierane jest to o najniższym błędzie.

### Kiedy zmienianie wag było potrzebne

**Status: zaimplementowane i policzone dla trzech zbiorów rzeczywistych.** Oba warunki są w `real_check.py`, a wspólny werdykt
z 10 ziaren w `elec2_seed_check.py`. Piszemy, że na danym zbiorze zmienianie wag było
potrzebne, tylko gdy najlepszy stały krok jest **wyraźnie lepszy od obu** punktów odniesienia, które wag nie zmieniają:

1. od [stałych zoptymalizowanych wag](#punkty-odniesienia),
2. od równych wag.

„Wyraźnie lepszy” znaczy: średnia różnica Brier Score (stały krok minus punkt odniesienia) i cały jej 95% przedział leżą poniżej
zera. Przedział powstaje z losowania bloków [kolejnych paczek](#dane-rzeczywiste).

**Jeden werdykt dla zbioru i wersji cech.** O odpowiedzi nie decyduje jedno ziarno modeli bazowych, tylko wspólny przedział 95%
z 10 ziaren. W każdym losowaniu:

1. bierzemy te same bloki paczek dla wszystkich ziaren,
2. dla każdego ziarna dzielimy sumę różnic strat przez wylosowaną liczbę obserwacji,
3. losujemy 10 ziaren ze zwracaniem i uśredniamy ich różnice.

Przedział obejmuje więc i przypadkowość paczek, i przypadkowość modeli. Najlepszy stały krok wybieramy od nowa dla każdego ziarna,
a obok podajemy wynik dla jednego ustawienia, wybranego na ziarnie 42.

- **„Tak”**: w obu porównaniach cały wspólny przedział leży poniżej zera.
- W każdym innym przypadku piszemy: **„nie wykazano, że zmienianie wag było potrzebne”**. To nie dowodzi, że było zbędne.
- **Zysk pomijalny**: odpowiedź brzmi „tak”, ale mniejsza z dwóch średnich przewag jest poniżej [$\delta$](#warunki-hipotezy-i-margines-delta)
  z ziarna 42.
- **„Tak” nie mówi, skąd jest zysk.** Może pochodzić z samego lepszego startu, czyli z wag wybranych w rozgrzewce, a nie z dalszych
  zmian. Opisuje to osobno [zatrzymany stały krok](#dodatki-do-opisu-wyników-na-danych-rzeczywistych), który nie jest częścią zasady.

**Kiedy powstał wspólny werdykt.** Po obejrzeniu wyników strojenia Elec2 i NBA, ale przed wynikami Bank Marketing i przed użyciem
jakichkolwiek danych testowych. Promotorka jeszcze go nie potwierdziła.

**Po co drugi warunek.** Stałe zoptymalizowane wagi uczą się tylko na rozgrzewce. Gdy jest krótka, mogą być gorsze nawet od równych
wag. Stały krok wygrywa wtedy z wagami źle dobranymi, a to nie dowodzi, że zmienianie wag pomaga.

**Przykład.** Stały krok ma błąd 0,2253, stałe zoptymalizowane wagi 0,2257, a równe wagi 0,2254. Przedział pierwszej różnicy leży
poniżej zera, ale przedział drugiej zawiera zero. Odpowiedź brzmi więc: nie wykazano.

**Starsza zasada** miała tylko pierwszy warunek. Zaostrzono ją **po obejrzeniu wyników NBA na okresie strojenia, ale przed użyciem
danych testowych**. W dokumentach o danych podajemy odpowiedzi według obu zasad, a obowiązuje nowa. Dla tych samych danych nowa zasada może tylko
zmienić „tak” na „nie wykazano”, nigdy odwrotnie. Promotorka jeszcze jej nie potwierdziła.

Pojedynczy model i stałe wagi zawsze mają nieruchome wagi, więc sama stabilność niczego nie dowodzi. Liczy się dopiero tam,
gdzie zmienianie wag było potrzebne albo gdzie bramka ma je powstrzymać bez straty.

**Werdykty na okresach strojenia.** Różnice to błąd najlepszego stałego kroku minus błąd drugiej metody, x 1000, ze wspólnym
przedziałem z 10 ziaren. W nawiasie przy werdykcie jest liczba ziaren, które liczone osobno dają „tak”:

| Dane | Ze stałymi zoptymalizowanymi wagami | Z równymi wagami | $\delta$ x 1000 | Nowa zasada | Starsza zasada |
|---|---|---|---|---|---|
| Elec2, cechy „relative” | 0,01 [-0,06; 0,10] | -2,32 [-3,11; -1,69] | 0,30 | nie wykazano (0 z 10) | nie wykazano (0 z 10) |
| Elec2, cechy „levels” | -3,45 [-5,38; -2,16] | -18,69 [-30,29; -11,89] | 0,45 | **tak** (10 z 10) | tak (10 z 10) |
| NBA | -0,52 [-0,80; -0,11] | -0,19 [-0,44; 0,16] | 0,68 | nie wykazano (0 z 10) | tak (6 z 10) |
| Bank Marketing, cechy „client” | -0,16 [-0,63; 0,01] | -1,00 [-2,99; -0,40] | 0,37 | nie wykazano (3 z 10) | nie wykazano (3 z 10) |
| Bank Marketing, cechy „economy” | -0,73 [-1,25; -0,17] | -1,14 [-4,41; -0,33] | 0,37 | **tak** (5 z 10) | tak (5 z 10) |

- **Zysk pomijalny** nie wystąpił w żadnym werdykcie.
- **Zwykła średnia po paczkach nie zmienia żadnego werdyktu**, a na NBA i „economy” nie zmienia go też długość bloków. Na „client” przy blokach
  po 3 wychodzi „tak, ale zysk jest pomijalny”.
- **Na NBA nowa zasada zmienia odpowiedź.** Starsza daje „tak” tylko dlatego, że stałe wagi są tam źle dobrane. Od równych wag stały
  krok nie jest wyraźnie lepszy.
- „Tak” dotyczy tylko wersji cech z poziomami: „levels” i „economy”. To w nich wartości cech w okresie strojenia różnią się od tych
  z uczenia. To obserwacja z dwóch zbiorów, a nie dowód przyczyny.

Szczegóły i zastrzeżenia są w dokumentach [Elec2](ELEC2.md#odpowiedzi), [NBA](NBA.md#odpowiedzi)
i [Bank Marketing](BANK.md#odpowiedzi).

### Dodatki do opisu wyników na danych rzeczywistych

**Status: zaimplementowane i policzone dla trzech zbiorów rzeczywistych.** To tylko opis. **Zasada „czy zmienianie wag było potrzebne”, wybór ustawień i werdykty się nie zmieniają.**

**Kiedy powstały.** Prognozę bez modelu i zatrzymany stały krok dodano **po obejrzeniu wyników strojenia Elec2, NBA i Bank
Marketing, ale przed użyciem jakichkolwiek danych testowych**.

**1. Prognoza bez modelu: udział klasy 1 w ostatnich 12 paczkach.** Pokazuje, ile daje samo śledzenie tego, jak często wypada klasa 1.
Dla paczki $t$ i opóźnienia etykiet $k$:

$$\hat p_t = \frac{\text{liczba jedynek w paczkach } t-k-12, \dots, t-k-1}{\text{liczba obserwacji w tych paczkach}}$$

- Każda obserwacja liczy się tak samo, więc duża paczka waży więcej niż mała.
- Okno ma 12 paczek, tak samo jak korekta. Tej liczby nie dobieramy.
- Tak samo jak korekta, prognoza uczy się tylko na paczkach po okresie uczenia. Gdy znanych jest mniej niż 12 takich paczek, bierze wszystkie
  znane, a gdy nie ma żadnej, podaje udział klasy 1 z okresu uczenia. W części ocenianej okno jest zawsze pełne.
- Modele z korektą porównujemy z nią dla 10 ziaren. Podajemy, w ilu ziarnach są wyraźnie lepsze, i wspólny przedział.

**2. Zatrzymany stały krok.** Pokazuje, ile zysku dają zmiany wag po rozgrzewce, a ile lepsza mieszanka na jej końcu. Wagi zmieniają się jak
w zwykłym stałym kroku, aż poznamy etykiety ostatniej paczki rozgrzewki, a potem stoją. Korekta uczy się dalej po każdej paczce. Każde
ziarno ma to samo ustawienie co zwykły stały krok. Podajemy różnicę: zwykły minus zatrzymany.

**Wyniki na okresach strojenia**, różnice x 1000 ze wspólnym przedziałem z 10 ziaren (minus: pierwsza metoda ma mniejszy błąd):

| Dane | Najlepszy stały krok z korektą minus prognoza bez modelu | Zwykły stały krok minus zatrzymany |
|---|---|---|
| Elec2, cechy „relative” | -143,69 [-159,50; -127,38] | 0,01 [-0,06; 0,10] |
| Elec2, cechy „levels” | -111,25 [-128,58; -92,49] | -2,20 [-4,56; -0,94] |
| NBA | -23,10 [-28,58; -17,64] | -0,34 [-0,60; 0,01] |
| Bank Marketing, cechy „client” | -2,64 [-8,18; -1,21] | -0,17 [-0,56; -0,05] |
| Bank Marketing, cechy „economy” | -3,26 [-13,13; -0,61] | -0,86 [-3,44; -0,23] |

- Na Bank Marketing modele dodają niewiele do samego śledzenia udziału klasy 1, a na Elec2 i NBA dużo.
- W obu przypadkach z werdyktem „tak”, czyli „levels” i „economy”, wyraźną część przewagi nad stałymi zoptymalizowanymi wagami dają zmiany
  wag po rozgrzewce.

Kod: `recent_class_share` i `frozen_step` w `real_check.py`, `FrozenAfterWarmup` w `reference_methods.py`, porównania w `elec2_seed_check.py`.
Testy sprawdzają prognozę na ręcznie policzonym przykładzie z paczkami różnej wielkości oraz to, że żadna z obu metod nie widzi nieznanych etykiet.

### Progi sygnału D

- **Dane syntetyczne:** jedno wspólne $\kappa_0$, czyli 95. percentyl statystyki KS z paczek 93-119 wszystkich
  ziaren rozwojowych. Okna mają po 4 paczki i leżą w całości w tym zakresie, więc w jednym przebiegu są 24 takie
  okna. Okres referencyjny to paczki 80-92, czyli pierwsza trzecia część okresu strojenia.
- **Dane rzeczywiste:** każdy zbiór ma własne $\kappa_0$, wyznaczone z jego okresu strojenia.
- W obu przypadkach $\kappa_1 = 2\kappa_0$.

### Siatki po 24 ustawienia

| Metoda | Pierwszy parametr | Drugi parametr |
|---|---|---|
| stały krok | okno: 2, 4, 8 lub 32 paczki | krok: 1, 2, 5, 10, 20 lub 50% |
| stacking | wejście: prawdopodobieństwa lub logity | `C`: od 0,00001 do 1 000 000, co dziesięć razy |
| ważenie według straty | okno: 4, 8, 16 lub 32 paczki | potęga: 10, 20, 40, 80, 160 lub 320 |
| DMA | zapominanie $g$: 0,5; 0,7; 0,8; 0,9; 0,95; 0,97; 0,98; 0,99; 0,995; 0,998; 0,999; 1 | stałe lub przełączane |
| QP-Bayes, każda z dwóch wersji osobno | $r$: 0; 0,000001; 0,000003; 0,00001; 0,00003; 0,0001; 0,0003; 0,001; 0,003; 0,01; 0,03; 0,1 | $s_0$: 0,01 lub 0,1 |
| BOA | zapominanie $\xi$: 0; 0,003; 0,01; 0,02; 0,03; 0,05; 0,1; 0,15; 0,2; 0,3; 0,4; 0,5 | stały udział: 0 lub 0,02 |
| bramka (niezaimplementowana) | okno dowodów: 1, 2, 4 lub 8 paczek | $r_{max}$: 1, 2, 5, 10, 20 lub 50% |
| kilka stałych kroków równolegle, bez bramki (niezaimplementowane) | okno: 2, 4, 8 lub 32 paczki | zapominanie: 0,8; 0,9; 0,95; 0,98; 0,99 lub 1 |

- **Każda metoda ma tyle samo ustawień**, więc żadna nie zyskuje dzięki dłuższemu szukaniu. DMA ma 23 różne, bo dla $g = 1$
  wersja stała i przełączana to ta sama metoda.
- **Każde stare ustawienie jest w nowej siatce.** Pierwsze siatki miały po 12 ustawień.
- **To jedyne poszerzenie.** Zrobiono je po zobaczeniu wyników pierwszego sprawdzenia Elec2, w którym kilka metod wybrało
  ustawienie na brzegu. Na Elec2 [znowu wygrały brzegi](ELEC2.md#metody-fuzji), a siatki zostają bez zmian.
- **$r = 0$, $\xi = 0$ i $g = 1$ to naturalne granice, a nie brzegi.** Oznaczają brak zmian najlepszych wag albo brak
  zapominania, więc dalej już nic nie ma.
- Te same siatki obowiązują na danych syntetycznych, na Elec2, na NBA i na Bank Marketing.
- Promotorka jeszcze nowych siatek nie potwierdziła.

Propozycja wewnątrz bramki nie jest strojona: ma okno 2 paczek i zapominanie 0,95. Żeby pokazać wpływ samej bramki,
w porównaniach podajemy też kilka stałych kroków z tymi samymi stałymi ustawieniami.

## Znane ograniczenia

- **Zgrubne U.** Paczka 50 obserwacji i bloki po 10 dają tylko 5 bloków, więc U z jednej paczki jest
  oszacowaniem mało dokładnym.
- **D nie widzi zmiany samego P(Y|X).**
- **Opóźnione etykiety opóźniają też sygnały Q i U.**

## Sprawy otwarte

1. **Korekta w porównaniu.** Korekta była dopasowana do obecnych wag, a służy do oceny także propozycji.
   To może lekko sprzyjać obecnym wagom. Proponowana zasada jednej wspólnej korekty nie usuwa tego problemu.
2. **Pierwszy krok.** Przy pierwszej aktualizacji nie ma jeszcze wcześniejszej propozycji. Trzeba ustalić
   wartości Q i U w tej sytuacji.
3. **Brakujące ustalenia:** liczba losowań w U oraz wartość Q, gdy $L = 0$.
4. **Stały krok do warunku 3.** Nie wiadomo, co zrobić, gdy żadne ustawienie nie mieści się w 100-125% ruchu wag
   bramki.
5. **Czy wagi mają widzieć korektę.** Na ziarnach rozwojowych wersja, która ją ignoruje, miała minimalnie mniejszy
   średni błąd, ale tuż po zmianie relacji była gorsza. Tak wyszło i dla stałego kroku, i dla QP-Bayes. Wzór w części
   szybkiej nadal zakłada, że błędy widzą korektę. To decyzja do rozmowy z promotorką.
6. **Koszt korekty.** Poza `class_share` korekta zwiększa błąd stałego kroku, także po wydłużeniu okna z 8 do 12 paczek.
   Na okresie strojenia Elec2 jest odwrotnie: [korekta zmniejsza błąd](ELEC2.md#co-daje-korekta), mocno dla cech „levels”
   i minimalnie dla „relative”.
   Zmiana okna czeka na potwierdzenie promotorki. Koncepcja pracy podaje jeszcze okno 8 paczek.
7. **Zasady wyboru ustawień.** [Dwa ustawienia rywali i jedno bramki](#wybór-ustawień-do-porównań) czekają na potwierdzenie
   promotorki, tak samo jak nowe siatki i $\delta$.
8. **Stabilność bez adaptacji.** W próbie poza tym repozytorium bramka nie spełniła warunku stabilności na żadnej z dwóch
   wersji Elec2. Najspokojniejszy stały krok ma tam ruch wag tylko około 0,3. Trzeba ustalić, jaki wniosek wolno wyciągnąć z danych rzeczywistych, na których nie da się sprawdzić
   warunku 3.
9. **Cechy Elec2.** [Obu wersji cech](ELEC2.md#cechy-dwie-wersje) nie potwierdziła jeszcze promotorka.
10. **Zasada „czy zmienianie wag było potrzebne”.** [Zaostrzona wersja](#kiedy-zmienianie-wag-było-potrzebne), z drugim warunkiem
    o równych wagach i z jednym werdyktem z 10 ziaren, czeka na potwierdzenie promotorki.
11. **Dane NBA.** Cech, podziału, średniej z 10 ziaren i [reguły dotyczącej absencji](NBA.md#reguła-odpowiedzi) nie potwierdziła
    jeszcze promotorka. Trzeba też z nią omówić, jak pokazać wyniki zgodnie z [warunkami NBA.com](NBA.md#co-to-za-dane).
12. **Dane Bank Marketing.** [Dwóch wersji cech](BANK.md#cechy-dwie-wersje) i podziału nie potwierdziła jeszcze promotorka. Większość
    zysku daje tam [korekta](BANK.md#korekta-a-wagi), a dużą jego część da się uzyskać, śledząc sam udział „tak”. [Prognoza bez
    modelu](#dodatki-do-opisu-wyników-na-danych-rzeczywistych) już to mierzy na okresach strojenia. Z promotorką trzeba ustalić, czy ma być
    stałym punktem odniesienia w końcowych eksperymentach.

## Źródła

Opisy pochodzą z bibliografii koncepcji pracy. Dane nowych pozycji (Berrisch i Ziel, Raftery i in., Wintenberger)
sprawdzono w rejestrze DOI. Uwagi o tym, czym nasze wersje DMA i QP-Bayes różnią się od prac Raftery'ego i in. oraz Hana
i in., autor pracy sprawdził w tych artykułach poza tym repozytorium. Źródła dotyczące Elec2 są w
[osobnym dokumencie](ELEC2.md#źródła).

- Bernaciak, D., Griffin, J. E. (2024). A loss discounting framework for model averaging and selection
  in time series models. *International Journal of Forecasting*.
  <https://doi.org/10.1016/j.ijforecast.2024.03.001>
- Berrisch, J., Ziel, F. (2023). CRPS Learning. *Journal of Econometrics*, 237, 105221.
  <https://doi.org/10.1016/j.jeconom.2021.11.008>
- Breiman, L. (2001). Random Forests. *Machine Learning*. <https://doi.org/10.1023/A:1010933404324>
- Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
  <https://doi.org/10.1145/2939672.2939785>
- Davis, S. E., Greevy, R. A. Jr., Fonnesbeck, C., Lasko, T. A., Walsh, C. G., Matheny, M. E. (2019).
  A nonparametric updating method to correct clinical prediction model drift. *JAMIA*.
  <https://doi.org/10.1093/jamia/ocz127>
- Han, L., Zhang, X., Wang, J. (2026). Adaptive probabilistic information fusion under concept drift:
  a generalized Bayesian framework. *Information Fusion*, 129, 104010.
  <https://doi.org/10.1016/j.inffus.2025.104010>
- Lin, H.-T., Lin, C.-J., Weng, R. C. (2007). A note on Platt's probabilistic outputs for support vector
  machines. *Machine Learning*. <https://doi.org/10.1007/s10994-007-5018-6>
- McCormick, T. H., Raftery, A. E., Madigan, D., Burd, R. S. (2012). Dynamic logistic regression and
  dynamic model averaging for binary classification. *Biometrics*.
  <https://doi.org/10.1111/j.1541-0420.2011.01645.x>
- Metelli, A. M., Pirotta, M., Calandriello, D., Restelli, M. (2021). Safe Policy Iteration:
  A Monotonically Improving Approximate Policy Iteration Approach. *JMLR*.
  <https://www.jmlr.org/papers/v22/19-707.html>
- Raftery, A. E., Kárný, M., Ettler, P. (2010). Online prediction under model uncertainty via dynamic model
  averaging: application to a cold rolling mill. *Technometrics*, 52(1), 52-66.
  <https://doi.org/10.1198/TECH.2009.08104>
- Ranjan, R., Gneiting, T. (2010). Combining probability forecasts. *JRSS B*, 72(1), 71-91.
  <https://doi.org/10.1111/j.1467-9868.2009.00726.x>
- Ting, K. M., Witten, I. H. (1999). Issues in stacked generalization. *Journal of Artificial Intelligence Research*,
  10, 271-289. <https://doi.org/10.1613/jair.594>
- Wintenberger, O. (2017). Optimal learning with Bernstein online aggregation. *Machine Learning*, 106(1), 119-141.
  <https://doi.org/10.1007/s10994-016-5592-6>
- Zhang, L., Lu, S., Zhou, Z.-H. (2018). Adaptive Online Learning in Dynamic Environments. *NeurIPS*.
  <https://doi.org/10.48550/arXiv.1810.10815>
- Žliobaitė, I., Budka, M., Stahl, F. (2015). Towards cost-sensitive adaptation: When is it worth
  updating your predictive model? *Neurocomputing*. <https://doi.org/10.1016/j.neucom.2014.05.084>
