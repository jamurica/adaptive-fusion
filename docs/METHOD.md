# Opis metody

**Status: wersja robocza z 24 grudnia 2026, niepotwierdzona przez promotorkę.**
Ten dokument jest aktualną specyfikacją projektu. Temat, zakres i pytania badawcze pochodzą z koncepcji
pracy (dokument poza repozytorium).

Gotowe są rama do oceny metod (patrz [README](../README.md)), generator
[danych syntetycznych](#dane-syntetyczne) i [modele bazowe](#modele-bazowe-i-podział-w-czasie). Sam
algorytm, czyli sygnały, propozycja, bramka i korekta, nie jest jeszcze zaimplementowany ani sprawdzony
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

Przy oknie 2 lub 4 paczek na każdej paczce porównywane są wagi i propozycja, które obowiązywały **tuż
przed ujawnieniem jej etykiet**. Dla starszych paczek $w_{prev}$ i $v_{prev}$ oznaczają więc wartości
z tamtej chwili, a nie obecne wagi i najnowszą propozycję. Zyski ze wszystkich paczek okna są potem
łączone.

**Zysk** z propozycji dla jednej obserwacji (dodatni, gdy propozycja ma mniejszy błąd):

$$g_i = (\hat p_i(w_{prev}) - y_i)^2 - (\hat p_i(v_{prev}) - y_i)^2$$

Obie predykcje są liczone po korekcie. $\bar g$ to średnia z $g_i$.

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

**Status: niezaimplementowane.** To rozwiązanie znane z literatury. Będzie też osobną metodą
porównawczą.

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

**Status: niezaimplementowane.** To znana metoda: skalowanie Platta zastosowane po połączeniu modeli.

$$c(q) = \sigma(a \cdot \text{logit}(q) + d)$$

$\sigma$ to funkcja logistyczna. Parametry są dopasowywane na 8 ostatnich ujawnionych paczkach,
z łagodnym przyciąganiem do $a = 1$ i $d = 0$, czyli do braku korekty. Przed obliczeniami $q$ jest
przycinane do przedziału [0,001; 0,999].

## Wartości startowe

Poniższe wartości dotyczą algorytmu z bramką, są punktem wyjścia i **nie pochodzą z literatury**. Sprawdzane
wartości strojonych parametrów są w [siatkach](#siatki-po-12-ustawień).

| Parametr | Wartość | Strojony |
|---|---|---|
| $r_{max}$ | 0,05 | tak |
| okno dowodów | 1 paczka (do wyboru 1, 2 lub 4) | tak |
| $b$ | 1 | nie |
| kroki $\varepsilon_m$ | 2, 5, 15, 50% | nie |
| zapominanie w propozycji | 0,95 | nie |
| okno propozycji / D / korekty | 2 / 4 / 8 paczek | nie |

## Różnice względem pierwszej koncepcji

| Obszar | Pierwsza koncepcja | Obecnie | Powód |
|---|---|---|---|
| Reguła adaptacji (8.1) | $\lambda$ liczona wprost z D, Q i U według przykładowego wzoru | osobna propozycja i bramka; $\lambda = 1/\eta - 1$ | stary wzór przy D = 0 nigdy nie pozwalał na pełną adaptację, a skala $\lambda$ zależała od zbioru |
| Sygnał Q | dowody zmiany jakości, bez wzoru | względny zysk propozycji na danych, których nie widziała | odpowiada wprost na pytanie, czy zmiana się opłaca |
| Sygnał U | niepewność oszacowań, bez wzoru | jak często zysk znika w losowaniu blokowym | uwzględnia wielkość próby i zależność kolejnych obserwacji |
| Sygnał D | zmiana rozkładu cech | zmiana rozkładu predykcji modeli; wersja z cech jako ablacja | pomija zmiany cech, których modele nie używają |
| Kalibracja (składnik C) | opcjonalny składnik funkcji celu | korekta Platta po połączeniu modeli, uwzględniona przy doborze wag | Brier Score już zawiera błąd kalibracji, a średnia skalibrowanych prognoz nie musi być skalibrowana |
| Element autorski | optymalizacja wag z dynamiczną regularyzacją | tylko reguła z bramką i warunki jej opłacalności | samo zadanie optymalizacji wag jest znane z literatury |
| Metoda literaturowa | DMA lub DWM | DMA i QP-Bayes | DWM zwraca etykiety, a nie prawdopodobieństwa |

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

Paczki są liczone od 0. Zmiana zaczyna się w pierwszym wierszu paczki `change_batch`.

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
- Modele nie są osobno kalibrowane. Korekta jest zaplanowana dopiero po ich połączeniu.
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
LR. Nie wiadomo, czy większe drzewa w XGB albo większa sieć nie dałyby lepszego wyniku. Siatek nie
rozszerzaliśmy. Żadne uczenie nie zostało przerwane limitem iteracji.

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
  stary udział klas. Wagi nie usuną wspólnego błędu. To zadanie dla korekty kalibracji.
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
| najlepsze stałe wagi | `best_fixed_weights` w `base_model_check.py` |
| wykresy | `base_model_figures.py` |
| testy | `tests/test_split.py`, `tests/test_base_models.py`, `tests/test_base_model_check.py` |

## Plan oceny

**Status: niezaimplementowane, z wyjątkiem Brier Score, Log Loss, nadwyżki błędu i miary zmienności wag.**

Miara główna: Brier Score. Miara dodatkowa: Log Loss, liczony po przycięciu prawdopodobieństw do
[0,001; 0,999]. Na danych syntetycznych także nadwyżka błędu.

**Metody porównawcze**

- modele pojedyncze: LR, RF, XGBoost, MLP,
- stała prognoza równa dotychczasowemu udziałowi klasy,
- jednakowe wagi z tą samą korektą oraz stałe zoptymalizowane wagi,
- stacking,
- dynamiczne ważenie według bieżącej straty,
- optymalizacja ze stałym krokiem,
- sama część szybka, bez bramki, z własnymi dostrojonymi ustawieniami,
- ta sama część szybka z oknem 2 i zapominaniem 0,95, czyli z takimi ustawieniami jak wewnątrz bramki; różnica
  między nią a algorytmem z bramką pokazuje wpływ samej bramki,
- część szybka ze stałym wygładzaniem zamiast bramki,
- pierwsza wersja reguły, bez części szybkiej,
- QP-Bayes ze stałą macierzą R,
- DMA w wersji dostosowanej do fuzji.

Wszystkie metody fuzji korzystają z tych samych modeli bazowych i tej samej korekty.

**Ablacje**, czyli wersje z usuniętym jednym elementem

- bez D,
- bez Q,
- bez U,
- tylko z Q,
- bez zależności błędów między modelami,
- bez korekty kalibracji,
- D liczone z cech,
- wagi dobierane bez uwzględnienia korekty.

Usunięty sygnał Q lub U zastępuje stała wartość z danych użytych do strojenia. Inaczej jego brak mógłby przypadkowo
zablokować adaptację.

## Zasady strojenia

**Status: zaplanowane, niezaimplementowane.** To wartości startowe i zasady wybrane przez autora pracy przed
właściwymi eksperymentami. **Nie pochodzą z literatury.** Paczki są numerowane w pełnych danych.

### Dane syntetyczne

- Strojenie używa całych przebiegów ziaren rozwojowych, we wszystkich scenariuszach.
- Wynik ustawienia to średnia nadwyżka błędu w paczkach 120-199. Każdy scenariusz ma równą wagę.
- Paczki 80-119 to rozgrzewka, tak samo jak w teście. Metoda już działa, ale jej błąd się nie liczy.
- Każda metoda dostaje jedno ustawienie, wspólne dla wszystkich scenariuszy i zamrożone przed testem.

**Dlaczego nie oceniamy paczek 80-119.** Każda metoda zaczyna od równych wag. Ocena tych paczek nagradzałaby
głównie szybki start, a nie dobrą reakcję na zmianę.

### Dane rzeczywiste

- Pierwsza trzecia część okresu strojenia to rozgrzewka i okres referencyjny dla D.
- Ustawienia są oceniane na pozostałych dwóch trzecich.
- Dla sprawdzenia test jest powtarzany z ustawieniem wybranym na danych syntetycznych. Podajemy oba wyniki,
  a wniosek jest mocny tylko wtedy, gdy są zgodne.

### Warunki hipotezy i margines $\delta$

Koncepcja uznaje hipotezę za potwierdzoną, gdy spełnione są trzy warunki:

1. **Błąd:** Brier Score nie jest gorszy niż przy najlepszym stałym kroku o więcej niż $\delta$.
2. **Stabilność:** zmienność wag jest mniejsza o co najmniej 20% niż przy najlepszym stałym kroku.
3. **Adaptacja:** w 20 paczkach po znanej zmianie błąd jest mniejszy niż przy stałym kroku, który zmienia wagi
   równie mocno jak bramka.

$\delta$ to 2% średniego zysku, jaki najlepszy stały krok daje względem równych wag z tą samą korektą:

- dane syntetyczne: paczki 120-199 ziaren rozwojowych,
- dane rzeczywiste: ostatnie dwie trzecie okresu strojenia.

**Warunek 3 ma własny stały krok.** Spośród ustawień stałego kroku, których ruch wag wynosi od 100 do 125% ruchu wag
bramki, wybierane jest to o najniższym błędzie.

### Progi sygnału D

- **Dane syntetyczne:** jedno wspólne $\kappa_0$, czyli 95. percentyl statystyki KS z paczek 93-119 wszystkich
  ziaren rozwojowych. Okna mają po 4 paczki i leżą w całości w tym zakresie, więc w jednym przebiegu są 24 takie
  okna. Okres referencyjny to paczki 80-92, czyli pierwsza trzecia część okresu strojenia.
- **Dane rzeczywiste:** każdy zbiór ma własne $\kappa_0$, wyznaczone z jego okresu strojenia.
- W obu przypadkach $\kappa_1 = 2\kappa_0$.

### Siatki po 12 ustawień

| Metoda | Pierwszy parametr | Drugi parametr |
|---|---|---|
| stały krok | okno: 2, 4 lub 8 paczek | krok: 5, 10, 20 lub 50% |
| bramka | okno dowodów: 1, 2 lub 4 paczki | $r_{max}$: 1, 2, 5 lub 10% |
| kilka stałych kroków równolegle | okno: 2, 4 lub 8 paczek | zapominanie: cztery wartości, w tym 0,95 |

Każda metoda ma tyle samo ustawień, więc żadna nie zyskuje dzięki dłuższemu szukaniu. Propozycja wewnątrz bramki
nie jest strojona: ma okno 2 paczek i zapominanie 0,95. Żeby pokazać wpływ samej bramki, w porównaniach podajemy też
kilka stałych kroków z tymi samymi stałymi ustawieniami.

## Znane ograniczenia

- **Zgrubne U.** Paczka 50 obserwacji i bloki po 10 dają tylko 5 bloków, więc U z jednej paczki jest
  oszacowaniem mało dokładnym.
- **D nie widzi zmiany samego P(Y|X).**
- **Opóźnione etykiety opóźniają też sygnały Q i U.**

## Sprawy otwarte

1. **Korekta w porównaniu.** Korekta była dopasowana do obecnych wag, a służy do oceny także propozycji.
   To może lekko sprzyjać obecnym wagom.
2. **Pierwszy krok.** Przy pierwszej aktualizacji nie ma jeszcze wcześniejszej propozycji. Trzeba ustalić
   wartości Q i U w tej sytuacji.
3. **Brakujące ustalenia:** liczba losowań w U, siła przyciągania w korekcie oraz wartość Q, gdy $L = 0$.
4. **Siatka zapominania.** Ustalona jest tylko wartość 0,95. Trzy pozostałe trzeba wybrać przed strojeniem.
5. **Stały krok do warunku 3.** Nie wiadomo, co zrobić, gdy żadne ustawienie nie mieści się w 100-125% ruchu wag
   bramki.

## Źródła

Opisy pochodzą z bibliografii koncepcji pracy.

- Bernaciak, D., Griffin, J. E. (2024). A loss discounting framework for model averaging and selection
  in time series models. *International Journal of Forecasting*.
  <https://doi.org/10.1016/j.ijforecast.2024.03.001>
- Breiman, L. (2001). Random Forests. *Machine Learning*. <https://doi.org/10.1023/A:1010933404324>
- Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD*.
  <https://doi.org/10.1145/2939672.2939785>
- Davis, S. E., Greevy, R. A. Jr., Fonnesbeck, C., Lasko, T. A., Walsh, C. G., Matheny, M. E. (2019).
  A nonparametric updating method to correct clinical prediction model drift. *JAMIA*.
  <https://doi.org/10.1093/jamia/ocz127>
- Han, L., Zhang, X., Wang, J. (2026). Adaptive probabilistic information fusion under concept drift:
  a generalized Bayesian framework. *Information Fusion*, 129, 104010.
  <https://doi.org/10.1016/j.inffus.2025.104010>
- McCormick, T. H., Raftery, A. E., Madigan, D., Burd, R. S. (2012). Dynamic logistic regression and
  dynamic model averaging for binary classification. *Biometrics*.
  <https://doi.org/10.1111/j.1541-0420.2011.01645.x>
- Metelli, A. M., Pirotta, M., Calandriello, D., Restelli, M. (2021). Safe Policy Iteration:
  A Monotonically Improving Approximate Policy Iteration Approach. *JMLR*.
  <https://www.jmlr.org/papers/v22/19-707.html>
- Ranjan, R., Gneiting, T. (2010). Combining probability forecasts. *JRSS B*, 72(1), 71-91.
  <https://doi.org/10.1111/j.1467-9868.2009.00726.x>
- Zhang, L., Lu, S., Zhou, Z.-H. (2018). Adaptive Online Learning in Dynamic Environments. *NeurIPS*.
  <https://doi.org/10.48550/arXiv.1810.10815>
- Žliobaitė, I., Budka, M., Stahl, F. (2015). Towards cost-sensitive adaptation: When is it worth
  updating your predictive model? *Neurocomputing*. <https://doi.org/10.1016/j.neucom.2014.05.084>
