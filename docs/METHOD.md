# Opis metody

**Status: wersja robocza z 24 grudnia 2026, niepotwierdzona przez promotorkę.**
Żaden element opisany w tym dokumencie nie jest jeszcze zaimplementowany ani sprawdzony
eksperymentalnie. Gotowa jest tylko rama, do której zostanie dołączony (patrz [README](../README.md)).

Podstawą jest zaktualizowana koncepcja pracy (dokument poza repozytorium).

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

$\overline{KS}$ to średnia po modelach. $\kappa_0$ to 95. percentyl tej samej statystyki w kolejnych oknach
okresu strojenia, a $\kappa_1 = 2\kappa_0$. D nie potrzebuje etykiet, ale nie wykrywa zmiany samego
P(Y|X), czyli zależności etykiety od cech.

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

Poniższe wartości są punktem wyjścia i **nie pochodzą z literatury**.

| Parametr | Wartość | Strojony |
|---|---|---|
| $r_{max}$ | 0,05 | tak |
| okno dowodów | 1 paczka (do wyboru 1, 2 lub 4) | tak |
| $b$ | 1 | nie |
| kroki $\varepsilon_m$ | 2, 5, 15, 50% | nie |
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

## Plan oceny

**Status: niezaimplementowane, z wyjątkiem Brier Score i miary zmienności wag.**

Miara główna: Brier Score. Miara dodatkowa: Log Loss.

**Metody porównawcze**

- modele pojedyncze: LR, RF, XGBoost, MLP,
- stała prognoza równa dotychczasowemu udziałowi klasy,
- jednakowe wagi z tą samą korektą oraz stałe zoptymalizowane wagi,
- stacking,
- dynamiczne ważenie według bieżącej straty,
- optymalizacja ze stałym krokiem,
- sama część szybka, bez bramki,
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

Usunięty sygnał Q lub U zastępuje stała wartość z okresu strojenia. Inaczej jego brak mógłby przypadkowo
zablokować adaptację.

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
3. **Brakujące ustalenia:** liczba losowań w U, okres referencyjny dla D, siła przyciągania w korekcie
   oraz wartość Q, gdy $L = 0$.

## Źródła

Opisy pochodzą z bibliografii koncepcji pracy.

- Bernaciak, D., Griffin, J. E. (2024). A loss discounting framework for model averaging and selection
  in time series models. *International Journal of Forecasting*.
  <https://doi.org/10.1016/j.ijforecast.2024.03.001>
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
